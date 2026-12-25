"""Empirical Study II: World Bank Energy Transition & Carbon-Intensity Tipping (Head-to-Head Comparison)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from pytippingtrace import (
    compute_compound_stress_index,
    compute_ews_fragility,
    decompose_telecoupling_rebound,
    estimate_bayesian_hierarchical_tipping,
    estimate_interactive_fe,
    estimate_multithreshold_panel,
    estimate_spillover_iv,
    estimate_threshold_panel,
    ols_fe_vcov,
)


def main() -> None:
    csv_path = ROOT / "data" / "empirical" / "worldbank_energy_macro_panel.csv"
    raw = pd.read_csv(csv_path)
    raw = raw.sort_values(["country_iso3", "year"]).reset_index(drop=True)

    # Filter countries with sufficient non-missing renewable, CO2, GDP growth, and CPI series
    req = ["renewable_share_pct", "co2_pc_tons", "gdp_growth_pct", "cpi_inflation_pct", "trade_pct_gdp", "industry_pct_gdp"]
    raw["log_co2"] = np.log(np.maximum(raw["co2_pc_tons"], 1e-4))
    raw["d_log_co2"] = raw.groupby("country_iso3")["log_co2"].diff()
    raw["growth_stress"] = -raw["gdp_growth_pct"]
    raw["infl_abs"] = np.abs(raw["cpi_inflation_pct"]).clip(0.0, 50.0)

    keep_iso = [
        iso for iso, g in raw.groupby("country_iso3")
        if g[req + ["d_log_co2"]].dropna().shape[0] >= 22
    ]
    df = raw[raw["country_iso3"].isin(keep_iso)].dropna(subset=req + ["d_log_co2"]).copy()
    df["unit_id"] = df["country_iso3"].astype(str)
    df["time_id"] = df["year"].astype("int64")

    # Standardize outcome within-sample for clean comparability
    df["y"] = (df["d_log_co2"] - df["d_log_co2"].mean()) / max(df["d_log_co2"].std(), 1e-9)

    # Compound macro-energy stress index from growth contraction & inflation volatility
    df, _ = compute_compound_stress_index(df, ["growth_stress", "infl_abs"], tail_alpha=0.5, output_col="compound_index")

    # State variable: normalized renewable energy share (0..1)
    r_min, r_max = df["renewable_share_pct"].min(), df["renewable_share_pct"].max()
    df["state_var"] = ((df["renewable_share_pct"] - r_min) / max(r_max - r_min, 1e-9)).clip(0.01, 0.99)
    df = compute_ews_fragility(df, state_col="state_var", window=5)

    # Origin IV: regional leave-one-out average macro-energy stress
    reg_sum = df.groupby(["region_id", "time_id"])["compound_index"].transform("sum")
    reg_cnt = df.groupby(["region_id", "time_id"])["compound_index"].transform("count")
    df["origin_shock"] = np.where(reg_cnt > 1, (reg_sum - df["compound_index"]) / (reg_cnt - 1), df["compound_index"])

    # Trade-gravity sparse network weights
    units = sorted(df["unit_id"].unique().tolist())
    trade_mean = df.groupby("unit_id")["trade_pct_gdp"].mean().to_dict()
    reg_map = df.drop_duplicates("unit_id").set_index("unit_id")["region_id"].to_dict()
    w_rows = []
    for u_i in units:
        for u_j in units:
            if u_i == u_j:
                continue
            same_reg = 1.6 if reg_map[u_i] == reg_map[u_j] else 0.7
            w_rows.append({"source_id": u_j, "target_id": u_i, "weight": same_reg * np.sqrt(max(trade_mean[u_i] * trade_mean[u_j], 1.0))})
    weights_df = pd.DataFrame(w_rows)

    # 1. Head-to-head estimators
    lin = ols_fe_vcov(df, y_col="y", x_cols=["compound_index"], vcov_type="cluster_unit")
    th1 = estimate_threshold_panel(df, n_grid=20, n_boot=39, seed=2026)
    mt2 = estimate_multithreshold_panel(df, n_grid=18, trim=0.15)
    ife = estimate_interactive_fe(df, outcome_col="y", x_cols=["compound_index"], n_factors=2)
    bayes = estimate_bayesian_hierarchical_tipping(df, n_draws=450, burnin=150, n_chains=2, seed=2026)
    iv = estimate_spillover_iv(df, weights_df, include_second_order=False)
    reb = decompose_telecoupling_rebound(df, weights_df, iv, conservation_target=0.0)

    out_dir = ROOT / "outputs" / "energy_case_study"
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    pop = bayes["population_posteriors"]
    summary = {
        "n_countries": int(df["unit_id"].nunique()),
        "n_obs": int(len(df)),
        "year_min": int(df["time_id"].min()),
        "year_max": int(df["time_id"].max()),
        "naive_twfe": {"beta": float(lin["beta"][0]), "se": float(lin["se"][0]), "p": float(lin["p_value"][0])},
        "single_threshold": {
            "tau_hat": float(th1["tau_hat"]),
            "beta_low": float(th1["beta_low"]),
            "se_low": float(th1["se_low"]),
            "beta_high": float(th1["beta_high"]),
            "se_high": float(th1["se_high"]),
            "sup_f": float(th1["sup_f"]),
            "boot_p": float(th1["bootstrap_p_value"]),
        },
        "multithreshold": mt2,
        "interactive_fe": {
            "beta": float(ife["beta"][0]),
            "se": float(ife["se"][0]),
            "p": float(ife["p_value"][0]),
            "var_ratio": float(ife["variance_explained_ratio"]),
        },
        "bayesian_hierarchical": {
            "mu_tau": pop["mu_tau"],
            "mu_beta_low": pop["mu_beta_low"],
            "mu_beta_high": pop["mu_beta_high"],
            "p_stay_tipped": pop["p_stay_tipped"],
            "prob_tipped_more_severe": float(bayes["prob_tipped_more_severe"]),
        },
        "spillover_iv": {
            "first_stage_f": float(iv["first_stage_f"]),
            "moran_i": float(iv["moran_i"]),
            "ar_p_zero": float(iv["anderson_rubin"]["ar_p_value_zero"]),
            "conservation_residual": float(reb["summary"]["conservation_residual"]),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 2. Export LaTeX comparison table
    comp_rows = [
        ("Naive Linear TWFE", "Pooled slope", summary["naive_twfe"]["beta"], summary["naive_twfe"]["se"], summary["naive_twfe"]["p"]),
        ("Single-Threshold Hansen", f"Low ($< {th1['tau_hat']:.3f}$)", th1["beta_low"], th1["se_low"], float("nan")),
        ("Single-Threshold Hansen", f"High ($\\ge {th1['tau_hat']:.3f}$)", th1["beta_high"], th1["se_high"], th1["bootstrap_p_value"]),
        ("\\texttt{tippingtrace} Multi-Threshold", f"Low-Renew ($< {mt2['tau1_hat']:.3f}$)", mt2["regime_betas"]["stable"], mt2["se"]["stable"], mt2["p_value"]["stable"]),
        ("\\texttt{tippingtrace} Multi-Threshold", f"Mid-Renew ($[{mt2['tau1_hat']:.3f}, {mt2['tau2_hat']:.3f})$)", mt2["regime_betas"]["fragile"], mt2["se"]["fragile"], mt2["p_value"]["fragile"]),
        ("\\texttt{tippingtrace} Multi-Threshold", f"High-Renew ($\\ge {mt2['tau2_hat']:.3f}$)", mt2["regime_betas"]["collapsed"], mt2["se"]["collapsed"], mt2["p_value"]["collapsed"]),
        ("\\texttt{tippingtrace} Interactive FE", "2-Factor Bai SVD", summary["interactive_fe"]["beta"], summary["interactive_fe"]["se"], summary["interactive_fe"]["p"]),
        ("\\texttt{tippingtrace} Bayesian Hier.", f"High-Renew ($\\mu_\\tau = {pop['mu_tau']['mean']:.3f}$)", pop["mu_beta_high"]["mean"], pop["mu_beta_high"]["sd"], float("nan")),
    ]
    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Energy Transition \& Carbon-Intensity Response: Head-to-Head Estimator Comparison}",
        r"\label{tab:energy_comp}",
        r"\small",
        r"\begin{tabularx}{\textwidth}{L{4.8cm} Y r r r}",
        r"\toprule",
        r"Estimator & Regime / Specification & Estimate & SE / SD & $p$ / Boot-$p$ \\",
        r"\midrule",
    ]
    for est, reg, b, se, p in comp_rows:
        p_str = "--" if not np.isfinite(p) else f"${p:.4f}$"
        tex.append(f"{est} & {reg} & ${b:+.4f}$ & ${se:.4f}$ & {p_str} \\\\")
    tex.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table}"])
    (out_dir / "tables" / "energy_comparison.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # 3. Export 2-panel 300-DPI comparison figure with clean bottom-center legend
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300, facecolor="white")
    labels_p = ["Linear TWFE", "Interactive FE", "1-Thresh Low", "1-Thresh High", "Multi Low", "Multi High", "Bayes High"]
    ests_p = [
        summary["naive_twfe"]["beta"],
        summary["interactive_fe"]["beta"],
        th1["beta_low"],
        th1["beta_high"],
        mt2["regime_betas"]["stable"],
        mt2["regime_betas"]["collapsed"],
        pop["mu_beta_high"]["mean"],
    ]
    ses_p = [
        summary["naive_twfe"]["se"],
        summary["interactive_fe"]["se"],
        th1["se_low"],
        th1["se_high"],
        mt2["se"]["stable"],
        mt2["se"]["collapsed"],
        pop["mu_beta_high"]["sd"],
    ]
    y_pos = np.arange(len(labels_p))
    cols_p = ["#64748b", "#0f766e", "#1f4e79", "#b22222", "#3b82f6", "#991b1b", "#7c3aed"]
    ax1.axvline(0.0, color="#475569", linestyle="--", linewidth=1.0)
    ax1.errorbar(ests_p, y_pos, xerr=1.96 * np.asarray(ses_p), fmt="o", color="#1e293b", ecolor="#94a3b8", capsize=3, markersize=5)
    for yp, ep, cp in zip(y_pos, ests_p, cols_p):
        ax1.plot(ep, yp, "o", color=cp, markersize=6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_p, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Standardized CO2/cap Stress Elasticity (95% CI)")
    ax1.set_title("A. Estimator Comparison (WDI Energy Panel)", fontweight="bold", fontsize=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle=":", alpha=0.4)

    # Panel B: Country-specific Bayesian hierarchical threshold posteriors (top 12 vs bottom 12)
    up = bayes["unit_posteriors"].sort_values("tau_mean").reset_index(drop=True)
    ax2.errorbar(up["tau_mean"], np.arange(len(up)), xerr=1.96 * up["tau_sd"], fmt="o", color="#1f4e79", ecolor="#cbd5e1", markersize=3.5, elinewidth=1.0, label="Country Posterior Mean +/- 95% CrI")
    ax2.axvline(pop["mu_tau"]["mean"], color="#b22222", linestyle="--", linewidth=1.4, label=f"Population Hypermean ({pop['mu_tau']['mean']:.3f})")
    ax2.set_xlabel("Normalized Renewable-Share Tipping Threshold")
    ax2.set_ylabel("Economies (Sorted by Threshold)")
    ax2.set_title("B. Bayesian Hierarchical Country Thresholds", fontweight="bold", fontsize=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1)

    fig.tight_layout(rect=[0.0, 0.06, 1.0, 1.0])
    fig.savefig(out_dir / "figures" / "energy_comparison.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({"status": "ok", "n_countries": summary["n_countries"], "n_obs": summary["n_obs"], "tau_1": mt2["tau1_hat"], "tau_2": mt2["tau2_hat"]}, indent=2))


if __name__ == "__main__":
    main()
