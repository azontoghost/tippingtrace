"""Empirical Study III: World Bank Macro-Financial Investment Tipping & Geodesic Conley Contagion."""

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
    build_conley_distance_kernel,
    build_weights_sparse,
    compute_compound_stress_index,
    estimate_cascading_spillover_iv,
    estimate_endogenous_threshold_cf,
    estimate_state_dependent_lp,
    estimate_threshold_panel,
    ols_fe_vcov,
)

CAPITAL_COORDS = {
    "USA": (38.9, -77.0), "CAN": (45.4, -75.7), "BRA": (-15.8, -47.9), "ARG": (-34.6, -58.4),
    "MEX": (19.4, -99.1), "COL": (4.7, -74.1), "GBR": (51.5, -0.1), "FRA": (48.9, 2.3),
    "DEU": (52.5, 13.4), "ESP": (40.4, -3.7), "ITA": (41.9, 12.5), "POL": (52.2, 21.0),
    "UKR": (50.4, 30.5), "IND": (28.6, 77.2), "CHN": (39.9, 116.4), "IDN": (-6.2, 106.8),
    "THA": (13.8, 100.5), "VNM": (21.0, 105.8), "PAK": (33.7, 73.1), "BGD": (23.8, 90.4),
    "PHL": (14.6, 121.0), "JPN": (35.7, 139.7), "KOR": (37.6, 127.0), "AUS": (-35.3, 149.1),
    "GHA": (5.6, -0.2), "NGA": (9.1, 7.5), "KEN": (-1.3, 36.8), "ZAF": (-25.7, 28.2),
    "ETH": (9.0, 38.7), "EGY": (30.0, 31.2), "MAR": (34.0, -6.8), "TZA": (-6.2, 35.7),
    "UGA": (0.3, 32.6), "SEN": (14.7, -17.4), "CIV": (6.8, -5.3), "TUR": (39.9, 32.9),
    "SAU": (24.7, 46.7), "PER": (-12.0, -77.0), "CHL": (-33.4, -70.7), "MYS": (3.1, 101.7),
    "NZL": (-41.3, 174.8), "NLD": (52.4, 4.9), "ROU": (44.4, 26.1), "HUN": (47.5, 19.0),
    "KAZ": (51.2, 71.4),
}


def main() -> None:
    csv_path = ROOT / "data" / "empirical" / "worldbank_macro_finance_panel.csv"
    raw = pd.read_csv(csv_path).sort_values(["country_iso3", "year"]).reset_index(drop=True)

    req = ["gross_cap_form_pct_gdp", "private_credit_pct_gdp", "gdp_growth_pct", "cpi_inflation_pct", "trade_pct_gdp"]
    raw["d_inv"] = raw.groupby("country_iso3")["gross_cap_form_pct_gdp"].diff()
    raw["growth_stress"] = -raw["gdp_growth_pct"]
    raw["infl_abs"] = np.abs(raw["cpi_inflation_pct"]).clip(0.0, 50.0)

    keep_iso = [
        iso for iso, g in raw.groupby("country_iso3")
        if g[req + ["d_inv"]].dropna().shape[0] >= 20 and iso in CAPITAL_COORDS
    ]
    df = raw[raw["country_iso3"].isin(keep_iso)].dropna(subset=req + ["d_inv"]).copy()
    df["unit_id"] = df["country_iso3"].astype(str)
    df["time_id"] = df["year"].astype("int64")
    df["y"] = (df["d_inv"] - df["d_inv"].mean()) / max(df["d_inv"].std(), 1e-9)

    df, _ = compute_compound_stress_index(df, ["growth_stress", "infl_abs"], tail_alpha=0.5, output_col="compound_index")
    c_min, c_max = df["private_credit_pct_gdp"].min(), df["private_credit_pct_gdp"].max()
    df["state_var"] = ((df["private_credit_pct_gdp"] - c_min) / max(c_max - c_min, 1e-9)).clip(0.01, 0.99)

    reg_sum = df.groupby(["region_id", "time_id"])["compound_index"].transform("sum")
    reg_cnt = df.groupby(["region_id", "time_id"])["compound_index"].transform("count")
    df["origin_shock"] = np.where(reg_cnt > 1, (reg_sum - df["compound_index"]) / (reg_cnt - 1), df["compound_index"])

    units = sorted(df["unit_id"].unique().tolist())
    coords_df = pd.DataFrame([{"unit_id": u, "lat": CAPITAL_COORDS[u][0], "lon": CAPITAL_COORDS[u][1]} for u in units])
    conley_w = build_conley_distance_kernel(coords_df, cutoff_km=3500.0, kernel="bartlett")
    # Ensure every unit has at least one neighbor via nearest-capital fallback if isolated
    connected = set(conley_w["target_id"].unique())
    if len(connected) < len(units):
        all_w = build_conley_distance_kernel(coords_df, cutoff_km=20000.0, kernel="bartlett")
        missing_u = set(units) - connected
        extra = all_w[all_w["target_id"].isin(missing_u)].sort_values("distance_km").groupby("target_id").head(2)
        conley_w = pd.concat([conley_w, extra], ignore_index=True)

    W_dense, _ = build_weights_sparse(conley_w, unit_ids=units, row_normalize=True)
    W_sym = 0.5 * (W_dense + W_dense.T)

    # Head-to-head estimators
    lin = ols_fe_vcov(df, y_col="y", x_cols=["compound_index"], vcov_type="cluster_unit")
    th = estimate_threshold_panel(df, n_grid=20, n_boot=39, seed=2026)
    tau_hat = float(th["tau_hat"])

    # Pooled Linear LP (h=0..4) for direct comparison with Bifurcated Conley-HAC LP
    lin_lp_rows = []
    work_lp = df.sort_values(["unit_id", "time_id"]).copy()
    work_lp["_y_lag1"] = work_lp.groupby("unit_id")["y"].shift(1)
    for h in range(5):
        work_lp[f"_yl_{h}"] = work_lp.groupby("unit_id")["y"].shift(-h)
        fit_h = ols_fe_vcov(work_lp, y_col=f"_yl_{h}", x_cols=["compound_index", "_y_lag1"], vcov_type="spatial_hac", W_sym=W_sym, unit_ids_order=units)
        lin_lp_rows.append({"horizon": h, "estimate": float(fit_h["beta"][0]), "se": float(fit_h["se"][0])})
    lin_lp = pd.DataFrame(lin_lp_rows)

    irf_conley, _ = estimate_state_dependent_lp(
        df,
        threshold=tau_hat,
        horizons=(0, 1, 2, 3, 4),
        vcov_type="spatial_hac",
        W_sym=W_sym,
        unit_ids_order=units,
        uniform_bands=True,
        n_boot=99,
        seed=2026,
    )
    cf = estimate_endogenous_threshold_cf(df, state_iv_col="origin_shock", tau=tau_hat)
    casc = estimate_cascading_spillover_iv(df, conley_w, tau=tau_hat, vcov="conley_hac")

    out_dir = ROOT / "outputs" / "macro_finance_case_study"
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    summary = {
        "n_countries": int(df["unit_id"].nunique()),
        "n_obs": int(len(df)),
        "year_min": int(df["time_id"].min()),
        "year_max": int(df["time_id"].max()),
        "tau_hat": tau_hat,
        "naive_twfe": {"beta": float(lin["beta"][0]), "se": float(lin["se"][0]), "p": float(lin["p_value"][0])},
        "threshold_panel": {"beta_low": float(th["beta_low"]), "se_low": float(th["se_low"]), "beta_high": float(th["beta_high"]), "se_high": float(th["se_high"]), "sup_f": float(th["sup_f"]), "boot_p": float(th["bootstrap_p_value"])},
        "control_function": cf,
        "cascading_iv": casc,
        "lp_h0_low": float(irf_conley[(irf_conley["horizon"] == 0) & (irf_conley["regime"] == "low_regime")]["estimate"].iloc[0]),
        "lp_h0_high": float(irf_conley[(irf_conley["horizon"] == 0) & (irf_conley["regime"] == "high_regime")]["estimate"].iloc[0]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rows_tex = [
        ("Naive Linear TWFE", "Pooled leverage", summary["naive_twfe"]["beta"], summary["naive_twfe"]["se"], summary["naive_twfe"]["p"]),
        ("Pooled Linear LP ($h=0$)", "Conley HAC", float(lin_lp.iloc[0]["estimate"]), float(lin_lp.iloc[0]["se"]), float("nan")),
        ("\\texttt{tippingtrace} Threshold", f"Low-Credit ($< {tau_hat:.3f}$)", th["beta_low"], th["se_low"], float("nan")),
        ("\\texttt{tippingtrace} Threshold", f"High-Credit ($\\ge {tau_hat:.3f}$)", th["beta_high"], th["se_high"], th["bootstrap_p_value"]),
        ("\\texttt{tippingtrace} Conley LP ($h=0$)", "High-Credit (Uniform Band)", summary["lp_h0_high"], float(irf_conley[(irf_conley["horizon"] == 0) & (irf_conley["regime"] == "high_regime")]["se"].iloc[0]), float("nan")),
        ("\\texttt{tippingtrace} Control Function", "High-Credit (Endog. Check)", cf["beta_high"], cf["se_high"], cf["cf_endogeneity_p"]),
        ("\\texttt{tippingtrace} Cascading IV", "Tipped Neighbor Contagion", casc["beta_spillover_tipped_amplification"], casc["se"]["spillover_tipped_amplification"], casc["p_value"]["spillover_tipped_amplification"]),
    ]
    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Macro-Financial Investment Tipping \& Geodesic Conley Contagion Comparison}",
        r"\label{tab:macro_comp}",
        r"\small",
        r"\begin{tabularx}{\textwidth}{L{4.8cm} Y r r r}",
        r"\toprule",
        r"Estimator & Regime / Specification & Estimate & SE & $p$ / Boot-$p$ \\",
        r"\midrule",
    ]
    for est, reg, b, se, p in rows_tex:
        p_str = "--" if not np.isfinite(p) else f"${p:.4f}$"
        tex.append(f"{est} & {reg} & ${b:+.4f}$ & ${se:.4f}$ & {p_str} \\\\")
    tex.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table}"])
    (out_dir / "tables" / "macro_finance_comparison.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # 2-panel figure with clean bottom-center legend
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300, facecolor="white")
    lo = irf_conley[irf_conley["regime"] == "low_regime"].sort_values("horizon")
    hi = irf_conley[irf_conley["regime"] == "high_regime"].sort_values("horizon")
    ax1.axhline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    ax1.plot(lin_lp["horizon"], lin_lp["estimate"], "--", color="#64748b", linewidth=1.6, label="Naive Linear LP")
    ax1.plot(lo["horizon"], lo["estimate"], "o-", color="#1f4e79", linewidth=1.9, label="Low-Credit Regime")
    ax1.fill_between(lo["horizon"], lo["ci_low_unif"], lo["ci_high_unif"], color="#1f4e79", alpha=0.12)
    ax1.plot(hi["horizon"], hi["estimate"], "s-", color="#b22222", linewidth=1.9, label="High-Credit Regime")
    ax1.fill_between(hi["horizon"], hi["ci_low_unif"], hi["ci_high_unif"], color="#b22222", alpha=0.14)
    ax1.set_xlabel("Horizon (Years after Macro Stress)")
    ax1.set_ylabel("Standardized Investment-Rate Response")
    ax1.set_title("A. Linear LP vs. Conley-HAC Tipping LP", fontweight="bold", fontsize=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)

    cats = ["Linear TWFE", "Thresh Low", "Thresh High", "CF High", "Cascading Spill."]
    vals = [summary["naive_twfe"]["beta"], th["beta_low"], th["beta_high"], cf["beta_high"], casc["beta_spillover_tipped_amplification"]]
    errs = [1.96 * summary["naive_twfe"]["se"], 1.96 * th["se_low"], 1.96 * th["se_high"], 1.96 * cf["se_high"], 1.96 * casc["se"]["spillover_tipped_amplification"]]
    bar_cols = ["#64748b", "#1f4e79", "#b22222", "#d97706", "#0f766e"]
    ax2.axhline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    ax2.bar(cats, vals, yerr=errs, color=bar_cols, capsize=3, width=0.52, alpha=0.9)
    ax2.set_ylabel("Investment Sensitivity (95% CI)")
    ax2.set_title("B. Cross-Estimator & Contagion Comparison", fontweight="bold", fontsize=10)
    ax2.tick_params(axis="x", labelsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(rect=[0.0, 0.06, 1.0, 1.0])
    fig.savefig(out_dir / "figures" / "macro_finance_comparison.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({"status": "ok", "n_countries": summary["n_countries"], "n_obs": summary["n_obs"], "tau_hat": tau_hat, "cf_endog_p": cf["cf_endogeneity_p"]}, indent=2))


if __name__ == "__main__":
    main()
