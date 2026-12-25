"""Reproducible Monte Carlo benchmark comparing tippingtrace against naive baselines (R=60 replications)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from pytippingtrace.telecoupling import (
    _compute_network_exposure,
    build_weights_sparse,
    estimate_spillover_iv,
    recenter_shift_share_iv,
)
from pytippingtrace.tipping import (
    demean_twoway_fe,
    estimate_interactive_fe,
    estimate_threshold_panel,
    ols_fe_vcov,
)


def _metrics(estimates: np.ndarray, ses: np.ndarray, truth: float) -> dict[str, float]:
    bias = float(np.mean(estimates - truth))
    rmse = float(np.sqrt(np.mean((estimates - truth) ** 2)))
    lo = estimates - 1.96 * ses
    hi = estimates + 1.96 * ses
    cov = float(np.mean((truth >= lo) & (truth <= hi)))
    power = float(np.mean(np.abs(estimates / np.maximum(ses, 1e-12)) > 1.96))
    return {"bias": bias, "rmse": rmse, "coverage_95": cov, "power": power}


def run_monte_carlo(n_rep: int = 60, seed: int = 2026) -> dict[str, object]:
    rng = np.random.default_rng(seed)

    # Panel A: Regime-tipping DGP (N=24, T=18)
    n_u, n_t = 24, 18
    tau_true, b_low_true, b_high_true = 0.65, -0.15, -0.55
    twfe_est, twfe_se = [], []
    tt_est, tt_se = [], []

    for r in range(n_rep):
        u_fe = rng.normal(0.0, 0.3, n_u)
        t_fe = rng.normal(0.0, 0.1, n_t)
        rows = []
        for i in range(n_u):
            s_prev = 0.45 + 0.35 * (i % 3 == 0)
            for t in range(n_t):
                state = float(np.clip(0.50 * s_prev + rng.uniform(0.08, 0.55), 0.1, 0.98))
                shock = float(rng.normal(0.0, 1.0))
                slope = b_high_true if s_prev >= tau_true else b_low_true
                y = u_fe[i] + t_fe[t] + slope * shock + rng.normal(0.0, 0.14)
                rows.append({"unit_id": f"U{i:02d}", "time_id": t + 1, "y": y, "compound_index": shock, "state_var": state})
                s_prev = state
        df = pd.DataFrame(rows)
        lin = ols_fe_vcov(df, y_col="y", x_cols=["compound_index"], vcov_type="cluster_unit")
        twfe_est.append(float(lin["beta"][0]))
        twfe_se.append(float(lin["se"][0]))
        th = estimate_threshold_panel(df, n_grid=15, n_boot=0, seed=seed + r)
        tt_est.append(float(th["beta_high"]))
        tt_se.append(float(th["se_high"]))

    # Panel B: Network spillover + hub-centrality shift-share confounding DGP
    b_sp_true = -0.30
    naive_ols_est, naive_ols_se = [], []
    tt_iv_est, tt_iv_se = [], []
    ar_cov_hits = 0

    units = [f"U{i:02d}" for i in range(n_u)]
    w_rows = []
    for i in range(n_u):
        for j in range(n_u):
            if i != j and ((i + 1) % n_u == j or (i + 2) % n_u == j or j < 3):
                w_rows.append({"source_id": units[j], "target_id": units[i], "weight": 1.0 + 2.0 * (j < 3)})
    w_df = pd.DataFrame(w_rows)
    W, _ = build_weights_sparse(w_df, unit_ids=units, row_normalize=True)

    for r in range(n_rep):
        z = rng.normal(0.0, 1.0, (n_t, n_u))
        # Hub-correlated unobservable confounder shared across s and y
        hub_conf = np.array([1.0 if j < 3 else 0.0 for j in range(n_u)])
        common_shock = rng.normal(0.0, 1.0, (n_t, 1)) * hub_conf[None, :]
        u_err = rng.normal(0.0, 0.20, (n_t, n_u))
        s = 0.85 * z + 0.80 * common_shock + rng.normal(0.0, 0.30, (n_t, n_u))
        ws = s @ W.T
        y_mat = -0.25 * s + b_sp_true * ws + 0.65 * (common_shock @ W.T) + u_err
        rows = []
        for t in range(n_t):
            for i in range(n_u):
                rows.append({"unit_id": units[i], "time_id": t + 1, "y": float(y_mat[t, i]), "compound_index": float(s[t, i]), "origin_shock": float(z[t, i])})
        df_b = pd.DataFrame(rows)
        df_b["_wx"] = _compute_network_exposure(df_b, "compound_index", W, units, "unit_id", "time_id")
        ols_b = ols_fe_vcov(df_b, y_col="y", x_cols=["compound_index", "_wx"], vcov_type="cluster_unit")
        naive_ols_est.append(float(ols_b["beta"][1]))
        naive_ols_se.append(float(ols_b["se"][1]))

        rec = recenter_shift_share_iv(df_b, w_df, origin_iv_col="origin_shock", n_perm=19, seed=seed + r)
        df_b["origin_rec"] = rec["exposures"]["recentered_wz"]
        iv_b = estimate_spillover_iv(df_b, w_df, origin_iv_col="origin_shock", include_second_order=False)
        row_sp = iv_b["coef_diagnostics"].loc[iv_b["coef_diagnostics"]["term"] == "network_spillover_1"].iloc[0]
        tt_iv_est.append(float(row_sp["estimate"]))
        tt_iv_se.append(float(row_sp["se"]))
        ar = iv_b["anderson_rubin"]
        if np.isfinite(ar["ar_ci_low"]) and ar["ar_ci_low"] <= b_sp_true <= ar["ar_ci_high"]:
            ar_cov_hits += 1

    # Panel C: Interactive factor confounding DGP (lambda_i' f_t correlated with X)
    b_ife_true = -0.40
    std_twfe_est, std_twfe_se = [], []
    ife_est, ife_se = [], []

    for r in range(n_rep):
        lam = rng.normal(0.0, 1.0, (n_u, 2))
        fac = rng.normal(0.0, 1.0, (n_t, 2))
        lf = lam @ fac.T  # (n_u, n_t)
        x_mat = 0.75 * lf + rng.normal(0.0, 0.65, (n_u, n_t))
        y_mat = b_ife_true * x_mat + lf + rng.normal(0.0, 0.20, (n_u, n_t))
        rows = []
        for i in range(n_u):
            for t in range(n_t):
                rows.append({"unit_id": f"U{i:02d}", "time_id": t + 1, "y": float(y_mat[i, t]), "compound_index": float(x_mat[i, t])})
        df_c = pd.DataFrame(rows)
        lin_c = ols_fe_vcov(df_c, y_col="y", x_cols=["compound_index"], vcov_type="cluster_unit")
        std_twfe_est.append(float(lin_c["beta"][0]))
        std_twfe_se.append(float(lin_c["se"][0]))
        ife_c = estimate_interactive_fe(df_c, outcome_col="y", x_cols=["compound_index"], n_factors=2)
        ife_est.append(float(ife_c["beta"][0]))
        ife_se.append(float(ife_c["se"][0]))

    summary = {
        "n_replications": n_rep,
        "seed": seed,
        "panel_a_tipping": {
            "truth": b_high_true,
            "naive_twfe": _metrics(np.array(twfe_est), np.array(twfe_se), b_high_true),
            "tippingtrace_threshold": _metrics(np.array(tt_est), np.array(tt_se), b_high_true),
        },
        "panel_b_spillover": {
            "truth": b_sp_true,
            "naive_ols": _metrics(np.array(naive_ols_est), np.array(naive_ols_se), b_sp_true),
            "tippingtrace_2sls": _metrics(np.array(tt_iv_est), np.array(tt_iv_se), b_sp_true),
            "anderson_rubin_coverage_95": float(ar_cov_hits / max(n_rep, 1)),
        },
        "panel_c_interactive_fe": {
            "truth": b_ife_true,
            "standard_twfe": _metrics(np.array(std_twfe_est), np.array(std_twfe_se), b_ife_true),
            "tippingtrace_ife": _metrics(np.array(ife_est), np.array(ife_se), b_ife_true),
        },
    }

    out_json = ROOT / "outputs" / "monte_carlo_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export LaTeX table
    rows_tex = [
        ("DGP A: Post-Tipping ($\\beta_{\\text{high}} = -0.55$)", "Naive Linear TWFE", summary["panel_a_tipping"]["naive_twfe"]),
        ("DGP A: Post-Tipping ($\\beta_{\\text{high}} = -0.55$)", "\\texttt{tippingtrace} Threshold", summary["panel_a_tipping"]["tippingtrace_threshold"]),
        ("DGP B: Network Spillover ($\\gamma_1 = -0.30$)", "Naive Network OLS", summary["panel_b_spillover"]["naive_ols"]),
        ("DGP B: Network Spillover ($\\gamma_1 = -0.30$)", "\\texttt{tippingtrace} 2SLS IV", summary["panel_b_spillover"]["tippingtrace_2sls"]),
        ("DGP C: Factor Confounding ($\\beta = -0.40$)", "Standard TWFE", summary["panel_c_interactive_fe"]["standard_twfe"]),
        ("DGP C: Factor Confounding ($\\beta = -0.40$)", "\\texttt{tippingtrace} Interactive FE", summary["panel_c_interactive_fe"]["tippingtrace_ife"]),
    ]
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{Monte Carlo Performance Benchmark ($R={n_rep}$ Replications)}}",
        r"\label{tab:mc_bench}",
        r"\small",
        r"\begin{tabularx}{\textwidth}{Y L{4.2cm} r r r r}",
        r"\toprule",
        r"Data-Generating Process & Estimator & Bias & RMSE & 95\% Cov. & Power \\",
        r"\midrule",
    ]
    for dgp_lbl, est_lbl, m in rows_tex:
        tex_lines.append(
            f"{dgp_lbl} & {est_lbl} & ${m['bias']:+.4f}$ & ${m['rmse']:.4f}$ & ${m['coverage_95']*100:.1f}\\%$ & ${m['power']*100:.1f}\\%$ \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table}"])
    out_tex = ROOT / "outputs" / "tables" / "monte_carlo_benchmark.tex"
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_monte_carlo()
