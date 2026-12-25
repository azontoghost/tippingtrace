"""Layer 3: Publication-grade LaTeX table export and clean editorial IRF figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def export_latex_table(
    df: pd.DataFrame,
    out_path: str | Path,
    caption: str = "TippingTrace Estimation Results",
    label: str = "tab:tippingtrace",
    run_id: str = "",
) -> Path:
    """Export a clean booktabs LaTeX table stamped with run_id provenance."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(df.columns)
    col_spec = "l" + "r" * max(len(cols) - 1, 0)

    def _esc(val: object) -> str:
        s = f"{val:.4f}" if isinstance(val, float) else str(val)
        return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(_esc(c) for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(_esc(row[c]) for c in cols) + " \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            f"\\\\[2pt]\\footnotesize{{Provenance run ID: \\texttt{{{run_id or 'unspecified'}}}.}}",
            "\\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def export_irf_figure(
    irf_df: pd.DataFrame,
    out_path: str | Path,
    title: str = "State-Dependent Impulse Response Functions",
    run_id: str = "",
) -> Path:
    """Render a crisp white-background two-regime IRF chart with 95% confidence bands."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300, facecolor="white")
    ax.set_facecolor("white")

    palette = {"low_regime": "#1f4e79", "high_regime": "#b22222"}
    labels = {"low_regime": "Low-Fragility / Pre-Tipping Regime", "high_regime": "High-Fragility / Post-Tipping Regime"}

    for regime, grp in irf_df.groupby("regime", sort=False):
        g = grp.sort_values("horizon")
        color = palette.get(str(regime), "#333333")
        lbl = labels.get(str(regime), str(regime))
        ax.plot(g["horizon"], g["estimate"], marker="o", linewidth=2.0, color=color, label=lbl)
        ax.fill_between(g["horizon"], g["ci_low"], g["ci_high"], color=color, alpha=0.14)

    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Horizon (periods after shock)", fontsize=10)
    ax.set_ylabel("Outcome Response", fontsize=10)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45, color="#cccccc")
    ax.legend(frameon=False, fontsize=9, loc="best")
    if run_id:
        fig.text(0.01, 0.01, f"Run ID: {run_id}", fontsize=7.5, color="#666666")

    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def export_threshold_profile_figure(
    profile_df: pd.DataFrame,
    tau_hat: float,
    out_path: str | Path,
    run_id: str = "",
) -> Path:
    """Plot profile SSR across candidate thresholds highlighting tau_hat."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=300, facecolor="white")
    ax.set_facecolor("white")
    p = profile_df.sort_values("tau")
    ax.plot(p["tau"], p["ssr"], marker="o", markersize=4, color="#1f4e79", linewidth=1.8)
    ax.axvline(tau_hat, color="#b22222", linestyle="--", linewidth=1.5, label=f"Estimated threshold = {tau_hat:.3f}")
    ax.set_xlabel("Candidate Threshold (Lagged State)")
    ax.set_ylabel("Residual Sum of Squares (SSR)")
    ax.set_title("Threshold Profile Likelihood / SSR Search", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(frameon=False, fontsize=9)
    if run_id:
        fig.text(0.01, 0.01, f"Run ID: {run_id}", fontsize=7.5, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def export_ews_trajectory_figure(
    panel_df: pd.DataFrame,
    unit_id: str,
    threshold: float,
    out_path: str | Path,
    run_id: str = "",
) -> Path:
    """Plot state variable and lagged EWS rolling AR(1) / fragility trajectory for a representative unit."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sub = panel_df[panel_df["unit_id"].astype(str) == str(unit_id)].sort_values("time_id")
    fig, ax1 = plt.subplots(figsize=(7.0, 4.0), dpi=300, facecolor="white")
    ax1.set_facecolor("white")
    ax1.plot(sub["time_id"], sub["state_var"], color="#1f4e79", linewidth=2.0, label="State Trajectory")
    ax1.axhline(threshold, color="#b22222", linestyle="--", linewidth=1.2, label=f"Tipping Threshold ({threshold:.2f})")
    ax1.set_xlabel("Time Period")
    ax1.set_ylabel("System State", color="#1f4e79")
    ax1.spines["top"].set_visible(False)

    ax2 = ax1.twinx()
    ews_col = "rolling_ar1" if "rolling_ar1" in sub.columns else "fragility_index"
    ax2.plot(sub["time_id"], sub[ews_col], color="#d97706", linestyle="-.", linewidth=1.6, label=f"EWS ({ews_col})")
    ax2.set_ylabel("Pre-Shock EWS Indicator", color="#d97706")
    ax2.spines["top"].set_visible(False)

    ax1.set_title(f"Early-Warning Critical Slowing Down ({unit_id})", fontweight="bold")
    lines1, lbl1 = ax1.get_legend_handles_labels()
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        lbl1 + lbl2,
        frameon=False,
        fontsize=8.2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
    )
    if run_id:
        fig.text(0.01, 0.01, f"Run ID: {run_id}", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 1.0])
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def export_rebound_waterfall_figure(
    rebound_summary: dict[str, float],
    out_path: str | Path,
    run_id: str = "",
) -> Path:
    """Plot Dual-Ledger Spillover & Rebound Decomposition bars."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = float(rebound_summary.get("mean_direct", 0.0))
    n = float(rebound_summary.get("mean_network_propagation", 0.0))
    r = float(rebound_summary.get("mean_rebound_leakage", 0.0))
    tot = d + n + r

    labels = ["Direct Own\nEffect", "Network\nPropagation", "Rebound /\nLeakage", "Total\nReconciled"]
    vals = [d, n, r, tot]
    colors = ["#1f4e79", "#2e7d32", "#d97706", "#374151"]

    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=300, facecolor="white")
    ax.set_facecolor("white")
    bars = ax.bar(labels, vals, color=colors, width=0.52)
    ax.axhline(0.0, color="#555555", linewidth=1.0)
    for bar, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        offset = 0.02 if v >= 0 else -0.02
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + offset, f"{v:.3f}", ha="center", va=va, fontsize=8.5)
    ax.set_ylabel("Mean Outcome Decomposition")
    ax.set_title("Dual-Ledger Spillover & Rebound Decomposition", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    if run_id:
        fig.text(0.01, 0.01, f"Run ID: {run_id}", fontsize=7.5, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def export_scalebridge_figure(
    curve_df: pd.DataFrame,
    out_path: str | Path,
    run_id: str = "",
) -> Path:
    """Plot multi-resolution MAUP and temporal-window sensitivity curve."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=300, facecolor="white")
    ax.set_facecolor("white")
    palette = ["#1f4e79", "#b22222", "#2e7d32"]
    for idx, (sp, grp) in enumerate(curve_df.groupby("spatial_level", sort=False)):
        g = grp.sort_values("temporal_window")
        c = palette[idx % len(palette)]
        ax.errorbar(
            g["temporal_window"],
            g["elasticity"],
            yerr=1.96 * g["se"],
            marker="o",
            capsize=4,
            color=c,
            linewidth=1.8,
            label=f"Spatial level: {sp}",
        )
    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Temporal Aggregation Window (periods)")
    ax.set_ylabel("Estimated Shock Elasticity")
    ax.set_title("Multi-Scale Sensitivity Curve (scalebridge)", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(frameon=False, fontsize=9)
    if run_id:
        fig.text(0.01, 0.01, f"Run ID: {run_id}", fontsize=7.5, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def export_permutation_null_figure(
    null_result: dict[str, object],
    out_path: str | Path,
    run_id: str = "",
) -> Path:
    """Plot empirical permuted-network null histogram vs observed spillover coefficient."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=300, facecolor="white")
    ax.set_facecolor("white")
    dist = null_result["null_distribution"]
    obs = float(null_result["observed_spillover"])
    emp_p = float(null_result["empirical_p_value"])
    ax.hist(dist, bins=15, color="#9fb3c8", edgecolor="#ffffff", alpha=0.85, label="Permuted-Network Null")
    ax.axvline(obs, color="#b22222", linestyle="--", linewidth=2.0, label=f"Observed ({obs:.3f}, p={emp_p:.3f})")
    ax.set_xlabel("Estimated 1st-Order Network Spillover")
    ax.set_ylabel("Frequency")
    ax.set_title("Network Rewiring Falsification Null Distribution", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    if run_id:
        fig.text(0.01, 0.01, f"Run ID: {run_id}", fontsize=7.5, color="#666666")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path
