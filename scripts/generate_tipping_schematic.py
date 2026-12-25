"""Generate a 300-DPI publication schematic of tipping-point dynamics and methodological challenges."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#94a3b8",
            "axes.linewidth": 0.85,
            "figure.facecolor": "#ffffff",
            "mathtext.fontset": "stix",
            "axes.facecolor": "#ffffff",
        }
    )

    fig = plt.figure(figsize=(12.2, 6.9), dpi=300, facecolor="#ffffff")

    # Header band with generous headroom
    ax_hdr = fig.add_axes([0.04, 0.86, 0.92, 0.12])
    ax_hdr.set_xlim(0.0, 1.0)
    ax_hdr.set_ylim(0.0, 1.0)
    ax_hdr.axis("off")
    ax_hdr.text(0.0, 0.84, "CONCEPTUAL & ECONOMETRIC FRAMEWORK", fontsize=8.5, fontweight="bold", color="#9a7332")
    ax_hdr.text(
        0.0,
        0.44,
        "Anatomy of a Regime Tipping Point and Methodological Challenges",
        fontsize=15.5,
        fontweight="bold",
        fontfamily="DejaVu Serif",
        color="#0f172a",
    )
    ax_hdr.plot([0.0, 1.0], [0.24, 0.24], color="#b08d57", linewidth=1.0, clip_on=False)
    ax_hdr.text(
        0.0,
        0.02,
        "Fold bifurcation, critical slowing down, hysteresis, and how tippingtrace resolves standard linear-panel biases",
        fontsize=9.0,
        color="#475569",
    )

    # Panel A: Bifurcation, EWS, Collapse, Hysteresis, and Naive Linear TWFE Bias
    ax_a = fig.add_axes([0.06, 0.22, 0.43, 0.56])
    ax_a.set_facecolor("#ffffff")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(True, linestyle=":", color="#e2e8f0", alpha=0.8)

    # Parametric fold curve: x = r - r^3 (scaled to [0.1, 0.95]), y = system state
    # Upper stable branch: z in [0.10, 0.68], lower degraded branch: z in [0.35, 0.92]
    x_upper = np.linspace(0.10, 0.68, 180)
    y_upper = 0.84 - 0.12 * ((x_upper - 0.10) / 0.58) ** 1.7 - 0.08 * np.maximum(0.0, (x_upper - 0.45) / 0.23) ** 2

    x_unstable = np.linspace(0.35, 0.68, 100)
    y_unstable = 0.31 + 0.33 * np.clip(1.0 - (x_unstable - 0.35) / 0.33, 0.0, 1.0) ** 0.85

    x_lower = np.linspace(0.35, 0.94, 180)
    y_lower = 0.31 - 0.16 * ((x_lower - 0.35) / 0.59) ** 0.75

    # Pre-tipping fragile zone shading [tau_1=0.45, tau_2=0.68]
    ax_a.axvspan(0.45, 0.68, color="#fef3c7", alpha=0.55, zorder=0)
    ax_a.axvline(0.45, color="#b07d2b", linestyle=":", linewidth=1.1, zorder=1)
    ax_a.axvline(0.68, color="#9f1d35", linestyle="--", linewidth=1.2, zorder=1)
    ax_a.axvline(0.35, color="#0f766e", linestyle=":", linewidth=1.1, zorder=1)

    # Plot branches
    ax_a.plot(x_upper, y_upper, color="#1d4e89", linewidth=2.6, label="Stable / Pre-Tipping Basin", zorder=3)
    ax_a.plot(x_unstable, y_unstable, color="#64748b", linestyle="--", linewidth=1.4, label="Unstable Saddle Boundary", zorder=2)
    ax_a.plot(x_lower, y_lower, color="#9f1d35", linewidth=2.6, label="Degraded / Post-Tipping Basin", zorder=3)

    # Naive Linear TWFE pooled line
    x_lin = np.array([0.12, 0.92])
    y_lin = np.array([0.78, 0.22])
    ax_a.plot(x_lin, y_lin, color="#6b3fa0", linestyle="-.", linewidth=1.9, label="Naive Linear TWFE (Misses Cliff)", zorder=3)

    # Tipping point marker (tau_2) and collapse arrow
    ax_a.plot(0.68, y_upper[-1], "o", color="#9f1d35", markerfacecolor="#ffffff", markeredgewidth=2.0, markersize=7.5, zorder=5)
    ax_a.annotate(
        "",
        xy=(0.68, y_lower[np.argmin(np.abs(x_lower - 0.68))] + 0.025),
        xytext=(0.68, y_upper[-1] - 0.025),
        arrowprops=dict(arrowstyle="->", color="#9f1d35", lw=2.0, shrinkA=0, shrinkB=0),
        zorder=4,
    )

    # Recovery / Hysteresis return arrow at tau_rec = 0.35
    ax_a.plot(0.35, y_lower[0], "s", color="#0f766e", markerfacecolor="#ffffff", markeredgewidth=1.8, markersize=6.5, zorder=5)
    ax_a.annotate(
        "",
        xy=(0.35, y_upper[np.argmin(np.abs(x_upper - 0.35))] - 0.025),
        xytext=(0.35, y_lower[0] + 0.025),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.7, ls="--", shrinkA=0, shrinkB=0),
        zorder=4,
    )

    # Direct annotations with crisp white halos
    halo = dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none", alpha=0.88)
    ax_a.text(0.21, 0.87, "Calm basin\n($z_{i,t-1} < \\tau_1$)", fontsize=8.0, color="#1d4e89", fontweight="bold", ha="center", bbox=halo)
    ax_a.text(0.565, 0.88, "Fragile EWS zone\n(rising $\\hat{\\rho}_1$, $\\hat{\\sigma}^2$)", fontsize=7.8, color="#9a7332", fontweight="bold", ha="center", bbox=halo)
    ax_a.text(0.715, 0.65, "Tipping point\n($z_{i,t-1} = \\tau_2$)\nsudden collapse", fontsize=7.8, color="#9f1d35", fontweight="bold", ha="left", bbox=halo)
    ax_a.text(0.50, 0.115, "Hysteresis loop\n(recovery needs $z_{i,t-1} < \\tau_{\\mathrm{rec}}$)", fontsize=7.4, color="#0f766e", fontweight="bold", ha="center", bbox=halo)

    ax_a.set_xticks([0.2, 0.35, 0.45, 0.68, 0.8])
    ax_a.set_xticklabels(["0.2", r"$\tau_{\mathrm{rec}}$", r"$\tau_1$", r"$\tau_2$", "0.8"], fontsize=9.5)
    ax_a.set_xlim(0.06, 0.98)
    ax_a.set_ylim(0.06, 0.98)
    ax_a.set_xlabel("Lagged cumulative stress / state driver, $z_{i,t-1}$", fontsize=9.0, color="#0f172a")
    ax_a.set_ylabel("System outcome / resilience, $y_{it}$", fontsize=9.0, color="#0f172a")
    ax_a.set_title("A. Nonlinear Tipping, EWS & Hysteresis vs. Linear TWFE", loc="left", fontsize=10.5, fontweight="bold", fontfamily="DejaVu Serif", color="#0f172a", pad=8)

    ax_a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#d6d3cb",
        fontsize=7.6,
    )

    # Panel B: 5 Core Methodological Challenges & tippingtrace Solutions
    ax_b = fig.add_axes([0.53, 0.10, 0.44, 0.68])
    ax_b.axis("off")
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.text(
        0.0,
        0.98,
        "B. Core Methodological Challenges & tippingtrace Solutions",
        fontsize=10.5,
        fontweight="bold",
        fontfamily="DejaVu Serif",
        color="#0f172a",
        va="top",
    )

    cards = [
        (
            "1. Compound Tail Dependence",
            "Additive indices understate concurrent extremes.",
            "GPD tail margins, Clayton/Gumbel copulas & 3+ hazard C-vine.",
            "#1d4e89",
        ),
        (
            "2. Endogenous Thresholds & Latent Factors",
            "Contemporaneous state feedback & global factor confounding.",
            "Strict-lag EWS, ordered multi-threshold, CF screen & Bai SVD IFE.",
            "#9a7332",
        ),
        (
            "3. Staggered Crossing & Inference Distortion",
            "Forbidden-comparison TWFE bias & pointwise IRF anti-conservatism.",
            "Clean-cohort staggered hysteresis & wild-bootstrap sup-t bands.",
            "#0f766e",
        ),
        (
            "4. Hub Centrality, Weak IV & Rebound Leakage",
            "Spurious network spillovers & un-conserved behavioral offsets.",
            "BHJ recentering, Conley HAC, 3-language AR CI & conservation ledger.",
            "#9f1d35",
        ),
        (
            "5. Cross-Scale MAUP, Big Data & Polyglot Drift",
            "Resolution sensitivity, terabyte grids & Python/R/Stata discrepancies.",
            "scalebridge MAUP, GPU/Dask streaming & Bayesian priors.",
            "#6b3fa0",
        ),
    ]

    y_top = 0.89
    card_h = 0.155
    gap = 0.025
    for idx, (title, challenge, solution, accent) in enumerate(cards):
        y0 = y_top - idx * (card_h + gap) - card_h
        box = FancyBboxPatch(
            (0.0, y0),
            0.99,
            card_h,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor="#f9f8f4",
            edgecolor="#d6d3cb",
            linewidth=0.9,
        )
        ax_b.add_patch(box)
        # Left accent bar
        ax_b.plot([0.012, 0.012], [y0 + 0.015, y0 + card_h - 0.015], color=accent, linewidth=3.2, solid_capstyle="round")
        ax_b.text(0.036, y0 + card_h - 0.035, title, fontsize=8.8, fontweight="bold", color="#0f172a", va="center")
        ax_b.text(0.036, y0 + card_h * 0.45, f"Challenge: {challenge}", fontsize=7.6, color="#475569", va="center")
        ax_b.text(0.036, y0 + 0.028, f"Solution:  {solution}", fontsize=7.6, fontweight="bold", color=accent, va="center")

    fig.text(
        0.04,
        0.008,
        "tippingtrace v2.1.0 | Conceptual bifurcation geometry (Panel A) mapped to parity-certified econometric estimators (Panel B).",
        fontsize=7.5,
        color="#64748b",
    )

    out_dir = ROOT / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "tipping_methodology_schematic.pdf"
    png_path = out_dir / "tipping_methodology_schematic.png"
    fig.savefig(pdf_path, dpi=300, facecolor="#ffffff")
    fig.savefig(png_path, dpi=300, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
