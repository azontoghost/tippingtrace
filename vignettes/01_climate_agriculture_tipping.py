"""Vignette 1: Climate-Agriculture Compound Heat-Drought-Price Tipping & Corridor Analysis."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

import numpy as np  # noqa: E402
from pytippingtrace import (  # noqa: E402
    compute_multihazard_vine_index,
    estimate_state_dependent_lp,
    estimate_strata_heterogeneity,
    evaluate_corridor_exceedance,
    export_irf_figure,
    fit_gpd_tail_margins,
    generate_benchmark_dataset,
    simulate_counterfactual_irf,
)


def main() -> None:
    out_dir = ROOT / "outputs" / "vignettes" / "01_climate_agriculture"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel, _ = generate_benchmark_dataset(n_units=40, n_periods=36, threshold=0.65, seed=2026)
    rng = np.random.default_rng(2026)
    # Add a 3rd agricultural price-spike hazard coupled to heat & drought
    panel["shock_3_price"] = 0.55 * panel["shock_1"] + 0.45 * panel["shock_2"] + rng.normal(0.0, 0.35, size=len(panel))

    gpd_heat = fit_gpd_tail_margins(panel["shock_1"], threshold_q=0.85)
    panel, vine_meta = compute_multihazard_vine_index(
        panel,
        shock_cols=["shock_1", "shock_2", "shock_3_price"],
        tail_alpha=0.55,
    )

    irf_df, _ = estimate_state_dependent_lp(
        panel,
        shock_col="compound_vine_index",
        threshold=0.65,
        horizons=(0, 1, 2, 3, 4),
        uniform_bands=True,
        n_boot=49,
        seed=2026,
    )
    strata = estimate_strata_heterogeneity(panel, strata_col="vuln_tier", shock_col="compound_vine_index")
    corridor = evaluate_corridor_exceedance(panel, outcome_col="y", lower_bound=0.0, strata_col="vuln_tier")
    cf_df, cf_meta = simulate_counterfactual_irf(irf_df, baseline_level=1.5, shock_size=0.4, lower_bound=0.0)

    export_irf_figure(irf_df, out_dir / "climate_ag_irf.pdf", title="Climate-Agriculture 3-Hazard Tipping IRF", run_id=str(panel["run_id"].iloc[0]))

    print(
        f"Vignette 1 OK | GPD xi={gpd_heat['shape_xi']:.3f} | vine_hub={vine_meta['vine_hub']} | "
        f"sup_t={irf_df['sup_t_crit'].iloc[0]:.2f} | corridor_exceed={corridor['overall_exceedance_rate']:.3f} | "
        f"strata_rows={len(strata)} | cf_res={cf_meta['max_conservation_residual']:.2e}"
    )


if __name__ == "__main__":
    main()
