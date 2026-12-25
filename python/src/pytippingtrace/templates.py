"""Domain workflow templates: climate-economy compounding, supply-chain contagion, and ecological thresholds."""

from __future__ import annotations

from typing import Any

from .benchmark import generate_benchmark_dataset
from .conservation import simulate_counterfactual_irf
from .distributional import estimate_strata_heterogeneity, evaluate_corridor_exceedance
from .falsification import run_lead_placebo, run_network_permutation_null
from .scalebridge import reconcile_multiscale
from .telecoupling import decompose_telecoupling_rebound, estimate_spillover_iv
from .tipping import (
    estimate_fragility_interaction,
    estimate_hysteresis_test,
    estimate_state_dependent_lp,
    estimate_threshold_panel,
)


def run_climate_economy_template(seed: int = 2026) -> dict[str, Any]:
    """Template 1: Climate-economy compounding (heat-drought compound stress, tipping LP, equity corridors)."""
    panel, weights = generate_benchmark_dataset(n_units=36, n_periods=32, threshold=0.65, seed=seed)
    irf_df, coef_df = estimate_state_dependent_lp(panel, threshold=0.65, horizons=(0, 1, 2, 3, 4))
    thresh = estimate_threshold_panel(panel, n_grid=20, n_boot=29, seed=seed)
    frag = estimate_fragility_interaction(panel)
    strata = estimate_strata_heterogeneity(panel, strata_col="vuln_tier")
    corridor = evaluate_corridor_exceedance(panel, outcome_col="y", lower_bound=-0.5, upper_bound=3.0)
    cf, cf_meta = simulate_counterfactual_irf(irf_df, baseline_level=1.5, shock_size=0.35, lower_bound=0.0)
    return {
        "template": "climate_economy_compounding",
        "irf_regimes": irf_df,
        "coef_diagnostics": coef_df,
        "threshold": thresh,
        "fragility_interaction": frag,
        "strata_heterogeneity": strata,
        "corridor_exceedance": corridor,
        "counterfactual": cf,
        "conservation_meta": cf_meta,
    }


def run_supply_chain_template(seed: int = 2027) -> dict[str, Any]:
    """Template 2: Supply-chain & trade contagion (upstream IV spillovers, rebound ledger, network null)."""
    panel, weights = generate_benchmark_dataset(n_units=36, n_periods=32, threshold=0.65, seed=seed)
    iv_res = estimate_spillover_iv(panel, weights, include_second_order=True)
    rebound = decompose_telecoupling_rebound(panel, weights, iv_res)
    net_null = run_network_permutation_null(panel, weights, n_perm=19, seed=seed)
    placebo = run_lead_placebo(panel, leads=(1, 2))
    return {
        "template": "supply_chain_contagion",
        "spillover_iv": iv_res,
        "rebound_decomposition": rebound,
        "network_null": net_null,
        "lead_placebo": placebo,
    }


def run_ecological_threshold_template(seed: int = 2028) -> dict[str, Any]:
    """Template 3: Ecological/land-system thresholds (smooth LSTR hysteresis, EWS, scalebridge MAUP)."""
    panel, weights = generate_benchmark_dataset(n_units=36, n_periods=32, threshold=0.65, seed=seed)
    irf_smooth, _ = estimate_state_dependent_lp(panel, threshold=0.65, smooth=True, gamma=12.0, horizons=(0, 1, 2, 3))
    hyst = estimate_hysteresis_test(panel, threshold=0.65)
    scale = reconcile_multiscale(panel, spatial_levels=("unit_id", "region_id"), temporal_windows=(1, 2, 4))
    return {
        "template": "ecological_land_thresholds",
        "irf_smooth": irf_smooth,
        "hysteresis": hyst,
        "scalebridge": scale,
    }
