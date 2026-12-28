"""pytippingtrace: Causal Compound-Risk, Regime-Tipping, and Telecoupled Spillover Econometrics."""

from .contract import (
    SCHEMA_VERSION,
    InvariantLedger,
    compute_run_id,
    load_contract,
    read_contract_parquet,
    validate_contract_df,
    write_contract_parquet,
)
from .compound import (
    align_gridded_to_panel,
    compute_compound_stress_index,
    compute_multihazard_vine_index,
    fit_bivariate_copula_tail,
    fit_gpd_tail_margins,
    probability_integral_transform,
)
from .ews import compute_ews_fragility
from .tipping import (
    compute_uniform_irf_bands,
    demean_twoway_fe,
    estimate_endogenous_threshold_cf,
    estimate_fragility_interaction,
    estimate_hysteresis_test,
    estimate_interactive_fe,
    estimate_multithreshold_panel,
    estimate_staggered_hysteresis,
    estimate_state_dependent_lp,
    estimate_threshold_panel,
    ols_fe_vcov,
)
from .telecoupling import (
    build_conley_distance_kernel,
    build_multiplex_weights,
    build_weights_sparse,
    compute_anderson_rubin_ci,
    decompose_telecoupling_rebound,
    estimate_cascading_spillover_iv,
    estimate_spillover_iv,
    recenter_shift_share_iv,
)
from .conservation import (
    enforce_flow_conservation,
    enforce_nonnegativity,
    enforce_transition_matrix,
    project_simplex_bounded,
    simulate_counterfactual_irf,
    simulate_policy_markov_counterfactual,
)
from .distributional import (
    estimate_quantile_heterogeneity,
    estimate_strata_heterogeneity,
    evaluate_corridor_exceedance,
)
from .scalebridge import reconcile_multiscale
from .falsification import (
    run_lead_placebo,
    run_network_permutation_null,
    run_spatial_surrogate_null,
)
from .benchmark import generate_benchmark_dataset
from .templates import (
    run_climate_economy_template,
    run_ecological_threshold_template,
    run_supply_chain_template,
)
from .synthesis import (
    export_ews_trajectory_figure,
    export_irf_figure,
    export_latex_table,
    export_permutation_null_figure,
    export_rebound_waterfall_figure,
    export_scalebridge_figure,
    export_threshold_profile_figure,
)
from .scorecard import generate_referee_scorecard, generate_replication_badge
from .spec import load_study_spec, run_study_spec
from .dml import estimate_dml_tipping_fe

__doi__ = "10.5281/zenodo.25643126"


def citation() -> str:
    """Return the Zenodo citation and BibTeX entry for tippingtrace."""
    return (
        "Sarkodie, S. A. (2026). tippingtrace: Polyglot Causal Compound-Risk, "
        "Regime-Tipping, and Telecoupled Spillover Econometrics (v2.1.1). "
        "Zenodo. https://doi.org/10.5281/zenodo.25643126\n\n"
        "@software{sarkodie2026tippingtrace,\n"
        "  author    = {Sarkodie, Samuel Asumadu},\n"
        "  title     = {tippingtrace: Polyglot Causal Compound-Risk, Regime-Tipping, and Telecoupled Spillover Econometrics},\n"
        "  year      = {2026},\n"
        "  version   = {2.1.1},\n"
        "  publisher = {Zenodo},\n"
        "  doi       = {10.5281/zenodo.25643126},\n"
        "  url       = {https://doi.org/10.5281/zenodo.25643126}\n"
        "}"
    )
from .streaming import stream_parquet_compound_index
from .display import TippingTraceResult
from .appendix import generate_online_appendix
from .scaffold import scaffold_project
from .policy_brief import generate_policy_brief
from .distributed import (
    detect_compute_backends,
    estimate_out_of_core_fe_lp,
    get_array_backend,
    process_reanalysis_out_of_core,
)
from .bayesian import estimate_bayesian_hierarchical_tipping

__version__ = "2.1.1"

__all__ = [
    "SCHEMA_VERSION",
    "InvariantLedger",
    "compute_run_id",
    "load_contract",
    "read_contract_parquet",
    "validate_contract_df",
    "write_contract_parquet",
    "align_gridded_to_panel",
    "compute_compound_stress_index",
    "compute_multihazard_vine_index",
    "fit_bivariate_copula_tail",
    "fit_gpd_tail_margins",
    "probability_integral_transform",
    "compute_ews_fragility",
    "compute_uniform_irf_bands",
    "demean_twoway_fe",
    "ols_fe_vcov",
    "estimate_state_dependent_lp",
    "estimate_threshold_panel",
    "estimate_hysteresis_test",
    "estimate_staggered_hysteresis",
    "estimate_fragility_interaction",
    "estimate_multithreshold_panel",
    "estimate_interactive_fe",
    "estimate_endogenous_threshold_cf",
    "build_weights_sparse",
    "build_conley_distance_kernel",
    "build_multiplex_weights",
    "compute_anderson_rubin_ci",
    "estimate_spillover_iv",
    "estimate_cascading_spillover_iv",
    "recenter_shift_share_iv",
    "decompose_telecoupling_rebound",
    "project_simplex_bounded",
    "enforce_nonnegativity",
    "enforce_flow_conservation",
    "enforce_transition_matrix",
    "simulate_counterfactual_irf",
    "simulate_policy_markov_counterfactual",
    "estimate_dml_tipping_fe",
    "stream_parquet_compound_index",
    "TippingTraceResult",
    "generate_online_appendix",
    "scaffold_project",
    "generate_policy_brief",
    "detect_compute_backends",
    "get_array_backend",
    "process_reanalysis_out_of_core",
    "estimate_out_of_core_fe_lp",
    "estimate_bayesian_hierarchical_tipping",
    "estimate_quantile_heterogeneity",
    "estimate_strata_heterogeneity",
    "evaluate_corridor_exceedance",
    "reconcile_multiscale",
    "run_lead_placebo",
    "run_network_permutation_null",
    "run_spatial_surrogate_null",
    "generate_benchmark_dataset",
    "run_climate_economy_template",
    "run_supply_chain_template",
    "run_ecological_threshold_template",
    "export_latex_table",
    "export_irf_figure",
    "export_threshold_profile_figure",
    "export_ews_trajectory_figure",
    "export_rebound_waterfall_figure",
    "export_scalebridge_figure",
    "export_permutation_null_figure",
    "generate_referee_scorecard",
    "generate_replication_badge",
    "load_study_spec",
    "run_study_spec",
    "__doi__",
    "citation",
]
