"""Declarative YAML/JSON study specification runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .benchmark import generate_benchmark_dataset
from .contract import InvariantLedger, write_contract_parquet
from .distributional import evaluate_corridor_exceedance
from .falsification import run_lead_placebo, run_network_permutation_null
from .scalebridge import reconcile_multiscale
from .scorecard import generate_referee_scorecard, generate_replication_badge
from .appendix import generate_online_appendix
from .synthesis import (
    export_ews_trajectory_figure,
    export_irf_figure,
    export_latex_table,
    export_permutation_null_figure,
    export_rebound_waterfall_figure,
    export_scalebridge_figure,
    export_threshold_profile_figure,
)
from .telecoupling import decompose_telecoupling_rebound, estimate_spillover_iv
from .tipping import (
    estimate_hysteresis_test,
    estimate_staggered_hysteresis,
    estimate_state_dependent_lp,
    estimate_threshold_panel,
)


def load_study_spec(spec_path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON study specification file."""
    path = Path(spec_path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def run_study_spec(spec_path: str | Path, out_dir: str | Path | None = None) -> dict[str, Any]:
    """Execute a declarative tippingtrace study workflow end-to-end."""
    spec = load_study_spec(spec_path)
    spec_p = Path(spec_path)
    dest = Path(out_dir) if out_dir is not None else Path(spec.get("output_dir", spec_p.parent.parent / "outputs" / "spec_run"))
    dest.mkdir(parents=True, exist_ok=True)

    data_cfg = spec.get("data", {})
    seed = int(data_cfg.get("seed", 2026))
    threshold = float(spec.get("tipping", {}).get("threshold", 0.65))
    horizons = tuple(int(h) for h in spec.get("tipping", {}).get("horizons", [0, 1, 2, 3, 4]))

    panel, weights = generate_benchmark_dataset(
        n_units=int(data_cfg.get("n_units", 40)),
        n_periods=int(data_cfg.get("n_periods", 36)),
        threshold=threshold,
        seed=seed,
    )
    run_id = str(panel["run_id"].iloc[0])
    manifest_path = dest / "manifest.json"
    write_contract_parquet(
        panel,
        dest / "panel_compound.parquet",
        "panel_compound",
        metadata={"crs": "EPSG:4326", "spatial_scale": "unit", "temporal_cadence": "annual", "run_id": run_id},
        manifest_path=manifest_path,
    )
    write_contract_parquet(weights, dest / "weights_sparse.parquet", "weights_sparse", metadata={"run_id": run_id}, manifest_path=manifest_path)

    # Estimators
    lp_irf, lp_coef = estimate_state_dependent_lp(
        panel,
        threshold=threshold,
        horizons=horizons,
        uniform_bands=bool(spec.get("tipping", {}).get("uniform_bands", True)),
        n_boot=int(spec.get("tipping", {}).get("n_boot", 49)),
        seed=seed,
        run_id=run_id,
    )
    th = estimate_threshold_panel(panel, n_grid=15, n_boot=19, seed=seed)
    hyst = estimate_hysteresis_test(panel, threshold=threshold)
    stagg = estimate_staggered_hysteresis(panel, threshold=threshold)
    iv_res = estimate_spillover_iv(panel, weights, include_second_order=True, run_id=run_id)
    reb = decompose_telecoupling_rebound(panel, weights, iv_res, conservation_target=0.0)
    sb = reconcile_multiscale(panel, spatial_levels=("unit_id", "region_id"), temporal_windows=(1, 2, 4))
    placebo = run_lead_placebo(panel, leads=(1, 2))
    net_null = run_network_permutation_null(panel, weights, n_perm=19, seed=seed)
    corr = evaluate_corridor_exceedance(panel, outcome_col="y", lower_bound=0.0)

    # Figures, tables, scorecard, badge
    fig_dir = dest / "figures"
    export_irf_figure(lp_irf, fig_dir / "irf_regimes.pdf", run_id=run_id)
    export_threshold_profile_figure(th["profile"], th["tau_hat"], fig_dir / "threshold_profile.pdf", run_id=run_id)
    export_ews_trajectory_figure(panel, str(panel["unit_id"].iloc[0]), threshold, fig_dir / "ews_trajectory.pdf", run_id=run_id)
    export_rebound_waterfall_figure(reb["summary"], fig_dir / "rebound_waterfall.pdf", run_id=run_id)
    export_scalebridge_figure(sb["sensitivity_curve"], fig_dir / "scalebridge_curve.pdf", run_id=run_id)
    export_permutation_null_figure(net_null, fig_dir / "permutation_null.pdf", run_id=run_id)
    export_latex_table(lp_irf, dest / "tables" / "irf_summary.tex", run_id=run_id)

    audit = {
        "run_id": run_id,
        "first_stage_f": iv_res["first_stage_f"],
        "moran_i": iv_res["moran_i"],
        "spatial_confound_flag": iv_res["spatial_confound_flag"],
        "collider_risk_flag": iv_res["collider_risk_flag"],
        "placebo_passed": bool(placebo["placebo_passed"].all()),
        "network_null_p": net_null["empirical_p_value"],
        "conservation_residual": reb["summary"]["conservation_residual"],
        "scalebridge_cv": sb["elasticity_cv"],
    }
    scorecard_html, scorecard_md = generate_referee_scorecard(audit, dest / "scorecard.html", dest / "scorecard.md", run_id=run_id)
    badge_svg = generate_replication_badge(dest / "tippingtrace_badge.svg", run_id=run_id, max_parity_diff=1e-14)
    appendix_tex = generate_online_appendix(dest, summary_dict=audit, run_id=run_id)

    ledger = InvariantLedger.load_or_create(manifest_path, run_id=run_id, random_seed=seed)
    ledger.log_command(f"tippingtrace run-spec {spec_p.name}", language="python")
    ledger.record_invariant("rebound_conservation", reb["summary"]["conservation_residual"] < 1e-8, reb["summary"]["conservation_residual"], 1e-8)
    ledger.save()

    return {
        "status": "ok",
        "run_id": run_id,
        "output_dir": str(dest),
        "scorecard_html": str(scorecard_html),
        "scorecard_md": str(scorecard_md) if scorecard_md else None,
        "badge_svg": str(badge_svg),
        "online_appendix_tex": str(appendix_tex),
        "corridor_exceedance_rate": corr["overall_exceedance_rate"],
        "staggered_mean_post_att": stagg["mean_post_att"],
        "hysteresis_post_crossing": hyst["beta_post_crossing"],
    }
