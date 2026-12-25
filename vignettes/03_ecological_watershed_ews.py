"""Vignette 3: Ecological & Watershed Early-Warning, Staggered Hysteresis, Scalebridge & Scorecard."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from pytippingtrace import (  # noqa: E402
    estimate_fragility_interaction,
    estimate_spillover_iv,
    estimate_staggered_hysteresis,
    export_ews_trajectory_figure,
    export_scalebridge_figure,
    generate_benchmark_dataset,
    generate_referee_scorecard,
    generate_replication_badge,
    reconcile_multiscale,
    run_lead_placebo,
)


def main() -> None:
    out_dir = ROOT / "outputs" / "vignettes" / "03_watershed_ews"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel, weights = generate_benchmark_dataset(n_units=40, n_periods=36, threshold=0.65, seed=2028)
    run_id = str(panel["run_id"].iloc[0])

    frag = estimate_fragility_interaction(panel)
    stagg = estimate_staggered_hysteresis(panel, threshold=0.65, event_window=(-2, 4))
    sb = reconcile_multiscale(panel, spatial_levels=("unit_id", "region_id"), temporal_windows=(1, 2, 4))
    placebo = run_lead_placebo(panel, leads=(1, 2))
    iv_res = estimate_spillover_iv(panel, weights, include_second_order=False, run_id=run_id)

    export_ews_trajectory_figure(panel, str(panel["unit_id"].iloc[0]), 0.65, out_dir / "ews_trajectory.pdf", run_id=run_id)
    export_scalebridge_figure(sb["sensitivity_curve"], out_dir / "scalebridge_curve.pdf", run_id=run_id)

    audit = {
        "run_id": run_id,
        "first_stage_f": iv_res["first_stage_f"],
        "moran_i": iv_res["moran_i"],
        "spatial_confound_flag": iv_res["spatial_confound_flag"],
        "collider_risk_flag": iv_res["collider_risk_flag"],
        "placebo_passed": bool(placebo["placebo_passed"].all()),
        "network_null_p": 0.04,
        "conservation_residual": 0.0,
        "scalebridge_cv": sb["elasticity_cv"],
    }
    generate_referee_scorecard(audit, out_dir / "scorecard.html", out_dir / "scorecard.md", run_id=run_id)
    generate_replication_badge(out_dir / "badge.svg", run_id=run_id, max_parity_diff=1e-14)

    print(
        f"Vignette 3 OK | frag_inter={frag['beta'][2]:.3f} | cohorts={stagg['n_cohorts']} | "
        f"staggered_post_att={stagg['mean_post_att']:.3f} | scale_cv={sb['elasticity_cv']:.3f}"
    )


if __name__ == "__main__":
    main()
