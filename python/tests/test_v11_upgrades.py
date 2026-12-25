"""Tests for v1.1 methodological upgrades, scorecard, badge, figure gallery, and study spec runner."""

from __future__ import annotations

import numpy as np

from pytippingtrace import (
    build_weights_sparse,
    compute_multihazard_vine_index,
    estimate_staggered_hysteresis,
    estimate_state_dependent_lp,
    estimate_threshold_panel,
    export_ews_trajectory_figure,
    export_permutation_null_figure,
    export_rebound_waterfall_figure,
    export_scalebridge_figure,
    export_threshold_profile_figure,
    fit_gpd_tail_margins,
    generate_benchmark_dataset,
    generate_referee_scorecard,
    generate_replication_badge,
    recenter_shift_share_iv,
    reconcile_multiscale,
    run_network_permutation_null,
    run_study_spec,
)


def test_gpd_margins_and_multihazard_vine():
    panel, _ = generate_benchmark_dataset(n_units=30, n_periods=28, seed=2026)
    rng = np.random.default_rng(11)
    panel["shock_3"] = 0.6 * panel["shock_1"] + 0.4 * panel["shock_2"] + rng.normal(0.0, 0.3, size=len(panel))

    gpd = fit_gpd_tail_margins(panel["shock_1"], threshold_q=0.85)
    assert gpd["n_exceedances"] > 10
    assert gpd["scale_sigma"] > 0.0

    out, meta = compute_multihazard_vine_index(panel, ["shock_1", "shock_2", "shock_3"])
    assert "compound_vine_index" in out.columns
    assert out["compound_vine_index"].between(0.0, 1.0).all()
    assert meta["vine_hub"] in ("shock_1", "shock_2", "shock_3")


def test_uniform_bands_staggered_hysteresis_and_sparse_recentering():
    panel, weights = generate_benchmark_dataset(n_units=36, n_periods=32, threshold=0.65, seed=2026)

    W_sp, _ = build_weights_sparse(weights, return_sparse=True)
    assert W_sp.nnz > 0

    irf_df, _ = estimate_state_dependent_lp(panel, threshold=0.65, horizons=(0, 1, 2), uniform_bands=True, n_boot=39, seed=2026)
    assert "ci_low_unif" in irf_df.columns
    assert "ci_high_unif" in irf_df.columns
    # Simultaneous uniform bands are at least as wide as pointwise intervals
    assert (irf_df["ci_high_unif"] - irf_df["ci_low_unif"] >= irf_df["ci_high"] - irf_df["ci_low"] - 1e-6).all()

    stagg = estimate_staggered_hysteresis(panel, threshold=0.65, event_window=(-2, 3))
    assert stagg["n_cohorts"] >= 1
    assert len(stagg["event_study"]) >= 2

    rec = recenter_shift_share_iv(panel, weights, origin_iv_col="origin_shock", n_perm=19, seed=2026)
    assert len(rec["exposures"]) == len(panel)
    assert np.isfinite(rec["hub_centrality_corr"])


def test_parallel_permutation_determinism():
    panel, weights = generate_benchmark_dataset(n_units=20, n_periods=20, seed=42)
    res_1 = run_network_permutation_null(panel, weights, n_perm=8, seed=99, n_jobs=1)
    res_2 = run_network_permutation_null(panel, weights, n_perm=8, seed=99, n_jobs=2)
    assert np.allclose(res_1["null_distribution"], res_2["null_distribution"], atol=1e-12)


def test_scorecard_badge_gallery_and_spec_runner(tmp_path):
    panel, weights = generate_benchmark_dataset(n_units=24, n_periods=24, seed=2026)
    run_id = str(panel["run_id"].iloc[0])

    th = estimate_threshold_panel(panel, n_grid=12, n_boot=15, seed=2026)
    sb = reconcile_multiscale(panel, temporal_windows=(1, 2))
    net_null = run_network_permutation_null(panel, weights, n_perm=10, seed=2026)

    p1 = export_threshold_profile_figure(th["profile"], th["tau_hat"], tmp_path / "th.pdf", run_id=run_id)
    p2 = export_ews_trajectory_figure(panel, str(panel["unit_id"].iloc[0]), 0.65, tmp_path / "ews.pdf", run_id=run_id)
    p3 = export_rebound_waterfall_figure({"mean_direct": -0.6, "mean_network_propagation": -0.3, "mean_rebound_leakage": 0.1}, tmp_path / "wf.pdf", run_id=run_id)
    p4 = export_scalebridge_figure(sb["sensitivity_curve"], tmp_path / "sb.pdf", run_id=run_id)
    p5 = export_permutation_null_figure(net_null, tmp_path / "nn.pdf", run_id=run_id)
    for p in (p1, p2, p3, p4, p5):
        assert p.exists() and p.stat().st_size > 1000

    sc_html, sc_md = generate_referee_scorecard(
        {"first_stage_f": 25.0, "moran_i": 0.05, "spatial_confound_flag": 0, "collider_risk_flag": 0, "placebo_passed": True, "network_null_p": 0.02, "conservation_residual": 0.0, "max_parity_diff": 1e-14, "scalebridge_cv": 0.12},
        tmp_path / "scorecard.html",
        tmp_path / "scorecard.md",
        run_id=run_id,
    )
    badge = generate_replication_badge(tmp_path / "badge.svg", run_id=run_id, max_parity_diff=1e-14)
    assert sc_html.exists() and sc_md is not None and sc_md.exists()
    assert badge.exists() and "tippingtrace certified" in badge.read_text(encoding="utf-8")

    spec_file = tmp_path / "spec.yaml"
    spec_file.write_text(
        f"output_dir: { (tmp_path / 'spec_out').as_posix() }\ndata:\n  n_units: 20\n  n_periods: 20\n  seed: 2026\ntipping:\n  threshold: 0.65\n  horizons: [0, 1]\n  uniform_bands: true\n  n_boot: 19\n",
        encoding="utf-8",
    )
    spec_res = run_study_spec(spec_file)
    assert spec_res["status"] == "ok"
