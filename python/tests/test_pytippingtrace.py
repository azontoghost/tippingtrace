"""Comprehensive invariant, planted-recovery, and contract test suite for pytippingtrace."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pytippingtrace import (
    InvariantLedger,
    align_gridded_to_panel,
    compute_compound_stress_index,
    compute_ews_fragility,
    compute_run_id,
    decompose_telecoupling_rebound,
    enforce_flow_conservation,
    enforce_nonnegativity,
    enforce_transition_matrix,
    estimate_fragility_interaction,
    estimate_hysteresis_test,
    estimate_quantile_heterogeneity,
    estimate_spillover_iv,
    estimate_state_dependent_lp,
    estimate_strata_heterogeneity,
    estimate_threshold_panel,
    evaluate_corridor_exceedance,
    export_irf_figure,
    export_latex_table,
    generate_benchmark_dataset,
    project_simplex_bounded,
    read_contract_parquet,
    reconcile_multiscale,
    run_climate_economy_template,
    run_ecological_threshold_template,
    run_lead_placebo,
    run_network_permutation_null,
    run_spatial_surrogate_null,
    run_supply_chain_template,
    simulate_counterfactual_irf,
    write_contract_parquet,
)


def test_contract_roundtrip_and_deterministic_run_id(tmp_path):
    panel, weights = generate_benchmark_dataset(n_units=16, n_periods=20, seed=101)
    run_id_1 = compute_run_id(panel, config={"seed": 101})
    run_id_2 = compute_run_id(panel.copy(), config={"seed": 101})
    assert run_id_1 == run_id_2

    pq_path = tmp_path / "panel_compound.parquet"
    manifest_path = tmp_path / "manifest.json"
    out_pq, out_dta = write_contract_parquet(
        panel,
        pq_path,
        "panel_compound",
        metadata={"crs": "EPSG:4326", "spatial_scale": "district", "temporal_cadence": "annual", "run_id": run_id_1},
        write_stata_bridge=True,
        manifest_path=manifest_path,
    )
    assert out_pq.exists()
    assert out_dta is not None and out_dta.exists()

    df_back, meta_back = read_contract_parquet(out_pq, "panel_compound")
    assert len(df_back) == len(panel)
    assert meta_back["crs"] == "EPSG:4326"
    assert meta_back["run_id"] == run_id_1

    ledger = InvariantLedger.load_or_create(manifest_path, run_id=run_id_1)
    assert all(ledger.verify_artifacts().values())


def test_compound_index_monotonicity_and_gridded_alignment():
    xr = pytest.importorskip("xarray")
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    lats = np.array([0.5, 1.5])
    lons = np.array([0.5, 1.5])
    times = np.array([2020, 2021, 2022])
    data = np.arange(12, dtype=np.float64).reshape(3, 2, 2)
    da = xr.DataArray(data, coords={"time": times, "lat": lats, "lon": lons}, dims=("time", "lat", "lon"), name="heat", attrs={"crs": "EPSG:4326"})
    polys = gpd.GeoDataFrame({"unit_id": ["U1", "U2"]}, geometry=[box(0.0, 0.0, 1.0, 2.0), box(1.0, 0.0, 2.0, 2.0)], crs="EPSG:4326")
    aligned, prov = align_gridded_to_panel(da, polygons=polys)
    assert len(aligned) == 6
    assert prov["crs"] == "EPSG:4326"

    # Monotonicity: strictly increasing shocks yield strictly non-decreasing compound index
    df = pd.DataFrame({"shock_1": np.linspace(0, 10, 30), "shock_2": np.linspace(0, 10, 30)})
    out, stats_dict = compute_compound_stress_index(df, ["shock_1", "shock_2"])
    assert np.all(np.diff(out["compound_index"]) >= -1e-12)
    assert out["compound_index"].between(0.0, 1.0).all()
    assert stats_dict["bivariate_copula"]["kendall_tau"] > 0.9


def test_ews_fragility_and_planted_tipping_recovery():
    panel, _ = generate_benchmark_dataset(n_units=40, n_periods=36, threshold=0.65, seed=2026)

    # EWS fragility rises as units approach threshold
    low_state = panel.loc[panel["state_var"] < 0.45, "rolling_ar1"].mean()
    near_tip = panel.loc[(panel["state_var"] >= 0.55) & (panel["state_var"] < 0.72), "rolling_ar1"].mean()
    assert near_tip > low_state

    # State-dependent LP recovers more severe negative shock effect in high regime
    irf_df, _ = estimate_state_dependent_lp(panel, threshold=0.65, horizons=(0, 1, 2))
    h0_low = float(irf_df.loc[(irf_df["horizon"] == 0) & (irf_df["regime"] == "low_regime"), "estimate"].iloc[0])
    h0_high = float(irf_df.loc[(irf_df["horizon"] == 0) & (irf_df["regime"] == "high_regime"), "estimate"].iloc[0])
    assert h0_high < h0_low < 0.0
    assert (h0_low - h0_high) > 0.8

    # Threshold search recovers tau close to planted 0.65 and rejects linearity
    th = estimate_threshold_panel(panel, n_grid=20, n_boot=29, seed=2026)
    assert abs(th["tau_hat"] - 0.65) <= 0.12
    assert th["beta_high"] < th["beta_low"]
    assert th["bootstrap_p_value"] < 0.10

    # Hysteresis scarring negative & significant; fragility interaction amplifies negative shock
    hyst = estimate_hysteresis_test(panel, threshold=0.65)
    assert hyst["beta_post_crossing"] < -0.15
    frag = estimate_fragility_interaction(panel)
    assert frag["beta"][2] < -0.10


def test_telecoupling_iv_diagnostics_and_rebound_conservation():
    panel, weights = generate_benchmark_dataset(n_units=40, n_periods=36, seed=2026)
    iv_res = estimate_spillover_iv(panel, weights, include_second_order=True)
    coef_df = iv_res["coef_diagnostics"]
    own_est = float(coef_df.loc[coef_df["term"] == "own_direct", "estimate"].iloc[0])
    sp1_est = float(coef_df.loc[coef_df["term"] == "network_spillover_1", "estimate"].iloc[0])
    assert own_est < -0.3
    assert sp1_est < -0.2
    assert iv_res["first_stage_f"] > 10.0
    assert iv_res["weak_iv_flag"] == 0

    # Rebound decomposition satisfies exact conservation identity
    reb = decompose_telecoupling_rebound(panel, weights, iv_res, conservation_target=0.0)
    assert reb["summary"]["conservation_residual"] < 1e-10

    # Weak IV and collider automatic flags fire when fed noise IV and a collider
    rng = np.random.default_rng(7)
    bad_panel = panel.copy()
    bad_panel["noise_iv"] = rng.normal(0.0, 1.0, size=len(bad_panel))
    bad_panel["collider_ctrl"] = 0.8 * bad_panel["compound_index"] + 0.8 * bad_panel["y"]
    bad_iv = estimate_spillover_iv(bad_panel, weights, origin_iv_col="noise_iv", bad_control_col="collider_ctrl", include_second_order=False)
    assert bad_iv["weak_iv_flag"] == 1
    assert bad_iv["collider_risk_flag"] == 1


def test_conservation_laws_and_counterfactual():
    vec = np.array([-0.2, 0.4, 0.9, 1.5])
    nn = enforce_nonnegativity(vec, floor=0.0)
    assert np.all(nn >= 0.0)

    proj = project_simplex_bounded(vec, total_mass=1.0, lower=0.0, upper=0.6)
    assert abs(np.sum(proj) - 1.0) < 1e-10
    assert np.all(proj >= -1e-12) and np.all(proj <= 0.6 + 1e-12)

    flows, res = enforce_flow_conservation(np.array([10.0, 15.0, 20.0]), target_total=50.0)
    assert res < 1e-10
    assert abs(np.sum(flows) - 50.0) < 1e-10

    P = np.array([[0.7, 0.2, 0.3], [0.1, 0.8, 0.0], [0.4, 0.4, 0.4]])
    P_stoch, row_err = enforce_transition_matrix(P)
    assert row_err < 1e-10
    assert np.all(P_stoch >= 0.0) and np.all(P_stoch <= 1.0)

    panel, _ = generate_benchmark_dataset(n_units=20, n_periods=24, seed=99)
    irf_df, _ = estimate_state_dependent_lp(panel, horizons=(0, 1, 2))
    cf, meta = simulate_counterfactual_irf(irf_df, baseline_level=1.0, shock_size=0.4, lower_bound=0.0, budget_total=3.0)
    assert meta["max_conservation_residual"] < 1e-10
    assert (cf["constrained_path"] >= -1e-12).all()


def test_distributional_scalebridge_falsification_templates_and_synthesis(tmp_path):
    panel, weights = generate_benchmark_dataset(n_units=30, n_periods=28, seed=2026)

    q_df = estimate_quantile_heterogeneity(panel, quantiles=(0.2, 0.5, 0.8), n_boot=15)
    assert len(q_df) == 3

    strata_df = estimate_strata_heterogeneity(panel, strata_col="vuln_tier")
    # Tier 3 has larger vulnerability multiplier than Tier 1 in DGP
    e_t1 = float(strata_df.loc[strata_df["stratum"] == 1, "estimate"].iloc[0])
    e_t3 = float(strata_df.loc[strata_df["stratum"] == 3, "estimate"].iloc[0])
    assert e_t3 < e_t1

    corr = evaluate_corridor_exceedance(panel, outcome_col="y", lower_bound=0.0, secondary_col="state_var")
    assert 0.0 <= corr["overall_exceedance_rate"] <= 1.0

    sb = reconcile_multiscale(panel, spatial_levels=("unit_id", "region_id"), temporal_windows=(1, 2))
    assert len(sb["sensitivity_curve"]) >= 4

    placebo = run_lead_placebo(panel, leads=(1, 2))
    assert len(placebo) == 2

    net_null = run_network_permutation_null(panel, weights, n_perm=15, seed=123)
    assert abs(net_null["observed_spillover"]) > abs(net_null["null_mean"])

    surr = run_spatial_surrogate_null(panel, weights, n_perm=15, seed=123)
    assert 0.0 <= surr["false_positive_rate_5pct"] <= 1.0

    # Domain templates & synthesis
    t1 = run_climate_economy_template(seed=2026)
    t2 = run_supply_chain_template(seed=2027)
    t3 = run_ecological_threshold_template(seed=2028)
    assert t1["template"] == "climate_economy_compounding"
    assert t2["template"] == "supply_chain_contagion"
    assert t3["template"] == "ecological_land_thresholds"

    tex_p = export_latex_table(t1["irf_regimes"].head(6), tmp_path / "irf_table.tex", run_id="test_run")
    fig_p = export_irf_figure(t1["irf_regimes"], tmp_path / "irf_plot.pdf", run_id="test_run")
    assert tex_p.exists() and tex_p.stat().st_size > 100
    assert fig_p.exists() and fig_p.stat().st_size > 1000
