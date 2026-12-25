"""Tests for v1.2.0 upgrades: Anderson-Rubin CI, policy Markov, DML FE, PyArrow streaming, HTML cards, appendix."""

from __future__ import annotations

import numpy as np

from pytippingtrace import (
    TippingTraceResult,
    compute_anderson_rubin_ci,
    estimate_dml_tipping_fe,
    estimate_spillover_iv,
    estimate_state_dependent_lp,
    generate_benchmark_dataset,
    generate_online_appendix,
    simulate_policy_markov_counterfactual,
    stream_parquet_compound_index,
    write_contract_parquet,
)


def test_anderson_rubin_strong_and_weak_iv():
    panel, weights = generate_benchmark_dataset(n_units=36, n_periods=32, seed=2026)
    iv_res = estimate_spillover_iv(panel, weights, include_second_order=False)
    assert isinstance(iv_res, TippingTraceResult)
    assert "anderson_rubin" in iv_res
    ar = iv_res["anderson_rubin"]
    assert ar["ar_bounded"] is True
    assert ar["ar_ci_low"] < ar["ar_ci_high"] < 0.0

    # Rich Jupyter HTML card renders cleanly without template branding
    html_card = iv_res._repr_html_()
    assert "First-Stage F" in html_card and "Anderson-Rubin" in html_card

    # Weak IV case: pure noise instrument yields unbounded / wide AR set
    rng = np.random.default_rng(7)
    bad = panel.copy()
    bad["noise_iv"] = rng.normal(0.0, 1.0, size=len(bad))
    bad_iv = estimate_spillover_iv(bad, weights, origin_iv_col="noise_iv", include_second_order=False)
    assert bad_iv["weak_iv_flag"] == 1
    assert "anderson_rubin" in bad_iv


def test_policy_markov_counterfactual_and_dml_fe():
    panel, _ = generate_benchmark_dataset(n_units=36, n_periods=32, threshold=0.65, seed=2026)
    irf_df, _ = estimate_state_dependent_lp(panel, threshold=0.65, horizons=(0, 1, 2, 3))

    base_P = np.array([[0.85, 0.15], [0.25, 0.75]])
    cf_none = simulate_policy_markov_counterfactual(base_P, irf_df, policy_intensity=0.0, n_steps=6)
    cf_high = simulate_policy_markov_counterfactual(base_P, irf_df, policy_intensity=1.0, n_steps=6)
    assert cf_none["max_row_stochastic_residual"] < 1e-10
    assert cf_high["max_row_stochastic_residual"] < 1e-10
    # Stronger adaptation policy keeps expected outcome higher by keeping mass in low-fragility basin
    assert cf_high["trajectory"]["expected_outcome"].iloc[-1] > cf_none["trajectory"]["expected_outcome"].iloc[-1]

    dml = estimate_dml_tipping_fe(panel, threshold=0.65, n_folds=4)
    assert dml["beta"][1] < dml["beta"][0] < 0.0
    assert dml["n_folds"] == 4


def test_streaming_parquet_and_online_appendix(tmp_path):
    panel, _ = generate_benchmark_dataset(n_units=20, n_periods=20, seed=2026)
    in_pq = tmp_path / "in_panel.parquet"
    out_pq = tmp_path / "out_streamed.parquet"
    write_contract_parquet(panel, in_pq, "panel_compound", write_stata_bridge=False)

    res = stream_parquet_compound_index(in_pq, out_pq, shock_cols=["shock_1", "shock_2"], batch_size=120)
    assert res["n_rows"] == len(panel)
    assert res["n_batches"] >= 3
    assert out_pq.exists()

    app_tex = generate_online_appendix(tmp_path, summary_dict={"run_id": "test123"}, run_id="test123")
    assert app_tex.exists()
    txt = app_tex.read_text(encoding="utf-8")
    assert "Samuel Asumadu Sarkodie" in txt
    assert "0000-0001-5035-5983" in txt
