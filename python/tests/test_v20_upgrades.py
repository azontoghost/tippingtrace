"""Tests for tippingtrace v2.0.0 upgrades: multi-threshold, IFE, CF, Conley, multiplex, cascading IV, CLI init & brief."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "src"))

from pytippingtrace import (
    build_conley_distance_kernel,
    build_multiplex_weights,
    cli,
    estimate_cascading_spillover_iv,
    estimate_endogenous_threshold_cf,
    estimate_interactive_fe,
    estimate_multithreshold_panel,
    generate_benchmark_dataset,
    generate_policy_brief,
    scaffold_project,
)


def test_multithreshold_panel_recovers_ordered_regimes() -> None:
    rng = np.random.default_rng(101)
    rows = []
    for i in range(16):
        s_prev = 0.25 + 0.04 * i
        for t in range(16):
            state = float(np.clip(0.55 * s_prev + rng.uniform(0.0, 0.45), 0.1, 0.98))
            shock = float(rng.normal(0.0, 1.0))
            slope = -0.55 if s_prev >= 0.65 else (-0.28 if s_prev >= 0.42 else -0.10)
            y = slope * shock + rng.normal(0.0, 0.10)
            rows.append({"unit_id": f"U{i:02d}", "time_id": t + 1, "y": y, "compound_index": shock, "state_var": state})
            s_prev = state
    df = pd.DataFrame(rows)
    res = estimate_multithreshold_panel(df, n_grid=16)
    assert res["tau1_hat"] < res["tau2_hat"]
    assert res["regime_betas"]["collapsed"] < res["regime_betas"]["fragile"] < res["regime_betas"]["stable"]
    assert res["rss_double"] <= res["rss_single"]


def test_interactive_fe_absorbs_latent_factors() -> None:
    rng = np.random.default_rng(202)
    n_u, n_t = 20, 15
    lam = rng.normal(0.0, 1.0, (n_u, 2))
    fac = rng.normal(0.0, 1.0, (n_t, 2))
    lf = lam @ fac.T
    x = 0.8 * lf + rng.normal(0.0, 0.6, (n_u, n_t))
    y = -0.40 * x + lf + rng.normal(0.0, 0.12, (n_u, n_t))
    rows = [{"unit_id": f"U{i:02d}", "time_id": t + 1, "y": float(y[i, t]), "compound_index": float(x[i, t])} for i in range(n_u) for t in range(n_t)]
    df = pd.DataFrame(rows)
    res = estimate_interactive_fe(df, n_factors=2)
    assert res["converged"] is True
    assert abs(float(res["beta"][0]) - (-0.40)) < 0.08
    assert res["variance_explained_ratio"] > 0.5


def test_endogenous_threshold_cf_and_conley_multiplex_cascading() -> None:
    panel, weights = generate_benchmark_dataset(seed=2026)
    cf = estimate_endogenous_threshold_cf(panel, state_iv_col="origin_shock", tau=0.65)
    assert np.isfinite(cf["beta_low"]) and np.isfinite(cf["beta_high"])
    assert cf["first_stage_f"] >= 0.0

    coords = pd.DataFrame(
        {
            "unit_id": sorted(panel["unit_id"].unique()),
            "lat": np.linspace(5.0, 12.0, panel["unit_id"].nunique()),
            "lon": np.linspace(-3.0, 4.0, panel["unit_id"].nunique()),
        }
    )
    conley_w = build_conley_distance_kernel(coords, cutoff_km=450.0, kernel="bartlett")
    assert {"source_id", "target_id", "weight", "distance_km"}.issubset(conley_w.columns)
    assert (conley_w["distance_km"] <= 450.0).all()

    mplex = build_multiplex_weights([weights, conley_w], layer_weights=[0.6, 0.4], row_normalize=True)
    row_sums = mplex.groupby("target_id")["weight"].sum()
    assert np.allclose(row_sums.to_numpy(), 1.0, atol=1e-9)

    casc = estimate_cascading_spillover_iv(panel, mplex, tau=0.65, vcov="conley_hac")
    assert np.isfinite(casc["beta_spillover_tipped_amplification"])
    assert casc["n_obs"] > 0


def test_scaffold_and_policy_brief_and_cli(tmp_path: Path) -> None:
    proj = tmp_path / "demo_study"
    res = scaffold_project(proj, project_name="demo_study")
    assert res["status"] == "ok"
    assert (proj / "spec.yaml").exists()
    assert (proj / "scripts" / "run_python.py").exists()
    assert (proj / ".gitignore").exists()

    summary_json = tmp_path / "summary.json"
    summary_json.write_text(json.dumps({"study_title": "Demo Policy Study", "tau_hat": 0.483, "beta_low": -0.16, "beta_high": -0.36, "first_stage_f": 70.7}), encoding="utf-8")
    out_brief = tmp_path / "brief_out"
    rc = cli.main(["policy-brief", "--input", str(summary_json), "--out-dir", str(out_brief)])
    assert rc == 0
    assert (out_brief / "policy_brief.html").exists()
    assert (out_brief / "policy_brief.md").exists()
    assert (out_brief / "policy_brief.tex").exists()
