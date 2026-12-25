"""Tests for v2.1.0: distributed GPU/Dask out-of-core reanalysis & Bayesian hierarchical priors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from pytippingtrace import (
    cli,
    detect_compute_backends,
    estimate_bayesian_hierarchical_tipping,
    estimate_out_of_core_fe_lp,
    estimate_state_dependent_lp,
    generate_benchmark_dataset,
    get_array_backend,
    process_reanalysis_out_of_core,
    write_contract_parquet,
)


def test_backend_detection_and_strict_fallback() -> None:
    info = detect_compute_backends()
    assert info["numpy"] is True and info["pyarrow"] is True and info["xarray"] is True
    be = get_array_backend("auto")
    assert be["name"] in ("numpy", "cupy", "torch")
    if not info["cupy_cuda_available"]:
        with pytest.raises(RuntimeError):
            get_array_backend("cupy", strict=True)


def test_out_of_core_reanalysis_and_fe_lp_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    times = np.arange(2010, 2022)
    lats = np.linspace(0.0, 10.0, 10)
    lons = np.linspace(0.0, 10.0, 10)
    base = rng.normal(0.0, 1.0, (len(times), len(lats), len(lons)))
    ds = xr.Dataset(
        {
            "heat_anom": (("time", "lat", "lon"), 0.7 * base + rng.normal(0.0, 0.5, base.shape)),
            "drought_anom": (("time", "lat", "lon"), 0.6 * base + rng.normal(0.0, 0.5, base.shape)),
        },
        coords={"time": times, "lat": lats, "lon": lons},
    )
    out_pq = tmp_path / "reanalysis_tiled.parquet"
    res = process_reanalysis_out_of_core(ds, out_pq, ["heat_anom", "drought_anom"], tile_lat=5, tile_lon=5, ews_window=4)
    assert out_pq.exists()
    assert res["n_tiles"] == 4
    assert res["n_rows_written"] == len(times) * len(lats) * len(lons)

    # Out-of-core FE LP must match in-memory estimate_state_dependent_lp(h=0)
    panel, _ = generate_benchmark_dataset(n_units=24, n_periods=20, seed=2026)
    panel_pq = tmp_path / "panel.parquet"
    write_contract_parquet(panel, panel_pq, "panel_compound", write_stata_bridge=False)

    ooc = estimate_out_of_core_fe_lp(panel_pq, threshold=0.65, batch_size=120)
    irf, _ = estimate_state_dependent_lp(panel, threshold=0.65, horizons=(0,), vcov_type="cluster_unit")
    row_lo = irf[irf["regime"] == "low_regime"].iloc[0]
    row_hi = irf[irf["regime"] == "high_regime"].iloc[0]
    assert abs(ooc["beta_low"] - float(row_lo["estimate"])) < 1e-6
    assert abs(ooc["beta_high"] - float(row_hi["estimate"])) < 1e-6
    assert abs(ooc["se_high"] - float(row_hi["se"])) < 1e-6


def test_bayesian_hierarchical_tipping_and_cli(tmp_path: Path) -> None:
    panel, _ = generate_benchmark_dataset(n_units=24, n_periods=24, threshold=0.65, seed=2026)
    bayes = estimate_bayesian_hierarchical_tipping(panel, n_draws=350, burnin=120, n_chains=2, seed=2026)
    pop = bayes["population_posteriors"]
    assert pop["mu_tau"]["r_hat"] < 1.25
    assert pop["mu_beta_high"]["r_hat"] < 1.25
    assert bayes["prob_tipped_more_severe"] > 0.95
    assert 0.40 <= pop["mu_tau"]["mean"] <= 0.85
    assert len(bayes["unit_posteriors"]) == 24

    # CLI smoke checks
    sr_pq = tmp_path / "cli_reanalysis.parquet"
    assert cli.main(["stream-reanalysis", "--out-parquet", str(sr_pq), "--n-lat", "6", "--n-lon", "6", "--n-time", "8"]) == 0
    assert sr_pq.exists()

    panel_pq = tmp_path / "cli_panel.parquet"
    write_contract_parquet(panel, panel_pq, "panel_compound", write_stata_bridge=False)
    out_json = tmp_path / "bayes.json"
    assert cli.main(["bayes-tipping", "--parquet", str(panel_pq), "--draws", "200", "--chains", "2", "--out-json", str(out_json)]) == 0
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["prob_tipped_more_severe"] > 0.90
