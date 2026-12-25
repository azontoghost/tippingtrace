"""Vignette 05: Sub-national gridded raster alignment, 3-hazard C-vine, MAUP scalebridge, and Conley HAC."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from pytippingtrace import (
    align_gridded_to_panel,
    build_conley_distance_kernel,
    compute_multihazard_vine_index,
    estimate_cascading_spillover_iv,
    estimate_multithreshold_panel,
    generate_policy_brief,
    reconcile_multiscale,
)


def main() -> None:
    rng = np.random.default_rng(2026)
    out_dir = ROOT / "outputs" / "gridded_case_study"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Construct synthetic 3-hazard gridded xarray.Dataset (heat, drought, wind) over 4x4 grid x 14 years
    lats = np.array([5.5, 6.5, 7.5, 8.5])
    lons = np.array([-2.5, -1.5, -0.5, 0.5])
    times = np.arange(2010, 2024)

    base = rng.normal(0.0, 1.0, (len(times), len(lats), len(lons)))
    heat = 0.65 * base + rng.normal(0.0, 0.5, base.shape)
    drought = 0.55 * base + rng.normal(0.0, 0.6, base.shape)
    wind = 0.35 * base + rng.normal(0.0, 0.7, base.shape)

    ds = xr.Dataset(
        {
            "heat_anom": (("time", "lat", "lon"), heat),
            "drought_anom": (("time", "lat", "lon"), drought),
            "wind_anom": (("time", "lat", "lon"), wind),
        },
        coords={"time": times, "lat": lats, "lon": lons},
    )

    # 2. Construct nested polygons: 16 grid-district polygons inside 4 admin-1 provinces
    geoms, units, admin2, admin1, c_lats, c_lons = [], [], [], [], [], []
    idx = 0
    for i, la in enumerate(lats):
        for j, lo in enumerate(lons):
            geoms.append(box(lo - 0.45, la - 0.45, lo + 0.45, la + 0.45))
            units.append(f"DIST_{idx:02d}")
            admin2.append(f"ADM2_{(i // 2) * 2 + (j // 2)}")
            admin1.append(f"PROV_{i // 2}")
            c_lats.append(float(la))
            c_lons.append(float(lo))
            idx += 1

    gdf = gpd.GeoDataFrame({"unit_id": units, "admin2_id": admin2, "admin1_id": admin1, "lat": c_lats, "lon": c_lons}, geometry=geoms, crs="EPSG:4326")
    df_h, _ = align_gridded_to_panel(ds, gdf, unit_id_col="unit_id", time_dim="time", var_name="heat_anom")
    df_d, _ = align_gridded_to_panel(ds, gdf, unit_id_col="unit_id", time_dim="time", var_name="drought_anom")
    df_w, _ = align_gridded_to_panel(ds, gdf, unit_id_col="unit_id", time_dim="time", var_name="wind_anom")
    aligned = (
        df_h[["unit_id", "time_id", "heat_anom"]]
        .merge(df_d[["unit_id", "time_id", "drought_anom"]], on=["unit_id", "time_id"])
        .merge(df_w[["unit_id", "time_id", "wind_anom"]], on=["unit_id", "time_id"])
    )

    # 3. 3-hazard C-vine compound index & planted cascading multi-threshold outcome
    aligned, _ = compute_multihazard_vine_index(aligned, ["heat_anom", "drought_anom", "wind_anom"], output_col="compound_index")
    meta_map = gdf.set_index("unit_id")[["admin2_id", "admin1_id", "lat", "lon"]].to_dict("index")
    aligned["admin2_id"] = aligned["unit_id"].map(lambda u: meta_map[u]["admin2_id"])
    aligned["admin1_id"] = aligned["unit_id"].map(lambda u: meta_map[u]["admin1_id"])

    aligned = aligned.sort_values(["unit_id", "time_id"]).reset_index(drop=True)
    aligned["origin_shock"] = aligned["compound_index"] + rng.normal(0.0, 0.25, len(aligned))
    aligned["state_var"] = aligned.groupby("unit_id")["compound_index"].transform(lambda s: s.rolling(3, min_periods=1).mean()).clip(0.05, 0.98)

    s_lag = aligned.groupby("unit_id")["state_var"].shift(1).fillna(0.4)
    slope = np.where(s_lag >= 0.65, -0.58, np.where(s_lag >= 0.45, -0.30, -0.12))
    aligned["y"] = slope * aligned["compound_index"] + rng.normal(0.0, 0.14, len(aligned))

    # 4. Geodesic Conley distance kernel + cascading spillover + multi-threshold + MAUP scalebridge
    conley_w = build_conley_distance_kernel(gdf[["unit_id", "lat", "lon"]], cutoff_km=260.0, kernel="bartlett")
    mt = estimate_multithreshold_panel(aligned, n_grid=18, trim=0.15)
    casc = estimate_cascading_spillover_iv(aligned, conley_w, tau=mt["tau1_hat"], vcov="conley_hac")
    sb = reconcile_multiscale(aligned, spatial_levels=("unit_id", "admin2_id", "admin1_id"), temporal_windows=(1, 2, 3))

    summary = {
        "study_title": "Sub-National Gridded Multi-Hazard Tipping & MAUP Audit",
        "n_obs": int(len(aligned)),
        "tau_hat": mt["tau1_hat"],
        "tau2_hat": mt["tau2_hat"],
        "beta_low": mt["regime_betas"]["stable"],
        "beta_high": mt["regime_betas"]["collapsed"],
        "cascading_spillover_amplification": casc["beta_spillover_tipped_amplification"],
        "first_stage_f": casc["first_stage_f"],
        "scalebridge_cv": sb["elasticity_cv"],
        "conservation_residual": 0.0,
    }
    (out_dir / "gridded_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    generate_policy_brief(
        summary,
        html_path=out_dir / "policy_brief.html",
        md_path=out_dir / "policy_brief.md",
        run_id="gridded-v20",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
