"""Vignette 4: Real-World World Bank WDI (1991-2022) Climate-Agriculture Compound Tipping & Spillover Study."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pytippingtrace import (  # noqa: E402
    InvariantLedger,
    build_weights_sparse,
    compute_compound_stress_index,
    compute_ews_fragility,
    compute_run_id,
    decompose_telecoupling_rebound,
    estimate_fragility_interaction,
    estimate_hysteresis_test,
    estimate_spillover_iv,
    estimate_staggered_hysteresis,
    estimate_state_dependent_lp,
    estimate_strata_heterogeneity,
    estimate_threshold_panel,
    evaluate_corridor_exceedance,
    export_ews_trajectory_figure,
    export_irf_figure,
    export_latex_table,
    export_permutation_null_figure,
    export_rebound_waterfall_figure,
    export_scalebridge_figure,
    export_threshold_profile_figure,
    generate_referee_scorecard,
    generate_replication_badge,
    recenter_shift_share_iv,
    reconcile_multiscale,
    run_lead_placebo,
    run_network_permutation_null,
    write_contract_parquet,
)


def _winsorize_z(series: pd.Series, lo_q: float = 0.01, hi_q: float = 0.99) -> pd.Series:
    lo = float(series.quantile(lo_q))
    hi = float(series.quantile(hi_q))
    clipped = series.clip(lo, hi)
    sd = float(clipped.std())
    return (clipped - float(clipped.mean())) / max(sd, 1e-12)


def main() -> None:
    raw_csv = ROOT / "data" / "empirical" / "worldbank_climate_ag_panel.csv"
    if not raw_csv.exists():
        raise FileNotFoundError(
            f"Missing {raw_csv}. Run `python scripts/fetch_worldbank_empirical.py` first to download World Bank WDI data."
        )

    out_dir = ROOT / "outputs" / "empirical_case_study"
    fig_dir = out_dir / "figures"
    tab_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(raw_csv)
    raw = raw[(raw["year"] >= 1991) & (raw["year"] <= 2022)].copy()

    core_cols = [
        "cereal_yield_kg_ha",
        "gdp_pc_const2015",
        "cpi_inflation_pct",
        "ag_va_growth_pct",
        "trade_pct_gdp",
        "crop_prod_index",
    ]
    # Keep countries with >= 80% coverage across core indicators
    cov = raw.groupby("country_iso3")[core_cols].apply(lambda g: g.notna().mean().min())
    keep_iso = sorted(cov[cov >= 0.80].index.tolist())
    df = raw[raw["country_iso3"].isin(keep_iso)].sort_values(["country_iso3", "year"]).copy()

    # Interpolate isolated single-year gaps within country while flagging imputed rows
    orig_missing = df[core_cols].isna().any(axis=1)
    for col in core_cols:
        df[col] = df.groupby("country_iso3")[col].transform(lambda s: s.interpolate(limit=2, limit_direction="both"))
    df = df.dropna(subset=core_cols).reset_index(drop=True)

    df["unit_id"] = df["country_iso3"].astype(str)
    df["time_id"] = df["year"].astype("int64")
    df["region_id"] = df["region_id"].astype(str)
    df["y"] = np.log(np.maximum(df["cereal_yield_kg_ha"].to_numpy(dtype=np.float64), 1.0))

    # Compound agro-economic stress: CPI inflation spike + agricultural contraction
    df["shock_1"] = _winsorize_z(df["cpi_inflation_pct"])
    df["shock_2"] = _winsorize_z(-df["ag_va_growth_pct"])
    df, comp_meta = compute_compound_stress_index(df, shock_cols=["shock_1", "shock_2"], tail_alpha=0.55)
    df["missing_flag"] = orig_missing.loc[df.index].astype("int8") if len(orig_missing) == len(df) else df["missing_flag"]

    # State variable: normalized inverse crop-production stress in [0, 1]
    crop = df["crop_prod_index"].to_numpy(dtype=np.float64)
    c_min, c_max = float(np.quantile(crop, 0.02)), float(np.quantile(crop, 0.98))
    df["state_var"] = np.clip((c_max - crop) / max(c_max - c_min, 1e-6), 0.0, 1.0)

    # Pre-shock EWS fragility (strict lag)
    df = compute_ews_fragility(df, state_col="state_var", window=6, lag_strict=True)

    # Vulnerability tiers from country mean GDP per capita (1=highest income, 3=lowest income)
    gdp_means = df.groupby("unit_id")["gdp_pc_const2015"].mean()
    tiers = pd.qcut(gdp_means, q=3, labels=[3, 2, 1]).astype("int64").to_dict()
    df["vuln_tier"] = df["unit_id"].map(tiers).astype("int64")

    # Exogenous origin shock: country-year composite residualized on region-year mean
    raw_orig = 0.6 * df["shock_1"] + 0.4 * df["shock_2"]
    df["origin_shock"] = raw_orig - raw_orig.groupby([df["region_id"], df["time_id"]]).transform("mean")

    run_id = compute_run_id(df, config={"source": "worldbank_wdi_1991_2022", "n_countries": int(df["unit_id"].nunique())})
    df["run_id"] = run_id

    # Trade-openness + regional gravity network weights
    country_meta = df.groupby("unit_id", as_index=False).agg(trade=("trade_pct_gdp", "mean"), region=("region_id", "first"))
    edge_rows = []
    isos = country_meta["unit_id"].tolist()
    trades = dict(zip(country_meta["unit_id"], country_meta["trade"]))
    regs = dict(zip(country_meta["unit_id"], country_meta["region"]))
    for tgt in isos:
        for src in isos:
            if src == tgt:
                continue
            same_reg = 2.0 if regs[src] == regs[tgt] else 0.35
            w_val = same_reg * np.sqrt(max(trades[src], 1.0) * max(trades[tgt], 1.0)) / 100.0
            edge_rows.append({"source_id": src, "target_id": tgt, "weight": float(w_val), "edge_type": "trade_region_gravity", "run_id": run_id})
    weights_df = pd.DataFrame(edge_rows)

    manifest_path = out_dir / "manifest.json"
    write_contract_parquet(
        df,
        out_dir / "panel_compound.parquet",
        "panel_compound",
        metadata={"crs": "ISO3-country", "spatial_scale": "country", "temporal_cadence": "annual", "run_id": run_id},
        manifest_path=manifest_path,
    )
    write_contract_parquet(weights_df, out_dir / "weights_sparse.parquet", "weights_sparse", metadata={"run_id": run_id}, manifest_path=manifest_path)

    # Core econometric estimations
    th = estimate_threshold_panel(df, n_grid=20, n_boot=29, seed=2026)
    tau_est = float(th["tau_hat"])
    unit_ids = sorted(df["unit_id"].unique().tolist())
    W_dense, unit_ids = build_weights_sparse(weights_df, unit_ids=unit_ids, row_normalize=True, return_sparse=False)
    W_sym = 0.5 * (W_dense + W_dense.T)

    irf_df, _ = estimate_state_dependent_lp(
        df,
        threshold=tau_est,
        horizons=(0, 1, 2, 3, 4),
        vcov_type="spatial_hac",
        W_sym=W_sym,
        unit_ids_order=unit_ids,
        uniform_bands=True,
        n_boot=49,
        seed=2026,
        run_id=run_id,
    )
    hyst = estimate_hysteresis_test(df, threshold=tau_est)
    stagg = estimate_staggered_hysteresis(df, threshold=tau_est, event_window=(-2, 4))
    frag = estimate_fragility_interaction(df)
    iv_res = estimate_spillover_iv(df, weights_df, include_second_order=False, vcov_type="spatial_hac", run_id=run_id)
    rec = recenter_shift_share_iv(df, weights_df, origin_iv_col="origin_shock", n_perm=29, seed=2026)
    reb = decompose_telecoupling_rebound(df, weights_df, iv_res, conservation_target=0.0)
    strata = estimate_strata_heterogeneity(df, strata_col="vuln_tier")
    corr = evaluate_corridor_exceedance(df, outcome_col="y", lower_bound=float(df["y"].quantile(0.20)), strata_col="vuln_tier")
    sb = reconcile_multiscale(df, spatial_levels=("unit_id", "region_id"), temporal_windows=(1, 2, 4))
    placebo = run_lead_placebo(df, leads=(1, 2))
    net_null = run_network_permutation_null(df, weights_df, n_perm=19, seed=2026, n_jobs=2)

    # Export PDF + 300 DPI PNG figures for visual QA & manuscript
    ews_unit = "KEN" if "KEN" in set(df["unit_id"]) else str(df["unit_id"].iloc[0])
    for ext in ("pdf", "png"):
        export_irf_figure(irf_df, fig_dir / f"empirical_irf.{ext}", title="World Bank WDI: Cereal Yield Response by Crop-Stress Regime", run_id=run_id)
        export_threshold_profile_figure(th["profile"], tau_est, fig_dir / f"threshold_profile.{ext}", run_id=run_id)
        export_ews_trajectory_figure(df, ews_unit, tau_est, fig_dir / f"ews_trajectory_gha.{ext}", run_id=run_id)
        export_rebound_waterfall_figure(reb["summary"], fig_dir / f"rebound_waterfall.{ext}", run_id=run_id)
        export_scalebridge_figure(sb["sensitivity_curve"], fig_dir / f"scalebridge_curve.{ext}", run_id=run_id)
        export_permutation_null_figure(net_null, fig_dir / f"permutation_null.{ext}", run_id=run_id)

    export_latex_table(irf_df, tab_dir / "empirical_irf.tex", caption="World Bank WDI State-Dependent Local Projections", run_id=run_id)
    export_latex_table(strata, tab_dir / "empirical_strata.tex", caption="Vulnerability-Tier Heterogeneity (GDP per Capita Tertiles)", run_id=run_id)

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
    generate_referee_scorecard(audit, out_dir / "scorecard.html", out_dir / "scorecard.md", run_id=run_id)
    generate_replication_badge(out_dir / "empirical_badge.svg", run_id=run_id, max_parity_diff=1e-14)

    ledger = InvariantLedger.load_or_create(manifest_path, run_id=run_id)
    ledger.log_command("python vignettes/04_real_world_climate_economy_case_study.py", language="python")
    ledger.record_invariant("empirical_rebound_conservation", reb["summary"]["conservation_residual"] < 1e-9, reb["summary"]["conservation_residual"], 1e-9)
    ledger.save()

    h0_low = float(irf_df.loc[(irf_df["horizon"] == 0) & (irf_df["regime"] == "low_regime"), "estimate"].iloc[0])
    h0_high = float(irf_df.loc[(irf_df["horizon"] == 0) & (irf_df["regime"] == "high_regime"), "estimate"].iloc[0])
    own_iv = float(iv_res["coef_diagnostics"].loc[iv_res["coef_diagnostics"]["term"] == "own_direct", "estimate"].iloc[0])
    sp1_iv = float(iv_res["coef_diagnostics"].loc[iv_res["coef_diagnostics"]["term"] == "network_spillover_1", "estimate"].iloc[0])

    summary = {
        "run_id": run_id,
        "n_countries": int(df["unit_id"].nunique()),
        "year_min": int(df["time_id"].min()),
        "year_max": int(df["time_id"].max()),
        "n_obs": int(len(df)),
        "kendall_tau_shocks": float(comp_meta["bivariate_copula"]["kendall_tau"]),
        "tau_hat": tau_est,
        "beta_low_threshold": float(th["beta_low"]),
        "beta_high_threshold": float(th["beta_high"]),
        "lp_h0_low": h0_low,
        "lp_h0_high": h0_high,
        "hysteresis_post_crossing": float(hyst["beta_post_crossing"]),
        "staggered_n_cohorts": int(stagg["n_cohorts"]),
        "staggered_mean_post_att": float(stagg["mean_post_att"]),
        "fragility_interaction": float(frag["beta"][2]),
        "iv_own_direct": own_iv,
        "iv_spillover_1": sp1_iv,
        "iv_first_stage_f": float(iv_res["first_stage_f"]),
        "recenter_hub_corr": float(rec["hub_centrality_corr"]),
        "rebound_conservation_residual": float(reb["summary"]["conservation_residual"]),
        "corridor_exceedance_rate": float(corr["overall_exceedance_rate"]),
        "scalebridge_cv": float(sb["elasticity_cv"]),
        "network_null_p": float(net_null["empirical_p_value"]),
    }
    (out_dir / "empirical_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
