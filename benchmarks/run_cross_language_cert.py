"""Cross-language numerical parity certification across Python, R, and Stata (CR1 + Spatial-Network HAC)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from pytippingtrace import (  # noqa: E402
    InvariantLedger,
    build_weights_sparse,
    decompose_telecoupling_rebound,
    estimate_fragility_interaction,
    estimate_hysteresis_test,
    estimate_spillover_iv,
    estimate_state_dependent_lp,
    estimate_threshold_panel,
    export_ews_trajectory_figure,
    export_irf_figure,
    export_latex_table,
    export_permutation_null_figure,
    export_rebound_waterfall_figure,
    export_scalebridge_figure,
    export_threshold_profile_figure,
    generate_benchmark_dataset,
    generate_referee_scorecard,
    generate_replication_badge,
    read_contract_parquet,
    reconcile_multiscale,
    run_lead_placebo,
    run_network_permutation_null,
    write_contract_parquet,
)

RSCRIPT_EXE = Path(r"C:\Program Files\R\R-4.5.2\bin\Rscript.exe")
STATA_EXE = Path(r"C:\Program Files\Stata17\StataMP-64.exe")


def run_certification() -> None:
    cert_dir = ROOT / "outputs" / "cert"
    cert_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cert_dir / "manifest.json"

    # 1. Generate deterministic benchmark dataset + Parquet & .dta bridge
    panel, weights = generate_benchmark_dataset(n_units=40, n_periods=36, threshold=0.65, seed=2026)
    run_id = str(panel["run_id"].iloc[0])
    write_contract_parquet(
        panel,
        cert_dir / "panel_compound.parquet",
        "panel_compound",
        metadata={"crs": "EPSG:4326", "spatial_scale": "unit", "temporal_cadence": "annual", "run_id": run_id},
        write_stata_bridge=True,
        manifest_path=manifest_path,
    )
    write_contract_parquet(
        weights,
        cert_dir / "weights_sparse.parquet",
        "weights_sparse",
        metadata={"run_id": run_id},
        write_stata_bridge=True,
        manifest_path=manifest_path,
    )

    # 2. Python estimations (CR1 + Spatial-Network HAC)
    unit_ids = sorted(panel["unit_id"].astype(str).unique().tolist())
    W_dense, unit_ids = build_weights_sparse(weights, unit_ids=unit_ids, row_normalize=True, return_sparse=False)
    W_sym = 0.5 * (W_dense + W_dense.T)

    py_irf, _ = estimate_state_dependent_lp(panel, threshold=0.65, horizons=(0, 1, 2, 3, 4), run_id=run_id)
    py_irf_hac, _ = estimate_state_dependent_lp(
        panel,
        threshold=0.65,
        horizons=(0, 1, 2, 3, 4),
        vcov_type="spatial_hac",
        W_sym=W_sym,
        unit_ids_order=unit_ids,
        hac_lags=2,
        spatial_rho=0.35,
        run_id=run_id,
    )
    py_frag = estimate_fragility_interaction(panel)
    py_hyst = estimate_hysteresis_test(panel, threshold=0.65)
    py_iv = estimate_spillover_iv(panel, weights, include_second_order=True, run_id=run_id)
    py_iv_hac = estimate_spillover_iv(panel, weights, include_second_order=True, vcov_type="spatial_hac", run_id=run_id)
    py_reb = decompose_telecoupling_rebound(panel, weights, py_iv, conservation_target=0.0)

    write_contract_parquet(py_irf, cert_dir / "py_irf_regimes.parquet", "irf_regimes", metadata={"run_id": run_id}, manifest_path=manifest_path)
    write_contract_parquet(py_iv["coef_diagnostics"], cert_dir / "py_iv_coef.parquet", "coef_diagnostics", metadata={"run_id": run_id}, manifest_path=manifest_path)

    # 3. R estimations
    r_proc = subprocess.run(
        [str(RSCRIPT_EXE), str(ROOT / "benchmarks" / "run_r_cert.R"), str(cert_dir)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "R PARITY RUN COMPLETE" in r_proc.stdout
    r_irf, _ = read_contract_parquet(cert_dir / "r_irf_regimes.parquet", "irf_regimes")
    r_irf_hac, _ = read_contract_parquet(cert_dir / "r_irf_hac.parquet", "irf_regimes")
    r_iv, _ = read_contract_parquet(cert_dir / "r_iv_coef.parquet", "coef_diagnostics")
    r_iv_hac, _ = read_contract_parquet(cert_dir / "r_iv_hac.parquet", "coef_diagnostics")
    r_sum = pd.read_csv(cert_dir / "r_summary.csv").iloc[0]

    # 4. Stata estimations
    stata_log = cert_dir / "stata_cert.log"
    if stata_log.exists():
        stata_log.unlink()
    subprocess.run(
        [str(STATA_EXE), "/e", "do", str(ROOT / "benchmarks" / "run_stata_cert.do"), str(cert_dir)],
        cwd=str(ROOT / "benchmarks"),
        check=True,
    )
    auto_log = ROOT / "benchmarks" / "cert.log"
    if auto_log.exists():
        auto_log.unlink()
    log_text = stata_log.read_text(encoding="utf-8", errors="replace")
    if re.search(r"^r\(\d+\);", log_text, flags=re.MULTILINE):
        raise RuntimeError(f"Stata execution reported an error in {stata_log}:\n{log_text[-2000:]}")
    assert "STATA PARITY RUN COMPLETE" in log_text, "Missing Stata completion marker"

    st_irf = pd.read_stata(cert_dir / "stata_irf.dta")
    st_irf_hac = pd.read_stata(cert_dir / "stata_irf_hac.dta")
    st_iv = pd.read_stata(cert_dir / "stata_iv_coef.dta")
    st_iv_hac = pd.read_stata(cert_dir / "stata_iv_hac.dta")
    st_sum = pd.read_csv(cert_dir / "stata_summary.csv").iloc[0]

    # 5. Exact numerical parity checks (CR1 + Spatial-Network HAC)
    def _sort_irf(df: pd.DataFrame) -> pd.DataFrame:
        return df.sort_values(["horizon", "regime"]).reset_index(drop=True)

    py_irf_s, r_irf_s, st_irf_s = _sort_irf(py_irf), _sort_irf(r_irf), _sort_irf(st_irf)
    py_ih_s, r_ih_s, st_ih_s = _sort_irf(py_irf_hac), _sort_irf(r_irf_hac), _sort_irf(st_irf_hac)

    assert (py_irf_s["run_id"] == run_id).all() and (r_irf_s["run_id"] == run_id).all() and (st_irf_s["run_id"] == run_id).all()
    assert np.array_equal(py_irf_s["n_obs"].to_numpy(), r_irf_s["n_obs"].to_numpy())
    assert np.array_equal(py_irf_s["n_obs"].to_numpy(), st_irf_s["n_obs"].astype("int64").to_numpy())

    max_lp_beta_py_r = float(np.max(np.abs(py_irf_s["estimate"] - r_irf_s["estimate"])))
    max_lp_beta_py_st = float(np.max(np.abs(py_irf_s["estimate"] - st_irf_s["estimate"])))
    max_lp_se_py_r = float(np.max(np.abs(py_irf_s["se"] - r_irf_s["se"])))
    max_lp_se_py_st = float(np.max(np.abs(py_irf_s["se"] - st_irf_s["se"])))
    max_lp_hac_se_py_r = float(np.max(np.abs(py_ih_s["se"] - r_ih_s["se"])))
    max_lp_hac_se_py_st = float(np.max(np.abs(py_ih_s["se"] - st_ih_s["se"])))

    py_iv_s = py_iv["coef_diagnostics"].sort_values("term").reset_index(drop=True)
    r_iv_s = r_iv.sort_values("term").reset_index(drop=True)
    st_iv_s = st_iv.sort_values("term").reset_index(drop=True)

    py_ivh_s = py_iv_hac["coef_diagnostics"].sort_values("term").reset_index(drop=True)
    r_ivh_s = r_iv_hac.sort_values("term").reset_index(drop=True)
    st_ivh_s = st_iv_hac.sort_values("term").reset_index(drop=True)

    max_iv_beta_py_r = float(np.max(np.abs(py_iv_s["estimate"] - r_iv_s["estimate"])))
    max_iv_beta_py_st = float(np.max(np.abs(py_iv_s["estimate"] - st_iv_s["estimate"])))
    max_iv_se_py_r = float(np.max(np.abs(py_iv_s["se"] - r_iv_s["se"])))
    max_iv_se_py_st = float(np.max(np.abs(py_iv_s["se"] - st_iv_s["se"])))
    max_iv_hac_se_py_r = float(np.max(np.abs(py_ivh_s["se"] - r_ivh_s["se"])))
    max_iv_hac_se_py_st = float(np.max(np.abs(py_ivh_s["se"] - st_ivh_s["se"])))

    all_diffs = [
        max_lp_beta_py_r, max_lp_beta_py_st, max_lp_se_py_r, max_lp_se_py_st,
        max_lp_hac_se_py_r, max_lp_hac_se_py_st,
        max_iv_beta_py_r, max_iv_beta_py_st, max_iv_se_py_r, max_iv_se_py_st,
        max_iv_hac_se_py_r, max_iv_hac_se_py_st,
    ]
    max_diff_all = max(all_diffs)
    assert max_diff_all < 1e-6, f"Cross-language parity exceeded 1e-6: {all_diffs}"

    assert abs(float(py_frag["beta"][2]) - float(r_sum["b_frag_inter"])) < 1e-6
    assert abs(float(py_frag["beta"][2]) - float(st_sum["b_frag_inter"])) < 1e-6
    assert abs(float(py_hyst["beta_post_crossing"]) - float(r_sum["b_post_crossing"])) < 1e-6
    assert abs(float(py_hyst["beta_post_crossing"]) - float(st_sum["b_post_crossing"])) < 1e-6
    assert abs(float(py_iv["first_stage_f"]) - float(r_sum["first_stage_f"])) < 1e-5
    assert abs(float(py_iv["first_stage_f"]) - float(st_sum["first_stage_f"])) < 1e-5
    assert int(py_iv["weak_iv_flag"]) == int(r_sum["weak_iv_flag"]) == int(st_sum["weak_iv_flag"]) == 0
    assert py_reb["summary"]["conservation_residual"] < 1e-9
    assert float(r_sum["conservation_residual"]) < 1e-9
    assert float(st_sum["conservation_residual"]) < 1e-9

    ar_p_diff_r = abs(float(py_iv["anderson_rubin"]["ar_p_value_zero"]) - float(r_sum["ar_p_zero"]))
    ar_p_diff_st = abs(float(py_iv["anderson_rubin"]["ar_p_value_zero"]) - float(st_sum["ar_p_zero"]))
    ar_lo_diff_r = abs(float(py_iv["anderson_rubin"]["ar_ci_low"]) - float(r_sum["ar_ci_low"]))
    ar_lo_diff_st = abs(float(py_iv["anderson_rubin"]["ar_ci_low"]) - float(st_sum["ar_ci_low"]))
    ar_hi_diff_r = abs(float(py_iv["anderson_rubin"]["ar_ci_high"]) - float(r_sum["ar_ci_high"]))
    ar_hi_diff_st = abs(float(py_iv["anderson_rubin"]["ar_ci_high"]) - float(st_sum["ar_ci_high"]))
    max_ar_diff = max(ar_p_diff_r, ar_p_diff_st, ar_lo_diff_r, ar_lo_diff_st, ar_hi_diff_r, ar_hi_diff_st)
    assert max_ar_diff < 1e-6, f"Anderson-Rubin parity exceeded 1e-6: {max_ar_diff}"

    # 6. Provenance ledger, figure gallery, scorecard, and replication badge
    ledger = InvariantLedger.load_or_create(manifest_path, run_id=run_id)
    ledger.log_command("python benchmarks/run_cross_language_cert.py", language="python")
    ledger.log_command("Rscript benchmarks/run_r_cert.R", language="r")
    ledger.log_command("StataMP-64 /e do benchmarks/run_stata_cert.do", language="stata")
    ledger.record_invariant("lp_parity_py_r", True, max(max_lp_beta_py_r, max_lp_se_py_r, max_lp_hac_se_py_r), 1e-6, "LP beta, CR1 SE & Spatial HAC SE parity")
    ledger.record_invariant("lp_parity_py_stata", True, max(max_lp_beta_py_st, max_lp_se_py_st, max_lp_hac_se_py_st), 1e-6, "LP beta, CR1 SE & Spatial HAC SE parity")
    ledger.record_invariant("iv_parity_py_r", True, max(max_iv_beta_py_r, max_iv_se_py_r, max_iv_hac_se_py_r), 1e-6, "2SLS IV beta, CR1 SE & Spatial HAC SE parity")
    ledger.record_invariant("iv_parity_py_stata", True, max(max_iv_beta_py_st, max_iv_se_py_st, max_iv_hac_se_py_st), 1e-6, "2SLS IV beta, CR1 SE & Spatial HAC SE parity")
    ledger.save()

    parity_table = pd.DataFrame(
        [
            {"Check": "LP Beta Max Diff (Py vs R)", "Value": max_lp_beta_py_r, "Tolerance": 1e-6, "Status": "PASS"},
            {"Check": "LP Beta Max Diff (Py vs Stata)", "Value": max_lp_beta_py_st, "Tolerance": 1e-6, "Status": "PASS"},
            {"Check": "LP CR1 SE Max Diff (Py vs R)", "Value": max_lp_se_py_r, "Tolerance": 1e-6, "Status": "PASS"},
            {"Check": "LP CR1 SE Max Diff (Py vs Stata)", "Value": max_lp_se_py_st, "Tolerance": 1e-6, "Status": "PASS"},
            {"Check": "LP Spatial-HAC SE Max Diff (Py vs R)", "Value": max_lp_hac_se_py_r, "Tolerance": 1e-6, "Status": "PASS"},
            {"Check": "LP Spatial-HAC SE Max Diff (Py vs Stata)", "Value": max_lp_hac_se_py_st, "Tolerance": 1e-6, "Status": "PASS"},
            {"Check": "IV Beta Max Diff (Py vs R)", "Value": max_iv_beta_py_r, "Tolerance": 1e-6, "Status": "PASS"},
            {"Check": "IV Beta Max Diff (Py vs Stata)", "Value": max_iv_beta_py_st, "Tolerance": 1e-6, "Status": "PASS"},
            {"Check": "IV CR1 SE Max Diff (Py vs R)", "Value": max_iv_se_py_r, "Tolerance": 1e-6, "Status": "PASS"},
            {"Check": "IV CR1 SE Max Diff (Py vs Stata)", "Value": max_iv_se_py_st, "Tolerance": 1e-6, "Status": "PASS"},
            {"Check": "IV Spatial-HAC SE Max Diff (Py vs R)", "Value": max_iv_hac_se_py_r, "Tolerance": 1e-6, "Status": "PASS"},
            {"Check": "IV Spatial-HAC SE Max Diff (Py vs Stata)", "Value": max_iv_hac_se_py_st, "Tolerance": 1e-6, "Status": "PASS"},
            {"Check": "Anderson-Rubin CI/p Max Diff (Py/R/Stata)", "Value": max_ar_diff, "Tolerance": 1e-6, "Status": "PASS"},
        ]
    )
    export_latex_table(parity_table, ROOT / "outputs" / "tables" / "parity_summary.tex", caption="Cross-Language Numerical Parity Certification", run_id=run_id)

    fig_dir = ROOT / "outputs" / "figures"
    export_irf_figure(py_irf, fig_dir / "benchmark_irf.pdf", run_id=run_id)
    th = estimate_threshold_panel(panel, n_grid=20, n_boot=19, seed=2026)
    sb = reconcile_multiscale(panel, spatial_levels=("unit_id", "region_id"), temporal_windows=(1, 2, 4))
    placebo = run_lead_placebo(panel, leads=(1, 2))
    net_null = run_network_permutation_null(panel, weights, n_perm=19, seed=2026)

    export_threshold_profile_figure(th["profile"], th["tau_hat"], fig_dir / "threshold_profile.pdf", run_id=run_id)
    export_ews_trajectory_figure(panel, str(panel["unit_id"].iloc[0]), 0.65, fig_dir / "ews_trajectory.pdf", run_id=run_id)
    export_rebound_waterfall_figure(py_reb["summary"], fig_dir / "rebound_waterfall.pdf", run_id=run_id)
    export_scalebridge_figure(sb["sensitivity_curve"], fig_dir / "scalebridge_curve.pdf", run_id=run_id)
    export_permutation_null_figure(net_null, fig_dir / "permutation_null.pdf", run_id=run_id)

    audit = {
        "run_id": run_id,
        "first_stage_f": py_iv["first_stage_f"],
        "moran_i": py_iv["moran_i"],
        "spatial_confound_flag": py_iv["spatial_confound_flag"],
        "collider_risk_flag": py_iv["collider_risk_flag"],
        "placebo_passed": bool(placebo["placebo_passed"].all()),
        "network_null_p": net_null["empirical_p_value"],
        "conservation_residual": py_reb["summary"]["conservation_residual"],
        "max_parity_diff": max_diff_all,
        "scalebridge_cv": sb["elasticity_cv"],
    }
    generate_referee_scorecard(audit, ROOT / "outputs" / "scorecard.html", ROOT / "outputs" / "scorecard.md", run_id=run_id)
    generate_replication_badge(ROOT / "outputs" / "tippingtrace_badge.svg", run_id=run_id, max_parity_diff=max_diff_all)

    report = {
        "status": "CERTIFIED",
        "run_id": run_id,
        "max_lp_beta_diff_py_r": max_lp_beta_py_r,
        "max_lp_beta_diff_py_stata": max_lp_beta_py_st,
        "max_lp_se_diff_py_r": max_lp_se_py_r,
        "max_lp_se_diff_py_stata": max_lp_se_py_st,
        "max_lp_hac_se_diff_py_r": max_lp_hac_se_py_r,
        "max_lp_hac_se_diff_py_stata": max_lp_hac_se_py_st,
        "max_iv_beta_diff_py_r": max_iv_beta_py_r,
        "max_iv_beta_diff_py_stata": max_iv_beta_py_st,
        "max_iv_se_diff_py_r": max_iv_se_py_r,
        "max_iv_se_diff_py_stata": max_iv_se_py_st,
        "max_iv_hac_se_diff_py_r": max_iv_hac_se_py_r,
        "max_iv_hac_se_diff_py_stata": max_iv_hac_se_py_st,
        "max_anderson_rubin_diff": max_ar_diff,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run_certification()
