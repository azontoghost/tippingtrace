"""Computational runtime and peak-memory scaling benchmark for tippingtrace."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
import tracemalloc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from pytippingtrace import (
    estimate_bayesian_hierarchical_tipping,
    estimate_out_of_core_fe_lp,
    estimate_spillover_iv,
    estimate_state_dependent_lp,
    generate_benchmark_dataset,
    write_contract_parquet,
)


def _bench(fn) -> tuple[float, float]:
    tracemalloc.start()
    t0 = time.perf_counter()
    fn()
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return float(dt), float(peak / (1024.0 * 1024.0))


def main() -> None:
    rows = []

    # 1. State-Dependent LP (h=0..4, CR1) at N=1,000; 10,000; 50,000
    for n_u, n_t in [(40, 25), (200, 50), (500, 100)]:
        panel, weights = generate_benchmark_dataset(n_units=n_u, n_periods=n_t, seed=2026)
        n_obs = len(panel)
        dt, mem = _bench(lambda: estimate_state_dependent_lp(panel, threshold=0.65, horizons=(0, 1, 2, 3, 4), vcov_type="cluster_unit"))
        rows.append({"Estimator": "State-Dependent LP ($h=0\\dots 4$)", "N": n_obs, "Time_s": dt, "Peak_MB": mem})

        if n_obs <= 10000:
            dt_iv, mem_iv = _bench(lambda: estimate_spillover_iv(panel, weights, include_second_order=False))
            rows.append({"Estimator": "Spillover 2SLS IV + AR CI", "N": n_obs, "Time_s": dt_iv, "Peak_MB": mem_iv})

        if n_obs == 1000:
            dt_by, mem_by = _bench(lambda: estimate_bayesian_hierarchical_tipping(panel, n_draws=300, burnin=100, n_chains=2, seed=2026))
            rows.append({"Estimator": "Bayesian Hierarchical MCMC", "N": n_obs, "Time_s": dt_by, "Peak_MB": mem_by})

        if n_obs == 50000:
            with tempfile.TemporaryDirectory() as td:
                pq_path = Path(td) / "panel_50k.parquet"
                write_contract_parquet(panel, pq_path, "panel_compound", write_stata_bridge=False)
                dt_ooc, mem_ooc = _bench(lambda: estimate_out_of_core_fe_lp(pq_path, threshold=0.65, batch_size=10000))
                rows.append({"Estimator": "Out-of-Core Parquet FE LP", "N": n_obs, "Time_s": dt_ooc, "Peak_MB": mem_ooc})

    out_json = ROOT / "outputs" / "runtime_scaling_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Computational Runtime and Peak Traced Memory Scaling (\texttt{pytippingtrace})}",
        r"\label{tab:runtime_scaling}",
        r"\small",
        r"\begin{tabularx}{\textwidth}{Y r r r}",
        r"\toprule",
        r"Estimator & Panel Rows ($N$) & Wall Time (s) & Peak Memory (MB) \\",
        r"\midrule",
    ]
    for r in rows:
        tex_lines.append(f"{r['Estimator']} & ${r['N']:,}$ & ${r['Time_s']:.3f}$ & ${r['Peak_MB']:.2f}$ \\\\")
    tex_lines.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table}"])
    out_tex = ROOT / "outputs" / "tables" / "runtime_scaling.tex"
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
