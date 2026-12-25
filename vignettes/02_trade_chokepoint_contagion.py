"""Vignette 2: Trade & Supply-Chain Chokepoint Contagion, Shift-Share Recentering & Rebound."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from pytippingtrace import (  # noqa: E402
    build_weights_sparse,
    decompose_telecoupling_rebound,
    estimate_spillover_iv,
    export_permutation_null_figure,
    export_rebound_waterfall_figure,
    generate_benchmark_dataset,
    recenter_shift_share_iv,
    run_network_permutation_null,
)


def main() -> None:
    out_dir = ROOT / "outputs" / "vignettes" / "02_supply_chain"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel, weights = generate_benchmark_dataset(n_units=40, n_periods=36, seed=2027)
    run_id = str(panel["run_id"].iloc[0])

    W_sp, _ = build_weights_sparse(weights, return_sparse=True)
    recentered = recenter_shift_share_iv(panel, weights, origin_iv_col="origin_shock", n_perm=39, seed=2027)
    iv_res = estimate_spillover_iv(panel, weights, include_second_order=True, vcov_type="spatial_hac", run_id=run_id)
    rebound = decompose_telecoupling_rebound(panel, weights, iv_res, conservation_target=0.0)
    net_null = run_network_permutation_null(panel, weights, n_perm=19, seed=2027, n_jobs=2)

    export_rebound_waterfall_figure(rebound["summary"], out_dir / "rebound_waterfall.pdf", run_id=run_id)
    export_permutation_null_figure(net_null, out_dir / "network_null.pdf", run_id=run_id)

    print(
        f"Vignette 2 OK | sparse_nnz={W_sp.nnz} | hub_corr={recentered['hub_centrality_corr']:.3f} | "
        f"F={iv_res['first_stage_f']:.1f} | cons_res={rebound['summary']['conservation_residual']:.2e} | "
        f"net_null_p={net_null['empirical_p_value']:.3f}"
    )


if __name__ == "__main__":
    main()
