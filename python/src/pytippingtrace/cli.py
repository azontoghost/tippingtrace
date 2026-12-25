"""CLI interface for pytippingtrace: benchmark, validation, Stata/Parquet bridging, and manifest audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .benchmark import generate_benchmark_dataset
from .contract import (
    InvariantLedger,
    read_contract_parquet,
    write_contract_parquet,
)
from .tipping import estimate_state_dependent_lp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tippingtrace", description="pytippingtrace CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("benchmark", help="Generate synthetic benchmark Parquet + .dta bridge + LP outputs")
    p_bench.add_argument("--out-dir", required=True)
    p_bench.add_argument("--seed", type=int, default=2026)

    p_b2d = sub.add_parser("bridge-to-dta", help="Convert contract Parquet file to Stata .dta bridge")
    p_b2d.add_argument("--parquet", required=True)
    p_b2d.add_argument("--artifact", required=True)
    p_b2d.add_argument("--dta", required=True)

    p_b2p = sub.add_parser("bridge-to-parquet", help="Convert Stata .dta or CSV file to validated contract Parquet")
    p_b2p.add_argument("--input", required=True)
    p_b2p.add_argument("--artifact", required=True)
    p_b2p.add_argument("--parquet", required=True)

    p_val = sub.add_parser("validate", help="Validate a Parquet artifact against schemas/contract.json")
    p_val.add_argument("--parquet", required=True)
    p_val.add_argument("--artifact", required=True)

    p_aud = sub.add_parser("audit", help="Verify manifest.json artifact SHA-256 checksums")
    p_aud.add_argument("--manifest", required=True)

    p_spec = sub.add_parser("run-spec", help="Execute a declarative YAML/JSON study specification")
    p_spec.add_argument("--spec", required=True)
    p_spec.add_argument("--out-dir", default=None)

    p_app = sub.add_parser("online-appendix", help="Generate ready-to-compile online_appendix.tex from an output folder")
    p_app.add_argument("--out-dir", required=True)
    p_app.add_argument("--run-id", default="")

    p_init = sub.add_parser("init", help="Scaffold a journal-ready polyglot replication workspace")
    p_init.add_argument("project_dir")
    p_init.add_argument("--name", default="my_tipping_study")

    p_pb = sub.add_parser("policy-brief", help="Generate a 1-page executive policy brief from summary JSON")
    p_pb.add_argument("--input", required=True)
    p_pb.add_argument("--out-dir", required=True)
    p_pb.add_argument("--run-id", default="")

    p_sr = sub.add_parser("stream-reanalysis", help="Run out-of-core tiled reanalysis compound + EWS streaming")
    p_sr.add_argument("--out-parquet", required=True)
    p_sr.add_argument("--n-lat", type=int, default=12)
    p_sr.add_argument("--n-lon", type=int, default=12)
    p_sr.add_argument("--n-time", type=int, default=16)
    p_sr.add_argument("--backend", default="auto")

    p_bt = sub.add_parser("bayes-tipping", help="Run Bayesian hierarchical regime-switching priors on a panel Parquet")
    p_bt.add_argument("--parquet", required=True)
    p_bt.add_argument("--draws", type=int, default=500)
    p_bt.add_argument("--chains", type=int, default=2)
    p_bt.add_argument("--out-json", default=None)

    args = parser.parse_args(argv)

    if args.cmd == "benchmark":
        out_dir = Path(args.out_dir)
        panel, weights = generate_benchmark_dataset(seed=args.seed)
        run_id = str(panel["run_id"].iloc[0])
        manifest_path = out_dir / "manifest.json"
        write_contract_parquet(
            panel,
            out_dir / "panel_compound.parquet",
            "panel_compound",
            metadata={"crs": "EPSG:4326", "spatial_scale": "unit", "temporal_cadence": "annual", "run_id": run_id},
            manifest_path=manifest_path,
        )
        write_contract_parquet(
            weights,
            out_dir / "weights_sparse.parquet",
            "weights_sparse",
            metadata={"run_id": run_id},
            manifest_path=manifest_path,
        )
        irf_df, coef_df = estimate_state_dependent_lp(panel, run_id=run_id)
        write_contract_parquet(irf_df, out_dir / "irf_regimes.parquet", "irf_regimes", metadata={"run_id": run_id}, manifest_path=manifest_path)
        write_contract_parquet(coef_df, out_dir / "coef_diagnostics.parquet", "coef_diagnostics", metadata={"run_id": run_id}, manifest_path=manifest_path)
        print(json.dumps({"status": "ok", "run_id": run_id, "out_dir": str(out_dir)}))
        return 0

    if args.cmd == "bridge-to-dta":
        df, _ = read_contract_parquet(args.parquet, args.artifact)
        from .contract import _prepare_stata_df
        _prepare_stata_df(df).to_stata(args.dta, write_index=False, version=118)
        print(json.dumps({"status": "ok", "dta": args.dta, "n_rows": len(df)}))
        return 0

    if args.cmd == "bridge-to-parquet":
        in_p = Path(args.input)
        df = pd.read_stata(in_p) if in_p.suffix.lower() == ".dta" else pd.read_csv(in_p)
        write_contract_parquet(df, args.parquet, args.artifact, write_stata_bridge=False)
        print(json.dumps({"status": "ok", "parquet": args.parquet, "n_rows": len(df)}))
        return 0

    if args.cmd == "validate":
        df, meta = read_contract_parquet(args.parquet, args.artifact)
        print(json.dumps({"status": "valid", "n_rows": len(df), "metadata": meta}))
        return 0

    if args.cmd == "audit":
        with Path(args.manifest).open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        ledger = InvariantLedger(args.manifest, run_id=data["run_id"])
        ledger.data = data
        checks = ledger.verify_artifacts()
        all_ok = all(checks.values())
        print(json.dumps({"status": "ok" if all_ok else "failed", "artifacts": checks}))
        return 0 if all_ok else 1

    if args.cmd == "run-spec":
        from .spec import run_study_spec

        res = run_study_spec(args.spec, out_dir=args.out_dir)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "online-appendix":
        from .appendix import generate_online_appendix

        app = generate_online_appendix(args.out_dir, run_id=args.run_id)
        print(json.dumps({"status": "ok", "online_appendix_tex": str(app)}))
        return 0

    if args.cmd == "init":
        from .scaffold import scaffold_project

        res = scaffold_project(args.project_dir, project_name=args.name)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "policy-brief":
        from .policy_brief import generate_policy_brief

        with Path(args.input).open("r", encoding="utf-8") as fh:
            summary_data = json.load(fh)
        out_p = Path(args.out_dir)
        res = generate_policy_brief(
            summary_data,
            html_path=out_p / "policy_brief.html",
            md_path=out_p / "policy_brief.md",
            tex_path=out_p / "policy_brief.tex",
            run_id=args.run_id,
        )
        print(json.dumps({"status": "ok", "outputs": res}, indent=2))
        return 0

    if args.cmd == "stream-reanalysis":
        import numpy as np
        import xarray as xr
        from .distributed import process_reanalysis_out_of_core

        rng = np.random.default_rng(2026)
        times = np.arange(2005, 2005 + args.n_time)
        lats = np.linspace(-10.0, 10.0, args.n_lat)
        lons = np.linspace(-10.0, 10.0, args.n_lon)
        base = rng.normal(0.0, 1.0, (args.n_time, args.n_lat, args.n_lon))
        ds = xr.Dataset(
            {
                "heat_anom": (("time", "lat", "lon"), 0.7 * base + rng.normal(0.0, 0.5, base.shape)),
                "drought_anom": (("time", "lat", "lon"), 0.6 * base + rng.normal(0.0, 0.5, base.shape)),
            },
            coords={"time": times, "lat": lats, "lon": lons},
        )
        res = process_reanalysis_out_of_core(ds, args.out_parquet, ["heat_anom", "drought_anom"], backend=args.backend)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "bayes-tipping":
        from .bayesian import estimate_bayesian_hierarchical_tipping

        df, _ = read_contract_parquet(args.parquet, "panel_compound")
        res = estimate_bayesian_hierarchical_tipping(df, n_draws=args.draws, burnin=150, n_chains=args.chains)
        out_payload = {
            "population_posteriors": res["population_posteriors"],
            "prob_tipped_more_severe": res["prob_tipped_more_severe"],
            "n_obs": res["n_obs"],
            "n_units": res["n_units"],
        }
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        print(json.dumps(out_payload, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
