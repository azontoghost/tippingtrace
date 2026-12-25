"""Out-of-core bounded-memory Apache Parquet streaming for large compound-risk panels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def stream_parquet_compound_index(
    in_parquet: str | Path,
    out_parquet: str | Path,
    shock_cols: list[str],
    batch_size: int = 50000,
    tail_alpha: float = 0.5,
    output_col: str = "compound_index",
) -> dict[str, Any]:
    """Compute bounded [0, 1] compound stress index across large Parquet files in bounded memory."""
    if len(shock_cols) < 2:
        raise ValueError("Streaming compound indexing requires at least 2 shock columns.")

    in_path = Path(in_parquet)
    out_path = Path(out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(in_path)
    n_rows = pf.metadata.num_rows

    # Pass 1: streaming min/max & approximate quantile grid via reservoir sample (max 20,000 points)
    rng = np.random.default_rng(2026)
    samples: dict[str, list[np.ndarray]] = {c: [] for c in shock_cols}
    total_seen = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=shock_cols):
        df_b = batch.to_pandas()
        total_seen += len(df_b)
        take = max(1, int(min(len(df_b), max(1, 20000 * len(df_b) // max(n_rows, 1)))))
        idx = rng.choice(len(df_b), size=take, replace=False) if len(df_b) > take else np.arange(len(df_b))
        for c in shock_cols:
            vals = df_b[c].to_numpy(dtype=np.float64)[idx]
            samples[c].append(vals[np.isfinite(vals)])

    sorted_refs: dict[str, np.ndarray] = {}
    for c in shock_cols:
        arr = np.concatenate(samples[c]) if samples[c] else np.array([0.0, 1.0])
        sorted_refs[c] = np.sort(arr) if len(arr) > 0 else np.array([0.0, 1.0])

    # Pass 2: stream batches, map to empirical CDF via searchsorted, write output Parquet
    writer: pq.ParquetWriter | None = None
    batches_written = 0
    n_missing = 0
    w = np.full(len(shock_cols), 1.0 / len(shock_cols), dtype=np.float64)

    try:
        for batch in pf.iter_batches(batch_size=batch_size):
            df_b = batch.to_pandas()
            u_cols = []
            miss = np.zeros(len(df_b), dtype=bool)
            for c in shock_cols:
                vals = df_b[c].to_numpy(dtype=np.float64)
                is_fin = np.isfinite(vals)
                miss |= ~is_fin
                ref = sorted_refs[c]
                ranks = np.searchsorted(ref, np.where(is_fin, vals, 0.0), side="right")
                u = (ranks + 0.5) / (len(ref) + 1.0)
                u = np.where(is_fin, np.clip(u, 1e-6, 1.0 - 1e-6), 0.5)
                u_cols.append(u)

            u_mat = np.column_stack(u_cols)
            linear_part = u_mat @ w
            joint_tail = np.prod(np.power(u_mat, w), axis=1) * (1.0 - tail_alpha) + np.min(u_mat, axis=1) * tail_alpha
            df_b[output_col] = np.clip(0.5 * linear_part + 0.5 * joint_tail, 0.0, 1.0)
            df_b["missing_flag"] = miss.astype("int8")
            n_missing += int(miss.sum())

            tbl = pa.Table.from_pandas(df_b, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_path, tbl.schema, compression="snappy")
            writer.write_table(tbl)
            batches_written += 1
    finally:
        if writer is not None:
            writer.close()

    return {
        "in_parquet": str(in_path),
        "out_parquet": str(out_path),
        "n_rows": int(total_seen),
        "n_batches": int(batches_written),
        "n_missing": int(n_missing),
    }
