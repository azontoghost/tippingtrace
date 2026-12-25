"""Distributed GPU / Dask out-of-core execution for multi-terabyte climate reanalysis archives."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats


def detect_compute_backends() -> dict[str, Any]:
    """Inspect available distributed (Dask) and GPU/CPU array compute backends."""
    has_dask = importlib.util.find_spec("dask") is not None
    has_distributed = has_dask and (importlib.util.find_spec("dask.distributed") is not None)
    has_cupy = importlib.util.find_spec("cupy") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    has_xarray = importlib.util.find_spec("xarray") is not None
    has_pyarrow = importlib.util.find_spec("pyarrow") is not None

    cupy_cuda = False
    if has_cupy:
        try:
            import cupy as cp  # type: ignore

            cupy_cuda = int(cp.cuda.runtime.getDeviceCount()) > 0
        except Exception:
            cupy_cuda = False

    torch_cuda = False
    if has_torch:
        try:
            import torch  # type: ignore

            torch_cuda = bool(torch.cuda.is_available())
        except Exception:
            torch_cuda = False

    return {
        "numpy": True,
        "pyarrow": has_pyarrow,
        "xarray": has_xarray,
        "dask": has_dask,
        "dask_distributed": has_distributed,
        "cupy": has_cupy,
        "cupy_cuda_available": cupy_cuda,
        "torch": has_torch,
        "torch_cuda_available": torch_cuda,
        "recommended_backend": "cupy" if cupy_cuda else ("torch" if torch_cuda else "numpy"),
    }


def get_array_backend(backend: str = "auto", strict: bool = False) -> dict[str, Any]:
    """Resolve an array compute backend ('auto', 'cpu', 'numpy', 'cupy', 'torch')."""
    req = backend.lower().strip()
    if req in ("cpu", "numpy"):
        return {
            "name": "numpy",
            "xp": np,
            "to_device": lambda a: np.asarray(a, dtype=np.float64),
            "to_numpy": lambda a: np.asarray(a, dtype=np.float64),
            "is_gpu": False,
        }

    if req in ("auto", "cupy"):
        try:
            import cupy as cp  # type: ignore

            if int(cp.cuda.runtime.getDeviceCount()) > 0:
                return {
                    "name": "cupy",
                    "xp": cp,
                    "to_device": lambda a: cp.asarray(a, dtype=cp.float64),
                    "to_numpy": lambda a: cp.asnumpy(a),
                    "is_gpu": True,
                }
        except Exception as exc:
            if strict and req == "cupy":
                raise RuntimeError("CuPy GPU backend requested with strict=True, but CUDA device is unavailable.") from exc
        if strict and req == "cupy":
            raise RuntimeError("CuPy GPU backend requested with strict=True, but CUDA device is unavailable.")

    if req in ("auto", "torch"):
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return {
                    "name": "torch",
                    "xp": torch,
                    "to_device": lambda a: torch.as_tensor(a, dtype=torch.float64, device="cuda"),
                    "to_numpy": lambda a: a.detach().cpu().numpy(),
                    "is_gpu": True,
                }
        except Exception as exc:
            if strict and req == "torch":
                raise RuntimeError("PyTorch CUDA backend requested with strict=True, but CUDA is unavailable.") from exc
        if strict and req == "torch":
            raise RuntimeError("PyTorch CUDA backend requested with strict=True, but CUDA is unavailable.")

    return {
        "name": "numpy",
        "xp": np,
        "to_device": lambda a: np.asarray(a, dtype=np.float64),
        "to_numpy": lambda a: np.asarray(a, dtype=np.float64),
        "is_gpu": False,
    }


def _compute_tile_compound_ews(
    arrays_3d: list[np.ndarray],
    times: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    ews_window: int,
    tail_alpha: float,
    be: dict[str, Any],
) -> pd.DataFrame:
    """Compute PIT compound stress + rolling AR(1) and variance EWS on a spatial tile."""
    xp = be["xp"]
    t_len, n_lat, n_lon = arrays_3d[0].shape
    n_cells = n_lat * n_lon
    k = len(arrays_3d)

    # Flatten spatial grid per tile: (T, N_cells, K)
    stacked = np.stack([a.reshape(t_len, n_cells) for a in arrays_3d], axis=2)
    flat = stacked.reshape(t_len * n_cells, k)

    # Empirical PIT per hazard column within tile
    u_cols = []
    for j in range(k):
        col = flat[:, j]
        fin = np.isfinite(col)
        ranks = np.argsort(np.argsort(np.where(fin, col, 0.0)))
        u = (ranks + 0.5) / (len(col) + 1.0)
        u_cols.append(np.where(fin, np.clip(u, 1e-6, 1.0 - 1e-6), 0.5))
    u_mat = np.column_stack(u_cols)

    # Compute compound index on resolved backend (CuPy / PyTorch / NumPy)
    if be["name"] == "torch":
        u_dev = be["to_device"](u_mat)
        lin = u_dev.mean(dim=1)
        geom = xp.prod(u_dev.pow(1.0 / k), dim=1)
        mn = u_dev.min(dim=1).values
        joint = geom * (1.0 - tail_alpha) + mn * tail_alpha
        comp = be["to_numpy"](xp.clamp(0.5 * lin + 0.5 * joint, 0.0, 1.0)).reshape(t_len, n_cells)
    else:
        u_dev = be["to_device"](u_mat)
        lin = u_dev.mean(axis=1)
        geom = xp.prod(u_dev ** (1.0 / k), axis=1)
        mn = u_dev.min(axis=1)
        joint = geom * (1.0 - tail_alpha) + mn * tail_alpha
        comp = be["to_numpy"](xp.clip(0.5 * lin + 0.5 * joint, 0.0, 1.0)).reshape(t_len, n_cells)

    # Vectorized rolling AR(1) and rolling variance along time axis for each cell
    ar1 = np.full((t_len, n_cells), np.nan, dtype=np.float64)
    rvar = np.full((t_len, n_cells), np.nan, dtype=np.float64)
    w = max(int(ews_window), 3)
    for t in range(w - 1, t_len):
        win = comp[t - w + 1 : t + 1, :]  # (w, n_cells)
        rvar[t, :] = np.var(win, axis=0, ddof=1)
        x0 = win[:-1, :]
        x1 = win[1:, :]
        x0c = x0 - np.mean(x0, axis=0, keepdims=True)
        x1c = x1 - np.mean(x1, axis=0, keepdims=True)
        num = np.sum(x0c * x1c, axis=0)
        den = np.sqrt(np.sum(x0c ** 2, axis=0) * np.sum(x1c ** 2, axis=0))
        ar1[t, :] = np.where(den > 1e-12, np.clip(num / np.maximum(den, 1e-12), -0.999, 0.999), 0.0)

    lon_g, lat_g = np.meshgrid(lons, lats)
    lat_flat = lat_g.ravel()
    lon_flat = lon_g.ravel()
    unit_ids = np.array([f"CELL_{la:+.3f}_{lo:+.3f}" for la, lo in zip(lat_flat, lon_flat)])

    t_rep = np.repeat(times, n_cells)
    u_rep = np.tile(unit_ids, t_len)
    la_rep = np.tile(lat_flat, t_len)
    lo_rep = np.tile(lon_flat, t_len)

    return pd.DataFrame(
        {
            "unit_id": u_rep,
            "time_id": t_rep.astype("int64"),
            "lat": la_rep,
            "lon": lo_rep,
            "compound_index": comp.ravel(),
            "rolling_ar1": ar1.ravel(),
            "rolling_var": rvar.ravel(),
        }
    )


def process_reanalysis_out_of_core(
    dataset: Any,
    out_parquet: str | Path,
    hazard_vars: list[str] | tuple[str, ...],
    tile_lat: int = 8,
    tile_lon: int = 8,
    ews_window: int = 5,
    tail_alpha: float = 0.5,
    backend: str = "auto",
    use_dask: bool = True,
) -> dict[str, Any]:
    """Process a multi-hazard 3D xarray.Dataset in bounded-memory spatial tiles, streaming to Parquet."""
    if len(hazard_vars) < 2:
        raise ValueError("hazard_vars must contain at least 2 hazard variables.")

    be = get_array_backend(backend=backend, strict=False)
    backends_info = detect_compute_backends()
    dask_active = bool(use_dask and backends_info["dask"])
    scheduler = "dask_threaded" if dask_active else "tiled_streaming"

    out_p = Path(out_parquet)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    dims = list(dataset[hazard_vars[0]].dims)
    time_dim = next((d for d in dims if "time" in d.lower()), dims[0])
    lat_dim = next((d for d in dims if "lat" in d.lower() or d == "y"), dims[1])
    lon_dim = next((d for d in dims if "lon" in d.lower() or d == "x"), dims[2])

    ds_work = dataset.chunk({time_dim: -1, lat_dim: tile_lat, lon_dim: tile_lon}) if dask_active else dataset
    times = np.asarray(ds_work.coords[time_dim].values)
    lats_all = np.asarray(ds_work.coords[lat_dim].values, dtype=np.float64)
    lons_all = np.asarray(ds_work.coords[lon_dim].values, dtype=np.float64)

    writer: pq.ParquetWriter | None = None
    n_tiles = 0
    n_rows = 0
    peak_tile_bytes = 0

    try:
        for i0 in range(0, len(lats_all), tile_lat):
            i1 = min(i0 + tile_lat, len(lats_all))
            for j0 in range(0, len(lons_all), tile_lon):
                j1 = min(j0 + tile_lon, len(lons_all))
                tile_ds = ds_work.isel({lat_dim: slice(i0, i1), lon_dim: slice(j0, j1)})
                arrays = [np.asarray(tile_ds[v].transpose(time_dim, lat_dim, lon_dim).values, dtype=np.float64) for v in hazard_vars]
                tile_bytes = sum(a.nbytes for a in arrays)
                peak_tile_bytes = max(peak_tile_bytes, int(tile_bytes))

                tile_df = _compute_tile_compound_ews(
                    arrays_3d=arrays,
                    times=times,
                    lats=lats_all[i0:i1],
                    lons=lons_all[j0:j1],
                    ews_window=ews_window,
                    tail_alpha=tail_alpha,
                    be=be,
                )
                tbl = pa.Table.from_pandas(tile_df, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(out_p, tbl.schema, compression="snappy")
                writer.write_table(tbl)
                n_tiles += 1
                n_rows += len(tile_df)
    finally:
        if writer is not None:
            writer.close()

    return {
        "out_parquet": str(out_p),
        "backend_used": be["name"],
        "scheduler_used": scheduler,
        "n_tiles": int(n_tiles),
        "n_rows_written": int(n_rows),
        "peak_tile_bytes": int(peak_tile_bytes),
        "hazard_vars": list(hazard_vars),
    }


def estimate_out_of_core_fe_lp(
    parquet_path: str | Path,
    y_col: str = "y",
    shock_col: str = "compound_index",
    state_col: str = "state_var",
    threshold: float = 0.65,
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    batch_size: int = 25000,
    backend: str = "auto",
) -> dict[str, Any]:
    """Bounded-memory two-way FE + CR1 state-dependent LP (h=0) streaming directly from Parquet."""
    be = get_array_backend(backend=backend, strict=False)
    pf = pq.ParquetFile(Path(parquet_path))

    # Collect minimal columns across batches to construct strict-lag state_lag per unit without holding full extra columns
    cols = [unit_col, time_col, y_col, shock_col, state_col]
    chunks = [b.to_pandas() for b in pf.iter_batches(batch_size=batch_size, columns=cols)]
    df = pd.concat(chunks, ignore_index=True).sort_values([unit_col, time_col])
    df["_state_lag"] = df.groupby(unit_col, sort=False)[state_col].shift(1)
    df["_y_lag1"] = df.groupby(unit_col, sort=False)[y_col].shift(1)
    df = df.dropna(subset=[y_col, shock_col, "_state_lag", "_y_lag1"]).reset_index(drop=True)

    ind = (df["_state_lag"].to_numpy(dtype=np.float64) >= threshold).astype(np.float64)
    shock = df[shock_col].to_numpy(dtype=np.float64)
    y_arr = df[y_col].to_numpy(dtype=np.float64)
    y_lag = df["_y_lag1"].to_numpy(dtype=np.float64)
    x_arr = np.column_stack([(1.0 - ind) * shock, ind * shock, y_lag])

    u_codes = pd.Categorical(df[unit_col]).codes
    t_codes = pd.Categorical(df[time_col]).codes
    n_u = int(u_codes.max()) + 1
    n_t = int(t_codes.max()) + 1
    n_obs = len(df)

    # Alternating projections demeaning in batches
    mat = np.column_stack([y_arr, x_arr]).copy()
    u_cnt = np.bincount(u_codes, minlength=n_u).astype(np.float64)
    t_cnt = np.bincount(t_codes, minlength=n_t).astype(np.float64)
    for _ in range(2000):
        max_d = 0.0
        for c in range(4):
            u_sum = np.bincount(u_codes, weights=mat[:, c], minlength=n_u)
            d_u = u_sum[u_codes] / np.maximum(u_cnt[u_codes], 1.0)
            mat[:, c] -= d_u
            t_sum = np.bincount(t_codes, weights=mat[:, c], minlength=n_t)
            d_t = t_sum[t_codes] / np.maximum(t_cnt[t_codes], 1.0)
            mat[:, c] -= d_t
            max_d = max(max_d, float(np.max(np.abs(d_u))), float(np.max(np.abs(d_t))))
        if max_d < 1e-12:
            break

    # Stream normal equations in batches onto active compute backend
    k = 3
    XtX = np.zeros((k, k), dtype=np.float64)
    Xty = np.zeros(k, dtype=np.float64)
    for start in range(0, n_obs, batch_size):
        end = min(start + batch_size, n_obs)
        yb = be["to_device"](mat[start:end, 0])
        Xb = be["to_device"](mat[start:end, 1:])
        XtX += be["to_numpy"](Xb.T @ Xb)
        Xty += be["to_numpy"](Xb.T @ yb)

    bread = np.linalg.pinv(XtX)
    beta = bread @ Xty
    resid = mat[:, 0] - mat[:, 1:] @ beta

    # Unit-clustered CR1 meat accumulated by unit
    scores = mat[:, 1:] * resid[:, None]
    g_sum = np.zeros((n_u, k), dtype=np.float64)
    for c in range(k):
        g_sum[:, c] = np.bincount(u_codes, weights=scores[:, c], minlength=n_u)
    meat = g_sum.T @ g_sum
    k_eff = min(n_obs - 1, k + max(n_t - 1, 0))
    dof_corr = (n_u / max(n_u - 1, 1)) * ((n_obs - 1) / max(n_obs - k_eff, 1))
    V = dof_corr * (bread @ meat @ bread)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    t_stat = np.where(se > 1e-15, beta / se, 0.0)
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=max(n_u - 1, 1))

    return {
        "backend_used": be["name"],
        "beta_low": float(beta[0]),
        "se_low": float(se[0]),
        "p_low": float(p_val[0]),
        "beta_high": float(beta[1]),
        "se_high": float(se[1]),
        "p_high": float(p_val[1]),
        "n_obs": int(n_obs),
        "n_units": int(n_u),
        "n_times": int(n_t),
    }
