"""Pillar 1: Compound & co-occurring shock indexing, copula tail dependence, and spatial alignment."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats


def probability_integral_transform(values: np.ndarray | pd.Series) -> np.ndarray:
    """Compute empirical probability integral transform u in (0, 1) preserving NaNs."""
    arr = np.asarray(values, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    n = int(valid.sum())
    if n == 0:
        return out
    ranks = stats.rankdata(arr[valid], method="average")
    out[valid] = ranks / (n + 1.0)
    return out


def _clayton_loglik(theta: float, u: np.ndarray, v: np.ndarray) -> float:
    if theta <= 1e-6:
        return -1e12
    term1 = np.log1p(theta)
    term2 = -(1.0 + theta) * (np.log(u) + np.log(v))
    inside = np.power(u, -theta) + np.power(v, -theta) - 1.0
    inside = np.maximum(inside, 1e-12)
    term3 = -(2.0 + 1.0 / theta) * np.log(inside)
    return float(np.sum(term1 + term2 + term3))


def _gumbel_loglik(theta: float, u: np.ndarray, v: np.ndarray) -> float:
    if theta < 1.0:
        return -1e12
    if theta == 1.0:
        return 0.0
    x = -np.log(u)
    y = -np.log(v)
    xt = np.power(x, theta)
    yt = np.power(y, theta)
    s = np.maximum(xt + yt, 1e-12)
    a = np.power(s, 1.0 / theta)
    log_c = -a
    log_deriv = (
        np.log(np.exp(-a))  # placeholder absorbed below
    )
    # Exact bivariate Gumbel copula density log c(u, v)
    log_density = (
        -a
        + (theta - 1.0) * (np.log(np.maximum(x, 1e-12)) + np.log(np.maximum(y, 1e-12)))
        + (1.0 / theta - 2.0) * np.log(s)
        + np.log(np.maximum(a + theta - 1.0, 1e-12))
        - (np.log(u) + np.log(v))
    )
    _ = (log_c, log_deriv)
    return float(np.sum(log_density))


def fit_bivariate_copula_tail(
    x: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    quantile_q: float = 0.85,
) -> dict[str, float]:
    """Estimate empirical upper/lower tail dependence and fit Clayton/Gumbel copula parameters."""
    u = probability_integral_transform(x)
    v = probability_integral_transform(y)
    valid = np.isfinite(u) & np.isfinite(v)
    u_v = np.clip(u[valid], 1e-6, 1.0 - 1e-6)
    v_v = np.clip(v[valid], 1e-6, 1.0 - 1e-6)
    if len(u_v) < 10:
        raise ValueError("Need at least 10 valid paired observations to fit copula tail dependence.")

    # Empirical upper and lower tail dependence coefficients at quantile_q
    q_hi = float(quantile_q)
    q_lo = 1.0 - q_hi
    upper_joint = float(np.mean((u_v > q_hi) & (v_v > q_hi)))
    lower_joint = float(np.mean((u_v < q_lo) & (v_v < q_lo)))
    lambda_upper_emp = upper_joint / max(1.0 - q_hi, 1e-6)
    lambda_lower_emp = lower_joint / max(q_lo, 1e-6)

    # Fit Clayton (lower tail) and Gumbel (upper tail) via bounded 1D optimization
    res_c = optimize.minimize_scalar(
        lambda th: -_clayton_loglik(th, u_v, v_v),
        bounds=(0.05, 15.0),
        method="bounded",
    )
    theta_clayton = float(res_c.x)
    lambda_clayton = float(2.0 ** (-1.0 / theta_clayton))

    res_g = optimize.minimize_scalar(
        lambda th: -_gumbel_loglik(th, u_v, v_v),
        bounds=(1.01, 15.0),
        method="bounded",
    )
    theta_gumbel = float(res_g.x)
    lambda_gumbel = float(2.0 - 2.0 ** (1.0 / theta_gumbel))

    tau, _ = stats.kendalltau(u_v, v_v)
    return {
        "n_valid": float(len(u_v)),
        "kendall_tau": float(0.0 if np.isnan(tau) else tau),
        "upper_joint_exceedance": upper_joint,
        "lower_joint_exceedance": lower_joint,
        "lambda_upper_empirical": float(np.clip(lambda_upper_emp, 0.0, 1.0)),
        "lambda_lower_empirical": float(np.clip(lambda_lower_emp, 0.0, 1.0)),
        "clayton_theta": theta_clayton,
        "clayton_lambda_lower": lambda_clayton,
        "gumbel_theta": theta_gumbel,
        "gumbel_lambda_upper": lambda_gumbel,
    }


def compute_compound_stress_index(
    df: pd.DataFrame,
    shock_cols: list[str],
    weights: list[float] | None = None,
    tail_alpha: float = 0.5,
    output_col: str = "compound_index",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct a monotonic, bounded [0, 1] copula-tail compound stress index and missingness flag."""
    if len(shock_cols) < 2:
        raise ValueError("Compound stress indexing requires at least two shock columns.")
    out = df.copy()
    n_shocks = len(shock_cols)
    if weights is None:
        w = np.full(n_shocks, 1.0 / n_shocks, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != n_shocks or np.any(w < 0) or np.sum(w) <= 0:
            raise ValueError("Weights must be non-negative and match shock_cols length.")
        w = w / np.sum(w)

    u_mat = np.column_stack([probability_integral_transform(out[c]) for c in shock_cols])
    missing_mask = np.any(~np.isfinite(u_mat), axis=1)
    out["missing_flag"] = missing_mask.astype("int8")

    # Impute missing PIT cells to median 0.5 only for index calculation while preserving missing_flag
    u_filled = np.where(np.isfinite(u_mat), u_mat, 0.5)
    # Convex blend of weighted average marginal quantile and joint minimum-tail (comonotonic intersection)
    linear_part = u_filled @ w
    joint_tail_part = np.prod(np.power(u_filled, w), axis=1) * (1.0 - tail_alpha) + np.min(u_filled, axis=1) * tail_alpha
    # Smooth strictly monotonic index in [0, 1] emphasizing concurrent extremes
    compound = 0.5 * linear_part + 0.5 * joint_tail_part
    out[output_col] = np.clip(compound, 0.0, 1.0)

    copula_stats = fit_bivariate_copula_tail(out[shock_cols[0]], out[shock_cols[1]])
    return out, {
        "shock_cols": list(shock_cols),
        "weights": w.tolist(),
        "tail_alpha": float(tail_alpha),
        "n_missing": int(missing_mask.sum()),
        "bivariate_copula": copula_stats,
    }


def align_gridded_to_panel(
    grid: Any,
    polygons: Any | None = None,
    unit_id_col: str = "unit_id",
    time_dim: str = "time",
    var_name: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Align an xarray DataArray/Dataset (optionally over GeoDataFrame polygons) into a tidy panel."""
    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError("xarray is required for align_gridded_to_panel.") from exc

    if isinstance(grid, xr.Dataset):
        if var_name is None:
            var_name = next(iter(grid.data_vars))
        da = grid[var_name]
    elif isinstance(grid, xr.DataArray):
        da = grid
        var_name = var_name or (da.name or "value")
    else:
        raise TypeError("grid must be an xarray.DataArray or xarray.Dataset.")

    crs_meta = str(da.attrs.get("crs", "EPSG:4326"))
    spatial_dims = [d for d in da.dims if d != time_dim]

    if polygons is not None:
        # Spatial aggregation by bounding-box/centroid containment (works without rasterstats)
        lat_dim = next((d for d in spatial_dims if "lat" in d.lower() or d == "y"), spatial_dims[0])
        lon_dim = next((d for d in spatial_dims if "lon" in d.lower() or d == "x"), spatial_dims[-1])
        lats = da.coords[lat_dim].values
        lons = da.coords[lon_dim].values
        lon_grid, lat_grid = np.meshgrid(lons, lats)

        records: list[dict[str, Any]] = []
        time_vals = da.coords[time_dim].values if time_dim in da.dims else np.array([0])
        for _, row in polygons.iterrows():
            geom = row.geometry
            minx, miny, maxx, maxy = geom.bounds
            mask = (lon_grid >= minx) & (lon_grid <= maxx) & (lat_grid >= miny) & (lat_grid <= maxy)
            if not np.any(mask):
                # Fallback to nearest cell to centroid
                cx, cy = geom.centroid.x, geom.centroid.y
                ix = int(np.argmin(np.abs(lons - cx)))
                iy = int(np.argmin(np.abs(lats - cy)))
                mask = np.zeros_like(lon_grid, dtype=bool)
                mask[iy, ix] = True

            for t_idx, t_val in enumerate(time_vals):
                slice_da = da.isel({time_dim: t_idx}) if time_dim in da.dims else da
                vals = np.asarray(slice_da.values, dtype=np.float64)[mask]
                finite = vals[np.isfinite(vals)]
                val = float(np.mean(finite)) if len(finite) > 0 else np.nan
                records.append(
                    {
                        "unit_id": str(row[unit_id_col]),
                        "time_id": int(t_val) if np.issubdtype(type(t_val), np.integer) else int(t_idx),
                        str(var_name): val,
                        "missing_flag": int(len(finite) == 0),
                    }
                )
        df = pd.DataFrame(records)
        spatial_scale = "polygon"
    else:
        df_raw = da.to_dataframe(name=str(var_name)).reset_index()
        if time_dim in df_raw.columns:
            df_raw = df_raw.rename(columns={time_dim: "time_id"})
        else:
            df_raw["time_id"] = 0
        # Build composite unit_id from spatial coordinates
        df_raw["unit_id"] = df_raw[spatial_dims].astype(str).agg("_".join, axis=1)
        df_raw["missing_flag"] = (~np.isfinite(df_raw[str(var_name)])).astype("int8")
        df = df_raw[["unit_id", "time_id", str(var_name), "missing_flag"]].copy()
        spatial_scale = "grid"

    provenance = {
        "crs": crs_meta,
        "spatial_scale": spatial_scale,
        "temporal_cadence": str(da.attrs.get("temporal_cadence", "discrete")),
        "n_rows": int(len(df)),
        "n_missing": int(df["missing_flag"].sum()),
    }
    return df, provenance


def fit_gpd_tail_margins(
    values: np.ndarray | pd.Series,
    threshold_q: float = 0.85,
) -> dict[str, Any]:
    """Fit Generalized Pareto Distribution (GPD) to upper peaks-over-threshold exceedances."""
    arr = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(arr)
    v = arr[valid]
    if len(v) < 20:
        raise ValueError("Need at least 20 finite observations for GPD peaks-over-threshold fitting.")

    u = float(np.quantile(v, threshold_q))
    exceedances = v[v > u] - u
    if len(exceedances) < 5:
        raise ValueError("Insufficient exceedances above threshold_q for GPD fit.")

    xi, _, sigma = stats.genpareto.fit(exceedances, floc=0.0)
    tail_prob = np.full_like(arr, np.nan, dtype=np.float64)
    p_u = float(np.mean(v <= u))
    below_u = valid & (arr <= u)
    above_u = valid & (arr > u)
    if np.any(below_u):
        pit = probability_integral_transform(arr)
        tail_prob[below_u] = pit[below_u]
    if np.any(above_u):
        exc_vals = arr[above_u] - u
        cdf_exc = stats.genpareto.cdf(exc_vals, c=xi, loc=0.0, scale=max(sigma, 1e-12))
        tail_prob[above_u] = np.clip(p_u + (1.0 - p_u) * cdf_exc, 0.0, 1.0 - 1e-6)

    return {
        "threshold_u": u,
        "shape_xi": float(xi),
        "scale_sigma": float(sigma),
        "n_exceedances": int(len(exceedances)),
        "tail_cdf": tail_prob,
    }


def compute_multihazard_vine_index(
    df: pd.DataFrame,
    shock_cols: list[str],
    tail_alpha: float = 0.55,
    output_col: str = "compound_vine_index",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct a C-vine multi-hazard compound index for 3+ concurrent shocks."""
    if len(shock_cols) < 3:
        raise ValueError("C-vine multihazard index requires at least 3 shock columns.")

    out = df.copy()
    k = len(shock_cols)
    u_mat = np.column_stack([probability_integral_transform(out[c]) for c in shock_cols])
    missing_mask = np.any(~np.isfinite(u_mat), axis=1)
    out["missing_flag"] = missing_mask.astype("int8")
    u_filled = np.where(np.isfinite(u_mat), np.clip(u_mat, 1e-6, 1.0 - 1e-6), 0.5)

    # Pairwise empirical upper tail dependence and Kendall tau matrix to select C-vine hub
    tau_mat = np.eye(k, dtype=np.float64)
    tail_mat = np.eye(k, dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            fit_ij = fit_bivariate_copula_tail(u_filled[:, i], u_filled[:, j])
            tau_mat[i, j] = tau_mat[j, i] = fit_ij["kendall_tau"]
            tail_mat[i, j] = tail_mat[j, i] = fit_ij["gumbel_lambda_upper"]

    hub_scores = np.sum(np.abs(tau_mat) + tail_mat, axis=1)
    hub_idx = int(np.argmax(hub_scores))
    hub_col = shock_cols[hub_idx]

    # Hub-conditioned Gumbel/minimum-tail pairwise joint terms
    pair_tails = []
    for j in range(k):
        if j == hub_idx:
            continue
        lam = max(tail_mat[hub_idx, j], 0.05)
        joint_ij = np.sqrt(u_filled[:, hub_idx] * u_filled[:, j]) * (1.0 - lam) + np.minimum(
            u_filled[:, hub_idx], u_filled[:, j]
        ) * lam
        pair_tails.append(joint_ij)

    vine_joint = np.mean(np.column_stack(pair_tails), axis=1)
    marginal_mean = np.mean(u_filled, axis=1)
    min_all = np.min(u_filled, axis=1)
    vine_index = (1.0 - tail_alpha) * (0.5 * marginal_mean + 0.5 * vine_joint) + tail_alpha * (
        0.5 * vine_joint + 0.5 * min_all
    )
    out[output_col] = np.clip(vine_index, 0.0, 1.0)

    return out, {
        "shock_cols": list(shock_cols),
        "vine_hub": hub_col,
        "kendall_tau_matrix": tau_mat.tolist(),
        "upper_tail_matrix": tail_mat.tolist(),
        "n_missing": int(missing_mask.sum()),
    }
