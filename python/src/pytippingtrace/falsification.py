"""Extension 5: Falsification, lead-placebo checks, network permutation nulls, and spatial surrogates."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .telecoupling import estimate_spillover_iv
from .tipping import ols_fe_vcov


def run_lead_placebo(
    df: pd.DataFrame,
    y_col: str = "y",
    shock_col: str = "compound_index",
    leads: tuple[int, ...] = (1, 2, 3),
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    vcov_type: str = "cluster_unit",
) -> pd.DataFrame:
    """Test future shock leads against current outcomes (pre-trend / placebo balance check)."""
    work = df.sort_values([unit_col, time_col]).copy()
    rows = []
    for k in leads:
        lead_col = f"_shock_lead_{k}"
        work[lead_col] = work.groupby(unit_col, sort=False)[shock_col].shift(-int(k))
        fit = ols_fe_vcov(work, y_col=y_col, x_cols=[lead_col], unit_col=unit_col, time_col=time_col, vcov_type=vcov_type)
        p_val = float(fit["p_value"][0])
        rows.append(
            {
                "lead": int(k),
                "estimate": float(fit["beta"][0]),
                "se": float(fit["se"][0]),
                "p_value": p_val,
                "placebo_passed": bool(p_val > 0.05),
                "n_obs": int(fit["n_obs"]),
            }
        )
    return pd.DataFrame(rows)


def _one_network_perm_draw(
    draw_seed: int,
    df: pd.DataFrame,
    weights_df: pd.DataFrame,
    units: list[str],
    y_col: str,
    own_shock_col: str,
    origin_iv_col: str,
    unit_col: str,
    time_col: str,
) -> float:
    rng = np.random.default_rng(draw_seed)
    perm_map = dict(zip(units, rng.permutation(units)))
    w_perm = weights_df.copy()
    w_perm["source_id"] = w_perm["source_id"].astype(str).map(lambda s: perm_map.get(s, s))
    w_perm["target_id"] = w_perm["target_id"].astype(str).map(lambda s: perm_map.get(s, s))
    res_p = estimate_spillover_iv(
        df,
        w_perm,
        y_col=y_col,
        own_shock_col=own_shock_col,
        origin_iv_col=origin_iv_col,
        include_second_order=False,
        unit_col=unit_col,
        time_col=time_col,
    )
    return float(res_p["coef_diagnostics"].loc[res_p["coef_diagnostics"]["term"] == "network_spillover_1", "estimate"].iloc[0])


def run_network_permutation_null(
    df: pd.DataFrame,
    weights_df: pd.DataFrame,
    n_perm: int = 49,
    seed: int = 2026,
    y_col: str = "y",
    own_shock_col: str = "compound_index",
    origin_iv_col: str = "origin_shock",
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Permute network edge targets/weights to test whether spillover estimate beats random rewiring."""
    obs_res = estimate_spillover_iv(
        df,
        weights_df,
        y_col=y_col,
        own_shock_col=own_shock_col,
        origin_iv_col=origin_iv_col,
        include_second_order=False,
        unit_col=unit_col,
        time_col=time_col,
    )
    obs_row = obs_res["coef_diagnostics"].loc[obs_res["coef_diagnostics"]["term"] == "network_spillover_1"].iloc[0]
    obs_beta = float(obs_row["estimate"])

    units = sorted(df[unit_col].astype(str).unique().tolist())
    if n_jobs == 1:
        null_betas = [
            _one_network_perm_draw(seed + i, df, weights_df, units, y_col, own_shock_col, origin_iv_col, unit_col, time_col)
            for i in range(n_perm)
        ]
    else:
        null_betas = Parallel(n_jobs=n_jobs)(
            delayed(_one_network_perm_draw)(
                seed + i, df, weights_df, units, y_col, own_shock_col, origin_iv_col, unit_col, time_col
            )
            for i in range(n_perm)
        )

    null_arr = np.asarray(null_betas, dtype=np.float64)
    emp_p = float((1.0 + np.sum(np.abs(null_arr) >= abs(obs_beta))) / (n_perm + 1.0))
    z_score = float((obs_beta - np.mean(null_arr)) / max(np.std(null_arr, ddof=1), 1e-12))
    return {
        "observed_spillover": obs_beta,
        "null_mean": float(np.mean(null_arr)),
        "null_sd": float(np.std(null_arr, ddof=1)),
        "empirical_p_value": emp_p,
        "z_score": z_score,
        "null_distribution": null_arr,
    }


def _one_surrogate_draw(
    draw_seed: int,
    work_base: pd.DataFrame,
    times: list[Any],
    idx_map: dict[str, int],
    spatial_smooth: np.ndarray,
    n_u: int,
    y_col: str,
    unit_col: str,
    time_col: str,
) -> float:
    rng = np.random.default_rng(draw_seed)
    work = work_base.copy()
    surr_vals = np.zeros(len(work), dtype=np.float64)
    for t in times:
        mask = work[time_col] == t
        eps = rng.normal(0.0, 0.25, size=n_u)
        s_vec = spatial_smooth @ eps
        for pos, u_str in zip(np.where(mask)[0], work.loc[mask, unit_col].astype(str)):
            surr_vals[pos] = s_vec[idx_map[u_str]]
    work["_surr_shock"] = surr_vals
    fit = ols_fe_vcov(work, y_col=y_col, x_cols=["_surr_shock"], unit_col=unit_col, time_col=time_col)
    return float(fit["p_value"][0])


def run_spatial_surrogate_null(
    df: pd.DataFrame,
    weights_df: pd.DataFrame,
    n_perm: int = 49,
    seed: int = 2026,
    y_col: str = "y",
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Generate spatially correlated surrogate shocks to check spurious spillover rejection rate."""
    units = sorted(df[unit_col].astype(str).unique().tolist())
    n_u = len(units)
    idx_map = {u: i for i, u in enumerate(units)}
    W = np.zeros((n_u, n_u), dtype=np.float64)
    for _, r in weights_df.iterrows():
        s = idx_map.get(str(r["source_id"]))
        t = idx_map.get(str(r["target_id"]))
        if s is not None and t is not None and s != t:
            W[t, s] += float(r["weight"])
    rs = W.sum(axis=1, keepdims=True)
    W = np.divide(W, rs, out=np.zeros_like(W), where=rs > 1e-12)
    spatial_smooth = np.eye(n_u) + 0.5 * W

    work_base = df.sort_values([unit_col, time_col]).copy()
    times = sorted(work_base[time_col].unique().tolist())
    if n_jobs == 1:
        p_vals = [
            _one_surrogate_draw(seed + i, work_base, times, idx_map, spatial_smooth, n_u, y_col, unit_col, time_col)
            for i in range(n_perm)
        ]
    else:
        p_vals = Parallel(n_jobs=n_jobs)(
            delayed(_one_surrogate_draw)(
                seed + i, work_base, times, idx_map, spatial_smooth, n_u, y_col, unit_col, time_col
            )
            for i in range(n_perm)
        )

    p_arr = np.asarray(p_vals, dtype=np.float64)
    return {
        "n_surrogates": int(n_perm),
        "false_positive_rate_5pct": float(np.mean(p_arr < 0.05)),
        "median_p_value": float(np.median(p_arr)),
    }
