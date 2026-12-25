"""Pillar 3 & Extension 2: Telecoupled spillover IV estimation, diagnostic flags, and rebound decomposition."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse, stats

from .display import TippingTraceResult
from .tipping import compute_vcov_from_demeaned, demean_twoway_fe


def build_weights_sparse(
    weights_df: pd.DataFrame,
    unit_ids: list[str] | None = None,
    row_normalize: bool = True,
    return_sparse: bool = False,
) -> tuple[np.ndarray | sparse.csr_matrix, list[str]]:
    """Convert edge list (source_id, target_id, weight) into aligned matrix W[target, source]."""
    if unit_ids is None:
        all_ids = sorted(set(weights_df["source_id"].astype(str)).union(set(weights_df["target_id"].astype(str))))
    else:
        all_ids = [str(u) for u in unit_ids]
    idx_map = {u: i for i, u in enumerate(all_ids)}
    n = len(all_ids)
    rows_idx: list[int] = []
    cols_idx: list[int] = []
    vals: list[float] = []
    for _, row in weights_df.iterrows():
        s = idx_map.get(str(row["source_id"]))
        t = idx_map.get(str(row["target_id"]))
        if s is not None and t is not None and s != t:
            rows_idx.append(t)
            cols_idx.append(s)
            vals.append(float(row["weight"]))

    W_sp = sparse.csr_matrix((vals, (rows_idx, cols_idx)), shape=(n, n), dtype=np.float64)
    if row_normalize and n > 0:
        row_sums = np.asarray(W_sp.sum(axis=1)).ravel()
        inv_rs = np.where(row_sums > 1e-12, 1.0 / np.maximum(row_sums, 1e-12), 0.0)
        W_sp = sparse.diags(inv_rs) @ W_sp

    if return_sparse:
        return W_sp, all_ids
    return W_sp.toarray(), all_ids


def _compute_network_exposure(
    df: pd.DataFrame,
    col: str,
    W: np.ndarray,
    unit_ids: list[str],
    unit_col: str = "unit_id",
    time_col: str = "time_id",
) -> np.ndarray:
    """Compute (W @ x_t) for each period t aligned to df rows."""
    idx_map = {u: i for i, u in enumerate(unit_ids)}
    n_u = len(unit_ids)
    out = np.full(len(df), np.nan, dtype=np.float64)
    for _, grp_idx in df.groupby(time_col, sort=False).groups.items():
        vec = np.zeros(n_u, dtype=np.float64)
        row_positions = df.index.get_indexer(grp_idx)
        u_vals = df.loc[grp_idx, unit_col].astype(str).tolist()
        x_vals = df.loc[grp_idx, col].to_numpy(dtype=np.float64)
        for u_str, xv in zip(u_vals, x_vals):
            ui = idx_map.get(u_str)
            if ui is not None and np.isfinite(xv):
                vec[ui] = xv
        wx = W @ vec
        for rpos, u_str in zip(row_positions, u_vals):
            ui = idx_map.get(u_str)
            if ui is not None:
                out[rpos] = wx[ui]
    return out


def _morans_i_panel(
    resid: np.ndarray,
    unit_str: np.ndarray,
    time_codes: np.ndarray,
    W_sym: np.ndarray,
    unit_ids: list[str],
) -> tuple[float, float]:
    """Compute pooled spatial/network Moran's I on FE residuals and asymptotic z-score."""
    idx_map = {u: i for i, u in enumerate(unit_ids)}
    n_u = len(unit_ids)
    num = 0.0
    den = 0.0
    s0 = 0.0
    for t_val in np.unique(time_codes):
        mask = time_codes == t_val
        e_vec = np.zeros(n_u, dtype=np.float64)
        present = np.zeros(n_u, dtype=bool)
        for u_s, r_val in zip(unit_str[mask], resid[mask]):
            ui = idx_map.get(str(u_s))
            if ui is not None:
                e_vec[ui] = r_val
                present[ui] = True
        if present.sum() < 3:
            continue
        e_c = e_vec - np.mean(e_vec[present])
        e_c[~present] = 0.0
        num += float(e_c @ W_sym @ e_c)
        den += float(e_c @ e_c)
        s0 += float(np.sum(W_sym[np.ix_(present, present)]))

    if den <= 1e-12 or s0 <= 1e-12:
        return 0.0, 1.0
    n_eff = max(len(resid), 4)
    moran_i = (n_eff / s0) * (num / den) if s0 > 0 else 0.0
    # Approximate standard error under randomization/null
    se_i = np.sqrt(1.0 / max(s0, 1.0))
    z_i = moran_i / max(se_i, 1e-12)
    p_i = float(2.0 * stats.norm.sf(abs(z_i)))
    return float(moran_i), p_i


def compute_anderson_rubin_ci(
    y_t: np.ndarray,
    x_endog_t: np.ndarray,
    z_excl_t: np.ndarray,
    x_exog_t: np.ndarray | None = None,
    alpha: float = 0.05,
    grid_points: int = 201,
    center: float = 0.0,
    half_width: float = 3.0,
) -> dict[str, Any]:
    """Exact weak-IV-robust Anderson-Rubin F test and confidence set for 1st-order spillover."""
    n = len(y_t)
    if x_exog_t is not None and x_exog_t.shape[1] > 0:
        P_ex = x_exog_t @ np.linalg.pinv(x_exog_t.T @ x_exog_t) @ x_exog_t.T
        y_r = y_t - P_ex @ y_t
        x_r = x_endog_t - P_ex @ x_endog_t
        Z_r = z_excl_t - P_ex @ z_excl_t
        k_ex = x_exog_t.shape[1]
    else:
        y_r, x_r, Z_r = y_t, x_endog_t, z_excl_t
        k_ex = 0

    k_z = Z_r.shape[1] if Z_r.ndim == 2 else 1
    if Z_r.ndim == 1:
        Z_r = Z_r[:, None]
    P_z = Z_r @ np.linalg.pinv(Z_r.T @ Z_r) @ Z_r.T
    df1 = max(k_z, 1)
    df2 = max(n - k_ex - k_z, 1)
    f_crit = float(stats.f.ppf(1.0 - alpha, df1, df2))

    def _ar_f(b0: float) -> float:
        u0 = y_r - b0 * x_r
        proj_u = P_z @ u0
        ssr_proj = float(np.sum(proj_u ** 2))
        ssr_perp = float(np.sum((u0 - proj_u) ** 2))
        return (ssr_proj / df1) / max(ssr_perp / df2, 1e-12)

    f_zero = _ar_f(0.0)
    p_zero = float(stats.f.sf(f_zero, df1, df2))

    grid = np.linspace(center - half_width, center + half_width, int(grid_points))
    f_vals = np.array([_ar_f(float(b)) for b in grid], dtype=np.float64)
    in_set = grid[f_vals <= f_crit]
    bounded = len(in_set) > 0 and len(in_set) < len(grid)
    ci_lo = float(in_set[0]) if len(in_set) > 0 else float("nan")
    ci_hi = float(in_set[-1]) if len(in_set) > 0 else float("nan")

    return {
        "ar_p_value_zero": p_zero,
        "ar_f_zero": float(f_zero),
        "ar_f_crit": f_crit,
        "ar_ci_low": ci_lo,
        "ar_ci_high": ci_hi,
        "ar_bounded": bool(bounded),
        "ar_grid_min_f": float(np.min(f_vals)),
    }


def estimate_spillover_iv(
    df: pd.DataFrame,
    weights_df: pd.DataFrame,
    y_col: str = "y",
    own_shock_col: str = "compound_index",
    origin_iv_col: str = "origin_shock",
    bad_control_col: str | None = None,
    include_second_order: bool = True,
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    vcov_type: str = "cluster_unit",
    run_id: str = "",
) -> dict[str, Any]:
    """Estimate own-unit, 1st-order spillover, and 2nd-order network IV effects with automatic flags."""
    work = df.copy()
    if not run_id and "run_id" in work.columns:
        run_id = str(work["run_id"].iloc[0])

    unit_ids = sorted(work[unit_col].astype(str).unique().tolist())
    W, unit_ids = build_weights_sparse(weights_df, unit_ids=unit_ids, row_normalize=True)
    W2 = W @ W
    W_sym = 0.5 * (W + W.T)

    work["_wx_spillover"] = _compute_network_exposure(work, own_shock_col, W, unit_ids, unit_col, time_col)
    work["_wz_iv1"] = _compute_network_exposure(work, origin_iv_col, W, unit_ids, unit_col, time_col)

    endog_cols = ["_wx_spillover"]
    iv_cols = ["_wz_iv1"]
    if include_second_order:
        work["_w2x_indirect"] = _compute_network_exposure(work, own_shock_col, W2, unit_ids, unit_col, time_col)
        work["_w2z_iv2"] = _compute_network_exposure(work, origin_iv_col, W2, unit_ids, unit_col, time_col)
        endog_cols.append("_w2x_indirect")
        iv_cols.append("_w2z_iv2")

    exog_cols = [own_shock_col]
    if bad_control_col is not None and bad_control_col in work.columns:
        exog_cols.append(bad_control_col)

    all_x = exog_cols + endog_cols
    all_z = exog_cols + iv_cols
    needed = [y_col, unit_col, time_col] + list(dict.fromkeys(all_x + all_z))
    sub = work[needed].dropna().copy()

    unit_codes = pd.Categorical(sub[unit_col]).codes
    time_codes = pd.Categorical(sub[time_col]).codes
    y = demean_twoway_fe(sub[y_col].to_numpy(dtype=np.float64), unit_codes, time_codes)
    X = demean_twoway_fe(sub[all_x].to_numpy(dtype=np.float64), unit_codes, time_codes)
    Z = demean_twoway_fe(sub[all_z].to_numpy(dtype=np.float64), unit_codes, time_codes)

    # First-stage projection: X_hat = Z (Z'Z)^-1 Z' X
    ZtZ_inv = np.linalg.pinv(Z.T @ Z)
    Pi = ZtZ_inv @ (Z.T @ X)
    X_hat = Z @ Pi

    XhX = X_hat.T @ X
    try:
        beta = np.linalg.solve(XhX, X_hat.T @ y)
        bread = np.linalg.inv(XhX)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(XhX) @ (X_hat.T @ y)
        bread = np.linalg.pinv(XhX)

    # Structural residuals use actual X (not X_hat)
    resid = y - X @ beta
    V, df_t = compute_vcov_from_demeaned(
        X_tilde=X_hat,
        resid=resid,
        unit_codes=unit_codes,
        time_codes=time_codes,
        vcov_type=vcov_type,
        bread=bread,
        W_sym=W_sym,
        unit_ids_order=unit_ids,
        unit_str_col=sub[unit_col].astype(str).to_numpy(),
    )
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    t_stat = np.where(se > 1e-15, beta / se, 0.0)
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=df_t)

    # First-stage F for the 1st-order spillover endogenous regressor (partial out exog_cols)
    exog_dim = len(exog_cols)
    X_ex = Z[:, :exog_dim]
    Z_excl = Z[:, exog_dim:]
    endog_1 = X[:, exog_dim]
    # Residualize both endog_1 and Z_excl on exogenous X_ex
    P_ex = X_ex @ np.linalg.pinv(X_ex.T @ X_ex) @ X_ex.T if exog_dim > 0 else 0.0
    endog_r = endog_1 - (P_ex @ endog_1 if exog_dim > 0 else 0.0)
    Z_r = Z_excl - (P_ex @ Z_excl if exog_dim > 0 else 0.0)
    b_fs = np.linalg.pinv(Z_r.T @ Z_r) @ (Z_r.T @ endog_r)
    e_fs = endog_r - Z_r @ b_fs
    ssr_r = float(np.sum(endog_r ** 2))
    ssr_u = float(np.sum(e_fs ** 2))
    q_instr = Z_r.shape[1]
    n_obs = len(sub)
    n_u = int(len(np.unique(unit_codes)))
    n_t = int(len(np.unique(time_codes)))
    df_fs = max(n_obs - n_u - n_t - Z.shape[1], 1)
    first_stage_f = float(((ssr_r - ssr_u) / max(q_instr, 1)) / max(ssr_u / df_fs, 1e-12))

    # Diagnostic flags
    weak_iv_flag = int(first_stage_f < 10.0)
    moran_i, moran_p = _morans_i_panel(resid, sub[unit_col].astype(str).to_numpy(), time_codes, W_sym, unit_ids)
    spatial_confound_flag = int(abs(moran_i) > 0.15 and moran_p < 0.05)

    # Collider risk: bad_control strongly related to both treatment & outcome (marginally or partially)
    collider_risk_flag = 0
    if bad_control_col is not None and bad_control_col in sub.columns:
        bc_tilde = demean_twoway_fe(sub[bad_control_col].to_numpy(dtype=np.float64), unit_codes, time_codes)
        x0 = X[:, 0]
        corr_x = abs(float(np.corrcoef(bc_tilde, x0)[0, 1]))
        corr_y = abs(float(np.corrcoef(bc_tilde, y)[0, 1]))
        # Partial correlations: corr(C, X | Y) and corr(C, Y | X) catch sign-canceling colliders
        b_cy = float(np.dot(bc_tilde, y) / max(np.dot(y, y), 1e-12))
        b_xy = float(np.dot(x0, y) / max(np.dot(y, y), 1e-12))
        pcorr_x = abs(float(np.corrcoef(bc_tilde - b_cy * y, x0 - b_xy * y)[0, 1]))
        b_cx = float(np.dot(bc_tilde, x0) / max(np.dot(x0, x0), 1e-12))
        b_yx = float(np.dot(y, x0) / max(np.dot(x0, x0), 1e-12))
        pcorr_y = abs(float(np.corrcoef(bc_tilde - b_cx * x0, y - b_yx * x0)[0, 1]))
        if (max(corr_x, pcorr_x) > 0.35) and (max(corr_y, pcorr_y) > 0.35):
            collider_risk_flag = 1

    term_names = ["own_direct"] + ([bad_control_col] if bad_control_col else []) + ["network_spillover_1"] + (
        ["network_indirect_2"] if include_second_order else []
    )
    rows = []
    for j, term in enumerate(term_names):
        rows.append(
            {
                "model": "spillover_iv_2sls",
                "term": term,
                "estimate": float(beta[j]),
                "se": float(se[j]),
                "t_stat": float(t_stat[j]),
                "p_value": float(p_val[j]),
                "n_obs": int(n_obs),
                "vcov_type": vcov_type,
                "first_stage_f": first_stage_f,
                "weak_iv_flag": weak_iv_flag,
                "spatial_confound_flag": spatial_confound_flag,
                "collider_risk_flag": collider_risk_flag,
                "conservation_residual": 0.0,
                "language": "python",
                "run_id": run_id,
            }
        )

    return TippingTraceResult(
        {
            "_display_title": "tippingtrace Telecoupled Spillover 2SLS IV",
            "coef_diagnostics": pd.DataFrame(rows),
            "first_stage_f": first_stage_f,
            "weak_iv_flag": weak_iv_flag,
            "moran_i": moran_i,
            "moran_p": moran_p,
            "spatial_confound_flag": spatial_confound_flag,
            "collider_risk_flag": collider_risk_flag,
            "anderson_rubin": compute_anderson_rubin_ci(
                y_t=y,
                x_endog_t=endog_1,
                z_excl_t=Z[:, exog_dim:],
                x_exog_t=X_ex,
                center=float(beta[exog_dim]),
            ),
            "W": W,
            "unit_ids": unit_ids,
        }
    )


def decompose_telecoupling_rebound(
    df: pd.DataFrame,
    weights_df: pd.DataFrame,
    iv_result: dict[str, Any],
    shock_col: str = "compound_index",
    outcome_col: str = "y",
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    conservation_target: float | None = None,
) -> dict[str, Any]:
    """Dual-Ledger Spillover & Rebound Decomposer separating direct, network propagation, and rebound/leakage."""
    coef_df = iv_result["coef_diagnostics"]
    beta_map = dict(zip(coef_df["term"], coef_df["estimate"]))
    b_direct = float(beta_map.get("own_direct", 0.0))
    b_spill1 = float(beta_map.get("network_spillover_1", 0.0))
    b_spill2 = float(beta_map.get("network_indirect_2", 0.0))

    W, unit_ids = build_weights_sparse(weights_df, unit_ids=sorted(df[unit_col].astype(str).unique().tolist()), row_normalize=True)
    W2 = W @ W

    wx = _compute_network_exposure(df, shock_col, W, unit_ids, unit_col, time_col)
    w2x = _compute_network_exposure(df, shock_col, W2, unit_ids, unit_col, time_col)
    x_own = df[shock_col].to_numpy(dtype=np.float64)

    direct_component = b_direct * x_own
    network_component = b_spill1 * wx + b_spill2 * w2x

    # Consequential change relative to unit baseline mean outcome
    unit_base = df.groupby(unit_col)[outcome_col].transform("mean").to_numpy(dtype=np.float64)
    observed_delta = df[outcome_col].to_numpy(dtype=np.float64) - unit_base
    causal_explained = direct_component + network_component

    # Behavioral/efficiency rebound or leakage residual relative to structural accounting prediction
    raw_rebound = observed_delta - causal_explained
    if conservation_target is not None:
        # Enforce exact accounting identity: sum(direct + network + rebound) == sum(observed_delta) == conservation_target
        total_raw = float(np.sum(causal_explained + raw_rebound))
        shift = (float(conservation_target) - total_raw) / max(len(raw_rebound), 1)
        rebound_component = raw_rebound + shift
        target_val = float(conservation_target)
    else:
        rebound_component = raw_rebound
        target_val = float(np.sum(observed_delta))

    reconstructed_total = float(np.sum(direct_component + network_component + rebound_component))
    conservation_residual = abs(reconstructed_total - target_val)

    # Attributional baseline flow shares from W
    col_sums = W.sum(axis=0)
    attr_share = col_sums / max(float(col_sums.sum()), 1e-12)

    ledger = pd.DataFrame(
        {
            "unit_id": df[unit_col].astype(str),
            "time_id": df[time_col].astype("int64"),
            "direct_effect": direct_component,
            "network_propagation": network_component,
            "rebound_leakage": rebound_component,
            "total_reconciled": direct_component + network_component + rebound_component,
        }
    )

    return {
        "ledger": ledger,
        "summary": {
            "mean_direct": float(np.mean(direct_component)),
            "mean_network_propagation": float(np.mean(network_component)),
            "mean_rebound_leakage": float(np.mean(rebound_component)),
            "sum_reconciled": reconstructed_total,
            "conservation_target": target_val,
            "conservation_residual": float(conservation_residual),
            "attributional_hub_concentration": float(np.max(attr_share)) if len(attr_share) else 0.0,
        },
    }


def recenter_shift_share_iv(
    df: pd.DataFrame,
    weights_df: pd.DataFrame,
    origin_iv_col: str = "origin_shock",
    n_perm: int = 99,
    seed: int = 2026,
    unit_col: str = "unit_id",
    time_col: str = "time_id",
) -> dict[str, Any]:
    """Borusyak-Hull-Jaravel shift-share exposure recentering removing non-random hub centrality bias."""
    work = df.copy()
    unit_ids = sorted(work[unit_col].astype(str).unique().tolist())
    W_sp, unit_ids = build_weights_sparse(weights_df, unit_ids=unit_ids, row_normalize=True, return_sparse=True)

    raw_wz = _compute_network_exposure(work, origin_iv_col, W_sp, unit_ids, unit_col, time_col)
    rng = np.random.default_rng(seed)

    # Permute origin_shock across units within each time period to estimate expected exposure mu_{it}
    exp_sum = np.zeros(len(work), dtype=np.float64)
    idx_map = {u: i for i, u in enumerate(unit_ids)}
    n_u = len(unit_ids)
    time_groups = list(work.groupby(time_col, sort=False).groups.items())

    for _ in range(n_perm):
        perm_wz = np.zeros(len(work), dtype=np.float64)
        for _, grp_idx in time_groups:
            row_positions = work.index.get_indexer(grp_idx)
            u_vals = work.loc[grp_idx, unit_col].astype(str).tolist()
            x_vals = work.loc[grp_idx, origin_iv_col].to_numpy(dtype=np.float64)
            vec = np.zeros(n_u, dtype=np.float64)
            for u_str, xv in zip(u_vals, x_vals):
                ui = idx_map.get(u_str)
                if ui is not None and np.isfinite(xv):
                    vec[ui] = xv
            vec_perm = rng.permutation(vec)
            wx_p = W_sp @ vec_perm
            for rpos, u_str in zip(row_positions, u_vals):
                ui = idx_map.get(u_str)
                if ui is not None:
                    perm_wz[rpos] = wx_p[ui]
        exp_sum += perm_wz

    expected_exp = exp_sum / max(n_perm, 1)
    recentered_wz = raw_wz - expected_exp

    # Check correlation between expected exposure and unit degree/centrality
    in_degree = np.asarray(W_sp.sum(axis=0)).ravel()
    unit_deg = np.array([in_degree[idx_map[str(u)]] for u in work[unit_col]])
    hub_corr = float(np.corrcoef(expected_exp, unit_deg)[0, 1]) if np.std(expected_exp) > 1e-12 and np.std(unit_deg) > 1e-12 else 0.0

    out_df = work[[unit_col, time_col]].copy()
    out_df["raw_wz"] = raw_wz
    out_df["expected_exposure"] = expected_exp
    out_df["recentered_wz"] = recentered_wz

    return {
        "exposures": out_df,
        "mean_expected_exposure": float(np.mean(expected_exp)),
        "hub_centrality_corr": hub_corr,
    }


def build_conley_distance_kernel(
    coords_df: pd.DataFrame,
    unit_col: str = "unit_id",
    lat_col: str = "lat",
    lon_col: str = "lon",
    cutoff_km: float = 500.0,
    kernel: str = "bartlett",
) -> pd.DataFrame:
    """Build geodesic Haversine distance-decay spatial HAC weights (src_unit_id, dst_unit_id, weight, distance_km)."""
    sub = coords_df[[unit_col, lat_col, lon_col]].drop_duplicates(subset=[unit_col]).reset_index(drop=True)
    units = sub[unit_col].astype(str).tolist()
    lat = np.radians(sub[lat_col].to_numpy(dtype=np.float64))
    lon = np.radians(sub[lon_col].to_numpy(dtype=np.float64))

    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * (np.sin(dlon / 2.0) ** 2)
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    dist_km = 6371.0088 * c

    rows: list[dict[str, Any]] = []
    n = len(units)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = float(dist_km[i, j])
            if d <= cutoff_km:
                if kernel == "uniform":
                    w = 1.0
                elif kernel == "bartlett":
                    w = max(0.0, 1.0 - d / max(cutoff_km, 1e-12))
                else:
                    raise ValueError(f"Unsupported kernel '{kernel}'; choose 'bartlett' or 'uniform'.")
                if w > 0.0:
                    rows.append(
                        {
                            "source_id": units[j],
                            "target_id": units[i],
                            "weight": float(w),
                            "distance_km": d,
                        }
                    )
    return pd.DataFrame(rows, columns=["source_id", "target_id", "weight", "distance_km"])


def build_multiplex_weights(
    layer_dfs: list[pd.DataFrame],
    layer_weights: list[float] | None = None,
    row_normalize: bool = True,
) -> pd.DataFrame:
    """Combine multiple sparse network layers into a composite weights_sparse DataFrame."""
    if not layer_dfs:
        raise ValueError("layer_dfs must contain at least one weights DataFrame.")
    if layer_weights is None:
        alpha = [1.0 / len(layer_dfs)] * len(layer_dfs)
    else:
        if len(layer_weights) != len(layer_dfs):
            raise ValueError("layer_weights length must match layer_dfs.")
        alpha = [float(w) for w in layer_weights]
        if any(w < 0.0 for w in alpha) or sum(alpha) <= 0.0:
            raise ValueError("layer_weights must be non-negative with positive sum.")

    combined_parts: list[pd.DataFrame] = []
    for df_l, w_l in zip(layer_dfs, alpha):
        part = df_l[["source_id", "target_id", "weight"]].copy()
        part["source_id"] = part["source_id"].astype(str)
        part["target_id"] = part["target_id"].astype(str)
        part["weight"] = part["weight"].astype(np.float64) * w_l
        combined_parts.append(part)

    merged = (
        pd.concat(combined_parts, ignore_index=True)
        .groupby(["source_id", "target_id"], as_index=False)["weight"]
        .sum()
    )
    merged = merged[merged["weight"] > 0.0].copy()
    if row_normalize and len(merged) > 0:
        row_sums = merged.groupby("target_id")["weight"].transform("sum")
        merged["weight"] = np.where(row_sums > 0.0, merged["weight"] / row_sums, 0.0)
    return merged.reset_index(drop=True)


def estimate_cascading_spillover_iv(
    df: pd.DataFrame,
    weights_df: pd.DataFrame,
    outcome_col: str = "y",
    shock_col: str = "compound_index",
    origin_iv_col: str = "origin_shock",
    state_col: str = "state_var",
    tau: float = 0.65,
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    vcov: str = "cluster_unit",
) -> dict[str, Any]:
    """Estimate state-dependent neighbor contagion: spillover amplifies when connected neighbors cross tau."""
    work = df.sort_values([unit_col, time_col]).copy()
    unit_ids = sorted(work[unit_col].astype(str).unique().tolist())
    W, unit_ids = build_weights_sparse(weights_df, unit_ids=unit_ids, row_normalize=True)
    W_sym = 0.5 * (W + W.T)

    work["_state_lag"] = work.groupby(unit_col, sort=False)[state_col].shift(1)
    work["_tipped_neighbor_s"] = np.where(work["_state_lag"] >= tau, work[shock_col], 0.0)
    work["_tipped_neighbor_z"] = np.where(work["_state_lag"] >= tau, work[origin_iv_col], 0.0)

    work["_wx_calm"] = _compute_network_exposure(work, shock_col, W, unit_ids, unit_col, time_col)
    work["_wz_calm"] = _compute_network_exposure(work, origin_iv_col, W, unit_ids, unit_col, time_col)
    work["_wx_tipped"] = _compute_network_exposure(work, "_tipped_neighbor_s", W, unit_ids, unit_col, time_col)
    work["_wz_tipped"] = _compute_network_exposure(work, "_tipped_neighbor_z", W, unit_ids, unit_col, time_col)

    sub = work[[outcome_col, shock_col, "_wx_calm", "_wx_tipped", "_wz_calm", "_wz_tipped", "_state_lag", unit_col, time_col]].dropna().copy()
    u_codes = pd.Categorical(sub[unit_col]).codes
    t_codes = pd.Categorical(sub[time_col]).codes

    y_t = demean_twoway_fe(sub[outcome_col].to_numpy(dtype=np.float64), u_codes, t_codes)
    X_t = demean_twoway_fe(sub[[shock_col, "_wx_calm", "_wx_tipped"]].to_numpy(dtype=np.float64), u_codes, t_codes)
    Z_t = demean_twoway_fe(sub[[shock_col, "_wz_calm", "_wz_tipped"]].to_numpy(dtype=np.float64), u_codes, t_codes)

    Pi = np.linalg.pinv(Z_t.T @ Z_t) @ (Z_t.T @ X_t)
    X_hat = Z_t @ Pi
    XhX = X_hat.T @ X_t
    bread = np.linalg.pinv(XhX)
    beta = bread @ (X_hat.T @ y_t)
    resid = y_t - X_t @ beta

    vcov_mapped = "spatial_hac" if vcov == "conley_hac" else vcov
    V, df_t = compute_vcov_from_demeaned(
        X_tilde=X_hat,
        resid=resid,
        unit_codes=u_codes,
        time_codes=t_codes,
        vcov_type=vcov_mapped,
        bread=bread,
        W_sym=W_sym,
        unit_ids_order=unit_ids,
        unit_str_col=sub[unit_col].astype(str).to_numpy(),
    )
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    t_stat = np.where(se > 1e-15, beta / se, 0.0)
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=df_t)

    # First-stage F on the cascading amplification term
    X_ex = Z_t[:, [0]]
    Z_excl = Z_t[:, 1:]
    endog_t = X_t[:, 2]
    P_ex = X_ex @ np.linalg.pinv(X_ex.T @ X_ex) @ X_ex.T
    endog_r = endog_t - P_ex @ endog_t
    Z_r = Z_excl - P_ex @ Z_excl
    b_fs = np.linalg.pinv(Z_r.T @ Z_r) @ (Z_r.T @ endog_r)
    ssr_r = float(np.sum(endog_r ** 2))
    ssr_u = float(np.sum((endog_r - Z_r @ b_fs) ** 2))
    df_fs = max(len(sub) - len(np.unique(u_codes)) - len(np.unique(t_codes)) - 3, 1)
    fs_f = float(((ssr_r - ssr_u) / 2.0) / max(ssr_u / df_fs, 1e-12))

    return {
        "beta_own": float(beta[0]),
        "beta_spillover_calm": float(beta[1]),
        "beta_spillover_tipped_amplification": float(beta[2]),
        "se": {
            "own": float(se[0]),
            "spillover_calm": float(se[1]),
            "spillover_tipped_amplification": float(se[2]),
        },
        "p_value": {
            "own": float(p_val[0]),
            "spillover_calm": float(p_val[1]),
            "spillover_tipped_amplification": float(p_val[2]),
        },
        "first_stage_f": fs_f,
        "tau": float(tau),
        "n_obs": int(len(sub)),
    }
