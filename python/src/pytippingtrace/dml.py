"""Cross-fitted Double/Debiased Machine Learning (DML) nuisance residualization for FE tipping panels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .tipping import compute_vcov_from_demeaned, demean_twoway_fe


def _poly2_features(Z: np.ndarray) -> np.ndarray:
    """Build standardized degree-2 polynomial basis without intercept."""
    n, p = Z.shape
    if p == 0:
        return np.zeros((n, 0), dtype=np.float64)
    cols = [Z]
    for i in range(p):
        cols.append((Z[:, i] ** 2)[:, None])
        for j in range(i + 1, p):
            cols.append((Z[:, i] * Z[:, j])[:, None])
    return np.hstack(cols)


def _ridge_fit_predict(Z_tr: np.ndarray, target_tr: np.ndarray, Z_te: np.ndarray, alpha: float) -> np.ndarray:
    if Z_tr.shape[1] == 0:
        return np.zeros(len(Z_te), dtype=np.float64)
    mu = np.mean(Z_tr, axis=0)
    sd = np.where(np.std(Z_tr, axis=0) > 1e-12, np.std(Z_tr, axis=0), 1.0)
    X_tr = (Z_tr - mu) / sd
    X_te = (Z_te - mu) / sd
    k = X_tr.shape[1]
    beta = np.linalg.solve(X_tr.T @ X_tr + float(alpha) * np.eye(k), X_tr.T @ target_tr)
    return X_te @ beta


def estimate_dml_tipping_fe(
    df: pd.DataFrame,
    y_col: str = "y",
    shock_col: str = "compound_index",
    state_col: str = "state_var",
    control_cols: list[str] | None = None,
    threshold: float = 0.65,
    n_folds: int = 5,
    ridge_alpha: float = 1.0,
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    seed: int = 2026,
) -> dict[str, Any]:
    """Unit-grouped K-fold cross-fitted DML two-way FE estimator for low/high tipping regimes."""
    work = df.sort_values([unit_col, time_col]).copy()
    work["_state_lag"] = work.groupby(unit_col, sort=False)[state_col].shift(1)

    if control_cols is None:
        # Default nonlinear nuisance controls: lagged outcome & lagged state
        work["_y_lag1"] = work.groupby(unit_col, sort=False)[y_col].shift(1)
        ctrl_cols = ["_y_lag1", "_state_lag"]
    else:
        ctrl_cols = list(control_cols)

    needed = [y_col, shock_col, "_state_lag", unit_col, time_col] + ctrl_cols
    sub = work[list(dict.fromkeys(needed))].dropna().copy()
    n = len(sub)
    if n < 20:
        raise ValueError("Insufficient observations for cross-fitted DML tipping estimation.")

    u_codes = pd.Categorical(sub[unit_col]).codes
    t_codes = pd.Categorical(sub[time_col]).codes

    y_t = demean_twoway_fe(sub[y_col].to_numpy(dtype=np.float64), u_codes, t_codes)
    s_t = demean_twoway_fe(sub[shock_col].to_numpy(dtype=np.float64), u_codes, t_codes)
    C_raw = sub[ctrl_cols].to_numpy(dtype=np.float64)
    C_t = demean_twoway_fe(C_raw, u_codes, t_codes) if C_raw.shape[1] > 0 else np.zeros((n, 0), dtype=np.float64)
    Phi = _poly2_features(C_t)

    # Unit-grouped K-fold cross-fitting
    rng = np.random.default_rng(seed)
    unique_u = np.unique(u_codes)
    perm_u = rng.permutation(unique_u)
    k_folds = min(max(int(n_folds), 2), len(unique_u))
    fold_assignments = np.zeros(n, dtype=np.int64)
    for f_idx, u_chunk in enumerate(np.array_split(perm_u, k_folds)):
        fold_assignments[np.isin(u_codes, u_chunk)] = f_idx

    y_hat_cf = np.zeros(n, dtype=np.float64)
    s_hat_cf = np.zeros(n, dtype=np.float64)
    for f in range(k_folds):
        te = fold_assignments == f
        tr = ~te
        y_hat_cf[te] = _ridge_fit_predict(Phi[tr], y_t[tr], Phi[te], ridge_alpha)
        s_hat_cf[te] = _ridge_fit_predict(Phi[tr], s_t[tr], Phi[te], ridge_alpha)

    y_perp = y_t - y_hat_cf
    s_perp = s_t - s_hat_cf

    regime = (sub["_state_lag"].to_numpy(dtype=np.float64) >= float(threshold)).astype(np.float64)
    X_orth = np.column_stack([(1.0 - regime) * s_perp, regime * s_perp])
    XtX = X_orth.T @ X_orth
    bread = np.linalg.pinv(XtX)
    beta = bread @ (X_orth.T @ y_perp)
    resid = y_perp - X_orth @ beta

    V, df_t = compute_vcov_from_demeaned(
        X_tilde=X_orth,
        resid=resid,
        unit_codes=u_codes,
        time_codes=t_codes,
        vcov_type="cluster_unit",
        bread=bread,
    )
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    t_stat = np.where(se > 1e-15, beta / se, 0.0)
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=df_t)

    return {
        "terms": ["low_regime_dml", "high_regime_dml"],
        "beta": beta,
        "se": se,
        "t_stat": t_stat,
        "p_value": p_val,
        "n_obs": int(n),
        "n_folds": int(k_folds),
        "nuisance_r2_y": float(1.0 - np.var(y_perp) / max(np.var(y_t), 1e-12)),
        "nuisance_r2_shock": float(1.0 - np.var(s_perp) / max(np.var(s_t), 1e-12)),
    }
