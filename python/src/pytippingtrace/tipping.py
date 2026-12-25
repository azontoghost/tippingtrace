"""Pillar 2 & Extension 1: State-dependent LPs, threshold panels, hysteresis, and fragility coupling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def demean_twoway_fe(
    matrix: np.ndarray,
    unit_codes: np.ndarray,
    time_codes: np.ndarray,
    extra_codes: list[np.ndarray] | None = None,
    tol: float = 1e-12,
    max_iter: int = 2000,
) -> np.ndarray:
    """Alternating-projections (Frisch-Waugh-Lovell) fixed-effects demeaning."""
    arr = np.asarray(matrix, dtype=np.float64).copy()
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[:, None]

    groups: list[tuple[np.ndarray, np.ndarray]] = []
    for codes in [unit_codes, time_codes] + (extra_codes or []):
        _, inv = np.unique(codes, return_inverse=True)
        counts = np.bincount(inv).astype(np.float64)
        groups.append((inv, counts))

    n_cols = arr.shape[1]
    for _ in range(max_iter):
        prev = arr.copy()
        for inv, counts in groups:
            n_g = len(counts)
            for c in range(n_cols):
                sums = np.bincount(inv, weights=arr[:, c], minlength=n_g)
                means = sums / counts
                arr[:, c] -= means[inv]
        max_diff = float(np.max(np.abs(arr - prev))) if arr.size else 0.0
        if max_diff < tol:
            break

    return arr[:, 0] if was_1d else arr


def _cluster_meat(X: np.ndarray, resid: np.ndarray, cluster_codes: np.ndarray) -> tuple[np.ndarray, int]:
    _, inv = np.unique(cluster_codes, return_inverse=True)
    n_g = int(inv.max()) + 1
    k = X.shape[1]
    scores = X * resid[:, None]
    # Sum scores per cluster
    g_scores = np.zeros((n_g, k), dtype=np.float64)
    for j in range(k):
        g_scores[:, j] = np.bincount(inv, weights=scores[:, j], minlength=n_g)
    meat = g_scores.T @ g_scores
    return meat, n_g


def _psd_clip(mat: np.ndarray) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 0.0)
    return (eigvecs * eigvals) @ eigvecs.T


def compute_vcov_from_demeaned(
    X_tilde: np.ndarray,
    resid: np.ndarray,
    unit_codes: np.ndarray,
    time_codes: np.ndarray,
    vcov_type: str = "cluster_unit",
    bread: np.ndarray | None = None,
    W_sym: np.ndarray | None = None,
    unit_ids_order: list[str] | None = None,
    unit_str_col: np.ndarray | None = None,
    hac_lags: int = 2,
    spatial_rho: float = 0.35,
) -> tuple[np.ndarray, int]:
    """Compute CR1, two-way cluster, or spatial-network HAC covariance matching R/Stata SSC rules."""
    n, k = X_tilde.shape
    n_u = int(len(np.unique(unit_codes)))
    n_t = int(len(np.unique(time_codes)))
    if bread is None:
        bread = np.linalg.pinv(X_tilde.T @ X_tilde)

    if vcov_type == "cluster_unit":
        meat, g = _cluster_meat(X_tilde, resid, unit_codes)
        # unit_id FE is nested inside unit_id cluster -> K_eff = k + (N_t - 1)
        k_eff = min(n - 1, k + max(n_t - 1, 0))
        adj = (g / max(g - 1, 1)) * ((n - 1) / max(n - k_eff, 1))
        V = adj * (bread @ meat @ bread)
        return V, max(g - 1, 1)

    if vcov_type == "cluster_twoway":
        meat_u, g_u = _cluster_meat(X_tilde, resid, unit_codes)
        meat_t, g_t = _cluster_meat(X_tilde, resid, time_codes)
        inter_codes = np.char.add(unit_codes.astype(str), np.char.add("_", time_codes.astype(str)))
        meat_ut, g_ut = _cluster_meat(X_tilde, resid, inter_codes)
        k_eff_u = min(n - 1, k + max(n_t - 1, 0))
        k_eff_t = min(n - 1, k + max(n_u - 1, 0))
        k_eff_full = min(n - 1, k + max(n_u + n_t - 1, 0))
        V_u = (g_u / max(g_u - 1, 1)) * ((n - 1) / max(n - k_eff_u, 1)) * (bread @ meat_u @ bread)
        V_t = (g_t / max(g_t - 1, 1)) * ((n - 1) / max(n - k_eff_t, 1)) * (bread @ meat_t @ bread)
        V_ut = (g_ut / max(g_ut - 1, 1)) * ((n - 1) / max(n - k_eff_full, 1)) * (bread @ meat_ut @ bread)
        V = _psd_clip(V_u + V_t - V_ut)
        return V, max(min(g_u, g_t) - 1, 1)

    if vcov_type == "spatial_hac":
        scores = X_tilde * resid[:, None]
        if W_sym is not None and unit_ids_order is not None and unit_str_col is not None:
            uid_to_idx = {u: i for i, u in enumerate(unit_ids_order)}
            K_s = np.eye(len(unit_ids_order)) + spatial_rho * W_sym + (spatial_rho ** 2) * (W_sym @ W_sym)
            # Group scores by time_id
            unique_t = np.sort(np.unique(time_codes))
            t_to_pos = {t: idx for idx, t in enumerate(unique_t)}
            S_t = np.zeros((len(unique_t), len(unit_ids_order), k), dtype=np.float64)
            for row_i in range(n):
                tp = t_to_pos[time_codes[row_i]]
                up = uid_to_idx.get(str(unit_str_col[row_i]), -1)
                if up >= 0:
                    S_t[tp, up, :] += scores[row_i, :]
            meat = np.zeros((k, k), dtype=np.float64)
            # Lag 0 with spatial kernel K_s
            for tp in range(len(unique_t)):
                S_mat = S_t[tp]  # (U, k)
                meat += S_mat.T @ K_s @ S_mat
            # Temporal Bartlett lags
            for lag in range(1, hac_lags + 1):
                w_lag = 1.0 - lag / (hac_lags + 1.0)
                for tp in range(lag, len(unique_t)):
                    cov_l = S_t[tp].T @ K_s @ S_t[tp - lag]
                    meat += w_lag * (cov_l + cov_l.T)
        else:
            # Driscoll-Kraay temporal Bartlett kernel over time-aggregated scores
            unique_t = np.sort(np.unique(time_codes))
            S_t = np.zeros((len(unique_t), k), dtype=np.float64)
            for idx, t in enumerate(unique_t):
                S_t[idx] = scores[time_codes == t].sum(axis=0)
            meat = S_t.T @ S_t
            for lag in range(1, hac_lags + 1):
                w_lag = 1.0 - lag / (hac_lags + 1.0)
                cov_l = S_t[lag:].T @ S_t[:-lag]
                meat += w_lag * (cov_l + cov_l.T)
        k_eff_full = min(n - 1, k + max(n_u + n_t - 1, 0))
        adj = (n - 1) / max(n - k_eff_full, 1)
        V = _psd_clip(adj * (bread @ meat @ bread))
        return V, max(n_u - 1, 1)

    raise ValueError(f"Unsupported vcov_type '{vcov_type}'")


def ols_fe_vcov(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    vcov_type: str = "cluster_unit",
    W_sym: np.ndarray | None = None,
    unit_ids_order: list[str] | None = None,
    hac_lags: int = 2,
    spatial_rho: float = 0.35,
) -> dict[str, Any]:
    """Estimate two-way FE OLS with shared cross-language SSC variance-covariance."""
    cols_needed = [y_col] + list(x_cols) + [unit_col, time_col]
    sub = df[cols_needed].dropna().copy()
    if len(sub) <= len(x_cols) + 2:
        raise ValueError("Insufficient non-missing observations for FE OLS.")

    unit_codes = pd.Categorical(sub[unit_col]).codes
    time_codes = pd.Categorical(sub[time_col]).codes
    y = sub[y_col].to_numpy(dtype=np.float64)
    X = sub[x_cols].to_numpy(dtype=np.float64)

    y_tilde = demean_twoway_fe(y, unit_codes, time_codes)
    X_tilde = demean_twoway_fe(X, unit_codes, time_codes)

    XtX = X_tilde.T @ X_tilde
    Xty = X_tilde.T @ y_tilde
    try:
        beta = np.linalg.solve(XtX, Xty)
        bread = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        beta, *_ = np.linalg.lstsq(X_tilde, y_tilde, rcond=None)
        bread = np.linalg.pinv(XtX)

    resid = y_tilde - X_tilde @ beta
    V, df_t = compute_vcov_from_demeaned(
        X_tilde=X_tilde,
        resid=resid,
        unit_codes=unit_codes,
        time_codes=time_codes,
        vcov_type=vcov_type,
        bread=bread,
        W_sym=W_sym,
        unit_ids_order=unit_ids_order,
        unit_str_col=sub[unit_col].astype(str).to_numpy(),
        hac_lags=hac_lags,
        spatial_rho=spatial_rho,
    )
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    t_stat = np.where(se > 1e-15, beta / se, 0.0)
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=df_t)
    t_crit = float(stats.t.ppf(0.975, df=df_t))
    return {
        "terms": list(x_cols),
        "beta": beta,
        "se": se,
        "t_stat": t_stat,
        "p_value": p_val,
        "ci_low": beta - t_crit * se,
        "ci_high": beta + t_crit * se,
        "vcov": V,
        "df_t": df_t,
        "n_obs": int(len(sub)),
        "ssr": float(np.sum(resid ** 2)),
        "resid": resid,
        "unit_codes": unit_codes,
        "time_codes": time_codes,
        "sub_index": sub.index,
    }


def _logistic_transition(z: np.ndarray, threshold: float, gamma: float) -> np.ndarray:
    arg = np.clip(-gamma * (z - threshold), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(arg))


def compute_uniform_irf_bands(
    work: pd.DataFrame,
    horizons: tuple[int, ...] | list[int],
    x_cols: list[str],
    unit_col: str,
    time_col: str,
    vcov_type: str = "cluster_unit",
    W_sym: np.ndarray | None = None,
    unit_ids_order: list[str] | None = None,
    hac_lags: int = 2,
    spatial_rho: float = 0.35,
    n_boot: int = 99,
    seed: int = 2026,
    alpha: float = 0.05,
) -> float:
    """Simultaneous sup-t wild cluster multiplier bootstrap critical value across all LP horizons."""
    horizon_fits = []
    all_units = sorted(work[unit_col].astype(str).unique().tolist())
    uid_to_pos = {u: i for i, u in enumerate(all_units)}

    for h in horizons:
        lead_col = f"_y_lead_{int(h)}"
        sub = work[[lead_col] + x_cols + [unit_col, time_col]].dropna().copy()
        if len(sub) <= len(x_cols) + 2:
            continue
        u_codes = pd.Categorical(sub[unit_col]).codes
        t_codes = pd.Categorical(sub[time_col]).codes
        y_t = demean_twoway_fe(sub[lead_col].to_numpy(dtype=np.float64), u_codes, t_codes)
        X_t = demean_twoway_fe(sub[x_cols].to_numpy(dtype=np.float64), u_codes, t_codes)
        XtX = X_t.T @ X_t
        bread = np.linalg.pinv(XtX)
        beta = bread @ (X_t.T @ y_t)
        resid = y_t - X_t @ beta
        V, _ = compute_vcov_from_demeaned(
            X_tilde=X_t,
            resid=resid,
            unit_codes=u_codes,
            time_codes=t_codes,
            vcov_type=vcov_type,
            bread=bread,
            W_sym=W_sym,
            unit_ids_order=unit_ids_order,
            unit_str_col=sub[unit_col].astype(str).to_numpy(),
            hac_lags=hac_lags,
            spatial_rho=spatial_rho,
        )
        se = np.sqrt(np.maximum(np.diag(V), 1e-15))
        u_global_idx = sub[unit_col].astype(str).map(uid_to_pos).to_numpy(dtype=np.int64)
        # Influence scores per observation for low (col 0) and high (col 1) regimes
        psi = (X_t * resid[:, None]) @ bread
        horizon_fits.append((psi[:, :2], se[:2], u_global_idx))

    if not horizon_fits:
        return 1.96

    rng = np.random.default_rng(seed)
    sup_t = np.zeros(n_boot, dtype=np.float64)
    n_u = len(all_units)
    for b in range(n_boot):
        signs = rng.choice([-1.0, 1.0], size=n_u)
        max_t = 0.0
        for psi_2, se_2, u_idx in horizon_fits:
            w = signs[u_idx][:, None]
            boot_diff = np.sum(psi_2 * w, axis=0)
            t_vec = np.abs(boot_diff) / se_2
            max_t = max(max_t, float(np.max(t_vec)))
        sup_t[b] = max_t
    return float(np.quantile(sup_t, 1.0 - alpha))


def estimate_state_dependent_lp(
    df: pd.DataFrame,
    y_col: str = "y",
    shock_col: str = "compound_index",
    state_col: str = "state_var",
    threshold: float = 0.65,
    horizons: tuple[int, ...] | list[int] = (0, 1, 2, 3, 4),
    smooth: bool = False,
    gamma: float = 12.0,
    controls: list[str] | None = None,
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    vcov_type: str = "cluster_unit",
    W_sym: np.ndarray | None = None,
    unit_ids_order: list[str] | None = None,
    hac_lags: int = 2,
    spatial_rho: float = 0.35,
    uniform_bands: bool = False,
    n_boot: int = 99,
    seed: int = 2026,
    run_id: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate sharp or smooth logistic state-dependent Local Projections across horizons."""
    work = df.sort_values([unit_col, time_col]).copy()
    if not run_id and "run_id" in work.columns:
        run_id = str(work["run_id"].iloc[0])

    # Transition state evaluated at t-1 to avoid contemporaneous feedback
    work["_state_lag"] = work.groupby(unit_col, sort=False)[state_col].shift(1)
    if smooth:
        work["_regime_w"] = _logistic_transition(work["_state_lag"].to_numpy(dtype=np.float64), threshold, gamma)
        estimator_name = "lp_smooth"
    else:
        work["_regime_w"] = np.where(
            work["_state_lag"].isna(),
            np.nan,
            (work["_state_lag"] >= threshold).astype(np.float64),
        )
        estimator_name = "lp_sharp"

    work["_shock_low"] = (1.0 - work["_regime_w"]) * work[shock_col]
    work["_shock_high"] = work["_regime_w"] * work[shock_col]
    work["_y_lag1"] = work.groupby(unit_col, sort=False)[y_col].shift(1)

    ctrl_cols = list(controls or []) + ["_y_lag1"]
    irf_rows: list[dict[str, Any]] = []
    coef_rows: list[dict[str, Any]] = []

    for h in horizons:
        h_int = int(h)
        lead_col = f"_y_lead_{h_int}"
        work[lead_col] = work.groupby(unit_col, sort=False)[y_col].shift(-h_int)
        x_cols = ["_shock_low", "_shock_high"] + ctrl_cols
        fit = ols_fe_vcov(
            work,
            y_col=lead_col,
            x_cols=x_cols,
            unit_col=unit_col,
            time_col=time_col,
            vcov_type=vcov_type,
            W_sym=W_sym,
            unit_ids_order=unit_ids_order,
            hac_lags=hac_lags,
            spatial_rho=spatial_rho,
        )
        for idx_term, regime_label in [(0, "low_regime"), (1, "high_regime")]:
            est = float(fit["beta"][idx_term])
            se = float(fit["se"][idx_term])
            ci_lo = float(fit["ci_low"][idx_term])
            ci_hi = float(fit["ci_high"][idx_term])
            pval = float(fit["p_value"][idx_term])
            tval = float(fit["t_stat"][idx_term])
            irf_rows.append(
                {
                    "horizon": h_int,
                    "regime": regime_label,
                    "estimate": est,
                    "se": se,
                    "ci_low": ci_lo,
                    "ci_high": ci_hi,
                    "p_value": pval,
                    "n_obs": fit["n_obs"],
                    "estimator": estimator_name,
                    "language": "python",
                    "run_id": run_id,
                }
            )
            coef_rows.append(
                {
                    "model": f"{estimator_name}_h{h_int}",
                    "term": regime_label,
                    "estimate": est,
                    "se": se,
                    "t_stat": tval,
                    "p_value": pval,
                    "n_obs": fit["n_obs"],
                    "vcov_type": vcov_type,
                    "first_stage_f": float("nan"),
                    "weak_iv_flag": 0,
                    "spatial_confound_flag": 0,
                    "collider_risk_flag": 0,
                    "conservation_residual": 0.0,
                    "language": "python",
                    "run_id": run_id,
                }
            )

    irf_df = pd.DataFrame(irf_rows)
    if uniform_bands and len(irf_df) > 0:
        c_unif = compute_uniform_irf_bands(
            work=work,
            horizons=horizons,
            x_cols=["_shock_low", "_shock_high"] + ctrl_cols,
            unit_col=unit_col,
            time_col=time_col,
            vcov_type=vcov_type,
            W_sym=W_sym,
            unit_ids_order=unit_ids_order,
            hac_lags=hac_lags,
            spatial_rho=spatial_rho,
            n_boot=n_boot,
            seed=seed,
        )
        irf_df["ci_low_unif"] = irf_df["estimate"] - c_unif * irf_df["se"]
        irf_df["ci_high_unif"] = irf_df["estimate"] + c_unif * irf_df["se"]
        irf_df["sup_t_crit"] = c_unif

    return irf_df, pd.DataFrame(coef_rows)


def estimate_threshold_panel(
    df: pd.DataFrame,
    y_col: str = "y",
    shock_col: str = "compound_index",
    state_col: str = "state_var",
    n_grid: int = 25,
    trim: float = 0.15,
    smooth: bool = False,
    gamma: float = 12.0,
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    vcov_type: str = "cluster_unit",
    n_boot: int = 49,
    seed: int = 2026,
) -> dict[str, Any]:
    """Grid-search threshold panel estimation (Hansen-style profile SSR + sup-Wald test)."""
    work = df.sort_values([unit_col, time_col]).copy()
    work["_state_lag"] = work.groupby(unit_col, sort=False)[state_col].shift(1)
    work = work.dropna(subset=[y_col, shock_col, "_state_lag"]).copy()

    state_vals = work["_state_lag"].to_numpy(dtype=np.float64)
    grid = np.quantile(state_vals, np.linspace(trim, 1.0 - trim, n_grid))
    grid = np.unique(np.round(grid, 8))

    # Baseline linear FE SSR
    lin_fit = ols_fe_vcov(work, y_col=y_col, x_cols=[shock_col], unit_col=unit_col, time_col=time_col, vcov_type=vcov_type)
    ssr_linear = lin_fit["ssr"]

    best_ssr = np.inf
    best_tau = float(grid[0])
    best_fit: dict[str, Any] | None = None
    profile: list[dict[str, float]] = []

    for tau in grid:
        if smooth:
            w = _logistic_transition(state_vals, float(tau), gamma)
        else:
            w = (state_vals >= tau).astype(np.float64)
        if np.mean(w) < 0.05 or np.mean(w) > 0.95:
            continue
        work["_s_low"] = (1.0 - w) * work[shock_col]
        work["_s_high"] = w * work[shock_col]
        fit = ols_fe_vcov(work, y_col=y_col, x_cols=["_s_low", "_s_high"], unit_col=unit_col, time_col=time_col, vcov_type=vcov_type)
        profile.append({"tau": float(tau), "ssr": fit["ssr"]})
        if fit["ssr"] < best_ssr:
            best_ssr = fit["ssr"]
            best_tau = float(tau)
            best_fit = fit

    if best_fit is None:
        raise ValueError("No valid threshold candidate satisfied minimum regime support.")

    sup_f = float(((ssr_linear - best_ssr) / max(best_ssr / max(best_fit["n_obs"] - 2, 1), 1e-12)))

    # Wild cluster bootstrap p-value for H0: no threshold effect (linear model true)
    rng = np.random.default_rng(seed)
    resid_lin = lin_fit["resid"]
    y_hat_lin = demean_twoway_fe(work[y_col].to_numpy(dtype=np.float64), lin_fit["unit_codes"], lin_fit["time_codes"]) - resid_lin
    unique_units = np.unique(lin_fit["unit_codes"])
    X_lin = demean_twoway_fe(work[[shock_col]].to_numpy(dtype=np.float64), lin_fit["unit_codes"], lin_fit["time_codes"])
    boot_stats = []
    for _ in range(n_boot):
        signs = rng.choice([-1.0, 1.0], size=len(unique_units))
        y_star = y_hat_lin + resid_lin * signs[lin_fit["unit_codes"]]
        # Compute linear SSR on y_star
        b_lin = np.linalg.lstsq(X_lin, y_star, rcond=None)[0]
        ssr_l_b = float(np.sum((y_star - X_lin @ b_lin) ** 2))
        best_b = ssr_l_b
        for cand in profile[::max(1, len(profile) // 8)]:
            tau_c = cand["tau"]
            w_c = _logistic_transition(state_vals, tau_c, gamma) if smooth else (state_vals >= tau_c).astype(np.float64)
            X_c = demean_twoway_fe(
                np.column_stack([(1.0 - w_c) * work[shock_col].to_numpy(), w_c * work[shock_col].to_numpy()]),
                lin_fit["unit_codes"],
                lin_fit["time_codes"],
            )
            b_c = np.linalg.lstsq(X_c, y_star, rcond=None)[0]
            ssr_c = float(np.sum((y_star - X_c @ b_c) ** 2))
            if ssr_c < best_b:
                best_b = ssr_c
        f_b = ((ssr_l_b - best_b) / max(best_b / max(best_fit["n_obs"] - 2, 1), 1e-12))
        boot_stats.append(f_b)

    boot_p = float((1.0 + np.sum(np.asarray(boot_stats) >= sup_f)) / (n_boot + 1.0))

    return {
        "tau_hat": best_tau,
        "beta_low": float(best_fit["beta"][0]),
        "se_low": float(best_fit["se"][0]),
        "beta_high": float(best_fit["beta"][1]),
        "se_high": float(best_fit["se"][1]),
        "ssr_linear": float(ssr_linear),
        "ssr_threshold": float(best_ssr),
        "sup_f": sup_f,
        "bootstrap_p_value": boot_p,
        "n_obs": best_fit["n_obs"],
        "profile": pd.DataFrame(profile),
    }


def estimate_hysteresis_test(
    df: pd.DataFrame,
    y_col: str = "y",
    shock_col: str = "compound_index",
    state_col: str = "state_var",
    threshold: float = 0.65,
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    vcov_type: str = "cluster_unit",
) -> dict[str, Any]:
    """Test asymmetric shock paths (positive vs negative) and post-crossing cumulative hysteresis."""
    work = df.sort_values([unit_col, time_col]).copy()
    work["_d_shock"] = work.groupby(unit_col, sort=False)[shock_col].diff()
    work["_shock_pos"] = np.maximum(work["_d_shock"], 0.0)
    work["_shock_neg"] = np.maximum(-work["_d_shock"], 0.0)
    # Ever-crossed indicator: path-dependent scarring once threshold was breached prior to t
    work["_crossed"] = (
        work.groupby(unit_col, sort=False)[state_col]
        .transform(lambda s: (s.shift(1) >= threshold).cummax().fillna(0.0))
        .astype(np.float64)
    )
    fit = ols_fe_vcov(
        work,
        y_col=y_col,
        x_cols=["_shock_pos", "_shock_neg", "_crossed"],
        unit_col=unit_col,
        time_col=time_col,
        vcov_type=vcov_type,
    )
    # Wald test H0: beta_pos + beta_neg == 0 (symmetric reversal vs asymmetric scarring)
    R = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    diff = float(R @ fit["beta"])
    var_diff = float(R @ fit["vcov"] @ R)
    wald_t = diff / np.sqrt(max(var_diff, 1e-15))
    asym_p = float(2.0 * stats.t.sf(abs(wald_t), df=fit["df_t"]))
    return {
        "beta_pos": float(fit["beta"][0]),
        "se_pos": float(fit["se"][0]),
        "beta_neg": float(fit["beta"][1]),
        "se_neg": float(fit["se"][1]),
        "beta_post_crossing": float(fit["beta"][2]),
        "se_post_crossing": float(fit["se"][2]),
        "p_post_crossing": float(fit["p_value"][2]),
        "asymmetry_diff": diff,
        "asymmetry_p_value": asym_p,
        "n_obs": fit["n_obs"],
    }


def estimate_fragility_interaction(
    df: pd.DataFrame,
    y_col: str = "y",
    shock_col: str = "compound_index",
    fragility_col: str = "fragility_index",
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    vcov_type: str = "cluster_unit",
) -> dict[str, Any]:
    """Test whether pre-shock EWS fragility amplifies exogenous shock damage."""
    work = df.sort_values([unit_col, time_col]).copy()
    work["_frag_lag"] = work.groupby(unit_col, sort=False)[fragility_col].shift(1)
    work["_shock_x_frag"] = work[shock_col] * work["_frag_lag"]
    fit = ols_fe_vcov(
        work,
        y_col=y_col,
        x_cols=[shock_col, "_frag_lag", "_shock_x_frag"],
        unit_col=unit_col,
        time_col=time_col,
        vcov_type=vcov_type,
    )
    return {
        "terms": ["shock", "fragility_lag", "shock_x_fragility"],
        "beta": fit["beta"],
        "se": fit["se"],
        "t_stat": fit["t_stat"],
        "p_value": fit["p_value"],
        "n_obs": fit["n_obs"],
    }


def estimate_staggered_hysteresis(
    df: pd.DataFrame,
    y_col: str = "y",
    state_col: str = "state_var",
    threshold: float = 0.65,
    event_window: tuple[int, int] = (-2, 4),
    unit_col: str = "unit_id",
    time_col: str = "time_id",
) -> dict[str, Any]:
    """Cohort-specific staggered crossing event-study avoiding forbidden-comparison bias."""
    work = df.sort_values([unit_col, time_col]).copy()
    # Identify first threshold-crossing period g_i for each unit (inf if never crossed)
    crossed_rows = work[work[state_col] >= threshold]
    first_cross = crossed_rows.groupby(unit_col)[time_col].min().to_dict()
    work["_cohort"] = work[unit_col].map(lambda u: first_cross.get(u, np.inf))

    cohorts = sorted(c for c in set(first_cross.values()) if np.isfinite(c))
    e_lo, e_hi = int(event_window[0]), int(event_window[1])
    event_times = list(range(e_lo, e_hi + 1))

    cohort_att_rows: list[dict[str, Any]] = []
    for g in cohorts:
        base_t = g - 1
        # Clean controls: never-crossed or not-yet-crossed throughout window up to max(t)
        for et in event_times:
            if et == -1:
                continue
            target_t = g + et
            valid_units = work.loc[
                (work[time_col] == target_t) & ((work["_cohort"] == g) | (work["_cohort"] > max(target_t, g))),
                unit_col,
            ].unique()
            sub_t = work[(work[unit_col].isin(valid_units)) & (work[time_col] == target_t)][[unit_col, y_col, "_cohort"]]
            sub_b = work[(work[unit_col].isin(valid_units)) & (work[time_col] == base_t)][[unit_col, y_col]]
            merged = sub_t.merge(sub_b, on=unit_col, suffixes=("_t", "_b"))
            if len(merged) < 4:
                continue
            merged["_dy"] = merged[f"{y_col}_t"] - merged[f"{y_col}_b"]
            tr = merged[merged["_cohort"] == g]["_dy"].to_numpy(dtype=np.float64)
            co = merged[merged["_cohort"] > max(target_t, g)]["_dy"].to_numpy(dtype=np.float64)
            if len(tr) < 1 or len(co) < 2:
                continue
            att_ge = float(np.mean(tr) - np.mean(co))
            se_ge = float(np.sqrt(np.var(tr, ddof=1) / max(len(tr), 1) + np.var(co, ddof=1) / len(co))) if len(tr) > 1 else float(np.std(co, ddof=1) / np.sqrt(len(co)))
            cohort_att_rows.append(
                {
                    "cohort": int(g),
                    "event_time": int(et),
                    "att": att_ge,
                    "se": se_ge,
                    "n_treated": int(len(tr)),
                    "n_control": int(len(co)),
                }
            )

    cohort_df = pd.DataFrame(cohort_att_rows)
    agg_rows: list[dict[str, Any]] = []
    for et in event_times:
        if et == -1:
            agg_rows.append({"event_time": -1, "att": 0.0, "se": 0.0, "n_cohorts": len(cohorts)})
            continue
        sub_et = cohort_df[cohort_df["event_time"] == et] if len(cohort_df) else pd.DataFrame()
        if len(sub_et) == 0:
            continue
        w = sub_et["n_treated"].to_numpy(dtype=np.float64)
        w = w / np.sum(w)
        att_bar = float(np.sum(w * sub_et["att"].to_numpy(dtype=np.float64)))
        se_bar = float(np.sqrt(np.sum((w ** 2) * (sub_et["se"].to_numpy(dtype=np.float64) ** 2))))
        agg_rows.append({"event_time": int(et), "att": att_bar, "se": se_bar, "n_cohorts": int(len(sub_et))})

    agg_df = pd.DataFrame(agg_rows).sort_values("event_time").reset_index(drop=True)
    post_vals = agg_df.loc[agg_df["event_time"] >= 0, "att"] if len(agg_df) else pd.Series(dtype=float)
    return {
        "event_study": agg_df,
        "cohort_atts": cohort_df,
        "n_cohorts": int(len(cohorts)),
        "mean_post_att": float(post_vals.mean()) if len(post_vals) else 0.0,
    }
