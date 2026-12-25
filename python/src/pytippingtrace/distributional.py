"""Extension 3: Distributional quantile/strata heterogeneity and safe-and-just corridor diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .tipping import demean_twoway_fe, ols_fe_vcov


def _irls_quantile_regression(X: np.ndarray, y: np.ndarray, tau: float, max_iter: int = 100, tol: float = 1e-6) -> np.ndarray:
    """Exact IRLS L1 solver for quantile regression on demeaned variables."""
    eps = 1e-6
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(max_iter):
        resid = y - X @ beta
        # Asymmetric check-loss IRLS weights
        abs_r = np.maximum(np.abs(resid), eps)
        w = np.where(resid >= 0, tau / abs_r, (1.0 - tau) / abs_r)
        Xw = X * w[:, None]
        try:
            beta_new = np.linalg.solve(Xw.T @ X + 1e-10 * np.eye(X.shape[1]), Xw.T @ y)
        except np.linalg.LinAlgError:
            beta_new = np.linalg.lstsq(Xw, y * w, rcond=None)[0]
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    return beta


def estimate_quantile_heterogeneity(
    df: pd.DataFrame,
    y_col: str = "y",
    shock_col: str = "compound_index",
    quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    n_boot: int = 49,
    seed: int = 2026,
) -> pd.DataFrame:
    """Estimate heterogeneous shock effects across quantiles with unit block-bootstrap SEs."""
    sub = df[[y_col, shock_col, unit_col, time_col]].dropna().copy()
    unit_codes = pd.Categorical(sub[unit_col]).codes
    time_codes = pd.Categorical(sub[time_col]).codes
    y_t = demean_twoway_fe(sub[y_col].to_numpy(dtype=np.float64), unit_codes, time_codes)
    X_t = demean_twoway_fe(sub[[shock_col]].to_numpy(dtype=np.float64), unit_codes, time_codes)

    rng = np.random.default_rng(seed)
    unique_u = np.unique(unit_codes)
    u_groups = [np.where(unit_codes == u)[0] for u in unique_u]

    rows = []
    for tau in quantiles:
        b = _irls_quantile_regression(X_t, y_t, float(tau))
        boot_vals = []
        for _ in range(n_boot):
            sampled = rng.integers(0, len(u_groups), size=len(u_groups))
            idx_b = np.concatenate([u_groups[i] for i in sampled])
            b_boot = _irls_quantile_regression(X_t[idx_b], y_t[idx_b], float(tau))
            boot_vals.append(float(b_boot[0]))
        se = float(np.std(boot_vals, ddof=1)) if len(boot_vals) > 1 else 0.0
        est = float(b[0])
        rows.append(
            {
                "quantile": float(tau),
                "estimate": est,
                "se": se,
                "ci_low": est - 1.96 * se,
                "ci_high": est + 1.96 * se,
                "n_obs": int(len(sub)),
            }
        )
    return pd.DataFrame(rows)


def estimate_strata_heterogeneity(
    df: pd.DataFrame,
    strata_col: str = "vuln_tier",
    y_col: str = "y",
    shock_col: str = "compound_index",
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    vcov_type: str = "cluster_unit",
) -> pd.DataFrame:
    """Estimate shock slopes across vulnerability/equity tiers via interacted two-way FE."""
    work = df.dropna(subset=[y_col, shock_col, strata_col]).copy()
    tiers = sorted(work[strata_col].unique().tolist())
    x_cols = []
    for tier in tiers:
        cname = f"_shock_tier_{tier}"
        work[cname] = ((work[strata_col] == tier).astype(np.float64)) * work[shock_col]
        x_cols.append(cname)

    fit = ols_fe_vcov(work, y_col=y_col, x_cols=x_cols, unit_col=unit_col, time_col=time_col, vcov_type=vcov_type)
    rows = []
    for i, tier in enumerate(tiers):
        rows.append(
            {
                "stratum": tier,
                "estimate": float(fit["beta"][i]),
                "se": float(fit["se"][i]),
                "p_value": float(fit["p_value"][i]),
                "ci_low": float(fit["ci_low"][i]),
                "ci_high": float(fit["ci_high"][i]),
                "n_obs": int((work[strata_col] == tier).sum()),
            }
        )
    return pd.DataFrame(rows)


def evaluate_corridor_exceedance(
    df: pd.DataFrame,
    outcome_col: str = "y",
    lower_bound: float = 0.0,
    upper_bound: float | None = None,
    secondary_col: str | None = None,
    strata_col: str = "vuln_tier",
) -> dict[str, Any]:
    """Compute distance-to-threshold, safe-and-just corridor exceedance, and multi-objective Pareto flags."""
    work = df.copy()
    vals = work[outcome_col].to_numpy(dtype=np.float64)
    below = vals < float(lower_bound)
    above = (vals > float(upper_bound)) if upper_bound is not None else np.zeros_like(below)
    exceeded = below | above

    dist_lo = vals - float(lower_bound)
    dist_hi = (float(upper_bound) - vals) if upper_bound is not None else np.full_like(vals, np.inf)
    corridor_margin = np.minimum(dist_lo, dist_hi)

    work["corridor_exceeded"] = exceeded.astype("int8")
    work["corridor_margin"] = corridor_margin

    by_strata = (
        work.groupby(strata_col, as_index=False)
        .agg(
            n_obs=("corridor_exceeded", "count"),
            exceedance_rate=("corridor_exceeded", "mean"),
            mean_margin=("corridor_margin", "mean"),
            min_margin=("corridor_margin", "min"),
        )
        if strata_col in work.columns
        else pd.DataFrame()
    )

    pareto_win_rate = np.nan
    if secondary_col is not None and secondary_col in work.columns:
        # Non-dominated observations relative to sample medians on paired objectives
        med_1 = float(np.nanmedian(vals))
        med_2 = float(np.nanmedian(work[secondary_col].to_numpy(dtype=np.float64)))
        joint_win = (vals >= med_1) & (work[secondary_col].to_numpy(dtype=np.float64) >= med_2)
        pareto_win_rate = float(np.mean(joint_win))

    return {
        "overall_exceedance_rate": float(np.mean(exceeded)),
        "mean_corridor_margin": float(np.mean(corridor_margin)),
        "by_strata": by_strata,
        "joint_frontier_win_rate": pareto_win_rate,
    }
