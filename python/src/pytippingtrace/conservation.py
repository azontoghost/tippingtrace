"""Pillar 4: Conservation & feasibility guardrails and constrained counterfactual IRF simulation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def enforce_nonnegativity(values: np.ndarray | pd.Series, floor: float = 0.0) -> np.ndarray:
    """Clip vector to >= floor while preserving shape."""
    arr = np.asarray(values, dtype=np.float64)
    return np.maximum(arr, float(floor))


def project_simplex_bounded(
    values: np.ndarray,
    total_mass: float = 1.0,
    lower: float = 0.0,
    upper: float | None = None,
) -> np.ndarray:
    """Euclidean projection onto the bounded simplex {x : sum(x)=total_mass, lower <= x <= upper}."""
    v = np.asarray(values, dtype=np.float64).ravel()
    n = len(v)
    if n == 0:
        return v
    hi = np.inf if upper is None else float(upper)
    lo = float(lower)
    if lo * n > total_mass + 1e-12 or hi * n < total_mass - 1e-12:
        raise ValueError("Infeasible simplex bounds for requested total_mass.")

    # Bisection on dual multiplier lambda: sum(clip(v - lambda, lo, hi)) == total_mass
    lam_lo = float(np.min(v) - (hi if np.isfinite(hi) else total_mass)) - 1.0
    lam_hi = float(np.max(v) - lo) + 1.0
    for _ in range(100):
        mid = 0.5 * (lam_lo + lam_hi)
        s = float(np.sum(np.clip(v - mid, lo, hi)))
        if abs(s - total_mass) < 1e-13:
            break
        if s > total_mass:
            lam_lo = mid
        else:
            lam_hi = mid
    proj = np.clip(v - 0.5 * (lam_lo + lam_hi), lo, hi)
    # Final micro-normalization within bounds if needed
    diff = total_mass - float(np.sum(proj))
    if abs(diff) > 1e-13:
        slack = (hi - proj) if diff > 0 else (proj - lo)
        w = np.where(slack > 0, slack, 0.0)
        if np.sum(w) > 0:
            proj += diff * (w / np.sum(w))
    return proj


def enforce_flow_conservation(
    flows: np.ndarray,
    target_total: float | None = None,
    nonnegative: bool = True,
) -> tuple[np.ndarray, float]:
    """Enforce exact aggregate mass/energy/flow conservation and return max residual."""
    arr = np.asarray(flows, dtype=np.float64)
    target = float(np.sum(arr)) if target_total is None else float(target_total)
    if nonnegative:
        projected = project_simplex_bounded(arr, total_mass=target, lower=0.0)
    else:
        shift = (target - float(np.sum(arr))) / max(arr.size, 1)
        projected = arr + shift
    residual = abs(float(np.sum(projected)) - target)
    return projected.reshape(arr.shape), float(residual)


def enforce_transition_matrix(P: np.ndarray, lower: float = 0.0, upper: float = 1.0) -> tuple[np.ndarray, float]:
    """Project each row of transition matrix P onto bounded probability simplex."""
    mat = np.asarray(P, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("Transition matrix P must be square 2D.")
    out = np.zeros_like(mat)
    for i in range(mat.shape[0]):
        out[i] = project_simplex_bounded(mat[i], total_mass=1.0, lower=lower, upper=upper)
    max_row_err = float(np.max(np.abs(out.sum(axis=1) - 1.0)))
    return out, max_row_err


def simulate_counterfactual_irf(
    irf_df: pd.DataFrame,
    baseline_level: float = 1.0,
    shock_size: float = 1.0,
    lower_bound: float = 0.0,
    upper_bound: float | None = None,
    budget_total: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Simulate counterfactual trajectories from regime IRFs under conservation & bound guardrails."""
    rows = []
    max_res = 0.0
    for regime, grp in irf_df.groupby("regime", sort=False):
        grp_s = grp.sort_values("horizon")
        raw_path = baseline_level + shock_size * grp_s["estimate"].to_numpy(dtype=np.float64)
        ci_lo_path = baseline_level + shock_size * grp_s["ci_low"].to_numpy(dtype=np.float64)
        ci_hi_path = baseline_level + shock_size * grp_s["ci_high"].to_numpy(dtype=np.float64)

        hi = np.inf if upper_bound is None else float(upper_bound)
        if budget_total is not None:
            constrained = project_simplex_bounded(raw_path, total_mass=float(budget_total), lower=lower_bound, upper=hi)
            res = abs(float(np.sum(constrained)) - float(budget_total))
        else:
            constrained = np.clip(raw_path, lower_bound, hi)
            res = float(np.max(np.maximum(lower_bound - constrained, 0.0)))
        max_res = max(max_res, res)

        lo_c = np.clip(ci_lo_path, lower_bound, hi)
        hi_c = np.clip(ci_hi_path, lower_bound, hi)
        for h_val, r_val, c_val, l_val, u_val in zip(
            grp_s["horizon"], raw_path, constrained, lo_c, hi_c
        ):
            rows.append(
                {
                    "horizon": int(h_val),
                    "regime": str(regime),
                    "unconstrained_path": float(r_val),
                    "constrained_path": float(c_val),
                    "ci_low": float(l_val),
                    "ci_high": float(u_val),
                }
            )

    return pd.DataFrame(rows), {"max_conservation_residual": float(max_res)}
