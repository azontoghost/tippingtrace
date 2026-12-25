"""Extension 4: Multi-resolution spatial & temporal reconciliation (scalebridge)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .tipping import estimate_threshold_panel, ols_fe_vcov


def reconcile_multiscale(
    df: pd.DataFrame,
    spatial_levels: tuple[str, ...] = ("unit_id", "region_id"),
    temporal_windows: tuple[int, ...] = (1, 2, 4),
    y_col: str = "y",
    shock_col: str = "compound_index",
    state_col: str = "state_var",
    time_col: str = "time_id",
    weight_col: str | None = None,
    estimate_thresholds: bool = False,
) -> dict[str, Any]:
    """Evaluate MAUP and temporal-window sensitivity across nested spatial and temporal scales."""
    rows: list[dict[str, Any]] = []
    for sp_col in spatial_levels:
        if sp_col not in df.columns:
            continue
        for t_win in temporal_windows:
            work = df.copy()
            work["_t_bucket"] = (work[time_col].astype(int) // int(t_win)) * int(t_win)
            agg_cols = [y_col, shock_col, state_col]
            if weight_col and weight_col in work.columns:
                w = np.maximum(work[weight_col].to_numpy(dtype=np.float64), 1e-12)
                for c in agg_cols:
                    work[f"_w_{c}"] = work[c] * w
                grp = work.groupby([sp_col, "_t_bucket"], as_index=False).agg(
                    **{c: (f"_w_{c}", "sum") for c in agg_cols},
                    _w_sum=(weight_col, "sum"),
                )
                for c in agg_cols:
                    grp[c] = grp[c] / np.maximum(grp["_w_sum"], 1e-12)
            else:
                grp = work.groupby([sp_col, "_t_bucket"], as_index=False)[agg_cols].mean()

            grp = grp.rename(columns={sp_col: "_unit_s", "_t_bucket": "_time_s"})
            if grp["_unit_s"].nunique() < 3 or grp["_time_s"].nunique() < 3:
                continue

            fit = ols_fe_vcov(grp, y_col=y_col, x_cols=[shock_col], unit_col="_unit_s", time_col="_time_s")
            tau_hat = np.nan
            if estimate_thresholds and len(grp) >= 30:
                try:
                    th = estimate_threshold_panel(
                        grp,
                        y_col=y_col,
                        shock_col=shock_col,
                        state_col=state_col,
                        unit_col="_unit_s",
                        time_col="_time_s",
                        n_grid=12,
                        n_boot=19,
                    )
                    tau_hat = th["tau_hat"]
                except ValueError:
                    tau_hat = np.nan

            rows.append(
                {
                    "spatial_level": sp_col,
                    "temporal_window": int(t_win),
                    "elasticity": float(fit["beta"][0]),
                    "se": float(fit["se"][0]),
                    "p_value": float(fit["p_value"][0]),
                    "tau_hat": float(tau_hat),
                    "n_units": int(grp["_unit_s"].nunique()),
                    "n_periods": int(grp["_time_s"].nunique()),
                    "n_obs": int(fit["n_obs"]),
                }
            )

    curve = pd.DataFrame(rows)
    if len(curve):
        el_range = float(curve["elasticity"].max() - curve["elasticity"].min())
        el_cv = float(curve["elasticity"].std(ddof=0) / max(abs(curve["elasticity"].mean()), 1e-12))
    else:
        el_range = 0.0
        el_cv = 0.0

    return {
        "sensitivity_curve": curve,
        "elasticity_range": el_range,
        "elasticity_cv": el_cv,
    }
