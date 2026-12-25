"""Deterministic synthetic benchmark DGP with planted tipping, EWS, spillover, and hysteresis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .compound import compute_compound_stress_index
from .contract import compute_run_id
from .ews import compute_ews_fragility


def generate_benchmark_dataset(
    n_units: int = 40,
    n_periods: int = 36,
    threshold: float = 0.65,
    seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a reproducible synthetic panel and sparse network with planted tipping & spillovers."""
    rng = np.random.default_rng(seed)
    unit_ids = [f"U{i:03d}" for i in range(n_units)]
    region_ids = [f"R{i // 8:02d}" for i in range(n_units)]
    vuln_tiers = [1 + (i % 3) for i in range(n_units)]

    # Build sparse directed weighted network (ring + random long-range teleconnections)
    edge_rows = []
    W = np.zeros((n_units, n_units), dtype=np.float64)
    for tgt in range(n_units):
        nbrs = {
            (tgt - 1) % n_units: 0.45,
            (tgt + 1) % n_units: 0.30,
            (tgt + 7) % n_units: 0.25,
        }
        for src, w_val in nbrs.items():
            if src != tgt:
                W[tgt, src] = w_val
                edge_rows.append(
                    {
                        "source_id": unit_ids[src],
                        "target_id": unit_ids[tgt],
                        "weight": float(w_val),
                        "edge_type": "telecoupling_trade",
                    }
                )
    W2 = W @ W

    # Pre-allocate panel trajectories
    alpha_u = rng.normal(0.0, 0.30, size=n_units)
    gamma_t = rng.normal(0.0, 0.12, size=n_periods)
    origin_shock = rng.normal(0.0, 1.0, size=(n_units, n_periods))
    tail_factor = rng.exponential(0.5, size=(n_units, n_periods))
    shock_1 = 0.85 * origin_shock + 0.65 * tail_factor + rng.normal(0.0, 0.35, size=(n_units, n_periods))
    shock_2 = 0.70 * origin_shock + 0.75 * tail_factor + rng.normal(0.0, 0.35, size=(n_units, n_periods))

    # Construct raw DataFrame first to compute standardized compound_index
    panel_rows = []
    for t in range(n_periods):
        for i in range(n_units):
            panel_rows.append(
                {
                    "unit_id": unit_ids[i],
                    "time_id": int(t),
                    "region_id": region_ids[i],
                    "y": 0.0,
                    "shock_1": float(shock_1[i, t]),
                    "shock_2": float(shock_2[i, t]),
                    "compound_index": 0.0,
                    "state_var": 0.0,
                    "fragility_index": 0.0,
                    "origin_shock": float(origin_shock[i, t]),
                    "vuln_tier": int(vuln_tiers[i]),
                    "missing_flag": 0,
                }
            )
    df = pd.DataFrame(panel_rows)
    df, _ = compute_compound_stress_index(df, shock_cols=["shock_1", "shock_2"], tail_alpha=0.55)

    # Reshape compound_index (n_units, n_periods)
    comp_mat = df.pivot(index="unit_id", columns="time_id", values="compound_index").loc[unit_ids].to_numpy()

    # Evolving state variable: units gradually drift toward threshold with critical slowing down (higher AR1 & variance)
    state_mat = np.zeros((n_units, n_periods), dtype=np.float64)
    state_mat[:, 0] = 0.25 + 0.20 * (np.arange(n_units) / max(n_units - 1, 1))
    for t in range(1, n_periods):
        drift = 0.012 + 0.04 * (comp_mat[:, t - 1] - 0.5)
        # Near threshold, autocorrelation and noise variance increase (critical slowing down)
        proximity = np.exp(-((state_mat[:, t - 1] - threshold) ** 2) / 0.06)
        phi = 0.50 + 0.42 * proximity
        noise_sd = 0.025 + 0.055 * proximity
        state_mat[:, t] = np.clip(
            phi * state_mat[:, t - 1] + (1.0 - phi) * (0.42 + 0.014 * t) + drift + rng.normal(0.0, noise_sd),
            0.05,
            1.15,
        )

    # Write state_var into df and compute strict-lag EWS fragility
    state_map = {(unit_ids[i], t): float(state_mat[i, t]) for i in range(n_units) for t in range(n_periods)}
    df["state_var"] = [state_map[(u, t)] for u, t in zip(df["unit_id"], df["time_id"])]
    df = compute_ews_fragility(df, state_col="state_var", window=8, lag_strict=True)
    frag_mat = df.pivot(index="unit_id", columns="time_id", values="fragility_index").loc[unit_ids].to_numpy()

    # Simulate outcome y with planted tipping, hysteresis scarring, fragility interaction, and network spillovers
    y_mat = np.zeros((n_units, n_periods), dtype=np.float64)
    crossed_ever = np.zeros(n_units, dtype=np.float64)
    for t in range(n_periods):
        c_t = comp_mat[:, t]
        wx_t = W @ c_t
        w2x_t = W2 @ c_t
        if t == 0:
            regime_t = (state_mat[:, 0] >= threshold).astype(np.float64)
            frag_lag = np.zeros(n_units)
            y_lag = np.zeros(n_units)
        else:
            regime_t = (state_mat[:, t - 1] >= threshold).astype(np.float64)
            crossed_ever = np.maximum(crossed_ever, regime_t)
            frag_lag = frag_mat[:, t - 1]
            y_lag = y_mat[:, t - 1]

        # Planted causal DGP:
        # Low-regime own effect: -0.55; High-regime own effect: -1.85
        # Fragility interaction: -0.25 * c_t * frag_lag
        # Network spillover 1st order: -0.45 * wx_t; 2nd order: -0.18 * w2x_t
        # Post-crossing hysteresis scarring: -0.35 * crossed_ever
        own_effect = (-0.55 * (1.0 - regime_t) - 1.85 * regime_t) * c_t
        vuln_mult = 1.0 + 0.15 * (np.asarray(vuln_tiers) - 1)
        y_mat[:, t] = (
            1.20
            + alpha_u
            + gamma_t[t]
            + 0.25 * y_lag
            + own_effect * vuln_mult
            - 0.25 * (c_t * frag_lag)
            - 0.45 * wx_t
            - 0.18 * w2x_t
            - 0.35 * crossed_ever
            + rng.normal(0.0, 0.08, size=n_units)
        )

    y_map = {(unit_ids[i], t): float(y_mat[i, t]) for i in range(n_units) for t in range(n_periods)}
    df["y"] = [y_map[(u, t)] for u, t in zip(df["unit_id"], df["time_id"])]

    # Drop auxiliary EWS detail cols for core contract or keep them (contract validates required subset)
    run_id = compute_run_id(df, config={"seed": seed, "threshold": threshold, "n_units": n_units, "n_periods": n_periods})
    df["run_id"] = run_id

    weights_df = pd.DataFrame(edge_rows)
    weights_df["run_id"] = run_id

    return df.sort_values(["unit_id", "time_id"]).reset_index(drop=True), weights_df
