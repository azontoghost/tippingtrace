"""Extension 1: Early-Warning Signals (EWS) for pre-tipping fragility and acceleration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _rolling_ar1_1d(arr: np.ndarray) -> float:
    if len(arr) < 4 or np.std(arr) < 1e-12:
        return 0.0
    x0 = arr[:-1]
    x1 = arr[1:]
    if np.std(x0) < 1e-12 or np.std(x1) < 1e-12:
        return 0.0
    corr = np.corrcoef(x0, x1)[0, 1]
    return float(0.0 if np.isnan(corr) else np.clip(corr, -0.999, 0.999))


def _rolling_spectral_ratio_1d(arr: np.ndarray) -> float:
    """Low-frequency power ratio (red-shift / critical slowing down indicator)."""
    if len(arr) < 6 or np.std(arr) < 1e-12:
        return 0.5
    centered = arr - np.mean(arr)
    fft_vals = np.abs(np.fft.rfft(centered)) ** 2
    power = fft_vals[1:]  # exclude DC
    total = float(np.sum(power))
    if total <= 1e-12:
        return 0.5
    half = max(1, len(power) // 2)
    return float(np.sum(power[:half]) / total)


def compute_ews_fragility(
    df: pd.DataFrame,
    state_col: str = "state_var",
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    window: int = 8,
    lag_strict: bool = True,
) -> pd.DataFrame:
    """Compute pre-shock EWS rolling variance, lag-1 AR, flickering, spectral ratio, and composite fragility."""
    if window < 4:
        raise ValueError("EWS rolling window must be at least 4 periods.")

    out = df.sort_values([unit_col, time_col]).copy()
    ar1_list = np.zeros(len(out), dtype=np.float64)
    var_list = np.zeros(len(out), dtype=np.float64)
    flicker_list = np.zeros(len(out), dtype=np.float64)
    spectral_list = np.zeros(len(out), dtype=np.float64)
    tau_list = np.zeros(len(out), dtype=np.float64)

    for _, idx in out.groupby(unit_col, sort=False).groups.items():
        pos = out.index.get_indexer(idx)
        vals = out.loc[idx, state_col].to_numpy(dtype=np.float64)
        n = len(vals)
        u_ar1 = np.zeros(n, dtype=np.float64)
        u_var = np.zeros(n, dtype=np.float64)
        u_flick = np.zeros(n, dtype=np.float64)
        u_spec = np.full(n, 0.5, dtype=np.float64)
        u_tau = np.zeros(n, dtype=np.float64)

        for i in range(n):
            end = i if lag_strict else i + 1
            start = max(0, end - window)
            seg = vals[start:end]
            seg = seg[np.isfinite(seg)]
            if len(seg) >= 4:
                u_ar1[i] = _rolling_ar1_1d(seg)
                u_var[i] = float(np.var(seg, ddof=1))
                # Flickering indicator: excess absolute skewness / bimodality proxy
                sk = stats.skew(seg) if np.std(seg) > 1e-12 else 0.0
                u_flick[i] = float(abs(0.0 if np.isnan(sk) else sk))
                u_spec[i] = _rolling_spectral_ratio_1d(seg)
                t_seq = np.arange(len(seg), dtype=np.float64)
                kt, _ = stats.kendalltau(t_seq, seg)
                u_tau[i] = float(0.0 if np.isnan(kt) else kt)
            elif len(seg) >= 2:
                u_var[i] = float(np.var(seg, ddof=1))

        ar1_list[pos] = u_ar1
        var_list[pos] = u_var
        flicker_list[pos] = u_flick
        spectral_list[pos] = u_spec
        tau_list[pos] = u_tau

    out["rolling_ar1"] = ar1_list
    out["rolling_var"] = var_list
    out["rolling_flicker"] = flicker_list
    out["rolling_spectral"] = spectral_list
    out["ews_trend_tau"] = tau_list

    # Standardize components across sample into a clean composite fragility index
    def _z(v: np.ndarray) -> np.ndarray:
        sd = float(np.std(v))
        return (v - float(np.mean(v))) / sd if sd > 1e-12 else np.zeros_like(v)

    composite = 0.40 * _z(ar1_list) + 0.30 * _z(var_list) + 0.15 * _z(flicker_list) + 0.15 * _z(spectral_list)
    out["fragility_index"] = composite
    return out
