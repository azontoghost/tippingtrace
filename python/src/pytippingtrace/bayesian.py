"""Bayesian hierarchical regime-switching priors with partial pooling and Dirichlet transitions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .display import TippingTraceResult
from .tipping import demean_twoway_fe


def _split_rhat(chains_2d: np.ndarray) -> float:
    """Compute split-chain Gelman-Rubin R-hat from shape (n_chains, n_draws)."""
    m, n = chains_2d.shape
    half = n // 2
    if half < 4:
        return 1.0
    splits = np.vstack([chains_2d[:, :half], chains_2d[:, half : 2 * half]])
    m_s, n_s = splits.shape
    chain_means = np.mean(splits, axis=1)
    grand_mean = float(np.mean(chain_means))
    B = n_s * float(np.var(chain_means, ddof=1))
    W = float(np.mean(np.var(splits, axis=1, ddof=1)))
    if W <= 1e-15:
        return 1.0
    var_hat = ((n_s - 1.0) / n_s) * W + (1.0 / n_s) * B
    return float(np.sqrt(max(var_hat / W, 1.0)))


def _ess_simple(x: np.ndarray) -> float:
    """Estimate effective sample size via lag-1..K positive autocorrelation sum."""
    n = len(x)
    if n < 10 or np.std(x) < 1e-14:
        return float(n)
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc) / n)
    rho_sum = 0.0
    for k in range(1, min(30, n // 3)):
        rho = float(np.dot(xc[:-k], xc[k:]) / (n * var))
        if rho <= 0.0:
            break
        rho_sum += rho
    return float(max(1.0, n / (1.0 + 2.0 * rho_sum)))


def estimate_bayesian_hierarchical_tipping(
    df: pd.DataFrame,
    outcome_col: str = "y",
    shock_col: str = "compound_index",
    state_col: str = "state_var",
    unit_col: str = "unit_id",
    time_col: str = "time_id",
    n_draws: int = 800,
    burnin: int = 250,
    n_chains: int = 2,
    prior_tau_mean: float = 0.60,
    prior_tau_sd: float = 0.15,
    prior_beta_sd: float = 2.0,
    dirichlet_alpha: float = 2.0,
    seed: int = 2026,
) -> TippingTraceResult:
    """Hierarchical Bayesian regime-switching panel with unit-specific thresholds and Dirichlet transitions."""
    work = df.sort_values([unit_col, time_col]).copy()
    work["_state_lag"] = work.groupby(unit_col, sort=False)[state_col].shift(1)
    work = work.dropna(subset=[outcome_col, shock_col, "_state_lag"]).reset_index(drop=True)

    units = sorted(work[unit_col].astype(str).unique().tolist())
    u_map = {u: i for i, u in enumerate(units)}
    u_idx = work[unit_col].astype(str).map(u_map).to_numpy(dtype=np.int64)
    t_idx = pd.Categorical(work[time_col]).codes
    n_u = len(units)
    n_obs = len(work)

    y_raw = work[outcome_col].to_numpy(dtype=np.float64)
    s_raw = work[shock_col].to_numpy(dtype=np.float64)
    z_lag = work["_state_lag"].to_numpy(dtype=np.float64)

    y_dm = demean_twoway_fe(y_raw, u_idx, t_idx)
    s_dm = demean_twoway_fe(s_raw, u_idx, t_idx)

    tau_lo = float(np.quantile(z_lag, 0.10))
    tau_hi = float(np.quantile(z_lag, 0.90))
    unit_rows = [np.where(u_idx == i)[0] for i in range(n_u)]

    total_iters = int(n_draws) + int(burnin)
    mu_tau_chains = np.zeros((n_chains, n_draws), dtype=np.float64)
    sigma_tau_chains = np.zeros((n_chains, n_draws), dtype=np.float64)
    mu_low_chains = np.zeros((n_chains, n_draws), dtype=np.float64)
    mu_high_chains = np.zeros((n_chains, n_draws), dtype=np.float64)
    p_stay_tipped_chains = np.zeros((n_chains, n_draws), dtype=np.float64)

    tau_unit_sum = np.zeros(n_u, dtype=np.float64)
    tau_unit_sq = np.zeros(n_u, dtype=np.float64)
    b_low_unit_sum = np.zeros(n_u, dtype=np.float64)
    b_high_unit_sum = np.zeros(n_u, dtype=np.float64)
    shrink_sum = np.zeros(n_u, dtype=np.float64)

    for ch in range(n_chains):
        rng = np.random.default_rng(seed + ch * 101)
        tau_i = np.full(n_u, np.clip(prior_tau_mean + rng.normal(0.0, 0.03), tau_lo, tau_hi), dtype=np.float64)
        mu_tau = float(np.clip(prior_tau_mean, tau_lo, tau_hi))
        sigma2_tau = float(prior_tau_sd ** 2)

        b_low = np.full(n_u, -0.15, dtype=np.float64)
        b_high = np.full(n_u, -0.35, dtype=np.float64)
        mu_low, mu_high = -0.15, -0.35
        omega2_low, omega2_high = 0.05, 0.05
        sigma2_eps = float(np.var(y_dm) * 0.5 + 1e-4)

        for it in range(total_iters):
            # 1. Update unit slopes (b_low_i, b_high_i) conditionally conjugate given tau_i
            for i in range(n_u):
                idx = unit_rows[i]
                if len(idx) == 0:
                    continue
                yi = y_dm[idx]
                si = s_dm[idx]
                ind_i = (z_lag[idx] >= tau_i[i]).astype(np.float64)
                x0 = (1.0 - ind_i) * si
                x1 = ind_i * si

                prec_0 = np.sum(x0 ** 2) / sigma2_eps + 1.0 / omega2_low
                mean_0 = (np.sum(x0 * (yi - b_high[i] * x1)) / sigma2_eps + mu_low / omega2_low) / prec_0
                b_low[i] = float(mean_0 + rng.normal(0.0, np.sqrt(1.0 / prec_0)))

                prec_1 = np.sum(x1 ** 2) / sigma2_eps + 1.0 / omega2_high
                mean_1 = (np.sum(x1 * (yi - b_low[i] * x0)) / sigma2_eps + mu_high / omega2_high) / prec_1
                b_high[i] = float(mean_1 + rng.normal(0.0, np.sqrt(1.0 / prec_1)))

                # 2. Metropolis-Hastings update for unit tipping threshold tau_i
                prop = float(tau_i[i] + rng.normal(0.0, 0.04))
                if tau_lo <= prop <= tau_hi:
                    ind_p = (z_lag[idx] >= prop).astype(np.float64)
                    pred_cur = ((1.0 - ind_i) * b_low[i] + ind_i * b_high[i]) * si
                    pred_pro = ((1.0 - ind_p) * b_low[i] + ind_p * b_high[i]) * si
                    ll_cur = -0.5 * np.sum((yi - pred_cur) ** 2) / sigma2_eps - 0.5 * ((tau_i[i] - mu_tau) ** 2) / sigma2_tau
                    ll_pro = -0.5 * np.sum((yi - pred_pro) ** 2) / sigma2_eps - 0.5 * ((prop - mu_tau) ** 2) / sigma2_tau
                    if np.log(max(rng.uniform(), 1e-15)) < (ll_pro - ll_cur):
                        tau_i[i] = prop

            # 3. Population hypermeans & hypervariances (Normal-Inverse-Gamma Gibbs)
            prec_mu_lo = n_u / omega2_low + 1.0 / (prior_beta_sd ** 2)
            mu_low = float((np.sum(b_low) / omega2_low) / prec_mu_lo + rng.normal(0.0, np.sqrt(1.0 / prec_mu_lo)))
            prec_mu_hi = n_u / omega2_high + 1.0 / (prior_beta_sd ** 2)
            mu_high = float((np.sum(b_high) / omega2_high) / prec_mu_hi + rng.normal(0.0, np.sqrt(1.0 / prec_mu_hi)))

            omega2_low = float(1.0 / rng.gamma(2.0 + 0.5 * n_u, 1.0 / (0.05 + 0.5 * np.sum((b_low - mu_low) ** 2))))
            omega2_high = float(1.0 / rng.gamma(2.0 + 0.5 * n_u, 1.0 / (0.05 + 0.5 * np.sum((b_high - mu_high) ** 2))))

            prec_mt = n_u / sigma2_tau + 1.0 / (prior_tau_sd ** 2)
            m_mt = (np.sum(tau_i) / sigma2_tau + prior_tau_mean / (prior_tau_sd ** 2)) / prec_mt
            mu_tau = float(np.clip(m_mt + rng.normal(0.0, np.sqrt(1.0 / prec_mt)), tau_lo, tau_hi))
            sigma2_tau = float(1.0 / rng.gamma(2.0 + 0.5 * n_u, 1.0 / (0.01 + 0.5 * np.sum((tau_i - mu_tau) ** 2))))

            # 4. Residual variance sigma2_eps
            tau_obs = tau_i[u_idx]
            ind_all = (z_lag >= tau_obs).astype(np.float64)
            pred_all = ((1.0 - ind_all) * b_low[u_idx] + ind_all * b_high[u_idx]) * s_dm
            ssr = float(np.sum((y_dm - pred_all) ** 2))
            sigma2_eps = float(1.0 / rng.gamma(2.0 + 0.5 * n_obs, 1.0 / (0.01 + 0.5 * ssr)))

            # 5. Dirichlet-Multinomial Markov transition matrix posterior draw
            n10, n11 = 0, 0
            for i in range(n_u):
                idx = unit_rows[i]
                if len(idx) < 2:
                    continue
                reg = (z_lag[idx] >= tau_i[i]).astype(int)
                for k in range(1, len(reg)):
                    if reg[k - 1] == 1:
                        if reg[k] == 1:
                            n11 += 1
                        else:
                            n10 += 1
            p_stay = float(rng.dirichlet([dirichlet_alpha + n10, dirichlet_alpha + n11])[1])

            if it >= burnin:
                d_idx = it - burnin
                mu_tau_chains[ch, d_idx] = mu_tau
                sigma_tau_chains[ch, d_idx] = float(np.sqrt(sigma2_tau))
                mu_low_chains[ch, d_idx] = mu_low
                mu_high_chains[ch, d_idx] = mu_high
                p_stay_tipped_chains[ch, d_idx] = p_stay

                tau_unit_sum += tau_i
                tau_unit_sq += tau_i ** 2
                b_low_unit_sum += b_low
                b_high_unit_sum += b_high
                shrink_sum += omega2_high / (omega2_high + sigma2_eps / np.maximum([len(r) for r in unit_rows], 1))

    tot_kept = n_chains * n_draws
    tau_mean_u = tau_unit_sum / tot_kept
    tau_sd_u = np.sqrt(np.maximum(tau_unit_sq / tot_kept - tau_mean_u ** 2, 0.0))

    def _summarize(mat: np.ndarray) -> dict[str, float]:
        flat = mat.ravel()
        return {
            "mean": float(np.mean(flat)),
            "sd": float(np.std(flat, ddof=1)),
            "ci_low_95": float(np.quantile(flat, 0.025)),
            "ci_high_95": float(np.quantile(flat, 0.975)),
            "r_hat": _split_rhat(mat),
            "ess": _ess_simple(flat),
        }

    unit_df = pd.DataFrame(
        {
            "unit_id": units,
            "tau_mean": tau_mean_u,
            "tau_sd": tau_sd_u,
            "beta_low_mean": b_low_unit_sum / tot_kept,
            "beta_high_mean": b_high_unit_sum / tot_kept,
            "shrinkage_weight": shrink_sum / tot_kept,
        }
    )
    prob_tipped_worse = float(np.mean(mu_high_chains.ravel() < mu_low_chains.ravel()))

    return TippingTraceResult(
        {
            "_display_title": "tippingtrace Bayesian Hierarchical Regime-Switching",
            "population_posteriors": {
                "mu_tau": _summarize(mu_tau_chains),
                "sigma_tau": _summarize(sigma_tau_chains),
                "mu_beta_low": _summarize(mu_low_chains),
                "mu_beta_high": _summarize(mu_high_chains),
                "p_stay_tipped": _summarize(p_stay_tipped_chains),
            },
            "prob_tipped_more_severe": prob_tipped_worse,
            "unit_posteriors": unit_df,
            "n_obs": int(n_obs),
            "n_units": int(n_u),
            "n_draws": int(n_draws),
            "n_chains": int(n_chains),
        }
    )
