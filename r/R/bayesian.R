#' Bayesian Hierarchical Regime-Switching Priors (zero-dependency base R)
#'
#' Partially pools unit-specific tipping thresholds and regime slopes across units
#' via Metropolis-within-Gibbs sampling with Dirichlet transition posteriors.
tt_bayesian_hierarchical_tipping <- function(df, outcome_col = "y", shock_col = "compound_index",
                                             state_col = "state_var", unit_col = "unit_id",
                                             time_col = "time_id", n_draws = 500L, burnin = 150L,
                                             n_chains = 2L, prior_tau_mean = 0.60,
                                             prior_tau_sd = 0.15, prior_beta_sd = 2.0,
                                             dirichlet_alpha = 2.0, seed = 2026L) {
  work <- .tt_sort_panel(df, unit_col, time_col)
  work$.state_lag <- .tt_panel_shift(work, state_col, 1L, unit_col, time_col)
  keep <- stats::complete.cases(work[, c(outcome_col, shock_col, ".state_lag"), drop = FALSE])
  work <- work[keep, , drop = FALSE]

  units <- sort(unique(as.character(work[[unit_col]])))
  u_idx <- match(as.character(work[[unit_col]]), units)
  t_idx <- match(work[[time_col]], sort(unique(work[[time_col]])))
  n_u <- length(units)
  n_obs <- nrow(work)

  y_dm <- tt_demean_fe(as.numeric(work[[outcome_col]]), u_idx, t_idx)
  s_dm <- tt_demean_fe(as.numeric(work[[shock_col]]), u_idx, t_idx)
  z_lag <- as.numeric(work$.state_lag)

  tau_lo <- as.numeric(stats::quantile(z_lag, 0.10))
  tau_hi <- as.numeric(stats::quantile(z_lag, 0.90))
  unit_rows <- lapply(seq_len(n_u), function(i) which(u_idx == i))

  mu_tau_ch <- matrix(0.0, nrow = n_chains, ncol = n_draws)
  mu_low_ch <- matrix(0.0, nrow = n_chains, ncol = n_draws)
  mu_high_ch <- matrix(0.0, nrow = n_chains, ncol = n_draws)
  p_stay_ch <- matrix(0.0, nrow = n_chains, ncol = n_draws)

  tau_sum <- numeric(n_u)
  b_low_sum <- numeric(n_u)
  b_high_sum <- numeric(n_u)

  total_iters <- as.integer(n_draws) + as.integer(burnin)
  for (ch in seq_len(n_chains)) {
    set.seed(as.integer(seed) + ch * 101L)
    tau_i <- rep(min(max(prior_tau_mean + stats::rnorm(1L, 0.0, 0.03), tau_lo), tau_hi), n_u)
    mu_tau <- min(max(prior_tau_mean, tau_lo), tau_hi)
    sigma2_tau <- prior_tau_sd^2
    b_low <- rep(-0.15, n_u)
    b_high <- rep(-0.35, n_u)
    mu_low <- -0.15
    mu_high <- -0.35
    omega2_low <- 0.05
    omega2_high <- 0.05
    sigma2_eps <- stats::var(y_dm) * 0.5 + 1e-4

    for (it in seq_len(total_iters)) {
      for (i in seq_len(n_u)) {
        idx <- unit_rows[[i]]
        if (length(idx) == 0L) next
        yi <- y_dm[idx]; si <- s_dm[idx]
        ind_i <- as.numeric(z_lag[idx] >= tau_i[i])
        x0 <- (1.0 - ind_i) * si; x1 <- ind_i * si

        prec_0 <- sum(x0^2) / sigma2_eps + 1.0 / omega2_low
        mean_0 <- (sum(x0 * (yi - b_high[i] * x1)) / sigma2_eps + mu_low / omega2_low) / prec_0
        b_low[i] <- mean_0 + stats::rnorm(1L, 0.0, sqrt(1.0 / prec_0))

        prec_1 <- sum(x1^2) / sigma2_eps + 1.0 / omega2_high
        mean_1 <- (sum(x1 * (yi - b_low[i] * x0)) / sigma2_eps + mu_high / omega2_high) / prec_1
        b_high[i] <- mean_1 + stats::rnorm(1L, 0.0, sqrt(1.0 / prec_1))

        prop <- tau_i[i] + stats::rnorm(1L, 0.0, 0.04)
        if (prop >= tau_lo && prop <= tau_hi) {
          ind_p <- as.numeric(z_lag[idx] >= prop)
          pred_c <- ((1.0 - ind_i) * b_low[i] + ind_i * b_high[i]) * si
          pred_p <- ((1.0 - ind_p) * b_low[i] + ind_p * b_high[i]) * si
          ll_c <- -0.5 * sum((yi - pred_c)^2) / sigma2_eps - 0.5 * ((tau_i[i] - mu_tau)^2) / sigma2_tau
          ll_p <- -0.5 * sum((yi - pred_p)^2) / sigma2_eps - 0.5 * ((prop - mu_tau)^2) / sigma2_tau
          if (log(max(stats::runif(1L), 1e-15)) < (ll_p - ll_c)) tau_i[i] <- prop
        }
      }

      prec_ml <- n_u / omega2_low + 1.0 / (prior_beta_sd^2)
      mu_low <- (sum(b_low) / omega2_low) / prec_ml + stats::rnorm(1L, 0.0, sqrt(1.0 / prec_ml))
      prec_mh <- n_u / omega2_high + 1.0 / (prior_beta_sd^2)
      mu_high <- (sum(b_high) / omega2_high) / prec_mh + stats::rnorm(1L, 0.0, sqrt(1.0 / prec_mh))

      omega2_low <- 1.0 / stats::rgamma(1L, shape = 2.0 + 0.5 * n_u, rate = 0.05 + 0.5 * sum((b_low - mu_low)^2))
      omega2_high <- 1.0 / stats::rgamma(1L, shape = 2.0 + 0.5 * n_u, rate = 0.05 + 0.5 * sum((b_high - mu_high)^2))

      prec_mt <- n_u / sigma2_tau + 1.0 / (prior_tau_sd^2)
      m_mt <- (sum(tau_i) / sigma2_tau + prior_tau_mean / (prior_tau_sd^2)) / prec_mt
      mu_tau <- min(max(m_mt + stats::rnorm(1L, 0.0, sqrt(1.0 / prec_mt)), tau_lo), tau_hi)
      sigma2_tau <- 1.0 / stats::rgamma(1L, shape = 2.0 + 0.5 * n_u, rate = 0.01 + 0.5 * sum((tau_i - mu_tau)^2))

      ind_all <- as.numeric(z_lag >= tau_i[u_idx])
      pred_all <- ((1.0 - ind_all) * b_low[u_idx] + ind_all * b_high[u_idx]) * s_dm
      ssr <- sum((y_dm - pred_all)^2)
      sigma2_eps <- 1.0 / stats::rgamma(1L, shape = 2.0 + 0.5 * n_obs, rate = 0.01 + 0.5 * ssr)

      n10 <- 0L; n11 <- 0L
      for (i in seq_len(n_u)) {
        idx <- unit_rows[[i]]
        if (length(idx) < 2L) next
        reg <- as.integer(z_lag[idx] >= tau_i[i])
        for (k in 2:length(reg)) {
          if (reg[k - 1L] == 1L) {
            if (reg[k] == 1L) n11 <- n11 + 1L else n10 <- n10 + 1L
          }
        }
      }
      g0 <- stats::rgamma(1L, shape = dirichlet_alpha + n10, rate = 1.0)
      g1 <- stats::rgamma(1L, shape = dirichlet_alpha + n11, rate = 1.0)
      p_stay <- g1 / (g0 + g1)

      if (it > burnin) {
        d_i <- it - burnin
        mu_tau_ch[ch, d_i] <- mu_tau
        mu_low_ch[ch, d_i] <- mu_low
        mu_high_ch[ch, d_i] <- mu_high
        p_stay_ch[ch, d_i] <- p_stay
        tau_sum <- tau_sum + tau_i
        b_low_sum <- b_low_sum + b_low
        b_high_sum <- b_high_sum + b_high
      }
    }
  }

  tot <- n_chains * n_draws
  summ <- function(mat) {
    v <- as.numeric(mat)
    list(
      mean = mean(v),
      sd = stats::sd(v),
      ci_low_95 = as.numeric(stats::quantile(v, 0.025)),
      ci_high_95 = as.numeric(stats::quantile(v, 0.975))
    )
  }

  list(
    population_posteriors = list(
      mu_tau = summ(mu_tau_ch),
      mu_beta_low = summ(mu_low_ch),
      mu_beta_high = summ(mu_high_ch),
      p_stay_tipped = summ(p_stay_ch)
    ),
    prob_tipped_more_severe = mean(as.numeric(mu_high_ch) < as.numeric(mu_low_ch)),
    unit_posteriors = data.frame(
      unit_id = units,
      tau_mean = tau_sum / tot,
      beta_low_mean = b_low_sum / tot,
      beta_high_mean = b_high_sum / tot,
      stringsAsFactors = FALSE
    ),
    n_obs = n_obs,
    n_units = n_u
  )
}
