# Distributional quantile/strata heterogeneity and safe-and-just corridor diagnostics

.tt_irls_rq <- function(X, y, tau, max_iter = 100L, tol = 1e-6) {
  eps <- 1e-6
  beta <- as.numeric(stats::coef(stats::lm.fit(X, y)))
  beta[is.na(beta)] <- 0.0
  for (it in seq_len(max_iter)) {
    resid <- as.numeric(y - X %*% beta)
    abs_r <- pmax(abs(resid), eps)
    w <- ifelse(resid >= 0.0, tau / abs_r, (1.0 - tau) / abs_r)
    Xw <- t(X * w)
    beta_new <- as.numeric(solve(Xw %*% X + 1e-10 * diag(ncol(X)), Xw %*% y))
    if (max(abs(beta_new - beta)) < tol) {
      beta <- beta_new
      break
    }
    beta <- beta_new
  }
  beta
}

#' Estimate quantile & vulnerability strata shock heterogeneity
tt_distributional <- function(df, y_col = "y", shock_col = "compound_index",
                              strata_col = "vuln_tier", quantiles = c(0.1, 0.25, 0.5, 0.75, 0.9),
                              unit_col = "unit_id", time_col = "time_id",
                              n_boot = 39L, seed = 2026L) {
  sub_q <- df[stats::complete.cases(df[, c(y_col, shock_col, unit_col, time_col), drop = FALSE]), , drop = FALSE]
  y_t <- tt_demean_fe(as.numeric(sub_q[[y_col]]), sub_q[[unit_col]], sub_q[[time_col]])
  X_t <- matrix(tt_demean_fe(as.numeric(sub_q[[shock_col]]), sub_q[[unit_col]], sub_q[[time_col]]), ncol = 1L)

  set.seed(seed)
  u_groups <- split(seq_len(nrow(sub_q)), sub_q[[unit_col]])
  n_g <- length(u_groups)
  q_rows <- list()
  for (qi in seq_along(quantiles)) {
    tau <- quantiles[qi]
    b <- .tt_irls_rq(X_t, y_t, tau)
    boot_b <- numeric(n_boot)
    for (bi in seq_len(n_boot)) {
      samp <- sample.int(n_g, size = n_g, replace = TRUE)
      idx_b <- unlist(u_groups[samp], use.names = FALSE)
      boot_b[bi] <- .tt_irls_rq(X_t[idx_b, , drop = FALSE], y_t[idx_b], tau)[1]
    }
    se_val <- if (n_boot > 1L) stats::sd(boot_b) else 0.0
    q_rows[[qi]] <- data.frame(
      quantile = tau,
      estimate = b[1],
      se = se_val,
      ci_low = b[1] - 1.96 * se_val,
      ci_high = b[1] + 1.96 * se_val,
      n_obs = nrow(sub_q),
      stringsAsFactors = FALSE
    )
  }

  # Vulnerability strata interacted FE
  work <- df[stats::complete.cases(df[, c(y_col, shock_col, strata_col, unit_col, time_col), drop = FALSE]), , drop = FALSE]
  tiers <- sort(unique(work[[strata_col]]))
  x_cols <- character(length(tiers))
  for (ti in seq_along(tiers)) {
    cn <- sprintf(".shock_tier_%s", as.character(tiers[ti]))
    work[[cn]] <- as.numeric(work[[strata_col]] == tiers[ti]) * as.numeric(work[[shock_col]])
    x_cols[ti] <- cn
  }
  fit_s <- tt_feols(work, y_col = y_col, x_cols = x_cols, unit_col = unit_col, time_col = time_col)
  s_df <- data.frame(
    stratum = tiers,
    estimate = fit_s$beta,
    se = fit_s$se,
    p_value = fit_s$p_value,
    ci_low = fit_s$ci_low,
    ci_high = fit_s$ci_high,
    stringsAsFactors = FALSE
  )

  list(quantiles = do.call(rbind, q_rows), strata = s_df)
}

#' Safe-and-just corridor exceedance & distance-to-threshold diagnostics
tt_corridor_exceedance <- function(df, outcome_col = "y", lower_bound = 0.0,
                                   upper_bound = NULL, strata_col = "vuln_tier") {
  vals <- as.numeric(df[[outcome_col]])
  below <- vals < lower_bound
  above <- if (!is.null(upper_bound)) vals > upper_bound else rep(FALSE, length(vals))
  exceeded <- as.integer(below | above)
  dist_lo <- vals - lower_bound
  dist_hi <- if (!is.null(upper_bound)) upper_bound - vals else rep(Inf, length(vals))
  margin <- pmin(dist_lo, dist_hi)

  by_strata <- NULL
  if (strata_col %in% names(df)) {
    tiers <- sort(unique(df[[strata_col]]))
    rows <- lapply(tiers, function(tr) {
      m <- df[[strata_col]] == tr
      data.frame(
        stratum = tr,
        n_obs = sum(m),
        exceedance_rate = mean(exceeded[m]),
        mean_margin = mean(margin[m]),
        min_margin = min(margin[m]),
        stringsAsFactors = FALSE
      )
    })
    by_strata <- do.call(rbind, rows)
  }

  list(
    overall_exceedance_rate = mean(exceeded),
    mean_corridor_margin = mean(margin),
    by_strata = by_strata
  )
}
