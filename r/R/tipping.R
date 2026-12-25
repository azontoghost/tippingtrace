# State-dependent Local Projections, threshold panels, hysteresis, and fragility coupling

.tt_logistic <- function(z, threshold, gamma) {
  arg <- pmin(pmax(-gamma * (z - threshold), -50.0), 50.0)
  1.0 / (1.0 + exp(arg))
}

.tt_sort_panel <- function(df, unit_col, time_col) {
  ord <- order(as.character(df[[unit_col]]), as.numeric(df[[time_col]]))
  df[ord, , drop = FALSE]
}

.tt_panel_shift <- function(df, col, k, unit_col, time_col) {
  # Assumes df sorted by unit_col, time_col; k > 0 is lag, k < 0 is lead
  u <- as.character(df[[unit_col]])
  vals <- as.numeric(df[[col]])
  n <- length(vals)
  out <- rep(NA_real_, n)
  if (k == 0L) return(vals)
  if (k > 0L) {
    if (n <= k) return(out)
    idx_tgt <- (k + 1L):n
    idx_src <- seq_len(n - k)
    same <- u[idx_tgt] == u[idx_src]
    out[idx_tgt[same]] <- vals[idx_src[same]]
  } else {
    lead <- -k
    if (n <= lead) return(out)
    idx_tgt <- seq_len(n - lead)
    idx_src <- (lead + 1L):n
    same <- u[idx_tgt] == u[idx_src]
    out[idx_tgt[same]] <- vals[idx_src[same]]
  }
  out
}

#' Simultaneous sup-t wild cluster bootstrap critical value across LP horizons
.tt_uniform_crit <- function(work, horizons, x_cols, unit_col, time_col, vcov_type = "cluster_unit",
                             W_sym = NULL, unit_ids_order = NULL, hac_lags = 2L,
                             spatial_rho = 0.35, n_boot = 99L, seed = 2026L, alpha = 0.05) {
  all_units <- sort(unique(as.character(work[[unit_col]])))
  uid_map <- stats::setNames(seq_along(all_units), all_units)
  h_fits <- list()
  idx <- 1L
  for (h in as.integer(horizons)) {
    lead_col <- sprintf(".y_lead_%d", h)
    needed <- c(lead_col, x_cols, unit_col, time_col)
    sub <- work[stats::complete.cases(work[, needed, drop = FALSE]), needed, drop = FALSE]
    if (nrow(sub) <= length(x_cols) + 2L) next
    u_vec <- sub[[unit_col]]
    t_vec <- sub[[time_col]]
    y_t <- tt_demean_fe(as.numeric(sub[[lead_col]]), u_vec, t_vec)
    X_t <- tt_demean_fe(as.matrix(sub[, x_cols, drop = FALSE]), u_vec, t_vec)
    bread <- solve(crossprod(X_t))
    beta <- as.numeric(bread %*% crossprod(X_t, y_t))
    resid <- as.numeric(y_t - X_t %*% beta)
    vc <- switch(
      vcov_type,
      cluster_unit = tt_vcov_cr1(X_t, resid, u_vec, t_vec, bread = bread),
      cluster_twoway = tt_vcov_twoway(X_t, resid, u_vec, t_vec, bread = bread),
      spatial_hac = tt_vcov_spatial_hac(X_t, resid, u_vec, t_vec, bread = bread,
                                        W_sym = W_sym, unit_ids_order = unit_ids_order,
                                        hac_lags = hac_lags, spatial_rho = spatial_rho)
    )
    se <- sqrt(pmax(diag(vc$vcov), 1e-15))
    psi <- (X_t * resid) %*% bread
    u_idx <- unname(uid_map[as.character(u_vec)])
    h_fits[[idx]] <- list(psi = psi[, 1:2, drop = FALSE], se = se[1:2], u_idx = u_idx)
    idx <- idx + 1L
  }
  if (length(h_fits) == 0L) return(1.96)
  set.seed(seed)
  sup_t <- numeric(n_boot)
  n_u <- length(all_units)
  for (b in seq_len(n_boot)) {
    signs <- sample(c(-1.0, 1.0), size = n_u, replace = TRUE)
    max_t <- 0.0
    for (hf in h_fits) {
      w <- signs[hf$u_idx]
      bdiff <- colSums(hf$psi * w)
      max_t <- max(max_t, max(abs(bdiff) / hf$se))
    }
    sup_t[b] <- max_t
  }
  as.numeric(stats::quantile(sup_t, probs = 1.0 - alpha))
}

#' Estimate sharp or smooth logistic state-dependent Local Projections
tt_lp_state <- function(df, y_col = "y", shock_col = "compound_index", state_col = "state_var",
                        threshold = 0.65, horizons = 0:4, smooth = FALSE, gamma = 12.0,
                        controls = NULL, unit_col = "unit_id", time_col = "time_id",
                        vcov_type = "cluster_unit", W_sym = NULL, unit_ids_order = NULL,
                        hac_lags = 2L, spatial_rho = 0.35,
                        uniform_bands = FALSE, n_boot = 99L, seed = 2026L, run_id = "") {
  work <- .tt_sort_panel(df, unit_col, time_col)
  if (!nzchar(run_id) && "run_id" %in% names(work) && nrow(work) > 0) {
    run_id <- as.character(work$run_id[1])
  }

  work$.state_lag <- .tt_panel_shift(work, state_col, 1L, unit_col, time_col)
  if (isTRUE(smooth)) {
    work$.regime_w <- .tt_logistic(work$.state_lag, threshold, gamma)
    est_name <- "lp_smooth"
  } else {
    work$.regime_w <- ifelse(is.na(work$.state_lag), NA_real_, as.numeric(work$.state_lag >= threshold))
    est_name <- "lp_sharp"
  }

  work$.shock_low <- (1.0 - work$.regime_w) * as.numeric(work[[shock_col]])
  work$.shock_high <- work$.regime_w * as.numeric(work[[shock_col]])
  work$.y_lag1 <- .tt_panel_shift(work, y_col, 1L, unit_col, time_col)
  ctrl_cols <- c(controls, ".y_lag1")

  irf_list <- list()
  coef_list <- list()
  idx <- 1L
  for (h in as.integer(horizons)) {
    lead_col <- sprintf(".y_lead_%d", h)
    work[[lead_col]] <- .tt_panel_shift(work, y_col, -h, unit_col, time_col)
    x_cols <- c(".shock_low", ".shock_high", ctrl_cols)
    fit <- tt_feols(work, y_col = lead_col, x_cols = x_cols, unit_col = unit_col, time_col = time_col,
                    vcov_type = vcov_type, W_sym = W_sym, unit_ids_order = unit_ids_order,
                    hac_lags = hac_lags, spatial_rho = spatial_rho)
    for (j in 1:2) {
      reg_lbl <- if (j == 1L) "low_regime" else "high_regime"
      irf_list[[idx]] <- data.frame(
        horizon = h,
        regime = reg_lbl,
        estimate = fit$beta[j],
        se = fit$se[j],
        ci_low = fit$ci_low[j],
        ci_high = fit$ci_high[j],
        p_value = fit$p_value[j],
        n_obs = fit$n_obs,
        estimator = est_name,
        language = "r",
        run_id = run_id,
        stringsAsFactors = FALSE
      )
      coef_list[[idx]] <- data.frame(
        model = sprintf("%s_h%d", est_name, h),
        term = reg_lbl,
        estimate = fit$beta[j],
        se = fit$se[j],
        t_stat = fit$t_stat[j],
        p_value = fit$p_value[j],
        n_obs = fit$n_obs,
        vcov_type = vcov_type,
        first_stage_f = NA_real_,
        weak_iv_flag = 0L,
        spatial_confound_flag = 0L,
        collider_risk_flag = 0L,
        conservation_residual = 0.0,
        language = "r",
        run_id = run_id,
        stringsAsFactors = FALSE
      )
      idx <- idx + 1L
    }
  }
  irf_df <- do.call(rbind, irf_list)
  if (isTRUE(uniform_bands) && nrow(irf_df) > 0L) {
    c_unif <- .tt_uniform_crit(work, horizons, c(".shock_low", ".shock_high", ctrl_cols),
                               unit_col, time_col, vcov_type = vcov_type, W_sym = W_sym,
                               unit_ids_order = unit_ids_order, hac_lags = hac_lags,
                               spatial_rho = spatial_rho, n_boot = n_boot, seed = seed)
    irf_df$ci_low_unif <- irf_df$estimate - c_unif * irf_df$se
    irf_df$ci_high_unif <- irf_df$estimate + c_unif * irf_df$se
    irf_df$sup_t_crit <- c_unif
  }
  res <- list(irf_regimes = irf_df, coef_diagnostics = do.call(rbind, coef_list))
  class(res) <- c("tt_lp", "list")
  res
}

#' Grid-search threshold panel estimation
tt_threshold <- function(df, y_col = "y", shock_col = "compound_index", state_col = "state_var",
                         n_grid = 25L, trim = 0.15, smooth = FALSE, gamma = 12.0,
                         unit_col = "unit_id", time_col = "time_id", vcov_type = "cluster_unit") {
  work <- .tt_sort_panel(df, unit_col, time_col)
  work$.state_lag <- .tt_panel_shift(work, state_col, 1L, unit_col, time_col)
  keep <- stats::complete.cases(work[, c(y_col, shock_col, ".state_lag"), drop = FALSE])
  work <- work[keep, , drop = FALSE]

  s_vals <- as.numeric(work$.state_lag)
  grid <- unique(round(stats::quantile(s_vals, probs = seq(trim, 1.0 - trim, length.out = n_grid)), 8))
  lin_fit <- tt_feols(work, y_col = y_col, x_cols = shock_col, unit_col = unit_col, time_col = time_col, vcov_type = vcov_type)

  best_ssr <- Inf
  best_tau <- grid[1]
  best_fit <- NULL
  for (tau in grid) {
    w <- if (isTRUE(smooth)) .tt_logistic(s_vals, tau, gamma) else as.numeric(s_vals >= tau)
    if (mean(w) < 0.05 || mean(w) > 0.95) next
    work$.s_low <- (1.0 - w) * as.numeric(work[[shock_col]])
    work$.s_high <- w * as.numeric(work[[shock_col]])
    fit <- tt_feols(work, y_col = y_col, x_cols = c(".s_low", ".s_high"), unit_col = unit_col, time_col = time_col, vcov_type = vcov_type)
    if (fit$ssr < best_ssr) {
      best_ssr <- fit$ssr
      best_tau <- as.numeric(tau)
      best_fit <- fit
    }
  }
  if (is.null(best_fit)) stop("No valid threshold candidate satisfied support constraints.")
  sup_f <- (lin_fit$ssr - best_ssr) / max(best_ssr / max(best_fit$n_obs - 2L, 1L), 1e-12)
  list(
    tau_hat = best_tau,
    beta_low = best_fit$beta[1],
    se_low = best_fit$se[1],
    beta_high = best_fit$beta[2],
    se_high = best_fit$se[2],
    ssr_linear = lin_fit$ssr,
    ssr_threshold = best_ssr,
    sup_f = sup_f,
    n_obs = best_fit$n_obs
  )
}

#' Hysteresis asymmetry and post-crossing scarring test
tt_hysteresis <- function(df, y_col = "y", shock_col = "compound_index", state_col = "state_var",
                          threshold = 0.65, unit_col = "unit_id", time_col = "time_id",
                          vcov_type = "cluster_unit") {
  work <- .tt_sort_panel(df, unit_col, time_col)
  s_lag <- .tt_panel_shift(work, shock_col, 1L, unit_col, time_col)
  d_shock <- as.numeric(work[[shock_col]]) - s_lag
  work$.shock_pos <- pmax(d_shock, 0.0)
  work$.shock_neg <- pmax(-d_shock, 0.0)

  state_lag <- .tt_panel_shift(work, state_col, 1L, unit_col, time_col)
  ind <- ifelse(is.na(state_lag), 0.0, as.numeric(state_lag >= threshold))
  work$.crossed <- stats::ave(ind, work[[unit_col]], FUN = cummax)

  fit <- tt_feols(work, y_col = y_col, x_cols = c(".shock_pos", ".shock_neg", ".crossed"),
                  unit_col = unit_col, time_col = time_col, vcov_type = vcov_type)
  R <- c(1.0, 1.0, 0.0)
  diff_val <- sum(R * fit$beta)
  var_diff <- as.numeric(crossprod(R, fit$vcov %*% R))
  wald_t <- diff_val / sqrt(max(var_diff, 1e-15))
  asym_p <- 2.0 * stats::pt(abs(wald_t), df = fit$df_t, lower.tail = FALSE)
  list(
    beta_pos = fit$beta[1],
    se_pos = fit$se[1],
    beta_neg = fit$beta[2],
    se_neg = fit$se[2],
    beta_post_crossing = fit$beta[3],
    se_post_crossing = fit$se[3],
    p_post_crossing = fit$p_value[3],
    asymmetry_diff = diff_val,
    asymmetry_p_value = asym_p,
    n_obs = fit$n_obs
  )
}

#' Pre-shock EWS fragility x shock interaction
tt_fragility_interaction <- function(df, y_col = "y", shock_col = "compound_index",
                                     fragility_col = "fragility_index",
                                     unit_col = "unit_id", time_col = "time_id",
                                     vcov_type = "cluster_unit") {
  work <- .tt_sort_panel(df, unit_col, time_col)
  work$.frag_lag <- .tt_panel_shift(work, fragility_col, 1L, unit_col, time_col)
  work$.shock_x_frag <- as.numeric(work[[shock_col]]) * work$.frag_lag
  fit <- tt_feols(work, y_col = y_col, x_cols = c(shock_col, ".frag_lag", ".shock_x_frag"),
                  unit_col = unit_col, time_col = time_col, vcov_type = vcov_type)
  list(
    terms = c("shock", "fragility_lag", "shock_x_fragility"),
    beta = fit$beta,
    se = fit$se,
    t_stat = fit$t_stat,
    p_value = fit$p_value,
    n_obs = fit$n_obs
  )
}

#' Cohort-specific staggered crossing event study avoiding forbidden comparisons
tt_staggered_hysteresis <- function(df, y_col = "y", state_col = "state_var",
                                    threshold = 0.65, event_window = c(-2L, 4L),
                                    unit_col = "unit_id", time_col = "time_id") {
  work <- .tt_sort_panel(df, unit_col, time_col)
  u_char <- as.character(work[[unit_col]])
  t_num <- as.numeric(work[[time_col]])
  s_num <- as.numeric(work[[state_col]])
  y_num <- as.numeric(work[[y_col]])

  units <- unique(u_char)
  first_cross <- stats::setNames(rep(Inf, length(units)), units)
  for (u in units) {
    m <- which(u_char == u & s_num >= threshold)
    if (length(m) > 0L) first_cross[[u]] <- min(t_num[m])
  }
  cohort_vec <- unname(first_cross[u_char])
  cohorts <- sort(unique(first_cross[is.finite(first_cross)]))
  e_seq <- seq.int(as.integer(event_window[1]), as.integer(event_window[2]))

  c_rows <- list()
  idx <- 1L
  for (g in cohorts) {
    base_t <- g - 1
    for (et in e_seq) {
      if (et == -1L) next
      tgt_t <- g + et
      ok_u <- unique(u_char[t_num == tgt_t & (cohort_vec == g | cohort_vec > max(tgt_t, g))])
      if (length(ok_u) < 4L) next
      sub_t <- work[u_char %in% ok_u & t_num == tgt_t, c(unit_col, y_col), drop = FALSE]
      sub_b <- work[u_char %in% ok_u & t_num == base_t, c(unit_col, y_col), drop = FALSE]
      names(sub_t)[2] <- ".yt"
      names(sub_b)[2] <- ".yb"
      mrg <- merge(sub_t, sub_b, by = unit_col)
      if (nrow(mrg) < 4L) next
      dy <- as.numeric(mrg$.yt) - as.numeric(mrg$.yb)
      mc <- unname(first_cross[as.character(mrg[[unit_col]])])
      tr <- dy[mc == g]
      co <- dy[mc > max(tgt_t, g)]
      if (length(tr) < 1L || length(co) < 2L) next
      att_ge <- mean(tr) - mean(co)
      se_ge <- if (length(tr) > 1L) sqrt(stats::var(tr) / length(tr) + stats::var(co) / length(co)) else stats::sd(co) / sqrt(length(co))
      c_rows[[idx]] <- data.frame(
        cohort = g, event_time = et, att = att_ge, se = se_ge,
        n_treated = length(tr), n_control = length(co), stringsAsFactors = FALSE
      )
      idx <- idx + 1L
    }
  }
  cohort_df <- if (length(c_rows) > 0L) do.call(rbind, c_rows) else data.frame()
  agg_rows <- list()
  ai <- 1L
  for (et in e_seq) {
    if (et == -1L) {
      agg_rows[[ai]] <- data.frame(event_time = -1L, att = 0.0, se = 0.0, n_cohorts = length(cohorts))
      ai <- ai + 1L
      next
    }
    sub_e <- if (nrow(cohort_df) > 0L) cohort_df[cohort_df$event_time == et, , drop = FALSE] else data.frame()
    if (nrow(sub_e) == 0L) next
    w <- sub_e$n_treated / sum(sub_e$n_treated)
    agg_rows[[ai]] <- data.frame(
      event_time = et,
      att = sum(w * sub_e$att),
      se = sqrt(sum((w^2) * (sub_e$se^2))),
      n_cohorts = nrow(sub_e)
    )
    ai <- ai + 1L
  }
  es_df <- do.call(rbind, agg_rows)
  post <- es_df$att[es_df$event_time >= 0L]
  list(
    event_study = es_df,
    cohort_atts = cohort_df,
    n_cohorts = length(cohorts),
    mean_post_att = if (length(post) > 0L) mean(post) else 0.0
  )
}

#' Ordered two-threshold cascading panel estimator (stable < tau1 <= fragile < tau2 <= collapsed)
tt_estimate_multithreshold_panel <- function(df, outcome_col = "y", shock_col = "compound_index",
                                             state_col = "state_var", unit_col = "unit_id",
                                             time_col = "time_id", n_grid = 25L, trim = 0.15,
                                             vcov = "cluster_unit") {
  work <- .tt_sort_panel(df, unit_col, time_col)
  work$.state_lag <- .tt_panel_shift(work, state_col, 1L, unit_col, time_col)
  keep <- stats::complete.cases(work[, c(outcome_col, shock_col, ".state_lag"), drop = FALSE])
  work <- work[keep, , drop = FALSE]

  s_vals <- as.numeric(work$.state_lag)
  shk <- as.numeric(work[[shock_col]])
  grid <- unique(round(stats::quantile(s_vals, probs = seq(trim, 1.0 - trim, length.out = n_grid)), 8))

  best_single_ssr <- Inf
  tau_a <- as.numeric(grid[1])
  for (tau in grid) {
    w <- as.numeric(s_vals >= tau)
    if (mean(w) < 0.08 || mean(w) > 0.92) next
    work$.s0 <- (1.0 - w) * shk
    work$.s1 <- w * shk
    fit <- tt_feols(work, y_col = outcome_col, x_cols = c(".s0", ".s1"), unit_col = unit_col, time_col = time_col, vcov_type = vcov)
    if (fit$ssr < best_single_ssr) {
      best_single_ssr <- fit$ssr
      tau_a <- as.numeric(tau)
    }
  }

  eval_pair <- function(t1, t2) {
    if (t1 >= t2) return(list(ssr = Inf, fit = NULL))
    i_st <- as.numeric(s_vals < t1)
    i_fr <- as.numeric(s_vals >= t1 & s_vals < t2)
    i_co <- as.numeric(s_vals >= t2)
    if (min(mean(i_st), mean(i_fr), mean(i_co)) < 0.05) return(list(ssr = Inf, fit = NULL))
    work$.r_stable <- i_st * shk
    work$.r_fragile <- i_fr * shk
    work$.r_collapsed <- i_co * shk
    fit <- tt_feols(work, y_col = outcome_col, x_cols = c(".r_stable", ".r_fragile", ".r_collapsed"),
                    unit_col = unit_col, time_col = time_col, vcov_type = vcov)
    list(ssr = fit$ssr, fit = fit)
  }

  best_double_ssr <- Inf
  best_pair <- c(tau_a, tau_a)
  best_fit <- NULL
  for (cand in grid) {
    cval <- as.numeric(cand)
    ev <- eval_pair(min(tau_a, cval), max(tau_a, cval))
    if (!is.null(ev$fit) && ev$ssr < best_double_ssr) {
      best_double_ssr <- ev$ssr
      best_pair <- c(min(tau_a, cval), max(tau_a, cval))
      best_fit <- ev$fit
    }
  }
  anchor_hi <- best_pair[2]
  for (cand in grid) {
    cval <- as.numeric(cand)
    if (cval >= anchor_hi) next
    ev <- eval_pair(cval, anchor_hi)
    if (!is.null(ev$fit) && ev$ssr < best_double_ssr) {
      best_double_ssr <- ev$ssr
      best_pair <- c(cval, anchor_hi)
      best_fit <- ev$fit
    }
  }
  if (is.null(best_fit)) stop("No valid ordered threshold pair satisfied regime support.")
  f_double <- (best_single_ssr - best_double_ssr) / max(best_double_ssr / max(best_fit$n_obs - 3L, 1L), 1e-12)
  list(
    tau1_hat = best_pair[1],
    tau2_hat = best_pair[2],
    regime_betas = list(stable = best_fit$beta[1], fragile = best_fit$beta[2], collapsed = best_fit$beta[3]),
    se = list(stable = best_fit$se[1], fragile = best_fit$se[2], collapsed = best_fit$se[3]),
    p_value = list(stable = best_fit$p_value[1], fragile = best_fit$p_value[2], collapsed = best_fit$p_value[3]),
    rss_single = best_single_ssr,
    rss_double = best_double_ssr,
    f_stat_double_vs_single = f_double,
    n_obs = best_fit$n_obs
  )
}

#' Bai (2009) iterative SVD Interactive Fixed Effects estimator
tt_estimate_interactive_fe <- function(df, outcome_col = "y", x_cols = c("compound_index"),
                                       unit_col = "unit_id", time_col = "time_id",
                                       n_factors = 2L, max_iter = 200L, tol = 1e-6,
                                       vcov = "cluster_unit") {
  keep <- stats::complete.cases(df[, c(unit_col, time_col, outcome_col, x_cols), drop = FALSE])
  sub <- df[keep, , drop = FALSE]
  units <- sort(unique(as.character(sub[[unit_col]])))
  times <- sort(unique(sub[[time_col]]))
  u_idx <- match(as.character(sub[[unit_col]]), units)
  t_idx <- match(sub[[time_col]], times)
  n_u <- length(units)
  n_t <- length(times)
  r <- max(1L, min(as.integer(n_factors), min(n_u, n_t) - 1L))

  y_dm <- tt_demean_fe(as.numeric(sub[[outcome_col]]), u_idx, t_idx)
  X_dm <- tt_demean_fe(as.matrix(sub[, x_cols, drop = FALSE]), u_idx, t_idx)
  beta <- as.numeric(solve(crossprod(X_dm), crossprod(X_dm, y_dm)))
  factor_mat <- matrix(0.0, nrow = n_u, ncol = n_t)
  s_vals <- numeric(r)
  total_var <- 1.0
  converged <- FALSE
  iters <- 0L

  for (it in seq_len(max_iter)) {
    iters <- it
    resid <- as.numeric(y_dm - X_dm %*% beta)
    E <- matrix(0.0, nrow = n_u, ncol = n_t)
    E[cbind(u_idx, t_idx)] <- resid
    sv <- svd(E, nu = r, nv = r)
    s_vals <- sv$d[seq_len(r)]
    total_var <- max(sum(sv$d^2), 1e-12)
    factor_mat <- (sv$u %*% diag(s_vals, nrow = r, ncol = r)) %*% t(sv$v)
    f_obs <- factor_mat[cbind(u_idx, t_idx)]
    y_adj <- tt_demean_fe(y_dm - f_obs, u_idx, t_idx)
    beta_new <- as.numeric(solve(crossprod(X_dm), crossprod(X_dm, y_adj)))
    if (max(abs(beta_new - beta)) < tol) {
      beta <- beta_new
      converged <- TRUE
      break
    }
    beta <- beta_new
  }

  f_obs <- factor_mat[cbind(u_idx, t_idx)]
  y_final <- tt_demean_fe(y_dm - f_obs, u_idx, t_idx)
  resid_final <- as.numeric(y_final - X_dm %*% beta)
  bread <- solve(crossprod(X_dm))
  vc <- if (vcov == "cluster_twoway") {
    tt_vcov_twoway(X_dm, resid_final, u_idx, t_idx, bread = bread)
  } else {
    tt_vcov_cr1(X_dm, resid_final, u_idx, t_idx, bread = bread)
  }
  se <- sqrt(pmax(diag(vc$vcov), 0.0))
  t_stat <- ifelse(se > 1e-15, beta / se, 0.0)
  p_val <- 2.0 * stats::pt(abs(t_stat), df = vc$df_t, lower.tail = FALSE)
  list(
    terms = x_cols,
    beta = beta,
    se = se,
    t_stat = t_stat,
    p_value = p_val,
    singular_values = s_vals,
    variance_explained_ratio = sum(s_vals^2) / total_var,
    n_factors = r,
    iterations = iters,
    converged = converged,
    n_obs = nrow(sub)
  )
}
