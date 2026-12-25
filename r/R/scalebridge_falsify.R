# Multi-resolution scalebridge & falsification (lead placebo and permuted-network null)

#' Multi-scale spatial & temporal aggregation sensitivity curve
tt_scalebridge <- function(df, spatial_levels = c("unit_id", "region_id"),
                           temporal_windows = c(1L, 2L, 4L),
                           y_col = "y", shock_col = "compound_index", time_col = "time_id") {
  rows <- list()
  idx <- 1L
  for (sp in spatial_levels) {
    if (!sp %in% names(df)) next
    for (tw in as.integer(temporal_windows)) {
      t_bucket <- (as.integer(df[[time_col]]) %/% tw) * tw
      agg_df <- stats::aggregate(
        df[, c(y_col, shock_col), drop = FALSE],
        by = list(.unit_s = as.character(df[[sp]]), .time_s = t_bucket),
        FUN = mean,
        na.rm = TRUE
      )
      if (length(unique(agg_df$.unit_s)) < 3L || length(unique(agg_df$.time_s)) < 3L) next
      fit <- tt_feols(agg_df, y_col = y_col, x_cols = shock_col, unit_col = ".unit_s", time_col = ".time_s")
      rows[[idx]] <- data.frame(
        spatial_level = sp,
        temporal_window = tw,
        elasticity = fit$beta[1],
        se = fit$se[1],
        p_value = fit$p_value[1],
        n_obs = fit$n_obs,
        stringsAsFactors = FALSE
      )
      idx <- idx + 1L
    }
  }
  curve <- do.call(rbind, rows)
  el_range <- if (nrow(curve) > 0) max(curve$elasticity) - min(curve$elasticity) else 0.0
  list(sensitivity_curve = curve, elasticity_range = el_range)
}

#' Lead / time-shifted placebo balance test
tt_falsify_placebo <- function(df, y_col = "y", shock_col = "compound_index",
                               leads = c(1L, 2L, 3L), unit_col = "unit_id",
                               time_col = "time_id", vcov_type = "cluster_unit") {
  work <- .tt_sort_panel(df, unit_col, time_col)
  rows <- lapply(as.integer(leads), function(k) {
    lcol <- sprintf(".shock_lead_%d", k)
    work[[lcol]] <- .tt_panel_shift(work, shock_col, -k, unit_col, time_col)
    fit <- tt_feols(work, y_col = y_col, x_cols = lcol, unit_col = unit_col, time_col = time_col, vcov_type = vcov_type)
    data.frame(
      lead = k,
      estimate = fit$beta[1],
      se = fit$se[1],
      p_value = fit$p_value[1],
      placebo_passed = fit$p_value[1] > 0.05,
      n_obs = fit$n_obs,
      stringsAsFactors = FALSE
    )
  })
  do.call(rbind, rows)
}

#' Permuted-network null test for spillover estimates
tt_falsify_network_null <- function(df, weights_df, n_perm = 29L, seed = 2026L,
                                    y_col = "y", own_shock_col = "compound_index",
                                    origin_iv_col = "origin_shock",
                                    unit_col = "unit_id", time_col = "time_id") {
  obs <- tt_spillover_iv(df, weights_df, y_col = y_col, own_shock_col = own_shock_col,
                         origin_iv_col = origin_iv_col, include_second_order = FALSE,
                         unit_col = unit_col, time_col = time_col)
  cd <- obs$coef_diagnostics
  obs_beta <- cd$estimate[cd$term == "network_spillover_1"][1]

  set.seed(seed)
  units <- sort(unique(as.character(df[[unit_col]])))
  null_betas <- numeric(n_perm)
  for (i in seq_len(n_perm)) {
    perm_units <- sample(units)
    map <- stats::setNames(perm_units, units)
    w_perm <- weights_df
    w_perm$source_id <- unname(map[as.character(w_perm$source_id)])
    w_perm$target_id <- unname(map[as.character(w_perm$target_id)])
    res_p <- tt_spillover_iv(df, w_perm, y_col = y_col, own_shock_col = own_shock_col,
                             origin_iv_col = origin_iv_col, include_second_order = FALSE,
                             unit_col = unit_col, time_col = time_col)
    cdp <- res_p$coef_diagnostics
    null_betas[i] <- cdp$estimate[cdp$term == "network_spillover_1"][1]
  }
  emp_p <- (1.0 + sum(abs(null_betas) >= abs(obs_beta))) / (n_perm + 1.0)
  z_sc <- (obs_beta - mean(null_betas)) / max(stats::sd(null_betas), 1e-12)
  list(
    observed_spillover = obs_beta,
    null_mean = mean(null_betas),
    null_sd = stats::sd(null_betas),
    empirical_p_value = emp_p,
    z_score = z_sc
  )
}
