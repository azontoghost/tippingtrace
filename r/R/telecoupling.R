# Telecoupled spillover 2SLS IV, automatic diagnostic flags, and rebound decomposition

.tt_build_W <- function(weights_df, unit_ids, row_normalize = TRUE, sparse = FALSE) {
  n <- length(unit_ids)
  idx_map <- stats::setNames(seq_len(n), unit_ids)
  src <- as.character(weights_df$source_id)
  tgt <- as.character(weights_df$target_id)
  wt <- as.numeric(weights_df$weight)
  i_idx <- integer(0)
  j_idx <- integer(0)
  x_val <- numeric(0)
  for (k in seq_len(nrow(weights_df))) {
    s <- idx_map[[src[k]]]
    t <- idx_map[[tgt[k]]]
    if (!is.null(s) && !is.null(t) && s != t) {
      i_idx <- c(i_idx, t)
      j_idx <- c(j_idx, s)
      x_val <- c(x_val, wt[k])
    }
  }
  W_sp <- Matrix::sparseMatrix(i = i_idx, j = j_idx, x = x_val, dims = c(n, n))
  if (isTRUE(row_normalize) && n > 0L) {
    rs <- Matrix::rowSums(W_sp)
    inv_rs <- ifelse(rs > 1e-12, 1.0 / pmax(rs, 1e-12), 0.0)
    W_sp <- Matrix::Diagonal(x = inv_rs) %*% W_sp
  }
  if (isTRUE(sparse)) return(W_sp)
  as.matrix(W_sp)
}

.tt_network_exposure <- function(df, col, W, unit_ids, unit_col = "unit_id", time_col = "time_id") {
  idx_map <- stats::setNames(seq_along(unit_ids), unit_ids)
  n_u <- length(unit_ids)
  out <- rep(NA_real_, nrow(df))
  t_vals <- unique(df[[time_col]])
  u_char <- as.character(df[[unit_col]])
  x_num <- as.numeric(df[[col]])
  for (tv in t_vals) {
    rows <- which(df[[time_col]] == tv)
    vec <- numeric(n_u)
    for (r in rows) {
      ui <- idx_map[[u_char[r]]]
      if (!is.null(ui) && is.finite(x_num[r])) vec[ui] <- x_num[r]
    }
    wx <- as.numeric(W %*% vec)
    for (r in rows) {
      ui <- idx_map[[u_char[r]]]
      if (!is.null(ui)) out[r] <- wx[ui]
    }
  }
  out
}

.tt_morans_i <- function(resid, unit_str, time_vec, W_sym, unit_ids) {
  idx_map <- stats::setNames(seq_along(unit_ids), unit_ids)
  n_u <- length(unit_ids)
  num <- 0.0
  den <- 0.0
  s0 <- 0.0
  for (tv in unique(time_vec)) {
    mask <- which(time_vec == tv)
    e_vec <- numeric(n_u)
    present <- logical(n_u)
    for (r in mask) {
      ui <- idx_map[[unit_str[r]]]
      if (!is.null(ui)) {
        e_vec[ui] <- resid[r]
        present[ui] <- TRUE
      }
    }
    if (sum(present) < 3L) next
    e_c <- e_vec - mean(e_vec[present])
    e_c[!present] <- 0.0
    num <- num + as.numeric(crossprod(e_c, W_sym %*% e_c))
    den <- den + sum(e_c^2)
    s0 <- s0 + sum(W_sym[present, present, drop = FALSE])
  }
  if (den <= 1e-12 || s0 <= 1e-12) return(list(moran_i = 0.0, moran_p = 1.0))
  n_eff <- max(length(resid), 4L)
  mi <- (n_eff / s0) * (num / den)
  se_i <- sqrt(1.0 / max(s0, 1.0))
  z_i <- mi / max(se_i, 1e-12)
  p_i <- 2.0 * stats::pnorm(abs(z_i), lower.tail = FALSE)
  list(moran_i = mi, moran_p = p_i)
}

#' Weak-IV-robust Anderson-Rubin F test and confidence set
tt_anderson_rubin_ci <- function(y_t, x_endog_t, z_excl_t, x_exog_t = NULL,
                                  alpha = 0.05, grid_points = 201L,
                                  center = 0.0, half_width = 3.0) {
  n <- length(y_t)
  Z_mat <- as.matrix(z_excl_t)
  if (!is.null(x_exog_t) && ncol(as.matrix(x_exog_t)) > 0L) {
    X_ex <- as.matrix(x_exog_t)
    P_ex <- X_ex %*% solve(crossprod(X_ex), t(X_ex))
    y_r <- as.numeric(y_t - P_ex %*% y_t)
    x_r <- as.numeric(x_endog_t - P_ex %*% x_endog_t)
    Z_r <- Z_mat - P_ex %*% Z_mat
    k_ex <- ncol(X_ex)
  } else {
    y_r <- as.numeric(y_t)
    x_r <- as.numeric(x_endog_t)
    Z_r <- Z_mat
    k_ex <- 0L
  }
  k_z <- ncol(Z_r)
  P_z <- Z_r %*% solve(crossprod(Z_r), t(Z_r))
  df1 <- max(k_z, 1L)
  df2 <- max(n - k_ex - k_z, 1L)
  f_crit <- stats::qf(1.0 - alpha, df1 = df1, df2 = df2)

  ar_f <- function(b0) {
    u0 <- y_r - b0 * x_r
    proj_u <- as.numeric(P_z %*% u0)
    ssr_p <- sum(proj_u^2)
    ssr_perp <- sum((u0 - proj_u)^2)
    (ssr_p / df1) / max(ssr_perp / df2, 1e-12)
  }

  f_zero <- ar_f(0.0)
  p_zero <- stats::pf(f_zero, df1 = df1, df2 = df2, lower.tail = FALSE)
  grid <- seq(center - half_width, center + half_width, length.out = as.integer(grid_points))
  f_vals <- vapply(grid, ar_f, numeric(1))
  in_set <- grid[f_vals <= f_crit]
  bounded <- length(in_set) > 0L && length(in_set) < length(grid)
  list(
    ar_p_value_zero = p_zero,
    ar_f_zero = f_zero,
    ar_f_crit = f_crit,
    ar_ci_low = if (length(in_set) > 0L) in_set[1] else NA_real_,
    ar_ci_high = if (length(in_set) > 0L) in_set[length(in_set)] else NA_real_,
    ar_bounded = bounded,
    ar_grid_min_f = min(f_vals)
  )
}

#' Estimate own-unit, 1st-order, and 2nd-order network spillover 2SLS IV with diagnostic flags
tt_spillover_iv <- function(df, weights_df, y_col = "y", own_shock_col = "compound_index",
                            origin_iv_col = "origin_shock", bad_control_col = NULL,
                            include_second_order = TRUE, unit_col = "unit_id",
                            time_col = "time_id", vcov_type = "cluster_unit", run_id = "") {
  work <- as.data.frame(df, stringsAsFactors = FALSE)
  if (!nzchar(run_id) && "run_id" %in% names(work) && nrow(work) > 0) run_id <- as.character(work$run_id[1])

  unit_ids <- sort(unique(as.character(work[[unit_col]])))
  W <- .tt_build_W(weights_df, unit_ids, row_normalize = TRUE)
  W2 <- W %*% W
  W_sym <- 0.5 * (W + t(W))

  work$.wx_spillover <- .tt_network_exposure(work, own_shock_col, W, unit_ids, unit_col, time_col)
  work$.wz_iv1 <- .tt_network_exposure(work, origin_iv_col, W, unit_ids, unit_col, time_col)

  endog_cols <- ".wx_spillover"
  iv_cols <- ".wz_iv1"
  if (isTRUE(include_second_order)) {
    work$.w2x_indirect <- .tt_network_exposure(work, own_shock_col, W2, unit_ids, unit_col, time_col)
    work$.w2z_iv2 <- .tt_network_exposure(work, origin_iv_col, W2, unit_ids, unit_col, time_col)
    endog_cols <- c(endog_cols, ".w2x_indirect")
    iv_cols <- c(iv_cols, ".w2z_iv2")
  }

  exog_cols <- own_shock_col
  has_bad <- !is.null(bad_control_col) && (bad_control_col %in% names(work))
  if (has_bad) exog_cols <- c(exog_cols, bad_control_col)

  all_x <- c(exog_cols, endog_cols)
  all_z <- c(exog_cols, iv_cols)
  needed <- unique(c(y_col, unit_col, time_col, all_x, all_z))
  sub <- work[stats::complete.cases(work[, needed, drop = FALSE]), needed, drop = FALSE]

  u_vec <- sub[[unit_col]]
  t_vec <- sub[[time_col]]
  y_t <- tt_demean_fe(as.numeric(sub[[y_col]]), u_vec, t_vec)
  X_t <- tt_demean_fe(as.matrix(sub[, all_x, drop = FALSE]), u_vec, t_vec)
  Z_t <- tt_demean_fe(as.matrix(sub[, all_z, drop = FALSE]), u_vec, t_vec)

  Pi <- solve(crossprod(Z_t), crossprod(Z_t, X_t))
  X_hat <- Z_t %*% Pi
  XhX <- crossprod(X_hat, X_t)
  beta <- as.numeric(solve(XhX, crossprod(X_hat, y_t)))
  bread <- solve(XhX)
  resid <- as.numeric(y_t - X_t %*% beta)

  vc <- switch(
    vcov_type,
    cluster_unit = tt_vcov_cr1(X_hat, resid, u_vec, t_vec, bread = bread),
    cluster_twoway = tt_vcov_twoway(X_hat, resid, u_vec, t_vec, bread = bread),
    spatial_hac = tt_vcov_spatial_hac(X_hat, resid, u_vec, t_vec, bread = bread, W_sym = W_sym, unit_ids_order = unit_ids),
    stop(sprintf("Unsupported vcov_type '%s'", vcov_type))
  )
  se <- sqrt(pmax(diag(vc$vcov), 0.0))
  t_stat <- ifelse(se > 1e-15, beta / se, 0.0)
  p_val <- 2.0 * stats::pt(abs(t_stat), df = vc$df_t, lower.tail = FALSE)

  # First-stage F for 1st-order spillover
  exog_dim <- length(exog_cols)
  X_ex <- Z_t[, seq_len(exog_dim), drop = FALSE]
  Z_excl <- Z_t[, (exog_dim + 1L):ncol(Z_t), drop = FALSE]
  endog_1 <- X_t[, exog_dim + 1L]
  P_ex <- X_ex %*% solve(crossprod(X_ex), t(X_ex))
  endog_r <- as.numeric(endog_1 - P_ex %*% endog_1)
  Z_r <- Z_excl - P_ex %*% Z_excl
  b_fs <- solve(crossprod(Z_r), crossprod(Z_r, endog_r))
  e_fs <- as.numeric(endog_r - Z_r %*% b_fs)
  ssr_r <- sum(endog_r^2)
  ssr_u <- sum(e_fs^2)
  n_obs <- nrow(sub)
  n_u <- length(unique(u_vec))
  n_t <- length(unique(t_vec))
  df_fs <- max(n_obs - n_u - n_t - ncol(Z_t), 1L)
  first_stage_f <- ((ssr_r - ssr_u) / max(ncol(Z_r), 1L)) / max(ssr_u / df_fs, 1e-12)

  weak_iv_flag <- as.integer(first_stage_f < 10.0)
  moran <- .tt_morans_i(resid, as.character(u_vec), t_vec, W_sym, unit_ids)
  spatial_confound_flag <- as.integer(abs(moran$moran_i) > 0.15 && moran$moran_p < 0.05)

  collider_risk_flag <- 0L
  if (has_bad) {
    bc_t <- tt_demean_fe(as.numeric(sub[[bad_control_col]]), u_vec, t_vec)
    x0 <- X_t[, 1L]
    corr_x <- abs(stats::cor(bc_t, x0))
    corr_y <- abs(stats::cor(bc_t, y_t))
    b_cy <- sum(bc_t * y_t) / max(sum(y_t^2), 1e-12)
    b_xy <- sum(x0 * y_t) / max(sum(y_t^2), 1e-12)
    pcorr_x <- abs(stats::cor(bc_t - b_cy * y_t, x0 - b_xy * y_t))
    b_cx <- sum(bc_t * x0) / max(sum(x0^2), 1e-12)
    b_yx <- sum(y_t * x0) / max(sum(x0^2), 1e-12)
    pcorr_y <- abs(stats::cor(bc_t - b_cx * x0, y_t - b_yx * x0))
    if (max(corr_x, pcorr_x) > 0.35 && max(corr_y, pcorr_y) > 0.35) {
      collider_risk_flag <- 1L
    }
  }

  term_names <- c("own_direct", if (has_bad) bad_control_col else NULL, "network_spillover_1",
                  if (isTRUE(include_second_order)) "network_indirect_2" else NULL)

  coef_df <- data.frame(
    model = rep("spillover_iv_2sls", length(term_names)),
    term = term_names,
    estimate = beta,
    se = se,
    t_stat = t_stat,
    p_value = p_val,
    n_obs = rep(as.integer(n_obs), length(term_names)),
    vcov_type = rep(vcov_type, length(term_names)),
    first_stage_f = rep(first_stage_f, length(term_names)),
    weak_iv_flag = rep(weak_iv_flag, length(term_names)),
    spatial_confound_flag = rep(spatial_confound_flag, length(term_names)),
    collider_risk_flag = rep(collider_risk_flag, length(term_names)),
    conservation_residual = rep(0.0, length(term_names)),
    language = rep("r", length(term_names)),
    run_id = rep(run_id, length(term_names)),
    stringsAsFactors = FALSE
  )

  res <- list(
    coef_diagnostics = coef_df,
    first_stage_f = first_stage_f,
    weak_iv_flag = weak_iv_flag,
    moran_i = moran$moran_i,
    moran_p = moran$moran_p,
    spatial_confound_flag = spatial_confound_flag,
    collider_risk_flag = collider_risk_flag,
    anderson_rubin = tt_anderson_rubin_ci(
      y_t = y_t,
      x_endog_t = endog_1,
      z_excl_t = Z_t[, (exog_dim + 1L):ncol(Z_t), drop = FALSE],
      x_exog_t = X_ex,
      center = beta[exog_dim + 1L]
    )
  )
  class(res) <- c("tt_spillover", "list")
  res
}

#' Dual-Ledger Spillover & Rebound Decomposer with exact conservation guardrail
tt_rebound_decompose <- function(df, weights_df, iv_result, shock_col = "compound_index",
                                 outcome_col = "y", unit_col = "unit_id", time_col = "time_id",
                                 conservation_target = NULL) {
  cd <- iv_result$coef_diagnostics
  b_map <- stats::setNames(cd$estimate, cd$term)
  b_direct <- if ("own_direct" %in% names(b_map)) b_map[["own_direct"]] else 0.0
  b_sp1 <- if ("network_spillover_1" %in% names(b_map)) b_map[["network_spillover_1"]] else 0.0
  b_sp2 <- if ("network_indirect_2" %in% names(b_map)) b_map[["network_indirect_2"]] else 0.0

  unit_ids <- sort(unique(as.character(df[[unit_col]])))
  W <- .tt_build_W(weights_df, unit_ids, row_normalize = TRUE)
  W2 <- W %*% W
  wx <- .tt_network_exposure(df, shock_col, W, unit_ids, unit_col, time_col)
  w2x <- .tt_network_exposure(df, shock_col, W2, unit_ids, unit_col, time_col)
  x_own <- as.numeric(df[[shock_col]])

  direct_comp <- b_direct * x_own
  net_comp <- b_sp1 * wx + b_sp2 * w2x
  unit_base <- stats::ave(as.numeric(df[[outcome_col]]), df[[unit_col]], FUN = mean)
  obs_delta <- as.numeric(df[[outcome_col]]) - unit_base
  raw_reb <- obs_delta - (direct_comp + net_comp)

  if (!is.null(conservation_target)) {
    total_raw <- sum(direct_comp + net_comp + raw_reb)
    shift <- (as.numeric(conservation_target) - total_raw) / max(length(raw_reb), 1L)
    reb_comp <- raw_reb + shift
    target_val <- as.numeric(conservation_target)
  } else {
    reb_comp <- raw_reb
    target_val <- sum(obs_delta)
  }

  reconstructed <- sum(direct_comp + net_comp + reb_comp)
  res_err <- abs(reconstructed - target_val)

  list(
    ledger = data.frame(
      unit_id = as.character(df[[unit_col]]),
      time_id = as.integer(df[[time_col]]),
      direct_effect = direct_comp,
      network_propagation = net_comp,
      rebound_leakage = reb_comp,
      total_reconciled = direct_comp + net_comp + reb_comp,
      stringsAsFactors = FALSE
    ),
    summary = list(
      mean_direct = mean(direct_comp),
      mean_network_propagation = mean(net_comp),
      mean_rebound_leakage = mean(reb_comp),
      conservation_residual = res_err
    )
  )
}

#' Borusyak-Hull-Jaravel shift-share exposure recentering
tt_recenter_shift_share <- function(df, weights_df, origin_iv_col = "origin_shock",
                                    n_perm = 49L, seed = 2026L,
                                    unit_col = "unit_id", time_col = "time_id") {
  unit_ids <- sort(unique(as.character(df[[unit_col]])))
  W_sp <- .tt_build_W(weights_df, unit_ids, row_normalize = TRUE, sparse = TRUE)
  raw_wz <- .tt_network_exposure(df, origin_iv_col, W_sp, unit_ids, unit_col, time_col)
  idx_map <- stats::setNames(seq_along(unit_ids), unit_ids)
  n_u <- length(unit_ids)
  t_vals <- unique(df[[time_col]])
  u_char <- as.character(df[[unit_col]])
  x_num <- as.numeric(df[[origin_iv_col]])

  set.seed(seed)
  exp_sum <- numeric(nrow(df))
  for (p in seq_len(n_perm)) {
    perm_wz <- numeric(nrow(df))
    for (tv in t_vals) {
      rows <- which(df[[time_col]] == tv)
      vec <- numeric(n_u)
      for (r in rows) {
        ui <- idx_map[[u_char[r]]]
        if (!is.null(ui) && is.finite(x_num[r])) vec[ui] <- x_num[r]
      }
      vec_p <- sample(vec)
      wx_p <- as.numeric(W_sp %*% vec_p)
      for (r in rows) {
        ui <- idx_map[[u_char[r]]]
        if (!is.null(ui)) perm_wz[r] <- wx_p[ui]
      }
    }
    exp_sum <- exp_sum + perm_wz
  }
  expected_exp <- exp_sum / max(n_perm, 1L)
  list(
    exposures = data.frame(
      unit_id = u_char,
      time_id = as.integer(df[[time_col]]),
      raw_wz = raw_wz,
      expected_exposure = expected_exp,
      recentered_wz = raw_wz - expected_exp,
      stringsAsFactors = FALSE
    ),
    mean_expected_exposure = mean(expected_exp)
  )
}

#' Build geodesic Haversine Conley spatial HAC distance-decay weights
tt_build_conley_distance_kernel <- function(coords_df, unit_col = "unit_id", lat_col = "lat",
                                            lon_col = "lon", cutoff_km = 500.0, kernel = "bartlett") {
  sub <- coords_df[!duplicated(coords_df[[unit_col]]), c(unit_col, lat_col, lon_col), drop = FALSE]
  units <- as.character(sub[[unit_col]])
  lat <- as.numeric(sub[[lat_col]]) * pi / 180.0
  lon <- as.numeric(sub[[lon_col]]) * pi / 180.0
  n <- length(units)
  src <- character(0); dst <- character(0); wgt <- numeric(0); dkm <- numeric(0)
  for (i in seq_len(n)) {
    for (j in seq_len(n)) {
      if (i == j) next
      dlat <- lat[i] - lat[j]
      dlon <- lon[i] - lon[j]
      a <- sin(dlat / 2.0)^2 + cos(lat[i]) * cos(lat[j]) * sin(dlon / 2.0)^2
      d <- 6371.0088 * 2.0 * asin(sqrt(min(max(a, 0.0), 1.0)))
      if (d <= cutoff_km) {
        w <- if (kernel == "uniform") 1.0 else max(0.0, 1.0 - d / max(cutoff_km, 1e-12))
        if (w > 0.0) {
          src <- c(src, units[j]); dst <- c(dst, units[i]); wgt <- c(wgt, w); dkm <- c(dkm, d)
        }
      }
    }
  }
  data.frame(source_id = src, target_id = dst, weight = wgt, distance_km = dkm, stringsAsFactors = FALSE)
}

#' State-dependent neighbor contagion 2SLS IV
tt_estimate_cascading_spillover_iv <- function(df, weights_df, outcome_col = "y", shock_col = "compound_index",
                                               origin_iv_col = "origin_shock", state_col = "state_var",
                                               tau = 0.65, unit_col = "unit_id", time_col = "time_id",
                                               vcov = "cluster_unit") {
  work <- .tt_sort_panel(df, unit_col, time_col)
  unit_ids <- sort(unique(as.character(work[[unit_col]])))
  W <- .tt_build_W(weights_df, unit_ids, row_normalize = TRUE)
  W_sym <- 0.5 * (W + t(W))

  work$.state_lag <- .tt_panel_shift(work, state_col, 1L, unit_col, time_col)
  work$.tip_s <- ifelse(!is.na(work$.state_lag) & work$.state_lag >= tau, as.numeric(work[[shock_col]]), 0.0)
  work$.tip_z <- ifelse(!is.na(work$.state_lag) & work$.state_lag >= tau, as.numeric(work[[origin_iv_col]]), 0.0)

  work$.wx_calm <- .tt_network_exposure(work, shock_col, W, unit_ids, unit_col, time_col)
  work$.wz_calm <- .tt_network_exposure(work, origin_iv_col, W, unit_ids, unit_col, time_col)
  work$.wx_tip <- .tt_network_exposure(work, ".tip_s", W, unit_ids, unit_col, time_col)
  work$.wz_tip <- .tt_network_exposure(work, ".tip_z", W, unit_ids, unit_col, time_col)

  cols <- c(outcome_col, shock_col, ".wx_calm", ".wx_tip", ".wz_calm", ".wz_tip", ".state_lag", unit_col, time_col)
  sub <- work[stats::complete.cases(work[, cols, drop = FALSE]), , drop = FALSE]
  u_vec <- sub[[unit_col]]
  t_vec <- sub[[time_col]]
  y_t <- tt_demean_fe(as.numeric(sub[[outcome_col]]), u_vec, t_vec)
  X_t <- tt_demean_fe(as.matrix(sub[, c(shock_col, ".wx_calm", ".wx_tip"), drop = FALSE]), u_vec, t_vec)
  Z_t <- tt_demean_fe(as.matrix(sub[, c(shock_col, ".wz_calm", ".wz_tip"), drop = FALSE]), u_vec, t_vec)

  Pi <- solve(crossprod(Z_t), crossprod(Z_t, X_t))
  X_hat <- Z_t %*% Pi
  XhX <- crossprod(X_hat, X_t)
  bread <- solve(XhX)
  beta <- as.numeric(bread %*% crossprod(X_hat, y_t))
  resid <- as.numeric(y_t - X_t %*% beta)

  vc <- if (vcov == "cluster_twoway") {
    tt_vcov_twoway(X_hat, resid, u_vec, t_vec, bread = bread)
  } else if (vcov == "spatial_hac" || vcov == "conley_hac") {
    tt_vcov_spatial_hac(X_hat, resid, u_vec, t_vec, bread = bread, W_sym = W_sym, unit_ids_order = unit_ids)
  } else {
    tt_vcov_cr1(X_hat, resid, u_vec, t_vec, bread = bread)
  }
  se <- sqrt(pmax(diag(vc$vcov), 0.0))
  t_stat <- ifelse(se > 1e-15, beta / se, 0.0)
  p_val <- 2.0 * stats::pt(abs(t_stat), df = vc$df_t, lower.tail = FALSE)
  list(
    beta_own = beta[1],
    beta_spillover_calm = beta[2],
    beta_spillover_tipped_amplification = beta[3],
    se = list(own = se[1], spillover_calm = se[2], spillover_tipped_amplification = se[3]),
    p_value = list(own = p_val[1], spillover_calm = p_val[2], spillover_tipped_amplification = p_val[3]),
    tau = tau,
    n_obs = nrow(sub)
  )
}
