# Shared two-way fixed-effects alternating-projections demeaning and SSC-matched VCOV

#' Alternating-projections fixed-effects demeaning (tolerance 1e-12, max 2000 iterations)
tt_demean_fe <- function(mat, unit_id, time_id, tol = 1e-12, max_iter = 2000L) {
  arr <- as.matrix(mat)
  storage.mode(arr) <- "double"
  was_vec <- is.null(dim(mat))
  u_fac <- as.integer(as.factor(unit_id))
  t_fac <- as.integer(as.factor(time_id))
  n_u <- max(u_fac)
  n_t <- max(t_fac)
  u_counts <- tabulate(u_fac, nbins = n_u)
  t_counts <- tabulate(t_fac, nbins = n_t)
  k <- ncol(arr)

  for (iter in seq_len(max_iter)) {
    prev <- arr
    for (j in seq_len(k)) {
      u_sums <- rowsum(arr[, j], u_fac, reorder = FALSE)
      arr[, j] <- arr[, j] - as.numeric(u_sums[u_fac, 1] / u_counts[u_fac])
      t_sums <- rowsum(arr[, j], t_fac, reorder = FALSE)
      arr[, j] <- arr[, j] - as.numeric(t_sums[t_fac, 1] / t_counts[t_fac])
    }
    if (max(abs(arr - prev)) < tol) break
  }
  if (was_vec) return(as.numeric(arr[, 1]))
  arr
}

.tt_cluster_meat <- function(X, resid, cl_codes) {
  fac <- as.integer(as.factor(cl_codes))
  g <- max(fac)
  scores <- X * as.numeric(resid)
  g_scores <- rowsum(scores, fac, reorder = FALSE)
  list(meat = crossprod(g_scores), g = g)
}

.tt_psd_clip <- function(mat) {
  sym <- 0.5 * (mat + t(mat))
  eg <- eigen(sym, symmetric = TRUE)
  vals <- pmax(eg$values, 0.0)
  eg$vectors %*% (vals * t(eg$vectors))
}

#' CR1 Unit-Clustered VCOV matching Python and Stata SSC rule
tt_vcov_cr1 <- function(X_tilde, resid, unit_id, time_id, bread = NULL) {
  n <- nrow(X_tilde)
  k <- ncol(X_tilde)
  n_t <- length(unique(time_id))
  if (is.null(bread)) bread <- solve(crossprod(X_tilde))
  cm <- .tt_cluster_meat(X_tilde, resid, unit_id)
  g <- cm$g
  k_eff <- min(n - 1L, k + max(n_t - 1L, 0L))
  adj <- (g / max(g - 1, 1)) * ((n - 1) / max(n - k_eff, 1))
  V <- adj * (bread %*% cm$meat %*% bread)
  list(vcov = V, df_t = max(g - 1L, 1L))
}

#' Cameron-Gelbach-Miller two-way clustered VCOV with PSD floor
tt_vcov_twoway <- function(X_tilde, resid, unit_id, time_id, bread = NULL) {
  n <- nrow(X_tilde)
  k <- ncol(X_tilde)
  n_u <- length(unique(unit_id))
  n_t <- length(unique(time_id))
  if (is.null(bread)) bread <- solve(crossprod(X_tilde))

  cm_u <- .tt_cluster_meat(X_tilde, resid, unit_id)
  cm_t <- .tt_cluster_meat(X_tilde, resid, time_id)
  inter <- paste(unit_id, time_id, sep = "_")
  cm_ut <- .tt_cluster_meat(X_tilde, resid, inter)

  k_eff_u <- min(n - 1L, k + max(n_t - 1L, 0L))
  k_eff_t <- min(n - 1L, k + max(n_u - 1L, 0L))
  k_eff_full <- min(n - 1L, k + max(n_u + n_t - 1L, 0L))

  V_u <- (cm_u$g / max(cm_u$g - 1, 1)) * ((n - 1) / max(n - k_eff_u, 1)) * (bread %*% cm_u$meat %*% bread)
  V_t <- (cm_t$g / max(cm_t$g - 1, 1)) * ((n - 1) / max(n - k_eff_t, 1)) * (bread %*% cm_t$meat %*% bread)
  V_ut <- (cm_ut$g / max(cm_ut$g - 1, 1)) * ((n - 1) / max(n - k_eff_full, 1)) * (bread %*% cm_ut$meat %*% bread)
  V <- .tt_psd_clip(V_u + V_t - V_ut)
  list(vcov = V, df_t = max(min(cm_u$g, cm_t$g) - 1L, 1L))
}

#' Spatial-network HAC / Driscoll-Kraay VCOV with Bartlett temporal kernel and W_sym kernel
tt_vcov_spatial_hac <- function(X_tilde, resid, unit_id, time_id, bread = NULL,
                                W_sym = NULL, unit_ids_order = NULL,
                                hac_lags = 2L, spatial_rho = 0.35) {
  n <- nrow(X_tilde)
  k <- ncol(X_tilde)
  n_u <- length(unique(unit_id))
  n_t <- length(unique(time_id))
  if (is.null(bread)) bread <- solve(crossprod(X_tilde))

  scores <- X_tilde * as.numeric(resid)
  unique_t <- sort(unique(time_id))
  meat <- matrix(0.0, nrow = k, ncol = k)

  if (!is.null(W_sym) && !is.null(unit_ids_order)) {
    K_s <- diag(length(unit_ids_order)) + spatial_rho * W_sym + (spatial_rho^2) * (W_sym %*% W_sym)
    uid_map <- stats::setNames(seq_along(unit_ids_order), unit_ids_order)
    t_map <- stats::setNames(seq_along(unique_t), as.character(unique_t))
    S_t <- array(0.0, dim = c(length(unique_t), length(unit_ids_order), k))
    u_strs <- as.character(unit_id)
    t_strs <- as.character(time_id)
    for (i in seq_len(n)) {
      tp <- t_map[[t_strs[i]]]
      up <- uid_map[[u_strs[i]]]
      if (!is.null(up)) S_t[tp, up, ] <- S_t[tp, up, ] + scores[i, ]
    }
    for (tp in seq_along(unique_t)) {
      Sm <- matrix(S_t[tp, , ], nrow = length(unit_ids_order), ncol = k)
      meat <- meat + crossprod(Sm, K_s %*% Sm)
    }
    if (hac_lags >= 1L) {
      for (lag in seq_len(hac_lags)) {
        w_lag <- 1.0 - lag / (hac_lags + 1.0)
        if (length(unique_t) > lag) {
          for (tp in (lag + 1L):length(unique_t)) {
            S_now <- matrix(S_t[tp, , ], nrow = length(unit_ids_order), ncol = k)
            S_prev <- matrix(S_t[tp - lag, , ], nrow = length(unit_ids_order), ncol = k)
            cov_l <- crossprod(S_now, K_s %*% S_prev)
            meat <- meat + w_lag * (cov_l + t(cov_l))
          }
        }
      }
    }
  } else {
    t_fac <- as.integer(as.factor(time_id))
    S_t <- rowsum(scores, t_fac, reorder = TRUE)
    meat <- crossprod(S_t)
    if (hac_lags >= 1L && nrow(S_t) > 1L) {
      for (lag in seq_len(hac_lags)) {
        if (nrow(S_t) <= lag) break
        w_lag <- 1.0 - lag / (hac_lags + 1.0)
        cov_l <- crossprod(S_t[(lag + 1L):nrow(S_t), , drop = FALSE], S_t[seq_len(nrow(S_t) - lag), , drop = FALSE])
        meat <- meat + w_lag * (cov_l + t(cov_l))
      }
    }
  }

  k_eff_full <- min(n - 1L, k + max(n_u + n_t - 1L, 0L))
  adj <- (n - 1) / max(n - k_eff_full, 1)
  V <- .tt_psd_clip(adj * (bread %*% meat %*% bread))
  list(vcov = V, df_t = max(n_u - 1L, 1L))
}

#' Two-way fixed-effects OLS with exact cross-language parity
tt_feols <- function(df, y_col, x_cols, unit_col = "unit_id", time_col = "time_id",
                     vcov_type = "cluster_unit", W_sym = NULL, unit_ids_order = NULL,
                     hac_lags = 2L, spatial_rho = 0.35) {
  needed <- c(y_col, x_cols, unit_col, time_col)
  sub <- df[stats::complete.cases(df[, needed, drop = FALSE]), needed, drop = FALSE]
  n <- nrow(sub)
  if (n <= length(x_cols) + 2L) stop("Insufficient non-missing observations for FE OLS.")

  u_vec <- sub[[unit_col]]
  t_vec <- sub[[time_col]]
  y_t <- tt_demean_fe(as.numeric(sub[[y_col]]), u_vec, t_vec)
  X_t <- tt_demean_fe(as.matrix(sub[, x_cols, drop = FALSE]), u_vec, t_vec)

  XtX <- crossprod(X_t)
  Xty <- crossprod(X_t, y_t)
  beta <- as.numeric(solve(XtX, Xty))
  bread <- solve(XtX)
  resid <- as.numeric(y_t - X_t %*% beta)

  vc <- switch(
    vcov_type,
    cluster_unit = tt_vcov_cr1(X_t, resid, u_vec, t_vec, bread = bread),
    cluster_twoway = tt_vcov_twoway(X_t, resid, u_vec, t_vec, bread = bread),
    spatial_hac = tt_vcov_spatial_hac(X_t, resid, u_vec, t_vec, bread = bread,
                                      W_sym = W_sym, unit_ids_order = unit_ids_order,
                                      hac_lags = hac_lags, spatial_rho = spatial_rho),
    stop(sprintf("Unsupported vcov_type '%s'", vcov_type))
  )

  se <- sqrt(pmax(diag(vc$vcov), 0.0))
  t_stat <- ifelse(se > 1e-15, beta / se, 0.0)
  p_val <- 2.0 * stats::pt(abs(t_stat), df = vc$df_t, lower.tail = FALSE)
  t_crit <- stats::qt(0.975, df = vc$df_t)

  list(
    terms = x_cols,
    beta = beta,
    se = se,
    t_stat = t_stat,
    p_value = p_val,
    ci_low = beta - t_crit * se,
    ci_high = beta + t_crit * se,
    vcov = vc$vcov,
    df_t = vc$df_t,
    n_obs = n,
    ssr = sum(resid^2),
    resid = resid,
    X_tilde = X_t,
    y_tilde = y_t,
    unit_id = u_vec,
    time_id = t_vec
  )
}
