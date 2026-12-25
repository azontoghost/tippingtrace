\name{tt_spillover_iv}
\alias{tt_spillover_iv}
\alias{tt_anderson_rubin_ci}
\alias{tt_rebound_decompose}
\alias{tt_recenter_shift_share}
\alias{print.tt_spillover}
\alias{summary.tt_spillover}
\alias{tidy.tt_spillover}
\alias{tidy}
\title{Telecoupled Spillover 2SLS IV, Recentering, and Rebound Decomposition}
\description{
Estimate direct own-unit, 1st-order network spillover, and 2nd-order indirect
network propagation using exogenous origin instruments, with automatic weak-IV,
Moran's I, and collider diagnostics, Borusyak-Hull-Jaravel recentering, and
conservation-constrained rebound decomposition.
}
\usage{
tt_spillover_iv(df, weights_df, y_col = "y", own_shock_col = "compound_index",
  origin_iv_col = "origin_shock", bad_control_col = NULL,
  include_second_order = TRUE, unit_col = "unit_id", time_col = "time_id",
  vcov_type = "cluster_unit", run_id = "")

tt_anderson_rubin_ci(y_t, x_endog_t, z_excl_t, x_exog_t = NULL,
  alpha = 0.05, grid_points = 201L, center = 0.0, half_width = 3.0)

tt_rebound_decompose(df, weights_df, iv_result, shock_col = "compound_index",
  outcome_col = "y", unit_col = "unit_id", time_col = "time_id",
  conservation_target = NULL)

tt_recenter_shift_share(df, weights_df, origin_iv_col = "origin_shock",
  n_perm = 49L, seed = 2026L, unit_col = "unit_id", time_col = "time_id")

tidy(x, ...)
}
\arguments{
  \item{df}{Input panel data.frame.}
  \item{y_t}{Demeaned outcome vector.}
  \item{x_endog_t}{Demeaned endogenous spillover vector.}
  \item{z_excl_t}{Demeaned excluded instrument matrix.}
  \item{x_exog_t}{Optional demeaned exogenous regressor matrix.}
  \item{alpha}{Significance level for confidence set.}
  \item{grid_points}{Number of grid points for Anderson-Rubin inversion.}
  \item{center}{Grid center.}
  \item{half_width}{Grid half-width.}
  \item{weights_df}{Sparse edge list data.frame with \code{source_id}, \code{target_id}, and \code{weight}.}
  \item{y_col}{Outcome column name.}
  \item{own_shock_col}{Own-unit shock column name.}
  \item{origin_iv_col}{Exogenous origin shock instrument column.}
  \item{bad_control_col}{Optional control screened for collider bias.}
  \item{include_second_order}{Logical; include second-order network lags.}
  \item{unit_col}{Unit identifier column name.}
  \item{time_col}{Time identifier column name.}
  \item{vcov_type}{Variance-covariance estimator.}
  \item{run_id}{Provenance run identifier.}
  \item{iv_result}{Result object returned by \code{tt_spillover_iv}.}
  \item{shock_col}{Shock column name.}
  \item{outcome_col}{Outcome column name.}
  \item{conservation_target}{Optional exact aggregate conservation target.}
  \item{n_perm}{Number of permutation draws.}
  \item{seed}{Random seed.}
  \item{x}{Fitted object such as \code{tt_lp} or \code{tt_spillover}.}
  \item{...}{Additional arguments passed to S3 methods.}
}
\value{
An object of class \code{"tt_spillover"} or decomposition/recentered list.
}
