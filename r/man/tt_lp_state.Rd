\name{tt_lp_state}
\alias{tt_lp_state}
\alias{tt_threshold}
\alias{tt_hysteresis}
\alias{tt_staggered_hysteresis}
\alias{tt_fragility_interaction}
\alias{print.tt_lp}
\alias{summary.tt_lp}
\alias{plot.tt_lp}
\alias{tidy.tt_lp}
\title{State-Dependent Local Projections, Thresholds, and Hysteresis}
\description{
Estimate sharp or smooth logistic state-dependent local projections with optional
simultaneous sup-t uniform confidence bands, threshold profile searches,
staggered cohort hysteresis event studies, and pre-shock fragility interactions.
}
\usage{
tt_lp_state(df, y_col = "y", shock_col = "compound_index",
  state_col = "state_var", threshold = 0.65, horizons = 0:4,
  smooth = FALSE, gamma = 12.0, controls = NULL, unit_col = "unit_id",
  time_col = "time_id", vcov_type = "cluster_unit", W_sym = NULL,
  unit_ids_order = NULL, hac_lags = 2L, spatial_rho = 0.35,
  uniform_bands = FALSE, n_boot = 99L, seed = 2026L, run_id = "")

tt_threshold(df, y_col = "y", shock_col = "compound_index",
  state_col = "state_var", n_grid = 25L, trim = 0.15, smooth = FALSE,
  gamma = 12.0, unit_col = "unit_id", time_col = "time_id",
  vcov_type = "cluster_unit")

tt_hysteresis(df, y_col = "y", shock_col = "compound_index",
  state_col = "state_var", threshold = 0.65, unit_col = "unit_id",
  time_col = "time_id", vcov_type = "cluster_unit")

tt_staggered_hysteresis(df, y_col = "y", state_col = "state_var",
  threshold = 0.65, event_window = c(-2L, 4L), unit_col = "unit_id",
  time_col = "time_id")

tt_fragility_interaction(df, y_col = "y", shock_col = "compound_index",
  fragility_col = "fragility_index", unit_col = "unit_id",
  time_col = "time_id", vcov_type = "cluster_unit")
}
\arguments{
  \item{df}{Input panel data.frame.}
  \item{y_col}{Outcome column name.}
  \item{shock_col}{Compound or exogenous shock column name.}
  \item{state_col}{State variable column name.}
  \item{threshold}{Regime threshold value.}
  \item{horizons}{Integer vector of local projection horizons.}
  \item{smooth}{Logical; use smooth logistic transition.}
  \item{gamma}{Logistic steepness parameter.}
  \item{controls}{Optional character vector of additional controls.}
  \item{unit_col}{Unit identifier column name.}
  \item{time_col}{Time identifier column name.}
  \item{vcov_type}{One of \code{"cluster_unit"}, \code{"cluster_twoway"}, or \code{"spatial_hac"}.}
  \item{W_sym}{Optional symmetric network matrix for spatial HAC.}
  \item{unit_ids_order}{Optional character vector of unit IDs matching \code{W_sym}.}
  \item{hac_lags}{Bartlett temporal lag truncation.}
  \item{spatial_rho}{Spatial network kernel decay parameter.}
  \item{uniform_bands}{Logical; compute simultaneous sup-t uniform confidence bands.}
  \item{n_boot}{Number of wild cluster bootstrap draws.}
  \item{seed}{Random seed.}
  \item{run_id}{Provenance run identifier.}
  \item{n_grid}{Number of candidate threshold grid points.}
  \item{trim}{Quantile trimming fraction.}
  \item{event_window}{Two-element integer vector giving min and max event time.}
  \item{fragility_col}{Lagged EWS fragility index column name.}
}
\value{
A list (with S3 class \code{"tt_lp"} for \code{tt_lp_state}) containing
estimated regime impulse responses, diagnostics, and summary metrics.
}
