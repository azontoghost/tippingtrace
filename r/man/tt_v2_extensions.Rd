\name{tt_v2_extensions}
\alias{tt_estimate_multithreshold_panel}
\alias{tt_estimate_interactive_fe}
\alias{tt_build_conley_distance_kernel}
\alias{tt_estimate_cascading_spillover_iv}
\alias{tt_bayesian_hierarchical_tipping}
\title{v2.0 and v2.1 Regime-Tipping, Factor, Conley, and Bayesian Estimators}
\description{
Ordered two-threshold cascading panels, Bai iterative SVD interactive fixed
effects, geodesic Haversine Conley spatial distance-decay weights, cascading
neighbor contagion 2SLS IV, and Bayesian hierarchical regime-switching priors.
}
\usage{
tt_estimate_multithreshold_panel(df, outcome_col = "y",
  shock_col = "compound_index", state_col = "state_var",
  unit_col = "unit_id", time_col = "time_id", n_grid = 25L,
  trim = 0.15, vcov = "cluster_unit")

tt_estimate_interactive_fe(df, outcome_col = "y",
  x_cols = c("compound_index"), unit_col = "unit_id",
  time_col = "time_id", n_factors = 2L, max_iter = 200L,
  tol = 1e-6, vcov = "cluster_unit")

tt_build_conley_distance_kernel(coords_df, unit_col = "unit_id",
  lat_col = "lat", lon_col = "lon", cutoff_km = 500.0,
  kernel = "bartlett")

tt_estimate_cascading_spillover_iv(df, weights_df, outcome_col = "y",
  shock_col = "compound_index", origin_iv_col = "origin_shock",
  state_col = "state_var", tau = 0.65, unit_col = "unit_id",
  time_col = "time_id", vcov = "cluster_unit")

tt_bayesian_hierarchical_tipping(df, outcome_col = "y",
  shock_col = "compound_index", state_col = "state_var",
  unit_col = "unit_id", time_col = "time_id", n_draws = 500L,
  burnin = 150L, n_chains = 2L, prior_tau_mean = 0.60,
  prior_tau_sd = 0.15, prior_beta_sd = 2.0, dirichlet_alpha = 2.0,
  seed = 2026L)
}
\arguments{
  \item{df}{Input panel data.frame.}
  \item{outcome_col}{Outcome variable column name.}
  \item{shock_col}{Compound shock column name.}
  \item{state_col}{Threshold state variable column name.}
  \item{unit_col}{Unit identifier column name.}
  \item{time_col}{Time identifier column name.}
  \item{n_grid}{Number of candidate threshold grid points.}
  \item{trim}{Quantile trimming fraction.}
  \item{vcov}{Variance-covariance estimator type.}
  \item{x_cols}{Character vector of regressor column names.}
  \item{n_factors}{Number of latent interactive factors.}
  \item{max_iter}{Maximum alternating SVD iterations.}
  \item{tol}{Convergence tolerance.}
  \item{coords_df}{Data.frame with unit coordinates.}
  \item{lat_col}{Latitude column name.}
  \item{lon_col}{Longitude column name.}
  \item{cutoff_km}{Geodesic Conley cutoff distance in kilometers.}
  \item{kernel}{Distance kernel (\code{"bartlett"} or \code{"uniform"}).}
  \item{weights_df}{Sparse network weights data.frame.}
  \item{origin_iv_col}{Exogenous origin instrument column name.}
  \item{tau}{Regime tipping threshold.}
  \item{n_draws}{Post-burn-in MCMC draws per chain.}
  \item{burnin}{Burn-in iterations per chain.}
  \item{n_chains}{Number of independent MCMC chains.}
  \item{prior_tau_mean}{Prior mean for global tipping threshold.}
  \item{prior_tau_sd}{Prior standard deviation for global threshold.}
  \item{prior_beta_sd}{Prior standard deviation for population slope means.}
  \item{dirichlet_alpha}{Dirichlet prior concentration for regime transitions.}
  \item{seed}{Random seed.}
}
\value{A list containing estimation results, diagnostics, and posteriors.}
