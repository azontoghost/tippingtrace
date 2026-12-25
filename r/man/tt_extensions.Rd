\name{tt_extensions}
\alias{tt_distributional}
\alias{tt_corridor_exceedance}
\alias{tt_scalebridge}
\alias{tt_falsify_placebo}
\alias{tt_falsify_network_null}
\alias{tt_export_latex}
\title{Distributional, Multi-Scale, Falsification, and LaTeX Synthesis}
\description{
Estimate quantile and vulnerability strata heterogeneities, evaluate safe-and-just
corridor exceedance, compute multi-scale sensitivity curves, run lead placebo and
network permutation nulls, and export provenance-stamped LaTeX tables.
}
\usage{
tt_distributional(df, y_col = "y", shock_col = "compound_index",
  strata_col = "vuln_tier", quantiles = c(0.1, 0.25, 0.5, 0.75, 0.9),
  unit_col = "unit_id", time_col = "time_id", n_boot = 39L, seed = 2026L)

tt_corridor_exceedance(df, outcome_col = "y", lower_bound = 0.0,
  upper_bound = NULL, strata_col = "vuln_tier")

tt_scalebridge(df, spatial_levels = c("unit_id", "region_id"),
  temporal_windows = c(1L, 2L, 4L), y_col = "y",
  shock_col = "compound_index", time_col = "time_id")

tt_falsify_placebo(df, y_col = "y", shock_col = "compound_index",
  leads = c(1L, 2L, 3L), unit_col = "unit_id", time_col = "time_id",
  vcov_type = "cluster_unit")

tt_falsify_network_null(df, weights_df, n_perm = 29L, seed = 2026L,
  y_col = "y", own_shock_col = "compound_index",
  origin_iv_col = "origin_shock", unit_col = "unit_id",
  time_col = "time_id")

tt_export_latex(df, out_path, caption = "TippingTrace Estimation Results",
  label = "tab:rtippingtrace", run_id = "")
}
\arguments{
  \item{df}{Input panel data.frame.}
  \item{y_col}{Outcome column name.}
  \item{shock_col}{Shock column name.}
  \item{strata_col}{Vulnerability strata column name.}
  \item{quantiles}{Numeric vector of quantiles.}
  \item{unit_col}{Unit identifier column.}
  \item{time_col}{Time identifier column.}
  \item{n_boot}{Number of block bootstrap draws.}
  \item{seed}{Random seed.}
  \item{outcome_col}{Outcome column for corridor checks.}
  \item{lower_bound}{Lower safety bound.}
  \item{upper_bound}{Optional upper safety bound.}
  \item{spatial_levels}{Character vector of nested spatial columns.}
  \item{temporal_windows}{Integer vector of temporal aggregation windows.}
  \item{leads}{Integer vector of future lead horizons.}
  \item{vcov_type}{Variance-covariance estimator.}
  \item{weights_df}{Sparse edge list data.frame.}
  \item{n_perm}{Number of permutation draws.}
  \item{own_shock_col}{Own shock column.}
  \item{origin_iv_col}{Exogenous origin instrument column.}
  \item{out_path}{Output file path.}
  \item{caption}{LaTeX caption.}
  \item{label}{LaTeX label.}
  \item{run_id}{Provenance run identifier.}
}
\value{
Lists or data.frames of diagnostic estimates, or output path invisibly.
}
