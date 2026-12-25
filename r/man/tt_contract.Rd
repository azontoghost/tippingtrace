\name{tt_contract}
\alias{tt_read_parquet}
\alias{tt_write_parquet}
\alias{tt_validate_contract}
\alias{tt_write_manifest}
\alias{tt_verify_manifest}
\alias{tt_demean_fe}
\alias{tt_feols}
\alias{tt_vcov_cr1}
\alias{tt_vcov_twoway}
\alias{tt_vcov_spatial_hac}
\title{Parquet Contract I/O, Manifest Provenance, and Fixed-Effects VCOV Helpers}
\description{
Read, write, and validate canonical tippingtrace Parquet artifacts and provenance
manifests, and compute two-way fixed-effects regressions with CR1, two-way, or
spatial-network HAC standard errors.
}
\usage{
tt_read_parquet(path, artifact_type = NULL)
tt_write_parquet(df, path, artifact_type, metadata = list())
tt_validate_contract(df, artifact_type)
tt_write_manifest(manifest_path, run_id, artifacts = list(),
  invariants = list(), command_log = list())
tt_verify_manifest(manifest_path, expected_run_id = NULL)
tt_demean_fe(mat, unit_id, time_id, tol = 1e-12, max_iter = 2000L)
tt_feols(df, y_col, x_cols, unit_col = "unit_id", time_col = "time_id",
  vcov_type = "cluster_unit", W_sym = NULL, unit_ids_order = NULL,
  hac_lags = 2L, spatial_rho = 0.35)
tt_vcov_cr1(X_tilde, resid, unit_id, time_id, bread = NULL)
tt_vcov_twoway(X_tilde, resid, unit_id, time_id, bread = NULL)
tt_vcov_spatial_hac(X_tilde, resid, unit_id, time_id, bread = NULL,
  W_sym = NULL, unit_ids_order = NULL, hac_lags = 2L, spatial_rho = 0.35)
}
\arguments{
  \item{path}{File path to Parquet artifact.}
  \item{artifact_type}{One of \code{panel_compound}, \code{weights_sparse}, \code{irf_regimes}, or \code{coef_diagnostics}.}
  \item{df}{Input data.frame.}
  \item{metadata}{Named list of Arrow schema metadata.}
  \item{manifest_path}{Path to JSON manifest file.}
  \item{run_id}{Provenance run identifier.}
  \item{artifacts}{Named list of artifact paths.}
  \item{invariants}{Named list of conservation/parity checks.}
  \item{command_log}{List of logged commands.}
  \item{expected_run_id}{Expected run identifier string.}
  \item{mat}{Numeric vector or matrix.}
  \item{unit_id}{Unit group vector.}
  \item{time_id}{Time group vector.}
  \item{tol}{Alternating projections tolerance.}
  \item{max_iter}{Maximum iterations.}
  \item{y_col}{Outcome column name.}
  \item{x_cols}{Regressors character vector.}
  \item{unit_col}{Unit column name.}
  \item{time_col}{Time column name.}
  \item{vcov_type}{Variance estimator name.}
  \item{W_sym}{Optional symmetric network adjacency matrix.}
  \item{unit_ids_order}{Unit ordering matching \code{W_sym}.}
  \item{hac_lags}{Bartlett temporal lag truncation.}
  \item{spatial_rho}{Spatial network kernel decay.}
  \item{X_tilde}{Demeaned regressor matrix.}
  \item{resid}{Residual vector.}
  \item{bread}{Inverse cross-product matrix.}
}
\value{
Validated data.frames, logical verification flags, or fitted regression lists.
}
