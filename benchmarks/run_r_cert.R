# R cross-language parity runner (CR1 + Spatial-Network HAC)
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L) stop("Usage: Rscript run_r_cert.R <cert_dir>")
cert_dir <- normalizePath(args[1], winslash = "/", mustWork = TRUE)

pkg_lib <- file.path(dirname(cert_dir), "..", ".r_lib")
if (!dir.exists(pkg_lib)) pkg_lib <- file.path(getwd(), ".r_lib")
if (dir.exists(pkg_lib)) .libPaths(c(normalizePath(pkg_lib, winslash = "/"), .libPaths()))

library(rtippingtrace)

panel <- tt_read_parquet(file.path(cert_dir, "panel_compound.parquet"), "panel_compound")
weights <- tt_read_parquet(file.path(cert_dir, "weights_sparse.parquet"), "weights_sparse")
run_id <- as.character(panel$run_id[1])

unit_ids <- sort(unique(as.character(panel$unit_id)))
W <- rtippingtrace:::.tt_build_W(weights, unit_ids, row_normalize = TRUE, sparse = FALSE)
W_sym <- 0.5 * (W + t(W))

lp <- tt_lp_state(panel, threshold = 0.65, horizons = 0:4, run_id = run_id)
tt_write_parquet(lp$irf_regimes, file.path(cert_dir, "r_irf_regimes.parquet"), "irf_regimes")

lp_hac <- tt_lp_state(panel, threshold = 0.65, horizons = 0:4, vcov_type = "spatial_hac",
                      W_sym = W_sym, unit_ids_order = unit_ids, hac_lags = 2L, spatial_rho = 0.35, run_id = run_id)
tt_write_parquet(lp_hac$irf_regimes, file.path(cert_dir, "r_irf_hac.parquet"), "irf_regimes")

frag <- tt_fragility_interaction(panel)
hyst <- tt_hysteresis(panel, threshold = 0.65)
iv_res <- tt_spillover_iv(panel, weights, include_second_order = TRUE, run_id = run_id)
tt_write_parquet(iv_res$coef_diagnostics, file.path(cert_dir, "r_iv_coef.parquet"), "coef_diagnostics")

iv_hac <- tt_spillover_iv(panel, weights, include_second_order = TRUE, vcov_type = "spatial_hac", run_id = run_id)
tt_write_parquet(iv_hac$coef_diagnostics, file.path(cert_dir, "r_iv_hac.parquet"), "coef_diagnostics")

reb <- tt_rebound_decompose(panel, weights, iv_res, conservation_target = 0.0)

summary_df <- data.frame(
  b_frag_inter = frag$beta[3],
  se_frag_inter = frag$se[3],
  b_post_crossing = hyst$beta_post_crossing,
  se_post_crossing = hyst$se_post_crossing,
  first_stage_f = iv_res$first_stage_f,
  weak_iv_flag = iv_res$weak_iv_flag,
  conservation_residual = reb$summary$conservation_residual,
  ar_p_zero = iv_res$anderson_rubin$ar_p_value_zero,
  ar_ci_low = iv_res$anderson_rubin$ar_ci_low,
  ar_ci_high = iv_res$anderson_rubin$ar_ci_high,
  stringsAsFactors = FALSE
)
utils::write.csv(summary_df, file.path(cert_dir, "r_summary.csv"), row.names = FALSE)
cat("R PARITY RUN COMPLETE\n")
