# Standalone R test runner (works with or without testthat installed)

pkg_lib <- file.path(getwd(), ".r_lib")
if (!dir.exists(pkg_lib)) {
  pkg_lib <- file.path(getwd(), "..", "..", ".r_lib")
}
if (dir.exists(pkg_lib)) {
  .libPaths(c(normalizePath(pkg_lib, winslash = "/"), .libPaths()))
}

library(rtippingtrace)

assert_true <- function(cond, msg) {
  if (!isTRUE(cond)) stop(sprintf("ASSERTION FAILED: %s", msg))
}

# Generate synthetic benchmark panel via pytippingtrace CLI into tempdir
tmp_dir <- tempfile("tt_r_test_")
dir.create(tmp_dir, recursive = TRUE)
on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

py_exe <- Sys.which("python")
if (!nzchar(py_exe)) py_exe <- "C:/Users/asuma/AppData/Local/Programs/Python/Python310/python.exe"
py_src <- normalizePath(file.path(getwd(), "python", "src"), winslash = "/", mustWork = FALSE)
if (!dir.exists(py_src)) {
  py_src <- normalizePath(file.path(getwd(), "..", "..", "python", "src"), winslash = "/", mustWork = FALSE)
}

old_pp <- Sys.getenv("PYTHONPATH")
Sys.setenv(PYTHONPATH = py_src)
status <- system2(py_exe, args = c("-m", "pytippingtrace.cli", "benchmark", "--out-dir", shQuote(tmp_dir), "--seed", "2026"))
Sys.setenv(PYTHONPATH = old_pp)
assert_true(status == 0L, "Python benchmark CLI succeeded")

panel <- tt_read_parquet(file.path(tmp_dir, "panel_compound.parquet"), "panel_compound")
weights <- tt_read_parquet(file.path(tmp_dir, "weights_sparse.parquet"), "weights_sparse")
assert_true(nrow(panel) == 40L * 36L, "Panel row count matches 40x36")
assert_true(tt_verify_manifest(file.path(tmp_dir, "manifest.json"), expected_run_id = panel$run_id[1]), "Manifest run_id verified")

# 1. State-dependent LP + uniform bands + S3 methods + spatial_hac
lp <- tt_lp_state(panel, threshold = 0.65, horizons = 0:3, uniform_bands = TRUE, n_boot = 29L)
h0_low <- lp$irf_regimes$estimate[lp$irf_regimes$horizon == 0 & lp$irf_regimes$regime == "low_regime"]
h0_high <- lp$irf_regimes$estimate[lp$irf_regimes$horizon == 0 & lp$irf_regimes$regime == "high_regime"]
assert_true(h0_high < h0_low, "High-regime LP response is more negative than low-regime")
assert_true("ci_low_unif" %in% names(lp$irf_regimes), "Uniform IRF bands present")
assert_true(nrow(tidy(lp)) == nrow(lp$irf_regimes), "S3 tidy.tt_lp works")
tmp_pdf <- file.path(tmp_dir, "r_lp_plot.pdf")
grDevices::pdf(tmp_pdf)
plot(lp)
grDevices::dev.off()
assert_true(file.exists(tmp_pdf) && file.info(tmp_pdf)$size > 500, "S3 plot.tt_lp works")

# Write back Parquet roundtrip
out_irf_pq <- file.path(tmp_dir, "r_irf_regimes.parquet")
tt_write_parquet(lp$irf_regimes, out_irf_pq, "irf_regimes")
irf_back <- tt_read_parquet(out_irf_pq, "irf_regimes")
assert_true(nrow(irf_back) == nrow(lp$irf_regimes), "R Parquet write/read roundtrip preserved rows")

# 2. Threshold, hysteresis, staggered hysteresis, and fragility coupling
th <- tt_threshold(panel, n_grid = 20L)
assert_true(abs(th$tau_hat - 0.65) <= 0.12, "Threshold estimate close to planted 0.65")
hyst <- tt_hysteresis(panel, threshold = 0.65)
assert_true(hyst$beta_post_crossing < -0.15, "Post-crossing hysteresis scarring negative")
stagg <- tt_staggered_hysteresis(panel, threshold = 0.65, event_window = c(-2L, 3L))
assert_true(stagg$n_cohorts >= 1L && nrow(stagg$event_study) >= 2L, "Staggered cohort hysteresis works")
frag <- tt_fragility_interaction(panel)
assert_true(frag$beta[3] < -0.10, "Fragility x shock interaction negative")

# 3. Telecoupled spillover IV (CR1 & spatial_hac) + recentering + rebound conservation
iv_res <- tt_spillover_iv(panel, weights, include_second_order = TRUE)
assert_true(iv_res$first_stage_f > 10.0 && iv_res$weak_iv_flag == 0L, "Spillover IV strong first stage")
assert_true(is.list(iv_res$anderson_rubin) && is.finite(iv_res$anderson_rubin$ar_p_value_zero), "Anderson-Rubin CI computed")
assert_true(nrow(tidy(iv_res)) == nrow(iv_res$coef_diagnostics), "S3 tidy.tt_spillover works")
iv_hac <- tt_spillover_iv(panel, weights, include_second_order = TRUE, vcov_type = "spatial_hac")
assert_true(all(iv_hac$coef_diagnostics$se > 0), "Spatial HAC spillover IV SEs positive")
rec <- tt_recenter_shift_share(panel, weights, origin_iv_col = "origin_shock", n_perm = 19L)
assert_true(nrow(rec$exposures) == nrow(panel), "Shift-share recentering computed")
reb <- tt_rebound_decompose(panel, weights, iv_res, conservation_target = 0.0)
assert_true(reb$summary$conservation_residual < 1e-10, "Rebound conservation residual < 1e-10")

# 4. Distributional, scalebridge, falsification, LaTeX synthesis
dist_res <- tt_distributional(panel, quantiles = c(0.25, 0.5, 0.75), n_boot = 15L)
assert_true(nrow(dist_res$quantiles) == 3L && nrow(dist_res$strata) == 3L, "Distributional quantiles & strata returned")
corr <- tt_corridor_exceedance(panel, lower_bound = 0.0)
assert_true(corr$overall_exceedance_rate >= 0.0 && corr$overall_exceedance_rate <= 1.0, "Corridor exceedance valid")
sb <- tt_scalebridge(panel, temporal_windows = c(1L, 2L))
assert_true(nrow(sb$sensitivity_curve) >= 4L, "Scalebridge curve populated")
pl <- tt_falsify_placebo(panel, leads = c(1L, 2L))
assert_true(nrow(pl) == 2L, "Placebo leads returned")
nn <- tt_falsify_network_null(panel, weights, n_perm = 15L)
assert_true(abs(nn$observed_spillover) > abs(nn$null_mean), "Observed spillover exceeds permuted-network null mean")

tex_file <- file.path(tmp_dir, "r_table.tex")
tt_export_latex(lp$irf_regimes, tex_file, run_id = panel$run_id[1])
assert_true(file.exists(tex_file) && file.info(tex_file)$size > 100, "LaTeX table generated")

# 5. Bayesian hierarchical regime-switching priors
bayes <- tt_bayesian_hierarchical_tipping(panel, n_draws = 250L, burnin = 80L, n_chains = 2L)
assert_true(bayes$prob_tipped_more_severe > 0.90, "Bayesian posterior confirms tipped regime more severe")
assert_true(nrow(bayes$unit_posteriors) == length(unique(panel$unit_id)), "Unit posteriors returned")

cat("RTIPPINGTRACE ALL TESTS PASSED\n")
