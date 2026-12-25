# S3 methods for tt_lp and tt_spillover objects

#' Generic tidy helper (zero-dependency fallback when broom/generics are absent)
tidy <- function(x, ...) UseMethod("tidy")

print.tt_lp <- function(x, ...) {
  cat("tippingtrace State-Dependent Local Projections\n")
  print(x$irf_regimes, row.names = FALSE)
  invisible(x)
}

summary.tt_lp <- function(object, ...) {
  cat("tippingtrace LP Summary (horizons =", length(unique(object$irf_regimes$horizon)), ")\n")
  print(object$irf_regimes, row.names = FALSE)
  invisible(object)
}

plot.tt_lp <- function(x, main = "State-Dependent Impulse Response Functions", ...) {
  df <- x$irf_regimes
  low <- df[df$regime == "low_regime", ]
  high <- df[df$regime == "high_regime", ]
  ylim <- range(c(df$ci_low, df$ci_high), na.rm = TRUE)
  graphics::plot(low$horizon, low$estimate, type = "b", pch = 19, col = "#1f4e79",
                 ylim = ylim, xlab = "Horizon", ylab = "Response", main = main, ...)
  graphics::lines(high$horizon, high$estimate, type = "b", pch = 17, col = "#b22222")
  graphics::abline(h = 0, lty = 2, col = "#555555")
  graphics::legend("topright", legend = c("Low Regime", "High Regime"),
                   col = c("#1f4e79", "#b22222"), pch = c(19, 17), lty = 1, bty = "n")
  invisible(x)
}

tidy.tt_lp <- function(x, ...) {
  x$irf_regimes
}

print.tt_spillover <- function(x, ...) {
  cat(sprintf("tippingtrace Telecoupled Spillover 2SLS IV (F = %.2f, weak = %d, collider = %d)\n",
              x$first_stage_f, x$weak_iv_flag, x$collider_risk_flag))
  print(x$coef_diagnostics[, c("term", "estimate", "se", "t_stat", "p_value")], row.names = FALSE)
  invisible(x)
}

summary.tt_spillover <- function(object, ...) {
  print.tt_spillover(object, ...)
  cat(sprintf("Moran's I = %.4f (p = %.4f), spatial_confound_flag = %d\n",
              object$moran_i, object$moran_p, object$spatial_confound_flag))
  invisible(object)
}

tidy.tt_spillover <- function(x, ...) {
  x$coef_diagnostics
}
