# Publication-grade LaTeX table export stamped with run_id provenance

#' Export data.frame as a clean booktabs LaTeX table
tt_export_latex <- function(df, out_path, caption = "TippingTrace Estimation Results",
                            label = "tab:rtippingtrace", run_id = "") {
  dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
  cols <- names(df)
  col_spec <- paste0("l", paste(rep("r", max(length(cols) - 1L, 0L)), collapse = ""))

  esc <- function(x) {
    s <- if (is.numeric(x)) sprintf("%.4f", x) else as.character(x)
    s <- gsub("_", "\\\\_", s, fixed = TRUE)
    s <- gsub("%", "\\\\%", s, fixed = TRUE)
    gsub("&", "\\\\&", s, fixed = TRUE)
  }

  header <- paste(vapply(cols, esc, character(1)), collapse = " & ")
  body <- vapply(seq_len(nrow(df)), function(r) {
    vals <- vapply(cols, function(cn) esc(df[r, cn]), character(1))
    paste(vals, collapse = " & ")
  }, character(1))

  lines <- c(
    "\\begin{table}[htbp]",
    "\\centering",
    sprintf("\\caption{%s}", caption),
    sprintf("\\label{%s}", label),
    sprintf("\\begin{tabular}{%s}", col_spec),
    "\\toprule",
    paste0(header, " \\\\"),
    "\\midrule",
    paste0(body, " \\\\"),
    "\\bottomrule",
    "\\end{tabular}",
    sprintf("\\\\[2pt]\\footnotesize{Provenance run ID: \\texttt{%s}.}", if (nzchar(run_id)) run_id else "unspecified"),
    "\\end{table}"
  )
  writeLines(lines, out_path, useBytes = TRUE)
  invisible(out_path)
}
