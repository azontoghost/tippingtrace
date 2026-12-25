# Canonical Parquet Contract, Python pyarrow fallback bridge, and JSON manifest ledger

.tt_find_python <- function() {
  py <- Sys.which("python")
  if (nzchar(py)) return(py)
  win_py <- "C:/Users/asuma/AppData/Local/Programs/Python/Python310/python.exe"
  if (file.exists(win_py)) return(win_py)
  ""
}

.tt_contract_spec <- function(artifact_type) {
  specs <- list(
    panel_compound = c(
      "unit_id", "time_id", "region_id", "y", "shock_1", "shock_2",
      "compound_index", "state_var", "fragility_index", "origin_shock",
      "vuln_tier", "missing_flag", "run_id"
    ),
    weights_sparse = c("source_id", "target_id", "weight", "edge_type", "run_id"),
    irf_regimes = c(
      "horizon", "regime", "estimate", "se", "ci_low", "ci_high",
      "p_value", "n_obs", "estimator", "language", "run_id"
    ),
    coef_diagnostics = c(
      "model", "term", "estimate", "se", "t_stat", "p_value", "n_obs",
      "vcov_type", "first_stage_f", "weak_iv_flag", "spatial_confound_flag",
      "collider_risk_flag", "conservation_residual", "language", "run_id"
    )
  )
  if (!artifact_type %in% names(specs)) {
    stop(sprintf("Unknown artifact_type '%s'", artifact_type))
  }
  specs[[artifact_type]]
}

#' Validate a data.frame against the tippingtrace Parquet contract
tt_validate_contract <- function(df, artifact_type) {
  req_cols <- .tt_contract_spec(artifact_type)
  missing <- setdiff(req_cols, names(df))
  if (length(missing) > 0) {
    stop(sprintf("Artifact '%s' missing required columns: %s", artifact_type, paste(missing, collapse = ", ")))
  }
  out <- as.data.frame(df, stringsAsFactors = FALSE)
  str_cols <- intersect(c("unit_id", "region_id", "source_id", "target_id", "edge_type",
                          "regime", "estimator", "language", "run_id", "model", "term", "vcov_type"), names(out))
  for (sc in str_cols) out[[sc]] <- as.character(out[[sc]])

  int_cols <- intersect(c("time_id", "vuln_tier", "missing_flag", "horizon", "n_obs",
                          "weak_iv_flag", "spatial_confound_flag", "collider_risk_flag"), names(out))
  for (ic in int_cols) out[[ic]] <- as.integer(out[[ic]])

  num_cols <- intersect(c("y", "shock_1", "shock_2", "compound_index", "state_var", "fragility_index",
                          "origin_shock", "weight", "estimate", "se", "ci_low", "ci_high", "p_value",
                          "t_stat", "first_stage_f", "conservation_residual"), names(out))
  for (nc in num_cols) out[[nc]] <- as.numeric(out[[nc]])
  out
}

#' Read a contract Parquet file (uses arrow if installed, otherwise Python pyarrow bridge)
tt_read_parquet <- function(path, artifact_type = NULL) {
  if (!file.exists(path)) stop(sprintf("File not found: %s", path))
  if (requireNamespace("arrow", quietly = TRUE)) {
    df <- as.data.frame(arrow::read_parquet(path))
  } else {
    py <- .tt_find_python()
    if (!nzchar(py)) stop("Neither R 'arrow' nor Python 'pyarrow' is available.")
    tmp_csv <- tempfile(fileext = ".csv")
    on.exit(unlink(tmp_csv), add = TRUE)
    code <- sprintf(
      "import pyarrow.parquet as pq; pq.read_table(r'%s').to_pandas().to_csv(r'%s', index=False)",
      normalizePath(path, winslash = "/", mustWork = TRUE),
      normalizePath(tmp_csv, winslash = "/", mustWork = FALSE)
    )
    status <- system2(py, args = c("-c", shQuote(code)), stdout = FALSE, stderr = FALSE)
    if (status != 0 || !file.exists(tmp_csv)) {
      stop("Python pyarrow Parquet bridge failed while reading ", path)
    }
    df <- utils::read.csv(tmp_csv, stringsAsFactors = FALSE)
  }
  if (!is.null(artifact_type)) {
    df <- tt_validate_contract(df, artifact_type)
  }
  df
}

#' Write a validated contract Parquet file (uses arrow if installed, otherwise Python pyarrow bridge)
tt_write_parquet <- function(df, path, artifact_type, metadata = list()) {
  validated <- tt_validate_contract(df, artifact_type)
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  run_id_val <- if ("run_id" %in% names(validated) && nrow(validated) > 0) as.character(validated$run_id[1]) else ""
  if (is.null(metadata$schema_version)) metadata$schema_version <- "1.0.0"
  if (is.null(metadata$run_id)) metadata$run_id <- run_id_val

  if (requireNamespace("arrow", quietly = TRUE)) {
    tbl <- arrow::as_arrow_table(validated)
    meta_list <- as.list(stats::setNames(as.character(unlist(metadata)), paste0("tippingtrace:", names(metadata))))
    tbl <- tbl$ReplaceSchemaMetadata(meta_list)
    arrow::write_parquet(tbl, path)
  } else {
    py <- .tt_find_python()
    if (!nzchar(py)) stop("Neither R 'arrow' nor Python 'pyarrow' is available.")
    tmp_csv <- tempfile(fileext = ".csv")
    on.exit(unlink(tmp_csv), add = TRUE)
    utils::write.csv(validated, tmp_csv, row.names = FALSE)
    meta_pairs <- paste(
      sprintf("b'tippingtrace:%s': b'%s'", names(metadata), as.character(unlist(metadata))),
      collapse = ", "
    )
    code <- paste0(
      "import pandas as pd, pyarrow as pa, pyarrow.parquet as pq; ",
      sprintf("df = pd.read_csv(r'%s'); ", normalizePath(tmp_csv, winslash = "/", mustWork = TRUE)),
      "tbl = pa.Table.from_pandas(df, preserve_index=False); ",
      "meta = dict(tbl.schema.metadata or {}); ",
      sprintf("meta.update({%s}); ", meta_pairs),
      "tbl = tbl.replace_schema_metadata(meta); ",
      sprintf("pq.write_table(tbl, r'%s', compression='snappy')", normalizePath(path, winslash = "/", mustWork = FALSE))
    )
    status <- system2(py, args = c("-c", shQuote(code)), stdout = FALSE, stderr = FALSE)
    if (status != 0) stop("Python pyarrow Parquet bridge failed while writing ", path)
  }
  invisible(path)
}

.tt_json_escape <- function(x) {
  x <- gsub("\\\\", "\\\\\\\\", as.character(x))
  gsub("\"", "\\\\\"", x)
}

#' Write or update a provenance manifest.json file
tt_write_manifest <- function(manifest_path, run_id, artifacts = list(), invariants = list(), command_log = list()) {
  dir.create(dirname(manifest_path), recursive = TRUE, showWarnings = FALSE)
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    payload <- list(
      run_id = run_id,
      schema_version = "1.0.0",
      timestamp_utc = format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC"),
      languages_executed = list("r"),
      package_versions = list(r = paste(R.version$major, R.version$minor, sep = ".")),
      random_seed = 2026L,
      artifacts = artifacts,
      invariants = invariants,
      command_log = command_log
    )
    jsonlite::write_json(payload, manifest_path, auto_unbox = TRUE, pretty = TRUE)
  } else {
    art_entries <- vapply(names(artifacts), function(nm) {
      p <- artifacts[[nm]]
      chk <- unname(tools::md5sum(p))
      sprintf('    "%s": {"path": "%s", "md5": "%s"}', .tt_json_escape(nm), .tt_json_escape(p), .tt_json_escape(chk))
    }, character(1))
    json_txt <- paste0(
      "{\n",
      sprintf('  "run_id": "%s",\n', .tt_json_escape(run_id)),
      '  "schema_version": "1.0.0",\n',
      sprintf('  "timestamp_utc": "%s",\n', format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")),
      '  "languages_executed": ["r"],\n',
      sprintf('  "package_versions": {"r": "%s.%s"},\n', R.version$major, R.version$minor),
      '  "random_seed": 2026,\n',
      '  "artifacts": {\n', paste(art_entries, collapse = ",\n"), "\n  },\n",
      '  "invariants": {},\n',
      '  "command_log": []\n',
      "}\n"
    )
    writeLines(json_txt, manifest_path, useBytes = TRUE)
  }
  invisible(manifest_path)
}

#' Verify manifest existence and run_id match
tt_verify_manifest <- function(manifest_path, expected_run_id = NULL) {
  if (!file.exists(manifest_path)) return(FALSE)
  txt <- paste(readLines(manifest_path, warn = FALSE), collapse = "\n")
  if (!is.null(expected_run_id) && nzchar(expected_run_id)) {
    return(grepl(expected_run_id, txt, fixed = TRUE))
  }
  grepl("schema_version", txt, fixed = TRUE)
}
