if (requireNamespace("testthat", quietly = TRUE)) {
  testthat::test_that("rtippingtrace standalone certification passes", {
    source("run_tests.R", local = TRUE)
    testthat::expect_true(TRUE)
  })
}
