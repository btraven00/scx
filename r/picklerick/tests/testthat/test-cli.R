# The scx CLI fallback (used when the native binding is not loaded) and how
# the binary is found. A fake scx records its arguments instead of running.

fake_scx <- function(status = 0L) {
  bin <- tempfile("scx")
  log <- paste0(bin, ".args")
  writeLines(c("#!/bin/sh", sprintf("printf '%%s\\n' \"$@\" > '%s'", log),
               sprintf("exit %d", status)), bin)
  Sys.chmod(bin, "755")
  list(bin = bin, args = function() readLines(log))
}

# Runs `code` with .scx_binary() resolving to `bin`.
with_scx <- function(bin, code) {
  env <- picklerick:::.pkg_env
  old <- env$scx_bin
  env$scx_bin <- bin
  on.exit(env$scx_bin <- old)
  code
}

test_that("the CLI fallback passes every option to scx convert", {
  skip_on_os("windows")
  f <- fake_scx()
  w <- picklerick:::.where_pairs(list(cell_type = c("B", "T"), flag = TRUE))
  with_scx(f$bin, picklerick:::.convert_via_cli(
    "in.h5ad", "out.h5ad", 100L, "f64", "RNA", "data", w))
  expect_identical(f$args(), c(
    "convert", "in.h5ad", "out.h5ad", "--chunk-size", "100", "--dtype", "f64",
    "--assay", "RNA", "--layer", "data",
    "--where", "cell_type=B", "--where", "cell_type=T", "--where", "flag=True"
  ))

  # No assay, no filter: neither flag is passed.
  with_scx(f$bin, picklerick:::.convert_via_cli(
    "in.h5ad", "out.h5ad", 5000L, "f32", NULL, "counts"))
  expect_false(any(c("--assay", "--where") %in% f$args()))
})

test_that("the CLI fallback reports a failing scx", {
  skip_on_os("windows")
  f <- fake_scx(status = 3L)
  expect_error(
    with_scx(f$bin, picklerick:::.convert_via_cli(
      "in.h5ad", "out.h5ad", 1L, "f32", NULL, "counts")),
    "scx convert failed \\(exit 3\\)"
  )
})

test_that("`where` must be a named list; NA values are dropped", {
  for (bad in list(c(a = "x"), list("x"), list(a = "x", "y"))) {
    expect_error(picklerick:::.where_pairs(bad), "named list")
  }
  w <- picklerick:::.where_pairs(list(a = c("x", NA), b = c(FALSE, NA)))
  expect_identical(w, list(cols = c("a", "b"), values = c("x", "False")))
})

test_that("a `where` column of only NA is an error, not every cell", {
  # Was passed to the engine as logical(0): "Expected Strings got Logicals".
  expect_error(picklerick:::.where_pairs(list(a = "x", flag = NA)),
               "no non-NA value for flag")
  expect_error(convert(tiny("tiny.h5ad"), tempfile(fileext = ".h5ad"),
                       where = list(flag = NA)), "NA never matches")
})

test_that("the scx binary is found by option, then env var, then PATH", {
  resolve <- picklerick:::.resolve_scx_binary
  old_opt <- options(picklerick.scx_binary = NULL)
  old_env <- Sys.getenv(c("PICKLERICK_SCX", "PATH"))
  on.exit({
    options(old_opt)
    do.call(Sys.setenv, as.list(old_env))
  })

  Sys.setenv(PICKLERICK_SCX = "", PATH = tempfile("empty"))
  expect_warning(expect_null(resolve()), "scx binary not found")
  expect_null(resolve(warn = FALSE))
  expect_error(suppressWarnings(with_scx(NULL, picklerick:::.scx_binary())),
               "scx binary not found")

  Sys.setenv(PICKLERICK_SCX = "/from/env")
  expect_identical(resolve(), "/from/env")
  options(picklerick.scx_binary = "/from/option")
  expect_identical(resolve(), "/from/option")
})
