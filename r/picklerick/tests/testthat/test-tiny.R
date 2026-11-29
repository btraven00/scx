# The tiny fixtures (tests/fixtures/tiny/ in the scx repo): one 6-cell x
# 5-gene dataset in every input format, described by expected.json and written
# by scripts/make_tiny_fixtures.py. They are tracked in git, so these tests run
# in CI without generated golden data.
#
# Tests that start with skip("bug: ...") document known bugs; drop the skip
# when fixing them.

tiny <- function(name) {
  p <- file.path(SCX_ROOT, "tests", "fixtures", "tiny", name)
  skip_if_no_fixture(p)
  p
}

expected <- function() jsonlite::fromJSON(tiny("expected.json"))

test_that("read_h5ad returns X, names and embeddings of the tiny h5ad", {
  skip_if_not_installed("SingleCellExperiment")
  e <- expected()
  sce <- read_h5ad(tiny("tiny.h5ad"))
  expect_identical(dim(sce), c(5L, 6L))
  expect_identical(colnames(sce), e$obs_names)
  expect_identical(rownames(sce), e$var_names)
  x <- as.matrix(SummarizedExperiment::assay(sce, 1))
  expect_equal(unname(x), t(e$X))
  expect_equal(unname(SingleCellExperiment::reducedDim(sce, "X_pca")), e$obsm$X_pca,
               tolerance = 1e-6)
  expect_identical(SummarizedExperiment::rowData(sce)$gene_symbol, e$var$gene_symbol$values)
})

test_that("inspect reports format and shape of the 10x and MTX fixtures", {
  for (f in c("tiny_10x.h5", "tiny_mtx")) {
    i <- inspect(tiny(f))
    expect_identical(c(i$n_obs, i$n_vars), c(6L, 5L), info = f)
  }
})

test_that("inspect returns nnz as a double, which does not wrap past 2^31", {
  i <- inspect(tiny("tiny_10x.h5"))
  expect_type(i$x_stats$nnz, "double")
  expect_identical(i$x_stats$nnz, as.double(sum(expected()$counts != 0)))
  expect_type(inspect(tiny("tiny.h5ad"))$layers$nnz, "double")
})

test_that("convert to h5ad round-trips the matrix", {
  skip_if_not_installed("SingleCellExperiment")
  out <- tempfile(fileext = ".h5ad")
  on.exit(unlink(out))
  convert(tiny("tiny_10x.h5"), out)
  back <- read_h5ad(out)
  expect_equal(unname(as.matrix(SummarizedExperiment::assay(back, 1))), t(expected()$counts))
  expect_identical(colnames(back), expected()$obs_names)
})

test_that("X and a `counts` layer get distinct assay names", {
  skip("bug: X is always named 'counts', so a 'counts' layer duplicates the name")
  sce <- read_h5ad(tiny("tiny.h5ad"))
  expect_false(anyDuplicated(SummarizedExperiment::assayNames(sce)) > 0)
})

test_that("a categorical NA reads as NA", {
  skip("bug: NA code -1 becomes an out-of-range factor code ('malformed factor')")
  sce <- read_h5ad(tiny("tiny.h5ad"))
  expect_identical(as.character(sce$cell_type), expected()$obs$cell_type$values)
})

test_that("convert writes H5Seurat when the output ends in .h5seurat", {
  skip("bug: R convert() always writes H5AD")
  out <- tempfile(fileext = ".h5seurat")
  on.exit(unlink(out))
  convert(tiny("tiny.h5ad"), out)
  expect_match(inspect(out)$format, "H5Seurat")
})

test_that("write_h5ad(slot = 'layers/counts') leaves X absent and reads back", {
  skip_if_not_installed("SingleCellExperiment")
  skip_if_not_installed("rhdf5")
  sce <- read_h5ad(tiny("tiny.h5ad"))
  out <- tempfile(fileext = ".h5ad")
  on.exit(unlink(out))
  write_h5ad(sce, out, assay = 1, slot = "layers/counts")
  objs <- rhdf5::h5ls(out, recursive = 1)$name
  expect_false("X" %in% objs)
  expect_true("layers" %in% objs)
  back <- read_h5ad(out)
  expect_equal(unname(as.matrix(SummarizedExperiment::assay(back, 1))),
               unname(as.matrix(SummarizedExperiment::assay(sce, 1))))
  expect_error(write_h5ad(sce, out, assay = 1, slot = "counts"), "layers/<name>")
})

test_that("X is named 'X' when a layer is already called 'counts'", {
  skip_if_not_installed("SingleCellExperiment")
  e <- expected()
  sce <- read_h5ad(tiny("tiny.h5ad"))
  expect_identical(SummarizedExperiment::assayNames(sce), c("X", "counts"))
  expect_equal(unname(as.matrix(SummarizedExperiment::assay(sce, "X"))), t(e$X))
  # A file without a counts layer keeps the conventional name.
  expect_identical(SummarizedExperiment::assayNames(read_h5ad(tiny("tiny_10x.h5"))), "counts")
})

# Regression: lazy mode attached only X, so with a `counts` layer (X is then
# the `X` assay) `counts(sce)` worked eager but failed lazy.
test_that("read_h5ad(lazy = TRUE) attaches layers, so counts() works as when eager", {
  skip_if_not_installed("SingleCellExperiment")
  path <- tiny("tiny.h5ad")
  lazy <- read_h5ad(path, lazy = TRUE)
  eager <- read_h5ad(path)
  expect_identical(SummarizedExperiment::assayNames(lazy),
                   SummarizedExperiment::assayNames(eager))
  cl <- SingleCellExperiment::counts(lazy)
  expect_true(methods::is(cl, "DelayedMatrix"))
  expect_equal(as.matrix(cl), as.matrix(SingleCellExperiment::counts(eager)))
  # The filter from the vignette, without realising the matrix.
  keep <- MatrixGenerics::rowSums(cl > 0) > 0
  expect_identical(keep, MatrixGenerics::rowSums(SingleCellExperiment::counts(eager) > 0) > 0)
  expect_true(methods::is(SingleCellExperiment::counts(lazy[keep, ]), "DelayedMatrix"))
})


# cell_type is B T NA B NK T: B or T keeps cells 1, 2, 4 and 6 (1-based).
test_that("convert(where = ) writes only the matching cells", {
  skip_if_not_installed("SingleCellExperiment")
  e <- expected()
  out <- tempfile(fileext = ".h5ad")
  on.exit(unlink(out))
  tiny("tiny.h5ad") |> convert(out, where = list(cell_type = c("B", "T")))
  keep <- c(1L, 2L, 4L, 6L)
  back <- read_h5ad(out)
  expect_identical(colnames(back), e$obs_names[keep])
  expect_identical(rownames(back), e$var_names)
  expect_equal(unname(as.matrix(SummarizedExperiment::assay(back, "X"))), t(e$X)[, keep])
  expect_identical(dim(SingleCellExperiment::reducedDim(back, "X_pca")), c(4L, ncol(e$obsm$X_pca)))
  # obsp is restricted to the kept cells on both axes.
  expect_identical(dim(SingleCellExperiment::colPair(back, "connectivities", asSparse = TRUE)), c(4L, 4L))

  # Columns AND; a logical matches as True/False.
  out2 <- tempfile(fileext = ".h5ad")
  on.exit(unlink(out2), add = TRUE)
  convert(tiny("tiny.h5ad"), out2, where = list(cell_type = "B", is_doublet = FALSE))
  expect_identical(colnames(read_h5ad(out2)), e$obs_names[c(1L, 4L)])
})

test_that("convert(where = ) with no match writes 0 cells; an unknown column errors", {
  out <- tempfile(fileext = ".h5ad")
  on.exit(unlink(out))
  convert(tiny("tiny.h5ad"), out, where = list(cell_type = "nope"))
  expect_identical(inspect(out)$n_obs, 0L)
  expect_error(convert(tiny("tiny.h5ad"), out, where = list(celltype = "B")), "celltype")
  expect_error(convert(tiny("tiny.h5ad"), out, where = list("B")), "named list")
})
