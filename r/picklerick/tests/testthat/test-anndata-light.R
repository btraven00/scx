# The light AnnData handle: read_h5ad(as = "AnnData").
#
# Why it exists: building a SingleCellExperiment costs a constant ~3.3 s of S4
# and Bioconductor namespace warm-up on this machine, whatever the dataset size
# (0.05 s vs 3.19 s at 1k cells; 3.72 s vs 7.09 s at 100k). That is not work
# proportional to the data and cannot be optimised inside the conversion, so it
# is deferred until someone asks for an SCE.

built <- function(a) ls(get(".cache", envir = a))

test_that("read_h5ad(as = 'AnnData') builds nothing until a field is touched", {
  e <- expected()
  a <- read_h5ad(tiny("tiny.h5ad"), as = "AnnData")

  expect_s3_class(a, "picklerick_anndata")
  # Shape and names come from the reader, so they must not build anything.
  expect_equal(c(a$n_obs, a$n_vars), c(6L, 5L))
  expect_equal(dim(a), c(5L, 6L)) # genes x cells, like an SCE
  expect_identical(dimnames(a), list(e$var_names, e$obs_names))
  expect_identical(a$obs_names, e$obs_names)
  expect_identical(a$var_names, e$var_names)
  expect_length(built(a), 0L)
  expect_output(print(a), "5 genes x 6 cells.*built: nothing yet")
})

test_that("fields are built on first access and cached afterwards", {
  e <- expected()
  a <- read_h5ad(tiny("tiny.h5ad"), as = "AnnData")

  obs <- a$obs
  expect_s3_class(obs, "data.frame")
  expect_identical(rownames(obs), e$obs_names)
  expect_true(all(names(e$obs) %in% names(obs)))
  expect_identical(built(a), "obs")
  expect_identical(a$obs, obs) # the cached object, not a rebuild

  expect_identical(a$var$gene_symbol, e$var$gene_symbol$values)

  # $X must work without anything else having loaded Matrix: resolving the
  # dgCMatrix class by bare name failed here, because new() looks it up in the
  # caller's topenv and only the SCE path had pulled Matrix in.
  x <- a$X
  expect_s4_class(x, "dgCMatrix")
  expect_equal(unname(as.matrix(x)), t(e$X), tolerance = 1e-6)

  expect_identical(names(a$obsm), "X_pca")
  expect_equal(unname(a$obsm$X_pca), e$obsm$X_pca, tolerance = 1e-6)
  expect_identical(rownames(a$obsm$X_pca), e$obs_names)

  expect_identical(names(a$layers), "counts")
  expect_equal(unname(as.matrix(a$layers$counts)), t(e$counts))

  expect_setequal(built(a), c("obs", "var", "X", "obsm", "layers"))
  expect_output(print(a), "obsm:.*X_pca.*layers: counts")
  # Other names fall through to the handle's own fields.
  expect_identical(a$.path, tiny("tiny.h5ad"))
})

test_that("as_sce() equals the direct SingleCellExperiment path", {
  skip_if_not_installed("SingleCellExperiment")
  input <- tiny("tiny.h5ad")

  converted <- as_sce(read_h5ad(input, as = "AnnData"))
  direct    <- read_h5ad(input, as = "SingleCellExperiment")
  expect_equal(converted, direct)
})

test_that("as_seurat() equals the direct Seurat path", {
  skip_if_not_installed("SeuratObject")
  input <- tiny("tiny.h5ad")

  converted <- as_seurat(read_h5ad(input, as = "AnnData"))
  direct    <- read_h5ad(input, as = "Seurat")
  expect_equal(dim(converted), dim(direct))
  expect_equal(dimnames(converted), dimnames(direct))
  expect_equal(converted[[]], direct[[]])
})

test_that("the light handle is cheaper than the SingleCellExperiment path", {
  skip_if_not_installed("SingleCellExperiment")
  # The golden pbmc3k: the gap is a constant, lost in noise on tiny data.
  input <- golden("pbmc3k_reference.h5ad")

  # Warm the S4 machinery first, so this measures the conversion and not
  # one-off namespace loading — the point is that a gap remains even then.
  invisible(read_h5ad(input, as = "SingleCellExperiment"))

  light <- system.time(read_h5ad(input, as = "AnnData"))[["elapsed"]]
  heavy <- system.time(read_h5ad(input, as = "SingleCellExperiment"))[["elapsed"]]
  expect_lt(light, heavy)
})
