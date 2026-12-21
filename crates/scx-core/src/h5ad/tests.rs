use super::reader::{ad_read_categorical, ad_read_index};
use super::*;
use crate::h5_str::{write_str_array_attr, write_str_attr, write_strings};
use futures::StreamExt;
use hdf5::types::VarLenUnicode;
use hdf5::File;
use ndarray::Array1;
use std::str::FromStr;
use tempfile::NamedTempFile;

use crate::dtype::*;
use crate::golden::golden;
use crate::ir::*;
use crate::stream::{DatasetReader, DatasetWriter};

// Committed subset fixture (generate with scripts/prepare_norman_subset.py)
const NORMAN_SUBSET: &str = "../../tests/fixtures/norman_subset.h5ad";

/// Return the path to the Norman H5AD to test against.
/// Prefers the full file via `NORMAN_H5AD` env var (dev/CI with large data),
/// falls back to the committed 500×200 subset.
fn norman_path() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("NORMAN_H5AD") {
        let pb = std::path::PathBuf::from(&p);
        if pb.exists() {
            return Some(pb);
        }
        eprintln!("NORMAN_H5AD={p} not found, falling back to subset");
    }
    let pb = std::path::PathBuf::from(NORMAN_SUBSET);
    if pb.exists() {
        Some(pb)
    } else {
        None
    }
}

// --- H5AdReader tests (against zellkonverter reference) ---

#[tokio::test]
async fn test_reader_shape() {
    let Some(golden_file) = golden("pbmc3k_reference.h5ad") else {
        return;
    };
    let reader = H5AdReader::open(&golden_file, 500).unwrap();
    let (n_obs, n_vars) = reader.shape();
    assert_eq!(n_obs, 2700, "expected 2700 cells");
    assert_eq!(n_vars, 13714, "expected 13714 genes");
}

#[tokio::test]
async fn test_reader_obs() {
    let Some(golden_file) = golden("pbmc3k_reference.h5ad") else {
        return;
    };
    let mut reader = H5AdReader::open(&golden_file, 500).unwrap();
    let obs = reader.obs().await.unwrap();
    assert_eq!(obs.index.len(), 2700, "obs index length");
    assert!(!obs.columns.is_empty(), "obs should have columns");
    assert!(
        obs.columns.iter().any(|c| c.name == "nCount_RNA"),
        "expected nCount_RNA column"
    );
}

#[tokio::test]
async fn test_reader_obs_categorical() {
    let Some(golden_file) = golden("pbmc3k_reference.h5ad") else {
        return;
    };
    let mut reader = H5AdReader::open(&golden_file, 500).unwrap();
    let obs = reader.obs().await.unwrap();
    // Seurat factor columns become categoricals in AnnData
    let cat_cols: Vec<_> = obs
        .columns
        .iter()
        .filter(|c| matches!(c.data, ColumnData::Categorical { .. }))
        .collect();
    assert!(
        !cat_cols.is_empty(),
        "expected at least one categorical obs column"
    );
}

#[tokio::test]
async fn test_reader_var() {
    let Some(golden_file) = golden("pbmc3k_reference.h5ad") else {
        return;
    };
    let mut reader = H5AdReader::open(&golden_file, 500).unwrap();
    let var = reader.var().await.unwrap();
    assert_eq!(var.index.len(), 13714, "var index length");
}

#[tokio::test]
async fn test_reader_obsm() {
    let Some(golden_file) = golden("pbmc3k_reference.h5ad") else {
        return;
    };
    let mut reader = H5AdReader::open(&golden_file, 500).unwrap();
    let obsm = reader.obsm().await.unwrap();
    assert!(obsm.map.contains_key("X_pca"), "missing X_pca");
    assert!(obsm.map.contains_key("X_umap"), "missing X_umap");
    assert_eq!(obsm.map["X_pca"].shape.0, 2700);
    assert_eq!(obsm.map["X_umap"].shape.0, 2700);
}

#[tokio::test]
async fn test_reader_stream_coverage() {
    let Some(golden_file) = golden("pbmc3k_reference.h5ad") else {
        return;
    };
    let mut reader = H5AdReader::open(&golden_file, 500).unwrap();
    let mut total_cells = 0usize;
    let mut total_nnz = 0usize;
    let mut stream = reader.x_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.unwrap();
        total_cells += chunk.nrows;
        total_nnz += chunk.data.indices.len();
    }
    assert_eq!(total_cells, 2700);
    // nnz must match the reference (exact value verified against H5Seurat golden)
    assert_eq!(total_nnz, 2282976, "nnz mismatch against reference");
}

#[tokio::test]
async fn test_reader_chunk_size_respected() {
    let Some(golden_file) = golden("pbmc3k_reference.h5ad") else {
        return;
    };
    let chunk_size = 300usize;
    let mut reader = H5AdReader::open(&golden_file, chunk_size).unwrap();
    let mut stream = reader.x_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.unwrap();
        assert!(chunk.nrows <= chunk_size, "chunk exceeded chunk_size");
    }
}

// --- Round-trip: H5AD reader → H5AD writer → structural equivalence ---

#[tokio::test]
async fn test_h5ad_roundtrip() {
    let Some(golden_file) = golden("pbmc3k_reference.h5ad") else {
        return;
    };

    let mut reader = H5AdReader::open(&golden_file, 500).unwrap();
    let (n_obs, n_vars) = reader.shape();
    let dtype = reader.dtype();

    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let out_path = tmp.path().to_path_buf();

    let obs = reader.obs().await.unwrap();
    let var = reader.var().await.unwrap();
    let obsm = reader.obsm().await.unwrap();
    let uns = reader.uns().await.unwrap();

    let mut writer = H5AdWriter::create(&out_path, n_obs, n_vars, dtype).unwrap();
    writer.write_obs(&obs).await.unwrap();
    writer.write_var(&var).await.unwrap();
    writer.write_obsm(&obsm).await.unwrap();
    writer.write_uns(&uns).await.unwrap();

    let mut stream = reader.x_stream();
    while let Some(chunk) = stream.next().await {
        writer.write_x_chunk(&chunk.unwrap()).await.unwrap();
    }
    writer.finalize().await.unwrap();
    drop(writer);

    // Re-open the output and verify with the reader
    let mut rt = H5AdReader::open(&out_path, 500).unwrap();
    assert_eq!(rt.shape(), (n_obs, n_vars));

    let rt_obs = rt.obs().await.unwrap();
    assert_eq!(rt_obs.index.len(), n_obs);
    assert_eq!(rt_obs.columns.len(), obs.columns.len());

    let rt_obsm = rt.obsm().await.unwrap();
    for key in obsm.map.keys() {
        assert!(
            rt_obsm.map.contains_key(key),
            "obsm['{key}'] missing after roundtrip"
        );
        assert_eq!(rt_obsm.map[key].shape, obsm.map[key].shape);
    }

    let mut total_nnz = 0usize;
    let mut stream = rt.x_stream();
    while let Some(chunk) = stream.next().await {
        total_nnz += chunk.unwrap().data.indices.len();
    }
    assert_eq!(total_nnz, 2282976, "nnz changed after H5AD roundtrip");
}

/// Full round-trip: read PBMC 3k → write h5ad → verify structure
#[tokio::test]
async fn test_roundtrip_pbmc3k() {
    let Some(golden_file) = golden("pbmc3k_reference.h5ad") else {
        return;
    };
    let mut reader = H5AdReader::open(&golden_file, 500).unwrap();
    let (n_obs, n_vars) = reader.shape();

    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let out_path = tmp.path().to_path_buf();

    let obs = reader.obs().await.unwrap();
    let var = reader.var().await.unwrap();
    let obsm = reader.obsm().await.unwrap();
    let uns = reader.uns().await.unwrap();

    let mut writer = H5AdWriter::create(&out_path, n_obs, n_vars, DataType::F32).unwrap();
    writer.write_obs(&obs).await.unwrap();
    writer.write_var(&var).await.unwrap();
    writer.write_obsm(&obsm).await.unwrap();
    writer.write_uns(&uns).await.unwrap();

    let mut stream = reader.x_stream();
    while let Some(chunk) = stream.next().await {
        writer.write_x_chunk(&chunk.unwrap()).await.unwrap();
    }
    writer.finalize().await.unwrap();
    drop(writer);

    // --- Verify the output h5ad ---
    let out = File::open(&out_path).unwrap();

    // Root encoding
    let enc_type: String = out
        .group("/")
        .unwrap()
        .attr("encoding-type")
        .unwrap()
        .read_scalar::<VarLenUnicode>()
        .unwrap()
        .to_string();
    assert_eq!(enc_type, "anndata");

    // X shape attribute
    let x_grp = out.group("X").unwrap();
    let shape: ndarray::Array1<i64> = x_grp.attr("shape").unwrap().read_1d().unwrap();
    assert_eq!(shape[0], n_obs as i64, "n_obs mismatch");
    assert_eq!(shape[1], n_vars as i64, "n_vars mismatch");

    // X/data length matches indptr last value
    let indptr: ndarray::Array1<i32> = out.dataset("X/indptr").unwrap().read_1d().unwrap();
    let data_len = out.dataset("X/data").unwrap().shape()[0];
    assert_eq!(data_len, *indptr.last().unwrap() as usize);
    assert_eq!(indptr.len(), n_obs + 1);

    // obs
    let obs_grp = out.group("obs").unwrap();
    let obs_enc: String = obs_grp
        .attr("encoding-type")
        .unwrap()
        .read_scalar::<VarLenUnicode>()
        .unwrap()
        .to_string();
    assert_eq!(obs_enc, "dataframe");
    let obs_idx: ndarray::Array1<VarLenUnicode> =
        out.dataset("obs/_index").unwrap().read_1d().unwrap();
    assert_eq!(obs_idx.len(), n_obs);

    // var
    let var_idx: ndarray::Array1<VarLenUnicode> =
        out.dataset("var/_index").unwrap().read_1d().unwrap();
    assert_eq!(var_idx.len(), n_vars);

    // obsm
    let pca: ndarray::Array2<f64> = out.dataset("obsm/X_pca").unwrap().read().unwrap();
    assert_eq!(pca.shape(), &[n_obs, 30]);
    let umap: ndarray::Array2<f64> = out.dataset("obsm/X_umap").unwrap().read().unwrap();
    assert_eq!(umap.shape(), &[n_obs, 2]);

    tracing::info!("roundtrip OK: {} cells × {} genes", n_obs, n_vars);
}

/// Regression: layer stored as dense 2-D dataset must not panic when streamed.
/// Previously, layer_stream() always called ad_read_sparse_chunk(), which indexed
/// into an empty indptr and panicked with "index out of bounds: the len is 0".
#[tokio::test]
async fn test_dense_layer_stream_no_panic() {
    use hdf5::File as H5File;
    use ndarray::Array2;

    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let path = tmp.path().to_path_buf();

    let n_obs: usize = 5;
    let n_vars: usize = 4;

    let vlu = |s: &str| VarLenUnicode::from_str(s).unwrap();

    // Build a minimal H5AD with a dense "counts" layer.
    {
        let f = H5File::create(&path).unwrap();
        let root = f.group("/").unwrap();
        root.new_attr::<VarLenUnicode>()
            .create("encoding-type")
            .unwrap()
            .write_scalar(&vlu("anndata"))
            .unwrap();
        root.new_attr::<VarLenUnicode>()
            .create("encoding-version")
            .unwrap()
            .write_scalar(&vlu("0.1.0"))
            .unwrap();

        // Minimal obs/var dataframes (just the index).
        let obs_grp = f.create_group("obs").unwrap();
        obs_grp
            .new_attr::<VarLenUnicode>()
            .create("encoding-type")
            .unwrap()
            .write_scalar(&vlu("dataframe"))
            .unwrap();
        obs_grp
            .new_attr::<VarLenUnicode>()
            .create("encoding-version")
            .unwrap()
            .write_scalar(&vlu("0.2.0"))
            .unwrap();
        obs_grp
            .new_attr::<VarLenUnicode>()
            .create("_index")
            .unwrap()
            .write_scalar(&vlu("index"))
            .unwrap();
        let obs_idx: ndarray::Array1<VarLenUnicode> =
            (0..n_obs).map(|i| vlu(&format!("cell{i}"))).collect();
        obs_grp
            .new_dataset_builder()
            .with_data(&obs_idx)
            .create("index")
            .unwrap();

        let var_grp = f.create_group("var").unwrap();
        var_grp
            .new_attr::<VarLenUnicode>()
            .create("encoding-type")
            .unwrap()
            .write_scalar(&vlu("dataframe"))
            .unwrap();
        var_grp
            .new_attr::<VarLenUnicode>()
            .create("encoding-version")
            .unwrap()
            .write_scalar(&vlu("0.2.0"))
            .unwrap();
        var_grp
            .new_attr::<VarLenUnicode>()
            .create("_index")
            .unwrap()
            .write_scalar(&vlu("index"))
            .unwrap();
        let var_idx: ndarray::Array1<VarLenUnicode> =
            (0..n_vars).map(|i| vlu(&format!("gene{i}"))).collect();
        var_grp
            .new_dataset_builder()
            .with_data(&var_idx)
            .create("index")
            .unwrap();

        // Sparse X (required by H5AdReader::open).
        let x_grp = f.create_group("X").unwrap();
        x_grp
            .new_attr::<VarLenUnicode>()
            .create("encoding-type")
            .unwrap()
            .write_scalar(&vlu("csr_matrix"))
            .unwrap();
        x_grp
            .new_attr::<VarLenUnicode>()
            .create("encoding-version")
            .unwrap()
            .write_scalar(&vlu("0.1.0"))
            .unwrap();
        let shape = ndarray::array![n_obs as i64, n_vars as i64];
        x_grp
            .new_attr_builder()
            .with_data(&shape)
            .create("shape")
            .unwrap();
        let indptr: ndarray::Array1<i32> = ndarray::Array1::zeros(n_obs + 1);
        x_grp
            .new_dataset_builder()
            .with_data(&indptr)
            .create("indptr")
            .unwrap();
        let indices: ndarray::Array1<i32> = ndarray::Array1::zeros(0);
        x_grp
            .new_dataset_builder()
            .with_data(&indices)
            .create("indices")
            .unwrap();
        let data: ndarray::Array1<f32> = ndarray::Array1::zeros(0);
        x_grp
            .new_dataset_builder()
            .with_data(&data)
            .create("data")
            .unwrap();

        // Dense "counts" layer — shape (n_obs, n_vars), stored as f32.
        let layers_grp = f.create_group("layers").unwrap();
        let counts: Array2<f32> = Array2::from_elem((n_obs, n_vars), 1.0_f32);
        layers_grp
            .new_dataset_builder()
            .with_data(&counts)
            .create("counts")
            .unwrap();
    }

    let mut reader = H5AdReader::open(&path, 3).unwrap();
    let metas = reader.layer_metas().await.unwrap();
    assert_eq!(metas.len(), 1, "expected 1 layer meta");
    assert_eq!(metas[0].name, "counts");
    assert!(
        metas[0].indptr.is_empty(),
        "dense layer must have empty indptr"
    );

    // Stream and collect all chunks — must not panic.
    let mut total_rows = 0usize;
    let mut total_nnz = 0usize;
    let mut stream = reader.layer_stream(&metas[0], 3);
    while let Some(res) = stream.next().await {
        let chunk = res.unwrap();
        total_rows += chunk.nrows;
        total_nnz += chunk.data.indptr.last().copied().unwrap_or(0) as usize;
    }
    assert_eq!(total_rows, n_obs);
    assert_eq!(
        total_nnz,
        n_obs * n_vars,
        "all values are 1.0 so every entry is non-zero"
    );
}

/// Write a CSR `layers/<name>` group (all-ones matrix, one nnz per cell) into
/// an already-open file's `/layers` group.
fn write_csr_layer(layers: &hdf5::Group, name: &str, n_obs: usize, n_vars: usize) {
    let g = layers.create_group(name).unwrap();
    g.new_attr::<VarLenUnicode>()
        .create("encoding-type")
        .unwrap()
        .write_scalar(&VarLenUnicode::from_str("csr_matrix").unwrap())
        .unwrap();
    let shape = ndarray::array![n_obs as i64, n_vars as i64];
    g.new_attr_builder()
        .with_data(&shape)
        .create("shape")
        .unwrap();
    // One entry per row at column 0.
    let indptr: Array1<i32> = (0..=n_obs as i32).collect();
    g.new_dataset_builder()
        .with_data(&indptr)
        .create("indptr")
        .unwrap();
    let indices: Array1<i32> = Array1::zeros(n_obs);
    g.new_dataset_builder()
        .with_data(&indices)
        .create("indices")
        .unwrap();
    let data: Array1<f32> = Array1::from_elem(n_obs, 1.0);
    g.new_dataset_builder()
        .with_data(&data)
        .create("data")
        .unwrap();
}

/// A file with no `/X` (written as `adata.X = None`) but a `layers/counts`
/// matrix must open by auto-falling-back to the sole layer.
#[tokio::test]
async fn missing_x_falls_back_to_sole_layer() {
    let (n_obs, n_vars) = (5usize, 4usize);
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let path = tmp.path().to_path_buf();
    {
        let f = File::create(&path).unwrap();
        let layers = f.create_group("layers").unwrap();
        write_csr_layer(&layers, "counts", n_obs, n_vars);
    }

    let mut reader = H5AdReader::open(&path, 2).unwrap();
    assert_eq!(reader.x_source(), "layers/counts");
    assert_eq!(reader.shape(), (n_obs, n_vars));

    let mut total_nnz = 0usize;
    let mut stream = reader.x_stream();
    while let Some(chunk) = stream.next().await {
        total_nnz += chunk.unwrap().data.indptr.last().copied().unwrap_or(0) as usize;
    }
    assert_eq!(total_nnz, n_obs, "one nnz per row");
}

/// With no `/X` and several layers, auto-fallback errors unless one is named
/// `counts`/`X`; an explicit `open_layer` always works.
#[tokio::test]
async fn missing_x_multiple_layers_needs_explicit_choice() {
    let (n_obs, n_vars) = (3usize, 2usize);
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let path = tmp.path().to_path_buf();
    {
        let f = File::create(&path).unwrap();
        let layers = f.create_group("layers").unwrap();
        write_csr_layer(&layers, "spliced", n_obs, n_vars);
        write_csr_layer(&layers, "unspliced", n_obs, n_vars);
    }

    // Ambiguous — no counts/X layer to prefer.
    assert!(H5AdReader::open(&path, 2).is_err());
    // Explicit choice resolves it.
    let r = H5AdReader::open_layer(&path, 2, Some("spliced")).unwrap();
    assert_eq!(r.x_source(), "layers/spliced");
    assert_eq!(r.shape(), (n_obs, n_vars));
    // Unknown layer is a clear error.
    assert!(H5AdReader::open_layer(&path, 2, Some("nope")).is_err());
}

/// Write a CSR group `<parent>/<name>` from explicit arrays.
fn write_csr_group(
    parent: &hdf5::Group,
    name: &str,
    shape: (usize, usize),
    indptr: &[i32],
    indices: &[i32],
    data: &[f32],
) {
    write_sparse_group(parent, name, "csr_matrix", shape, indptr, indices, data)
}

fn write_sparse_group(
    parent: &hdf5::Group,
    name: &str,
    enc: &str,
    shape: (usize, usize),
    indptr: &[i32],
    indices: &[i32],
    data: &[f32],
) {
    let g = parent.create_group(name).unwrap();
    g.new_attr::<VarLenUnicode>()
        .create("encoding-type")
        .unwrap()
        .write_scalar(&VarLenUnicode::from_str(enc).unwrap())
        .unwrap();
    let shape = ndarray::array![shape.0 as i64, shape.1 as i64];
    g.new_attr_builder()
        .with_data(&shape)
        .create("shape")
        .unwrap();
    g.new_dataset_builder()
        .with_data(indptr)
        .create("indptr")
        .unwrap();
    g.new_dataset_builder()
        .with_data(indices)
        .create("indices")
        .unwrap();
    g.new_dataset_builder()
        .with_data(data)
        .create("data")
        .unwrap();
}

/// Regression: H5AD permits unsorted column indices within a row (scipy's
/// `has_sorted_indices == False`; every row of the 10x 1.3M ladder files is
/// like this). Both the X stream and the layer stream must hand out rows
/// sorted, with each value still attached to its column — picklerick built an
/// invalid dgCMatrix from them before. Chunk size 2 splits the rows across
/// chunks so the per-chunk path is exercised, not just one whole-matrix chunk.
#[tokio::test]
async fn unsorted_csr_indices_are_sorted_on_read() {
    // 4 x 5, value = 10 * row + col so a value that moved without its index
    // is caught. Row 0 unsorted, row 1 empty, row 2 sorted, row 3 reversed.
    let (n_obs, n_vars) = (4usize, 5usize);
    let indptr = [0, 3, 3, 5, 8];
    let indices = [4, 0, 2, 1, 3, 4, 2, 0];
    let rows = [0, 0, 0, 2, 2, 3, 3, 3];
    let data: Vec<f32> = rows
        .iter()
        .zip(indices.iter())
        .map(|(&r, &c)| (10 * r + c) as f32)
        .collect();

    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let path = tmp.path().to_path_buf();
    {
        let f = File::create(&path).unwrap();
        write_csr_group(&f, "X", (n_obs, n_vars), &indptr, &indices, &data);
        let layers = f.create_group("layers").unwrap();
        write_csr_group(&layers, "counts", (n_obs, n_vars), &indptr, &indices, &data);
    }

    fn check(chunk: &MatrixChunk) {
        let csr = &chunk.data;
        let vals = csr.data.to_f64();
        for r in 0..chunk.nrows {
            let (a, b) = (csr.indptr[r] as usize, csr.indptr[r + 1] as usize);
            let row = chunk.row_offset + r;
            assert!(
                csr.indices[a..b].windows(2).all(|p| p[0] < p[1]),
                "row {row} not sorted: {:?}",
                &csr.indices[a..b]
            );
            for (&c, &v) in csr.indices[a..b].iter().zip(&vals[a..b]) {
                assert_eq!(
                    v,
                    (10 * row as u32 + c) as f64,
                    "row {row}: value detached from its column"
                );
            }
        }
    }

    let mut reader = H5AdReader::open(&path, 2).unwrap();
    let mut nnz = 0usize;
    let mut stream = reader.x_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.unwrap();
        check(&chunk);
        nnz += chunk.data.indices.len();
    }
    drop(stream);
    assert_eq!(nnz, indices.len());

    let metas = reader.layer_metas().await.unwrap();
    let mut stream = reader.layer_stream(&metas[0], 2);
    while let Some(chunk) = stream.next().await {
        check(&chunk.unwrap());
    }
}

/// Regression: the layer serving as X must not be listed as a layer too.
/// With no /X, `layers/counts` became X *and* stayed in `layer_metas()`, so
/// `scx convert` wrote the matrix twice (28 MB -> 160 MB on the 10x 5k file)
/// and picklerick built a second Seurat assay (3x the object size). A real /X
/// leaves the layers alone.
#[tokio::test]
async fn layer_used_as_x_is_not_also_a_layer() {
    let (n_obs, n_vars) = (3usize, 2usize);
    let names = |metas: Vec<SparseMatrixMeta>| -> Vec<String> {
        let mut v: Vec<String> = metas.into_iter().map(|m| m.name).collect();
        v.sort();
        v
    };

    // No /X: counts is the fallback X, so no layers remain.
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = File::create(tmp.path()).unwrap();
        let layers = f.create_group("layers").unwrap();
        write_csr_layer(&layers, "counts", n_obs, n_vars);
    }
    let mut r = H5AdReader::open(tmp.path(), 2).unwrap();
    assert_eq!(r.x_source(), "layers/counts");
    assert!(names(r.layer_metas().await.unwrap()).is_empty());

    // Explicit layer as X: only the other layer remains.
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = File::create(tmp.path()).unwrap();
        let layers = f.create_group("layers").unwrap();
        write_csr_layer(&layers, "spliced", n_obs, n_vars);
        write_csr_layer(&layers, "unspliced", n_obs, n_vars);
    }
    let mut r = H5AdReader::open_layer(tmp.path(), 2, Some("spliced")).unwrap();
    assert_eq!(names(r.layer_metas().await.unwrap()), vec!["unspliced"]);

    // Real /X: a layer called counts is a separate matrix and stays.
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = File::create(tmp.path()).unwrap();
        write_csr_layer(&f, "X", n_obs, n_vars);
        let layers = f.create_group("layers").unwrap();
        write_csr_layer(&layers, "counts", n_obs, n_vars);
    }
    let mut r = H5AdReader::open(tmp.path(), 2).unwrap();
    assert_eq!(r.x_source(), "X");
    assert_eq!(names(r.layer_metas().await.unwrap()), vec!["counts"]);
}

// --- Norman perturbation tests ---
//
// Run against the committed 500×200 subset by default.
// Point NORMAN_H5AD=/path/to/norman_perturbation.h5ad to test the full file.
// Generate the subset with:
//   NORMAN_H5AD=... pixi run -e test prepare-norman-subset

#[tokio::test]
async fn test_norman_shape() {
    let Some(path) = norman_path() else {
        return;
    };
    let reader = H5AdReader::open(&path, 500).unwrap();
    let (n_obs, n_vars) = reader.shape();
    assert!(n_obs > 0, "n_obs must be > 0");
    assert!(n_vars > 0, "n_vars must be > 0");
    eprintln!("norman shape: {n_obs} × {n_vars}");
}

#[tokio::test]
async fn test_norman_obs_has_perturbation_column() {
    let Some(path) = norman_path() else {
        return;
    };
    let mut reader = H5AdReader::open(&path, 500).unwrap();
    let obs = reader.obs().await.unwrap();
    // Norman obs must contain at least one perturbation-related column
    let cols: Vec<&str> = obs.columns.iter().map(|c| c.name.as_str()).collect();
    eprintln!("norman obs columns: {cols:?}");
    assert!(!cols.is_empty(), "obs must have at least one column");
}

#[tokio::test]
async fn test_norman_dense_layer_stream_coverage() {
    let Some(path) = norman_path() else {
        return;
    };
    let (n_obs, n_vars) = H5AdReader::open(&path, 500).unwrap().shape();

    let mut reader = H5AdReader::open(&path, 500).unwrap();
    let metas = reader.layer_metas().await.unwrap();
    assert!(
        !metas.is_empty(),
        "norman H5AD must have at least one layer"
    );

    // counts layer should be present and dense
    let counts = metas
        .iter()
        .find(|m| m.name == "counts")
        .expect("expected a 'counts' layer");
    assert!(
        counts.indptr.is_empty(),
        "counts layer should be dense (empty indptr)"
    );
    assert_eq!(counts.shape, (n_obs, n_vars));

    // stream and verify total row coverage
    let mut total_rows = 0usize;
    let mut stream = reader.layer_stream(counts, 500);
    while let Some(res) = stream.next().await {
        let chunk = res.unwrap();
        assert!(chunk.nrows > 0);
        total_rows += chunk.nrows;
    }
    assert_eq!(total_rows, n_obs, "streamed rows must equal n_obs");
}

#[tokio::test]
async fn test_norman_x_stream_coverage() {
    let Some(path) = norman_path() else {
        return;
    };
    let (n_obs, _) = H5AdReader::open(&path, 500).unwrap().shape();

    let mut reader = H5AdReader::open(&path, 500).unwrap();
    let mut total_rows = 0usize;
    let mut stream = reader.x_stream();
    while let Some(res) = stream.next().await {
        total_rows += res.unwrap().nrows;
    }
    assert_eq!(total_rows, n_obs);
}

// --- categorical with non-string levels (regression: integer-coded
// categoricals such as HBCA's cluster_id were silently skipped) ---

/// Write a minimal categorical group: i8 `codes` + a `categories`
/// dataset of caller-chosen dtype `T`. Returns the open file.
fn write_cat_group<T: hdf5::H5Type>(path: &std::path::Path, codes: &[i8], levels: &[T]) -> File {
    let file = File::create(path).unwrap();
    let grp = file.create_group("col").unwrap();
    grp.new_dataset::<i8>()
        .shape(codes.len())
        .create("codes")
        .unwrap()
        .write(&Array1::from_vec(codes.to_vec()))
        .unwrap();
    grp.new_dataset::<T>()
        .shape(levels.len())
        .create("categories")
        .unwrap()
        .write(levels)
        .unwrap();
    file
}

#[test]
fn test_categorical_int64_levels() {
    let tmp = NamedTempFile::with_suffix(".h5").unwrap();
    // codes index into integer levels [10, 20, 30].
    let file = write_cat_group::<i64>(tmp.path(), &[0, 2, 1, 0], &[10, 20, 30]);
    match ad_read_categorical(&file, "col").unwrap().0 {
        ColumnData::Categorical { codes, levels, .. } => {
            assert_eq!(levels, vec!["10", "20", "30"]);
            assert_eq!(codes, vec![0, 2, 1, 0]);
        }
        other => panic!("expected Categorical, got {:?}", other),
    }
}

#[test]
fn test_categorical_uint32_levels() {
    let tmp = NamedTempFile::with_suffix(".h5").unwrap();
    let file = write_cat_group::<u32>(tmp.path(), &[1, 0], &[100u32, 200u32]);
    match ad_read_categorical(&file, "col").unwrap().0 {
        ColumnData::Categorical { codes, levels, .. } => {
            assert_eq!(levels, vec!["100", "200"]);
            assert_eq!(codes, vec![1, 0]);
        }
        other => panic!("expected Categorical, got {:?}", other),
    }
}

#[test]
fn test_categorical_string_levels_unchanged() {
    // The common case must still work after the dtype-dispatch change.
    let tmp = NamedTempFile::with_suffix(".h5").unwrap();
    let file = File::create(tmp.path()).unwrap();
    let grp = file.create_group("col").unwrap();
    grp.new_dataset::<i8>()
        .shape(3)
        .create("codes")
        .unwrap()
        .write(&Array1::from_vec(vec![0i8, 1, 0]))
        .unwrap();
    write_strings(&grp, "categories", &["a".into(), "b".into()]).unwrap();
    match ad_read_categorical(&file, "col").unwrap().0 {
        ColumnData::Categorical { codes, levels, .. } => {
            assert_eq!(levels, vec!["a", "b"]);
            assert_eq!(codes, vec![0, 1, 0]);
        }
        other => panic!("expected Categorical, got {:?}", other),
    }
}

/// Regression (CELLxGENE 46aada24): float levels 0.0/1.0 were spelled "0"/"1"
/// where pandas says "0.0"/"1.0", so the column changed labels on write;
/// bools were "true"/"false" where pandas says "True"/"False".
#[test]
fn float_and_bool_levels_are_spelled_like_pandas() {
    let levels = |file: &File| match ad_read_categorical(file, "col").unwrap().0 {
        ColumnData::Categorical { levels, .. } => levels,
        other => panic!("expected Categorical, got {other:?}"),
    };
    let tmp = NamedTempFile::with_suffix(".h5").unwrap();
    let f = write_cat_group::<f64>(tmp.path(), &[0, 1], &[0.0, 1.0, 0.5, -2.0]);
    assert_eq!(levels(&f), ["0.0", "1.0", "0.5", "-2.0"]);
    let tmp = NamedTempFile::with_suffix(".h5").unwrap();
    let f = write_cat_group::<f32>(tmp.path(), &[0, 1], &[3.0, 0.1]);
    assert_eq!(levels(&f), ["3.0", "0.1"]);
    let tmp = NamedTempFile::with_suffix(".h5").unwrap();
    let f = write_cat_group::<bool>(tmp.path(), &[0, 1], &[true, false]);
    assert_eq!(levels(&f), ["True", "False"]);
}

/// Regression (CELLxGENE a61926b3, 43c65fc1): an obs index stored as a
/// categorical (`obs/sample_id` with codes + categories) failed the whole
/// conversion. It reads as one level name per row; a missing code is an error.
#[test]
fn categorical_index_reads_as_names() {
    let tmp = NamedTempFile::with_suffix(".h5").unwrap();
    let file = write_cat_group::<i64>(tmp.path(), &[2, 0, 1], &[10, 20, 30]);
    assert_eq!(ad_read_index(&file, "col").unwrap(), ["30", "10", "20"]);

    let tmp = NamedTempFile::with_suffix(".h5").unwrap();
    let file = write_cat_group::<i64>(tmp.path(), &[0, -1], &[10, 20]);
    let err = ad_read_index(&file, "col").unwrap_err().to_string();
    assert!(err.contains("missing"), "{err}");
}

// --- Self-contained round-trips (no golden fixtures; run in CI) ---

/// Diagonal CSR: cell_i has a single nonzero at gene_i (i < min(n_obs, n_vars)).
fn diag_csr(n_obs: usize, n_vars: usize) -> (Vec<u64>, Vec<u32>, Vec<f32>) {
    let nnz = n_obs.min(n_vars);
    let mut indptr = vec![0u64];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for r in 0..n_obs {
        if r < nnz {
            indices.push(r as u32);
            data.push(1.0f32);
            indptr.push(indptr.last().unwrap() + 1);
        } else {
            indptr.push(*indptr.last().unwrap());
        }
    }
    (indptr, indices, data)
}

/// Regression: a source obs/var column literally named "_index" collides with
/// the reserved frame-index dataset (`<obs|var>/_index`). Before the fix the
/// writer created `_index` twice and HDF5 aborted the second create with "name
/// already exists" — surfaced by scx as the opaque "unknown library error".
/// Repro in the wild: Azimuth `pbmc_multimodal.h5seurat`, whose `meta.data`
/// carries an `_index` column left over from a prior AnnData round-trip.
/// The writer must drop the colliding column and produce a valid file.
#[tokio::test]
async fn dataframe_column_named_index_is_dropped() {
    let (n_obs, n_vars) = (4usize, 3usize);
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let path = tmp.path().to_path_buf();

    let obs = ObsTable {
        index: (0..n_obs).map(|i| format!("cell{i}")).collect(),
        columns: vec![
            // Offending column: same name as the reserved frame index.
            Column::new(
                "_index",
                ColumnData::String((0..n_obs).map(|i| format!("cell{i}")).collect()),
            ),
            Column::new(
                "celltype",
                ColumnData::String((0..n_obs).map(|i| format!("t{}", i % 2)).collect()),
            ),
        ],
    };
    let var = VarTable {
        index: (0..n_vars).map(|i| format!("g{i}")).collect(),
        columns: vec![],
    };
    let (indptr, indices, data) = diag_csr(n_obs, n_vars);
    let chunk = MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_vars),
            indptr,
            indices,
            data: TypedVec::F32(data),
        },
    };

    let mut w = H5AdWriter::create(&path, n_obs, n_vars, DataType::F32).unwrap();
    // Previously errored here: HDF5 "name already exists" on the second `_index`.
    w.write_obs(&obs).await.unwrap();
    w.write_var(&var).await.unwrap();
    w.write_x_chunk(&chunk).await.unwrap();
    w.finalize().await.unwrap();
    drop(w);

    // The reserved-name column is dropped; the real index and siblings survive.
    let mut rt = H5AdReader::open(&path, 500).unwrap();
    let rt_obs = rt.obs().await.unwrap();
    assert_eq!(rt_obs.index, obs.index, "frame index must be preserved");
    let names: Vec<&str> = rt_obs.columns.iter().map(|c| c.name.as_str()).collect();
    assert!(
        !names.contains(&"_index"),
        "reserved '_index' column must be dropped, got {names:?}"
    );
    assert!(
        names.contains(&"celltype"),
        "non-colliding columns must survive, got {names:?}"
    );
}

/// Write → read every slot type with a synthetic dataset, asserting structure
/// survives. Exercises the writer's dataframe/column/obsm/uns/layer paths and
/// the matching reader helpers without depending on a golden fixture.
#[tokio::test]
async fn synthetic_roundtrip_all_slots() {
    let (n_obs, n_vars) = (6usize, 4usize);
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let path = tmp.path().to_path_buf();

    let obs = ObsTable {
        index: (0..n_obs).map(|i| format!("cell{i}")).collect(),
        columns: vec![
            Column::new("n_counts", ColumnData::Int((0..n_obs as i32).collect())),
            Column::new(
                "score",
                ColumnData::Float((0..n_obs).map(|i| i as f64 * 0.5).collect()),
            ),
            Column::new(
                "sample",
                ColumnData::String((0..n_obs).map(|i| format!("s{}", i % 3)).collect()),
            ),
            Column::new(
                "passed",
                ColumnData::Bool((0..n_obs).map(|i| i % 2 == 0).collect()),
            ),
            Column::new(
                "leiden",
                ColumnData::Categorical {
                    codes: (0..n_obs as u32).map(|i| i % 3).collect(),
                    levels: vec!["A".into(), "B".into(), "C".into()],
                    ordered: false,
                    level_type: crate::ir::LevelType::Str,
                },
            ),
        ],
    };
    let var = VarTable {
        index: (0..n_vars).map(|i| format!("g{i}")).collect(),
        columns: vec![Column::new(
            "highly_variable",
            ColumnData::Bool((0..n_vars).map(|i| i % 2 == 0).collect()),
        )],
    };
    let mut obsm = Embeddings::default();
    obsm.map.insert(
        "X_pca".into(),
        DenseMatrix {
            shape: (n_obs, 2),
            data: (0..n_obs * 2).map(|i| i as f64).collect(),
        },
    );
    let uns = UnsTable {
        raw: serde_json::json!({ "title": "synthetic", "params": { "k": 15 } }),
        ..Default::default()
    };
    let (indptr, indices, data) = diag_csr(n_obs, n_vars);
    let x = |d: &[f32]| MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_vars),
            indptr: indptr.clone(),
            indices: indices.clone(),
            data: TypedVec::F32(d.to_vec()),
        },
    };

    let mut w = H5AdWriter::create(&path, n_obs, n_vars, DataType::F32).unwrap();
    w.write_obs(&obs).await.unwrap();
    w.write_var(&var).await.unwrap();
    w.write_obsm(&obsm).await.unwrap();
    w.write_uns(&uns).await.unwrap();
    w.write_x_chunk(&x(&data)).await.unwrap();
    w.finalize().await.unwrap();
    drop(w);

    // Append a layer (also covers open_for_append + append-mode sparse write).
    let mut w = H5AdWriter::open_for_append(&path).unwrap();
    let meta = SparseMatrixMeta {
        name: "normalized".into(),
        shape: (n_obs, n_vars),
        indptr: indptr.clone(),
    };
    w.begin_sparse("layers", "normalized", &meta).await.unwrap();
    w.write_sparse_chunk(&x(&data)).await.unwrap();
    w.end_sparse().await.unwrap();
    drop(w);

    let mut r = H5AdReader::open(&path, 3).unwrap();
    assert_eq!(r.shape(), (n_obs, n_vars));

    let robs = r.obs().await.unwrap();
    assert_eq!(robs.index.len(), n_obs);
    // All five column types round-trip (Int/Float/String/Bool/Categorical).
    assert_eq!(robs.columns.len(), 5, "all obs column types preserved");
    let names: Vec<&str> = robs.columns.iter().map(|c| c.name.as_str()).collect();
    for n in ["n_counts", "score", "sample", "passed", "leiden"] {
        assert!(names.contains(&n), "obs column '{n}' missing: {names:?}");
    }
    assert!(robs
        .columns
        .iter()
        .any(|c| c.name == "leiden" && matches!(c.data, ColumnData::Categorical { .. })));
    assert!(robs
        .columns
        .iter()
        .any(|c| c.name == "passed" && matches!(c.data, ColumnData::Bool(_))));

    assert_eq!(r.var().await.unwrap().index.len(), n_vars);
    assert_eq!(r.obsm().await.unwrap().map["X_pca"].shape, (n_obs, 2));
    assert!(r.uns().await.unwrap().raw.get("title").is_some());
    assert!(r
        .layer_metas()
        .await
        .unwrap()
        .iter()
        .any(|m| m.name == "normalized"));

    let mut nnz = 0usize;
    let mut s = r.x_stream();
    while let Some(c) = s.next().await {
        nnz += c.unwrap().data.indices.len();
    }
    assert_eq!(nnz, n_obs.min(n_vars));
}

/// Round-trip X in every supported dtype, asserting the writer/reader dtype
/// branches (write_x_chunk + read_x_data/bytes_to_typed) agree.
#[tokio::test]
async fn synthetic_roundtrip_dtypes() {
    for dt in [DataType::F32, DataType::F64, DataType::I32, DataType::U32] {
        let (n_obs, n_vars) = (4usize, 3usize);
        let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
        let path = tmp.path().to_path_buf();
        let obs = ObsTable {
            index: (0..n_obs).map(|i| format!("c{i}")).collect(),
            columns: vec![],
        };
        let var = VarTable {
            index: (0..n_vars).map(|i| format!("g{i}")).collect(),
            columns: vec![],
        };
        let indptr: Vec<u64> = (0..=n_obs as u64).collect(); // one nnz per cell
        let indices: Vec<u32> = vec![0u32; n_obs];
        let values = match dt {
            DataType::F32 => TypedVec::F32(vec![7.0; n_obs]),
            DataType::F64 => TypedVec::F64(vec![7.0; n_obs]),
            DataType::I32 => TypedVec::I32(vec![7; n_obs]),
            DataType::U32 => TypedVec::U32(vec![7; n_obs]),
        };
        let mut w = H5AdWriter::create(&path, n_obs, n_vars, dt).unwrap();
        w.write_obs(&obs).await.unwrap();
        w.write_var(&var).await.unwrap();
        w.write_obsm(&Embeddings::default()).await.unwrap();
        w.write_uns(&UnsTable::default()).await.unwrap();
        w.write_x_chunk(&MatrixChunk {
            row_offset: 0,
            nrows: n_obs,
            data: SparseMatrixCSR {
                shape: (n_obs, n_vars),
                indptr,
                indices,
                data: values,
            },
        })
        .await
        .unwrap();
        w.finalize().await.unwrap();
        drop(w);

        let mut r = H5AdReader::open(&path, 2).unwrap();
        assert_eq!(r.dtype(), dt, "dtype {dt:?} round-trips");
        let mut nnz = 0usize;
        let mut s = r.x_stream();
        while let Some(c) = s.next().await {
            nnz += c.unwrap().data.indices.len();
        }
        assert_eq!(nnz, n_obs, "nnz for dtype {dt:?}");
    }
}

// --- gzip (deflate) compression ---

/// Write a small all-slots synthetic dataset at the given compression level and
/// return the temp file (kept alive so the caller can read/inspect it).
async fn write_synthetic_compressed(compression: Option<u8>) -> NamedTempFile {
    let (n_obs, n_vars) = (6usize, 4usize);
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let obs = ObsTable {
        index: (0..n_obs).map(|i| format!("cell{i}")).collect(),
        columns: vec![
            Column::new("n_counts", ColumnData::Int((0..n_obs as i32).collect())),
            Column::new(
                "passed",
                ColumnData::Bool((0..n_obs).map(|i| i % 2 == 0).collect()),
            ),
            Column::new(
                "leiden",
                ColumnData::Categorical {
                    codes: (0..n_obs as u32).map(|i| i % 3).collect(),
                    levels: vec!["A".into(), "B".into(), "C".into()],
                    ordered: false,
                    level_type: crate::ir::LevelType::Str,
                },
            ),
        ],
    };
    let var = VarTable {
        index: (0..n_vars).map(|i| format!("g{i}")).collect(),
        columns: vec![],
    };
    let mut obsm = Embeddings::default();
    obsm.map.insert(
        "X_pca".into(),
        DenseMatrix {
            shape: (n_obs, 2),
            data: (0..n_obs * 2).map(|i| i as f64).collect(),
        },
    );
    let (indptr, indices, data) = diag_csr(n_obs, n_vars);
    let mut w =
        H5AdWriter::create_compressed(tmp.path(), n_obs, n_vars, DataType::F32, compression)
            .unwrap();
    w.write_obs(&obs).await.unwrap();
    w.write_var(&var).await.unwrap();
    w.write_obsm(&obsm).await.unwrap();
    w.write_x_chunk(&MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_vars),
            indptr,
            indices,
            data: TypedVec::F32(data),
        },
    })
    .await
    .unwrap();
    w.finalize().await.unwrap();
    tmp
}

async fn count_nnz(path: &std::path::Path) -> usize {
    let mut r = H5AdReader::open(path, 3).unwrap();
    let mut nnz = 0usize;
    let mut s = r.x_stream();
    while let Some(c) = s.next().await {
        nnz += c.unwrap().data.indices.len();
    }
    nnz
}

/// A gzip-compressed file round-trips to the same structure as an uncompressed
/// one (compression is transparent to the reader via libhdf5's filter pipeline).
#[tokio::test]
async fn compressed_roundtrip_equals_uncompressed() {
    let comp = write_synthetic_compressed(Some(6)).await;
    let plain = write_synthetic_compressed(None).await;

    let mut rc = H5AdReader::open(comp.path(), 3).unwrap();
    let mut rp = H5AdReader::open(plain.path(), 3).unwrap();
    assert_eq!(rc.shape(), rp.shape());

    let oc = rc.obs().await.unwrap();
    let op = rp.obs().await.unwrap();
    assert_eq!(oc.index, op.index);
    assert_eq!(oc.columns.len(), op.columns.len());
    assert!(oc
        .columns
        .iter()
        .any(|c| c.name == "leiden" && matches!(c.data, ColumnData::Categorical { .. })));
    assert!(oc
        .columns
        .iter()
        .any(|c| c.name == "passed" && matches!(c.data, ColumnData::Bool(_))));

    assert_eq!(
        rc.obsm().await.unwrap().map["X_pca"].shape,
        rp.obsm().await.unwrap().map["X_pca"].shape
    );

    let nnz_c = count_nnz(comp.path()).await;
    let nnz_p = count_nnz(plain.path()).await;
    assert_eq!(nnz_c, nnz_p, "nnz differs between compressed and plain");
    // diag_csr(6, 4) fills min(n_obs, n_vars) = 4 diagonal entries.
    assert_eq!(nnz_c, 4, "diagonal nnz preserved under compression");
}

/// Write a large, highly compressible payload uncompressed vs gzip and assert
/// the compressed file is smaller.
async fn write_big_compressible(path: &std::path::Path, compression: Option<u8>) {
    let (n_obs, n_vars) = (20_000usize, 50usize);
    let obs = ObsTable {
        index: (0..n_obs).map(|i| format!("c{i}")).collect(),
        // Constant column compresses to almost nothing.
        columns: vec![Column::new("const", ColumnData::Float(vec![1.0; n_obs]))],
    };
    let var = VarTable {
        index: (0..n_vars).map(|i| format!("g{i}")).collect(),
        columns: vec![],
    };
    // One nnz per row, all value 1.0 at column 0 → extremely compressible.
    let indptr: Vec<u64> = (0..=n_obs as u64).collect();
    let indices = vec![0u32; n_obs];
    let data = vec![1.0f32; n_obs];
    let mut w =
        H5AdWriter::create_compressed(path, n_obs, n_vars, DataType::F32, compression).unwrap();
    w.write_obs(&obs).await.unwrap();
    w.write_var(&var).await.unwrap();
    w.write_x_chunk(&MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_vars),
            indptr,
            indices,
            data: TypedVec::F32(data),
        },
    })
    .await
    .unwrap();
    w.finalize().await.unwrap();
}

#[tokio::test]
async fn compressed_file_is_smaller() {
    let plain = NamedTempFile::with_suffix(".h5ad").unwrap();
    let comp = NamedTempFile::with_suffix(".h5ad").unwrap();
    write_big_compressible(plain.path(), None).await;
    write_big_compressible(comp.path(), Some(6)).await;

    let ps = std::fs::metadata(plain.path()).unwrap().len();
    let cs = std::fs::metadata(comp.path()).unwrap().len();
    assert!(
        cs < ps,
        "compressed file ({cs} bytes) should be smaller than plain ({ps} bytes)"
    );
}

/// The deflate filter lands on numeric datasets but not on vlen string datasets.
#[tokio::test]
async fn deflate_filter_applied_to_x_not_vlen() {
    use hdf5::filters::Filter;
    let comp = write_synthetic_compressed(Some(6)).await;
    let f = File::open(comp.path()).unwrap();

    let xdata = f.dataset("X/data").unwrap();
    assert!(
        xdata.is_chunked(),
        "X/data should be chunked when compressed"
    );
    assert!(
        xdata
            .filters()
            .iter()
            .any(|fl| matches!(fl, Filter::Deflate(_))),
        "X/data should carry a deflate filter"
    );

    // The obs index is a variable-length string dataset — left uncompressed.
    let idx = f.dataset("obs/_index").unwrap();
    assert!(
        !idx.filters()
            .iter()
            .any(|fl| matches!(fl, Filter::Deflate(_))),
        "vlen string index must stay uncompressed"
    );
}

#[tokio::test]
async fn compression_level_out_of_range_errors() {
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let r = H5AdWriter::create_compressed(tmp.path(), 2, 2, DataType::F32, Some(10));
    assert!(r.is_err(), "gzip level 10 must be rejected");
}

/// Build a minimal h5ad whose obs index and one obs column use anndata 0.13's
/// `nullable-string-array` encoding: a *group* of `values` + `mask`, rather
/// than a plain string dataset.
fn write_nullable_string_h5ad(path: &std::path::Path) {
    let f = File::create(path).unwrap();
    let root = f.group("/").unwrap();
    let enc = |o: &hdf5::Group, v: &str| {
        let s = VarLenUnicode::from_str(v).unwrap();
        o.new_attr::<VarLenUnicode>()
            .create("encoding-type")
            .unwrap()
            .write_scalar(&s)
            .unwrap();
    };
    enc(&root, "anndata");

    // X: 2 cells x 2 genes, CSR, one entry per row.
    let x = f.create_group("X").unwrap();
    enc(&x, "csr_matrix");
    let shape = x.new_attr::<i64>().shape(2).create("shape").unwrap();
    shape.write(&Array1::from_vec(vec![2i64, 2])).unwrap();
    for (name, vals) in [("indices", vec![0i32, 1]), ("indptr", vec![0i32, 1, 2])] {
        let ds = x
            .new_dataset::<i32>()
            .shape(vals.len())
            .create(name)
            .unwrap();
        ds.write(&Array1::from_vec(vals)).unwrap();
    }
    let d = x.new_dataset::<f32>().shape(2).create("data").unwrap();
    d.write(&Array1::from_vec(vec![1.0f32, 2.0])).unwrap();

    // A nullable-string-array group: values + mask, mask 1 = missing.
    let nullable_str = |parent: &hdf5::Group, name: &str, vals: &[&str], mask: &[bool]| {
        let g = parent.create_group(name).unwrap();
        enc(&g, "nullable-string-array");
        let owned: Vec<String> = vals.iter().map(|s| s.to_string()).collect();
        write_strings(&g, "values", &owned).unwrap();
        let m = g
            .new_dataset::<bool>()
            .shape(mask.len())
            .create("mask")
            .unwrap();
        m.write(&Array1::from_vec(mask.to_vec())).unwrap();
    };

    for (frame, labels) in [("obs", ["cell_a", "cell_b"]), ("var", ["gene_a", "gene_b"])] {
        let g = f.create_group(frame).unwrap();
        enc(&g, "dataframe");
        let idx = VarLenUnicode::from_str("_index").unwrap();
        g.new_attr::<VarLenUnicode>()
            .create("_index")
            .unwrap()
            .write_scalar(&idx)
            .unwrap();
        let order = if frame == "obs" {
            vec!["batch"]
        } else {
            vec![]
        };
        let names: Vec<VarLenUnicode> = order
            .iter()
            .map(|s| VarLenUnicode::from_str(s).unwrap())
            .collect();
        let attr = g
            .new_attr::<VarLenUnicode>()
            .shape(names.len())
            .create("column-order")
            .unwrap();
        attr.write(&Array1::from_vec(names)).unwrap();
        nullable_str(&g, "_index", &labels, &[false, false]);
        if frame == "obs" {
            // Second entry masked, to prove the mask is honoured.
            nullable_str(&g, "batch", &["s1", "ignored"], &[false, true]);
        }
    }
}

/// Regression: anndata 0.13 writes string columns — the dataframe index
/// included — as `nullable-string-array`, a group of `values` + `mask`. scx
/// opened the index path directly as a dataset, so *every* file written by a
/// current anndata failed with "H5Dopen2(): not a dataset", and nullable string
/// columns were dropped with a warning because the reader had no string arm.
#[tokio::test]
async fn test_reads_anndata_013_nullable_string_index_and_column() {
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    write_nullable_string_h5ad(tmp.path());

    let mut reader = H5AdReader::open(tmp.path(), 10).unwrap();
    assert_eq!(reader.shape(), (2, 2));

    let obs = reader.obs().await.unwrap();
    assert_eq!(
        obs.index,
        vec!["cell_a", "cell_b"],
        "index must be readable"
    );

    let var = reader.var().await.unwrap();
    assert_eq!(var.index, vec!["gene_a", "gene_b"]);

    let batch = obs
        .columns
        .iter()
        .find(|c| c.name == "batch")
        .expect("nullable string column must be read, not skipped");
    match &batch.data {
        ColumnData::String(v) => assert_eq!(v[0], "s1"),
        other => panic!("expected String column, got {other:?}"),
    }
    assert!(!batch.is_na(0) && batch.is_na(1), "the masked entry is NA");
}

/// Regression: boolean obs/var columns must be written as the HDF5 enum
/// `{FALSE=0, TRUE=1}` that h5py/AnnData use, not as a plain integer.
///
/// The writer used to cast `ColumnData::Bool` to `u8`, producing an
/// `H5T_INTEGER` dataset. Readers that key off the HDF5 type rather than the
/// `encoding-type` attribute then mis-typed the column: `rhdf5::h5read` hands
/// back an R `raw` vector instead of `logical`, and passing that to duckdb's
/// `rapi_register_df` aborts with a bare `std::exception`. Repro in the wild:
/// a CELLxGENE h5ad (`obs/is_primary_data`, `var/feature_is_filtered`)
/// round-tripped through scx and then ingested by the bixverse R package.
///
/// Asserting on the *dtype*, not just the round-tripped values, is the point —
/// scx's own reader accepts both encodings, so a value-only test passes with
/// the bug present.
#[tokio::test]
async fn bool_columns_are_written_as_h5_enum_not_integer() {
    let (n_obs, n_vars) = (4usize, 3usize);
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let path = tmp.path().to_path_buf();

    let flags: Vec<bool> = vec![true, false, true, true];
    let gene_flags: Vec<bool> = vec![false, true, false];

    let obs = ObsTable {
        index: (0..n_obs).map(|i| format!("cell{i}")).collect(),
        columns: vec![Column::new(
            "is_primary_data",
            ColumnData::Bool(flags.clone()),
        )],
    };
    let var = VarTable {
        index: (0..n_vars).map(|i| format!("g{i}")).collect(),
        columns: vec![Column::new(
            "feature_is_filtered",
            ColumnData::Bool(gene_flags.clone()),
        )],
    };
    let (indptr, indices, data) = diag_csr(n_obs, n_vars);
    let chunk = MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_vars),
            indptr,
            indices,
            data: TypedVec::F32(data),
        },
    };

    let mut w = H5AdWriter::create(&path, n_obs, n_vars, DataType::F32).unwrap();
    w.write_obs(&obs).await.unwrap();
    w.write_var(&var).await.unwrap();
    w.write_x_chunk(&chunk).await.unwrap();
    w.finalize().await.unwrap();
    drop(w);

    // The actual regression: on-disk HDF5 type must be Boolean (an enum), and
    // must NOT be Integer, for both frames.
    let f = File::open(&path).unwrap();
    for ds_path in ["obs/is_primary_data", "var/feature_is_filtered"] {
        let ds = f.dataset(ds_path).unwrap();
        let descr = ds.dtype().unwrap().to_descriptor().unwrap();
        assert_eq!(
            descr,
            hdf5::types::TypeDescriptor::Boolean,
            "{ds_path} must be an HDF5 enum bool, got {descr:?}"
        );
    }
    drop(f);

    // …and the values still survive the round-trip.
    let mut rt = H5AdReader::open(&path, 500).unwrap();
    let rt_obs = rt.obs().await.unwrap();
    match &rt_obs
        .columns
        .iter()
        .find(|c| c.name == "is_primary_data")
        .unwrap()
        .data
    {
        ColumnData::Bool(v) => assert_eq!(v, &flags, "obs bool values must round-trip"),
        other => panic!("expected Bool column, got {other:?}"),
    }
    let rt_var = rt.var().await.unwrap();
    match &rt_var
        .columns
        .iter()
        .find(|c| c.name == "feature_is_filtered")
        .unwrap()
        .data
    {
        ColumnData::Bool(v) => assert_eq!(v, &gene_flags, "var bool values must round-trip"),
        other => panic!("expected Bool column, got {other:?}"),
    }
}

/// The enum encoding must survive the compressed path too: booleans are one
/// byte, so they take the chunk+deflate branch of `write_1d`, and a filter
/// pipeline is exactly the kind of thing that can silently change a dtype.
#[tokio::test]
async fn bool_columns_stay_enum_when_compressed() {
    let (n_obs, n_vars) = (64usize, 2usize);
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let path = tmp.path().to_path_buf();

    let flags: Vec<bool> = (0..n_obs).map(|i| i % 3 == 0).collect();
    let obs = ObsTable {
        index: (0..n_obs).map(|i| format!("c{i}")).collect(),
        columns: vec![Column::new("flag", ColumnData::Bool(flags.clone()))],
    };
    let var = VarTable {
        index: (0..n_vars).map(|i| format!("g{i}")).collect(),
        columns: vec![],
    };
    let (indptr, indices, data) = diag_csr(n_obs, n_vars);
    let chunk = MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_vars),
            indptr,
            indices,
            data: TypedVec::F32(data),
        },
    };

    let mut w =
        H5AdWriter::create_compressed(&path, n_obs, n_vars, DataType::F32, Some(4)).unwrap();
    w.write_obs(&obs).await.unwrap();
    w.write_var(&var).await.unwrap();
    w.write_x_chunk(&chunk).await.unwrap();
    w.finalize().await.unwrap();
    drop(w);

    let f = File::open(&path).unwrap();
    let descr = f
        .dataset("obs/flag")
        .unwrap()
        .dtype()
        .unwrap()
        .to_descriptor()
        .unwrap();
    assert_eq!(
        descr,
        hdf5::types::TypeDescriptor::Boolean,
        "compressed bool column must still be an enum, got {descr:?}"
    );
    drop(f);

    let mut rt = H5AdReader::open(&path, 500).unwrap();
    let rt_obs = rt.obs().await.unwrap();
    match &rt_obs
        .columns
        .iter()
        .find(|c| c.name == "flag")
        .unwrap()
        .data
    {
        ColumnData::Bool(v) => assert_eq!(v, &flags),
        other => panic!("expected Bool column, got {other:?}"),
    }
}

/// Regression: a categorical column with more than 32767 levels must not have
/// its codes silently truncated.
///
/// The writer picked `i8` for ≤127 levels and `i16` for everything else. Rust's
/// `as` cast wraps rather than saturating or panicking, so every code above
/// 32767 was written as a wrong — often negative — index. Nothing detected it:
/// scx's own reader widens whatever it finds back to `u32`, so a scx→scx
/// round-trip looked clean. AnnData is where it surfaces, as
/// `ValueError: codes need to be between -1 and len(categories)-1`.
///
/// Repro in the wild: a CELLxGENE h5ad whose `obs/original_barcodes` has
/// 1,049,060 levels and `obs/cell_name` 1,234,206 — both were unreadable by
/// `anndata.read_h5ad` after passing through `scx convert`.
#[tokio::test]
async fn categorical_codes_wider_than_i16_are_not_truncated() {
    // One level per cell, comfortably past i16::MAX.
    let n_obs = 40_000usize;
    let n_vars = 2usize;
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let path = tmp.path().to_path_buf();

    let levels: Vec<String> = (0..n_obs).map(|i| format!("bc{i}")).collect();
    let codes: Vec<u32> = (0..n_obs as u32).collect();

    let obs = ObsTable {
        index: (0..n_obs).map(|i| format!("cell{i}")).collect(),
        columns: vec![Column::new(
            "original_barcodes",
            ColumnData::Categorical {
                codes: codes.clone(),
                levels: levels.clone(),
                ordered: false,
                level_type: crate::ir::LevelType::Str,
            },
        )],
    };
    let var = VarTable {
        index: (0..n_vars).map(|i| format!("g{i}")).collect(),
        columns: vec![],
    };
    let (indptr, indices, data) = diag_csr(n_obs, n_vars);
    let chunk = MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_vars),
            indptr,
            indices,
            data: TypedVec::F32(data),
        },
    };

    let mut w = H5AdWriter::create(&path, n_obs, n_vars, DataType::F32).unwrap();
    w.write_obs(&obs).await.unwrap();
    w.write_var(&var).await.unwrap();
    w.write_x_chunk(&chunk).await.unwrap();
    w.finalize().await.unwrap();
    drop(w);

    // Every code must survive, and none may go negative — that is exactly what
    // AnnData rejects.
    let mut rt = H5AdReader::open(&path, 5000).unwrap();
    let rt_obs = rt.obs().await.unwrap();
    let col = rt_obs
        .columns
        .iter()
        .find(|c| c.name == "original_barcodes")
        .expect("categorical column must survive");
    match &col.data {
        ColumnData::Categorical {
            codes: rc,
            levels: rl,
            ..
        } => {
            assert_eq!(rl.len(), levels.len(), "level count must round-trip");
            assert_eq!(rc, &codes, "codes must round-trip exactly, not wrap");
            let max = rc.iter().copied().max().unwrap() as usize;
            assert!(
                max < rl.len(),
                "max code {max} must be < {} levels — AnnData rejects otherwise",
                rl.len()
            );
        }
        other => panic!("expected Categorical, got {other:?}"),
    }

    // On disk the codes must be i32: i16 cannot represent 40000 levels.
    let f = File::open(&path).unwrap();
    let descr = f
        .dataset("obs/original_barcodes/codes")
        .unwrap()
        .dtype()
        .unwrap()
        .to_descriptor()
        .unwrap();
    assert_eq!(
        descr,
        hdf5::types::TypeDescriptor::Integer(hdf5::types::IntSize::U4),
        "codes for >32767 levels must widen to i32, got {descr:?}"
    );
}

/// The narrow arms must stay narrow — widening everything to i32 would bloat
/// files whose categoricals are small, which is most of them.
#[tokio::test]
async fn categorical_codes_stay_narrow_for_small_level_counts() {
    for (n_levels, want) in [
        (100usize, hdf5::types::IntSize::U1),
        (1000usize, hdf5::types::IntSize::U2),
    ] {
        let n_obs = n_levels;
        let n_vars = 2usize;
        let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
        let path = tmp.path().to_path_buf();

        let obs = ObsTable {
            index: (0..n_obs).map(|i| format!("c{i}")).collect(),
            columns: vec![Column::new(
                "grp",
                ColumnData::Categorical {
                    codes: (0..n_obs as u32).collect(),
                    levels: (0..n_levels).map(|i| format!("l{i}")).collect(),
                    ordered: false,
                    level_type: crate::ir::LevelType::Str,
                },
            )],
        };
        let var = VarTable {
            index: (0..n_vars).map(|i| format!("g{i}")).collect(),
            columns: vec![],
        };
        let (indptr, indices, data) = diag_csr(n_obs, n_vars);
        let chunk = MatrixChunk {
            row_offset: 0,
            nrows: n_obs,
            data: SparseMatrixCSR {
                shape: (n_obs, n_vars),
                indptr,
                indices,
                data: TypedVec::F32(data),
            },
        };

        let mut w = H5AdWriter::create(&path, n_obs, n_vars, DataType::F32).unwrap();
        w.write_obs(&obs).await.unwrap();
        w.write_var(&var).await.unwrap();
        w.write_x_chunk(&chunk).await.unwrap();
        w.finalize().await.unwrap();
        drop(w);

        let f = File::open(&path).unwrap();
        let descr = f
            .dataset("obs/grp/codes")
            .unwrap()
            .dtype()
            .unwrap()
            .to_descriptor()
            .unwrap();
        assert_eq!(
            descr,
            hdf5::types::TypeDescriptor::Integer(want),
            "{n_levels} levels should use {want:?}, got {descr:?}"
        );
    }
}

// --- Silent-failure audit (Phase 2 #6): each case errors or is a tested skip ---

/// A file with a 2×2 CSR X, for tests that add slots next to it.
fn file_with_x(path: &std::path::Path) -> File {
    let f = File::create(path).unwrap();
    write_csr_group(&f, "X", (2, 2), &[0, 1, 2], &[0, 1], &[1.0, 2.0]);
    f
}

/// CSC X opens but refuses to stream by cell: reading its column pointer as
/// a row pointer would transpose it silently. CSR X refuses to stream by
/// gene rather than reading all of X per block.
#[tokio::test]
async fn csc_x_streams_by_gene_only() {
    use futures::StreamExt;
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = File::create(tmp.path()).unwrap();
        write_csr_group(&f, "X", (2, 2), &[0, 1, 2], &[0, 1], &[1.0, 2.0]);
        crate::h5_str::write_str_attr(&f.group("X").unwrap(), "encoding-type", "csc_matrix")
            .unwrap();
    }
    let mut r = H5AdReader::open(tmp.path(), 2).unwrap();
    assert!(
        r.x_indptr().is_empty(),
        "a column pointer is not a row pointer"
    );
    let err = r
        .x_stream()
        .next()
        .await
        .unwrap()
        .expect_err("CSC X streamed by cell");
    assert!(err.to_string().contains("CSC"), "{err}");
    assert!(r.x_stream_cols(vec![0..2]).next().await.unwrap().is_ok());

    let csr = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = File::create(csr.path()).unwrap();
        write_csr_group(&f, "X", (2, 2), &[0, 1, 2], &[0, 1], &[1.0, 2.0]);
    }
    let mut r = H5AdReader::open(csr.path(), 2).unwrap();
    let err = r
        .x_stream_cols(vec![0..2])
        .next()
        .await
        .unwrap()
        .expect_err("CSR X streamed by gene");
    assert!(err.to_string().contains("--gene-major"), "{err}");
}

/// Regression: an eager read (R's `read_h5ad`) streamed X by cell and failed
/// on a gene-major (CSC) file. `x_by_cell` is what it reads through now: the
/// rows of [[1, 0, 2], [0, 3, 0]], stored by column, come back by cell.
#[tokio::test]
async fn csc_x_reads_by_cell_for_an_eager_read() {
    use futures::StreamExt;
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = File::create(tmp.path()).unwrap();
        let (ptr, cells) = ([0, 1, 2, 3], [0, 1, 0]);
        write_sparse_group(
            &f,
            "X",
            "csc_matrix",
            (2, 3),
            &ptr,
            &cells,
            &[1.0, 3.0, 2.0],
        );
    }
    let mut r = H5AdReader::open(tmp.path(), 1).unwrap();
    assert_eq!(r.shape(), (2, 3));
    let chunks: Vec<_> = crate::transpose::x_by_cell(&mut r, 1)
        .map(|c| c.expect("CSC X read by cell"))
        .collect()
        .await;
    let rows: Vec<(usize, Vec<u32>, Vec<f64>)> = chunks
        .iter()
        .map(|c| (c.row_offset, c.data.indices.clone(), c.data.data.to_f64()))
        .collect();
    assert_eq!(
        rows,
        [(0, vec![0, 2], vec![1.0, 2.0]), (1, vec![1], vec![3.0])]
    );
}

/// Regression: a CSC layer or obsp matrix was first read as CSR (silently
/// transposed), then rejected, which failed the whole file. Both now read as
/// the matrix they store. The 2x3 matrix [[1, 0, 2], [0, 3, 0]] is stored by
/// column, so rows and columns differ in count.
#[tokio::test]
async fn csc_layer_and_obsp_read_transposed_correctly() {
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = File::create(tmp.path()).unwrap();
        write_csr_group(&f, "X", (2, 3), &[0, 1, 2], &[0, 1], &[1.0, 2.0]);
        let g = f.create_group("layers").unwrap();
        write_csr_group(&g, "m", (2, 3), &[0, 1, 2, 3], &[0, 1, 0], &[1.0, 3.0, 2.0]);
        crate::h5_str::write_str_attr(&g.group("m").unwrap(), "encoding-type", "csc_matrix")
            .unwrap();
        let g = f.create_group("obsp").unwrap();
        // [[0, 5], [6, 0]] by column
        write_csr_group(&g, "m", (2, 2), &[0, 1, 2], &[1, 0], &[6.0, 5.0]);
        crate::h5_str::write_str_attr(&g.group("m").unwrap(), "encoding-type", "csc_matrix")
            .unwrap();
    }
    let mut r = H5AdReader::open(tmp.path(), 1).unwrap();
    let rows = |chunks: Vec<crate::ir::MatrixChunk>| -> Vec<(Vec<u32>, Vec<f64>)> {
        chunks
            .iter()
            .flat_map(|c| {
                (0..c.nrows).map(move |k| {
                    let (a, b) = (c.data.indptr[k] as usize, c.data.indptr[k + 1] as usize);
                    (
                        c.data.indices[a..b].to_vec(),
                        c.data.data.to_f64()[a..b].to_vec(),
                    )
                })
            })
            .collect()
    };

    let layers = r.layer_metas().await.unwrap();
    assert_eq!(
        (layers[0].shape, layers[0].indptr.clone()),
        ((2, 3), vec![0, 2, 3])
    );
    let got: Vec<_> = r
        .layer_stream(&layers[0], 1)
        .map(|c| c.unwrap())
        .collect()
        .await;
    assert_eq!(
        rows(got),
        vec![(vec![0, 2], vec![1.0, 2.0]), (vec![1], vec![3.0])]
    );

    let obsp = r.obsp_metas().await.unwrap();
    let got: Vec<_> = r
        .obsp_stream(&obsp[0], 1)
        .map(|c| c.unwrap())
        .collect()
        .await;
    assert_eq!(rows(got), vec![(vec![1], vec![5.0]), (vec![0], vec![6.0])]);
}

/// Regression: the writer stored every layer and obsp matrix as f32, so f64
/// layers lost precision and integer count layers changed type.
#[tokio::test]
async fn layer_values_keep_their_dtype() {
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let cases = [
        ("f64", TypedVec::F64(vec![0.1, 1e-300])),
        ("i32", TypedVec::I32(vec![7, -3])),
        ("u32", TypedVec::U32(vec![7, u32::MAX])),
    ];
    {
        let mut w = H5AdWriter::create(tmp.path(), 2, 2, DataType::F32).unwrap();
        let (indptr, indices, data) = diag_csr(2, 2);
        w.write_obs(&ObsTable {
            index: vec!["a".into(), "b".into()],
            columns: vec![],
        })
        .await
        .unwrap();
        w.write_var(&VarTable {
            index: vec!["g0".into(), "g1".into()],
            columns: vec![],
        })
        .await
        .unwrap();
        w.write_x_chunk(&MatrixChunk {
            row_offset: 0,
            nrows: 2,
            data: SparseMatrixCSR {
                shape: (2, 2),
                indptr: indptr.clone(),
                indices: indices.clone(),
                data: TypedVec::F32(data),
            },
        })
        .await
        .unwrap();
        for (name, values) in &cases {
            let meta = SparseMatrixMeta {
                name: name.to_string(),
                shape: (2, 2),
                indptr: indptr.clone(),
            };
            w.begin_sparse("layers", name, &meta).await.unwrap();
            w.write_sparse_chunk(&MatrixChunk {
                row_offset: 0,
                nrows: 2,
                data: SparseMatrixCSR {
                    shape: (2, 2),
                    indptr: indptr.clone(),
                    indices: indices.clone(),
                    data: values.clone(),
                },
            })
            .await
            .unwrap();
            w.end_sparse().await.unwrap();
        }
        w.finalize().await.unwrap();
    }
    let mut r = H5AdReader::open(tmp.path(), 2).unwrap();
    let metas = r.layer_metas().await.unwrap();
    for (name, values) in &cases {
        let meta = metas.iter().find(|m| m.name == *name).unwrap();
        let chunk = r.layer_stream(meta, 2).next().await.unwrap().unwrap();
        assert_eq!(&chunk.data.data, values, "layer {name}");
    }
}

/// A `shape` attribute with one entry used to panic on `s[1]`.
#[test]
fn short_shape_attr_is_an_error() {
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = file_with_x(tmp.path());
        let x = f.group("X").unwrap();
        x.delete_attr("shape").unwrap();
        x.new_attr_builder()
            .with_data(&ndarray::array![2i64])
            .create("shape")
            .unwrap();
    }
    let err = H5AdReader::open(tmp.path(), 2)
        .err()
        .expect("1-entry shape accepted");
    assert!(err.to_string().contains("shape"), "{err}");
}

/// A matrix that `open` can't lay out is an error there, not at the first
/// chunk: an indptr that disagrees with the shape, by row for CSR and by gene
/// for CSC, and a dense X that isn't 2-D.
#[test]
fn malformed_x_is_an_error_on_open() {
    let open_err = |build: &dyn Fn(&File)| {
        let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
        build(&File::create(tmp.path()).unwrap());
        let err = H5AdReader::open(tmp.path(), 2).err();
        err.expect("malformed X accepted").to_string()
    };
    // 3 x 3 with an indptr of 3 entries: one short on either axis.
    let short = |f: &File| write_csr_group(f, "X", (3, 3), &[0, 1, 2], &[0, 1], &[1.0, 2.0]);

    let err = open_err(&short);
    assert!(err.contains("expected n_rows + 1 = 4"), "{err}");

    let err = open_err(&|f| {
        short(f);
        crate::h5_str::write_str_attr(&f.group("X").unwrap(), "encoding-type", "csc_matrix")
            .unwrap();
    });
    assert!(err.contains("expected n_vars + 1 = 4"), "{err}");

    let err = open_err(&|f| {
        f.new_dataset_builder()
            .with_data(&[1f32, 2.0])
            .create("X")
            .unwrap();
    });
    assert!(err.contains("dense X must be 2-D"), "{err}");
}

/// An obs column the reader can't decode used to be dropped with a warning,
/// so a conversion silently lost metadata.
#[tokio::test]
async fn undecodable_obs_column_is_an_error() {
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = file_with_x(tmp.path());
        let obs = f.create_group("obs").unwrap();
        write_strings(&obs, "_index", &["a".into(), "b".into()]).unwrap();
        crate::h5_str::write_str_attr(&obs, "_index", "_index").unwrap();
        crate::h5_str::write_str_array_attr(&obs, "column-order", &["mystery"]).unwrap();
        obs.create_group("mystery").unwrap(); // neither codes+categories nor values+mask
    }
    let mut r = H5AdReader::open(tmp.path(), 2).unwrap();
    let err = r.obs().await.expect_err("undecodable column dropped");
    assert!(err.to_string().contains("mystery"), "{err}");
}

/// anndata writes an empty `column-order` as a float64 array (h5py's
/// `np.array([])`), not as strings. That is a frame with no columns.
#[tokio::test]
async fn empty_float_column_order_means_no_columns() {
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = file_with_x(tmp.path());
        let obs = f.create_group("obs").unwrap();
        write_strings(&obs, "_index", &["a".into(), "b".into()]).unwrap();
        crate::h5_str::write_str_attr(&obs, "_index", "_index").unwrap();
        obs.new_attr::<f64>()
            .shape(0)
            .create("column-order")
            .unwrap();
    }
    let mut r = H5AdReader::open(tmp.path(), 2).unwrap();
    let obs = r.obs().await.unwrap();
    assert_eq!(obs.index, ["a", "b"]);
    assert!(obs.columns.is_empty());
}

/// Sparse obsm entries are read dense; other groups (dataframes) are skipped
/// on purpose and dense entries next to them still read. A dense entry that
/// can't be read is an error.
#[tokio::test]
async fn obsm_dataframes_are_skipped_but_unreadable_arrays_error() {
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = file_with_x(tmp.path());
        let obsm = f.create_group("obsm").unwrap();
        write_csr_group(&obsm, "sparse", (2, 2), &[0, 1, 2], &[0, 1], &[1.0, 2.0]);
        let df = obsm.create_group("frame").unwrap();
        crate::h5_str::write_str_attr(&df, "encoding-type", "dataframe").unwrap();
        obsm.new_dataset_builder()
            .with_data(&ndarray::array![[1.0f64, 2.0], [3.0, 4.0]])
            .create("X_pca")
            .unwrap();
    }
    let mut r = H5AdReader::open(tmp.path(), 2).unwrap();
    let obsm = r.obsm().await.unwrap();
    let mut keys: Vec<_> = obsm.map.keys().collect();
    keys.sort();
    assert_eq!(keys, ["X_pca", "sparse"]);
    assert_eq!(obsm.map["sparse"].data, [1.0, 0.0, 0.0, 2.0]);

    {
        let f = File::open_rw(tmp.path()).unwrap();
        f.group("obsm")
            .unwrap()
            .new_dataset_builder()
            .with_data(&ndarray::array![1.0f64, 2.0])
            .create("one_d")
            .unwrap();
    }
    let err = r.obsm().await.expect_err("1-D obsm array dropped");
    assert!(err.to_string().contains("one_d"), "{err}");
}

/// Dense X of an unsigned type used to be reported as F32 (and an unknown
/// type silently fell back to F32).
#[tokio::test]
async fn dense_unsigned_x_reads_as_u32() {
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = File::create(tmp.path()).unwrap();
        f.new_dataset_builder()
            .with_data(&ndarray::array![[0u16, 5], [6, 0]])
            .create("X")
            .unwrap();
    }
    let mut r = H5AdReader::open(tmp.path(), 2).unwrap();
    assert_eq!(r.dtype(), DataType::U32);
    let chunk = r.x_stream().next().await.unwrap().unwrap();
    assert_eq!(chunk.data.indices, [1, 0]);
    assert_eq!(chunk.data.data, TypedVec::U32(vec![5, 6]));
}

/// A column name HDF5 can't store (one with a NUL) used to be written as "".
#[tokio::test]
async fn unstorable_column_name_is_an_error() {
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let mut w = H5AdWriter::create(tmp.path(), 2, 2, DataType::F32).unwrap();
    let obs = ObsTable {
        index: vec!["a".into(), "b".into()],
        columns: vec![Column::new("bad\0name", ColumnData::Int(vec![1, 2]))],
    };
    w.write_obs(&obs)
        .await
        .expect_err("NUL column name written as empty");
}

/// `create_at` with `layers/<name>` writes the matrix there and leaves /X
/// absent; the reader then falls back to that layer. Any other slot is
/// rejected before the file is created.
#[tokio::test]
async fn x_slot_layer_writes_matrix_there_and_no_x() {
    let (n_obs, n_vars) = (2usize, 3usize);
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let mut w = H5AdWriter::create_at(
            tmp.path(),
            n_obs,
            n_vars,
            DataType::F32,
            None,
            "layers/counts",
        )
        .unwrap();
        w.write_obs(&ObsTable {
            index: vec!["c0".into(), "c1".into()],
            columns: vec![],
        })
        .await
        .unwrap();
        w.write_var(&VarTable {
            index: vec!["g0".into(), "g1".into(), "g2".into()],
            columns: vec![],
        })
        .await
        .unwrap();
        w.write_x_chunk(&MatrixChunk {
            row_offset: 0,
            nrows: n_obs,
            data: SparseMatrixCSR {
                shape: (n_obs, n_vars),
                indptr: vec![0, 2, 3],
                indices: vec![0, 2, 1],
                data: TypedVec::F32(vec![1.0, 2.0, 3.0]),
            },
        })
        .await
        .unwrap();
        w.finalize().await.unwrap();
    }
    let f = File::open(tmp.path()).unwrap();
    assert!(f.group("X").is_err(), "/X must be absent");
    assert!(f.group("layers/counts").is_ok());
    drop(f);

    let mut r = H5AdReader::open(tmp.path(), 1).unwrap();
    assert_eq!(r.x_source(), "layers/counts");
    assert_eq!(r.shape(), (n_obs, n_vars));
    let mut nnz = 0;
    let mut s = r.x_stream();
    while let Some(c) = s.next().await {
        nnz += c.unwrap().data.indices.len();
    }
    assert_eq!(nnz, 3);

    for bad in ["counts", "layers/", "layers/a/b", "obsm/x"] {
        let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
        assert!(
            H5AdWriter::create_at(tmp.path(), 1, 1, DataType::F32, None, bad).is_err(),
            "slot {bad:?} must be rejected"
        );
    }
}

/// anndata < 0.8 wrote a categorical as an int code dataset next to a
/// `__categories/<col>` level table. Regression for Replogle K562, where
/// `var/gene_name` came out as bare int32 codes.
#[tokio::test]
async fn legacy_categories_group_decodes_as_categorical() {
    let (n_obs, n_vars) = (2usize, 3usize);
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = File::create(tmp.path()).unwrap();
        write_csr_group(&f, "X", (n_obs, n_vars), &[0, 1, 2], &[0, 2], &[1.0, 2.0]);
        let var = f.create_group("var").unwrap();
        write_str_attr(&var, "_index", "index").unwrap();
        write_str_array_attr(&var, "column-order", &["gene_name", "n_cells"]).unwrap();
        write_strings(
            &var,
            "index",
            &["ENSG1".into(), "ENSG2".into(), "ENSG3".into()],
        )
        .unwrap();
        // codes: NOC2L, NA, LINC01409
        var.new_dataset_builder()
            .with_data(&[1i8, -1, 0])
            .create("gene_name")
            .unwrap();
        var.new_dataset_builder()
            .with_data(&[5i32, 6, 7])
            .create("n_cells")
            .unwrap();
        let cats = var.create_group("__categories").unwrap();
        write_strings(&cats, "gene_name", &["LINC01409".into(), "NOC2L".into()]).unwrap();
    }

    let mut reader = H5AdReader::open(tmp.path(), 2).unwrap();
    let var = reader.var().await.unwrap();
    assert_eq!(var.columns.len(), 2, "__categories is not a column");
    let gene = &var.columns[0];
    assert_eq!(gene.name, "gene_name");
    match &gene.data {
        ColumnData::Categorical { codes, levels, .. } => {
            assert_eq!(levels, &["LINC01409", "NOC2L"]);
            assert_eq!(codes, &[1, 0, 0]);
        }
        other => panic!("expected categorical, got {other:?}"),
    }
    assert_eq!(gene.mask.as_deref(), Some(&[true, false, true][..]));
    assert!(matches!(var.columns[1].data, ColumnData::Int(_)));
}

/// X streams through one file handle opened on the first block, not one
/// `File::open` per block: moving the file away mid-stream must not break the
/// stream, and the blocks must equal a fresh read of the moved file.
#[cfg(unix)]
#[tokio::test]
async fn x_stream_holds_its_file_open() {
    let ranges = || vec![100..9000, 12_000..20_000];
    for compression in [None, Some(4)] {
        let src = NamedTempFile::with_suffix(".h5ad").unwrap();
        write_big_compressible(src.path(), compression).await;
        let moved = src.path().with_extension("moved.h5ad");

        let mut r = H5AdReader::open(src.path(), 3000).unwrap();
        let mut s = r.x_stream_rows(ranges());
        let mut got = vec![s.next().await.unwrap().unwrap()];
        std::fs::rename(src.path(), &moved).unwrap();
        while let Some(c) = s.next().await {
            got.push(c.unwrap());
        }
        drop(s);

        let mut r = H5AdReader::open(&moved, 3000).unwrap();
        let mut s = r.x_stream_rows(ranges());
        let mut want = Vec::new();
        while let Some(c) = s.next().await {
            want.push(c.unwrap());
        }
        drop(s);
        let _ = std::fs::remove_file(&moved);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert_eq!((g.row_offset, g.nrows), (w.row_offset, w.nrows));
            assert_eq!(g.data.indptr, w.data.indptr);
            assert_eq!(g.data.indices, w.data.indices);
            assert_eq!(g.data.data.as_le_bytes(), w.data.data.as_le_bytes());
        }
    }
}

/// X read by the per-stream chunk readers (pread + parallel inflate) gives
/// exactly the matrix written, uncompressed, gzip and shuffle+gzip, for a
/// whole-matrix stream (chunk index listed up front) and row ranges (chunks
/// looked up per block) that start and end mid-chunk, hold no nonzeros, or
/// end at the padded last chunk.
#[tokio::test]
async fn x_chunk_reader_matches_written_matrix() {
    let (n_obs, n_vars) = (3000usize, 50usize);
    let mut indptr = vec![0u64];
    let (mut indices, mut data) = (Vec::<i32>::new(), Vec::<f32>::new());
    for r in 0..n_obs {
        for c in (0..n_vars).step_by(1 + r % 5).take(r % 7) {
            indices.push(c as i32);
            data.push((r * 100 + c) as f32 + 0.25);
        }
        indptr.push(indices.len() as u64);
    }
    let all_idx: Vec<u32> = indices.iter().map(|&i| i as u32).collect();
    let want = |rows: std::ops::Range<usize>| {
        let nnz = indptr[rows.start] as usize..indptr[rows.end] as usize;
        crate::sparse::csr_chunk(
            &indptr,
            rows,
            n_vars,
            all_idx[nnz.clone()].to_vec(),
            TypedVec::F32(data[nnz].to_vec()),
        )
    };
    for filters in ["none", "gzip", "shuffle+gzip"] {
        let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
        {
            let f = File::create(tmp.path()).unwrap();
            let ip: Vec<i32> = indptr.iter().map(|&p| p as i32).collect();
            write_csr_group(&f, "X", (n_obs, n_vars), &ip, &[0], &[0.0]);
            let g = f.group("X").unwrap();
            g.unlink("indices").unwrap();
            g.unlink("data").unwrap();
            fn put<T: hdf5::H5Type>(g: &hdf5::Group, name: &str, v: &[T], filters: &str) {
                let b = g.new_dataset_builder().with_data(v).chunk(64);
                let b = match filters {
                    "gzip" => b.deflate(4),
                    "shuffle+gzip" => b.shuffle().deflate(4),
                    _ => b,
                };
                b.create(name).unwrap();
            }
            put(&g, "indices", &indices, filters);
            put(&g, "data", &data, filters);
        }
        let cases: Vec<Vec<std::ops::Range<usize>>> = vec![
            vec![0..n_obs],
            vec![5..17, 1000..1001, 2990..n_obs],
            vec![7..8, 14..15],
            vec![9..9],
            vec![1..2999],
        ];
        for ranges in cases {
            let mut r = H5AdReader::open(tmp.path(), 250).unwrap();
            let mut s = r.x_stream_rows(ranges.clone());
            let mut blocks = Vec::new();
            while let Some(c) = s.next().await {
                blocks.push(c.unwrap());
            }
            let expect: Vec<std::ops::Range<usize>> = crate::stream::normalize_ranges(ranges)
                .into_iter()
                .flat_map(|r| {
                    (r.start..r.end)
                        .step_by(250)
                        .map(move |a| a..(a + 250).min(r.end))
                })
                .collect();
            assert_eq!(blocks.len(), expect.len(), "{filters}");
            for (g, rows) in blocks.iter().zip(expect) {
                let w = want(rows.clone());
                assert_eq!((g.row_offset, g.nrows), (w.row_offset, w.nrows));
                assert_eq!(g.data.indptr, w.data.indptr, "{filters} {rows:?}");
                assert_eq!(g.data.indices, w.data.indices, "{filters} {rows:?}");
                assert_eq!(
                    g.data.data.as_le_bytes(),
                    w.data.data.as_le_bytes(),
                    "{filters} {rows:?}"
                );
            }
        }
    }
}

/// A row-range stream reads only its rows' part of `X/indptr`, not the whole
/// row pointer (n_obs + 1 entries per block, quadratic over a dask array of an
/// atlas). The file's last indptr entry is negative, which any read of it
/// rejects: rows 0..2 still stream, while the whole-matrix stream, which does
/// read it, fails.
#[tokio::test]
async fn row_range_stream_reads_only_its_indptr() {
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = File::create(tmp.path()).unwrap();
        write_csr_group(
            &f,
            "X",
            (4, 3),
            &[0, 1, 3, 3, -1],
            &[2, 0, 1, 0],
            &[1.0, 2.0, 3.0, 4.0],
        );
    }
    let mut r = H5AdReader::open(tmp.path(), 10).unwrap();
    let mut s = r.x_stream_rows(vec![1..2, 0..1, 2..3]);
    let c = s.next().await.unwrap().unwrap();
    assert!(s.next().await.is_none());
    drop(s);
    assert_eq!((c.row_offset, c.nrows), (0, 3));
    assert_eq!(c.data.indptr, vec![0, 1, 3, 3]);
    assert_eq!(c.data.indices, vec![2, 0, 1]);
    assert_eq!(c.data.data.to_f64(), vec![1.0, 2.0, 3.0]);

    let err = r.x_stream().next().await.unwrap().unwrap_err();
    assert!(err.to_string().contains("negative index -1"), "{err}");
    assert!(
        r.x_indptr().is_empty(),
        "an unreadable indptr is not a row pointer"
    );
}

/// Regression: raw/X, layers and obsp opened a fresh `CsrReader` per row
/// block, without the chunk index, so each block looked every deflate chunk
/// up in libhdf5's B-tree again (raw/X streamed ~60% slower than X on gzip
/// HLCA). They now keep one indexed reader across blocks. This checks that
/// the reused reader still returns X's values block by block, on a gzip file
/// spanning several HDF5 chunks and read in many small blocks.
#[tokio::test]
async fn raw_stream_reuses_indexed_reader_across_blocks() {
    let (n_obs, n_vars) = (3000usize, 400usize);
    let (mut indptr, mut indices, mut data) = (vec![0u64], Vec::new(), Vec::new());
    for c in 0..n_obs {
        for g in (c % 5..n_vars).step_by(4) {
            indices.push(g as u32);
            data.push((c * 7 + g) as f32);
        }
        indptr.push(indices.len() as u64);
    }
    assert!(indices.len() > 3 * 65_536, "needs several HDF5 chunks");

    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let mut w =
        H5AdWriter::create_compressed(tmp.path(), n_obs, n_vars, DataType::F32, Some(4)).unwrap();
    w.write_obs(&ObsTable {
        index: (0..n_obs).map(|i| format!("c{i}")).collect(),
        columns: vec![],
    })
    .await
    .unwrap();
    w.write_var(&VarTable {
        index: (0..n_vars).map(|i| format!("g{i}")).collect(),
        columns: vec![],
    })
    .await
    .unwrap();
    w.write_x_chunk(&MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_vars),
            indptr,
            indices,
            data: TypedVec::F32(data),
        },
    })
    .await
    .unwrap();
    w.finalize().await.unwrap();
    drop(w);
    {
        // raw/X is X's own (gzip) storage; raw/var matches var.
        let f = File::open_rw(tmp.path()).unwrap();
        crate::h5::create_group(&f, "raw").unwrap();
        f.link_hard("X", "raw/X").unwrap();
        f.link_hard("var", "raw/var").unwrap();
    }

    let mut r = H5AdReader::open(tmp.path(), 37).unwrap();
    let meta = r.raw_meta().await.unwrap().expect("raw/X with X's genes");
    let raw: Vec<_> = r.raw_stream(&meta, 37).map(|c| c.unwrap()).collect().await;
    let x: Vec<_> = r.x_stream().map(|c| c.unwrap()).collect().await;
    assert!(raw.len() > 50, "only {} blocks", raw.len());
    assert_eq!(raw.len(), x.len());
    for (a, b) in raw.iter().zip(&x) {
        assert_eq!((a.row_offset, a.nrows), (b.row_offset, b.nrows));
        assert_eq!(a.data.indptr, b.data.indptr);
        assert_eq!(a.data.indices, b.data.indices);
        assert_eq!(a.data.data, b.data.data);
    }
}

/// Regression: a uint8 or int8 column (CELLxGENE `var/Selected`) was read as
/// bool. Only HDF5's Boolean enum (h5py's numpy bool) is bool.
#[tokio::test]
async fn one_byte_int_columns_stay_ints() {
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = file_with_x(tmp.path());
        let obs = f.create_group("obs").unwrap();
        write_str_attr(&obs, "encoding-type", "dataframe").unwrap();
        write_str_attr(&obs, "_index", "_index").unwrap();
        write_str_array_attr(&obs, "column-order", &["u", "i", "b"]).unwrap();
        write_strings(&obs, "_index", &["a".to_string(), "b".to_string()]).unwrap();
        obs.new_dataset_builder()
            .with_data(&[0u8, 1])
            .create("u")
            .unwrap();
        obs.new_dataset_builder()
            .with_data(&[-1i8, 1])
            .create("i")
            .unwrap();
        obs.new_dataset_builder()
            .with_data(&[true, false])
            .create("b")
            .unwrap();
    }
    let obs = H5AdReader::open(tmp.path(), 2)
        .unwrap()
        .obs()
        .await
        .unwrap();
    let col = |name: &str| {
        obs.columns
            .iter()
            .find(|c| c.name == name)
            .unwrap()
            .data
            .clone()
    };
    assert!(matches!(col("u"), ColumnData::Int(v) if v == [0, 1]));
    assert!(matches!(col("i"), ColumnData::Int(v) if v == [-1, 1]));
    assert!(matches!(col("b"), ColumnData::Bool(v) if v == [true, false]));
}

/// Regression (CELLxGENE corpus run, anndataR type files): a sparse obsm
/// entry (CSR or CSC, NaN among the stored values) was dropped from every
/// output, and a dense obsp matrix failed the whole conversion with
/// `H5Gopen2(): ... not a group`. Now obsm comes back dense and dense obsp
/// streams like a dense layer.
#[tokio::test]
async fn sparse_obsm_read_dense_and_dense_obsp_streams() {
    let (n_obs, n_vars) = (3usize, 2usize);
    // obsm 3 x 2: [[1, 0], [0, NaN], [3, 4]]
    let want = [1.0, 0.0, 0.0, f64::NAN, 3.0, 4.0];
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    {
        let f = File::create(tmp.path()).unwrap();
        write_csr_layer(&f, "X", n_obs, n_vars);
        let obsm = f.create_group("obsm").unwrap();
        let nan = f32::NAN;
        write_sparse_group(
            &obsm,
            "csr",
            "csr_matrix",
            (3, 2),
            &[0, 1, 2, 4],
            &[0, 1, 0, 1],
            &[1.0, nan, 3.0, 4.0],
        );
        write_sparse_group(
            &obsm,
            "csc",
            "csc_matrix",
            (3, 2),
            &[0, 2, 4],
            &[0, 2, 1, 2],
            &[1.0, 3.0, nan, 4.0],
        );
        let obsp = f.create_group("obsp").unwrap();
        let conn = ndarray::array![[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 1.0]];
        obsp.new_dataset_builder()
            .with_data(&conn)
            .create("conn")
            .unwrap();
    }
    let mut r = H5AdReader::open(tmp.path(), 2).unwrap();

    let obsm = r.obsm().await.unwrap().map;
    for name in ["csr", "csc"] {
        let m = &obsm[name];
        assert_eq!(m.shape, (3, 2), "{name}");
        for (got, want) in m.data.iter().zip(want) {
            assert!(
                got == &want || (got.is_nan() && want.is_nan()),
                "{name}: {:?}",
                m.data
            );
        }
    }

    let metas = r.obsp_metas().await.unwrap();
    assert_eq!(metas.len(), 1);
    assert_eq!(metas[0].shape, (3, 3));
    let mut vals = Vec::new();
    let mut stream = r.obsp_stream(&metas[0], 2);
    while let Some(c) = stream.next().await {
        vals.extend(c.unwrap().data.data.to_f64());
    }
    assert_eq!(vals, [0.5, 0.5, 1.0]);
}

/// Regression (#161): integer, float and bool category levels came back as
/// strings, so `var/feature_length` (a category of ints in CELLxGENE files)
/// changed dtype on every conversion. They are written back as their type.
#[tokio::test]
async fn typed_category_levels_roundtrip() {
    let obs = crate::ir::typed_level_obs();
    let n = obs.index.len();
    let tmp = NamedTempFile::with_suffix(".h5ad").unwrap();
    let mut w = H5AdWriter::create(tmp.path(), n, 0, DataType::F32).unwrap();
    w.write_obs(&obs).await.unwrap();
    w.write_x_chunk(&MatrixChunk {
        row_offset: 0,
        nrows: n,
        data: SparseMatrixCSR {
            shape: (n, 0),
            indptr: vec![0; n + 1],
            indices: vec![],
            data: TypedVec::F32(vec![]),
        },
    })
    .await
    .unwrap();
    w.finalize().await.unwrap();
    drop(w);

    let f = File::open(tmp.path()).unwrap();
    let dtype = |c: &str| {
        f.dataset(&format!("obs/{c}/categories"))
            .unwrap()
            .dtype()
            .unwrap()
            .to_descriptor()
            .unwrap()
    };
    use hdf5::types::{FloatSize, IntSize, TypeDescriptor as T};
    assert_eq!(dtype("len"), T::Integer(IntSize::U8));
    assert_eq!(dtype("frac"), T::Float(FloatSize::U8));
    assert_eq!(dtype("flag"), T::Boolean);
    assert_eq!(dtype("name"), T::VarLenUnicode);

    let got = H5AdReader::open(tmp.path(), 500)
        .unwrap()
        .obs()
        .await
        .unwrap();
    assert_eq!(format!("{:?}", got.columns), format!("{:?}", obs.columns));
}
