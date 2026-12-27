use super::reader::{detect_sparse_group_kind, SparseGroupKind};
use super::*;
use futures::StreamExt;
use hdf5::types::VarLenUnicode;
use hdf5::File;
use hdf5::Group;
use ndarray::Array1;
use std::str::FromStr;

use crate::dtype::*;
use crate::golden::golden;
use crate::ir::*;
use crate::stream::{DatasetReader, DatasetWriter};

const NORMAN_FIXTURE: &str = "../../tests/fixtures/norman_subset.h5ad";

#[test]
fn test_detect_sparse_group_kind_bpcells_layer() {
    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let path = tmp.path();

    let file = File::create(path).unwrap();
    file.create_group("assays").unwrap();
    file.create_group("assays/RNA").unwrap();
    let grp = file.create_group("assays/RNA/data").unwrap();

    let version = VarLenUnicode::from_str("packed-uint-matrix-v2").unwrap_or_default();
    let attr = grp
        .new_attr::<VarLenUnicode>()
        .shape(())
        .create("version")
        .unwrap();
    attr.write_scalar(&version).unwrap();

    let shape = Array1::from_vec(vec![4u32, 3u32]);
    grp.new_dataset::<u32>()
        .shape(shape.len())
        .create("shape")
        .unwrap()
        .write(&shape)
        .unwrap();

    let idxptr = Array1::from_vec(vec![0u64, 1, 3, 4, 4]);
    grp.new_dataset::<u64>()
        .shape(idxptr.len())
        .create("idxptr")
        .unwrap()
        .write(&idxptr)
        .unwrap();

    drop(file);

    let file = File::open(path).unwrap();
    assert_eq!(
        detect_sparse_group_kind(&file, "assays/RNA/data"),
        Some(SparseGroupKind::BpCells)
    );
}

#[tokio::test]
async fn test_open_shape() {
    let Some(golden_file) = golden("pbmc3k.h5seurat") else {
        return;
    };
    let reader = H5SeuratReader::open(&golden_file, 1000, None, None).unwrap();
    let (n_obs, n_vars) = reader.shape();
    assert_eq!(n_obs, 2700, "expected 2700 cells");
    assert_eq!(n_vars, 13714, "expected 13714 genes");
}

#[tokio::test]
async fn test_obs() {
    let Some(golden_file) = golden("pbmc3k.h5seurat") else {
        return;
    };
    let mut reader = H5SeuratReader::open(&golden_file, 1000, None, None).unwrap();
    let obs = reader.obs().await.unwrap();
    assert_eq!(obs.index.len(), 2700);
    assert!(!obs.columns.is_empty());
    assert!(obs.columns.iter().any(|c| c.name == "nCount_RNA"));
}

#[tokio::test]
async fn test_var() {
    let Some(golden_file) = golden("pbmc3k.h5seurat") else {
        return;
    };
    let mut reader = H5SeuratReader::open(&golden_file, 1000, None, None).unwrap();
    let var = reader.var().await.unwrap();
    assert_eq!(var.index.len(), 13714);
    assert!(!var.columns.is_empty(), "expected meta.features columns");
    assert!(var.columns.iter().any(|c| c.name == "vf.vst.mean"));
    assert!(var.columns.iter().any(|c| c.name == "vf.vst.variable"));
    // vf.vst.variable should be Bool
    let hvg_col = var
        .columns
        .iter()
        .find(|c| c.name == "vf.vst.variable")
        .unwrap();
    assert!(matches!(hvg_col.data, crate::ir::ColumnData::Bool(_)));
}

#[tokio::test]
async fn test_obsm() {
    let Some(golden_file) = golden("pbmc3k.h5seurat") else {
        return;
    };
    let mut reader = H5SeuratReader::open(&golden_file, 1000, None, None).unwrap();
    let obsm = reader.obsm().await.unwrap();
    assert!(obsm.map.contains_key("X_pca"), "missing X_pca");
    assert!(obsm.map.contains_key("X_umap"), "missing X_umap");
    assert_eq!(obsm.map["X_pca"].shape, (2700, 30));
    assert_eq!(obsm.map["X_umap"].shape, (2700, 2));
}

#[tokio::test]
async fn test_stream_coverage() {
    let Some(golden_file) = golden("pbmc3k.h5seurat") else {
        return;
    };
    let mut reader = H5SeuratReader::open(&golden_file, 1000, None, None).unwrap();
    let mut total_cells = 0usize;
    let mut total_nnz = 0usize;
    let mut stream = reader.x_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.unwrap();
        total_cells += chunk.nrows;
        total_nnz += chunk.data.indices.len();
    }
    assert_eq!(total_cells, 2700);
    assert_eq!(total_nnz, 2282976);
}

#[tokio::test]
async fn test_h5seurat_roundtrip() {
    let Some(golden_file) = golden("pbmc3k.h5seurat") else {
        return;
    };

    let mut reader = H5SeuratReader::open(&golden_file, 500, None, None).unwrap();
    let (n_obs, n_vars) = reader.shape();

    let obs = reader.obs().await.unwrap();
    let var = reader.var().await.unwrap();
    let obsm = reader.obsm().await.unwrap();
    let uns = reader.uns().await.unwrap();

    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let out = tmp.path().to_path_buf();

    let mut writer =
        H5SeuratWriter::create(&out, n_obs, n_vars, DataType::F32, None, None, None, false)
            .unwrap();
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

    // Re-open and verify with H5SeuratReader
    let mut rt = H5SeuratReader::open(&out, 500, None, None).unwrap();
    assert_eq!(rt.shape(), (n_obs, n_vars));

    let rt_obs = rt.obs().await.unwrap();
    assert_eq!(rt_obs.index.len(), n_obs);
    assert_eq!(rt_obs.index[0], obs.index[0]);
    assert_eq!(rt_obs.columns.len(), obs.columns.len());

    let rt_var = rt.var().await.unwrap();
    assert_eq!(rt_var.index.len(), n_vars);
    assert_eq!(rt_var.index[0], var.index[0]);

    let rt_obsm = rt.obsm().await.unwrap();
    assert!(
        rt_obsm.map.contains_key("X_pca"),
        "X_pca missing after roundtrip"
    );
    assert_eq!(rt_obsm.map["X_pca"].shape, obsm.map["X_pca"].shape);

    let mut total_nnz = 0usize;
    let mut stream = rt.x_stream();
    while let Some(chunk) = stream.next().await {
        total_nnz += chunk.unwrap().data.indices.len();
    }
    assert_eq!(total_nnz, 2282976, "nnz changed after H5Seurat roundtrip");
}

// -----------------------------------------------------------------------
// data-layer test (synthetic 3×4 matrix written with layer="data")
// -----------------------------------------------------------------------

#[tokio::test]
async fn test_data_layer() {
    // Write a 3-cell × 4-gene matrix under the "data" layer and read it back.
    let n_obs = 3usize;
    let n_vars = 4usize;

    let obs = ObsTable {
        index: (0..n_obs).map(|i| format!("c{i}")).collect(),
        columns: vec![],
    };
    let var = VarTable {
        index: (0..n_vars).map(|i| format!("g{i}")).collect(),
        columns: vec![],
    };
    // Non-zeros at (0,0),(0,2),(1,1),(1,3),(2,0),(2,3) → nnz = 6
    let chunk = MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_vars),
            indptr: vec![0, 2, 4, 6],
            indices: vec![0, 2, 1, 3, 0, 3],
            data: TypedVec::F32(vec![1.1, 2.2, 3.3, 4.4, 5.5, 6.6]),
        },
    };

    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let out = tmp.path().to_path_buf();

    let mut writer = H5SeuratWriter::create(
        &out,
        n_obs,
        n_vars,
        DataType::F32,
        None,
        Some("data"),
        None,
        false,
    )
    .unwrap();
    writer.write_obs(&obs).await.unwrap();
    writer.write_var(&var).await.unwrap();
    writer.write_obsm(&Embeddings::default()).await.unwrap();
    writer.write_uns(&UnsTable::default()).await.unwrap();
    writer.write_x_chunk(&chunk).await.unwrap();
    writer.finalize().await.unwrap();
    drop(writer);

    let mut reader = H5SeuratReader::open(&out, 100, None, Some("data")).unwrap();
    assert_eq!(reader.shape(), (n_obs, n_vars));

    let mut total_nnz = 0usize;
    let mut stream = reader.x_stream();
    while let Some(c) = stream.next().await {
        total_nnz += c.unwrap().data.indices.len();
    }
    assert_eq!(total_nnz, 6, "nnz mismatch for data layer");
}

// -----------------------------------------------------------------------
// assay-resolution regression: a file whose only assay is "SCT" (as in the
// Azimuth pbmc_multimodal reference) must resolve rather than crash on the
// hardcoded default "RNA" (missing assays/RNA → H5Gopen2 component not found).
// -----------------------------------------------------------------------

#[tokio::test]
async fn test_missing_assay_falls_back() {
    let n_obs = 3usize;
    let n_vars = 4usize;
    let obs = ObsTable {
        index: (0..n_obs).map(|i| format!("c{i}")).collect(),
        columns: vec![],
    };
    let var = VarTable {
        index: (0..n_vars).map(|i| format!("g{i}")).collect(),
        columns: vec![],
    };
    let chunk = MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_vars),
            indptr: vec![0, 2, 4, 6],
            indices: vec![0, 2, 1, 3, 0, 3],
            data: TypedVec::F32(vec![1.1, 2.2, 3.3, 4.4, 5.5, 6.6]),
        },
    };

    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let out = tmp.path().to_path_buf();

    // Write the matrix under an "SCT" assay only — there is no "RNA".
    let mut writer = H5SeuratWriter::create(
        &out,
        n_obs,
        n_vars,
        DataType::F32,
        Some("SCT"),
        None,
        None,
        false,
    )
    .unwrap();
    writer.write_obs(&obs).await.unwrap();
    writer.write_var(&var).await.unwrap();
    writer.write_obsm(&Embeddings::default()).await.unwrap();
    writer.write_uns(&UnsTable::default()).await.unwrap();
    writer.write_x_chunk(&chunk).await.unwrap();
    writer.finalize().await.unwrap();
    drop(writer);

    // Default assay "RNA" is absent — the reader must resolve to "SCT" instead
    // of failing. (Pre-fix this panicked on H5Gopen2 "component not found".)
    let mut reader = H5SeuratReader::open(&out, 100, None, None).unwrap();
    assert_eq!(reader.shape(), (n_obs, n_vars));

    let mut total_nnz = 0usize;
    let mut stream = reader.x_stream();
    while let Some(c) = stream.next().await {
        total_nnz += c.unwrap().data.indices.len();
    }
    assert_eq!(total_nnz, 6, "should stream the SCT assay's matrix");
}

// -----------------------------------------------------------------------
// uns / misc pass-through test
// -----------------------------------------------------------------------

#[tokio::test]
async fn test_uns_misc_passthrough() {
    // Create a minimal valid H5Seurat with H5SeuratWriter, then inject a
    // misc/ group.  Verify that uns() surfaces it as JSON.
    let obs = ObsTable {
        index: vec!["c0".into()],
        columns: vec![],
    };
    let var = VarTable {
        index: vec!["g0".into()],
        columns: vec![],
    };
    let chunk = MatrixChunk {
        row_offset: 0,
        nrows: 1,
        data: SparseMatrixCSR {
            shape: (1, 1),
            indptr: vec![0, 1],
            indices: vec![0],
            data: TypedVec::F32(vec![1.0]),
        },
    };

    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let path = tmp.path().to_path_buf();

    let mut writer =
        H5SeuratWriter::create(&path, 1, 1, DataType::F32, None, None, None, false).unwrap();
    writer.write_obs(&obs).await.unwrap();
    writer.write_var(&var).await.unwrap();
    writer.write_obsm(&Embeddings::default()).await.unwrap();
    writer.write_uns(&UnsTable::default()).await.unwrap();
    writer.write_x_chunk(&chunk).await.unwrap();
    writer.finalize().await.unwrap();
    drop(writer);

    // Inject misc/ with a scalar dataset and a numeric array
    {
        let file = File::open_rw(&path).unwrap();
        let misc = file
            .group("misc")
            .or_else(|_| file.create_group("misc"))
            .unwrap();
        let ds = misc
            .new_dataset::<f64>()
            .shape(3)
            .create("weights")
            .unwrap();
        ds.write(&Array1::from_vec(vec![0.1f64, 0.2, 0.3])).unwrap();
    }

    let mut reader = H5SeuratReader::open(&path, 100, None, None).unwrap();
    let uns = reader.uns().await.unwrap();

    assert!(uns.raw.is_object(), "uns.raw should be a JSON object");
    assert!(
        uns.raw.get("weights").is_some(),
        "misc/weights missing from uns"
    );
    assert_eq!(uns.raw["weights"], serde_json::json!([0.1, 0.2, 0.3]));
}

// -----------------------------------------------------------------------
// Slot parity: layers, obsp, varm write → read roundtrip (synthetic)
// -----------------------------------------------------------------------

#[tokio::test]
async fn test_slot_parity_roundtrip() {
    // 3 cells × 4 genes synthetic dataset.
    let n_obs = 3usize;
    let n_vars = 4usize;

    let obs = ObsTable {
        index: vec!["c0".into(), "c1".into(), "c2".into()],
        columns: vec![],
    };
    let var = VarTable {
        index: vec!["g0".into(), "g1".into(), "g2".into(), "g3".into()],
        columns: vec![],
    };

    // X: sparse 3×4, 4 non-zeros
    let x_chunk = MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_vars),
            indptr: vec![0, 2, 3, 4],
            indices: vec![0, 2, 1, 3],
            data: TypedVec::F32(vec![1.0, 2.0, 3.0, 4.0]),
        },
    };

    // layers["data"]: sparse chunk (n_vars × n_obs stored as CSR in H5Seurat convention)
    // Like X, a layer is cells x genes (n_obs x n_vars).
    let layer_chunk = MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_vars),
            indptr: vec![0, 1, 2, 3],
            indices: vec![1, 0, 2],
            data: TypedVec::F32(vec![10.0, 20.0, 30.0]),
        },
    };
    let layer_meta = SparseMatrixMeta {
        name: "data".into(),
        shape: (n_obs, n_vars),
        indptr: vec![0, 1, 2, 3],
    };

    // obsp["knn"]: 3×3 cell-cell graph
    let obsp_chunk = MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_obs),
            indptr: vec![0, 1, 2, 3],
            indices: vec![1, 2, 0],
            data: TypedVec::F32(vec![0.5, 0.6, 0.7]),
        },
    };
    let obsp_meta = SparseMatrixMeta {
        name: "knn".into(),
        shape: (n_obs, n_obs),
        indptr: vec![0, 1, 2, 3],
    };

    // varm["X_pca"]: 4 genes × 2 PCs
    let varm_mat = DenseMatrix {
        shape: (n_vars, 2),
        data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    };
    let mut varm = Varm::default();
    varm.map.insert("X_pca".into(), varm_mat.clone());

    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let path = tmp.path().to_path_buf();

    let mut writer =
        H5SeuratWriter::create(&path, n_obs, n_vars, DataType::F32, None, None, None, false)
            .unwrap();
    writer.write_obs(&obs).await.unwrap();
    writer.write_var(&var).await.unwrap();
    writer.write_obsm(&Embeddings::default()).await.unwrap();
    writer.write_uns(&UnsTable::default()).await.unwrap();

    // Stream layer "data"
    writer
        .begin_sparse("layers", "data", &layer_meta)
        .await
        .unwrap();
    writer.write_sparse_chunk(&layer_chunk).await.unwrap();
    writer.end_sparse().await.unwrap();

    // Stream obsp "knn"
    writer
        .begin_sparse("obsp", "knn", &obsp_meta)
        .await
        .unwrap();
    writer.write_sparse_chunk(&obsp_chunk).await.unwrap();
    writer.end_sparse().await.unwrap();

    writer.write_varm(&varm).await.unwrap();
    writer.write_x_chunk(&x_chunk).await.unwrap();
    writer.finalize().await.unwrap();
    drop(writer);

    // Layers and graphs keep the source dtype (f32 here); they used to be
    // widened to f64, which doubled the size of a counts layer.
    let f = hdf5::File::open(&path).unwrap();
    for ds in ["assays/RNA/data/data", "graphs/knn/data"] {
        let d = f.dataset(ds).unwrap();
        assert!(d.dtype().unwrap().is::<f32>(), "{ds} is not f32");
    }
    drop(f);

    // Re-read and verify
    let mut reader = H5SeuratReader::open(&path, 100, None, None).unwrap();
    assert_eq!(reader.shape(), (n_obs, n_vars));

    let layer_metas = reader.layer_metas().await.unwrap();
    assert!(
        layer_metas.iter().any(|m| m.name == "data"),
        "layers['data'] missing"
    );
    // Stream the layer in its own block so the borrow on `reader` ends before
    // the next `&mut self` call.
    let all_indices: Vec<u32> = {
        let lm = layer_metas.iter().find(|m| m.name == "data").unwrap();
        assert_eq!(lm.shape, layer_meta.shape);
        assert_eq!(lm.indptr, layer_meta.indptr);
        let mut indices = Vec::new();
        let mut stream = reader.layer_stream(lm, 100);
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.unwrap();
            indices.extend_from_slice(&chunk.data.indices);
        }
        indices
    };
    assert_eq!(all_indices, layer_chunk.data.indices);

    let obsp_metas = reader.obsp_metas().await.unwrap();
    assert!(
        obsp_metas.iter().any(|m| m.name == "knn"),
        "obsp['knn'] missing"
    );
    let om = obsp_metas.iter().find(|m| m.name == "knn").unwrap();
    assert_eq!(om.shape, obsp_meta.shape);

    let rt_varm = reader.varm().await.unwrap();
    assert!(rt_varm.map.contains_key("X_pca"), "varm['X_pca'] missing");
    let rt_pca = &rt_varm.map["X_pca"];
    assert_eq!(rt_pca.shape, varm_mat.shape);
    for (a, b) in rt_pca.data.iter().zip(varm_mat.data.iter()) {
        assert!((a - b).abs() < 1e-10, "varm data mismatch: {a} vs {b}");
    }
}

// --- Norman obs round-trip: H5AD → H5Seurat → read back ---

#[tokio::test]
async fn test_norman_obs_roundtrip() {
    use crate::h5ad::H5AdReader;
    use tempfile::NamedTempFile;

    // Read the Norman subset H5AD.
    let fixture = std::path::Path::new(NORMAN_FIXTURE);
    let mut src = H5AdReader::open(fixture, 500).unwrap();
    let (n_obs, n_vars) = src.shape();
    let src_obs = src.obs().await.unwrap();
    let src_var = src.var().await.unwrap();
    let src_obsm = src.obsm().await.unwrap();
    let src_uns = src.uns().await.unwrap();

    let src_col_names: Vec<&str> = src_obs.columns.iter().map(|c| c.name.as_str()).collect();
    eprintln!("source obs columns: {src_col_names:?}");

    // Convert to H5Seurat.
    let tmp = NamedTempFile::with_suffix(".h5seurat").unwrap();
    let out = tmp.path().to_path_buf();

    let mut writer =
        H5SeuratWriter::create(&out, n_obs, n_vars, src.dtype(), None, None, None, false).unwrap();
    writer.write_obs(&src_obs).await.unwrap();
    writer.write_var(&src_var).await.unwrap();
    writer.write_obsm(&src_obsm).await.unwrap();
    writer.write_uns(&src_uns).await.unwrap();
    {
        let mut stream = src.x_stream();
        while let Some(chunk) = stream.next().await {
            writer.write_x_chunk(&chunk.unwrap()).await.unwrap();
        }
    }
    // Skip layers — the "counts" layer would collide with the X path in H5Seurat.
    // Obs fidelity is what this test exercises.
    writer.finalize().await.unwrap();
    drop(writer);

    // Read back via H5SeuratReader and check obs fidelity.
    let mut rt = H5SeuratReader::open(&out, 500, None, None).unwrap();
    assert_eq!(
        rt.shape(),
        (n_obs, n_vars),
        "shape mismatch after round-trip"
    );

    let rt_obs = rt.obs().await.unwrap();
    assert_eq!(rt_obs.index.len(), n_obs, "obs index length mismatch");

    // Every source column must survive the round-trip.
    for src_col in &src_obs.columns {
        let rt_col = rt_obs
            .columns
            .iter()
            .find(|c| c.name == src_col.name)
            .unwrap_or_else(|| panic!("obs column '{}' missing after round-trip", src_col.name));

        // Dtype class must be preserved; int64 comes back int32 (R has no
        // int64, and these values fit).
        let kind = |d: &ColumnData| match d.dtype_str() {
            "int64" => "int32",
            s => s,
        };
        let src_kind = kind(&src_col.data);
        let rt_kind = kind(&rt_col.data);
        assert_eq!(
            src_kind, rt_kind,
            "obs column '{}' changed dtype after round-trip",
            src_col.name
        );
    }

    eprintln!(
        "norman obs round-trip OK: {n_obs} cells, {} columns",
        rt_obs.columns.len()
    );
}

/// Regression: `--seuratdisk-compat` must produce a file `LoadH5Seurat` accepts.
///
/// It used to write the root attributes and scaffold groups but leave every
/// reduction group bare, so validation failed with "Attribute does not exist"
/// as soon as the source had embeddings — which almost every real dataset does.
/// Asserted on the file rather than by calling into R so the check runs in CI
/// without an R toolchain; `tests/r/` covers the actual load.
#[tokio::test]
async fn test_seuratdisk_compat_attributes_reductions() {
    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let out = tmp.path().to_path_buf();

    let mut obsm = Embeddings::default();
    for (key, n_comps) in [("X_pca", 2usize), ("X_umap", 2), ("X_harmony", 2)] {
        obsm.map.insert(
            key.to_string(),
            DenseMatrix {
                shape: (2, n_comps),
                data: vec![0.0; 2 * n_comps],
            },
        );
    }

    let mut writer =
        H5SeuratWriter::create(&out, 2, 2, DataType::F32, None, None, None, true).unwrap();
    writer.write_obsm(&obsm).await.unwrap();
    writer.finalize().await.unwrap();
    drop(writer);

    let f = File::open(&out).unwrap();
    let read_attr = |grp: &Group, name: &str| -> String {
        grp.attr(name)
            .unwrap_or_else(|_| panic!("missing attribute '{name}'"))
            .read_scalar::<VarLenUnicode>()
            .unwrap()
            .to_string()
    };

    // Root attributes SeuratDisk validates before touching anything else.
    let root = f.group("/").unwrap();
    assert_eq!(read_attr(&root, "version"), "3.1.5.9900");
    assert_eq!(read_attr(&root, "active.assay"), "RNA");

    // Every reduction needs active.assay + key; the key follows Seurat's own
    // naming, which special-cases pca rather than upper-casing the name.
    for (red, want_key) in [("pca", "PC_"), ("umap", "UMAP_"), ("harmony", "HARMONY_")] {
        let grp = f.group(&format!("reductions/{red}")).unwrap();
        assert_eq!(read_attr(&grp, "active.assay"), "RNA", "reductions/{red}");
        assert_eq!(read_attr(&grp, "key"), want_key, "reductions/{red}");
    }
}

/// Without the flag scx writes its lean Seurat-v5/BPCells layout, which
/// deliberately carries none of that scaffolding.
#[tokio::test]
async fn test_lean_output_has_no_seuratdisk_attributes() {
    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let out = tmp.path().to_path_buf();

    let mut obsm = Embeddings::default();
    obsm.map.insert(
        "X_pca".to_string(),
        DenseMatrix {
            shape: (2, 2),
            data: vec![0.0; 4],
        },
    );

    let mut writer =
        H5SeuratWriter::create(&out, 2, 2, DataType::F32, None, None, None, false).unwrap();
    writer.write_obsm(&obsm).await.unwrap();
    writer.finalize().await.unwrap();
    drop(writer);

    let f = File::open(&out).unwrap();
    assert!(f.group("/").unwrap().attr("version").is_err());
    assert!(f.group("reductions/pca").unwrap().attr("key").is_err());
}

// -----------------------------------------------------------------------
// varm: loadings aligned to var by feature name, other-assay reductions skipped
// -----------------------------------------------------------------------

/// SeuratDisk stores a reduction's loadings as (k, n_features) over its own
/// `features` list and tags it with `active.assay`. Regression for the Azimuth
/// PBMC export where `varm/X_apca` came out (50, 224) for 228 vars and the SCT
/// reductions' loadings landed in the ADT file.
#[tokio::test]
async fn varm_is_scattered_onto_var_and_filtered_by_assay() {
    let (n_obs, n_vars) = (2usize, 4usize);
    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let path = tmp.path().to_path_buf();
    {
        let mut writer =
            H5SeuratWriter::create(&path, n_obs, n_vars, DataType::F32, None, None, None, false)
                .unwrap();
        writer
            .write_obs(&ObsTable {
                index: vec!["c0".into(), "c1".into()],
                columns: vec![],
            })
            .await
            .unwrap();
        writer
            .write_var(&VarTable {
                index: vec!["g0".into(), "g1".into(), "g2".into(), "g3".into()],
                columns: vec![],
            })
            .await
            .unwrap();
        writer.write_obsm(&Embeddings::default()).await.unwrap();
        writer
            .write_x_chunk(&MatrixChunk {
                row_offset: 0,
                nrows: n_obs,
                data: SparseMatrixCSR {
                    shape: (n_obs, n_vars),
                    indptr: vec![0, 1, 2],
                    indices: vec![0, 3],
                    data: TypedVec::F32(vec![1.0, 2.0]),
                },
            })
            .await
            .unwrap();
        writer.finalize().await.unwrap();
    }

    // Hand-write the reductions the way SeuratDisk lays them out.
    let file = File::open_rw(&path).unwrap();
    let reds = file
        .group("reductions")
        .or_else(|_| file.create_group("reductions"))
        .unwrap();
    let put_reduction =
        |name: &str, assay: &str, feats: &[&str], loadings: ndarray::Array2<f64>| {
            let g = reds.create_group(name).unwrap();
            let v = VarLenUnicode::from_str(assay).unwrap();
            g.new_attr::<VarLenUnicode>()
                .create("active.assay")
                .unwrap()
                .write_scalar(&v)
                .unwrap();
            let feats: Vec<VarLenUnicode> = feats
                .iter()
                .map(|s| VarLenUnicode::from_str(s).unwrap())
                .collect();
            g.new_dataset_builder()
                .with_data(&feats)
                .create("features")
                .unwrap();
            g.new_dataset_builder()
                .with_data(&loadings)
                .create("feature.loadings")
                .unwrap();
        };
    // pca on RNA: 2 PCs over 3 of the 4 vars, in a different order than var.
    put_reduction(
        "pca",
        "RNA",
        &["g3", "g1", "g0"],
        ndarray::arr2(&[[31.0, 11.0, 1.0], [32.0, 12.0, 2.0]]),
    );
    // apca on another assay: must not appear in RNA's varm.
    put_reduction(
        "apca",
        "ADT",
        &["a0", "a1"],
        ndarray::arr2(&[[1.0, 2.0], [3.0, 4.0]]),
    );
    drop(file);

    let mut reader = H5SeuratReader::open(&path, 100, None, None).unwrap();
    let varm = reader.varm().await.unwrap();
    assert!(
        !varm.map.contains_key("X_apca"),
        "ADT reduction leaked into RNA varm"
    );
    let pca = &varm.map["X_pca"];
    assert_eq!(pca.shape, (n_vars, 2));
    let row = |i: usize| &pca.data[i * 2..i * 2 + 2];
    assert_eq!(row(0), &[1.0, 2.0]);
    assert_eq!(row(1), &[11.0, 12.0]);
    assert!(row(2).iter().all(|v| v.is_nan()), "g2 has no loading: NaN");
    assert_eq!(row(3), &[31.0, 32.0]);
}

/// copy_csr_from_h5ad copies X and raw.X as stored, gzip or unfiltered:
/// same values, dtypes, chunking and filters as the source, no timestamps,
/// and the dims Seurat reads. It refuses (writing nothing) input it can't
/// copy exactly.
#[tokio::test]
async fn dgcmatrix_copies_h5ad_csr_as_stored() {
    let tiny = |f: &str| {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny")
            .join(f)
    };
    let writer = |path: &std::path::Path, dtype| {
        H5SeuratWriter::create(path, 6, 5, dtype, Some("RNA"), Some("data"), None, false).unwrap()
    };

    // Refused: unsorted rows; an X dtype other than the one asked for.
    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let mut w = writer(tmp.path(), DataType::F32);
    let unsorted = tiny("tiny_raw_unsorted_gzip.h5ad");
    assert!(!w.copy_csr_from_h5ad(&unsorted, "X", "data").unwrap());
    assert!(!w.copy_csr_from_h5ad(&unsorted, "raw/X", "counts").unwrap());
    drop(w);
    let mut w = writer(tmp.path(), DataType::F64);
    assert!(!w
        .copy_csr_from_h5ad(&tiny("tiny_raw_gzip.h5ad"), "X", "data")
        .unwrap());
    drop(w);

    // gzip (X and raw.X) and unfiltered (raw.X; this X is f64).
    for (file, groups) in [
        (
            "tiny_raw_gzip.h5ad",
            &[("raw/X", "counts"), ("X", "data")][..],
        ),
        ("tiny_raw.h5ad", &[("raw/X", "counts")][..]),
    ] {
        let src = tiny(file);
        let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
        let mut w = writer(tmp.path(), DataType::F32);
        for (group, slot) in groups {
            assert!(
                w.copy_csr_from_h5ad(&src, group, slot).unwrap(),
                "{file} {group}"
            );
        }
        w.finalize().await.unwrap();
        drop(w);
        // The copied counts group is created untimed (reproducible output).
        crate::h5::assert_untimed(tmp.path());

        let (s, o) = (File::open(&src).unwrap(), File::open(tmp.path()).unwrap());
        for (group, slot) in groups {
            let g = o.group(&format!("assays/RNA/{slot}")).unwrap();
            assert_eq!(g.attr("dims").unwrap().read_raw::<i32>().unwrap(), [5, 6]);
            for name in ["data", "indices", "indptr"] {
                let at = format!("{file} {slot}/{name}");
                let a = s.dataset(&format!("{group}/{name}")).unwrap();
                let b = g.dataset(name).unwrap();
                assert_eq!(
                    a.read_raw::<f64>().unwrap(),
                    b.read_raw::<f64>().unwrap(),
                    "{at}"
                );
                assert_eq!(a.dtype().unwrap().size(), b.dtype().unwrap().size(), "{at}");
                assert_eq!((a.chunk(), a.filters()), (b.chunk(), b.filters()), "{at}");
                let i = b.loc_info().unwrap();
                assert_eq!((i.ctime, i.mtime), (0, 0), "{at} is timestamped");
            }
        }
    }
}

/// A copy skips the row check only when its stored indices match a group
/// already checked. Here raw.X's rows are sorted and X has the same indptr
/// but unsorted indices: raw.X copies, X must still be checked and refused.
#[test]
fn copy_skips_row_check_only_for_identical_indices() {
    let fixtures =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny");
    let src = tempfile::NamedTempFile::with_suffix(".h5ad").unwrap();
    std::fs::copy(fixtures.join("tiny_raw_gzip.h5ad"), src.path()).unwrap();
    {
        let unsorted: Vec<i32> = File::open(fixtures.join("tiny_raw_unsorted_gzip.h5ad"))
            .unwrap()
            .dataset("X/indices")
            .unwrap()
            .read_raw()
            .unwrap();
        let f = File::open_rw(src.path()).unwrap();
        assert_eq!(
            f.dataset("X/indptr").unwrap().read_raw::<i64>().unwrap(),
            f.dataset("raw/X/indptr")
                .unwrap()
                .read_raw::<i64>()
                .unwrap()
        );
        f.unlink("X/indices").unwrap();
        f.new_dataset::<i32>()
            .shape(unsorted.len())
            .chunk(unsorted.len())
            .deflate(4)
            .create("X/indices")
            .unwrap()
            .write(&unsorted)
            .unwrap();
    }
    let out = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let mut w = H5SeuratWriter::create(
        out.path(),
        6,
        5,
        DataType::F32,
        Some("RNA"),
        Some("data"),
        None,
        false,
    )
    .unwrap();
    assert!(w.copy_csr_from_h5ad(src.path(), "raw/X", "counts").unwrap());
    assert!(!w.copy_csr_from_h5ad(src.path(), "X", "data").unwrap());
}

/// A dgCMatrix row-range stream reads only its cells' part of the column
/// pointer (see the h5ad reader's test of the same name). The last `indptr`
/// entry is negative, which any read of it rejects: cells 0..3 still stream,
/// while the whole-matrix stream, which does read it, fails.
#[tokio::test]
async fn row_range_stream_reads_only_its_indptr() {
    let (n_obs, n_vars) = (4usize, 3usize);
    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let out = tmp.path();
    let mut w =
        H5SeuratWriter::create(out, n_obs, n_vars, DataType::F32, None, None, None, false).unwrap();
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
    w.write_obsm(&Embeddings::default()).await.unwrap();
    w.write_uns(&UnsTable::default()).await.unwrap();
    w.write_x_chunk(&MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: SparseMatrixCSR {
            shape: (n_obs, n_vars),
            indptr: vec![0, 1, 3, 3, 4],
            indices: vec![2, 0, 1, 0],
            data: TypedVec::F32(vec![1.0, 2.0, 3.0, 4.0]),
        },
    })
    .await
    .unwrap();
    w.finalize().await.unwrap();
    drop(w);
    {
        let f = File::open_rw(out).unwrap();
        f.unlink("assays/RNA/counts/indptr").unwrap();
        f.group("assays/RNA/counts")
            .unwrap()
            .new_dataset::<i32>()
            .shape(5)
            .create("indptr")
            .unwrap()
            .write(&Array1::from_vec(vec![0i32, 1, 3, 3, -1]))
            .unwrap();
    }

    let mut r = H5SeuratReader::open(out, 10, None, None).unwrap();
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

// -----------------------------------------------------------------------
// Regression (BUGS.md 2026-11-12): graphs went to disk as the CSR arrays of
// the IR matrix, which R reads as a CSC, so R saw every obsp transposed. The
// reader made the same mistake, so a write-then-read round trip passed and a
// symmetric graph hid it. The graph here is asymmetric, arrives in two chunks,
// and is checked on disk in the layout R reads, for both h5seurat writers.
// -----------------------------------------------------------------------

/// The graph [[0, 5, 9], [0, 0, 7], [6, 0, 0]], as (column ids, values) per row.
fn asymmetric_graph_rows() -> Vec<(Vec<u32>, Vec<f64>)> {
    vec![
        (vec![1, 2], vec![5.0, 9.0]),
        (vec![2], vec![7.0]),
        (vec![0], vec![6.0]),
    ]
}

async fn write_asymmetric_graph<W: DatasetWriter>(mut w: W) {
    let csr = |offset, indptr: Vec<u64>, indices: Vec<u32>, data: Vec<f64>| MatrixChunk {
        row_offset: offset,
        nrows: indptr.len() - 1,
        data: SparseMatrixCSR {
            shape: (indptr.len() - 1, 3),
            indptr,
            indices,
            data: TypedVec::F64(data),
        },
    };
    let names = |p: &str| (0..3).map(|i| format!("{p}{i}")).collect::<Vec<_>>();
    w.write_obs(&ObsTable {
        index: names("c"),
        columns: vec![],
    })
    .await
    .unwrap();
    w.write_var(&VarTable {
        index: names("g"),
        columns: vec![],
    })
    .await
    .unwrap();
    w.write_obsm(&Embeddings::default()).await.unwrap();
    w.write_uns(&UnsTable::default()).await.unwrap();
    let meta = SparseMatrixMeta {
        name: "g".into(),
        shape: (3, 3),
        indptr: vec![0, 2, 3, 4],
    };
    w.begin_sparse("obsp", "g", &meta).await.unwrap();
    w.write_sparse_chunk(&csr(0, vec![0, 2, 3], vec![1, 2, 2], vec![5.0, 9.0, 7.0]))
        .await
        .unwrap();
    w.write_sparse_chunk(&csr(2, vec![0, 1], vec![0], vec![6.0]))
        .await
        .unwrap();
    w.end_sparse().await.unwrap();
    w.write_x_chunk(&csr(0, vec![0, 1, 1, 1], vec![0], vec![1.0]))
        .await
        .unwrap();
    w.finalize().await.unwrap();
}

/// The obsp graph as the reader streams it, one chunk per row.
async fn read_graph_rows(path: &std::path::Path) -> Vec<(Vec<u32>, Vec<f64>)> {
    let mut r = H5SeuratReader::open(path, 100, None, None).unwrap();
    let metas = r.obsp_metas().await.unwrap();
    assert_eq!(
        (metas[0].shape, metas[0].indptr.clone()),
        ((3, 3), vec![0, 2, 3, 4])
    );
    let chunks: Vec<_> = r
        .obsp_stream(&metas[0], 1)
        .map(|c| c.unwrap())
        .collect()
        .await;
    chunks
        .iter()
        .map(|c| (c.data.indices.clone(), c.data.data.to_f64()))
        .collect()
}

#[tokio::test]
async fn dgcmatrix_graph_is_written_as_r_reads_it() {
    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let w =
        H5SeuratWriter::create(tmp.path(), 3, 3, DataType::F64, None, None, None, false).unwrap();
    write_asymmetric_graph(w).await;

    // R's dgCMatrix of the graph itself: column pointers, row ids, values.
    let f = File::open(tmp.path()).unwrap();
    let g = f.group("graphs/g").unwrap();
    assert_eq!(
        g.attr("dims").unwrap().read_1d::<i32>().unwrap().to_vec(),
        vec![3, 3]
    );
    let ds = |n: &str| g.dataset(n).unwrap();
    assert_eq!(
        ds("indptr").read_1d::<i64>().unwrap().to_vec(),
        vec![0, 1, 2, 4]
    );
    assert_eq!(
        ds("indices").read_1d::<i32>().unwrap().to_vec(),
        vec![2, 0, 0, 1]
    );
    assert_eq!(
        ds("data").read_1d::<f64>().unwrap().to_vec(),
        vec![6.0, 5.0, 9.0, 7.0]
    );
    drop(f);

    assert_eq!(read_graph_rows(tmp.path()).await, asymmetric_graph_rows());
}

#[tokio::test]
async fn bpcells_graph_is_written_as_r_reads_it() {
    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let w = crate::h5bpcells::BpcellsH5Writer::create(
        tmp.path(),
        3,
        3,
        DataType::F64,
        None,
        None,
        None,
        false,
    )
    .unwrap();
    write_asymmetric_graph(w).await;

    // Row-major, so BPCells' row pointers are the graph's rows.
    let f = File::open(tmp.path()).unwrap();
    let g = f.group("graphs/g").unwrap();
    assert_eq!(
        crate::h5_str::read_strings(&g, "storage_order").unwrap(),
        vec!["row".to_string()]
    );
    assert_eq!(
        g.dataset("shape")
            .unwrap()
            .read_1d::<u32>()
            .unwrap()
            .to_vec(),
        vec![3, 3]
    );
    assert_eq!(
        g.dataset("idxptr")
            .unwrap()
            .read_1d::<u64>()
            .unwrap()
            .to_vec(),
        vec![0, 2, 3, 4]
    );
    drop(f);

    assert_eq!(read_graph_rows(tmp.path()).await, asymmetric_graph_rows());
}

/// obs and var with three string columns: one with missing values, one with a
/// missing value beside the text "NA", one with the text "NA" and nothing missing.
async fn write_na_strings<W: DatasetWriter>(mut w: W) {
    let s = |v: &[&str]| ColumnData::String(v.iter().map(|x| x.to_string()).collect());
    let columns = vec![
        Column::with_missing("with_na", s(&["a", "", "c"]), [false, true, false]),
        Column::with_missing("na_and_text", s(&["NA", "", "c"]), [false, true, false]),
        Column::new("text_na", s(&["NA", "", "c"])),
    ];
    let names = |p: &str| (0..3).map(|i| format!("{p}{i}")).collect::<Vec<_>>();
    w.write_obs(&ObsTable {
        index: names("c"),
        columns: columns.clone(),
    })
    .await
    .unwrap();
    w.write_var(&VarTable {
        index: names("g"),
        columns,
    })
    .await
    .unwrap();
    w.write_obsm(&Embeddings::default()).await.unwrap();
    w.write_uns(&UnsTable::default()).await.unwrap();
    w.write_x_chunk(&MatrixChunk {
        row_offset: 0,
        nrows: 3,
        data: SparseMatrixCSR {
            shape: (3, 3),
            indptr: vec![0, 1, 1, 1],
            indices: vec![0],
            data: TypedVec::F64(vec![1.0]),
        },
    })
    .await
    .unwrap();
    w.finalize().await.unwrap();
}

/// What `write_na_strings` must leave on disk and give back, obs and var alike.
async fn check_na_strings(path: &std::path::Path) {
    // On disk: "NA" at a missing position, and rhdf5's `as.na` = 1 on exactly
    // the columns that have one, so R reads NA_character_ there and the text
    // "NA" of a column with nothing missing stays text.
    let f = File::open(path).unwrap();
    let meta = f.group("meta.data").unwrap();
    let as_na = |col: &str| {
        meta.dataset(col)
            .unwrap()
            .attr("as.na")
            .map(|a| a.read_scalar::<i32>().unwrap())
            .ok()
    };
    let strings = |col: &str| crate::h5_str::read_strings(&meta, col).unwrap();
    assert_eq!(strings("with_na"), ["a", "NA", "c"]);
    assert_eq!(as_na("with_na"), Some(1));
    assert_eq!(as_na("na_and_text"), Some(1));
    assert_eq!(strings("text_na"), ["NA", "", "c"]);
    assert_eq!(as_na("text_na"), None);
    drop(f);

    let mut r = H5SeuratReader::open(path, 10, None, None).unwrap();
    for (slot, columns) in [
        ("obs", r.obs().await.unwrap().columns),
        ("var", r.var().await.unwrap().columns),
    ] {
        let col = |name: &str| {
            let c = columns
                .iter()
                .find(|c| c.name == name)
                .unwrap_or_else(|| panic!("{slot}/{name} missing"));
            let ColumnData::String(v) = &c.data else {
                panic!("{slot}/{name} is not a string column")
            };
            (0..v.len())
                .map(|i| (!c.is_na(i)).then(|| v[i].clone()))
                .collect::<Vec<_>>()
        };
        let some = |s: &str| Some(s.to_string());
        assert_eq!(col("with_na"), [some("a"), None, some("c")], "{slot}");
        // The format cannot tell the text "NA" from a missing value in a
        // column that has one (R cannot either): both come back missing.
        assert_eq!(col("na_and_text"), [None, None, some("c")], "{slot}");
        assert_eq!(col("text_na"), [some("NA"), some(""), some("c")], "{slot}");
    }
}

/// Regression: a missing string was written as "" with nothing marking it, so
/// R (and scx) read an empty string where the source had NA.
#[tokio::test]
async fn dgcmatrix_missing_strings_survive() {
    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let w =
        H5SeuratWriter::create(tmp.path(), 3, 3, DataType::F64, None, None, None, false).unwrap();
    write_na_strings(w).await;
    check_na_strings(tmp.path()).await;
}

#[tokio::test]
async fn bpcells_missing_strings_survive() {
    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let w = crate::h5bpcells::BpcellsH5Writer::create(
        tmp.path(),
        3,
        3,
        DataType::F64,
        None,
        None,
        None,
        false,
    )
    .unwrap();
    write_na_strings(w).await;
    check_na_strings(tmp.path()).await;
}

/// A string column R wrote with rhdf5 (`as.na` as a length-1 array) or hdf5r
/// (no attribute, so its "NA" is text, as SeuratDisk reads it).
#[tokio::test]
async fn as_na_attribute_of_other_writers_is_read() {
    let tmp = tempfile::NamedTempFile::with_suffix(".h5seurat").unwrap();
    let w =
        H5SeuratWriter::create(tmp.path(), 3, 3, DataType::F64, None, None, None, false).unwrap();
    write_na_strings(w).await;
    let f = File::open_rw(tmp.path()).unwrap();
    let meta = f.group("meta.data").unwrap();
    let rhdf5 = meta.dataset("text_na").unwrap();
    rhdf5
        .new_attr::<i32>()
        .shape(1)
        .create("as.na")
        .unwrap()
        .write(&[1])
        .unwrap();
    meta.dataset("with_na")
        .unwrap()
        .delete_attr("as.na")
        .unwrap();
    drop((rhdf5, meta, f));

    let mut r = H5SeuratReader::open(tmp.path(), 10, None, None).unwrap();
    let obs = r.obs().await.unwrap();
    let col = |name: &str| obs.columns.iter().find(|c| c.name == name).unwrap();
    assert!(
        col("text_na").is_na(0),
        "rhdf5 `as.na` array: \"NA\" is missing"
    );
    assert!(!col("text_na").is_na(1));
    assert!(col("with_na").mask.is_none(), "no `as.na`: \"NA\" is text");
}
