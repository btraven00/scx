//! Every reader against `tests/fixtures/tiny/expected.json`: one 6-cell x
//! 5-gene dataset stored in each input format by scripts/make_tiny_fixtures.py.
//!
//! Tests marked `#[ignore = "bug: ..."]` document known reader bugs; they fail
//! today (run them with `cargo test -- --ignored`) and are un-ignored by the
//! fix.

use futures::StreamExt;
use scx_core::ir::{Column, ColumnData};
use scx_core::stream::DatasetReader;
use serde_json::Value;
use std::path::PathBuf;

fn tiny(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny")
        .join(name)
}

fn expected() -> Value {
    serde_json::from_str(&std::fs::read_to_string(tiny("expected.json")).unwrap()).unwrap()
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect()
}

fn matrix(v: &Value) -> Vec<Vec<f64>> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        })
        .collect()
}

async fn open(name: &str) -> Box<dyn DatasetReader + Send> {
    let opts = scx_core::OpenOptions::new(4); // < n_obs, so X spans two chunks
    scx_core::open(tiny(name).to_str().unwrap(), &opts)
        .await
        .unwrap_or_else(|e| panic!("open {name}: {e}"))
}

async fn dense_x(reader: &mut (dyn DatasetReader + Send)) -> Vec<Vec<f64>> {
    let (n_obs, n_vars) = reader.shape();
    let mut out = vec![vec![0.0; n_vars]; n_obs];
    let mut stream = reader.x_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.unwrap();
        let csr = &chunk.data;
        let values = csr.data.to_f64();
        for r in 0..chunk.nrows {
            for k in csr.indptr[r] as usize..csr.indptr[r + 1] as usize {
                out[chunk.row_offset + r][csr.indices[k] as usize] = values[k];
            }
        }
    }
    out
}

/// Shape, gene names and matrix; `slot` is "X" or "counts" depending on what
/// the format stores as its main matrix. Cell names are checked separately
/// (`check_obs_names`) because reading obs also decodes the metadata columns.
async fn check_matrix(name: &str, slot: &str) {
    let e = expected();
    let mut reader = open(name).await;
    assert_eq!(reader.shape(), (6, 5), "{name}: shape");
    assert_eq!(
        reader.var().await.unwrap().index,
        strings(&e["var_names"]),
        "{name}: var names"
    );
    assert_eq!(
        dense_x(&mut *reader).await,
        matrix(&e[slot]),
        "{name}: {slot}"
    );
}

async fn check_obs_names(name: &str) {
    let obs = open(name).await.obs().await.unwrap();
    assert_eq!(
        obs.index,
        strings(&expected()["obs_names"]),
        "{name}: obs names"
    );
}

#[tokio::test]
async fn obs_names() {
    for name in ["tiny.h5ad", "tiny_dense.h5ad", "tiny_10x.h5", "tiny_mtx"] {
        check_obs_names(name).await;
    }
}

#[tokio::test]
async fn h5seurat_v4_obs_names() {
    check_obs_names("tiny_v4.h5seurat").await;
}

#[tokio::test]
async fn h5ad_matrix() {
    check_matrix("tiny.h5ad", "X").await;
}

#[tokio::test]
async fn h5ad_dense_matrix() {
    check_matrix("tiny_dense.h5ad", "X").await;
}

#[tokio::test]
async fn tenx_matrix() {
    check_matrix("tiny_10x.h5", "counts").await;
}

#[tokio::test]
async fn mtx_matrix() {
    check_matrix("tiny_mtx", "counts").await;
}

#[tokio::test]
async fn h5seurat_v4_matrix() {
    check_matrix("tiny_v4.h5seurat", "counts").await;
}

#[tokio::test]
async fn h5seurat_v5_bpcells_matrix() {
    check_matrix("tiny_v5_bpcells.h5seurat", "counts").await;
}

#[tokio::test]
async fn h5ad_counts_layer() {
    let e = expected();
    let mut reader = open("tiny.h5ad").await;
    let metas = reader.layer_metas().await.unwrap();
    let meta = metas
        .iter()
        .find(|m| m.name == "counts")
        .expect("counts layer");
    let mut dense = vec![vec![0.0; 5]; 6];
    let mut stream = reader.layer_stream(meta, 4);
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.unwrap();
        let values = chunk.data.data.to_f64();
        for r in 0..chunk.nrows {
            for k in chunk.data.indptr[r] as usize..chunk.data.indptr[r + 1] as usize {
                dense[chunk.row_offset + r][chunk.data.indices[k] as usize] = values[k];
            }
        }
    }
    assert_eq!(dense, matrix(&e["counts"]));
}

/// Categorical values with NA as `None`.
fn categorical_values(col: &Column) -> Vec<Option<String>> {
    let ColumnData::Categorical { codes, levels, .. } = &col.data else {
        panic!("{} is {}, not categorical", col.name, col.data.dtype_str());
    };
    (0..codes.len())
        .map(|i| (!col.is_na(i)).then(|| levels[codes[i] as usize].clone()))
        .collect()
}

fn expected_categorical(e: &Value, col: &str) -> Vec<Option<String>> {
    e["obs"][col]["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().map(String::from))
        .collect()
}

async fn check_cell_type(name: &str) {
    let e = expected();
    let obs = open(name).await.obs().await.unwrap();
    let col = obs
        .columns
        .iter()
        .find(|c| c.name == "cell_type")
        .expect("cell_type");
    assert_eq!(
        categorical_values(col),
        expected_categorical(&e, "cell_type")
    );
}

#[tokio::test]
async fn h5ad_categorical_with_na() {
    check_cell_type("tiny.h5ad").await;
}

#[tokio::test]
async fn h5seurat_v4_categorical_with_na() {
    check_cell_type("tiny_v4.h5seurat").await;
}

#[tokio::test]
async fn h5ad_nullable_bool_and_int_keep_na() {
    let e = expected();
    let obs = open("tiny.h5ad").await.obs().await.unwrap();
    for name in ["flag", "batch"] {
        let col = obs.columns.iter().find(|c| c.name == name).expect(name);
        let na: Vec<bool> = (0..6).map(|i| col.is_na(i)).collect();
        let want: Vec<bool> = e["obs"][name]["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(Value::is_null)
            .collect();
        assert_eq!(na, want, "{name}");
    }
}

#[tokio::test]
async fn h5ad_obsm_varm_obsp() {
    let e = expected();
    let mut reader = open("tiny.h5ad").await;
    let obsm = reader.obsm().await.unwrap();
    let pca = &obsm.map["X_pca"];
    assert_eq!(pca.shape, (6, 2));
    assert_eq!(pca.data, matrix(&e["obsm"]["X_pca"]).concat());
    let varm = reader.varm().await.unwrap();
    assert_eq!(varm.map["PCs"].shape, (5, 2));
    let obsp = reader.obsp_metas().await.unwrap();
    assert_eq!(
        obsp.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(),
        ["connectivities"]
    );
}

#[tokio::test]
async fn h5ad_uns() {
    let uns = open("tiny.h5ad").await.uns().await.unwrap();
    assert_eq!(uns.raw, expected()["uns"]);
}

#[tokio::test]
async fn h5seurat_v4_data_layer() {
    // Read with layer "counts", the `data` slot (X in expected.json) is a layer.
    let e = expected();
    let mut reader = open("tiny_v4.h5seurat").await;
    let metas = reader.layer_metas().await.unwrap();
    let meta = metas.iter().find(|m| m.name == "data").expect("data layer");
    let mut dense = vec![vec![0.0; 5]; 6];
    let mut stream = reader.layer_stream(meta, 4);
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.unwrap();
        let values = chunk.data.data.to_f64();
        for r in 0..chunk.nrows {
            for k in chunk.data.indptr[r] as usize..chunk.data.indptr[r + 1] as usize {
                dense[chunk.row_offset + r][chunk.data.indices[k] as usize] = values[k];
            }
        }
    }
    assert_eq!(dense, matrix(&e["X"]));
}

async fn chunk_dtypes(
    stream: impl futures::Stream<Item = scx_core::error::Result<scx_core::ir::MatrixChunk>>,
) -> Vec<scx_core::dtype::DataType> {
    stream.map(|c| c.unwrap().data.data.dtype()).collect().await
}

#[tokio::test]
async fn empty_chunks_keep_the_matrix_dtype() {
    use scx_core::dtype::DataType;
    // Chunk size 1 makes row 1 (no counts) an empty chunk of its own.
    let opts = scx_core::OpenOptions::new(1);
    for (name, want) in [
        ("tiny_v4.h5seurat", DataType::F64),
        ("tiny_10x.h5", DataType::I32),
    ] {
        let mut r = scx_core::open(tiny(name).to_str().unwrap(), &opts)
            .await
            .unwrap();
        let got = chunk_dtypes(r.x_stream()).await;
        assert!(got.iter().all(|&d| d == want), "{name}: {got:?}");
    }
    let mut r = scx_core::open(tiny("tiny.h5ad").to_str().unwrap(), &opts)
        .await
        .unwrap();
    let metas = r.layer_metas().await.unwrap();
    let got = chunk_dtypes(r.layer_stream(&metas[0], 1)).await;
    assert!(
        got.iter().all(|&d| d == DataType::I32),
        "tiny.h5ad counts: {got:?}"
    );
}

#[tokio::test]
async fn h5seurat_reads_wide_and_unsigned_storage() {
    // The v4 fixture's counts rewritten as R never writes them but other
    // tools do: int64 indptr, uint32 indices and uint32 values.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wide.h5seurat");
    std::fs::copy(tiny("tiny_v4.h5seurat"), &path).unwrap();
    {
        let f = hdf5::File::open_rw(&path).unwrap();
        let g = f.group("assays/RNA/counts").unwrap();
        let indptr: Vec<i64> = g.dataset("indptr").unwrap().read_raw::<i64>().unwrap();
        let indices: Vec<u32> = g.dataset("indices").unwrap().read_raw::<u32>().unwrap();
        let data: Vec<u32> = g
            .dataset("data")
            .unwrap()
            .read_raw::<f64>()
            .unwrap()
            .iter()
            .map(|&x| x as u32)
            .collect();
        for n in ["indptr", "indices", "data"] {
            g.unlink(n).unwrap();
        }
        g.new_dataset_builder()
            .with_data(&indptr)
            .create("indptr")
            .unwrap();
        g.new_dataset_builder()
            .with_data(&indices)
            .create("indices")
            .unwrap();
        g.new_dataset_builder()
            .with_data(&data)
            .create("data")
            .unwrap();
    }
    let opts = scx_core::OpenOptions::new(4);
    let mut r = scx_core::open(path.to_str().unwrap(), &opts).await.unwrap();
    assert_eq!(r.dtype(), scx_core::dtype::DataType::U32);
    assert_eq!(dense_x(&mut *r).await, matrix(&expected()["counts"]));
}

#[tokio::test]
async fn h5seurat_reads_fixed_length_strings() {
    // rhdf5 writes fixed-length strings by default; the H5Seurat reader
    // used to accept only variable-length ones.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed.h5seurat");
    std::fs::copy(tiny("tiny_v4.h5seurat"), &path).unwrap();
    let names = strings(&expected()["obs_names"]);
    {
        let f = hdf5::File::open_rw(&path).unwrap();
        f.unlink("cell.names").unwrap();
        let fixed: Vec<hdf5::types::FixedAscii<8>> = names
            .iter()
            .map(|s| hdf5::types::FixedAscii::from_ascii(s.as_bytes()).unwrap())
            .collect();
        f.new_dataset_builder()
            .with_data(&fixed)
            .create("cell.names")
            .unwrap();
    }
    let mut r = scx_core::open(path.to_str().unwrap(), &scx_core::OpenOptions::new(4))
        .await
        .unwrap();
    assert_eq!(r.obs().await.unwrap().index, names);
}

// tiny_edge.h5ad, tiny_v5.h5seurat and the ADT assay: the fidelity edge
// cases in expected.json "edge" / "adt".

fn obs_col<'a>(obs: &'a scx_core::ir::ObsTable, name: &str) -> &'a Column {
    obs.columns.iter().find(|c| c.name == name).expect(name)
}

#[tokio::test]
async fn h5seurat_v5_dgc_layers_matrix() {
    check_matrix("tiny_v5.h5seurat", "counts").await;
}

#[tokio::test]
async fn h5seurat_second_assay() {
    let e = expected();
    let opts = scx_core::OpenOptions {
        source_hash: Default::default(),
        assay: Some("ADT".into()),
        ..scx_core::OpenOptions::new(4)
    };
    let mut r = scx_core::open(tiny("tiny_v4.h5seurat").to_str().unwrap(), &opts)
        .await
        .unwrap();
    assert_eq!(r.var().await.unwrap().index, strings(&e["adt"]["features"]));
    assert_eq!(dense_x(&mut *r).await, matrix(&e["adt"]["counts"]));
}

#[tokio::test]
async fn edge_int_x_and_duplicate_var_names() {
    let e = &expected()["edge"];
    let mut r = open("tiny_edge.h5ad").await;
    assert_eq!(r.dtype(), scx_core::dtype::DataType::I32);
    assert_eq!(r.var().await.unwrap().index, strings(&e["var_names"]));
    assert_eq!(dense_x(&mut *r).await, matrix(&e["X"]));
}

#[tokio::test]
async fn edge_nullable_string_and_non_ascii_categorical() {
    let e = &expected()["edge"];
    let obs = open("tiny_edge.h5ad").await.obs().await.unwrap();
    let note = obs_col(&obs, "note");
    let ColumnData::String(vals) = &note.data else {
        panic!("note is {}", note.data.dtype_str());
    };
    let got: Vec<Option<&str>> = (0..6)
        .map(|i| (!note.is_na(i)).then(|| vals[i].as_str()))
        .collect();
    let want: Vec<Option<&str>> = e["obs"]["note"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(Value::as_str)
        .collect();
    assert_eq!(got, want);
    assert_eq!(
        categorical_values(obs_col(&obs, "label")),
        e["obs"]["label"]["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().map(String::from))
            .collect::<Vec<_>>()
    );
}

#[tokio::test]
async fn edge_int64_obs_column() {
    let e = &expected()["edge"];
    let obs = open("tiny_edge.h5ad").await.obs().await.unwrap();
    let col = &obs_col(&obs, "big").data;
    assert_eq!(col.dtype_str(), "int64");
    let got: Vec<String> = (0..col.len()).map(|i| col.value_str(i)).collect();
    let want: Vec<String> = e["obs"]["big"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.to_string())
        .collect();
    assert_eq!(got, want);
}

/// Regression: one CSC layer failed `layer_metas` for the whole file, so
/// tiny_edge could not be converted at all, even with `--exclude layers`.
/// The CSC layer now reads like its dense twin, from h5ad and from Zarr.
#[tokio::test]
async fn edge_csc_layer_reads_like_dense() {
    let e = &expected()["edge"];
    let names: &[&str] = if cfg!(feature = "zarr") {
        &["tiny_edge.h5ad", "tiny_edge.zarr"]
    } else {
        &["tiny_edge.h5ad"]
    };
    for name in names {
        let mut r = open(name).await;
        let metas = r.layer_metas().await.unwrap();
        for layer in ["csc", "dense"] {
            let meta = metas.iter().find(|m| m.name == layer).expect(layer);
            let mut dense = vec![vec![0.0; meta.shape.1]; meta.shape.0];
            let mut stream = r.layer_stream(meta, 4);
            while let Some(chunk) = stream.next().await {
                let chunk = chunk.unwrap();
                let values = chunk.data.data.to_f64();
                for row in 0..chunk.nrows {
                    let (a, b) = (
                        chunk.data.indptr[row] as usize,
                        chunk.data.indptr[row + 1] as usize,
                    );
                    for k in a..b {
                        dense[chunk.row_offset + row][chunk.data.indices[k] as usize] = values[k];
                    }
                }
            }
            assert_eq!(dense, matrix(&e["layers"][layer]), "{name}: layer {layer}");
        }
    }
}

/// The anndata < 0.7 layout (scanpy's pbmc3k files): detected as h5ad, and
/// read the way anndata reads it today. Compound obs/var columns keep their
/// types; int codes plus `uns/<col>_categories` become a categorical; the
/// compound obsm/varm become matrices; the h5sparse X streams; the graph in
/// `uns/neighbors` becomes obsp and, like the levels, leaves uns.
/// With fixed-length strings (scanpy's pbmc3k) and variable-length ones
/// (scvelo's files, whose object index was refused).
#[tokio::test]
async fn h5ad_legacy_pre_0_7() {
    check_legacy("tiny_legacy.h5ad").await;
    check_legacy("tiny_legacy_vlen.h5ad").await;
}

async fn check_legacy(name: &str) {
    use scx_core::detect::{detect, Format};
    let e = expected();
    assert_eq!(detect(&tiny(name)), Some(Format::H5Ad));
    check_matrix(name, "X").await;
    check_obs_names(name).await;
    check_cell_type(name).await;

    let mut r = open(name).await;
    let obs = r.obs().await.unwrap();
    let col = |n: &str| obs.columns.iter().find(|c| c.name == n).unwrap();
    let types: Vec<(&str, &str)> = obs
        .columns
        .iter()
        .map(|c| (c.name.as_str(), c.data.dtype_str()))
        .collect();
    assert_eq!(
        types,
        [
            ("cell_type", "categorical"),
            ("score", "float64"),
            ("is_doublet", "bool"),
            ("donor", "string"),
            ("n_counts", "int64"),
        ]
    );
    let ColumnData::Float(score) = &col("score").data else {
        unreachable!()
    };
    for (got, want) in score
        .iter()
        .zip(e["obs"]["score"]["values"].as_array().unwrap())
    {
        match want.as_f64() {
            Some(w) => assert_eq!(*got, w),
            None => assert!(got.is_nan()),
        }
    }
    let ColumnData::Bool(d) = &col("is_doublet").data else {
        unreachable!()
    };
    let want: Vec<bool> = e["obs"]["is_doublet"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_bool().unwrap())
        .collect();
    assert_eq!(d, &want);
    assert_eq!(col("donor").data.value_str(1), "d1");
    let ColumnData::Int64(n) = &col("n_counts").data else {
        unreachable!()
    };
    let want: Vec<i64> = e["obs"]["n_counts"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(n, &want);
    let var = r.var().await.unwrap();
    assert_eq!(var.columns[0].name, "gene_symbol");
    assert_eq!(var.columns[0].data.value_str(0), "CD3E");

    let obsm = r.obsm().await.unwrap();
    assert_eq!(obsm.map["X_pca"].shape, (6, 2));
    assert_eq!(obsm.map["X_pca"].data, matrix(&e["obsm"]["X_pca"]).concat());
    let varm = r.varm().await.unwrap();
    assert_eq!(varm.map["PCs"].data, matrix(&e["varm"]["PCs"]).concat());

    let metas = r.obsp_metas().await.unwrap();
    assert_eq!(metas.len(), 1);
    assert_eq!(metas[0].name, "connectivities");
    let mut dense = vec![vec![0.0; 6]; 6];
    let mut s = r.obsp_stream(&metas[0], 4);
    while let Some(c) = s.next().await {
        let c = c.unwrap();
        let v = c.data.data.to_f64();
        for k in 0..c.nrows {
            for j in c.data.indptr[k] as usize..c.data.indptr[k + 1] as usize {
                dense[c.row_offset + k][c.data.indices[j] as usize] = v[j];
            }
        }
    }
    drop(s);
    assert_eq!(dense, matrix(&e["obsp"]["connectivities"]));

    let uns = r.uns().await.unwrap().raw;
    assert!(uns.get("cell_type_categories").is_none(), "{uns}");
    assert!(uns["neighbors"].get("connectivities").is_none(), "{uns}");
    assert!(
        uns["neighbors"]["params"].get("n_neighbors").is_some(),
        "{uns}"
    );
    assert!(uns.get("title").is_some(), "{uns}");
}
