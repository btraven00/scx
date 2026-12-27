//! AnnData Zarr store reader (`.zarr` directories, Zarr v2 and v3).
//!
//! AnnData's Zarr layout is its h5ad layout on a different container: the same
//! `encoding-type` attributes, CSR groups of `data`/`indices`/`indptr`,
//! dataframes with `_index` and `column-order`, categoricals as
//! `codes`/`categories`, nullables as `values`/`mask`. So this mirrors
//! [`crate::h5ad::H5AdReader`] rule for rule, and its tests assert it returns
//! exactly what `H5AdReader` returns for the same AnnData written as h5ad.
//!
//! Spec: <https://anndata.readthedocs.io/en/latest/fileformat-prose.html>
//!
//! Local filesystem stores only. zarrs decodes the chunks of a requested range
//! concurrently, so a row-chunk read is parallel across Zarr chunks without
//! anything like h5ad's hand-rolled parallel inflate. anndata >= 0.13 writes v3
//! arrays sharded; zarrs reads shards natively.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use async_trait::async_trait;
use serde_json::{json, Map, Value};
use zarrs::array::{data_type as zdt, Array, ElementOwned};
use zarrs::filesystem::FilesystemStore;
use zarrs::group::Group;

use crate::stream::ChunkStream;
use crate::stream::{
    error_stream, load_indptr, normalize_ranges, read_block, row_chunks, row_range_chunks,
    stream_indptr, GENE_MAJOR_X,
};
use crate::{
    dtype::{DataType, TypedVec},
    error::{Result, ScxError},
    ir::{
        bool_level, float_level, Column, ColumnData, DenseMatrix, Embeddings, LevelType,
        MatrixChunk, ObsTable, SparseMatrixCSR, SparseMatrixMeta, UnsArray, UnsData, UnsTable,
        VarTable, Varm, UNS_TYPED_MIN,
    },
    sparse::{csc_row_ptr, csc_to_csr, csr_chunk, csr_rows, csr_to_dense, dense_to_csr},
    stream::DatasetReader,
};

type Store = Arc<FilesystemStore>;
type ZArray = Array<FilesystemStore>;

fn zerr(path: &str, e: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> ScxError {
    ScxError::Zarr {
        path: path.to_string(),
        source: e.into(),
    }
}

/// Streaming reader for AnnData Zarr stores. See the module docs.
pub struct ZarrAdReader {
    store: Store,
    n_obs: usize,
    n_vars: usize,
    /// CSR row pointer array (n_obs + 1 entries), read on first need: a
    /// row-range stream reads just its rows' part. None when X is dense.
    indptr: Option<OnceLock<Vec<u64>>>,
    /// CSC column pointer (n_vars + 1 entries) when X is gene-major; X then
    /// streams by gene only ([`DatasetReader::x_stream_cols`]).
    col_ptr: Option<Vec<u64>>,
    chunk_size: usize,
    dtype: DataType,
    /// Node the matrix is read from: `"X"`, or `"layers/<name>"` when X is
    /// absent (or a layer was requested explicitly).
    x_path: String,
}

impl ZarrAdReader {
    /// Open with the default matrix source: `X`, falling back to a layer when X
    /// is absent (a store written with `adata.X = None`).
    pub fn open<P: AsRef<Path>>(path: P, chunk_size: usize) -> Result<Self> {
        Self::open_layer(path, chunk_size, None)
    }

    /// Open reading the matrix from `layers/<layer>` instead of `X`.
    pub fn open_layer<P: AsRef<Path>>(
        path: P,
        chunk_size: usize,
        layer: Option<&str>,
    ) -> Result<Self> {
        let root: PathBuf = path.as_ref().to_path_buf();
        let store: Store = Arc::new(
            FilesystemStore::new(&root).map_err(|e| zerr(&root.display().to_string(), e))?,
        );

        // A SpatialData store: read its table, which is an AnnData store.
        if let Some(Node::Group(attrs)) = node(&store, "") {
            if attrs.contains_key("spatialdata_attrs") {
                return Self::open_layer(spatialdata_table(&root)?, chunk_size, layer);
            }
        }

        // Optional root encoding check, tolerating stores without it (as h5ad).
        if let Some(Node::Group(attrs)) = node(&store, "") {
            if let Some(enc) = attrs.get("encoding-type").and_then(Value::as_str) {
                if !enc.is_empty() && enc != "anndata" {
                    return Err(ScxError::InvalidFormat(format!(
                        "not an AnnData store: root encoding-type = '{enc}'"
                    )));
                }
            }
        }

        let base = resolve_matrix_path(&store, layer)?;
        let mut col_ptr = None;
        let (n_obs, n_vars, indptr, dtype) = match node(&store, &base) {
            _ if base.is_empty() => {
                let n_obs = read_dataframe(&store, "obs")?.0.len();
                let n_vars = read_dataframe(&store, "var")?.0.len();
                let zeros = OnceLock::from(vec![0; n_obs + 1]);
                (n_obs, n_vars, Some(zeros), DataType::F32)
            }
            Some(Node::Array(arr)) => {
                let sh = arr.shape();
                if sh.len() != 2 {
                    return Err(ScxError::InvalidFormat(format!("dense {base} must be 2-D")));
                }
                (sh[0] as usize, sh[1] as usize, None, detect_dtype(&arr))
            }
            Some(Node::Group(attrs)) => {
                let (n_obs, n_vars) = shape_attr(&attrs, &base)?;
                let dtype = detect_dtype(&open_array(&store, &format!("{base}/data"))?);
                if attrs.get("encoding-type").and_then(Value::as_str) == Some("csc_matrix") {
                    // Gene-major: streams by gene only, as h5ad.
                    let ptr = read_u64(&open_array(&store, &format!("{base}/indptr"))?, None)?;
                    if ptr.len() != n_vars + 1 {
                        return Err(ScxError::InvalidFormat(format!(
                            "{base}/indptr length {} != n_vars+1 {}",
                            ptr.len(),
                            n_vars + 1
                        )));
                    }
                    col_ptr = Some(ptr);
                    (n_obs, n_vars, None, dtype)
                } else {
                    let len = open_array(&store, &format!("{base}/indptr"))?
                        .shape()
                        .iter()
                        .product::<u64>() as usize;
                    if len != n_obs + 1 {
                        return Err(ScxError::InvalidFormat(format!(
                            "{base}/indptr length {len} != n_obs+1 {}",
                            n_obs + 1
                        )));
                    }
                    (n_obs, n_vars, Some(OnceLock::new()), dtype)
                }
            }
            None => return Err(ScxError::InvalidFormat(format!("missing {base}"))),
        };

        Ok(Self {
            store,
            n_obs,
            n_vars,
            indptr,
            col_ptr,
            chunk_size,
            dtype,
            x_path: base,
        })
    }

    /// The node the matrix is read from — `"X"` or `"layers/<name>"`, or `""`
    /// when the store holds no matrix (X reads as all zero).
    pub fn x_source(&self) -> &str {
        &self.x_path
    }

    /// `x_path`'s indptr, or `range` of it.
    fn read_indptr(&self, range: Option<Range<usize>>) -> Result<Vec<u64>> {
        read_u64(
            &open_array(&self.store, &format!("{}/indptr", self.x_path))?,
            range,
        )
    }
}

/// The one table of the SpatialData store at `root` (`tables/<name>`).
/// Images, labels, points and shapes are not read; with several tables the
/// caller names one by its path.
fn spatialdata_table(root: &Path) -> Result<PathBuf> {
    let dir = root.join("tables");
    let mut tables: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map(|it| it.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    tables.retain(|p| p.join("zarr.json").is_file() || p.join(".zgroup").is_file());
    tables.sort();
    match &tables[..] {
        [one] => Ok(one.clone()),
        [] => Err(ScxError::InvalidFormat(format!(
            "SpatialData store {} has no tables; scx reads only a store's AnnData table",
            root.display()
        ))),
        many => Err(ScxError::InvalidFormat(format!(
            "SpatialData store {} has {} tables; pass one as its path: {}",
            root.display(),
            many.len(),
            many.iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

// ---------------------------------------------------------------------------
// Store access
// ---------------------------------------------------------------------------

/// A node in the store: an array, or a group with its attributes.
enum Node {
    Array(Box<ZArray>),
    Group(Map<String, Value>),
}

/// zarrs paths are absolute ("/X/data"); scx uses h5ad-style relative ones.
fn zpath(path: &str) -> String {
    format!("/{}", path.trim_start_matches('/'))
}

fn node(store: &Store, path: &str) -> Option<Node> {
    let p = zpath(path);
    if let Ok(arr) = Array::open(store.clone(), &p) {
        return Some(Node::Array(Box::new(arr)));
    }
    Group::open(store.clone(), &p)
        .ok()
        .map(|g| Node::Group(g.attributes().clone()))
}

fn open_array(store: &Store, path: &str) -> Result<ZArray> {
    Array::open(store.clone(), &zpath(path)).map_err(|e| zerr(path, e))
}

fn is_group(store: &Store, path: &str) -> bool {
    matches!(node(store, path), Some(Node::Group(_)))
}

/// Member names of a group, sorted (HDF5 lists links by name; match it).
fn children(store: &Store, path: &str) -> Vec<String> {
    let Ok(g) = Group::open(store.clone(), &zpath(path)) else {
        return Vec::new();
    };
    let mut names: Vec<String> = g
        .child_paths()
        .unwrap_or_default()
        .iter()
        .filter_map(|p| p.as_str().rsplit('/').next().map(str::to_string))
        .collect();
    names.sort();
    names
}

fn shape_attr(attrs: &Map<String, Value>, path: &str) -> Result<(usize, usize)> {
    let s: Vec<u64> = attrs
        .get("shape")
        .and_then(Value::as_array)
        .map(|v| v.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default();
    match s.as_slice() {
        [r, c] => Ok((*r as usize, *c as usize)),
        _ => Err(ScxError::InvalidFormat(format!(
            "missing or bad {path} shape attribute"
        ))),
    }
}

/// Whole array, or the given range of a 1-D array.
fn subset(arr: &ZArray, range: Option<Range<usize>>) -> Vec<Range<u64>> {
    match range {
        // One range: a 1-D subset (not `vec![a; b]`).
        Some(r) => std::iter::once(r.start as u64..r.end as u64).collect(),
        None => arr.shape().iter().map(|&n| 0..n).collect(),
    }
}

fn get<T: ElementOwned>(arr: &ZArray, sub: Vec<Range<u64>>) -> Result<Vec<T>> {
    arr.retrieve_array_subset::<Vec<T>>(&sub)
        .map_err(|e| zerr(arr.path().as_str(), e))
}

/// Read a numeric (or bool) array as `$out`, converting from its stored
/// type: `$name` the whole array or a range of a 1-D one, `$sub` any subset
/// (row-major).
macro_rules! read_numeric {
    ($name:ident, $sub:ident, $out:ty) => {
        fn $name(arr: &ZArray, range: Option<Range<usize>>) -> Result<Vec<$out>> {
            $sub(arr, subset(arr, range))
        }

        #[allow(dead_code)]
        fn $sub(arr: &ZArray, s: Vec<Range<u64>>) -> Result<Vec<$out>> {
            let dt = arr.data_type();
            Ok(if *dt == zdt::float32() {
                get::<f32>(arr, s)?.into_iter().map(|x| x as $out).collect()
            } else if *dt == zdt::float64() {
                get::<f64>(arr, s)?.into_iter().map(|x| x as $out).collect()
            } else if *dt == zdt::int8() {
                get::<i8>(arr, s)?.into_iter().map(|x| x as $out).collect()
            } else if *dt == zdt::int16() {
                get::<i16>(arr, s)?.into_iter().map(|x| x as $out).collect()
            } else if *dt == zdt::int32() {
                get::<i32>(arr, s)?.into_iter().map(|x| x as $out).collect()
            } else if *dt == zdt::int64() {
                get::<i64>(arr, s)?.into_iter().map(|x| x as $out).collect()
            } else if *dt == zdt::uint8() {
                get::<u8>(arr, s)?.into_iter().map(|x| x as $out).collect()
            } else if *dt == zdt::uint16() {
                get::<u16>(arr, s)?.into_iter().map(|x| x as $out).collect()
            } else if *dt == zdt::uint32() {
                get::<u32>(arr, s)?.into_iter().map(|x| x as $out).collect()
            } else if *dt == zdt::uint64() {
                get::<u64>(arr, s)?.into_iter().map(|x| x as $out).collect()
            } else if *dt == zdt::bool() {
                get::<bool>(arr, s)?
                    .into_iter()
                    .map(|x| x as u8 as $out)
                    .collect()
            } else {
                return Err(zerr(
                    arr.path().as_str(),
                    format!("unsupported data type {dt:?}"),
                ));
            })
        }
    };
}
read_numeric!(read_f64, read_f64_subset, f64);
read_numeric!(read_i64, read_i64_subset, i64);
read_numeric!(read_u64, read_u64_subset, u64);

fn read_strings(arr: &ZArray) -> Result<Vec<String>> {
    get::<String>(arr, subset(arr, None))
}

fn read_bools(arr: &ZArray) -> Result<Vec<bool>> {
    if *arr.data_type() == zdt::bool() {
        get::<bool>(arr, subset(arr, None))
    } else {
        Ok(read_i64(arr, None)?.into_iter().map(|x| x != 0).collect())
    }
}

fn is_string(arr: &ZArray) -> bool {
    *arr.data_type() == zdt::string()
}

fn is_float(arr: &ZArray) -> bool {
    *arr.data_type() == zdt::float32() || *arr.data_type() == zdt::float64()
}

/// Same mapping as h5ad's (`h5::value_dtype`): integers of any width are I32
/// (signed) or U32 (unsigned, and bool).
fn detect_dtype(arr: &ZArray) -> DataType {
    let dt = arr.data_type();
    if *dt == zdt::float64() {
        DataType::F64
    } else if [zdt::int8(), zdt::int16(), zdt::int32(), zdt::int64()].contains(dt) {
        DataType::I32
    } else if [
        zdt::uint8(),
        zdt::uint16(),
        zdt::uint32(),
        zdt::uint64(),
        zdt::bool(),
    ]
    .contains(dt)
    {
        DataType::U32
    } else {
        DataType::F32
    }
}

/// Read `data[range]` as `dtype`, converting from the stored type.
fn read_typed(arr: &ZArray, range: Range<usize>, dtype: DataType) -> Result<TypedVec> {
    let dt = arr.data_type();
    let s = subset(arr, Some(range.clone()));
    Ok(match dtype {
        DataType::F32 if *dt == zdt::float32() => TypedVec::F32(get::<f32>(arr, s)?),
        DataType::F64 if *dt == zdt::float64() => TypedVec::F64(get::<f64>(arr, s)?),
        DataType::I32 if *dt == zdt::int32() => TypedVec::I32(get::<i32>(arr, s)?),
        DataType::U32 if *dt == zdt::uint32() => TypedVec::U32(get::<u32>(arr, s)?),
        DataType::F32 => TypedVec::F32(
            read_f64(arr, Some(range))?
                .into_iter()
                .map(|x| x as f32)
                .collect(),
        ),
        DataType::F64 => TypedVec::F64(read_f64(arr, Some(range))?),
        DataType::I32 => TypedVec::I32(
            read_i64(arr, Some(range))?
                .into_iter()
                .map(|x| x as i32)
                .collect(),
        ),
        DataType::U32 => TypedVec::U32(
            read_u64(arr, Some(range))?
                .into_iter()
                .map(|x| x as u32)
                .collect(),
        ),
    })
}

/// Same rules as h5ad's `resolve_matrix_path`.
fn resolve_matrix_path(store: &Store, layer: Option<&str>) -> Result<String> {
    if let Some(name) = layer {
        let p = format!("layers/{name}");
        if node(store, &p).is_none() {
            return Err(ScxError::InvalidFormat(format!(
                "layer '{name}' not found (no layers/{name})"
            )));
        }
        return Ok(p);
    }
    if node(store, "X").is_some() {
        return Ok("X".to_string());
    }
    let names = if is_group(store, "layers") {
        children(store, "layers")
    } else {
        Vec::new()
    };
    match names.as_slice() {
        // No matrix at all (`X=None`): X is all zero.
        [] => Ok(String::new()),
        [only] => Ok(format!("layers/{only}")),
        many => match many.iter().find(|n| *n == "counts" || *n == "X") {
            Some(n) => Ok(format!("layers/{n}")),
            None => Err(ScxError::InvalidFormat(format!(
                "missing X; multiple layers present ({}). Pick one with --layer <name>",
                many.join(", ")
            ))),
        },
    }
}

// ---------------------------------------------------------------------------
// Matrices
// ---------------------------------------------------------------------------

fn read_csr_chunk(
    store: &Store,
    base: &str,
    indptr: &[u64],
    rows: Range<usize>,
    n_cols: usize,
    dtype: Option<DataType>,
) -> Result<MatrixChunk> {
    let (a, b) = (indptr[rows.start] as usize, indptr[rows.end] as usize);
    let data_arr = open_array(store, &format!("{base}/data"))?;
    let dtype = dtype.unwrap_or_else(|| detect_dtype(&data_arr));
    let (indices, data) = if b > a {
        let idx = open_array(store, &format!("{base}/indices"))?;
        let indices = read_u64(&idx, Some(a..b))?
            .into_iter()
            .map(|x| x as u32)
            .collect();
        (indices, read_typed(&data_arr, a..b, dtype)?)
    } else {
        (Vec::new(), TypedVec::empty(dtype))
    };
    Ok(csr_chunk(indptr, rows, n_cols, indices, data))
}

/// Read rows of a dense 2-D array and convert them to a CSR chunk, skipping
/// exact zeros (as h5ad's dense path does).
fn read_dense_chunk(
    store: &Store,
    path: &str,
    rows: Range<usize>,
    n_cols: usize,
    dtype: Option<DataType>,
) -> Result<MatrixChunk> {
    let arr = open_array(store, path)?;
    let dtype = dtype.unwrap_or_else(|| detect_dtype(&arr));
    let sub = vec![rows.start as u64..rows.end as u64, 0..n_cols as u64];
    let vals: Vec<f64> = read_f64_subset(&arr, sub)?;
    Ok(MatrixChunk {
        row_offset: rows.start,
        nrows: rows.len(),
        data: dense_to_csr(&vals, n_cols, dtype),
    })
}

fn read_dense_2d(store: &Store, path: &str) -> Result<DenseMatrix> {
    let arr = open_array(store, path)?;
    let sh = arr.shape().to_vec();
    if sh.len() != 2 {
        return Err(zerr(path, "not 2-D"));
    }
    let data = read_f64_subset(&arr, subset(&arr, None))?;
    Ok(DenseMatrix {
        shape: (sh[0] as usize, sh[1] as usize),
        data,
    })
}

/// The obsm entry at `path` as dense: a sparse group is read dense, since
/// writers have no sparse slot for it.
// TODO: costs rows × cols f64; fine for embeddings, not for a wide sparse
// obsm. Add a sparse embedding slot if one turns up.
fn read_embedding(store: &Store, path: &str) -> Result<DenseMatrix> {
    let Some(Node::Group(attrs)) = node(store, path) else {
        return read_dense_2d(store, path);
    };
    let enc = attrs.get("encoding-type").and_then(Value::as_str);
    if !matches!(enc, Some("csr_matrix" | "csc_matrix")) {
        return Err(zerr(
            path,
            format!("{} entries are not supported", enc.unwrap_or("group")),
        ));
    }
    let m = read_sparse_whole(store, path, shape_attr(&attrs, path)?)?;
    let data = csr_to_dense(&m).ok_or_else(|| zerr(path, "column index out of range"))?;
    tracing::info!("{path}: sparse entry stored dense");
    Ok(DenseMatrix {
        shape: m.shape,
        data,
    })
}

/// The shape and CSR indptr of the sparse group at `path`. For a CSC group
/// the indptr is derived from its row ids; [`sparse_chunks`] then reads it
/// transposed.
fn sparse_meta(store: &Store, name: &str, path: &str) -> Result<SparseMatrixMeta> {
    let Some(Node::Group(attrs)) = node(store, path) else {
        return Err(zerr(path, "not a sparse matrix group"));
    };
    let shape = shape_attr(&attrs, path)?;
    let indptr = if is_csc(store, path) {
        let rows = read_u64(&open_array(store, &format!("{path}/indices"))?, None)?;
        if let Some(&r) = rows.iter().find(|&&r| r as usize >= shape.0) {
            return Err(zerr(
                path,
                format!("row index {r} out of range for {} rows", shape.0),
            ));
        }
        csc_row_ptr(
            shape.0,
            &rows.into_iter().map(|r| r as u32).collect::<Vec<_>>(),
        )
    } else {
        read_u64(&open_array(store, &format!("{path}/indptr"))?, None)?
    };
    if indptr.len() != shape.0 + 1 {
        return Err(zerr(
            path,
            format!(
                "indptr has {} entries, expected n_rows + 1 = {}",
                indptr.len(),
                shape.0 + 1
            ),
        ));
    }
    Ok(SparseMatrixMeta {
        name: name.to_string(),
        shape,
        indptr,
    })
}

fn is_csc(store: &Store, path: &str) -> bool {
    matches!(node(store, path), Some(Node::Group(attrs))
        if attrs.get("encoding-type").and_then(Value::as_str) == Some("csc_matrix"))
}

/// The whole sparse group at `path` (`shape` rows × cols) as CSR; a CSC group
/// is transposed.
fn read_sparse_whole(store: &Store, path: &str, shape: (usize, usize)) -> Result<SparseMatrixCSR> {
    let csc = is_csc(store, path);
    let ptr = read_u64(&open_array(store, &format!("{path}/indptr"))?, None)?;
    let (n, what) = if csc {
        (shape.1, "n_cols")
    } else {
        (shape.0, "n_rows")
    };
    if ptr.len() != n + 1 {
        return Err(zerr(
            path,
            format!(
                "indptr has {} entries, expected {what} + 1 = {}",
                ptr.len(),
                n + 1
            ),
        ));
    }
    let nnz = *ptr.last().unwrap();
    if ptr.iter().any(|&p| p > nnz) {
        return Err(zerr(path, format!("indptr exceeds nnz {nnz}")));
    }
    let idx = read_u64(&open_array(store, &format!("{path}/indices"))?, None)?;
    let limit = if csc { shape.0 } else { shape.1 };
    if idx.len() < nnz as usize || idx.iter().any(|&i| i as usize >= limit) {
        return Err(zerr(path, "indices out of range"));
    }
    let idx: Vec<u32> = idx[..nnz as usize].iter().map(|&i| i as u32).collect();
    let data_arr = open_array(store, &format!("{path}/data"))?;
    let data = read_typed(&data_arr, 0..nnz as usize, detect_dtype(&data_arr))?;
    Ok(if csc {
        csc_to_csr(shape, &ptr, &idx, &data)
    } else {
        SparseMatrixCSR {
            shape,
            indptr: ptr,
            indices: idx,
            data,
        }
    })
}

/// Row chunks of the sparse group at `path`. A CSC group is read whole and
/// transposed on the first chunk.
// TODO: same ceiling as h5ad's sparse_chunks: a CSC matrix costs its full
// size in memory while it streams.
fn sparse_chunks<'a>(
    store: Store,
    path: String,
    meta: &'a SparseMatrixMeta,
    chunk_size: usize,
) -> ChunkStream<'a> {
    let mut csc: Option<SparseMatrixCSR> = None;
    row_chunks(meta.shape.0, chunk_size, move |rows| {
        if csc.is_none() && is_csc(&store, &path) {
            csc = Some(read_sparse_whole(&store, &path, meta.shape)?);
        }
        match &csc {
            Some(m) => Ok(csr_rows(m, rows)),
            None => read_csr_chunk(&store, &path, &meta.indptr, rows, meta.shape.1, None),
        }
    })
}

// ---------------------------------------------------------------------------
// Dataframes (same rules as h5ad's ad_read_dataframe)
// ---------------------------------------------------------------------------

fn read_dataframe(store: &Store, path: &str) -> Result<(Vec<String>, Vec<Column>)> {
    let Some(Node::Group(attrs)) = node(store, path) else {
        return Err(ScxError::InvalidFormat(format!("missing dataframe {path}")));
    };
    let index_name = attrs
        .get("_index")
        .and_then(Value::as_str)
        .unwrap_or("index");
    let index = read_index(store, &format!("{path}/{index_name}"))?;
    let col_names: Vec<String> = attrs
        .get("column-order")
        .and_then(Value::as_array)
        .map(|v| {
            v.iter()
                .filter_map(|s| s.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    let mut columns = Vec::new();
    for name in col_names {
        let col_path = format!("{path}/{name}");
        let data = match node(store, &col_path) {
            Some(Node::Group(_)) => {
                if node(store, &format!("{col_path}/codes")).is_some() {
                    read_categorical(store, &col_path)
                } else if node(store, &format!("{col_path}/values")).is_some() {
                    read_nullable(store, &col_path)
                } else {
                    Err(ScxError::InvalidFormat(format!(
                        "unknown group encoding at '{col_path}'"
                    )))
                }
            }
            Some(Node::Array(arr)) => read_column(&arr).map(|d| (d, Vec::new())),
            None => Err(ScxError::InvalidFormat(format!(
                "missing column '{col_path}'"
            ))),
        };
        match data {
            Ok((data, missing)) => columns.push(Column::with_missing(name, data, missing)),
            Err(e) => tracing::warn!("skipping column '{name}': {e}"),
        }
    }
    Ok((index, columns))
}

/// A plain string array, or (anndata >= 0.13) a nullable-string-array group
/// whose mask is ignored: an index has no meaningful missing value.
fn read_index(store: &Store, path: &str) -> Result<Vec<String>> {
    match node(store, path) {
        Some(Node::Array(arr)) => read_strings(&arr),
        Some(Node::Group(_)) if node(store, &format!("{path}/codes")).is_some() => {
            let (data, missing) = read_categorical(store, path)?;
            data.categorical_index(&missing, path)
        }
        Some(Node::Group(_)) => read_strings(&open_array(store, &format!("{path}/values"))?),
        None => Err(ScxError::InvalidFormat(format!("missing index '{path}'"))),
    }
}

fn read_column(arr: &ZArray) -> Result<ColumnData> {
    let dt = arr.data_type();
    if is_string(arr) {
        Ok(ColumnData::String(read_strings(arr)?))
    } else if is_float(arr) {
        Ok(ColumnData::Float(read_f64(arr, None)?))
    } else if *dt == zdt::bool() {
        Ok(ColumnData::Bool(read_bools(arr)?))
    } else {
        Ok(read_ints(arr)?)
    }
}

/// `Int64` for 64-bit and unsigned 32-bit arrays, `Int` otherwise, so values
/// beyond i32 are never truncated.
fn read_ints(arr: &ZArray) -> Result<ColumnData> {
    let v = read_i64(arr, None)?;
    let dt = arr.data_type();
    Ok(
        if *dt == zdt::int64() || *dt == zdt::uint32() || *dt == zdt::uint64() {
            ColumnData::Int64(v)
        } else {
            ColumnData::Int(v.into_iter().map(|x| x as i32).collect())
        },
    )
}

/// Code -1 is NA: it becomes code 0 with `missing[i] == true`.
fn read_categorical(store: &Store, path: &str) -> Result<(ColumnData, Vec<bool>)> {
    let raw = read_i64(&open_array(store, &format!("{path}/codes"))?, None)?;
    let missing = raw.iter().map(|&c| c < 0).collect();
    let codes = raw.iter().map(|&c| c.max(0) as u32).collect();
    let cats = open_array(store, &format!("{path}/categories"))?;
    let (levels, level_type) = if is_string(&cats) {
        (read_strings(&cats)?, LevelType::Str)
    } else if is_float(&cats) {
        let v = read_f64(&cats, None)?;
        (
            v.iter().map(|&v| float_level(v)).collect(),
            LevelType::Float,
        )
    } else if *cats.data_type() == zdt::bool() {
        let v = read_bools(&cats)?;
        (v.iter().map(|&v| bool_level(v)).collect(), LevelType::Bool)
    } else {
        let v = read_i64(&cats, None)?;
        (v.iter().map(|v| v.to_string()).collect(), LevelType::Int)
    };
    let ordered = matches!(node(store, path), Some(Node::Group(a))
        if a.get("ordered").and_then(Value::as_bool) == Some(true));
    Ok((
        ColumnData::Categorical {
            codes,
            levels,
            ordered,
            level_type,
        },
        missing,
    ))
}

/// `values` + `mask` (mask true = NA), as for pandas' nullable dtypes.
fn read_nullable(store: &Store, path: &str) -> Result<(ColumnData, Vec<bool>)> {
    let values = open_array(store, &format!("{path}/values"))?;
    let missing = match open_array(store, &format!("{path}/mask")) {
        Ok(m) => read_bools(&m)?,
        Err(_) => Vec::new(),
    };
    let data = if is_string(&values) {
        ColumnData::String(read_strings(&values)?)
    } else if *values.data_type() == zdt::bool() {
        ColumnData::Bool(read_bools(&values)?)
    } else if is_float(&values) {
        ColumnData::Float(read_f64(&values, None)?)
    } else {
        read_ints(&values)?
    };
    Ok((data, missing))
}

// ---------------------------------------------------------------------------
// uns (same JSON mapping as h5_json::read_json)
// ---------------------------------------------------------------------------

/// The group at `path` as JSON; numeric arrays of at least `UNS_TYPED_MIN`
/// values go to `arrays` under `rel` (the group's path below the uns root).
fn walk_group(
    store: &Store,
    path: &str,
    rel: &str,
    arrays: &mut BTreeMap<String, UnsArray>,
) -> Value {
    let mut map = Map::new();
    for name in children(store, path) {
        let child = format!("{path}/{name}");
        let rel_child = if rel.is_empty() {
            name.clone()
        } else {
            format!("{rel}/{name}")
        };
        let value = match node(store, &child) {
            Some(Node::Group(_)) => walk_group(store, &child, &rel_child, arrays),
            Some(Node::Array(arr)) => match typed_array(&arr) {
                Ok(Some(a)) => {
                    arrays.insert(rel_child, a);
                    continue;
                }
                Ok(None) => match array_to_json(&arr) {
                    Ok(v) => v,
                    // Skipped rather than null: null is a NaN (see h5_json).
                    Err(e) => {
                        tracing::warn!("{child}: {e}; it is not carried");
                        continue;
                    }
                },
                Err(e) => {
                    tracing::warn!("{child}: {e}; it is not carried");
                    continue;
                }
            },
            None => continue,
        };
        map.insert(name, value);
    }
    // A sparse matrix keeps its encoding and shape (see h5_json::sparse_tag).
    if let Some(Node::Group(attrs)) = node(store, path) {
        let kind = attrs.get("encoding-type").and_then(Value::as_str);
        if kind.is_some_and(crate::h5_json::is_sparse) {
            for key in ["encoding-type", "shape"] {
                if let Some(v) = attrs.get(key) {
                    map.insert(key.into(), v.clone());
                }
            }
        }
    }
    Value::Object(map)
}

/// A numeric array of at least `UNS_TYPED_MIN` values, in its stored type.
fn typed_array(arr: &ZArray) -> Result<Option<UnsArray>> {
    let shape: Vec<usize> = arr.shape().iter().map(|&n| n as usize).collect();
    if shape.iter().product::<usize>() < UNS_TYPED_MIN {
        return Ok(None);
    }
    let (dt, all) = (arr.data_type(), subset(arr, None));
    let data = if *dt == zdt::int8() {
        UnsData::I8(get(arr, all)?)
    } else if *dt == zdt::int16() {
        UnsData::I16(get(arr, all)?)
    } else if *dt == zdt::int32() {
        UnsData::I32(get(arr, all)?)
    } else if *dt == zdt::int64() {
        UnsData::I64(get(arr, all)?)
    } else if *dt == zdt::uint8() {
        UnsData::U8(get(arr, all)?)
    } else if *dt == zdt::uint16() {
        UnsData::U16(get(arr, all)?)
    } else if *dt == zdt::uint32() {
        UnsData::U32(get(arr, all)?)
    } else if *dt == zdt::uint64() {
        UnsData::U64(get(arr, all)?)
    } else if *dt == zdt::float32() {
        UnsData::F32(get(arr, all)?)
    } else if *dt == zdt::float64() {
        UnsData::F64(get(arr, all)?)
    } else {
        return Ok(None);
    };
    Ok(Some(UnsArray { shape, data }))
}

fn array_to_json(arr: &ZArray) -> Result<Value> {
    // As h5_json::dataset_json: bools, ints, unsigned ints, floats and strings;
    // a 0-D array is a scalar, and so is a one-element string array; 2-D and
    // up are nested rows.
    fn vec_or_scalar<T: serde::Serialize>(scalar: bool, v: Vec<T>) -> Value {
        if scalar {
            v.into_iter().next().map_or(Value::Null, |x| json!(x))
        } else {
            json!(v)
        }
    }
    let shape: Vec<usize> = arr.shape().iter().map(|&n| n as usize).collect();
    let scalar = shape.is_empty();
    let dt = arr.data_type();
    let unsigned = [zdt::uint8(), zdt::uint16(), zdt::uint32(), zdt::uint64()].contains(dt);
    let v = if is_string(arr) {
        let v = read_strings(arr)?;
        vec_or_scalar(scalar || v.len() == 1, v)
    } else if *dt == zdt::bool() {
        vec_or_scalar(scalar, read_bools(arr)?)
    } else if is_float(arr) {
        vec_or_scalar(scalar, read_f64(arr, None)?)
    } else if unsigned {
        vec_or_scalar(scalar, read_u64(arr, None)?)
    } else {
        vec_or_scalar(scalar, read_i64(arr, None)?)
    };
    Ok(match v {
        Value::Array(flat) if shape.len() >= 2 => crate::h5_json::nest(flat, &shape),
        v => v,
    })
}

// ---------------------------------------------------------------------------
// DatasetReader impl
// ---------------------------------------------------------------------------

#[async_trait]
impl DatasetReader for ZarrAdReader {
    fn x_indptr(&self) -> &[u64] {
        let Some(cell) = &self.indptr else {
            return &[];
        };
        // The trait can't return an error; streaming X reports it.
        load_indptr(cell, || self.read_indptr(None)).unwrap_or_else(|e| {
            tracing::warn!("{}/indptr: {e}", self.x_path);
            &[]
        })
    }

    fn shape(&self) -> (usize, usize) {
        (self.n_obs, self.n_vars)
    }

    fn dtype(&self) -> DataType {
        self.dtype
    }

    async fn obs(&mut self) -> Result<ObsTable> {
        let (index, columns) = read_dataframe(&self.store, "obs")?;
        Ok(ObsTable { index, columns })
    }

    async fn var(&mut self) -> Result<VarTable> {
        let (index, columns) = read_dataframe(&self.store, "var")?;
        Ok(VarTable { index, columns })
    }

    async fn obsm(&mut self) -> Result<Embeddings> {
        let mut map = HashMap::new();
        for name in children(&self.store, "obsm") {
            match read_embedding(&self.store, &format!("obsm/{name}")) {
                Ok(m) => {
                    // Guard against transposed storage, as h5ad does.
                    let m = if m.shape.0 != self.n_obs && m.shape.1 == self.n_obs {
                        transpose(m)
                    } else {
                        m
                    };
                    map.insert(name, m);
                }
                Err(e) => tracing::warn!("skipping obsm['{name}']: {e}"),
            }
        }
        Ok(Embeddings { map })
    }

    async fn uns(&mut self) -> Result<UnsTable> {
        if !is_group(&self.store, "uns") {
            return Ok(UnsTable::default());
        }
        let mut arrays = BTreeMap::new();
        let mut raw = walk_group(&self.store, "uns", "", &mut arrays);
        // scx_provenance is stored as a JSON string; parse it back (as h5ad).
        if let Some(obj) = raw.as_object_mut() {
            if let Some(Value::String(s)) = obj.get("scx_provenance") {
                if let Ok(parsed) = serde_json::from_str::<Value>(s) {
                    obj.insert("scx_provenance".to_string(), parsed);
                }
            }
        }
        Ok(UnsTable { raw, arrays })
    }

    async fn varm(&mut self) -> Result<Varm> {
        let mut map = HashMap::new();
        for name in children(&self.store, "varm") {
            match read_dense_2d(&self.store, &format!("varm/{name}")) {
                Ok(m) => {
                    map.insert(name, m);
                }
                Err(e) => tracing::warn!("skipping varm['{name}']: {e}"),
            }
        }
        Ok(Varm { map })
    }

    async fn layer_metas(&mut self) -> Result<Vec<SparseMatrixMeta>> {
        let mut metas = Vec::new();
        for name in children(&self.store, "layers") {
            let path = format!("layers/{name}");
            // The layer already serving as X (no X, or open_layer) is not also a
            // layer, or every consumer carries the matrix twice (h5ad: PR #34).
            if path == self.x_path {
                continue;
            }
            match node(&self.store, &path) {
                // Dense layer: shape only; indptr stays empty.
                Some(Node::Array(arr)) if arr.shape().len() == 2 => metas.push(SparseMatrixMeta {
                    name,
                    shape: (arr.shape()[0] as usize, arr.shape()[1] as usize),
                    indptr: Vec::new(),
                }),
                Some(Node::Array(arr)) => tracing::warn!(
                    "skipping dense layer '{name}': unexpected rank {}",
                    arr.shape().len()
                ),
                _ => match sparse_meta(&self.store, &name, &path) {
                    Ok(m) => metas.push(m),
                    Err(e) => tracing::warn!("skipping layers['{name}']: {e}"),
                },
            }
        }
        Ok(metas)
    }

    async fn obsp_metas(&mut self) -> Result<Vec<SparseMatrixMeta>> {
        let mut metas = Vec::new();
        for name in children(&self.store, "obsp") {
            let path = format!("obsp/{name}");
            match node(&self.store, &path) {
                // Dense: shape only; indptr stays empty (as layers).
                Some(Node::Array(arr)) if arr.shape().len() == 2 => metas.push(SparseMatrixMeta {
                    name,
                    shape: (arr.shape()[0] as usize, arr.shape()[1] as usize),
                    indptr: Vec::new(),
                }),
                _ => match sparse_meta(&self.store, &name, &path) {
                    Ok(m) => metas.push(m),
                    Err(e) => tracing::warn!("skipping obsp['{name}']: {e}"),
                },
            }
        }
        Ok(metas)
    }

    fn layer_stream<'a>(
        &'a self,
        meta: &'a SparseMatrixMeta,
        chunk_size: usize,
    ) -> ChunkStream<'a> {
        let store = self.store.clone();
        let path = format!("layers/{}", meta.name);
        let (n_rows, n_cols) = meta.shape;
        if !meta.indptr.is_empty() {
            return sparse_chunks(store, path, meta, chunk_size);
        }
        row_chunks(n_rows, chunk_size, move |rows| {
            read_dense_chunk(&store, &path, rows, n_cols, None)
        })
    }

    fn obsp_stream<'a>(&'a self, meta: &'a SparseMatrixMeta, chunk_size: usize) -> ChunkStream<'a> {
        let store = self.store.clone();
        let path = format!("obsp/{}", meta.name);
        if !meta.indptr.is_empty() {
            return sparse_chunks(store, path, meta, chunk_size);
        }
        let n_cols = meta.shape.1;
        row_chunks(meta.shape.0, chunk_size, move |rows| {
            read_dense_chunk(&store, &path, rows, n_cols, None)
        })
    }

    async fn raw_meta(&mut self) -> Result<Option<SparseMatrixMeta>> {
        let meta = match node(&self.store, "raw/X") {
            None => return Ok(None),
            // Dense: an empty indptr marks it for raw_stream.
            Some(Node::Array(arr)) if arr.shape().len() == 2 => SparseMatrixMeta {
                name: "raw".into(),
                shape: (arr.shape()[0] as usize, arr.shape()[1] as usize),
                indptr: Vec::new(),
            },
            Some(Node::Array(arr)) => {
                return Err(zerr(
                    "raw/X",
                    format!("dense raw/X must be 2-D, has rank {}", arr.shape().len()),
                ))
            }
            Some(Node::Group(_)) => sparse_meta(&self.store, "raw", "raw/X")?,
        };
        // As in h5ad: raw has X's cells, but may have other genes.
        if meta.shape.0 != self.n_obs {
            tracing::warn!(shape = ?meta.shape, "raw/X does not have X's cells; it is not read");
            return Ok(None);
        }
        Ok(Some(meta))
    }

    async fn raw_var(&mut self) -> Result<Option<VarTable>> {
        if node(&self.store, "raw/var").is_none() {
            return Ok(None);
        }
        let (index, columns) = read_dataframe(&self.store, "raw/var")?;
        Ok(Some(VarTable { index, columns }))
    }

    fn raw_stream<'a>(&'a self, meta: &'a SparseMatrixMeta, chunk_size: usize) -> ChunkStream<'a> {
        let store = self.store.clone();
        let (n_rows, n_cols) = meta.shape;
        if !meta.indptr.is_empty() {
            return sparse_chunks(store, "raw/X".to_string(), meta, chunk_size);
        }
        row_chunks(n_rows, chunk_size, move |rows| {
            read_dense_chunk(&store, "raw/X", rows, n_cols, None)
        })
    }

    fn x_stream(&mut self) -> ChunkStream<'_> {
        self.x_stream_rows(vec![0..self.n_obs])
    }

    fn reads_row_ranges(&self) -> bool {
        self.col_ptr.is_none()
    }

    fn x_col_ptr(&self) -> &[u64] {
        self.col_ptr.as_deref().unwrap_or(&[])
    }

    fn x_stream_cols(&mut self, ranges: Vec<Range<usize>>) -> ChunkStream<'_> {
        let this = &*self;
        let Some(col_ptr) = this.col_ptr.as_deref() else {
            return error_stream(format!(
                "{} is stored by cell; write a gene-major copy with `scx convert --gene-major`",
                this.x_path
            ));
        };
        // CSC on disk is the CSR of the transpose: read genes as its rows.
        let (store, base) = (this.store.clone(), this.x_path.clone());
        row_range_chunks(this.n_vars, ranges, this.chunk_size, move |cols| {
            read_csr_chunk(&store, &base, col_ptr, cols, this.n_obs, Some(this.dtype))
        })
    }

    fn x_stream_rows(&mut self, ranges: Vec<Range<usize>>) -> ChunkStream<'_> {
        if self.col_ptr.is_some() {
            return error_stream(GENE_MAJOR_X.into());
        }
        let store = self.store.clone();
        let base = self.x_path.clone();
        let (n_obs, n_vars, dtype) = (self.n_obs, self.n_vars, self.dtype);
        let this = &*self;
        if base.is_empty() {
            return row_range_chunks(n_obs, ranges, this.chunk_size, move |rows| {
                Ok(MatrixChunk::zeros(rows, n_vars, dtype))
            });
        }
        let Some(cell) = &this.indptr else {
            return row_range_chunks(n_obs, ranges, this.chunk_size, move |rows| {
                read_dense_chunk(&store, &base, rows, n_vars, Some(dtype))
            });
        };
        let whole = normalize_ranges(ranges.clone()) == [0..n_obs];
        let full = match stream_indptr(cell, whole, || this.read_indptr(None)) {
            Ok(full) => full,
            Err(e) => return error_stream(e.to_string()),
        };
        row_range_chunks(n_obs, ranges, this.chunk_size, move |rows| {
            read_block(
                full,
                rows,
                |part| this.read_indptr(Some(part)),
                |ip, rows| read_csr_chunk(&store, &base, ip, rows, n_vars, Some(dtype)),
            )
        })
    }
}

fn transpose(m: DenseMatrix) -> DenseMatrix {
    let (r, c) = m.shape;
    let mut data = vec![0.0; r * c];
    for i in 0..r {
        for j in 0..c {
            data[j * r + i] = m.data[i * c + j];
        }
    }
    DenseMatrix {
        shape: (c, r),
        data,
    }
}

mod writer;
pub use writer::{ZarrAdWriter, DEFAULT_SHARD_BYTES};

#[cfg(test)]
mod tests;
