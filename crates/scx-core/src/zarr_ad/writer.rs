//! AnnData Zarr v3 store writer: the layout `anndata.write_zarr` produces,
//! as [`ZarrAdReader`](super::ZarrAdReader) reads it and [`H5AdWriter`]
//! writes it to HDF5 (same encodings, same dataframe/categorical/nullable
//! rules; the two writers differ only in the container).
//!
//! Zarr v3 only. Arrays are zstd-compressed and regular-chunked. X, layers and
//! obsp stream: `data`/`indices` are sharded as anndata >= 0.13 does (zstd
//! inside `sharding_indexed`), but with fixed sizes, as the length isn't known
//! up front. They grow by `set_shape` per shard and their metadata is stored
//! once at the end.
//!
//! Call order is the one every [`DatasetWriter`] has: metadata in any order,
//! then `write_x_chunk` in row order, then `finalize`, which consolidates the
//! metadata.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{json, Map, Value};
use zarrs::array::codec::array_to_bytes::sharding::{ShardingCodecOptions, SubchunkWriteOrder};
use zarrs::array::codec::ZstdCodec;
use zarrs::array::{
    data_type as zdt, Array, ArrayBuilder, CodecSpecificOptions, DataType as ZDataType, Element,
    FillValue,
};
use zarrs::filesystem::FilesystemStore;
use zarrs::group::GroupBuilder;
use zarrs::metadata::v3::AdditionalFieldV3;
use zarrs::node::Node;
use zarrs::storage::{ReadableStorageTraits, StoreKey};

use crate::h5ad::writer::cast;
use crate::{
    dtype::{DataType, TypedVec},
    error::{Result, ScxError},
    ir::{
        bool_levels, float_levels, int_levels, uns_chunk, Column, ColumnData, DenseMatrix,
        Embeddings, MatrixChunk, ObsTable, SparseMatrixCSR, SparseMatrixMeta, UnsArray, UnsData,
        UnsTable, VarTable, Varm,
    },
    stream::DatasetWriter,
};

type Store = Arc<FilesystemStore>;
type ZArray = Array<FilesystemStore>;

/// Elements per chunk of the arrays written in one go (4 MiB of f32).
const CHUNK_ELEMS: u64 = 1 << 20;
/// Elements per chunk inside a shard of the growable `data`/`indices` arrays
/// (1 MiB of f32).
pub(super) const SUBCHUNK_ELEMS: u64 = 1 << 18;
/// Default elements per shard, i.e. per file, of the growable arrays (256 MiB
/// of f32). The writer buffers one shard per array. Small in tests, to cross
/// shards.
pub(super) const SHARD_ELEMS: u64 = SUBCHUNK_ELEMS * if cfg!(test) { 4 } else { 256 };
/// Default uncompressed bytes per shard: `SHARD_ELEMS` 4-byte values.
pub const DEFAULT_SHARD_BYTES: u64 = SHARD_ELEMS * 4;
/// zstd level 0 is the library default (3), which is what anndata writes.
const ZSTD_LEVEL: i32 = 0;

fn zerr(path: &str, e: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> ScxError {
    ScxError::Zarr {
        path: path.to_string(),
        source: e.into(),
    }
}

fn zpath(path: &str) -> String {
    format!("/{}", path.trim_start_matches('/'))
}

fn encoding(kind: &str, version: &str) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("encoding-type".into(), json!(kind));
    m.insert("encoding-version".into(), json!(version));
    m
}

fn array_enc() -> Map<String, Value> {
    encoding("array", "0.2.0")
}

fn create_group(store: &Store, path: &str, attrs: Map<String, Value>) -> Result<()> {
    GroupBuilder::new()
        .attributes(attrs)
        .build(store.clone(), &zpath(path))
        .map_err(|e| zerr(path, e))?
        .store_metadata()
        .map_err(|e| zerr(path, e))
}

/// Copy every node's metadata into the root `zarr.json`, as anndata does, so a
/// reader opens the store with one request. Nothing may be written after it.
fn consolidate_metadata(store: &Store) -> Result<()> {
    let nodes = Node::open(store, "/")
        .map_err(|e| zerr("/", e))?
        .consolidate_metadata()
        .unwrap_or_default();
    // From a HashMap: sorted, so that two writes give the same bytes.
    let mut paths: Vec<String> = nodes.into_keys().collect();
    paths.sort();
    let mut metadata = Map::new();
    for path in paths {
        // As stored: zarrs' own copy abbreviates codecs to bare names, which
        // not every reader takes.
        let key = StoreKey::new(format!("{path}/zarr.json")).map_err(|e| zerr(&path, e))?;
        let bytes = store.get(&key).map_err(|e| zerr(&path, e))?;
        let bytes = bytes.ok_or_else(|| zerr(&path, "no zarr.json"))?;
        let meta: Value = serde_json::from_slice(&bytes).map_err(|e| zerr(&path, e))?;
        metadata.insert(path, meta);
    }
    let field = AdditionalFieldV3::new(json!({"kind": "inline", "metadata": metadata}), false);
    GroupBuilder::new()
        .attributes(encoding("anndata", "0.1.0"))
        .additional_fields([("consolidated_metadata".to_string(), field)].into())
        .build(store.clone(), "/")
        .map_err(|e| zerr("/", e))?
        .store_metadata()
        .map_err(|e| zerr("/", e))
}

/// A regular-chunked, zstd-compressed array; metadata stored. With `subchunk`,
/// `chunk` is a shard of chunks of that shape, each compressed on its own.
#[allow(clippy::too_many_arguments)]
fn create_array(
    store: &Store,
    path: &str,
    data_type: ZDataType,
    fill: FillValue,
    shape: Vec<u64>,
    chunk: Vec<u64>,
    subchunk: Option<Vec<u64>>,
    attrs: Map<String, Value>,
) -> Result<ZArray> {
    // zarrs writes a shard's chunks in the order they finish compressing by
    // default, so two writes of the same data would differ.
    let sharding = ShardingCodecOptions::default().with_subchunk_write_order(SubchunkWriteOrder::C);
    let arr = ArrayBuilder::new(shape, chunk, data_type, fill)
        .subchunk_shape(subchunk)
        .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(ZSTD_LEVEL, false))])
        .codec_specific_options(CodecSpecificOptions::default().with_option(sharding))
        .attributes(attrs)
        .build(store.clone(), &zpath(path))
        .map_err(|e| zerr(path, e))?;
    arr.store_metadata().map_err(|e| zerr(path, e))?;
    Ok(arr)
}

/// A whole 1-D array in one go: one chunk, or one shard of `CHUNK_ELEMS` chunks.
fn write_1d<T: Element>(
    store: &Store,
    path: &str,
    data_type: ZDataType,
    fill: FillValue,
    values: &[T],
    attrs: Map<String, Value>,
) -> Result<()> {
    let n = values.len() as u64;
    let (chunk, subchunk) = if n > CHUNK_ELEMS {
        let shard = n.div_ceil(CHUNK_ELEMS) * CHUNK_ELEMS;
        (shard, Some(vec![CHUNK_ELEMS]))
    } else {
        (n.max(1), None)
    };
    let arr = create_array(
        store,
        path,
        data_type,
        fill,
        vec![n],
        vec![chunk],
        subchunk,
        attrs,
    )?;
    if n > 0 {
        arr.store_array_subset(&vec![0..n], values)
            .map_err(|e| zerr(path, e))?;
    }
    Ok(())
}

fn write_strings(store: &Store, path: &str, v: &[String], attrs: Map<String, Value>) -> Result<()> {
    write_1d(store, path, zdt::string(), FillValue::from(""), v, attrs)
}

fn write_bools(store: &Store, path: &str, v: &[bool], attrs: Map<String, Value>) -> Result<()> {
    write_1d(store, path, zdt::bool(), FillValue::from(false), v, attrs)
}

fn write_i32s(store: &Store, path: &str, v: &[i32], attrs: Map<String, Value>) -> Result<()> {
    write_1d(store, path, zdt::int32(), FillValue::from(0i32), v, attrs)
}

fn write_i64s(store: &Store, path: &str, v: &[i64], attrs: Map<String, Value>) -> Result<()> {
    write_1d(store, path, zdt::int64(), FillValue::from(0i64), v, attrs)
}

fn write_f64s(store: &Store, path: &str, v: &[f64], attrs: Map<String, Value>) -> Result<()> {
    write_1d(store, path, zdt::float64(), FillValue::from(0f64), v, attrs)
}

/// An uns array of `shape` (row-major `values`), in row-wise chunks.
fn write_nd<T: Element>(
    store: &Store,
    path: &str,
    data_type: ZDataType,
    fill: FillValue,
    shape: &[u64],
    values: &[T],
) -> Result<()> {
    let dims: Vec<usize> = shape.iter().map(|&n| n as usize).collect();
    let chunk: Vec<u64> = uns_chunk(&dims).iter().map(|&n| n as u64).collect();
    let arr = create_array(
        store,
        path,
        data_type,
        fill,
        shape.to_vec(),
        chunk,
        None,
        array_enc(),
    )?;
    if !values.is_empty() {
        let all: Vec<_> = shape.iter().map(|&n| 0..n).collect();
        arr.store_array_subset(&all, values)
            .map_err(|e| zerr(path, e))?;
    }
    Ok(())
}

/// A typed uns array in its stored type.
fn write_typed(store: &Store, path: &str, a: &UnsArray) -> Result<()> {
    let shape: Vec<u64> = a.shape.iter().map(|&n| n as u64).collect();
    match &a.data {
        UnsData::I8(v) => write_nd(store, path, zdt::int8(), FillValue::from(0i8), &shape, v),
        UnsData::I16(v) => write_nd(store, path, zdt::int16(), FillValue::from(0i16), &shape, v),
        UnsData::I32(v) => write_nd(store, path, zdt::int32(), FillValue::from(0i32), &shape, v),
        UnsData::I64(v) => write_nd(store, path, zdt::int64(), FillValue::from(0i64), &shape, v),
        UnsData::U8(v) => write_nd(store, path, zdt::uint8(), FillValue::from(0u8), &shape, v),
        UnsData::U16(v) => write_nd(store, path, zdt::uint16(), FillValue::from(0u16), &shape, v),
        UnsData::U32(v) => write_nd(store, path, zdt::uint32(), FillValue::from(0u32), &shape, v),
        UnsData::U64(v) => write_nd(store, path, zdt::uint64(), FillValue::from(0u64), &shape, v),
        UnsData::F32(v) => write_nd(
            store,
            path,
            zdt::float32(),
            FillValue::from(0f32),
            &shape,
            v,
        ),
        UnsData::F64(v) => write_nd(
            store,
            path,
            zdt::float64(),
            FillValue::from(0f64),
            &shape,
            v,
        ),
    }
}

/// A 0-d array holding one value, as anndata stores uns scalars.
fn write_scalar<T: Element>(
    store: &Store,
    path: &str,
    data_type: ZDataType,
    fill: FillValue,
    value: T,
    attrs: Map<String, Value>,
) -> Result<()> {
    let arr = create_array(store, path, data_type, fill, vec![], vec![], None, attrs)?;
    arr.store_chunk(&[], &[value][..])
        .map_err(|e| zerr(path, e))
}

/// `indptr` as int32, or int64 when it doesn't fit (as h5ad).
fn write_indptr(store: &Store, path: &str, indptr: &[u64]) -> Result<()> {
    if indptr.last().is_some_and(|&n| n > i32::MAX as u64) {
        let v: Vec<i64> = indptr.iter().map(|&x| x as i64).collect();
        write_1d(
            store,
            path,
            zdt::int64(),
            FillValue::from(0i64),
            &v,
            array_enc(),
        )
    } else {
        let v: Vec<i32> = indptr.iter().map(|&x| x as i32).collect();
        write_i32s(store, path, &v, array_enc())
    }
}

fn write_2d_f64(store: &Store, path: &str, mat: &DenseMatrix) -> Result<()> {
    let (r, c) = (mat.shape.0 as u64, mat.shape.1 as u64);
    if mat.data.len() as u64 != r * c {
        return Err(ScxError::InvalidFormat(format!(
            "{path}: {} values for shape {:?}",
            mat.data.len(),
            mat.shape
        )));
    }
    let rows_per_chunk = (CHUNK_ELEMS / c.max(1)).clamp(1, r.max(1));
    let arr = create_array(
        store,
        path,
        zdt::float64(),
        FillValue::from(0f64),
        vec![r, c],
        vec![rows_per_chunk, c.max(1)],
        None,
        array_enc(),
    )?;
    if r > 0 && c > 0 {
        arr.store_array_subset(&vec![0..r, 0..c], &mat.data[..])
            .map_err(|e| zerr(path, e))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Dataframes (same rules as h5ad's write_dataframe / write_column)
// ---------------------------------------------------------------------------

fn write_dataframe(store: &Store, path: &str, index: &[String], columns: &[Column]) -> Result<()> {
    // A column named "_index" collides with the reserved index array (h5ad
    // drops it for the same reason).
    let columns: Vec<&Column> = columns
        .iter()
        .filter(|c| {
            if c.name == "_index" {
                tracing::warn!(group = path, "dropping column '_index': reserved");
            }
            c.name != "_index"
        })
        .collect();
    let mut attrs = encoding("dataframe", "0.2.0");
    attrs.insert("_index".into(), json!("_index"));
    attrs.insert(
        "column-order".into(),
        Value::from(columns.iter().map(|c| c.name.clone()).collect::<Vec<_>>()),
    );
    create_group(store, path, attrs)?;
    write_strings(
        store,
        &format!("{path}/_index"),
        index,
        encoding("string-array", "0.2.0"),
    )?;
    for col in columns {
        write_column(store, &format!("{path}/{}", col.name), col)?;
    }
    Ok(())
}

/// `values` + `mask` (mask true = NA, the inverse of `Column::mask`).
fn write_nullable(
    store: &Store,
    path: &str,
    kind: &str,
    present: &[bool],
    values: impl FnOnce(&str) -> Result<()>,
) -> Result<()> {
    create_group(store, path, encoding(kind, "0.1.0"))?;
    values(&format!("{path}/values"))?;
    let missing: Vec<bool> = present.iter().map(|&p| !p).collect();
    write_bools(store, &format!("{path}/mask"), &missing, array_enc())
}

fn write_column(store: &Store, path: &str, col: &Column) -> Result<()> {
    match (&col.data, &col.mask) {
        (ColumnData::Float(v), mask) => {
            // Float NA is NaN, so no mask group is needed.
            let vals: Vec<f64> = match mask {
                None => v.clone(),
                Some(m) => v
                    .iter()
                    .zip(m)
                    .map(|(&x, &p)| if p { x } else { f64::NAN })
                    .collect(),
            };
            write_f64s(store, path, &vals, array_enc())
        }
        (ColumnData::Int(v), Some(m)) => write_nullable(store, path, "nullable-integer", m, |p| {
            write_i32s(store, p, v, array_enc())
        }),
        (ColumnData::Int64(v), Some(m)) => {
            write_nullable(store, path, "nullable-integer", m, |p| {
                write_i64s(store, p, v, array_enc())
            })
        }
        (ColumnData::Bool(v), Some(m)) => write_nullable(store, path, "nullable-boolean", m, |p| {
            write_bools(store, p, v, array_enc())
        }),
        (ColumnData::String(v), Some(m)) => {
            write_nullable(store, path, "nullable-string-array", m, |p| {
                write_strings(store, p, v, encoding("string-array", "0.2.0"))
            })
        }
        (ColumnData::Int(v), None) => write_i32s(store, path, v, array_enc()),
        (ColumnData::Int64(v), None) => write_i64s(store, path, v, array_enc()),
        (ColumnData::Bool(v), None) => write_bools(store, path, v, array_enc()),
        (ColumnData::String(v), None) => {
            write_strings(store, path, v, encoding("string-array", "0.2.0"))
        }
        (
            ColumnData::Categorical {
                codes,
                levels,
                ordered,
                level_type,
            },
            _,
        ) => {
            let mut attrs = encoding("categorical", "0.2.0");
            attrs.insert("ordered".into(), json!(ordered));
            create_group(store, path, attrs)?;
            // NA is code -1; codes are the narrowest signed int holding every
            // level index (as h5ad).
            let codes: Vec<i32> = codes
                .iter()
                .enumerate()
                .map(|(i, &c)| if col.is_na(i) { -1 } else { c as i32 })
                .collect();
            let cp = format!("{path}/codes");
            if levels.len() <= i8::MAX as usize {
                let c: Vec<i8> = codes.iter().map(|&x| x as i8).collect();
                write_1d(
                    store,
                    &cp,
                    zdt::int8(),
                    FillValue::from(0i8),
                    &c,
                    array_enc(),
                )?;
            } else if levels.len() <= i16::MAX as usize {
                let c: Vec<i16> = codes.iter().map(|&x| x as i16).collect();
                write_1d(
                    store,
                    &cp,
                    zdt::int16(),
                    FillValue::from(0i16),
                    &c,
                    array_enc(),
                )?;
            } else {
                write_i32s(store, &cp, &codes, array_enc())?;
            }
            // Typed levels go back as their type; labels that don't parse
            // (none should) fall back to strings.
            let cats = format!("{path}/categories");
            if let Some(v) = int_levels(*level_type, levels) {
                write_i64s(store, &cats, &v, array_enc())
            } else if let Some(v) = float_levels(*level_type, levels) {
                write_f64s(store, &cats, &v, array_enc())
            } else if let Some(v) = bool_levels(*level_type, levels) {
                write_bools(store, &cats, &v, array_enc())
            } else {
                write_strings(store, &cats, levels, encoding("string-array", "0.2.0"))
            }
        }
    }
}

fn write_dense_dict(store: &Store, path: &str, map: &HashMap<String, DenseMatrix>) -> Result<()> {
    create_group(store, path, encoding("dict", "0.1.0"))?;
    let mut names: Vec<&String> = map.keys().collect();
    names.sort();
    for name in names {
        write_2d_f64(store, &format!("{path}/{name}"), &map[name])?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// uns (same mapping as h5_json::write_json for AnnData)
// ---------------------------------------------------------------------------

fn write_json(store: &Store, path: &str, value: &Value) -> Result<()> {
    use crate::h5_json::{is_empty_index, numeric_array, sparse_tag, Num};
    let scalar_enc = encoding("numeric-scalar", "0.2.0");
    if let Value::Array(a) = value {
        if let Some((shape, num)) = numeric_array(a) {
            let shape: Vec<u64> = shape.iter().map(|&n| n as u64).collect();
            return match num {
                Num::I64(v) => {
                    write_nd(store, path, zdt::int64(), FillValue::from(0i64), &shape, &v)
                }
                Num::F64(v) => write_nd(
                    store,
                    path,
                    zdt::float64(),
                    FillValue::from(0f64),
                    &shape,
                    &v,
                ),
            };
        }
    }
    match value {
        // The readers skip what they can't carry, so null is a NaN.
        Value::Null => write_scalar(
            store,
            path,
            zdt::float64(),
            FillValue::from(0f64),
            f64::NAN,
            scalar_enc,
        ),
        Value::Bool(b) => write_scalar(
            store,
            path,
            zdt::bool(),
            FillValue::from(false),
            *b,
            scalar_enc,
        ),
        Value::Number(n) => match (n.as_i64(), n.as_u64()) {
            (Some(i), _) => write_scalar(
                store,
                path,
                zdt::int64(),
                FillValue::from(0i64),
                i,
                scalar_enc,
            ),
            (None, Some(u)) => write_scalar(
                store,
                path,
                zdt::uint64(),
                FillValue::from(0u64),
                u,
                scalar_enc,
            ),
            _ => write_scalar(
                store,
                path,
                zdt::float64(),
                FillValue::from(0f64),
                n.as_f64().unwrap_or(f64::NAN),
                scalar_enc,
            ),
        },
        Value::String(s) => write_scalar(
            store,
            path,
            zdt::string(),
            FillValue::from(""),
            s.clone(),
            encoding("string", "0.2.0"),
        ),
        Value::Array(a) if a.iter().all(Value::is_boolean) && !a.is_empty() => {
            let v: Vec<bool> = a.iter().map(|v| v.as_bool() == Some(true)).collect();
            write_bools(store, path, &v, array_enc())
        }
        Value::Array(a) if a.iter().all(Value::is_string) => {
            let v: Vec<String> = a
                .iter()
                .map(|s| s.as_str().unwrap_or_default().to_string())
                .collect();
            write_strings(store, path, &v, encoding("string-array", "0.2.0"))
        }
        Value::Array(a) => {
            create_group(store, path, encoding("dict", "0.1.0"))?;
            for (i, v) in a.iter().enumerate() {
                write_json(store, &format!("{path}/{i}"), v)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            if let Some((kind, shape)) = sparse_tag(map) {
                let mut attrs = encoding(kind, "0.1.0");
                attrs.insert("shape".into(), json!(shape));
                create_group(store, path, attrs)?;
                for (k, v) in map {
                    let child = format!("{path}/{k}");
                    if is_empty_index(k, v) {
                        let fill = FillValue::from(0i64);
                        write_nd::<i64>(store, &child, zdt::int64(), fill, &[0], &[])?;
                    } else if k != "encoding-type" && k != "shape" {
                        write_json(store, &child, v)?;
                    }
                }
                return Ok(());
            }
            create_group(store, path, encoding("dict", "0.1.0"))?;
            for (k, v) in map {
                write_json(store, &format!("{path}/{k}"), v)?;
            }
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming CSR groups (X, layers, obsp)
// ---------------------------------------------------------------------------

/// A 1-D array appended to chunk by chunk; its metadata is stored on `finish`.
///
/// Appends are buffered and stored as whole shards: storing part of one makes
/// zarrs read, decompress, merge and recompress it on every append. A whole
/// shard also compresses on all cores, a chunk each.
struct Growable {
    arr: ZArray,
    /// Elements stored so far.
    len: u64,
    /// Little-endian bytes not yet stored.
    buf: Vec<u8>,
    elem_size: usize,
    /// Elements per shard: whole chunks, at least one.
    shard: u64,
}

/// An empty sharded 1-D array with shards of `shard` elements.
fn create_growable_array(
    store: &Store,
    path: &str,
    data_type: ZDataType,
    fill: FillValue,
    shard: u64,
) -> Result<ZArray> {
    create_array(
        store,
        path,
        data_type,
        fill,
        vec![0],
        vec![shard],
        Some(vec![SUBCHUNK_ELEMS]),
        array_enc(),
    )
}

impl Growable {
    /// `shard_bytes` is the uncompressed size of a shard, rounded down to
    /// whole chunks.
    fn create(
        store: &Store,
        path: &str,
        data_type: ZDataType,
        fill: FillValue,
        shard_bytes: u64,
    ) -> Result<Self> {
        let elem_size = data_type.fixed_size().unwrap_or(1);
        let shard = (shard_bytes / elem_size as u64 / SUBCHUNK_ELEMS).max(1) * SUBCHUNK_ELEMS;
        let arr = create_growable_array(store, path, data_type, fill, shard)?;
        Ok(Self {
            arr,
            len: 0,
            buf: Vec::new(),
            elem_size,
            shard,
        })
    }

    fn append<T: Element + bytemuck::Pod>(&mut self, v: &[T]) -> Result<()> {
        debug_assert_eq!(std::mem::size_of::<T>(), self.elem_size);
        if cfg!(target_endian = "little") {
            self.buf.extend_from_slice(bytemuck::cast_slice(v));
        } else {
            for x in v {
                self.buf.extend(bytemuck::bytes_of(x).iter().rev().copied());
            }
        }
        while self.buf.len() >= self.shard as usize * self.elem_size {
            self.store_shard(self.shard, self.shard)?;
        }
        Ok(())
    }

    /// Store the first `shard` elements of the buffer as the next shard; `n`
    /// of them are the array's, the rest padding.
    ///
    /// zarrs borrows the buffer, which is kept: macOS caches freed blocks of
    /// this size, so a new one per shard grows the footprint by gigabytes.
    fn store_shard(&mut self, shard: u64, n: u64) -> Result<()> {
        let path = self.arr.path().as_str().to_string();
        let index = self.len / self.shard;
        let nbytes = shard as usize * self.elem_size;
        self.len += n;
        self.arr
            .set_shape(vec![self.len])
            .map_err(|e| zerr(&path, e))?;
        let bytes = zarrs::array::ArrayBytes::new_flen(&self.buf[..nbytes]);
        self.arr
            .store_chunk(&[index], bytes)
            .map_err(|e| zerr(&path, e))?;
        self.buf.drain(..nbytes);
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        let n = (self.buf.len() / self.elem_size) as u64;
        let mut shard = self.shard;
        if self.len == 0 {
            // Everything fits one shard: no larger than the data needs.
            shard = n.div_ceil(SUBCHUNK_ELEMS).max(1) * SUBCHUNK_ELEMS;
            self.arr = create_growable_array(
                &self.arr.storage(),
                self.arr.path().as_str(),
                self.arr.data_type().clone(),
                self.arr.fill_value().clone(),
                shard,
            )?;
        }
        if n > 0 {
            // Pad with the fill value (0): chunks of only padding aren't stored.
            self.buf.resize(shard as usize * self.elem_size, 0);
            self.store_shard(shard, n)?;
        }
        self.arr
            .store_metadata()
            .map_err(|e| zerr(self.arr.path().as_str(), e))
    }
}

/// One CSR group being streamed.
struct CsrState {
    path: String,
    /// Created at begin when the value type is fixed (X), else at the first
    /// chunk, in that chunk's type (layers, obsp: as the h5ad writer).
    data: Option<Growable>,
    indices: Growable,
    dtype: Option<DataType>,
    indptr: Vec<u64>,
    shard_bytes: u64,
}

fn create_data(store: &Store, path: &str, dtype: DataType, shard_bytes: u64) -> Result<Growable> {
    let path = format!("{path}/data");
    let (data_type, fill) = match dtype {
        DataType::F32 => (zdt::float32(), FillValue::from(0f32)),
        DataType::F64 => (zdt::float64(), FillValue::from(0f64)),
        DataType::I32 => (zdt::int32(), FillValue::from(0i32)),
        DataType::U32 => (zdt::uint32(), FillValue::from(0u32)),
    };
    Growable::create(store, &path, data_type, fill, shard_bytes)
}

impl CsrState {
    fn begin(
        store: &Store,
        path: &str,
        shape: (usize, usize),
        dtype: Option<DataType>,
        shard_bytes: u64,
    ) -> Result<Self> {
        let mut attrs = encoding("csr_matrix", "0.1.0");
        attrs.insert("shape".into(), json!([shape.0, shape.1]));
        create_group(store, path, attrs)?;
        let data = dtype
            .map(|d| create_data(store, path, d, shard_bytes))
            .transpose()?;
        let indices = Growable::create(
            store,
            &format!("{path}/indices"),
            zdt::int32(),
            FillValue::from(0i32),
            shard_bytes,
        )?;
        Ok(Self {
            path: path.to_string(),
            data,
            indices,
            dtype,
            indptr: vec![0],
            shard_bytes,
        })
    }

    fn append(&mut self, store: &Store, chunk: &MatrixChunk) -> Result<()> {
        let csr: &SparseMatrixCSR = &chunk.data;
        let dtype = *self.dtype.get_or_insert(csr.data.dtype());
        let data = match &mut self.data {
            Some(d) => d,
            None => self
                .data
                .insert(create_data(store, &self.path, dtype, self.shard_bytes)?),
        };
        if !csr.indices.is_empty() {
            match (&csr.data, dtype) {
                (TypedVec::F32(v), DataType::F32) => data.append(v)?,
                (TypedVec::F64(v), DataType::F64) => data.append(v)?,
                (TypedVec::I32(v), DataType::I32) => data.append(v)?,
                (TypedVec::U32(v), DataType::U32) => data.append(v)?,
                (v, DataType::F32) => data.append(&cast(v, |x| x as f32))?,
                (v, DataType::F64) => data.append(&cast(v, |x| x))?,
                (v, DataType::I32) => data.append(&cast(v, |x| x as i32))?,
                (v, DataType::U32) => data.append(&cast(v, |x| x as u32))?,
            }
            let idx: Vec<i32> = csr.indices.iter().map(|&i| i as i32).collect();
            self.indices.append(&idx)?;
        }
        let base = *self.indptr.last().unwrap();
        self.indptr
            .extend(csr.indptr[1..=chunk.nrows].iter().map(|&p| base + p));
        Ok(())
    }

    fn end(self, store: &Store) -> Result<u64> {
        // No chunks: an empty matrix still needs its data array.
        let data = match self.data {
            Some(d) => d,
            None => create_data(store, &self.path, DataType::F32, self.shard_bytes)?,
        };
        data.finish()?;
        self.indices.finish()?;
        write_indptr(store, &format!("{}/indptr", self.path), &self.indptr)?;
        Ok(*self.indptr.last().unwrap())
    }
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

/// Streaming writer for AnnData Zarr v3 stores. See the module docs.
pub struct ZarrAdWriter {
    store: Store,
    n_obs: usize,
    n_vars: usize,
    x: Option<CsrState>,
    sparse: Option<CsrState>,
    shard_bytes: u64,
}

impl ZarrAdWriter {
    /// Create the store at `path` (a directory, created if absent) with the
    /// matrix going to `X`.
    pub fn create<P: AsRef<Path>>(
        path: P,
        n_obs: usize,
        n_vars: usize,
        dtype: DataType,
    ) -> Result<Self> {
        Self::create_at(path, n_obs, n_vars, dtype, "X")
    }

    /// As [`create`](Self::create), with the matrix going to `x_path`: `"X"`
    /// or `"layers/<name>"`.
    pub fn create_at<P: AsRef<Path>>(
        path: P,
        n_obs: usize,
        n_vars: usize,
        dtype: DataType,
        x_path: &str,
    ) -> Result<Self> {
        Self::create_with_shard_size(path, n_obs, n_vars, dtype, x_path, DEFAULT_SHARD_BYTES)
    }

    /// As [`create_at`](Self::create_at), with shards of `shard_bytes`
    /// uncompressed bytes for the values and for the column indices of X,
    /// layers, obsp and raw, rounded down to whole chunks (at least one). The
    /// writer holds one shard of each in memory: smaller shards lower peak
    /// memory and write more files.
    pub fn create_with_shard_size<P: AsRef<Path>>(
        path: P,
        n_obs: usize,
        n_vars: usize,
        dtype: DataType,
        x_path: &str,
        shard_bytes: u64,
    ) -> Result<Self> {
        let root = path.as_ref();
        std::fs::create_dir_all(root)?;
        let store: Store =
            Arc::new(FilesystemStore::new(root).map_err(|e| zerr(&root.display().to_string(), e))?);
        create_group(&store, "", encoding("anndata", "0.1.0"))?;
        if let Some(name) = x_path.strip_prefix("layers/") {
            if name.is_empty() {
                return Err(ScxError::InvalidFormat("empty layer name".into()));
            }
            create_group(&store, "layers", encoding("dict", "0.1.0"))?;
        } else if x_path != "X" {
            return Err(ScxError::InvalidFormat(format!(
                "x_path must be \"X\" or \"layers/<name>\", got {x_path:?}"
            )));
        }
        let x = CsrState::begin(&store, x_path, (n_obs, n_vars), Some(dtype), shard_bytes)?;
        Ok(Self {
            store,
            n_obs,
            n_vars,
            x: Some(x),
            sparse: None,
            shard_bytes,
        })
    }

    /// The dict group `name` (layers, obsp, ...), created if absent.
    fn dict_group(&self, name: &str) -> Result<()> {
        if zarrs::group::Group::open(self.store.clone(), &zpath(name)).is_ok() {
            return Ok(());
        }
        create_group(&self.store, name, encoding("dict", "0.1.0"))
    }
}

#[async_trait]
impl DatasetWriter for ZarrAdWriter {
    async fn write_obs(&mut self, obs: &ObsTable) -> Result<()> {
        write_dataframe(&self.store, "obs", &obs.index, &obs.columns)
    }

    async fn write_var(&mut self, var: &VarTable) -> Result<()> {
        write_dataframe(&self.store, "var", &var.index, &var.columns)
    }

    async fn write_obsm(&mut self, obsm: &Embeddings) -> Result<()> {
        write_dense_dict(&self.store, "obsm", &obsm.map)
    }

    async fn write_varm(&mut self, varm: &Varm) -> Result<()> {
        write_dense_dict(&self.store, "varm", &varm.map)
    }

    async fn write_uns(&mut self, uns: &UnsTable) -> Result<()> {
        create_group(&self.store, "uns", encoding("dict", "0.1.0"))?;
        if let Some(obj) = uns.raw.as_object() {
            for (k, v) in obj {
                write_json(&self.store, &format!("uns/{k}"), v)?;
            }
        }
        for (path, a) in &uns.arrays {
            let mut dir = String::from("uns");
            let dirs = path.rsplit_once('/').map_or("", |(d, _)| d);
            for part in dirs.split('/').filter(|p| !p.is_empty()) {
                dir = format!("{dir}/{part}");
                if !super::is_group(&self.store, &dir) {
                    create_group(&self.store, &dir, encoding("dict", "0.1.0"))?;
                }
            }
            write_typed(&self.store, &format!("uns/{path}"), a)?;
        }
        Ok(())
    }

    async fn begin_sparse(
        &mut self,
        group_prefix: &str,
        name: &str,
        meta: &SparseMatrixMeta,
    ) -> Result<()> {
        self.dict_group(group_prefix)?;
        // The value type is the first chunk's, as in the h5ad writer: a float
        // layer next to an int X stays float.
        let path = format!("{group_prefix}/{name}");
        self.sparse = Some(CsrState::begin(
            &self.store,
            &path,
            meta.shape,
            None,
            self.shard_bytes,
        )?);
        Ok(())
    }

    async fn begin_raw(&mut self, meta: &SparseMatrixMeta, var: &VarTable) -> Result<bool> {
        create_group(&self.store, "raw", encoding("raw", "0.1.0"))?;
        write_dataframe(&self.store, "raw/var", &var.index, &var.columns)?;
        self.begin_sparse("raw", "X", meta).await?;
        Ok(true)
    }

    async fn write_sparse_chunk(&mut self, chunk: &MatrixChunk) -> Result<()> {
        let state = self.sparse.as_mut().ok_or_else(|| {
            ScxError::InvalidFormat("write_sparse_chunk called without begin_sparse".into())
        })?;
        state.append(&self.store, chunk)
    }

    async fn end_sparse(&mut self) -> Result<()> {
        let state = self.sparse.take().ok_or_else(|| {
            ScxError::InvalidFormat("end_sparse called without begin_sparse".into())
        })?;
        state.end(&self.store).map(|_| ())
    }

    async fn write_x_chunk(&mut self, chunk: &MatrixChunk) -> Result<()> {
        let x = self
            .x
            .as_mut()
            .ok_or_else(|| ScxError::InvalidFormat("write_x_chunk after finalize".into()))?;
        x.append(&self.store, chunk)
    }

    async fn finalize(&mut self) -> Result<()> {
        let x = self
            .x
            .take()
            .ok_or_else(|| ScxError::InvalidFormat("finalize called twice".into()))?;
        if x.indptr.len() != self.n_obs + 1 {
            return Err(ScxError::InvalidFormat(format!(
                "X has {} rows, expected {}",
                x.indptr.len() - 1,
                self.n_obs
            )));
        }
        let nnz = x.end(&self.store)?;
        consolidate_metadata(&self.store)?;
        tracing::info!(
            n_obs = self.n_obs,
            n_vars = self.n_vars,
            nnz,
            "zarr finalized"
        );
        Ok(())
    }
}
