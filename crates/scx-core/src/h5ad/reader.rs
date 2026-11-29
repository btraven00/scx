use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use async_trait::async_trait;
use hdf5::types::{FloatSize, IntSize, TypeDescriptor};
use hdf5::{File, Group};
use ndarray::s;

use super::legacy;
use crate::h5::{
    read_csr_rows, read_u32_range, read_u64, read_u64_range, read_values, value_dtype, CsrReader,
};
use crate::h5_str::{read_str_array_attr, read_str_attr, read_strings};
use crate::sparse::{csc_row_ptr, csc_to_csr, csr_rows, csr_to_dense};
use crate::stream::{
    error_stream, load_indptr, normalize_ranges, read_block, row_chunks, row_range_chunks,
    stream_indptr, ChunkStream, GENE_MAJOR_X,
};
use crate::{
    dtype::DataType,
    error::{Result, ScxError},
    ir::{
        bool_level, float_level, Column, ColumnData, DenseMatrix, Embeddings, LevelType,
        MatrixChunk, ObsTable, SparseMatrixCSR, SparseMatrixMeta, UnsTable, VarTable, Varm,
    },
    sparse::dense_to_csr,
    stream::DatasetReader,
};

/// Streaming reader for the AnnData `.h5ad` format.
///
/// Spec: <https://anndata.readthedocs.io/en/latest/fileformat-prose.html>
///
/// Supports sparse (CSR) and dense X storage, which stream by cell, and
/// gene-major (CSC) X, which streams only by gene
/// ([`x_stream_cols`](DatasetReader::x_stream_cols)).
pub struct H5AdReader {
    path: PathBuf,
    n_obs: usize,
    n_vars: usize,
    /// CSR row pointer array (n_obs + 1 entries), read on first need: a
    /// row-range stream reads just its rows' part. None when X is dense or CSC.
    indptr: Option<OnceLock<Vec<u64>>>,
    /// CSC column pointer array (n_vars + 1 entries) when X is gene-major.
    col_ptr: Option<Vec<u64>>,
    chunk_size: usize,
    dtype: DataType,
    /// Base HDF5 path the matrix is read from: `"X"`, or `"layers/<name>"` when
    /// X is absent (or a layer was requested explicitly), or `""` when there is
    /// neither (X reads as all zero).
    x_path: String,
    /// HDF5 group holding the AnnData: `"/"` for `.h5ad`, `"mod/<name>"`
    /// for one modality of a MuData `.h5mu`.
    root: String,
}

impl H5AdReader {
    /// Open with the default matrix source: `/X`, falling back to a layer when
    /// `/X` is absent (common for files written with `adata.X = None`).
    pub fn open<P: AsRef<Path>>(path: P, chunk_size: usize) -> Result<Self> {
        Self::open_layer(path, chunk_size, None)
    }

    /// Open reading the matrix from `layers/<layer>` instead of `/X`. Passing
    /// `None` uses `/X`, auto-falling-back to a layer when `/X` is missing.
    pub fn open_layer<P: AsRef<Path>>(
        path: P,
        chunk_size: usize,
        layer: Option<&str>,
    ) -> Result<Self> {
        Self::open_at(path.as_ref(), chunk_size, layer, "/")
    }

    /// Open one modality of a MuData `.h5mu`: the AnnData at `/mod/<name>`.
    /// `modality` picks it (see [`crate::h5mu::resolve_modality`]); `layer`
    /// is as for [`open_layer`](Self::open_layer).
    pub fn open_modality<P: AsRef<Path>>(
        path: P,
        chunk_size: usize,
        modality: Option<&str>,
        layer: Option<&str>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let name = crate::h5mu::resolve_modality(&open_group(path, "/")?, modality)?;
        Self::open_at(path, chunk_size, layer, &format!("mod/{name}"))
    }

    fn open_at(path: &Path, chunk_size: usize, layer: Option<&str>, root: &str) -> Result<Self> {
        let path = path.to_path_buf();
        let file = open_group(&path, root)?;

        // Optional root encoding check — tolerate files without it
        if let Ok(enc) = read_str_attr(&file, "encoding-type") {
            if !enc.is_empty() && enc != "anndata" {
                return Err(ScxError::InvalidFormat(format!(
                    "not AnnData: /{} encoding-type = '{enc}'",
                    root.trim_start_matches('/')
                )));
            }
        }

        let base = resolve_matrix_path(&file, layer)?;

        // The matrix can be stored as a dense 2-D dataset or a sparse CSR group.
        let is_dense = file.dataset(&base).is_ok() && file.group(&base).is_err();

        let mut col_ptr = None;
        let (n_obs, n_vars, indptr, dtype) = if base.is_empty() {
            let n_obs = ad_read_df_index(&file, "obs")?.len();
            let n_vars = ad_read_df_index(&file, "var")?.len();
            let zeros = OnceLock::from(vec![0; n_obs + 1]);
            (n_obs, n_vars, Some(zeros), DataType::F32)
        } else if is_dense {
            let ds = file.dataset(&base)?;
            let sh = ds.shape();
            if sh.len() != 2 {
                return Err(ScxError::InvalidFormat(format!("dense {base} must be 2-D")));
            }
            (sh[0], sh[1], None, value_dtype(&ds)?)
        } else {
            let grp = file.group(&base)?;
            let dtype = value_dtype(&file.dataset(&format!("{base}/data"))?)?;
            if is_csc(&grp) {
                // Gene-major: streams by gene only, so the column pointer is
                // kept apart from the (absent) row pointer.
                let shape = read_shape(&grp)?;
                let ptr = read_u64(&file.dataset(&format!("{base}/indptr"))?)?;
                if ptr.len() != shape.1 + 1 {
                    return Err(ScxError::InvalidFormat(format!(
                        "{base}/indptr has {} entries, expected n_vars + 1 = {}",
                        ptr.len(),
                        shape.1 + 1
                    )));
                }
                col_ptr = Some(ptr);
                (shape.0, shape.1, None, dtype)
            } else {
                let shape = read_shape(&grp)?;
                let len = file.dataset(&format!("{base}/indptr"))?.size();
                if len != shape.0 + 1 {
                    return Err(ScxError::InvalidFormat(format!(
                        "{base}/indptr has {len} entries, expected n_rows + 1 = {}",
                        shape.0 + 1
                    )));
                }
                (shape.0, shape.1, Some(OnceLock::new()), dtype)
            }
        };

        Ok(Self {
            path,
            n_obs,
            n_vars,
            indptr,
            col_ptr,
            chunk_size,
            dtype,
            x_path: base,
            root: root.to_string(),
        })
    }

    /// The HDF5 path the matrix is read from — `"X"` or `"layers/<name>"`,
    /// or `""` when the file stores no matrix (X reads as all zero).
    pub fn x_source(&self) -> &str {
        &self.x_path
    }

    /// The group the AnnData is read from: `"/"`, or `"mod/<name>"` in an
    /// `.h5mu`.
    pub fn root(&self) -> &str {
        &self.root
    }

    fn group(&self) -> Result<Group> {
        open_group(&self.path, &self.root)
    }

    /// The whole CSR row pointer, read on the first call; empty when X is
    /// dense or CSC.
    fn full_indptr(&self) -> Result<&[u64]> {
        match &self.indptr {
            Some(cell) => load_indptr(cell, || self.read_indptr()),
            None => Ok(&[]),
        }
    }

    fn read_indptr(&self) -> Result<Vec<u64>> {
        read_u64(&self.group()?.dataset(&format!("{}/indptr", self.x_path))?)
    }
}

/// Decide which HDF5 path holds the count matrix.
///
/// - `Some(name)` → `layers/<name>` (errors if that layer is absent).
/// - `None` with `/X` present → `"X"`.
/// - `None` with `/X` absent → fall back to a layer: the sole layer if there's
///   exactly one, else one named `counts`/`X`, else an error listing choices.
/// - `None` with neither → `""`: X is an all-zero n_obs x n_vars matrix.
fn resolve_matrix_path(file: &Group, layer: Option<&str>) -> Result<String> {
    if let Some(name) = layer {
        let p = format!("layers/{name}");
        if file.group(&p).is_err() && file.dataset(&p).is_err() {
            return Err(ScxError::InvalidFormat(format!(
                "layer '{name}' not found (no /layers/{name})"
            )));
        }
        return Ok(p);
    }

    if file.dataset("X").is_ok() || file.group("X").is_ok() {
        return Ok("X".to_string());
    }

    // X absent — try to promote a layer.
    let names = file
        .group("layers")
        .and_then(|g| g.member_names())
        .unwrap_or_default();
    match names.as_slice() {
        // No matrix at all (anndata writes no /X for `X=None`): X is all zero.
        [] => Ok(String::new()),
        [only] => Ok(format!("layers/{only}")),
        many => {
            let pick = many.iter().find(|n| *n == "counts" || *n == "X");
            match pick {
                Some(n) => Ok(format!("layers/{n}")),
                None => Err(ScxError::InvalidFormat(format!(
                    "missing /X; multiple layers present ({}). Pick one with --layer <name>",
                    many.join(", ")
                ))),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Reader helpers
// ---------------------------------------------------------------------------

/// The group `root` of the file at `path`.
fn open_group(path: &Path, root: &str) -> Result<Group> {
    Ok(File::open(path)?.group(root)?)
}

/// The reader's root group in `slot`, opened on first use: a stream opens
/// its file once, not once per block.
fn open_once<'f>(slot: &'f mut Option<Group>, reader: &H5AdReader) -> Result<&'f Group> {
    if slot.is_none() {
        *slot = Some(reader.group()?);
    }
    Ok(slot.as_ref().expect("opened above"))
}

/// Rows `rows` of the `n_cols`-column matrix at `matrix` in `file`: a CSR
/// group, or a dense 2-D dataset when `indptr` is empty (dense rows become
/// CSR, dropping zeros).
fn read_rows(
    file: &Group,
    matrix: &str,
    indptr: &[u64],
    rows: Range<usize>,
    n_cols: usize,
) -> Result<MatrixChunk> {
    if !indptr.is_empty() {
        let dtype = value_dtype(&file.dataset(&format!("{matrix}/data"))?)?;
        return read_csr_rows(file, matrix, indptr, rows, n_cols, dtype);
    }
    let ds = file.dataset(matrix)?;
    let dtype = value_dtype(&ds)?;
    let values: Vec<f64> = ds
        .read_slice::<f64, _, ndarray::Ix2>(s![rows.clone(), ..])?
        .iter()
        .copied()
        .collect();
    Ok(MatrixChunk {
        row_offset: rows.start,
        nrows: rows.len(),
        data: dense_to_csr(&values, n_cols, dtype),
    })
}

/// The `[rows, cols]` `shape` attribute of a sparse matrix group.
pub(super) fn read_shape(grp: &Group) -> Result<(usize, usize)> {
    let bad = |what: String| ScxError::InvalidFormat(format!("{}/shape {what}", grp.name()));
    // anndata < 0.7 (h5sparse) named it `h5sparse_shape`.
    let attr = grp
        .attr("shape")
        .or_else(|_| grp.attr("h5sparse_shape"))
        .map_err(|_| bad("attribute missing".into()))?;
    let shape = attr.read_raw::<i64>()?;
    let [rows, cols] = shape[..] else {
        return Err(bad(format!("has {} entries, expected 2", shape.len())));
    };
    let dim = |d: i64| usize::try_from(d).map_err(|_| bad(format!("has negative entry {d}")));
    Ok((dim(rows)?, dim(cols)?))
}

/// Read a dataframe group at `group_path` (e.g. "obs" or "var").
/// Returns (index, columns).
fn ad_read_dataframe(file: &Group, group_path: &str) -> Result<(Vec<String>, Vec<Column>)> {
    if legacy::compound(file, group_path).is_some() {
        return legacy::read_dataframe(file, group_path);
    }
    let grp = file.group(group_path)?;
    let index = ad_read_df_index(file, group_path)?;

    let col_names = if grp.attr("column-order").is_ok() {
        read_str_array_attr(&grp, "column-order")?
    } else {
        Vec::new()
    };

    let mut columns = Vec::new();
    for col_name in col_names {
        let col_path = format!("{group_path}/{col_name}");
        // Groups are categorical; datasets are array/string-array
        let is_group = file.group(&col_path).is_ok() && file.dataset(&col_path).is_err();

        // anndata < 0.8 stored a categorical as an int code dataset plus
        // `<group>/__categories/<col>`; anndata still reads that layout.
        let legacy_cats = format!("{group_path}/__categories/{col_name}");

        let read = if !is_group && file.dataset(&legacy_cats).is_ok() {
            ad_read_categorical_at(file, &col_path, &legacy_cats)
        } else if is_group {
            // Distinguish categorical (codes+categories) from nullable (values+mask)
            if file.dataset(&format!("{col_path}/codes")).is_ok() {
                ad_read_categorical(file, &col_path)
            } else if file.dataset(&format!("{col_path}/values")).is_ok() {
                ad_read_nullable(file, &col_path)
            } else {
                Err(ScxError::InvalidFormat(format!(
                    "unknown group encoding at '{col_path}'"
                )))
            }
        } else {
            ad_read_column(file, &col_path).map(|cd| (cd, Vec::new()))
        };
        let (data, missing) = read?;
        columns.push(Column::with_missing(col_name, data, missing));
    }

    Ok((index, columns))
}

/// Read the index of the dataframe group at `group_path`, named by its
/// `_index` attribute (default "index").
fn ad_read_df_index(file: &Group, group_path: &str) -> Result<Vec<String>> {
    if legacy::compound(file, group_path).is_some() {
        return legacy::read_dataframe(file, group_path).map(|(index, _)| index);
    }
    let grp = file.group(group_path)?;
    let index_name = read_str_attr(&grp, "_index").unwrap_or_else(|_| "index".into());
    ad_read_index(file, &format!("{group_path}/{index_name}"))
}

/// Read a dataframe index.
///
/// Historically a plain `string-array` dataset. anndata 0.13 began writing
/// string columns — the index included — as `nullable-string-array`, a *group*
/// of `values` + `mask`, so opening the path as a dataset fails outright with
/// "not a dataset" on any file a current anndata wrote.
///
/// The mask is deliberately ignored: an index has no meaningful missing value,
/// and a masked entry is an empty label either way.
pub(super) fn ad_read_index(file: &Group, path: &str) -> Result<Vec<String>> {
    if file.dataset(path).is_ok() {
        return read_strings(file, path);
    }
    let values = format!("{path}/values");
    if file.dataset(&values).is_ok() {
        return read_strings(file, &values);
    }
    if file.dataset(&format!("{path}/codes")).is_ok() {
        let (data, missing) = ad_read_categorical(file, path)?;
        return data.categorical_index(&missing, path);
    }
    Err(ScxError::InvalidFormat(format!(
        "index at '{path}' is neither a string dataset nor a nullable-string-array or categorical group"
    )))
}

/// Read a single array or string-array dataset as ColumnData.
fn ad_read_column(file: &Group, path: &str) -> Result<ColumnData> {
    let ds = file.dataset(path)?;
    // Prefer encoding-type attr; fall back to HDF5 dtype inspection
    let enc = read_str_attr(&ds, "encoding-type").unwrap_or_default();

    if enc == "string-array" {
        return Ok(ColumnData::String(read_strings(file, path)?));
    }

    match ds.dtype()?.to_descriptor()? {
        TypeDescriptor::Float(FloatSize::U4) => {
            let v: Vec<f32> = ds.read_1d::<f32>()?.to_vec();
            Ok(ColumnData::Float(v.into_iter().map(|x| x as f64).collect()))
        }
        TypeDescriptor::Float(_) => Ok(ColumnData::Float(ds.read_1d::<f64>()?.to_vec())),
        // Native HDF5 boolean type (anndata >= 0.10 uses this for bool columns)
        TypeDescriptor::Boolean => Ok(ColumnData::Bool(ds.read_1d::<bool>()?.to_vec())),
        // A 1-byte int is an int: h5py writes numpy bool as the Boolean enum
        // above, and a uint8 0/1 column read as bool changed its type.
        TypeDescriptor::Integer(_) | TypeDescriptor::Unsigned(_) => read_int_column(&ds),
        TypeDescriptor::VarLenUnicode | TypeDescriptor::VarLenAscii => {
            Ok(ColumnData::String(read_strings(file, path)?))
        }
        other => Err(ScxError::InvalidFormat(format!(
            "unsupported column dtype {:?} at '{path}'",
            other
        ))),
    }
}

/// An integer dataset as `Int64` when its type is 64-bit (or unsigned
/// 32-bit) and `Int` otherwise, so values beyond i32 are never clamped.
fn read_int_column(ds: &hdf5::Dataset) -> Result<ColumnData> {
    Ok(match ds.dtype()?.to_descriptor()? {
        TypeDescriptor::Integer(IntSize::U8)
        | TypeDescriptor::Unsigned(IntSize::U4)
        | TypeDescriptor::Unsigned(IntSize::U8) => ColumnData::Int64(ds.read_1d::<i64>()?.to_vec()),
        _ => ColumnData::Int(ds.read_1d::<i32>()?.to_vec()),
    })
}

/// Read a categorical group: codes (i8 or i16) + categories (string-array),
/// and the group's `ordered` attribute. Code -1 is NA: it becomes code 0 with
/// `missing[i] == true`.
pub(super) fn ad_read_categorical(file: &Group, grp_path: &str) -> Result<(ColumnData, Vec<bool>)> {
    let (mut data, missing) = ad_read_categorical_at(
        file,
        &format!("{grp_path}/codes"),
        &format!("{grp_path}/categories"),
    )?;
    if let ColumnData::Categorical { ordered, .. } = &mut data {
        *ordered = read_ordered_attr(&file.group(grp_path)?);
    }
    Ok((data, missing))
}

/// The categorical `ordered` attribute: h5py writes a numpy bool (an HDF5
/// enum), scx used to write a u8. Absent means unordered.
fn read_ordered_attr(grp: &Group) -> bool {
    let Ok(a) = grp.attr("ordered") else {
        return false;
    };
    a.read_scalar::<bool>()
        .or_else(|_| a.read_scalar::<u8>().map(|x| x != 0))
        .unwrap_or(false)
}

/// [`ad_read_categorical`] with the codes and categories datasets named
/// separately, for the legacy `__categories` layout.
fn ad_read_categorical_at(
    file: &Group,
    codes_path: &str,
    categories_path: &str,
) -> Result<(ColumnData, Vec<bool>)> {
    let codes_ds = file.dataset(codes_path)?;
    let raw: Vec<i64> = match codes_ds.dtype()?.to_descriptor()? {
        TypeDescriptor::Integer(IntSize::U1) => codes_ds
            .read_1d::<i8>()?
            .iter()
            .map(|&x| x as i64)
            .collect(),
        TypeDescriptor::Integer(IntSize::U2) => codes_ds
            .read_1d::<i16>()?
            .iter()
            .map(|&x| x as i64)
            .collect(),
        TypeDescriptor::Integer(_) => codes_ds.read_1d::<i64>()?.to_vec(),
        other => {
            return Err(ScxError::InvalidFormat(format!(
                "unexpected categorical codes dtype {other:?}"
            )))
        }
    };
    let (levels, level_type) = ad_read_levels(file, categories_path)?;
    let missing: Vec<bool> = raw.iter().map(|&c| c < 0).collect();
    let codes = raw.iter().map(|&c| c.max(0) as u32).collect();
    Ok((
        ColumnData::Categorical {
            codes,
            levels,
            ordered: false,
            level_type,
        },
        missing,
    ))
}

/// Read a categorical `categories` dataset as level labels and their type.
/// AnnData usually stores strings, but pandas categoricals with integer, float
/// or bool levels (e.g. CELLxGENE's `feature_length`) are equally valid. The
/// labels are spelled as pandas prints them; the type lets the h5ad and Zarr
/// writers store the levels back as numbers.
fn ad_read_levels(file: &Group, path: &str) -> Result<(Vec<String>, LevelType)> {
    let ds = file.dataset(path)?;
    fn ints<T: ToString>(v: impl IntoIterator<Item = T>) -> (Vec<String>, LevelType) {
        (
            v.into_iter().map(|x| x.to_string()).collect(),
            LevelType::Int,
        )
    }
    Ok(match ds.dtype()?.to_descriptor()? {
        TypeDescriptor::VarLenUnicode | TypeDescriptor::VarLenAscii => {
            (read_strings(file, path)?, LevelType::Str)
        }
        TypeDescriptor::Integer(IntSize::U1) => ints(ds.read_1d::<i8>()?),
        TypeDescriptor::Integer(IntSize::U2) => ints(ds.read_1d::<i16>()?),
        TypeDescriptor::Integer(IntSize::U8) => ints(ds.read_1d::<i64>()?),
        TypeDescriptor::Integer(_) => ints(ds.read_1d::<i32>()?),
        TypeDescriptor::Unsigned(IntSize::U1) => ints(ds.read_1d::<u8>()?),
        TypeDescriptor::Unsigned(IntSize::U2) => ints(ds.read_1d::<u16>()?),
        // A u64 level past i64::MAX can't be written back as int64: the
        // writer then falls back to strings.
        TypeDescriptor::Unsigned(IntSize::U8) => ints(ds.read_1d::<u64>()?),
        TypeDescriptor::Unsigned(_) => ints(ds.read_1d::<u32>()?),
        TypeDescriptor::Float(FloatSize::U4) => (
            ds.read_1d::<f32>()?
                .iter()
                .map(|&v| float_level(v))
                .collect(),
            LevelType::Float,
        ),
        TypeDescriptor::Float(_) => (
            ds.read_1d::<f64>()?
                .iter()
                .map(|&v| float_level(v))
                .collect(),
            LevelType::Float,
        ),
        TypeDescriptor::Boolean => (
            ds.read_1d::<bool>()?
                .iter()
                .map(|&v| bool_level(v))
                .collect(),
            LevelType::Bool,
        ),
        other => {
            return Err(ScxError::InvalidFormat(format!(
                "unsupported categorical level dtype {other:?} at '{path}'"
            )))
        }
    })
}

/// Read a nullable column group (`values` + `mask`, mask true = NA), as
/// written for pandas' nullable integer, boolean and string dtypes. Returns
/// the values and the per-value missing flags.
fn ad_read_nullable(file: &Group, grp_path: &str) -> Result<(ColumnData, Vec<bool>)> {
    let ds = file.dataset(&format!("{grp_path}/values"))?;
    let missing: Vec<bool> = match file.dataset(&format!("{grp_path}/mask")) {
        Ok(mds) => match mds.dtype()?.to_descriptor()? {
            TypeDescriptor::Boolean => mds.read_1d::<bool>()?.to_vec(),
            TypeDescriptor::Integer(_) | TypeDescriptor::Unsigned(_) => {
                mds.read_1d::<i8>()?.iter().map(|&x| x != 0).collect()
            }
            other => {
                return Err(ScxError::InvalidFormat(format!(
                    "unsupported nullable mask dtype {other:?} at '{grp_path}'"
                )))
            }
        },
        Err(_) => Vec::new(),
    };
    let data = match ds.dtype()?.to_descriptor()? {
        TypeDescriptor::VarLenUnicode
        | TypeDescriptor::VarLenAscii
        | TypeDescriptor::FixedUnicode(_)
        | TypeDescriptor::FixedAscii(_) => ColumnData::String(crate::h5_str::read_str_1d(&ds)?),
        TypeDescriptor::Float(_) => ColumnData::Float(ds.read_1d::<f64>()?.to_vec()),
        TypeDescriptor::Integer(_) | TypeDescriptor::Unsigned(_) => read_int_column(&ds)?,
        TypeDescriptor::Boolean => ColumnData::Bool(ds.read_1d::<bool>()?.to_vec()),
        other => {
            return Err(ScxError::InvalidFormat(format!(
                "unsupported nullable column dtype {other:?} at '{grp_path}'"
            )))
        }
    };
    Ok((data, missing))
}

/// The dense 2-D entries of the dict group `group` (obsm, varm). A sparse
/// entry is read dense (writers have no sparse slot for it); other groups
/// (dataframes) are skipped with a warning. With `n_rows`, an entry stored transposed
/// (k × n_rows, as some writers do) is turned back to n_rows × k.
fn ad_read_dense_dict(
    file: &Group,
    group: &str,
    n_rows: Option<usize>,
) -> Result<HashMap<String, DenseMatrix>> {
    if let Some(map) = legacy::read_dense_dict(file, group)? {
        return Ok(map);
    }
    let Ok(grp) = file.group(group) else {
        return Ok(HashMap::new());
    };
    let mut map = HashMap::new();
    for name in grp.member_names()? {
        let Ok(ds) = grp.dataset(&name) else {
            let path = format!("{group}/{name}");
            let entry = grp.group(&name)?;
            let enc = read_str_attr(&entry, "encoding-type").unwrap_or_default();
            if enc != "csr_matrix" && enc != "csc_matrix" {
                tracing::warn!("skipping {path}: {enc} entries are not supported");
                continue;
            }
            // TODO: costs rows × cols f64; fine for embeddings, not for a wide
            // sparse obsm. Add a sparse embedding slot if one turns up.
            let m = read_sparse_whole(file, &path, read_shape(&entry)?)?;
            let data = csr_to_dense(&m).ok_or_else(|| {
                ScxError::InvalidFormat(format!("{path}: column index out of range"))
            })?;
            tracing::info!("{path}: sparse entry stored dense");
            map.insert(
                name,
                DenseMatrix {
                    shape: m.shape,
                    data,
                },
            );
            continue;
        };
        let arr = ds
            .read::<f64, ndarray::Ix2>()
            .map_err(|e| ScxError::InvalidFormat(format!("{group}['{name}']: {e}")))?;
        let arr = match n_rows {
            Some(n) if arr.shape()[0] != n && arr.shape()[1] == n => arr.t().to_owned(),
            _ => arr,
        };
        if n_rows.is_some_and(|n| arr.shape()[0] != n) {
            tracing::warn!(
                "{group}['{name}'] is {:?} but {group} rows must be {}: anndata will refuse this file",
                arr.shape(),
                n_rows.unwrap()
            );
        }
        let shape = (arr.shape()[0], arr.shape()[1]);
        // Row-major as read: take the buffer instead of copying it.
        let arr = if arr.is_standard_layout() {
            arr
        } else {
            arr.as_standard_layout().into_owned()
        };
        let data = arr.into_raw_vec_and_offset().0;
        map.insert(name, DenseMatrix { shape, data });
    }
    Ok(map)
}

/// The shape and CSR indptr of the sparse matrix group at `group_path`. For a
/// CSC group the indptr is derived from its row ids; [`sparse_chunks`] then
/// reads it transposed.
fn ad_read_sparse_meta(file: &Group, name: &str, group_path: &str) -> Result<SparseMatrixMeta> {
    let grp = file.group(group_path)?;
    let shape = read_shape(&grp)?;
    let indptr = if is_csc(&grp) {
        let ds = file.dataset(&format!("{group_path}/indices"))?;
        let rows = read_u32_range(&ds, 0..ds.size())?;
        if let Some(&r) = rows.iter().find(|&&r| r as usize >= shape.0) {
            return Err(ScxError::InvalidFormat(format!(
                "{group_path}: row index {r} out of range for {} rows",
                shape.0
            )));
        }
        csc_row_ptr(shape.0, &rows)
    } else {
        read_u64(&file.dataset(&format!("{group_path}/indptr"))?)?
    };
    if indptr.len() != shape.0 + 1 {
        return Err(ScxError::InvalidFormat(format!(
            "{group_path}/indptr has {} entries, expected n_rows + 1 = {}",
            indptr.len(),
            shape.0 + 1
        )));
    }
    Ok(SparseMatrixMeta {
        name: name.to_string(),
        shape,
        indptr,
    })
}

/// The whole sparse group at `path` (`shape` rows × cols) as CSR; a CSC group
/// is transposed.
fn read_sparse_whole(file: &Group, path: &str, shape: (usize, usize)) -> Result<SparseMatrixCSR> {
    let csc = is_csc(&file.group(path)?);
    let ds = |n: &str| file.dataset(&format!("{path}/{n}"));
    let ptr = read_u64(&ds("indptr")?)?;
    let (n, what) = if csc {
        (shape.1, "n_cols")
    } else {
        (shape.0, "n_rows")
    };
    if ptr.len() != n + 1 {
        return Err(ScxError::InvalidFormat(format!(
            "{path}/indptr has {} entries, expected {what} + 1 = {}",
            ptr.len(),
            n + 1
        )));
    }
    let nnz = *ptr.last().unwrap();
    if ptr.iter().any(|&p| p > nnz) {
        return Err(ScxError::InvalidFormat(format!(
            "{path}/indptr exceeds nnz {nnz}"
        )));
    }
    let idx = read_u32_range(&ds("indices")?, 0..nnz as usize)?;
    let data_ds = ds("data")?;
    let data = read_values(&data_ds, value_dtype(&data_ds)?, 0..nnz as usize)?;
    if csc {
        if let Some(&r) = idx.iter().find(|&&r| r as usize >= shape.0) {
            return Err(ScxError::InvalidFormat(format!(
                "{path}: row index {r} out of range for {} rows",
                shape.0
            )));
        }
        return Ok(csc_to_csr(shape, &ptr, &idx, &data));
    }
    Ok(SparseMatrixCSR {
        shape,
        indptr: ptr,
        indices: idx,
        data,
    })
}

/// The meta of `parent[name]` (a layer or obsp entry at `path`), dense or
/// sparse. Dense: an empty indptr marks it for read_rows.
fn ad_read_matrix_meta(
    file: &Group,
    parent: &Group,
    name: &str,
    path: &str,
) -> Result<SparseMatrixMeta> {
    let Ok(ds) = parent.dataset(name) else {
        return ad_read_sparse_meta(file, name, path);
    };
    match ds.shape()[..] {
        [rows, cols] => Ok(SparseMatrixMeta {
            name: name.to_string(),
            shape: (rows, cols),
            indptr: Vec::new(),
        }),
        ref other => Err(ScxError::InvalidFormat(format!(
            "dense {path} must be 2-D, has shape {other:?}"
        ))),
    }
}

fn is_csc(grp: &Group) -> bool {
    read_str_attr(grp, "encoding-type").is_ok_and(|enc| enc == "csc_matrix")
        || read_str_attr(grp, "h5sparse_format").is_ok_and(|f| f == "csc")
}

/// Row chunks of the layer or obsp matrix at `matrix`. A CSC matrix is read
/// whole and transposed on the first chunk.
// TODO: a CSC matrix costs its full size in memory while it streams;
// read it column-block by column-block if CSC layers ever come at atlas scale.
fn sparse_chunks<'a>(
    reader: &'a H5AdReader,
    matrix: String,
    meta: &'a SparseMatrixMeta,
    chunk_size: usize,
) -> ChunkStream<'a> {
    let mut csc: Option<SparseMatrixCSR> = None;
    let mut file = None;
    // Opened once for the whole stream, as x_stream does: a reader per block
    // looked every deflate chunk up again in libhdf5's B-tree (a linear scan,
    // under its global lock), which made raw/X ~60% slower than X.
    let mut csr: Option<CsrReader> = None;
    row_chunks(meta.shape.0, chunk_size, move |rows| {
        let file = open_once(&mut file, reader)?;
        if csc.is_none() && !meta.indptr.is_empty() && is_csc(&file.group(&matrix)?) {
            csc = Some(read_sparse_whole(file, &matrix, meta.shape)?);
        }
        if let Some(m) = &csc {
            return Ok(csr_rows(m, rows));
        }
        if meta.indptr.is_empty() {
            return read_rows(file, &matrix, &meta.indptr, rows, meta.shape.1);
        }
        if csr.is_none() {
            let dtype = value_dtype(&file.dataset(&format!("{matrix}/data"))?)?;
            // Every row is streamed, so list all chunk locations up front.
            csr = Some(CsrReader::open(file, &matrix, dtype, true)?);
        }
        csr.as_ref()
            .expect("opened above")
            .rows(&meta.indptr, rows, meta.shape.1)
    })
}

// ---------------------------------------------------------------------------
// DatasetReader impl
// ---------------------------------------------------------------------------

#[async_trait]
impl DatasetReader for H5AdReader {
    fn x_indptr(&self) -> &[u64] {
        // The trait can't return an error; streaming X reports it.
        self.full_indptr().unwrap_or_else(|e| {
            tracing::warn!("{}/indptr: {e}", self.x_path);
            &[]
        })
    }

    fn x_col_ptr(&self) -> &[u64] {
        self.col_ptr.as_deref().unwrap_or(&[])
    }

    fn shape(&self) -> (usize, usize) {
        (self.n_obs, self.n_vars)
    }

    fn dtype(&self) -> DataType {
        self.dtype
    }

    async fn obs(&mut self) -> Result<ObsTable> {
        let file = self.group()?;
        let (index, columns) = ad_read_dataframe(&file, "obs")?;
        Ok(ObsTable { index, columns })
    }

    async fn var(&mut self) -> Result<VarTable> {
        let file = self.group()?;
        let (index, columns) = ad_read_dataframe(&file, "var")?;
        Ok(VarTable { index, columns })
    }

    async fn obsm(&mut self) -> Result<Embeddings> {
        let file = self.group()?;
        let map = ad_read_dense_dict(&file, "obsm", Some(self.n_obs))?;
        Ok(Embeddings { map })
    }

    async fn uns(&mut self) -> Result<UnsTable> {
        let file = self.group()?;
        match file.group("uns") {
            Err(_) => Ok(UnsTable::default()),
            Ok(_) => {
                let UnsTable { mut raw, arrays } = crate::h5_json::read_uns(&file, "uns")?;
                // scx_provenance is stored as a JSON string to preserve keys
                // containing "/" without HDF5 path-separator mangling.
                // Parse it back to an Object so callers get the expected shape.
                if let Some(obj) = raw.as_object_mut() {
                    if let Some(serde_json::Value::String(s)) = obj.get("scx_provenance") {
                        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(s) {
                            obj.insert("scx_provenance".to_string(), parsed);
                        }
                    }
                }
                if legacy::is_legacy(&file) {
                    legacy::trim_uns(&file, &mut raw);
                }
                Ok(UnsTable { raw, arrays })
            }
        }
    }

    async fn layer_metas(&mut self) -> Result<Vec<SparseMatrixMeta>> {
        let file = self.group()?;
        let Ok(grp) = file.group("layers") else {
            return Ok(Vec::new());
        };
        let mut metas = Vec::new();
        for name in grp.member_names()? {
            let grp_path = format!("layers/{name}");
            // The layer already serving as X (no /X, or open_layer) is not
            // also a layer: every consumer would carry the matrix twice.
            if grp_path == self.x_path {
                continue;
            }
            metas.push(ad_read_matrix_meta(&file, &grp, &name, &grp_path)?);
        }
        Ok(metas)
    }

    async fn obsp_metas(&mut self) -> Result<Vec<SparseMatrixMeta>> {
        let file = self.group()?;
        let Ok(grp) = file.group("obsp") else {
            return legacy::obsp_names(&file)
                .into_iter()
                .map(|name| {
                    ad_read_sparse_meta(&file, &name, &format!("{}/{name}", legacy::NEIGHBORS))
                })
                .collect();
        };
        grp.member_names()?
            .into_iter()
            .map(|name| {
                let grp_path = format!("obsp/{name}");
                ad_read_matrix_meta(&file, &grp, &name, &grp_path)
            })
            .collect()
    }

    fn layer_stream<'a>(
        &'a self,
        meta: &'a SparseMatrixMeta,
        chunk_size: usize,
    ) -> ChunkStream<'a> {
        sparse_chunks(self, format!("layers/{}", meta.name), meta, chunk_size)
    }

    fn obsp_stream<'a>(&'a self, meta: &'a SparseMatrixMeta, chunk_size: usize) -> ChunkStream<'a> {
        let modern = self.group().is_ok_and(|f| f.group("obsp").is_ok());
        let group = if modern {
            format!("obsp/{}", meta.name)
        } else {
            format!("{}/{}", legacy::NEIGHBORS, meta.name)
        };
        sparse_chunks(self, group, meta, chunk_size)
    }

    async fn raw_meta(&mut self) -> Result<Option<SparseMatrixMeta>> {
        let file = self.group()?;
        let meta = match file.dataset("raw/X") {
            Ok(ds) => match ds.shape()[..] {
                // Dense: an empty indptr marks it for read_rows.
                [rows, cols] => SparseMatrixMeta {
                    name: "raw".into(),
                    shape: (rows, cols),
                    indptr: Vec::new(),
                },
                ref other => {
                    return Err(ScxError::InvalidFormat(format!(
                        "dense raw/X must be 2-D, has shape {other:?}"
                    )))
                }
            },
            Err(_) if file.group("raw/X").is_ok() => ad_read_sparse_meta(&file, "raw", "raw/X")?,
            Err(_) => return Ok(None),
        };
        // raw is often frozen before gene filtering, so it can hold more genes
        // than X. Then it is not X's counts and has no slot beside X.
        let same_genes = meta.shape == (self.n_obs, self.n_vars)
            && file.group("raw/var").is_ok()
            && ad_read_df_index(&file, "raw/var")? == ad_read_df_index(&file, "var")?;
        if !same_genes {
            tracing::warn!(
                shape = ?meta.shape,
                "raw/X does not have X's cells and genes; it is not used as counts"
            );
            return Ok(None);
        }
        Ok(Some(meta))
    }

    async fn raw_var(&mut self) -> Result<Option<VarTable>> {
        let file = File::open(&self.path)?;
        if file.group("raw/var").is_err() {
            return Ok(None);
        }
        let (index, columns) = ad_read_dataframe(&file, "raw/var")?;
        Ok(Some(VarTable { index, columns }))
    }

    fn raw_stream<'a>(&'a self, meta: &'a SparseMatrixMeta, chunk_size: usize) -> ChunkStream<'a> {
        sparse_chunks(self, "raw/X".to_string(), meta, chunk_size)
    }

    async fn varm(&mut self) -> Result<Varm> {
        let file = self.group()?;
        let map = ad_read_dense_dict(&file, "varm", Some(self.n_vars))?;
        Ok(Varm { map })
    }

    fn x_stream(&mut self) -> ChunkStream<'_> {
        self.x_stream_rows(vec![0..self.n_obs])
    }

    fn reads_row_ranges(&self) -> bool {
        self.col_ptr.is_none()
    }

    fn x_stream_rows(&mut self, ranges: Vec<Range<usize>>) -> ChunkStream<'_> {
        if self.col_ptr.is_some() {
            return error_stream(GENE_MAJOR_X.into());
        }
        let this = &*self;
        if this.x_path.is_empty() {
            return row_range_chunks(this.n_obs, ranges, this.chunk_size, move |rows| {
                Ok(MatrixChunk::zeros(rows, this.n_vars, this.dtype))
            });
        }
        let whole = normalize_ranges(ranges.clone()) == [0..this.n_obs];
        // A whole-matrix stream reads the full row pointer once; a row-range
        // stream reads each block's part of it, unless it is already loaded.
        let full = match &this.indptr {
            Some(cell) => match stream_indptr(cell, whole, || this.read_indptr()) {
                Ok(full) => full,
                Err(e) => return error_stream(e.to_string()),
            },
            None => None,
        };
        // The file and, for CSR, its indptr and indices/data readers, opened
        // on the first block.
        let mut open: Option<(Group, Option<(hdf5::Dataset, CsrReader)>)> = None;
        row_range_chunks(this.n_obs, ranges, this.chunk_size, move |rows| {
            if open.is_none() {
                let file = this.group()?;
                let csr = match this.indptr {
                    Some(_) => Some((
                        file.dataset(&format!("{}/indptr", this.x_path))?,
                        CsrReader::open(&file, &this.x_path, this.dtype, whole)?,
                    )),
                    None => None,
                };
                open = Some((file, csr));
            }
            match open.as_ref().expect("opened above") {
                (_, Some((ip, csr))) => read_block(
                    full,
                    rows,
                    |part| read_u64_range(ip, part),
                    |ip, rows| csr.rows(ip, rows, this.n_vars),
                ),
                (file, None) => read_rows(file, &this.x_path, &[], rows, this.n_vars),
            }
        })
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
        let mut file = None;
        row_range_chunks(this.n_vars, ranges, this.chunk_size, move |cols| {
            let file = open_once(&mut file, this)?;
            read_rows(file, &this.x_path, col_ptr, cols, this.n_obs)
        })
    }
}
