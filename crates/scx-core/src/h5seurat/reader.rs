use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use async_trait::async_trait;
use futures::stream::{self};
use hdf5::types::{IntSize, TypeDescriptor, VarLenUnicode};
use hdf5::File;

use crate::h5::{read_csr_rows, read_u64, read_u64_range, value_dtype, CsrReader};
use crate::h5_str::{read_str_1d, read_str_attr, read_strings};
use crate::sparse::{csc_to_csr, csr_rows};
use crate::stream::ChunkStream;
use crate::stream::{
    error_stream, load_indptr, normalize_ranges, read_block, row_chunks, row_range_chunks,
    stream_indptr,
};
use crate::{
    dtype::DataType,
    error::{Result, ScxError},
    ir::{
        Column, ColumnData, DenseMatrix, Embeddings, MatrixChunk, ObsTable, SparseMatrixCSR,
        SparseMatrixMeta, UnsTable, VarTable, Varm,
    },
    stream::DatasetReader,
};

/// Reader for the SeuratDisk H5Seurat format (Seurat v3/v4).
///
/// Schema layout (assay = "RNA", layer = "counts"):
///   /cell.names                     string (ncells,)
///   /assays/RNA/features            string (ngenes,)
///   /assays/RNA/counts/
///     data                          float64 (nnz,)   — raw count values
///     indices                       int32   (nnz,)   — 0-based row (gene) indices
///     indptr                        int32   (ncells+1,) — column (cell) pointers
///     attr:dims                     int32   [ngenes, ncells]
///   /meta.data/
///     <numeric_col>                 float64 (ncells,)
///     <factor_col>/
///       values                      int32 1-indexed codes (ncells,)
///       levels                      string (nlevels,)
///   /reductions/<name>/
///     cell.embeddings               float64 (n_components, ncells) — stored column-major
///
/// The sparse matrix is CSC (gene-major). We stream it as cell-major CSR chunks.
enum XBackend {
    /// `indptr` is the CSC column pointer of the genes x cells matrix, i.e.
    /// a CSR row pointer over cells (n_obs + 1 entries), read on first need:
    /// a row-range stream reads just its cells' part.
    DgCMatrix {
        indptr: OnceLock<Vec<u64>>,
        dtype: DataType,
    },
    BpCells,
}

pub struct H5SeuratReader {
    path: PathBuf,
    assay: String,
    /// The X matrix group: `assays/{assay}/{layer}` (v3/v4) or
    /// `assays/{assay}/layers/{layer}` (v5), see `candidate_group_paths`.
    x_path: String,
    n_obs: usize,
    n_vars: usize,
    chunk_size: usize,
    x_backend: XBackend,
}

impl H5SeuratReader {
    /// Open an H5Seurat file.
    ///
    /// `assay` defaults to `"RNA"`, `layer` defaults to `"counts"`.
    pub fn open<P: AsRef<Path>>(
        path: P,
        chunk_size: usize,
        assay: Option<&str>,
        layer: Option<&str>,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let assay = assay.unwrap_or("RNA").to_string();
        let layer = layer.unwrap_or("counts").to_string();

        let file = File::open(&path)?;
        // The requested assay may not exist (e.g. multimodal references default
        // to "SCT", not "RNA"); fall back to the file's active/first assay.
        let assay = resolve_assay(&file, &assay)?;
        let dims_path = candidate_group_paths(&assay, &layer)
            .into_iter()
            .find(|p| file.group(p).is_ok())
            .ok_or_else(|| missing_layer_err(&file, &assay, &layer))?;
        let dims_grp = file.group(&dims_path)?;

        // Standard dgCMatrix groups carry a `dims` attribute [ngenes, ncells].
        // BPCells-backed groups instead store a `shape` dataset [nrow, ncol],
        // which for Seurat counts means [ngenes, ncells].
        let (n_vars, n_obs) = if let Ok(dims_attr) = dims_grp.attr("dims") {
            let dims: Vec<i32> = dims_attr.read_1d::<i32>()?.to_vec();
            if dims.len() < 2 {
                return Err(ScxError::InvalidFormat("dims must have 2 elements".into()));
            }
            (dims[0] as usize, dims[1] as usize)
        } else if crate::h5bpcells::probe_bpcells_version(&file, &dims_path).is_some() {
            let shape_ds = file.dataset(&format!("{dims_path}/shape")).map_err(|_| {
                ScxError::InvalidFormat(format!(
                    "missing 'shape' dataset on BPCells group {dims_path}"
                ))
            })?;
            let shape: Vec<u32> = shape_ds.read_1d::<u32>()?.to_vec();
            if shape.len() < 2 {
                return Err(ScxError::InvalidFormat("shape must have 2 elements".into()));
            }
            (shape[0] as usize, shape[1] as usize)
        } else {
            return Err(ScxError::InvalidFormat(format!(
                "missing 'dims' attribute on {dims_path}"
            )));
        };

        let x_backend = if crate::h5bpcells::probe_bpcells_version(&file, &dims_path).is_some() {
            XBackend::BpCells
        } else {
            let len = file.dataset(&format!("{dims_path}/indptr"))?.size();
            if len != n_obs + 1 {
                return Err(ScxError::InvalidFormat(format!(
                    "indptr length {len} != n_obs+1 {}",
                    n_obs + 1
                )));
            }

            let data_ds_path = format!("{dims_path}/data");
            let dtype = value_dtype(&file.dataset(&data_ds_path)?)?;
            XBackend::DgCMatrix {
                indptr: OnceLock::new(),
                dtype,
            }
        };

        Ok(Self {
            path,
            assay,
            x_path: dims_path,
            n_obs,
            n_vars,
            chunk_size,
            x_backend,
        })
    }

    /// The whole dgCMatrix column (cell) pointer.
    fn read_indptr(&self) -> Result<Vec<u64>> {
        read_u64(&File::open(&self.path)?.dataset(&format!("{}/indptr", self.x_path))?)
    }
}

// ---------------------------------------------------------------------------
// Sync helpers
// ---------------------------------------------------------------------------

/// Names of the assays present under `/assays`.
fn list_assays(file: &File) -> Vec<String> {
    file.group("assays")
        .and_then(|g| g.member_names())
        .unwrap_or_default()
}

/// The file's active assay (root `active.assay` attribute), if any. SeuratDisk
/// may store it as variable- or fixed-length ASCII/UTF-8, so try each.
fn active_assay(file: &File) -> Option<String> {
    let attr = file.group("/").ok()?.attr("active.assay").ok()?;
    if let Ok(s) = attr.read_scalar::<VarLenUnicode>() {
        return Some(s.to_string());
    }
    if let Ok(s) = attr.read_scalar::<hdf5::types::VarLenAscii>() {
        return Some(s.to_string());
    }
    if let Ok(s) = attr.read_scalar::<hdf5::types::FixedAscii<64>>() {
        return Some(s.to_string());
    }
    None
}

/// Conventional main-expression assays, preferred over ancillary ones (e.g. the
/// antibody `ADT` assay) when the file has no readable active assay.
const PREFERRED_ASSAYS: &[&str] = &["SCT", "RNA", "originalexp", "spliced"];

/// Resolve which assay to read: the requested one if present, else the file's
/// active assay, else a conventional main assay, else the first. Errors only
/// when there are no assays.
fn resolve_assay(file: &File, requested: &str) -> Result<String> {
    if file.group(&format!("assays/{requested}")).is_ok() {
        return Ok(requested.to_string());
    }
    let available = list_assays(file);
    if available.is_empty() {
        return Err(ScxError::InvalidFormat(
            "no assays found under /assays in this H5Seurat file".into(),
        ));
    }
    let chosen = active_assay(file)
        .filter(|a| available.iter().any(|x| x == a))
        .or_else(|| {
            PREFERRED_ASSAYS
                .iter()
                .find(|p| available.iter().any(|a| a == *p))
                .map(|p| p.to_string())
        })
        .unwrap_or_else(|| available[0].clone());
    tracing::warn!(
        requested = %requested,
        chosen = %chosen,
        available = ?available,
        "assay '{requested}' not found; using assay '{chosen}' — pass --assay to override"
    );
    Ok(chosen)
}

/// A helpful error for a missing layer: name the assay and list what's there.
fn missing_layer_err(file: &File, assay: &str, layer: &str) -> ScxError {
    let layers = list_layer_groups(file, assay)
        .into_iter()
        .map(|(name, _)| name)
        .collect::<Vec<_>>();
    ScxError::InvalidFormat(format!(
        "layer '{layer}' not found in assay '{assay}' (looked for {}); \
         available layers: {layers:?} — pass --layer to choose one",
        candidate_group_paths(assay, layer).join(" and ")
    ))
}

/// Sparse matrix groups of an assay, as (name, path), from both the v3/v4
/// (`assays/{assay}/{name}`) and v5 (`assays/{assay}/layers/{name}`) layouts.
fn list_layer_groups(file: &File, assay: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for base in [format!("assays/{assay}"), format!("assays/{assay}/layers")] {
        let Ok(grp) = file.group(&base) else { continue };
        for name in grp.member_names().unwrap_or_default() {
            let path = format!("{base}/{name}");
            if detect_sparse_group_kind(file, &path).is_some() {
                out.push((name, path));
            }
        }
    }
    out
}

fn read_obs_sync(path: &Path) -> Result<ObsTable> {
    let file = File::open(path)?;
    let index = read_strings(&file, "cell.names")?;
    let columns = read_seurat_frame(&file, &file.group("meta.data")?, "meta.data")?;
    Ok(ObsTable { index, columns })
}

/// Columns of a SeuratDisk data.frame group (`meta.data`, `meta.features`):
/// factors are groups of 1-based `values` + `levels`, logicals are int32
/// 0/1/2 listed in the `logicals` attribute, the rest plain datasets. R's
/// missing values (NA_integer_, logical 2) become masked entries.
fn read_seurat_frame(file: &File, grp: &hdf5::Group, grp_path: &str) -> Result<Vec<Column>> {
    let logicals: std::collections::HashSet<String> = match grp.attr("logicals") {
        Ok(attr) => attr
            .read_1d::<VarLenUnicode>()
            .map(|a| a.into_iter().map(|s| s.to_string()).collect())
            .unwrap_or_default(),
        Err(_) => Default::default(),
    };
    // Column order is the `colnames` attribute when present; HDF5 itself
    // lists members alphabetically.
    let names: Vec<String> = match grp.attr("colnames") {
        Ok(attr) => attr
            .read_1d::<VarLenUnicode>()?
            .into_iter()
            .map(|s| s.to_string())
            .collect(),
        Err(_) => grp.member_names()?,
    };
    let mut columns = Vec::new();
    for name in names {
        let path = format!("{grp_path}/{name}");
        let is_group = file.group(&path).is_ok() && file.dataset(&path).is_err();
        let read = if is_group {
            read_factor_column(file, &path)
        } else if logicals.contains(&name) {
            read_logical_column(file, &path)
        } else {
            read_meta_column(file, &path)
        };
        match read {
            Ok((data, missing)) => columns.push(Column::with_missing(name, data, missing)),
            Err(e) => tracing::warn!("skipping column '{path}': {e}"),
        }
    }
    Ok(columns)
}

/// R's NA for integers and factor codes.
const NA_INTEGER: i32 = i32::MIN;

fn read_factor_column(file: &File, grp_path: &str) -> Result<(ColumnData, Vec<bool>)> {
    let raw = file
        .dataset(&format!("{grp_path}/values"))?
        .read_1d::<i32>()?;
    let levels = read_strings(file, &format!("{grp_path}/levels"))?;
    // 1-based codes; NA_integer_ (or any code < 1) is missing.
    let missing = raw.iter().map(|&v| v < 1).collect();
    let codes = raw
        .iter()
        .map(|&v| if v < 1 { 0 } else { v as u32 - 1 })
        .collect();
    // SeuratDisk writes no ordered flag; scConvert (and scx) an int
    // `ordered` = 1 attribute on the factor group.
    let ordered = file
        .group(grp_path)?
        .attr("ordered")
        .and_then(|a| a.read_scalar::<i32>())
        .is_ok_and(|v| v != 0);
    Ok((
        ColumnData::Categorical {
            codes,
            levels,
            ordered,
            level_type: crate::ir::LevelType::Str,
        },
        missing,
    ))
}

fn read_logical_column(file: &File, ds_path: &str) -> Result<(ColumnData, Vec<bool>)> {
    let raw = file.dataset(ds_path)?.read_1d::<i32>()?;
    // 0 = FALSE, 1 = TRUE, 2 = NA
    let missing = raw.iter().map(|&v| v == 2).collect();
    Ok((
        ColumnData::Bool(raw.iter().map(|&v| v == 1).collect()),
        missing,
    ))
}

fn read_meta_column(file: &File, ds_path: &str) -> Result<(ColumnData, Vec<bool>)> {
    let ds = file.dataset(ds_path)?;
    Ok(match ds.dtype()?.to_descriptor()? {
        // NA_real_ is a NaN, so float NAs need no mask.
        TypeDescriptor::Float(_) => (ColumnData::Float(ds.read_1d::<f64>()?.to_vec()), Vec::new()),
        // R never writes int64; other tools may. No NA sentinel there.
        TypeDescriptor::Integer(IntSize::U8) => {
            (ColumnData::Int64(ds.read_1d::<i64>()?.to_vec()), Vec::new())
        }
        TypeDescriptor::Integer(_) => {
            let v = ds.read_1d::<i32>()?.to_vec();
            let missing = v.iter().map(|&x| x == NA_INTEGER).collect();
            (
                ColumnData::Int(
                    v.iter()
                        .map(|&x| if x == NA_INTEGER { 0 } else { x })
                        .collect(),
                ),
                missing,
            )
        }
        TypeDescriptor::VarLenUnicode | TypeDescriptor::VarLenAscii => {
            let mut v = read_strings(file, ds_path)?;
            // rhdf5's (and the scx writer's) mark for NA_character_: with
            // `as.na` set, every "NA" is a missing value. Scalar or length 1.
            let as_na = ds.attr(super::writer::AS_NA_ATTR).is_ok_and(|a| {
                a.read_raw::<i32>()
                    .is_ok_and(|x| x.first().is_some_and(|&x| x != 0))
            });
            let missing: Vec<bool> = if as_na {
                v.iter().map(|s| s == super::writer::NA_STRING).collect()
            } else {
                Vec::new()
            };
            // The value at a missing position is a placeholder, "" as elsewhere.
            for (s, &m) in v.iter_mut().zip(&missing) {
                if m {
                    s.clear();
                }
            }
            (ColumnData::String(v), missing)
        }
        other => {
            return Err(ScxError::InvalidFormat(format!(
                "unsupported column type {other:?} at {ds_path}"
            )))
        }
    })
}

fn read_var_sync(path: &Path, assay: &str) -> Result<VarTable> {
    let file = File::open(path)?;
    let index = read_strings(&file, &format!("assays/{assay}/features"))?;

    let mf_grp_path = format!("assays/{assay}/meta.features");
    let columns = match file.group(&mf_grp_path) {
        Ok(grp) => read_seurat_frame(&file, &grp, &mf_grp_path)?,
        Err(_) => Vec::new(),
    };

    Ok(VarTable { index, columns })
}

fn read_obsm_sync(path: &Path, n_obs: usize) -> Result<Embeddings> {
    let file = File::open(path)?;
    let reds_grp = match file.group("reductions") {
        Ok(g) => g,
        Err(_) => return Ok(Embeddings::default()),
    };
    let mut map = HashMap::new();
    for red_name in reds_grp.member_names()? {
        let ds_path = format!("reductions/{red_name}/cell.embeddings");
        let ds = match file.dataset(&ds_path) {
            Ok(d) => d,
            Err(_) => continue,
        };
        let arr: ndarray::Array2<f64> = match ds.read::<f64, ndarray::Ix2>() {
            Ok(a) => a,
            Err(e) => {
                tracing::warn!("skipping reduction '{red_name}': {e}");
                continue;
            }
        };
        // SeuratDisk (and scx) store cell.embeddings column-major from R, so
        // a row-major read gives (n_components, n_obs); transpose to
        // (n_obs, n_components) unless it was stored that way already. A
        // square matrix is taken as (n_components, n_obs), as for
        // feature.loadings below: it used to come back transposed.
        let arr = if arr.shape()[1] == n_obs {
            arr.t().as_standard_layout().into_owned()
        } else if arr.shape()[0] == n_obs {
            arr
        } else {
            tracing::warn!(
                "skipping reduction '{red_name}': embeddings are {:?} but there are {n_obs} cells",
                arr.shape()
            );
            continue;
        };
        // scx records the obsm key it wrote; otherwise map the reduction
        // name to AnnData's convention.
        let obsm_key = file
            .group(&format!("reductions/{red_name}"))
            .ok()
            .and_then(|g| crate::h5_str::read_str_attr(&g, crate::h5seurat::OBSM_KEY_ATTR).ok())
            .unwrap_or_else(|| format!("X_{}", red_name.to_lowercase()));
        let shape = (arr.shape()[0], arr.shape()[1]);
        map.insert(
            obsm_key,
            DenseMatrix {
                shape,
                data: arr.into_raw_vec_and_offset().0,
            },
        );
    }
    Ok(Embeddings { map })
}

// ---------------------------------------------------------------------------
// uns helpers — walk misc/ into a serde_json::Value tree
// ---------------------------------------------------------------------------

fn read_uns_sync(path: &Path) -> Result<UnsTable> {
    let file = File::open(path)?;
    if file.group("misc").is_err() {
        return Ok(UnsTable::default());
    }
    crate::h5_json::read_uns(&file, "misc")
}

// ---------------------------------------------------------------------------
// Slot parity helpers
// ---------------------------------------------------------------------------

/// Classify an H5Seurat sparse group as either classic dgCMatrix storage or
/// BPCells-backed storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SparseGroupKind {
    DgCMatrix,
    BpCells,
}

pub(super) fn detect_sparse_group_kind(file: &File, group_path: &str) -> Option<SparseGroupKind> {
    if file.group(group_path).is_err() {
        return None;
    }
    if crate::h5bpcells::probe_bpcells_version(file, group_path).is_some() {
        return Some(SparseGroupKind::BpCells);
    }
    if file.dataset(&format!("{group_path}/indptr")).is_ok() {
        return Some(SparseGroupKind::DgCMatrix);
    }
    None
}

/// Read the shape and indptr for a single H5Seurat sparse group.
/// Supports both classic dgCMatrix groups (`dims` + `indptr`) and
/// BPCells-backed groups (`shape` + `idxptr` with `version` attr).
fn seurat_read_sparse_meta(file: &File, name: &str, group_path: &str) -> Result<SparseMatrixMeta> {
    let grp = file.group(group_path)?;

    if matches!(
        detect_sparse_group_kind(file, group_path),
        Some(SparseGroupKind::BpCells)
    ) {
        let shape_ds = file.dataset(&format!("{group_path}/shape"))?;
        let shape: Vec<u32> = shape_ds.read_1d::<u32>()?.to_vec();
        if shape.len() < 2 {
            return Err(ScxError::InvalidFormat(format!(
                "BPCells layer/group '{group_path}' has shape with < 2 elements"
            )));
        }
        let nrows = shape[1] as usize;
        let ncols = shape[0] as usize;
        let idxptr_ds = file.dataset(&format!("{group_path}/idxptr"))?;
        let indptr: Vec<u64> = match idxptr_ds.dtype()?.to_descriptor()? {
            TypeDescriptor::Integer(_) | TypeDescriptor::Unsigned(_) => {
                if idxptr_ds.dtype()?.size() == 8 {
                    idxptr_ds.read_1d::<u64>()?.to_vec()
                } else {
                    idxptr_ds
                        .read_1d::<u32>()?
                        .iter()
                        .map(|&x| x as u64)
                        .collect()
                }
            }
            other => {
                return Err(ScxError::InvalidFormat(format!(
                    "unexpected BPCells idxptr type at {group_path}: {:?}",
                    other
                )))
            }
        };
        return Ok(SparseMatrixMeta {
            name: name.to_string(),
            shape: (nrows, ncols),
            indptr,
        });
    }

    let dims_attr = grp.attr("dims")?;
    let dims: Vec<i32> = dims_attr.read_1d::<i32>()?.to_vec();
    if dims.len() < 2 {
        return Err(ScxError::InvalidFormat(format!(
            "'dims' on {group_path} has fewer than 2 elements"
        )));
    }
    // dims is R's [nrow, ncol] of the dgCMatrix, i.e. [genes, cells]; the
    // CSC column pointers are per cell, so as a cells x genes CSR matrix
    // the shape is (dims[1], dims[0]), as in the BPCells branch above.
    let (nrows, ncols) = (dims[1] as usize, dims[0] as usize);
    let indptr = read_u64(&file.dataset(&format!("{group_path}/indptr"))?)?;
    Ok(SparseMatrixMeta {
        name: name.to_string(),
        shape: (nrows, ncols),
        indptr,
    })
}

/// Rows [row_start, row_end) of an H5Seurat CSC group (a layer or graph)
/// as a CSR chunk.
fn seurat_read_sparse_chunk(
    path: &Path,
    group_path: &str,
    meta: &SparseMatrixMeta,
    row_start: usize,
    row_end: usize,
) -> Result<MatrixChunk> {
    let file = File::open(path)?;
    let dtype = value_dtype(&file.dataset(&format!("{group_path}/data"))?)?;
    read_csr_rows(
        &file,
        group_path,
        &meta.indptr,
        row_start..row_end,
        meta.shape.1,
        dtype,
    )
}

fn read_layer_metas_sync(path: &Path, assay: &str, x_path: &str) -> Result<Vec<SparseMatrixMeta>> {
    let file = File::open(path)?;
    let mut metas = Vec::new();
    for (name, grp_path) in list_layer_groups(&file, assay) {
        if grp_path == x_path {
            continue;
        }
        match seurat_read_sparse_meta(&file, &name, &grp_path) {
            Ok(m) => metas.push(m),
            Err(e) => tracing::warn!("skipping assay layer '{name}': {e}"),
        }
    }
    Ok(metas)
}

fn read_obsp_metas_sync(path: &Path) -> Result<Vec<SparseMatrixMeta>> {
    let file = File::open(path)?;
    let grp = match file.group("graphs") {
        Err(_) => return Ok(Vec::new()),
        Ok(g) => g,
    };
    let mut metas = Vec::new();
    for name in grp.member_names().unwrap_or_default() {
        let grp_path = format!("graphs/{name}");
        if detect_sparse_group_kind(&file, &grp_path).is_none() {
            continue;
        }
        match read_graph_sync(path, &name) {
            Ok(g) => metas.push(SparseMatrixMeta {
                name,
                shape: g.shape,
                indptr: g.indptr,
            }),
            Err(e) => tracing::warn!("skipping graph '{name}': {e}"),
        }
    }
    Ok(metas)
}

/// `graphs/<name>` as a cells x cells CSR matrix, whole.
///
/// R reads a graph as is: a dgCMatrix graph is the CSC of the graph itself,
/// not of its transpose as for X (genes x cells), so its column pointers are
/// not the IR's rows and the arrays are transposed in memory. A BPCells graph
/// stored row-major (as scx writes them) is already CSR.
/// A graph holds about k nonzeros per cell, so it is read whole, as h5ad does
/// for a CSC obsp.
fn read_graph_sync(path: &Path, name: &str) -> Result<SparseMatrixCSR> {
    let file = File::open(path)?;
    let grp_path = format!("graphs/{name}");
    let (stored, row_major) = if matches!(
        detect_sparse_group_kind(&file, &grp_path),
        Some(SparseGroupKind::BpCells)
    ) {
        let order = read_strings(&file.group(&grp_path)?, "storage_order")?;
        let reader = crate::h5bpcells::open_bpcells_h5(&file, &grp_path, 1)?;
        let n_outer = reader.n_obs;
        (
            reader.read_chunk(0, n_outer)?.data,
            order.first().map(String::as_str) == Some("row"),
        )
    } else {
        let disk = seurat_read_sparse_meta(&file, name, &grp_path)?;
        let n_outer = disk.shape.0;
        (
            seurat_read_sparse_chunk(path, &grp_path, &disk, 0, n_outer)?.data,
            false,
        )
    };
    if row_major {
        return Ok(stored);
    }
    // `stored` is the CSR of the transpose, i.e. the graph's CSC.
    Ok(csc_to_csr(
        (stored.shape.1, stored.shape.0),
        &stored.indptr,
        &stored.indices,
        &stored.data,
    ))
}

/// `varm` from the reductions' `feature.loadings`, aligned to the exported
/// assay's `features` axis.
///
/// SeuratDisk stores loadings as `(k, n_features)` where `features` is the
/// reduction's own feature list (usually the variable features, a subset of
/// the assay's), and tags each reduction with the assay it was computed on.
/// A reduction from another assay is skipped: its loadings are not on this
/// `var` axis at all. Loadings are scattered onto the full `var` index by
/// name, NaN where a var has no loading, as Seurat's `Loadings()` does.
/// Without a `features` dataset the loadings are taken to cover all of `var`.
fn read_varm_sync(path: &Path, assay: &str) -> Result<Varm> {
    let file = File::open(path)?;
    let reds_grp = match file.group("reductions") {
        Err(_) => return Ok(Varm::default()),
        Ok(g) => g,
    };
    let var_index = read_strings(&file, &format!("assays/{assay}/features"))?;
    let n_vars = var_index.len();
    let var_pos: HashMap<&str, usize> = var_index
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let mut map = HashMap::new();
    for red_name in reds_grp.member_names().unwrap_or_default() {
        let red_grp = match reds_grp.group(&red_name) {
            Ok(g) => g,
            Err(_) => continue,
        };
        let ds = match red_grp.dataset("feature.loadings") {
            Ok(d) => d,
            Err(_) => continue,
        };
        if let Ok(red_assay) = read_str_attr(&red_grp, "active.assay") {
            if red_assay != assay {
                tracing::info!(
                    "skipping varm '{red_name}': computed on assay '{red_assay}', not '{assay}'"
                );
                continue;
            }
        }
        let arr: ndarray::Array2<f64> = match ds.read::<f64, ndarray::Ix2>() {
            Ok(a) => a,
            Err(e) => {
                tracing::warn!("skipping varm '{red_name}': {e}");
                continue;
            }
        };
        let features = match red_grp.dataset("features") {
            Ok(d) => read_str_1d(&d)?,
            Err(_) => var_index.clone(),
        };
        let m = features.len();
        // Stored (k, m) column-major from R; transpose to (m, k) unless the
        // writer already did (a square matrix is taken as (k, m)).
        let arr = if arr.shape()[1] == m {
            arr.t().as_standard_layout().into_owned()
        } else if arr.shape()[0] == m {
            arr
        } else {
            tracing::warn!(
                "skipping varm '{red_name}': loadings are {:?} but the reduction has {m} features",
                arr.shape()
            );
            continue;
        };
        let k = arr.shape()[1];
        let data = if features == var_index {
            arr.into_raw_vec_and_offset().0
        } else {
            let mut full = vec![f64::NAN; n_vars * k];
            let mut dropped = 0usize;
            for (i, name) in features.iter().enumerate() {
                match var_pos.get(name.as_str()) {
                    Some(&p) => full[p * k..(p + 1) * k].copy_from_slice(&arr.row(i).to_vec()),
                    None => dropped += 1,
                }
            }
            if dropped > 0 {
                tracing::warn!(
                    "varm '{red_name}': {dropped} of {m} loading features are not in assay '{assay}'"
                );
            }
            full
        };
        // scx records the varm key it wrote; otherwise name it after the
        // reduction, as for obsm.
        let key = crate::h5_str::read_str_attr(&red_grp, crate::h5seurat::VARM_KEY_ATTR)
            .unwrap_or_else(|_| format!("X_{}", red_name.to_lowercase()));
        map.insert(
            key,
            DenseMatrix {
                shape: (n_vars, k),
                data,
            },
        );
    }
    Ok(Varm { map })
}

// ---------------------------------------------------------------------------
// Seurat v5 / BPCells routing
// ---------------------------------------------------------------------------

/// Candidate group paths to probe within an H5Seurat file, in priority order.
///
/// Seurat v4/v3: `assays/{assay}/{layer}` (dgCMatrix or BPCells)
/// Seurat v5:    `assays/{assay}/layers/{layer}` (BPCells or future formats)
fn candidate_group_paths(assay: &str, layer: &str) -> Vec<String> {
    vec![
        format!("assays/{assay}/{layer}"),
        format!("assays/{assay}/layers/{layer}"),
    ]
}

/// Open an H5Seurat file, automatically routing to `BpcellsDatasetReader`
/// when the matrix group carries a BPCells `version` attribute.
///
/// Falls back to the standard `H5SeuratReader` (dgCMatrix path) otherwise.
pub fn open_h5seurat<P: AsRef<Path>>(
    path: P,
    chunk_size: usize,
    assay: Option<&str>,
    layer: Option<&str>,
) -> Result<Box<dyn crate::stream::DatasetReader + Send>> {
    let path = path.as_ref();
    let assay = assay.unwrap_or("RNA");
    let layer = layer.unwrap_or("counts");
    Ok(Box::new(H5SeuratReader::open(
        path,
        chunk_size,
        Some(assay),
        Some(layer),
    )?))
}

// ---------------------------------------------------------------------------
// DatasetReader impl
// ---------------------------------------------------------------------------

#[async_trait]
impl DatasetReader for H5SeuratReader {
    fn x_indptr(&self) -> &[u64] {
        match &self.x_backend {
            // The trait can't return an error; streaming X reports it.
            XBackend::DgCMatrix { indptr, .. } => load_indptr(indptr, || self.read_indptr())
                .unwrap_or_else(|e| {
                    tracing::warn!("{}/indptr: {e}", self.x_path);
                    &[]
                }),
            XBackend::BpCells => &[],
        }
    }

    fn shape(&self) -> (usize, usize) {
        (self.n_obs, self.n_vars)
    }

    fn dtype(&self) -> DataType {
        match &self.x_backend {
            XBackend::DgCMatrix { dtype, .. } => *dtype,
            XBackend::BpCells => DataType::F64,
        }
    }

    async fn obs(&mut self) -> Result<ObsTable> {
        read_obs_sync(&self.path)
    }

    async fn var(&mut self) -> Result<VarTable> {
        read_var_sync(&self.path, &self.assay)
    }

    async fn obsm(&mut self) -> Result<Embeddings> {
        read_obsm_sync(&self.path, self.n_obs)
    }

    async fn uns(&mut self) -> Result<UnsTable> {
        read_uns_sync(&self.path)
    }

    async fn varm(&mut self) -> Result<Varm> {
        read_varm_sync(&self.path, &self.assay)
    }

    async fn layer_metas(&mut self) -> Result<Vec<SparseMatrixMeta>> {
        read_layer_metas_sync(&self.path, &self.assay, &self.x_path)
    }

    async fn obsp_metas(&mut self) -> Result<Vec<SparseMatrixMeta>> {
        read_obsp_metas_sync(&self.path)
    }

    fn layer_stream<'a>(
        &'a self,
        meta: &'a SparseMatrixMeta,
        chunk_size: usize,
    ) -> ChunkStream<'a> {
        let path = self.path.clone();
        let grp_path = File::open(&path)
            .ok()
            .and_then(|file| {
                candidate_group_paths(&self.assay, &meta.name)
                    .into_iter()
                    .find(|p| file.group(p).is_ok())
            })
            .unwrap_or_else(|| format!("assays/{}/{}", self.assay, meta.name));
        let n_rows = meta.shape.0;

        let is_bpcells = {
            let file = File::open(&path);
            match file {
                Ok(file) => matches!(
                    detect_sparse_group_kind(&file, &grp_path),
                    Some(SparseGroupKind::BpCells)
                ),
                Err(_) => false,
            }
        };

        if is_bpcells {
            let bp_reader = {
                let file = match File::open(&path) {
                    Ok(file) => file,
                    Err(e) => {
                        return Box::pin(stream::once(async move { Err(ScxError::from(e)) }));
                    }
                };
                match crate::h5bpcells::open_bpcells_h5(&file, &grp_path, chunk_size) {
                    Ok(reader) => reader,
                    Err(e) => return Box::pin(stream::once(async move { Err(e) })),
                }
            };

            row_chunks(n_rows, chunk_size, move |rows| {
                let (row_start, row_end) = (rows.start, rows.end);
                bp_reader.read_chunk(row_start, row_end)
            })
        } else {
            row_chunks(n_rows, chunk_size, move |rows| {
                let (row_start, row_end) = (rows.start, rows.end);
                seurat_read_sparse_chunk(&path, &grp_path, meta, row_start, row_end)
            })
        }
    }

    fn obsp_stream<'a>(&'a self, meta: &'a SparseMatrixMeta, chunk_size: usize) -> ChunkStream<'a> {
        match read_graph_sync(&self.path, &meta.name) {
            Ok(g) => row_chunks(g.shape.0, chunk_size, move |rows| Ok(csr_rows(&g, rows))),
            Err(e) => Box::pin(stream::once(async move { Err(e) })),
        }
    }

    fn x_stream(&mut self) -> ChunkStream<'_> {
        let n_obs = self.n_obs;
        self.x_stream_rows(vec![0..n_obs])
    }

    /// dgCMatrix reads only the requested cells' slices; BPCells decodes the
    /// whole matrix when opened, then slices it.
    fn reads_row_ranges(&self) -> bool {
        matches!(self.x_backend, XBackend::DgCMatrix { .. })
    }

    fn x_stream_rows(&mut self, ranges: Vec<std::ops::Range<usize>>) -> ChunkStream<'_> {
        match &self.x_backend {
            XBackend::DgCMatrix { indptr, dtype } => {
                let path = self.path.clone();
                let x_path = self.x_path.clone();
                let n_obs = self.n_obs;
                let n_vars = self.n_vars;
                let chunk_size = self.chunk_size;
                let dtype = *dtype;
                let whole = normalize_ranges(ranges.clone()) == [0..n_obs];
                let full = match stream_indptr(indptr, whole, || self.read_indptr()) {
                    Ok(full) => full,
                    Err(e) => return error_stream(e.to_string()),
                };
                // Opened on the first block, kept for the stream; the file
                // stays open beside its datasets.
                let mut open: Option<(File, hdf5::Dataset, CsrReader)> = None;

                row_range_chunks(n_obs, ranges, chunk_size, move |rows| {
                    if open.is_none() {
                        let file = File::open(&path)?;
                        let ip = file.dataset(&format!("{x_path}/indptr"))?;
                        let csr = CsrReader::open(&file, &x_path, dtype, whole)?;
                        open = Some((file, ip, csr));
                    }
                    let (_, ip, csr) = open.as_ref().expect("opened above");
                    read_block(
                        full,
                        rows,
                        |part| read_u64_range(ip, part),
                        |ip, rows| csr.rows(ip, rows, n_vars),
                    )
                })
            }
            XBackend::BpCells => {
                let path = self.path.clone();
                let n_obs = self.n_obs;
                let chunk_size = self.chunk_size;

                let bp_reader = {
                    let file = match File::open(&path) {
                        Ok(file) => file,
                        Err(e) => {
                            return Box::pin(stream::once(async move { Err(ScxError::from(e)) }));
                        }
                    };
                    match crate::h5bpcells::open_bpcells_h5(&file, &self.x_path, chunk_size) {
                        Ok(reader) => reader,
                        Err(e) => return Box::pin(stream::once(async move { Err(e) })),
                    }
                };

                row_range_chunks(n_obs, ranges, chunk_size, move |rows| {
                    let (cell_start, cell_end) = (rows.start, rows.end);
                    bp_reader.read_chunk(cell_start, cell_end)
                })
            }
        }
    }
}
