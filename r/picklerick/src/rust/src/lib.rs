//! picklerick-r — extendr bindings to scx-core
//!
//! # Status
//!
//! Phase B: `scx_convert` runs in-process via extendr FFI.
//! HDF5 is statically linked (hdf5-sys features=["static"]) so this .so has
//! its own isolated HDF5 instance that does not share global state with R's
//! rhdf5 / hdf5r shared libhdf5.so.

use extendr_api::prelude::*;
use futures::StreamExt;
use scx_core::{
    detect,
    detect::Format,
    dtype::{DataType, TypedVec},
    h5ad::H5AdWriter,
    h5seurat::{auto_counts_source, CountsSource, H5SeuratWriter},
    zarr_ad::ZarrAdWriter,
    ir::{
        Column, ColumnData, DenseMatrix, Embeddings, MatrixChunk, ObsTable,
        SparseMatrixCSR, UnsTable, VarTable, Varm,
    },
    stream::{DatasetReader, DatasetWriter},
};
use std::path::Path;

// ---------------------------------------------------------------------------
// Async bridge: scx-core's local readers need no reactor (only its `net`
// feature, which this crate does not enable, does), so a plain executor
// suffices and keeps tokio out of the vendored tarball.
// ---------------------------------------------------------------------------

use futures::executor::block_on;

// ---------------------------------------------------------------------------
// Error bridge: raise a clean R error instead of panicking.
//
// extendr's default `From<Result<T, E>> for Robj` (into_robj.rs:71) is
// `res.unwrap().into()`, so returning a `Result::Err` from an `#[extendr]` fn
// panics — surfaced to R via `handle_panic` as an ugly "thread panicked at"
// message, and leaking per extendr's own docs. The `#[extendr]` entry points
// below are therefore thin wrappers that run the real `*_inner` body and feed
// its `Result` through `or_throw`, which raises a normal R error condition
// (`Error in scx_read(...) : <message>`) via `throw_r_error`. By the time we
// throw, the inner fn has already returned and dropped its readers/buffers, so
// the longjmp only skips the error string itself.
// ---------------------------------------------------------------------------

fn or_throw<T>(res: Result<T>) -> T {
    match res {
        Ok(v) => v,
        Err(e) => throw_r_error(e.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Core conversion helper (mirrors scx-cli/src/main.rs:convert_with_reader)
// ---------------------------------------------------------------------------

async fn do_convert(
    reader: &mut dyn DatasetReader,
    output: &Path,
    dtype: DataType,
    assay: &str,
) -> anyhow::Result<()> {
    let (n_obs, n_vars) = reader.shape();
    let obs          = reader.obs().await?;
    let var          = reader.var().await?;
    let obsm         = reader.obsm().await?;
    let uns          = reader.uns().await?;
    let varm         = reader.varm().await?;
    let layer_metas  = reader.layer_metas().await?;
    let obsp_metas   = reader.obsp_metas().await?;

    // The output extension picks the writer, as in the CLI and the Python
    // package. H5Seurat output is the SeuratDisk dgCMatrix layout.
    let ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    // H5Seurat output follows `scx convert --x-slot auto`: with a `counts`
    // layer, or a raw.X with X's genes, X is taken to be normalised and goes
    // to `data`, and the layer or raw.X fills `counts`. A source layer named
    // like X's slot is skipped, as the two cannot coexist.
    let counts_source = if ext.as_deref() == Some("h5seurat") {
        auto_counts_source(reader, &layer_metas).await?
    } else {
        None
    };
    let (mut writer, skip_layer): (Box<dyn DatasetWriter>, Option<&str>) = match ext.as_deref() {
        Some("h5ad") => (Box::new(H5AdWriter::create(output, n_obs, n_vars, dtype)?), None),
        Some("zarr") => (Box::new(ZarrAdWriter::create(output, n_obs, n_vars, dtype)?), None),
        Some("h5seurat") => {
            let slot = if counts_source.is_some() { "data" } else { "counts" };
            let w = H5SeuratWriter::create(
                output, n_obs, n_vars, dtype, Some(assay), Some(slot), None, false,
            )?;
            (Box::new(w), Some(slot))
        }
        _ => anyhow::bail!(
            "unsupported output extension for '{}': use .h5ad, .h5seurat or .zarr",
            output.display()
        ),
    };
    writer.write_obs(&obs).await?;
    writer.write_var(&var).await?;
    writer.write_obsm(&obsm).await?;
    writer.write_uns(&uns).await?;
    writer.write_varm(&varm).await?;

    for meta in &layer_metas {
        if Some(meta.name.as_str()) == skip_layer {
            continue;
        }
        writer.begin_sparse("layers", &meta.name, meta).await?;
        let mut stream = reader.layer_stream(meta, n_obs);
        while let Some(chunk) = stream.next().await {
            writer.write_sparse_chunk(&chunk?).await?;
        }
        writer.end_sparse().await?;
    }
    if let Some(CountsSource::Raw(meta)) = &counts_source {
        writer.begin_sparse("layers", "counts", meta).await?;
        let mut stream = reader.raw_stream(meta, n_obs);
        while let Some(chunk) = stream.next().await {
            writer.write_sparse_chunk(&chunk?).await?;
        }
        writer.end_sparse().await?;
    } else {
        // Elsewhere raw stays raw, in formats that have it.
        scx_core::stream::copy_raw(reader, writer.as_mut(), n_obs).await?;
    }

    for meta in &obsp_metas {
        writer.begin_sparse("obsp", &meta.name, meta).await?;
        let mut stream = reader.obsp_stream(meta, n_obs);
        while let Some(chunk) = stream.next().await {
            writer.write_sparse_chunk(&chunk?).await?;
        }
        writer.end_sparse().await?;
    }

    let mut stream = reader.x_stream();
    while let Some(chunk) = stream.next().await {
        writer.write_x_chunk(&chunk?).await?;
    }
    writer.finalize().await?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Exported function: scx_convert
//
// Called from R as `.Call(picklerick:::scx_convert, ...)` once Phase B is
// active.  During Phase A this function compiles but is never called from R;
// `R/convert.R` uses `system2("scx", ...)` instead.
// ---------------------------------------------------------------------------

/// Convert any supported single-cell format to .h5ad, .h5seurat or a Zarr v3
/// store, chosen by the output extension.
///
/// @param input Path to input file (any format scx reads).
/// @param output Path to the output file or store.
/// @param chunk_size Number of cells per streaming chunk.
/// @param dtype Output numeric type: "f32", "f64", "i32", "u32".
/// @param assay Seurat assay name; `""` (R's `NULL`) leaves it to the
///   reader: RNA for H5Seurat, the active assay for a Seurat `.rds`.
/// @param layer Seurat layer name (H5Seurat only).
/// @param where_cols,where_values `where` flattened to parallel vectors:
///   cell `i` is kept when, for every column, some pair names it and its
///   value (`scx_core::subset::group_filters`). Empty: keep every cell.
/// @noRd
#[extendr]
#[allow(clippy::too_many_arguments)]
fn scx_convert(
    input:        &str,
    output:       &str,
    chunk_size:   i32,
    dtype:        &str,
    assay:        &str,
    layer:        &str,
    where_cols:   Vec<String>,
    where_values: Vec<String>,
) {
    or_throw(scx_convert_inner(
        input, output, chunk_size, dtype, assay, layer, where_cols, where_values,
    ))
}

#[allow(clippy::too_many_arguments)]
fn scx_convert_inner(
    input:        &str,
    output:       &str,
    chunk_size:   i32,
    dtype:        &str,
    assay:        &str,
    layer:        &str,
    where_cols:   Vec<String>,
    where_values: Vec<String>,
) -> Result<()> {
    let dtype = match dtype {
        "f32" => DataType::F32,
        "f64" => DataType::F64,
        "i32" => DataType::I32,
        "u32" => DataType::U32,
        other => return Err(Error::from(format!("unknown dtype '{other}'"))),
    };

    let chunk = chunk_size as usize;
    let input_path = Path::new(input);

    let opts = scx_core::OpenOptions {
        assay: (!assay.is_empty()).then(|| assay.to_string()),
        layer: Some(layer.to_string()),
        ..scx_core::OpenOptions::new(chunk)
    };
    let result = block_on(async {
        let (mut r, _) = open_reader(input_path, &opts).await?;
        let filters = scx_core::subset::group_filters(where_cols.into_iter().zip(where_values));
        if !filters.is_empty() {
            r = Box::new(scx_core::subset::SubsetReader::new(r, &filters, chunk).await?);
        }
        let out_assay = if assay.is_empty() { "RNA" } else { assay };
        do_convert(&mut *r, Path::new(output), dtype, out_assay).await
    });

    result.map_err(|e| Error::from(e.to_string()))
}

// ---------------------------------------------------------------------------
// Exported function: scx_inspect
// ---------------------------------------------------------------------------

/// Inspect a single-cell file and return metadata as a named list.
///
/// @param input      Path to the file (.h5seurat, .h5ad, .h5).
/// @param chunk_size Cells per streaming chunk (affects obs/var read only).
/// @return A named list with format, n_obs, n_vars, obs_cols, var_cols,
///   obsm_keys, layers, uns_keys, obsp_keys, varp_keys, varm_keys.
/// @noRd
#[extendr]
fn scx_inspect(input: &str, chunk_size: i32) -> Robj {
    or_throw(scx_inspect_inner(input, chunk_size))
}

fn scx_inspect_inner(input: &str, chunk_size: i32) -> Result<Robj> {
    let chunk = chunk_size as usize;
    let input_path = Path::new(input);

    let opts = scx_core::OpenOptions {
        metadata_only: true,
        ..scx_core::OpenOptions::new(chunk)
    };
    let result = block_on(async {
        let (mut r, fmt_name) = open_reader(input_path, &opts).await?;
        let fmt_name = if fmt_name == "H5Seurat" && r.x_indptr().is_empty() {
            "H5Seurat (BPCells)"
        } else {
            fmt_name
        };
        collect_info(&mut *r, fmt_name).await
    });

    result.map_err(|e| Error::from(e.to_string()))
}

/// Detect the input format and open its reader through scx-core's factory, so
/// every format scx-core reads (h5ad, Zarr, H5Seurat, 10x HDF5, BPCells, ...)
/// works here without a match arm per format. Per-format matches in these
/// bindings stopped compiling whenever scx-core gained a format, which is how
/// they ended up pinned to an old scx-core rev.
///
/// Returns the reader and the format's display name ("H5AD" for h5ad, which
/// the R side checks for lazy mode).
async fn open_reader(
    input_path: &Path,
    opts: &scx_core::OpenOptions,
) -> anyhow::Result<(Box<dyn DatasetReader + Send>, &'static str)> {
    let input = input_path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("input path is not valid UTF-8"))?;
    let fmt = detect::detect(input_path)
        .ok_or_else(|| anyhow::anyhow!("could not detect format of '{input}'"))?;
    if fmt == Format::Parquet {
        anyhow::bail!(
            "Parquet input is not available through the R bindings: it needs the \
             gene-axis options (n_vars / genes) that only the scx CLI exposes"
        );
    }
    let reader = scx_bixverse::open(input, opts).await?;
    Ok((reader, fmt.display_name()))
}

async fn collect_info(
    reader: &mut dyn DatasetReader,
    format_name: &str,
) -> anyhow::Result<Robj> {
    let (n_obs, n_vars) = reader.shape();
    let obs          = reader.obs().await?;
    let var          = reader.var().await?;
    let obsm         = reader.obsm().await?;
    let uns          = reader.uns().await?;
    let layer_metas  = reader.layer_metas().await?;
    let obsp_metas   = reader.obsp_metas().await?;
    let varm         = reader.varm().await?;

    let obs_cols:  Vec<String> = obs.columns.iter().map(|c| c.name.clone()).collect();
    let var_cols:  Vec<String> = var.columns.iter().map(|c| c.name.clone()).collect();
    let mut obsm_keys: Vec<String> = obsm.map.keys().cloned().collect();
    let mut varm_keys: Vec<String> = varm.map.keys().cloned().collect();
    obsm_keys.sort();
    varm_keys.sort();
    let uns_keys:  Vec<String> = uns.keys();

    // per-layer and per-obsp nnz stats (free from indptr, no matrix streaming)
    // Returned as parallel named vectors — R-idiomatic, avoids nested list issues.
    fn sparse_stats(metas: &[scx_core::ir::SparseMatrixMeta]) -> Robj {
        let mut names: Vec<String>  = Vec::new();
        // nnz as an R double: an i32 wraps past 2^31 stored values (atlas scale).
        let mut nnz_vec: Vec<f64>   = Vec::new();
        let mut q1_vec:  Vec<i32>   = Vec::new();
        let mut med_vec: Vec<i32>   = Vec::new();
        let mut q3_vec:  Vec<i32>   = Vec::new();
        let mut max_vec: Vec<i32>   = Vec::new();
        for m in metas {
            let mut per_row: Vec<u64> = m.indptr.windows(2).map(|w| w[1] - w[0]).collect();
            per_row.sort_unstable();
            let n = per_row.len();
            let q = |p: f64| if n == 0 { 0i32 } else { per_row[(p * (n - 1) as f64).round() as usize] as i32 };
            names.push(m.name.clone());
            nnz_vec.push(m.indptr.last().copied().unwrap_or(0) as f64);
            q1_vec.push(q(0.25));
            med_vec.push(q(0.5));
            q3_vec.push(q(0.75));
            max_vec.push(per_row.last().copied().unwrap_or(0) as i32);
        }
        list!(name = names, nnz = nnz_vec, nnz_q1 = q1_vec,
              nnz_med = med_vec, nnz_q3 = q3_vec, nnz_max = max_vec).into_robj()
    }
    let layer_list = sparse_stats(&layer_metas);
    let obsp_list  = sparse_stats(&obsp_metas);

    // X nnz stats from indptr (empty for dense/BPCells)
    let x_indptr = reader.x_indptr();
    let x_stats: Robj = if x_indptr.len() > 1 {
        let nnz = *x_indptr.last().unwrap() as f64;
        let mut per_row: Vec<u64> = x_indptr.windows(2).map(|w| w[1] - w[0]).collect();
        per_row.sort_unstable();
        let n = per_row.len();
        let q = |p: f64| per_row[(p * (n - 1) as f64).round() as usize] as i32;
        list!(nnz = nnz, nnz_q1 = q(0.25), nnz_med = q(0.5),
              nnz_q3 = q(0.75), nnz_max = *per_row.last().unwrap() as i32).into_robj()
    } else {
        ().into_robj()
    };

    Ok(list!(
        format    = format_name,
        n_obs     = n_obs as i32,
        n_vars    = n_vars as i32,
        x_stats   = x_stats,
        obs_cols  = obs_cols,
        var_cols  = var_cols,
        obsm_keys = obsm_keys,
        layers    = layer_list,
        uns_keys  = uns_keys,
        obsp      = obsp_list,
        varm_keys = varm_keys
    ).into_robj())
}

// ---------------------------------------------------------------------------
// Exported function: scx_write_h5ad
//
// In-memory SCE → H5AD path. The R caller materializes counts(sce) as a
// dgCMatrix (CSC of genes×cells, which is structurally identical to CSR of
// cells×genes — same indptr/indices/data) and hands the triplet over with
// obs/var column lists and a JSON blob for uns.
// ---------------------------------------------------------------------------

fn parse_dtype(dtype: &str) -> Result<DataType> {
    Ok(match dtype {
        "f32" => DataType::F32,
        "f64" => DataType::F64,
        "i32" => DataType::I32,
        "u32" => DataType::U32,
        other => return Err(Error::from(format!("unknown dtype '{other}'"))),
    })
}

/// Coerce an R column (Robj) into scx-core's ColumnData.
fn robj_to_column_data(name: &str, obj: &Robj) -> Result<ColumnData> {
    // Factor: integer vector with class "factor" + levels attr.
    if obj.is_factor() {
        let levels_obj = obj.get_attrib("levels").unwrap_or_else(|| ().into());
        let levels: Vec<String> = levels_obj
            .as_str_vector()
            .ok_or_else(|| Error::from(format!("column '{name}': factor missing levels")))?
            .into_iter()
            .map(String::from)
            .collect();
        let codes: Vec<u32> = obj
            .as_integer_vector()
            .ok_or_else(|| Error::from(format!("column '{name}': factor codes not integer")))?
            .into_iter()
            .map(|x| if x < 1 { 0u32 } else { (x - 1) as u32 })
            .collect();
        return Ok(ColumnData::Categorical {
            codes,
            levels,
            ordered: obj.inherits("ordered"),
            level_type: scx_core::ir::LevelType::Str,
        });
    }
    if let Some(v) = obj.as_logical_slice() {
        let bools: Vec<bool> = v.iter().map(|b| b.is_true()).collect();
        return Ok(ColumnData::Bool(bools));
    }
    if let Some(v) = obj.as_integer_vector() {
        return Ok(ColumnData::Int(v));
    }
    if let Some(v) = obj.as_real_vector() {
        return Ok(ColumnData::Float(v));
    }
    if let Some(v) = obj.as_str_vector() {
        return Ok(ColumnData::String(v.into_iter().map(String::from).collect()));
    }
    Err(Error::from(format!(
        "column '{name}': unsupported R type — expected logical/integer/double/character/factor",
    )))
}

fn list_to_columns(list: &List) -> Result<Vec<Column>> {
    let mut out = Vec::with_capacity(list.len());
    for (name, obj) in list.iter() {
        let data = robj_to_column_data(name, &obj)?;
        // TODO: R NAs are not mapped to the mask yet; Phase 4 rebuilds this on core convert().
        out.push(Column::new(name, data));
    }
    Ok(out)
}

/// Write an in-memory matrix + tables to an H5AD file.
///
/// @param output    Path to output `.h5ad` file.
/// @param n_obs     Number of cells (rows of X).
/// @param n_vars    Number of genes (columns of X).
/// @param x_indptr  CSR row pointers (length `n_obs + 1`). Same layout as
///   `dgCMatrix@p` for the genes×cells counts matrix.
/// @param x_indices CSR column (gene) indices (length `nnz`, 0-based).
/// @param x_data    Numeric/integer R vector of nnz values.
/// @param obs_index Cell barcodes (length `n_obs`).
/// @param var_index Feature names (length `n_vars`).
/// @param obs_cols  Named list of obs columns (length n_obs each).
/// @param var_cols  Named list of var columns (length n_vars each).
/// @param uns_json  JSON-encoded uns object (`{}` for empty).
/// @param dtype     Output X dtype: `"f32"` | `"f64"` | `"i32"` | `"u32"`.
/// @param x_slot    Where the matrix goes: `"X"` or `"layers/<name>"`.
/// @noRd
#[extendr]
#[allow(clippy::too_many_arguments)]
fn scx_write_h5ad(
    output:    &str,
    n_obs:     i32,
    n_vars:    i32,
    x_indptr:  Vec<i32>,
    x_indices: Vec<i32>,
    x_data:    Robj,
    obs_index: Vec<String>,
    var_index: Vec<String>,
    obs_cols:  List,
    var_cols:  List,
    uns_json:  &str,
    dtype:     &str,
    x_slot:    &str,
) {
    or_throw(scx_write_h5ad_inner(
        output, n_obs, n_vars, x_indptr, x_indices, x_data,
        obs_index, var_index, obs_cols, var_cols, uns_json, dtype, x_slot,
    ))
}

#[allow(clippy::too_many_arguments)]
fn scx_write_h5ad_inner(
    output:    &str,
    n_obs:     i32,
    n_vars:    i32,
    x_indptr:  Vec<i32>,
    x_indices: Vec<i32>,
    x_data:    Robj,
    obs_index: Vec<String>,
    var_index: Vec<String>,
    obs_cols:  List,
    var_cols:  List,
    uns_json:  &str,
    dtype:     &str,
    x_slot:    &str,
) -> Result<()> {
    let dtype = parse_dtype(dtype)?;
    let n_obs  = n_obs  as usize;
    let n_vars = n_vars as usize;

    if x_indptr.len() != n_obs + 1 {
        return Err(Error::from(format!(
            "x_indptr length {} != n_obs+1 ({})",
            x_indptr.len(),
            n_obs + 1
        )));
    }
    if x_indices.len() != *x_indptr.last().unwrap() as usize {
        return Err(Error::from(
            "x_indices length does not match indptr last entry".to_string(),
        ));
    }

    // X data: accept R numeric (REAL → f64) or integer (INTSXP → i32).
    let data: TypedVec = if let Some(v) = x_data.as_real_vector() {
        TypedVec::F64(v)
    } else if let Some(v) = x_data.as_integer_vector() {
        TypedVec::I32(v)
    } else {
        return Err(Error::from(
            "x_data must be a numeric or integer vector".to_string(),
        ));
    };
    if data.len() != x_indices.len() {
        return Err(Error::from(format!(
            "x_data length {} != x_indices length {}",
            data.len(),
            x_indices.len()
        )));
    }

    let csr = SparseMatrixCSR {
        shape: (n_obs, n_vars),
        indptr: x_indptr.iter().map(|&x| x as u64).collect(),
        indices: x_indices.iter().map(|&x| x as u32).collect(),
        data,
    };

    if obs_index.len() != n_obs {
        return Err(Error::from("obs_index length mismatch".to_string()));
    }
    if var_index.len() != n_vars {
        return Err(Error::from("var_index length mismatch".to_string()));
    }

    let obs = ObsTable {
        index: obs_index,
        columns: list_to_columns(&obs_cols)?,
    };
    let var = VarTable {
        index: var_index,
        columns: list_to_columns(&var_cols)?,
    };

    let uns_value: serde_json::Value =
        serde_json::from_str(uns_json).map_err(|e| Error::from(format!("uns JSON: {e}")))?;
    let uns = UnsTable { raw: uns_value, ..Default::default() };

    let chunk = MatrixChunk {
        row_offset: 0,
        nrows: n_obs,
        data: csr,
    };

    let result = block_on(async {
        let mut writer =
            H5AdWriter::create_at(Path::new(output), n_obs, n_vars, dtype, None, x_slot)?;
        writer.write_obs(&obs).await?;
        writer.write_var(&var).await?;
        writer.write_obsm(&Embeddings::default()).await?;
        writer.write_uns(&uns).await?;
        writer.write_varm(&Varm::default()).await?;
        writer.write_x_chunk(&chunk).await?;
        writer.finalize().await?;
        anyhow::Ok(())
    });

    result.map_err(|e| Error::from(e.to_string()))
}

// ---------------------------------------------------------------------------
// Exported function: scx_read
//
// Reads any supported single-cell file into a flat named list of R-native
// pieces.  The R side (read.R) assembles a SingleCellExperiment or Seurat
// from these pieces.  Materializes the full X matrix on both sides (~2× peak)
// — acceptable for v1, see roadmap for path-1 / path-2 zero-copy options.
// ---------------------------------------------------------------------------

/// Read any supported single-cell file into a named list of R-native pieces.
///
/// @param input      Path to the file (.h5seurat, .h5ad, .h5).
/// @param chunk_size Cells per internal streaming chunk.
/// @param read_x     When TRUE, materialize the X matrix into a CSR triplet.
///   When FALSE, x_indptr/x_indices/x_data come back empty — used by the R
///   side's `lazy = TRUE` mode where X stays on disk via HDF5Array.
/// @param read_uns   When TRUE, serialize the uns tree to JSON and return it
///   as `uns_json`. When FALSE (default on the R side), `uns_json = ""` —
///   the R wrapper reads uns on demand via rhdf5 instead, which skips the
///   ~18× memory inflation the JSON intermediate causes (HDF5 stores uns as
///   native typed arrays; JSON forces every integer into REALSXP).
/// @return A named list — see R/read.R for the field layout.
/// @noRd
#[extendr]
fn scx_read(input: &str, chunk_size: i32, read_x: bool, read_uns: bool) -> Robj {
    or_throw(scx_read_inner(input, chunk_size, read_x, read_uns))
}

fn scx_read_inner(input: &str, chunk_size: i32, read_x: bool, read_uns: bool) -> Result<Robj> {
    let chunk = chunk_size as usize;
    let input_path = Path::new(input);

    let opts = scx_core::OpenOptions::new(chunk);
    let result = block_on(async {
        let (mut r, format_name) = open_reader(input_path, &opts).await?;
        collect_into_robj(&mut *r, chunk, read_x, read_uns, format_name).await
    });

    result.map_err(|e| Error::from(e.to_string()))
}

async fn collect_into_robj(
    reader: &mut (dyn DatasetReader + Send),
    chunk_size: usize,
    read_x: bool,
    read_uns: bool,
    format_name: &str,
) -> anyhow::Result<Robj> {
    let (n_obs, n_vars) = reader.shape();
    let obs   = reader.obs().await?;
    let var   = reader.var().await?;
    let obsm  = reader.obsm().await?;
    let uns   = if read_uns {
        reader.uns().await?
    } else {
        scx_core::ir::UnsTable::default()
    };
    let varm  = reader.varm().await?;
    let layer_metas = reader.layer_metas().await?;
    let obsp_metas  = reader.obsp_metas().await?;

    // Concatenate X chunks into a single CSR triplet — unless caller opted out
    // (lazy mode reads X on the R side via HDF5Array instead).
    let (x_indptr, x_indices, x_data) = if read_x {
        // Gene-major (CSC) X is transposed to cells here, as `scx convert` does.
        concat_csr(scx_core::transpose::x_by_cell(reader, chunk_size), n_obs).await?
    } else {
        (Vec::<u64>::new(), Vec::<u32>::new(), TypedVec::F64(Vec::new()))
    };

    // layers / obsp — one CSR triplet each, also concatenated.
    let mut layers_pairs: Vec<(String, Robj)> = Vec::with_capacity(layer_metas.len());
    for meta in &layer_metas {
        let triplet = concat_csr(reader.layer_stream(meta, chunk_size), meta.shape.0).await?;
        layers_pairs.push((meta.name.clone(), csr_to_robj(triplet, meta.shape)));
    }
    let layers_list = pairs_to_named_list(layers_pairs);

    let mut obsp_pairs: Vec<(String, Robj)> = Vec::with_capacity(obsp_metas.len());
    for meta in &obsp_metas {
        let triplet = concat_csr(reader.obsp_stream(meta, chunk_size), meta.shape.0).await?;
        obsp_pairs.push((meta.name.clone(), csr_to_robj(triplet, meta.shape)));
    }
    let obsp_list = pairs_to_named_list(obsp_pairs);

    let obs_cols_list = columns_to_robj(obs.columns);
    let var_cols_list = columns_to_robj(var.columns);
    let obsm_list     = embeddings_to_robj(&obsm);
    let varm_list     = embeddings_to_robj_from_map(&varm.map);

    let x_data_robj = typed_vec_to_robj(x_data);
    let uns_json    = if read_uns {
        serde_json::to_string(&uns.raw).unwrap_or_else(|_| "{}".to_string())
    } else {
        String::new()
    };

    Ok(list!(
        format    = format_name,
        n_obs     = n_obs as i32,
        n_vars    = n_vars as i32,
        obs_index = obs.index,
        var_index = var.index,
        obs_cols  = obs_cols_list,
        var_cols  = var_cols_list,
        x_indptr  = u64_to_intsxp(&x_indptr),
        x_indices = u32_to_intsxp(x_indices),
        x_data    = x_data_robj,
        obsm      = obsm_list,
        varm      = varm_list,
        layers    = layers_list,
        obsp      = obsp_list,
        uns_json  = uns_json
    ).into_robj())
}

// ---------------------------------------------------------------------------
// DelayedArray seed support: shape + names at construction, then row ranges
// of X (or a layer) per block. See R/delayed.R.
// ---------------------------------------------------------------------------

/// Open `input` with the matrix taken from `layer` (h5ad and Zarr stores) or
/// from X when `layer` is empty.
async fn open_matrix(
    input: &str,
    chunk_size: usize,
    layer: &str,
) -> anyhow::Result<Box<dyn DatasetReader + Send>> {
    let path = Path::new(input);
    if layer.is_empty() {
        let (reader, _) = open_reader(path, &scx_core::OpenOptions::new(chunk_size)).await?;
        return Ok(reader);
    }
    Ok(match detect::detect(path) {
        Some(Format::H5Ad) => Box::new(scx_core::h5ad::H5AdReader::open_layer(
            path, chunk_size, Some(layer),
        )?),
        Some(Format::ZarrAd) => Box::new(scx_core::zarr_ad::ZarrAdReader::open_layer(
            path, chunk_size, Some(layer),
        )?),
        Some(f) => anyhow::bail!("layer = '{layer}': {} input has no layers", f.display_name()),
        None => anyhow::bail!("could not detect format of '{input}'"),
    })
}

/// Shape and dimnames of the matrix at `input` (X, or `layer`), for the seed.
/// @noRd
#[extendr]
fn scx_seed_open(input: &str, layer: &str) -> Robj {
    or_throw(scx_seed_open_inner(input, layer))
}

fn scx_seed_open_inner(input: &str, layer: &str) -> Result<Robj> {
    block_on(async {
        let mut r = open_matrix(input, 1, layer).await?;
        let (n_obs, n_vars) = r.shape();
        let obs = r.obs().await?;
        let var = r.var().await?;
        // h5ad and Zarr read only the requested rows (their own
        // x_stream_rows); other readers stream the whole matrix per call.
        let row_ranges = matches!(
            detect::detect(Path::new(input)),
            Some(Format::H5Ad | Format::ZarrAd)
        );
        Ok(list!(
            n_obs = n_obs as i32,
            n_vars = n_vars as i32,
            obs_index = obs.index,
            var_index = var.index,
            dtype = r.dtype().to_string(),
            row_ranges = row_ranges
        )
        .into_robj())
    })
    .map_err(|e: anyhow::Error| Error::from(e.to_string()))
}

/// The rows `starts[k]..ends[k]` (0-based, half-open, sorted, disjoint) of
/// the matrix at `input`, as one CSR triplet over the selected rows in order.
/// h5ad and Zarr read only those rows.
/// @noRd
#[extendr]
fn scx_read_rows(input: &str, chunk_size: i32, layer: &str, starts: &[i32], ends: &[i32]) -> Robj {
    or_throw(scx_read_rows_inner(input, chunk_size, layer, starts, ends))
}

fn scx_read_rows_inner(
    input: &str,
    chunk_size: i32,
    layer: &str,
    starts: &[i32],
    ends: &[i32],
) -> Result<Robj> {
    if starts.len() != ends.len() {
        return Err(Error::from("starts and ends differ in length"));
    }
    let ranges: Vec<std::ops::Range<usize>> = starts
        .iter()
        .zip(ends)
        .map(|(&a, &b)| a.max(0) as usize..b.max(0) as usize)
        .collect();
    let n_rows: usize = ranges.iter().map(|r| r.end.saturating_sub(r.start)).sum();
    block_on(async {
        let mut r = open_matrix(input, chunk_size.max(1) as usize, layer).await?;
        let (_, n_cols) = r.shape();
        let triplet = concat_csr(r.x_stream_rows(ranges), n_rows).await?;
        Ok(csr_to_robj(triplet, (n_rows, n_cols)))
    })
    .map_err(|e: anyhow::Error| Error::from(e.to_string()))
}

/// An open dataset that reads blocks of genes, for `read_genes()` and
/// `gene_blocks()`. Holding it keeps what opening built: an `.rds` is
/// inflated once, and each block is then read in parallel from its index.
pub struct GeneReader {
    reader: Box<dyn DatasetReader + Send>,
    obs_index: Vec<String>,
    var_index: Vec<String>,
}

/// @noRd
#[extendr]
impl GeneReader {
    fn open(input: &str, chunk_size: i32) -> Self {
        or_throw(
            block_on(async {
                let mut reader = open_matrix(input, chunk_size.max(1) as usize, "").await?;
                let obs_index = reader.obs().await?.index;
                let var_index = reader.var().await?.index;
                Ok(GeneReader {
                    reader,
                    obs_index,
                    var_index,
                })
            })
            .map_err(|e: anyhow::Error| Error::from(e.to_string())),
        )
    }

    fn obs_index(&self) -> Vec<String> {
        self.obs_index.clone()
    }

    fn var_index(&self) -> Vec<String> {
        self.var_index.clone()
    }

    /// The genes `starts[k]..ends[k]` (0-based, half-open, sorted, disjoint)
    /// as one CSR triplet (selected genes x cells).
    fn read(&mut self, starts: &[i32], ends: &[i32]) -> Robj {
        or_throw(self.read_inner(starts, ends))
    }
}

impl GeneReader {
    fn read_inner(&mut self, starts: &[i32], ends: &[i32]) -> Result<Robj> {
        if starts.len() != ends.len() {
            return Err(Error::from("starts and ends differ in length"));
        }
        let ranges: Vec<std::ops::Range<usize>> = starts
            .iter()
            .zip(ends)
            .map(|(&a, &b)| a.max(0) as usize..b.max(0) as usize)
            .collect();
        let n_genes: usize = ranges.iter().map(|r| r.end.saturating_sub(r.start)).sum();
        let n_obs = self.obs_index.len();
        block_on(async {
            let (indptr, indices, data) =
                concat_csr(self.reader.x_stream_cols(ranges), n_genes).await?;
            Ok(csr_to_robj((indptr, indices, data), (n_genes, n_obs)))
        })
        .map_err(|e: anyhow::Error| Error::from(e.to_string()))
    }
}

// ---- helpers ---------------------------------------------------------------

async fn concat_csr(
    mut stream: std::pin::Pin<Box<dyn futures::Stream<Item = scx_core::error::Result<MatrixChunk>> + Send + '_>>,
    n_rows: usize,
) -> anyhow::Result<(Vec<u64>, Vec<u32>, TypedVec)> {
    let mut indptr: Vec<u64> = Vec::with_capacity(n_rows + 1);
    indptr.push(0);
    let mut indices: Vec<u32> = Vec::new();
    let mut data_acc: Option<TypedVec> = None;
    let mut nnz_running: u64 = 0;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        let csr = chunk.data;
        // Append indptr entries (skip the leading 0 of each chunk; offset the rest).
        for &p in csr.indptr.iter().skip(1) {
            indptr.push(nnz_running + p);
        }
        nnz_running += *csr.indptr.last().unwrap_or(&0);
        indices.extend_from_slice(&csr.indices);
        data_acc = Some(match (data_acc.take(), csr.data) {
            (None, d) => d,
            (Some(TypedVec::F64(mut a)), TypedVec::F64(b)) => { a.extend(b); TypedVec::F64(a) }
            (Some(TypedVec::F32(mut a)), TypedVec::F32(b)) => { a.extend(b); TypedVec::F32(a) }
            (Some(TypedVec::I32(mut a)), TypedVec::I32(b)) => { a.extend(b); TypedVec::I32(a) }
            (Some(TypedVec::U32(mut a)), TypedVec::U32(b)) => { a.extend(b); TypedVec::U32(a) }
            (Some(a), b) => {
                // dtype mismatch across chunks — promote both to f64.
                let mut merged = a.to_f64_par();
                merged.extend(b.to_f64_par());
                TypedVec::F64(merged)
            }
        });
    }
    let data = data_acc.unwrap_or(TypedVec::F64(Vec::new()));
    Ok((indptr, indices, data))
}

// Allocate an R integer vector and fill it directly from a u64 slice — skips
// the intermediate `Vec<i32>` the obvious `iter.collect().into_robj()` path
// would build. For pbmc3k's ~2.3M-element indices that's ~9 MB of peak
// allocation removed; for atlas-scale (16M+ nnz) it's much more.
fn u64_to_intsxp(v: &[u64]) -> Robj {
    let mut out = Integers::new(v.len());
    let dest: &mut [Rint] = &mut out;
    for (d, &s) in dest.iter_mut().zip(v.iter()) {
        *d = Rint::from(s as i32);
    }
    out.into_robj()
}

/// `v` as a new R vector, copied from the tail while the copied part of `v`
/// is handed back to the allocator block by block. The R vector comes
/// straight from R's allocator, so it is only resident where it has been
/// written (`Doubles::new` writes a zero to every element first), and the two
/// never both hold the whole vector: at atlas scale that is one copy of X at
/// the peak instead of two. `slice` is the R vector's data, as `rtype`.
fn drain_into_robj<T: Copy, R>(
    mut v: Vec<T>,
    rtype: Rtype,
    slice: fn(&mut Robj) -> Option<&mut [R]>,
    f: impl Fn(T) -> R,
) -> Robj {
    const BLOCK: usize = 1 << 24;
    let mut robj = Robj::alloc_vector(extendr_api::rtype_to_sxp(rtype), v.len());
    let dest = slice(&mut robj).expect("a vector of the type just allocated");
    while !v.is_empty() {
        let start = v.len().saturating_sub(BLOCK);
        for (o, &x) in dest[start..].iter_mut().zip(&v[start..]) {
            *o = f(x);
        }
        v.truncate(start);
        v.shrink_to(start);
    }
    robj
}

fn ints_to_robj<T: Copy>(v: Vec<T>, f: impl Fn(T) -> i32) -> Robj {
    drain_into_robj(v, Rtype::Integers, Robj::as_integer_slice_mut, f)
}

fn reals_to_robj<T: Copy>(v: Vec<T>, f: impl Fn(T) -> f64) -> Robj {
    drain_into_robj(v, Rtype::Doubles, Robj::as_real_slice_mut, f)
}

fn u32_to_intsxp(v: Vec<u32>) -> Robj {
    ints_to_robj(v, |x| x as i32)
}

/// Convert a TypedVec into the most natural R type.
/// I32/U32 stay integer (R INTSXP); F32/F64 become numeric (REALSXP, double).
/// Every path writes straight into a freshly allocated R vector and frees the
/// `Vec` as it goes (`drain_into_robj`).
fn typed_vec_to_robj(v: TypedVec) -> Robj {
    match v {
        TypedVec::I32(d) => ints_to_robj(d, |x| x),
        TypedVec::U32(d) => u32_to_intsxp(d),
        TypedVec::F32(d) => reals_to_robj(d, |x| x as f64),
        TypedVec::F64(d) => reals_to_robj(d, |x| x),
    }
}

fn csr_to_robj(triplet: (Vec<u64>, Vec<u32>, TypedVec), shape: (usize, usize)) -> Robj {
    let (indptr, indices, data) = triplet;
    list!(
        n_rows  = shape.0 as i32,
        n_cols  = shape.1 as i32,
        indptr  = u64_to_intsxp(&indptr),
        indices = u32_to_intsxp(indices),
        data    = typed_vec_to_robj(data)
    ).into_robj()
}

/// Build a named R list from an arbitrary (name, value) pair list.
fn pairs_to_named_list(pairs: Vec<(String, Robj)>) -> Robj {
    let names: Vec<String> = pairs.iter().map(|(n, _)| n.clone()).collect();
    let values: Vec<Robj>  = pairs.into_iter().map(|(_, v)| v).collect();
    List::from_names_and_values(names, values)
        .map(|l| l.into_robj())
        .unwrap_or_else(|_| List::from_values(Vec::<Robj>::new()).into_robj())
}

/// Convert IR columns into a named R list. Factors come back as R factors
/// (integer vector + class="factor" + levels attr), matching what
/// `list_to_columns` / `robj_to_column_data` expect on the write side.
///
/// Takes `cols` by value so we can consume each column's `Vec` directly into
/// the R object — avoids cloning every obs/var column.
fn columns_to_robj(cols: Vec<Column>) -> Robj {
    let mut pairs: Vec<(String, Robj)> = Vec::with_capacity(cols.len());
    for c in cols {
        let v: Robj = match c.data {
            ColumnData::Int(v)    => v.into_robj(),
            // R has no int64: integer when every value fits (i32::MIN is
            // NA_integer_), else double, exact up to 2^53.
            ColumnData::Int64(v) => {
                if v.iter().all(|&x| x > i32::MIN as i64 && x <= i32::MAX as i64) {
                    v.into_iter().map(|x| x as i32).collect::<Vec<_>>().into_robj()
                } else {
                    v.into_iter().map(|x| x as f64).collect::<Vec<_>>().into_robj()
                }
            }
            ColumnData::Float(v)  => v.into_robj(),
            ColumnData::Bool(v)   => v.into_robj(),
            ColumnData::String(v) => v.into_robj(),
            ColumnData::Categorical { codes, levels, ordered, .. } => {
                // R factor: 1-based integer codes, written straight into the
                // INTSXP (no intermediate Vec<i32>). NA sentinel = code 0
                // → level 1 (we have no NA from IR).
                let mut ints = Integers::new(codes.len());
                let dest: &mut [Rint] = &mut ints;
                for (o, &c) in dest.iter_mut().zip(codes.iter()) {
                    *o = Rint::from((c as i32) + 1);
                }
                let mut robj = ints.into_robj();
                let _ = robj.set_attrib("levels", levels);
                let class: &[&str] = if ordered { &["ordered", "factor"] } else { &["factor"] };
                let _ = robj.set_attrib("class", class);
                robj
            }
        };
        pairs.push((c.name, v));
    }
    pairs_to_named_list(pairs)
}

/// Build a named R list of dense matrices (each rows × cols, row-major in IR
/// — we transpose into R's column-major layout so callers get a real matrix).
fn embeddings_to_robj_from_map(map: &std::collections::HashMap<String, DenseMatrix>) -> Robj {
    // Sorted by name: a HashMap iterates in a random order per map, which made
    // the order of reducedDims / Seurat reductions differ between two reads of
    // the same file. Alphabetical matches how HDF5 lists the obsm group.
    let mut names: Vec<&String> = map.keys().collect();
    names.sort();
    let mut pairs: Vec<(String, Robj)> = Vec::with_capacity(map.len());
    for name in names {
        let dm = &map[name];
        let (rows, cols) = dm.shape;
        // IR is row-major: data[r*cols + c]. R is column-major: out[c*rows + r].
        let mut out = vec![0f64; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = dm.data[r * cols + c];
            }
        }
        let mut robj = out.into_robj();
        let _ = robj.set_attrib("dim", vec![rows as i32, cols as i32]);
        pairs.push((name.clone(), robj));
    }
    pairs_to_named_list(pairs)
}

fn embeddings_to_robj(e: &Embeddings) -> Robj {
    embeddings_to_robj_from_map(&e.map)
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

extendr_module! {
    mod picklerick;
    fn scx_convert;
    fn scx_inspect;
    fn scx_read;
    fn scx_write_h5ad;
    fn scx_seed_open;
    fn scx_read_rows;
    impl GeneReader;
}
