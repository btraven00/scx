//! A Seurat object saved with `saveRDS` (or `save`): counts, names, meta.data.
//!
//! Supports the v3/v4 `Assay` class (`@counts`, `@data` dgCMatrix slots) and
//! the v5 `Assay5` class (`@layers`, with cell and feature names in the
//! `@cells` / `@features` LogMaps), including layers split by group
//! (`counts.g1`, `counts.g2`, ...). The assay's other dgCMatrix layers
//! (`data`, ...) are layers; dense ones (`scale.data`) are skipped with a
//! warning. The assay's feature metadata (`@meta.features` on `Assay`,
//! `@meta.data` on `Assay5`) is var. `@reductions` become obsm (`X_<name>`,
//! cell embeddings) and varm (feature loadings of reductions on the read
//! assay), `@graphs` become obsp. Everything else on the object (neighbors,
//! scale.data, images, commands) is ignored.
//!
//! The matrices come before the names and meta.data in the stream, so the
//! reader decompresses the file up to three times: a skeleton pass at open
//! that skips large vectors, a pass fetching the metadata vectors it needs,
//! and one pass per `x_stream`. Reductions and graphs are fetched in their
//! own pass when `obsm` / `varm` / `obsp_metas` ask for them.

use std::collections::HashMap;
use std::io::Read;
use std::ops::Range;
use std::path::Path;

use async_trait::async_trait;
use futures::stream;

use super::xdr::{be_f64s, be_i32s, Kind, Node, Num, Parser, Xdr, NA_INT};
use super::Source;
use crate::dtype::{DataType, TypedVec};
use crate::error::{Result, ScxError};
use crate::ir::{
    Column, ColumnData, DenseMatrix, Embeddings, MatrixChunk, ObsTable, SparseMatrixCSR,
    SparseMatrixMeta, VarTable, Varm,
};
use crate::stream::{normalize_ranges, row_chunks, row_range_chunks, ChunkStream, DatasetReader};

/// One dgCMatrix layer, genes x cells: its columns are rows of X.
pub(super) struct Layer {
    pub(super) i: Node,
    pub(super) x: Node,
    /// Column pointer (cells + 1 entries).
    pub(super) p: Vec<u64>,
    /// First X row this layer fills.
    pub(super) row_offset: usize,
}

/// One matrix of the assay (X, or another layer): its dgCMatrix parts (one,
/// or one per split group) in X row order, and the CSR row pointer over them.
pub(super) struct Matrix {
    pub(super) parts: Vec<Layer>,
    pub(super) indptr: Vec<u64>,
}

/// A Seurat object, or a SummarizedExperiment (SingleCellExperiment,
/// SpatialExperiment), read from an R data file. See the module docs and
/// [`super::sce`].
pub struct RdsReader {
    pub(super) src: Source,
    pub(super) chunk_size: usize,
    pub(super) n_vars: usize,
    pub(super) x: Matrix,
    /// The assay's other dgCMatrix layers, by base name (`data`, ...).
    pub(super) layers: Vec<(String, Matrix)>,
    pub(super) obs: ObsTable,
    pub(super) var: VarTable,
    /// The object's cells in object order, and each one's X row.
    pub(super) cells: Vec<String>,
    /// Each cell's X row, built from the obs index on first use.
    pub(super) row_of: std::sync::OnceLock<HashMap<String, usize>>,
    /// obsm entries by output key (`X_pca`, `spatial`): R numeric matrices,
    /// cells x k, still lazy.
    pub(super) obsm_src: Vec<(String, Node)>,
    /// varm entries by output key: feature loadings, genes x k, still lazy.
    pub(super) varm_src: Vec<(String, Node)>,
    /// `@graphs` (Graph) entries, still lazy.
    pub(super) graphs: Vec<(String, Node)>,
    /// Graphs as CSR in X row order, built by `obsp_metas`.
    pub(super) obsp: HashMap<String, SparseMatrixCSR>,
}

/// Fetched lazy vectors, keyed by stream offset.
pub(super) type Fetched = HashMap<u64, Vec<u8>>;

/// LogMap columns: layer name -> which rows belong to it.
type Membership = HashMap<String, Vec<bool>>;

impl RdsReader {
    /// Open the Seurat object in `path`, reading `layer` (default "counts")
    /// of `assay` (default: the object's active assay). A
    /// SummarizedExperiment (SingleCellExperiment, SpatialExperiment) is
    /// read instead when the file holds one: `layer` then names its assay.
    pub fn open(
        path: &Path,
        chunk_size: usize,
        assay: Option<&str>,
        layer: Option<&str>,
    ) -> Result<Self> {
        Self::open_object(path, chunk_size, assay, layer, None)
    }

    /// [`RdsReader::open`] for a file that holds several objects (a saved
    /// list of Seurat objects, a `.rda` with more than one): `object` is the
    /// path to the one to read, list names joined by `$` (`seus$Control`; an
    /// unnamed element is its 1-based position). `None` reads the only
    /// object there is, and is an error when there are several.
    pub fn open_object(
        path: &Path,
        chunk_size: usize,
        assay: Option<&str>,
        layer: Option<&str>,
        object: Option<&str>,
    ) -> Result<Self> {
        let (mut xdr, index) = super::open_indexing(path)?;
        xdr.header()?;
        let root = Parser::new(&mut xdr).item()?;
        // To the gzip trailer: checks the CRC and completes the index.
        xdr.drain()?;
        drop(xdr);
        let src = super::indexed_source(path, &index);

        let obj = find_object(&root, object)?;
        if !obj.has_class("Seurat") {
            return Self::from_se(src, obj, chunk_size, assay, layer);
        }
        let assay_name = match assay {
            Some(a) => a.to_string(),
            None => str1(obj.attr("active.assay")).unwrap_or_else(|| "RNA".into()),
        };
        let assays = obj
            .attr("assays")
            .ok_or_else(|| bad("Seurat object has no @assays".into()))?;
        let a = assays.get(&assay_name).ok_or_else(|| {
            bad(format!(
                "no assay '{assay_name}' (have: {})",
                assays.names().join(", ")
            ))
        })?;
        let layer = layer.unwrap_or("counts");
        let meta = obj.attr("meta.data");
        // The assay's other layers; one that is not dgCMatrix is skipped.
        let others: Vec<(String, Vec<(String, &Node)>)> = other_layers(a, layer)
            .into_iter()
            .filter_map(|base| match pick_layers(a, &base) {
                Ok(p) => Some((base, p)),
                Err(e) => {
                    tracing::warn!("rds: layer '{base}' is not read: {e}");
                    None
                }
            })
            .collect();
        let var_meta = if a.has_class("Assay5") {
            a.attr("meta.data")
        } else {
            a.attr("meta.features")
        }
        .filter(|m| !m.is_null() && !m.items().is_empty());

        // Everything below `p` and the LogMaps / meta.data columns can be lazy;
        // fetch the ones we need in one sweep.
        let mut want: Vec<&Node> = Vec::new();
        let picked = pick_layers(a, layer)?;
        for (_, m) in picked.iter().chain(others.iter().flat_map(|(_, p)| p)) {
            want.push(slot(m, "p")?);
        }
        if a.has_class("Assay5") {
            want.push(slot(a, "cells")?);
            want.push(slot(a, "features")?);
        }
        for m in meta.iter().chain(var_meta.iter()) {
            want.extend(m.items().iter().map(|(_, c)| c));
        }
        let fetched = fetch(&src, &want)?;

        // Cell and gene names, and which cells each layer holds.
        let (cells, genes, members) = if a.has_class("Assay5") {
            let (cells, member) = logmap(slot(a, "cells")?, &fetched)?;
            let (genes, fmember) = logmap(slot(a, "features")?, &fetched)?;
            (cells, genes, Some((member, fmember)))
        } else {
            let (_, m) = &picked[0];
            let dn = slot(m, "Dimnames")?.items();
            let names = |k: usize| match dn.get(k).map(|(_, n)| &n.kind) {
                Some(Kind::Str(v)) => Ok(v.iter().map(|s| s.clone().unwrap_or_default()).collect()),
                _ => Err(bad(format!("'{layer}' matrix has no dimnames"))),
            };
            (names(1)?, names(0)?, None)
        };
        // The object cells each part of a layer holds, in part order.
        let part_rows = |picked: &[(String, &Node)]| -> Result<Vec<Vec<usize>>> {
            let Some((member, fmember)) = &members else {
                return Ok(vec![(0..cells.len()).collect()]);
            };
            picked
                .iter()
                .map(|(name, _)| {
                    let col = member.get(name).ok_or_else(|| {
                        bad(format!("layer '{name}' missing from the @cells LogMap"))
                    })?;
                    if !fmember.get(name).is_some_and(|f| f.iter().all(|&b| b)) {
                        return Err(bad(format!(
                            "layer '{name}' covers only some features; unsupported"
                        )));
                    }
                    Ok((0..cells.len()).filter(|&k| col[k]).collect())
                })
                .collect()
        };
        let layer_rows = part_rows(&picked)?;

        // The layers must partition the object's cells; X rows follow layer order.
        let order: Vec<usize> = layer_rows.iter().flatten().copied().collect();
        let mut seen = vec![false; cells.len()];
        for &k in &order {
            if std::mem::replace(&mut seen[k], true) {
                return Err(bad(format!(
                    "cell '{}' is in two '{layer}' layers",
                    cells[k]
                )));
            }
        }
        if order.len() != cells.len() {
            return Err(bad(format!(
                "'{layer}' layers hold {} of {} cells",
                order.len(),
                cells.len()
            )));
        }

        let n_vars = genes.len();
        let x = build_matrix(&picked, &layer_rows, n_vars, &fetched)?;
        // Another layer streams in X's row order, so its parts must hold
        // X's cells in X's order: Seurat splits every layer of an assay alike.
        let mut layers = Vec::new();
        for (base, p) in &others {
            let got = part_rows(p).and_then(|rows| {
                if rows.iter().flatten().ne(order.iter()) {
                    return Err(bad("its cells are not split as X's are".into()));
                }
                build_matrix(p, &rows, n_vars, &fetched)
            });
            match got {
                Ok(m) => layers.push((base.clone(), m)),
                Err(e) => tracing::warn!("rds: layer '{base}' is not read: {e}"),
            }
        }
        let var_columns = match var_meta {
            Some(m) => {
                let all: Vec<usize> = (0..n_vars).collect();
                meta_columns(m, &genes, &all, &fetched).unwrap_or_else(|e| {
                    tracing::warn!("rds: feature metadata is not read: {e}");
                    Vec::new()
                })
            }
            None => Vec::new(),
        };

        let named = |slot_name: &str| -> Vec<(String, Node)> {
            obj.attr(slot_name).map_or_else(Vec::new, |l| {
                l.names()
                    .into_iter()
                    .zip(l.items().iter().map(|(_, n)| n.clone()))
                    .collect()
            })
        };
        let reductions = named("reductions");
        let obsm_src = reductions
            .iter()
            .filter_map(|(name, r)| {
                Some((
                    format!("X_{}", name.to_lowercase()),
                    r.attr("cell.embeddings")?.clone(),
                ))
            })
            .collect();
        // Loadings of reductions computed on the read assay only.
        let varm_src = reductions
            .iter()
            .filter(|(name, r)| {
                let used = str1(r.attr("assay.used"));
                let ok = used.as_deref().is_none_or(|a| a == assay_name);
                if !ok {
                    tracing::info!("rds: varm '{name}' is on assay {used:?}; skipped");
                }
                ok
            })
            .filter_map(|(name, r)| {
                Some((
                    format!("X_{}", name.to_lowercase()),
                    r.attr("feature.loadings")?.clone(),
                ))
            })
            .filter(|(_, n)| n.len() > 0)
            .collect();
        let graphs = named("graphs");
        let obs = ObsTable {
            index: order.iter().map(|&k| cells[k].clone()).collect(),
            columns: match meta {
                Some(meta) => meta_columns(meta, &cells, &order, &fetched)?,
                None => Vec::new(),
            },
        };
        Ok(Self {
            src,
            chunk_size,
            n_vars,
            x,
            layers,
            obs,
            var: VarTable {
                index: genes,
                columns: var_columns,
            },
            cells,
            row_of: Default::default(),
            obsm_src,
            varm_src,
            graphs,
            obsp: HashMap::new(),
        })
    }

    /// The X row of each of `n` cells named by `names` (a matrix's row or
    /// column names), or in object order when the matrix has no names.
    fn rows_for(&self, names: Option<Vec<String>>, n: usize) -> Result<Vec<usize>> {
        let names = names.unwrap_or_else(|| self.cells.clone());
        if names.len() != n || n != self.cells.len() {
            return Err(bad(format!(
                "{n} rows, but the object has {} cells",
                self.cells.len()
            )));
        }
        let row_of = self.row_of.get_or_init(|| {
            self.obs
                .index
                .iter()
                .enumerate()
                .map(|(row, c)| (c.clone(), row))
                .collect()
        });
        names
            .iter()
            .map(|c| {
                row_of
                    .get(c)
                    .copied()
                    .ok_or_else(|| bad(format!("cell '{c}' is not in the object")))
            })
            .collect()
    }

    /// Every reduction's cell embeddings, (n_obs, k) in X row order.
    fn read_obsm(&self) -> Result<Embeddings> {
        let embs: Vec<(&str, &Node)> = self.obsm_src.iter().map(|(k, n)| (k.as_str(), n)).collect();
        let fetched = fetch(&self.src, &embs.iter().map(|(_, n)| *n).collect::<Vec<_>>())?;
        let mut map = HashMap::new();
        for (name, n) in embs {
            let got = dense(n, &fetched).and_then(
                |RMatrix {
                     nrow,
                     ncol,
                     values: v,
                     rownames,
                 }| {
                    let rows = self.rows_for(rownames, nrow)?;
                    let mut data = vec![0.0; nrow * ncol];
                    for (i, &row) in rows.iter().enumerate() {
                        for c in 0..ncol {
                            data[row * ncol + c] = v[c * nrow + i];
                        }
                    }
                    Ok(DenseMatrix {
                        shape: (nrow, ncol),
                        data,
                    })
                },
            );
            match got {
                Ok(m) => {
                    map.insert(name.to_string(), m);
                }
                Err(e) => tracing::warn!("rds: skipping obsm '{name}': {e}"),
            }
        }
        Ok(Embeddings { map })
    }

    /// Feature loadings of the reductions computed on the read assay, on
    /// the full var axis by name: NaN where a gene has no loading, as
    /// Seurat's `Loadings()` covers only the features the reduction used.
    fn read_varm(&self) -> Result<Varm> {
        let loads: Vec<(&str, &Node)> =
            self.varm_src.iter().map(|(k, n)| (k.as_str(), n)).collect();
        let fetched = fetch(
            &self.src,
            &loads.iter().map(|(_, n)| *n).collect::<Vec<_>>(),
        )?;
        let var_pos: HashMap<&str, usize> = self
            .var
            .index
            .iter()
            .enumerate()
            .map(|(i, g)| (g.as_str(), i))
            .collect();
        let n_vars = self.var.index.len();
        let mut map = HashMap::new();
        for (name, n) in loads {
            let got = dense(n, &fetched).and_then(|RMatrix { nrow, ncol, values: v, rownames }| {
                let genes = match rownames {
                    Some(g) => g,
                    None if nrow == n_vars => self.var.index.clone(),
                    None => return Err(bad(format!("{nrow} unnamed loading rows"))),
                };
                let mut data = vec![f64::NAN; n_vars * ncol];
                let mut dropped = 0;
                for (i, g) in genes.iter().enumerate() {
                    let Some(&row) = var_pos.get(g.as_str()) else {
                        dropped += 1;
                        continue;
                    };
                    for c in 0..ncol {
                        data[row * ncol + c] = v[c * nrow + i];
                    }
                }
                if dropped > 0 {
                    tracing::warn!(
                        "rds: varm '{name}': {dropped} of {nrow} loading features are not in the assay"
                    );
                }
                Ok(DenseMatrix {
                    shape: (n_vars, ncol),
                    data,
                })
            });
            match got {
                Ok(m) => {
                    map.insert(name.to_string(), m);
                }
                Err(e) => tracing::warn!("rds: skipping varm '{name}': {e}"),
            }
        }
        Ok(Varm { map })
    }

    /// Every graph as CSR in X row order. A Graph is a dgCMatrix, so CSC:
    /// column c holds the edges into cell c. Transposing gives rows; both
    /// axes are then renumbered to X rows and each row's columns sorted.
    fn read_graphs(&self) -> Result<HashMap<String, SparseMatrixCSR>> {
        let mut want = Vec::new();
        for (_, g) in &self.graphs {
            for s in ["i", "p", "x"] {
                if let Some(n) = g.attr(s) {
                    want.push(n);
                }
            }
        }
        let fetched = fetch(&self.src, &want)?;
        let mut out = HashMap::new();
        for (name, g) in &self.graphs {
            match self.graph_csr(g, &fetched) {
                Ok(m) => {
                    out.insert(name.clone(), m);
                }
                Err(e) => tracing::warn!("rds: skipping graph '{name}': {e}"),
            }
        }
        Ok(out)
    }

    fn graph_csr(&self, g: &Node, f: &Fetched) -> Result<SparseMatrixCSR> {
        let dim = ints(slot(g, "Dim")?, f)?;
        let n = self.cells.len();
        if dim != [n as i32, n as i32] {
            return Err(bad(format!("graph is {dim:?}, expected [{n}, {n}]")));
        }
        let dn = slot(g, "Dimnames")?.items();
        let names = |k: usize| match dn.get(k).map(|(_, v)| &v.kind) {
            Some(Kind::Str(v)) => Some(v.iter().map(|s| s.clone().unwrap_or_default()).collect()),
            _ => None,
        };
        let src_row = self.rows_for(names(0), n)?;
        let src_col = self.rows_for(names(1), n)?;
        let (i, p, x) = (
            ints(slot(g, "i")?, f)?,
            ints(slot(g, "p")?, f)?,
            reals(slot(g, "x")?, f)?,
        );
        if p.len() != n + 1 || i.len() != x.len() || *p.last().unwrap() as usize != i.len() {
            return Err(bad("graph @i / @p / @x do not fit together".into()));
        }
        let mut counts = vec![0u64; n + 1];
        for &r in &i {
            counts[src_row[r as usize] + 1] += 1;
        }
        for k in 0..n {
            counts[k + 1] += counts[k];
        }
        let indptr = counts.clone();
        let mut next = counts;
        let mut entries = vec![(0u32, 0.0f64); i.len()];
        for c in 0..n {
            for t in p[c] as usize..p[c + 1] as usize {
                let row = src_row[i[t] as usize];
                entries[next[row] as usize] = (src_col[c] as u32, x[t]);
                next[row] += 1;
            }
        }
        for r in 0..n {
            entries[indptr[r] as usize..indptr[r + 1] as usize].sort_unstable_by_key(|e| e.0);
        }
        let (indices, data) = entries.into_iter().unzip();
        Ok(SparseMatrixCSR {
            shape: (n, n),
            indptr,
            indices,
            data: TypedVec::F64(data),
        })
    }
}

/// An R numeric matrix.
pub(super) struct RMatrix {
    pub(super) nrow: usize,
    pub(super) ncol: usize,
    /// Column-major, as R stores it.
    pub(super) values: Vec<f64>,
    pub(super) rownames: Option<Vec<String>>,
}

pub(super) fn dense(n: &Node, f: &Fetched) -> Result<RMatrix> {
    let dim = match n.attr("dim").map(|d| &d.kind) {
        Some(Kind::Int(d)) if d.len() == 2 => (d[0] as usize, d[1] as usize),
        _ => return Err(bad("matrix without a 2-D dim".into())),
    };
    let v = match &n.kind {
        Kind::Int(_) | Kind::Lazy { num: Num::Int, .. } => {
            ints(n, f)?.into_iter().map(f64::from).collect()
        }
        _ => reals(n, f)?,
    };
    if v.len() != dim.0 * dim.1 {
        return Err(bad(format!("matrix of {} values is not {dim:?}", v.len())));
    }
    let rownames = n.attr("dimnames").and_then(|dn| match dn.items().first() {
        Some((
            _,
            Node {
                kind: Kind::Str(v), ..
            },
        )) => Some(v.iter().map(|s| s.clone().unwrap_or_default()).collect()),
        _ => None,
    });
    Ok(RMatrix {
        nrow: dim.0,
        ncol: dim.1,
        values: v,
        rownames,
    })
}

/// The Seurat objects and SummarizedExperiments under `n`, each with its
/// path (`seus$Control`; empty for the root itself). Only plain lists are
/// descended into: a `.rda`'s saved variables, and lists of objects in them.
fn objects<'a>(n: &'a Node, path: &str, depth: usize, out: &mut Vec<(String, &'a Node)>) {
    if n.has_class("Seurat") || super::sce::is_se(n) {
        out.push((path.to_string(), n));
    } else if depth < 4 && n.class().is_empty() {
        let names = n.names();
        for (i, (tag, child)) in n.items().iter().enumerate() {
            let name = match tag.clone().or_else(|| names.get(i).cloned()) {
                Some(s) if !s.is_empty() => s,
                _ => (i + 1).to_string(),
            };
            let sep = if path.is_empty() { "" } else { "$" };
            objects(child, &format!("{path}{sep}{name}"), depth + 1, out);
        }
    }
}

/// The object to read: the one at path `object`, or with no path the only
/// one in the file. Several without a path is an error that lists them.
fn find_object<'a>(root: &'a Node, object: Option<&str>) -> Result<&'a Node> {
    let mut found = Vec::new();
    objects(root, "", 0, &mut found);
    let paths = || {
        let p: Vec<&str> = found.iter().map(|(p, _)| p.as_str()).collect();
        p.join(", ")
    };
    match (object, found.as_slice()) {
        (_, []) => Err(bad(format!(
            "not a Seurat object or SummarizedExperiment; the file holds {}",
            describe(root)
        ))),
        (Some(want), _) => found
            .iter()
            .find(|(p, _)| p == want)
            .map(|(_, n)| *n)
            .ok_or_else(|| bad(format!("no object '{want}' (have: {})", paths()))),
        (None, [(_, n)]) => Ok(n),
        (None, _) => Err(bad(format!(
            "the file holds {} objects ({}); name the one to read (--object)",
            found.len(),
            paths()
        ))),
    }
}

/// What a top-level object is, for the "not a Seurat object" error: its
/// class, or for a plain list its elements' names and classes.
pub(super) fn describe(n: &Node) -> String {
    let class = |n: &Node| match n.class().join("/") {
        c if c.is_empty() => kind_name(n).to_string(),
        c => c,
    };
    if !n.class().is_empty() || n.items().is_empty() {
        return format!("a {}", class(n));
    }
    let names = n.names();
    let shown: Vec<String> = n
        .items()
        .iter()
        .enumerate()
        .take(8)
        .map(|(i, (tag, v))| {
            let name = tag
                .clone()
                .or_else(|| names.get(i).cloned())
                .unwrap_or_default();
            format!("{name}: {}", class(v))
        })
        .collect();
    let more = n.items().len().saturating_sub(shown.len());
    format!(
        "a list of {} ({}{})",
        n.items().len(),
        shown.join(", "),
        if more > 0 {
            format!(", +{more} more")
        } else {
            String::new()
        }
    )
}

fn kind_name(n: &Node) -> &'static str {
    match &n.kind {
        Kind::Null => "NULL",
        Kind::Sym(_) => "symbol",
        Kind::Str(_) => "character vector",
        Kind::Int(_) | Kind::Lazy { num: Num::Int, .. } => "integer vector",
        Kind::Lgl(_) | Kind::Lazy { num: Num::Lgl, .. } => "logical vector",
        Kind::Real(_) | Kind::Lazy { num: Num::Real, .. } => "numeric vector",
        Kind::List(_) => "list",
        Kind::S4 => "S4 object",
        Kind::Other => "R object",
    }
}

/// The dgCMatrix parts `picked` of one layer, holding `rows` (object cells,
/// per part), as one matrix over `n_vars` genes.
pub(super) fn build_matrix(
    picked: &[(String, &Node)],
    rows: &[Vec<usize>],
    n_vars: usize,
    fetched: &Fetched,
) -> Result<Matrix> {
    let mut parts = Vec::new();
    let mut indptr = vec![0u64];
    for ((name, m), rows) in picked.iter().zip(rows) {
        let dim = ints(slot(m, "Dim")?, fetched)?;
        if dim.len() != 2 || dim[0] as usize != n_vars || dim[1] as usize != rows.len() {
            return Err(bad(format!(
                "layer '{name}' is {dim:?}, expected [{n_vars}, {}]",
                rows.len()
            )));
        }
        let p: Vec<u64> = ints(slot(m, "p")?, fetched)?
            .into_iter()
            .map(|v| v as u64)
            .collect();
        if p.len() != rows.len() + 1 {
            return Err(bad(format!("layer '{name}': @p has {} entries", p.len())));
        }
        let base = *indptr.last().unwrap();
        indptr.extend(p[1..].iter().map(|v| base + v));
        parts.push(Layer {
            i: slot(m, "i")?.clone(),
            x: slot(m, "x")?.clone(),
            p,
            row_offset: indptr.len() - 1 - rows.len(),
        });
    }
    Ok(Matrix { parts, indptr })
}

/// The assay's layers other than `x_layer`, by base name: a split layer
/// (`data.g1`, `data.g2`) is one name. Empty slots of a v3/v4 `Assay` (an
/// unscaled object's 0 x 0 `scale.data`) are not layers.
fn other_layers(a: &Node, x_layer: &str) -> Vec<String> {
    const KNOWN: [&str; 3] = ["counts", "scale.data", "data"];
    let names: Vec<String> = if a.has_class("Assay5") {
        a.attr("layers").map_or_else(Vec::new, |l| l.names())
    } else {
        KNOWN
            .iter()
            // An S4 dgCMatrix has no length of its own; a dense slot has
            // its values' length, 0 when empty.
            .filter(|n| {
                a.attr(n)
                    .is_some_and(|m| !m.is_null() && (m.has_class("dgCMatrix") || m.len() > 0))
            })
            .map(|n| n.to_string())
            .collect()
    };
    let mut out: Vec<String> = Vec::new();
    for n in names {
        let base = KNOWN
            .iter()
            .find(|b| n == **b || n.starts_with(&format!("{b}.")))
            .map_or(n.clone(), |b| b.to_string());
        if base != x_layer && !out.contains(&base) {
            out.push(base);
        }
    }
    out
}

/// The dgCMatrix layers named `layer`, or split as `layer.<group>`, in stream order.
fn pick_layers<'a>(a: &'a Node, layer: &str) -> Result<Vec<(String, &'a Node)>> {
    let picked: Vec<(String, &Node)> = if a.has_class("Assay5") {
        let layers = slot(a, "layers")?;
        let prefix = format!("{layer}.");
        layers
            .names()
            .into_iter()
            .zip(layers.items().iter().map(|(_, n)| n))
            .filter(|(n, _)| n == layer || n.starts_with(&prefix))
            .collect()
    } else if a.has_class("Assay") || a.has_class("SCTAssay") {
        // SCTAssay (SCTransform's output) extends Assay with the same slots;
        // an .rds records only the subclass name.
        match a.attr(layer) {
            Some(m) if !m.is_null() => vec![(layer.to_string(), m)],
            _ => Vec::new(),
        }
    } else {
        return Err(bad(format!(
            "assay class {:?} is not supported (Assay, SCTAssay or Assay5 only)",
            a.class()
        )));
    };
    if picked.is_empty() {
        return Err(bad(format!("assay has no '{layer}' layer")));
    }
    for (name, m) in &picked {
        if !m.has_class("dgCMatrix") {
            let what = match m.class() {
                c if c.is_empty() && m.attr("dim").is_some() => "a dense matrix".to_string(),
                c => format!("{c:?}"),
            };
            return Err(bad(format!(
                "layer '{name}' is {what}; only dgCMatrix layers are supported \
                 (on-disk BPCells layers live outside the .rds)"
            )));
        }
    }
    Ok(picked)
}

/// A LogMap (logical matrix, rows = names, one column per layer):
/// the row names and each column's membership.
fn logmap(m: &Node, f: &Fetched) -> Result<(Vec<String>, Membership)> {
    let dn = m
        .attr("dimnames")
        .ok_or_else(|| bad("LogMap without dimnames".into()))?
        .items();
    let strs = |k: usize| -> Vec<String> {
        match dn.get(k).map(|(_, n)| &n.kind) {
            Some(Kind::Str(v)) => v.iter().map(|s| s.clone().unwrap_or_default()).collect(),
            _ => Vec::new(),
        }
    };
    let (rows, cols) = (strs(0), strs(1));
    let v = ints(m, f)?;
    if v.len() != rows.len() * cols.len() {
        return Err(bad("LogMap size does not match its dimnames".into()));
    }
    let member = cols
        .into_iter()
        .enumerate()
        .map(|(j, c)| {
            (
                c,
                v[j * rows.len()..(j + 1) * rows.len()]
                    .iter()
                    .map(|&b| b == 1)
                    .collect(),
            )
        })
        .collect();
    Ok((rows, member))
}

/// meta.data columns, reordered to X's row order. Columns of a type with no
/// equivalent (lists, complex, ...) are skipped with a warning.
pub(super) fn meta_columns(
    meta: &Node,
    cells: &[String],
    order: &[usize],
    f: &Fetched,
) -> Result<Vec<Column>> {
    if let Some(Kind::Str(rn)) = meta.attr("row.names").map(|n| &n.kind) {
        if rn.len() != cells.len() || rn.iter().zip(cells).any(|(a, b)| a.as_deref() != Some(b)) {
            return Err(bad("meta.data rows are not the object's cells".into()));
        }
    }
    let mut out = Vec::new();
    for (name, (_, c)) in meta.names().into_iter().zip(meta.items()) {
        if c.len() != cells.len() {
            tracing::warn!(column = %name, "rds: meta.data column has the wrong length; skipped");
            continue;
        }
        let pick = |v: &[i32]| -> Vec<i32> { order.iter().map(|&k| v[k]).collect() };
        let col = match &c.kind {
            _ if c.has_class("factor") => {
                let levels = match c.attr("levels").map(|l| &l.kind) {
                    Some(Kind::Str(l)) => l.iter().map(|s| s.clone().unwrap_or_default()).collect(),
                    _ => Vec::new(),
                };
                let codes = pick(&ints(c, f)?);
                let missing: Vec<bool> = codes.iter().map(|&v| v == NA_INT).collect();
                let codes = codes
                    .iter()
                    .map(|&v| if v == NA_INT { 0 } else { (v - 1) as u32 })
                    .collect();
                let ordered = c.has_class("ordered");
                Column::with_missing(
                    name,
                    ColumnData::Categorical {
                        codes,
                        levels,
                        ordered,
                        level_type: crate::ir::LevelType::Str,
                    },
                    missing,
                )
            }
            Kind::Int(_) | Kind::Lazy { num: Num::Int, .. } => {
                let v = pick(&ints(c, f)?);
                let missing: Vec<bool> = v.iter().map(|&x| x == NA_INT).collect();
                let v = v
                    .into_iter()
                    .map(|x| if x == NA_INT { 0 } else { x })
                    .collect();
                Column::with_missing(name, ColumnData::Int(v), missing)
            }
            Kind::Lgl(_) | Kind::Lazy { num: Num::Lgl, .. } => {
                let v = pick(&ints(c, f)?);
                let missing: Vec<bool> = v.iter().map(|&x| x == NA_INT).collect();
                Column::with_missing(
                    name,
                    ColumnData::Bool(v.iter().map(|&x| x == 1).collect()),
                    missing,
                )
            }
            Kind::Real(_) | Kind::Lazy { num: Num::Real, .. } => {
                let all = reals(c, f)?;
                let v: Vec<f64> = order.iter().map(|&k| all[k]).collect();
                let missing: Vec<bool> = v.iter().map(|&x| is_na_real(x)).collect();
                Column::with_missing(name, ColumnData::Float(v), missing)
            }
            Kind::Str(s) => {
                let v: Vec<Option<String>> = order.iter().map(|&k| s[k].clone()).collect();
                let missing: Vec<bool> = v.iter().map(Option::is_none).collect();
                let v = v.into_iter().map(Option::unwrap_or_default).collect();
                Column::with_missing(name, ColumnData::String(v), missing)
            }
            _ => {
                tracing::warn!(column = %name, "rds: unsupported meta.data column type; skipped");
                continue;
            }
        };
        out.push(col);
    }
    Ok(out)
}

/// R's NA_real_ is a NaN with low word 1954; other NaNs are values.
fn is_na_real(x: f64) -> bool {
    x.is_nan() && (x.to_bits() & 0xFFFF_FFFF) == 1954
}

/// Read the lazy vectors among `nodes` in one forward pass.
pub(super) fn fetch(src: &Source, nodes: &[&Node]) -> Result<Fetched> {
    let mut lazy: Vec<(u64, u64)> = nodes
        .iter()
        .filter_map(|n| match n.kind {
            Kind::Lazy { num, offset, len } => Some((offset, len * num.width())),
            _ => None,
        })
        .collect();
    lazy.sort_unstable();
    lazy.dedup();
    let mut out = HashMap::new();
    if lazy.is_empty() {
        return Ok(out);
    }
    if src.indexed() {
        use rayon::prelude::*;
        return super::gz::pool().install(|| {
            lazy.into_par_iter()
                .map(|(offset, bytes)| Ok((offset, src.bytes_at(offset, bytes as usize)?)))
                .collect()
        });
    }
    let mut xdr = src.stream_at(0)?;
    for (offset, bytes) in lazy {
        xdr.seek_to(offset)?;
        out.insert(offset, xdr.bytes(bytes as usize)?);
    }
    Ok(out)
}

pub(super) fn ints(n: &Node, f: &Fetched) -> Result<Vec<i32>> {
    match &n.kind {
        Kind::Int(v) | Kind::Lgl(v) => Ok(v.clone()),
        Kind::Lazy {
            num: Num::Int | Num::Lgl,
            offset,
            ..
        } => {
            let raw = f
                .get(offset)
                .ok_or_else(|| bad("vector was not fetched".into()))?;
            Ok(be_i32s(raw))
        }
        _ => Err(bad("expected an integer vector".into())),
    }
}

pub(super) fn reals(n: &Node, f: &Fetched) -> Result<Vec<f64>> {
    match &n.kind {
        Kind::Real(v) => Ok(v.clone()),
        Kind::Lazy {
            num: Num::Real,
            offset,
            ..
        } => {
            let raw = f
                .get(offset)
                .ok_or_else(|| bad("vector was not fetched".into()))?;
            Ok(be_f64s(raw))
        }
        _ => Err(bad("expected a double vector".into())),
    }
}

pub(super) fn slot<'a>(n: &'a Node, name: &str) -> Result<&'a Node> {
    n.attr(name)
        .ok_or_else(|| bad(format!("missing slot @{name} on {:?}", n.class())))
}

pub(super) fn str1(n: Option<&Node>) -> Option<String> {
    match &n?.kind {
        Kind::Str(v) => v.first().cloned().flatten(),
        _ => None,
    }
}

pub(super) fn bad(msg: String) -> ScxError {
    ScxError::InvalidFormat(format!("rds: {msg}"))
}

/// Forward-only X scan: per layer, `i` is buffered whole (it precedes `x` in
/// the stream), then `x` is read chunk by chunk.
// TODO: `i` costs 4 bytes per nonzero of the largest layer; spill it to a
// temp file if that ever outgrows RAM at atlas scale.
struct Scan {
    src: Source,
    xdr: Option<Xdr<Box<dyn Read + Send>>>,
    layer: usize,
    row: usize,
    started: bool,
    i: Vec<u32>,
    x_small: Option<Vec<f64>>,
}

impl Scan {
    /// The stream at `offset`: a fresh reader with an index, else the
    /// current one moved forward (or a new one from the start).
    fn xdr_at(&mut self, offset: u64) -> Result<&mut Xdr<Box<dyn Read + Send>>> {
        let reuse = !self.src.indexed() && self.xdr.as_ref().is_some_and(|x| x.pos <= offset);
        if !reuse {
            self.xdr = Some(self.src.stream_at(offset)?);
        }
        let x = self.xdr.as_mut().unwrap();
        x.seek_to(offset)?;
        Ok(x)
    }

    /// The stream where `start_layer` left it, at the layer's `@x`.
    fn xdr(&mut self) -> Result<&mut Xdr<Box<dyn Read + Send>>> {
        self.xdr
            .as_mut()
            .ok_or_else(|| bad("@x read before its layer started".into()))
    }

    fn start_layer(&mut self, l: &Layer) -> Result<()> {
        let nnz = *l.p.last().unwrap() as usize;
        let i: Vec<u32> = match &l.i.kind {
            Kind::Int(v) => v.iter().map(|&v| v as u32).collect(),
            Kind::Lazy {
                num: Num::Int,
                offset,
                len,
            } if self.src.indexed() => {
                use rayon::prelude::*;
                let raw = self.src.bytes_at(*offset, *len as usize * 4)?;
                super::gz::pool().install(|| {
                    raw.par_chunks_exact(4)
                        .map(|b| u32::from_be_bytes(b.try_into().unwrap()))
                        .collect()
                })
            }
            Kind::Lazy {
                num: Num::Int,
                offset,
                len,
            } => self
                .xdr_at(*offset)?
                .ints(*len as usize)?
                .into_iter()
                .map(|v| v as u32)
                .collect(),
            _ => return Err(bad("@i is not an integer vector".into())),
        };
        if i.len() != nnz || l.x.len() != nnz {
            return Err(bad("@i / @x lengths do not match @p".into()));
        }
        self.i = i;
        self.x_small = match &l.x.kind {
            Kind::Real(v) => Some(v.clone()),
            Kind::Lazy {
                num: Num::Real,
                offset,
                ..
            } => {
                self.xdr_at(*offset)?;
                None
            }
            _ => return Err(bad("@x is not a double vector".into())),
        };
        Ok(())
    }

    fn next_chunk(
        &mut self,
        layers: &[Layer],
        n_vars: usize,
        chunk: usize,
    ) -> Option<Result<MatrixChunk>> {
        loop {
            let l = layers.get(self.layer)?;
            let n_rows = l.p.len() - 1;
            if self.row >= n_rows {
                self.layer += 1;
                self.row = 0;
                self.started = false;
                continue;
            }
            if !self.started {
                self.started = true;
                if let Err(e) = self.start_layer(l) {
                    return Some(Err(e));
                }
            }
            let (a, b) = (self.row, (self.row + chunk.max(1)).min(n_rows));
            let (lo, hi) = (l.p[a] as usize, l.p[b] as usize);
            let data = match &self.x_small {
                Some(x) => Ok(x[lo..hi].to_vec()),
                None => self.xdr().and_then(|x| x.reals(hi - lo)),
            };
            let data = match data {
                Ok(d) => d,
                Err(e) => return Some(Err(e)),
            };
            self.row = b;
            return Some(Ok(MatrixChunk {
                row_offset: l.row_offset + a,
                nrows: b - a,
                data: SparseMatrixCSR {
                    shape: (b - a, n_vars),
                    indptr: l.p[a..=b].iter().map(|v| v - l.p[a]).collect(),
                    indices: self.i[lo..hi].to_vec(),
                    data: TypedVec::F64(data),
                },
            }));
        }
    }
}

#[async_trait]
impl DatasetReader for RdsReader {
    fn shape(&self) -> (usize, usize) {
        (self.x.indptr.len() - 1, self.n_vars)
    }

    fn dtype(&self) -> DataType {
        DataType::F64 // dgCMatrix @x is always double
    }

    async fn obs(&mut self) -> Result<ObsTable> {
        Ok(self.obs.clone())
    }

    async fn var(&mut self) -> Result<VarTable> {
        Ok(self.var.clone())
    }

    async fn obsm(&mut self) -> Result<Embeddings> {
        self.read_obsm()
    }

    async fn varm(&mut self) -> Result<Varm> {
        self.read_varm()
    }

    async fn obsp_metas(&mut self) -> Result<Vec<SparseMatrixMeta>> {
        if self.obsp.is_empty() && !self.graphs.is_empty() {
            self.obsp = self.read_graphs()?;
        }
        // Stream order, so the output does not depend on hashing.
        Ok(self
            .graphs
            .iter()
            .filter_map(|(name, _)| {
                let m = self.obsp.get(name)?;
                Some(SparseMatrixMeta {
                    name: name.clone(),
                    shape: m.shape,
                    indptr: m.indptr.clone(),
                })
            })
            .collect())
    }

    fn obsp_stream<'a>(&'a self, meta: &'a SparseMatrixMeta, chunk_size: usize) -> ChunkStream<'a> {
        let Some(m) = self.obsp.get(&meta.name) else {
            return crate::stream::error_stream(format!(
                "rds: obsp '{}' was not listed by obsp_metas",
                meta.name
            ));
        };
        row_chunks(m.shape.0, chunk_size, move |r| {
            let (lo, hi) = (m.indptr[r.start] as usize, m.indptr[r.end] as usize);
            let TypedVec::F64(x) = &m.data else {
                unreachable!("graphs are read as f64")
            };
            Ok(MatrixChunk {
                row_offset: r.start,
                nrows: r.len(),
                data: SparseMatrixCSR {
                    shape: (r.len(), m.shape.1),
                    indptr: m.indptr[r.start..=r.end]
                        .iter()
                        .map(|v| v - lo as u64)
                        .collect(),
                    indices: m.indices[lo..hi].to_vec(),
                    data: TypedVec::F64(x[lo..hi].to_vec()),
                },
            })
        })
    }

    fn x_indptr(&self) -> &[u64] {
        &self.x.indptr
    }

    fn x_stream(&mut self) -> ChunkStream<'_> {
        scan_stream(&self.src, &self.x.parts, self.n_vars, self.chunk_size)
    }

    async fn layer_metas(&mut self) -> Result<Vec<SparseMatrixMeta>> {
        let n_obs = self.x.indptr.len() - 1;
        Ok(self
            .layers
            .iter()
            .map(|(name, m)| SparseMatrixMeta {
                name: name.clone(),
                shape: (n_obs, self.n_vars),
                indptr: m.indptr.clone(),
            })
            .collect())
    }

    /// X is stored by cell, but one forward pass can still collect whole
    /// genes: it keeps only the nonzeros of the genes in `ranges` and emits
    /// them once the pass is done. Memory is 12 bytes per kept nonzero
    /// (freed chunk by chunk as they are consumed) plus the `@i` buffer a
    /// row stream also holds; split the genes across calls to bound it.
    fn x_stream_cols(&mut self, ranges: Vec<Range<usize>>) -> ChunkStream<'_> {
        let (n_obs, n_vars) = self.shape();
        let ranges = normalize_ranges(ranges);
        let mut gathered: Option<(Vec<u32>, Vec<PartCols>)> = None;
        let (src, parts) = (&self.src, &self.x.parts);
        row_range_chunks(n_vars, ranges.clone(), self.chunk_size, move |cols| {
            if gathered.is_none() {
                let pool = super::gz::pool();
                gathered = Some(pool.install(|| gather_genes(src, parts, n_vars, &ranges))?);
            }
            let (pos, parts) = gathered.as_ref().unwrap();
            let mut indptr = vec![0u64];
            let (mut indices, mut data) = (Vec::new(), Vec::new());
            for g in cols.clone() {
                let k = pos[g] as usize;
                // A gene's cells: each part's, parts in X row order.
                for pc in parts {
                    let r = pc.indptr[k] as usize..pc.indptr[k + 1] as usize;
                    indices.extend_from_slice(&pc.rows[r.clone()]);
                    data.extend_from_slice(&pc.vals[r]);
                }
                indptr.push(indices.len() as u64);
            }
            Ok(MatrixChunk {
                row_offset: cols.start,
                nrows: cols.len(),
                data: SparseMatrixCSR {
                    shape: (cols.len(), n_obs),
                    indptr,
                    indices,
                    data: TypedVec::F64(data),
                },
            })
        })
    }

    fn layer_stream<'a>(
        &'a self,
        meta: &'a SparseMatrixMeta,
        chunk_size: usize,
    ) -> ChunkStream<'a> {
        match self.layers.iter().find(|(n, _)| *n == meta.name) {
            Some((_, m)) => scan_stream(&self.src, &m.parts, self.n_vars, chunk_size),
            None => crate::stream::error_stream(format!(
                "rds: layer '{}' was not listed by layer_metas",
                meta.name
            )),
        }
    }
}

/// The selected genes of one part, as CSR (selected genes x X rows).
struct PartCols {
    indptr: Vec<u64>,
    rows: Vec<u32>,
    vals: Vec<f64>,
}

/// Where threads write disjoint slots of a part's `rows` / `vals`.
#[derive(Clone, Copy)]
struct Slots(*mut u32, *mut f64);
// SAFETY: shared only while each thread writes its own, disjoint slots.
unsafe impl Send for Slots {}
unsafe impl Sync for Slots {}

/// The genes of `ranges` (normalized, within `n_vars`) in one forward pass
/// over `parts`: each gene's position among the selected (`u32::MAX` when
/// not selected), and per part their nonzeros by gene.
///
/// A counting-sort transpose: `@i` gives each gene's count, so each gene's
/// slots are known up front; `@x` is then read in blocks, and each block's
/// cells are split between threads, which write disjoint slots (offsets
/// from per-thread counts), keeping cells ascending within a gene.
fn gather_genes(
    src: &Source,
    parts: &[Layer],
    n_vars: usize,
    ranges: &[Range<usize>],
) -> Result<(Vec<u32>, Vec<PartCols>)> {
    use rayon::prelude::*;
    const NONE: u32 = u32::MAX;
    /// Nonzeros of `@x` read per block.
    const BLOCK_NNZ: u64 = 8 << 20;

    let mut pos = vec![NONE; n_vars];
    let mut n = 0usize;
    for g in ranges.iter().flat_map(|r| r.clone()) {
        pos[g] = n as u32;
        n += 1;
    }
    let mut scan = Scan {
        src: src.clone(),
        xdr: None,
        layer: 0,
        row: 0,
        started: false,
        i: Vec::new(),
        x_small: None,
    };
    let mut out = Vec::with_capacity(parts.len());
    for l in parts {
        scan.start_layer(l)?;
        let i = std::mem::take(&mut scan.i);
        if i.par_iter().any(|&g| g as usize >= n_vars) {
            return Err(bad(format!(
                "@i holds a gene index past the {n_vars} genes"
            )));
        }
        let pos = &pos;
        let counts = i
            .par_chunks(1 << 20)
            .fold(
                || vec![0u64; n],
                |mut c, ch| {
                    for &g in ch {
                        let s = pos[g as usize];
                        if s != NONE {
                            c[s as usize] += 1;
                        }
                    }
                    c
                },
            )
            .reduce(
                || vec![0u64; n],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                    a
                },
            );
        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0u64);
        for c in &counts {
            indptr.push(indptr.last().unwrap() + c);
        }
        let kept = indptr[n] as usize;
        let mut rows: Vec<u32> = Vec::with_capacity(kept);
        let mut vals: Vec<f64> = Vec::with_capacity(kept);
        let slots = Slots(rows.as_mut_ptr(), vals.as_mut_ptr());
        // Next free slot of each gene.
        let mut next: Vec<u64> = indptr[..n].to_vec();

        let (p, i) = (&l.p, &i);
        let n_rows = p.len() - 1;
        let threads = rayon::current_num_threads().max(1);
        let mut a = 0;
        while a < n_rows {
            let b = (p.partition_point(|&q| q <= p[a] + BLOCK_NNZ) - 1).clamp(a + 1, n_rows);
            let (lo, hi) = (p[a] as usize, p[b] as usize);
            let x: Vec<u8> = match (&scan.x_small, &l.x.kind) {
                (Some(x), _) => x[lo..hi].iter().flat_map(|v| v.to_be_bytes()).collect(),
                // Straight from the index: one parallel read per block.
                (None, Kind::Lazy { offset, .. }) if src.indexed() => {
                    src.bytes_at(offset + lo as u64 * 8, (hi - lo) * 8)?
                }
                (None, _) => scan.xdr()?.bytes((hi - lo) * 8)?,
            };
            let mut cuts: Vec<usize> = (0..=threads).map(|k| a + (b - a) * k / threads).collect();
            cuts.dedup();
            let pieces: Vec<(usize, usize)> = cuts.windows(2).map(|w| (w[0], w[1])).collect();
            let piece_counts: Vec<Vec<u64>> = pieces
                .par_iter()
                .map(|&(c0, c1)| {
                    let mut c = vec![0u64; n];
                    for &g in &i[p[c0] as usize..p[c1] as usize] {
                        let s = pos[g as usize];
                        if s != NONE {
                            c[s as usize] += 1;
                        }
                    }
                    c
                })
                .collect();
            let mut starts: Vec<Vec<u64>> = Vec::with_capacity(pieces.len());
            for c in &piece_counts {
                starts.push(next.clone());
                next.iter_mut().zip(c).for_each(|(s, k)| *s += k);
            }
            let x = &x;
            pieces
                .par_iter()
                .zip(starts.par_iter_mut())
                .for_each(|(&(c0, c1), st)| {
                    let s = slots;
                    for c in c0..c1 {
                        let row = (l.row_offset + c) as u32;
                        for t in p[c] as usize..p[c + 1] as usize {
                            let g = pos[i[t] as usize];
                            if g == NONE {
                                continue;
                            }
                            let k = st[g as usize] as usize;
                            st[g as usize] += 1;
                            let at = (t - lo) * 8;
                            let v = f64::from_be_bytes(x[at..at + 8].try_into().unwrap());
                            // SAFETY: k lies in this piece's slots for gene g
                            // (counted from the same cells), which no other
                            // piece writes, and below `kept`.
                            unsafe {
                                *s.0.add(k) = row;
                                *s.1.add(k) = v;
                            }
                        }
                    }
                });
            a = b;
        }
        // Every slot was written exactly once.
        assert_eq!(
            next[..],
            indptr[1..],
            "rds: gene transpose left slots unfilled"
        );
        // SAFETY: slots 0..kept were all written above.
        unsafe {
            rows.set_len(kept);
            vals.set_len(kept);
        }
        out.push(PartCols { indptr, rows, vals });
    }
    Ok((pos, out))
}

/// Row chunks of a matrix's `parts`, read forward through the stream.
fn scan_stream<'a>(
    src: &Source,
    parts: &'a [Layer],
    n_vars: usize,
    chunk: usize,
) -> ChunkStream<'a> {
    let mut scan = Scan {
        src: src.clone(),
        xdr: None,
        layer: 0,
        row: 0,
        started: false,
        i: Vec::new(),
        x_small: None,
    };
    let mut failed = false;
    Box::pin(stream::iter(std::iter::from_fn(move || {
        if failed {
            return None;
        }
        let next = scan.next_chunk(parts, n_vars, chunk);
        failed = matches!(next, Some(Err(_)));
        next
    })))
}
