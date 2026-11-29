#!/usr/bin/env python3
"""Write tests/fixtures/tiny/: one 6-cell x 5-gene dataset in every input format.

    expected.json           the dataset itself; tests compare readers against it
    tiny.h5ad               anndata: CSR X, int counts layer, every obs encoding
                            (categorical with NA, nullable int/bool, string, ...),
                            obsm, varm, obsp, nested uns with arrays and bools
    tiny_dense.h5ad         X stored dense, nothing else
    tiny_10x.h5             Cell Ranger v3 HDF5 (counts)
    tiny_mtx/               Cell Ranger v3 MatrixMarket directory (counts, gzipped)
    tiny_v4.h5seurat        SeuratDisk v3/v4 layout: dgCMatrix counts + data
    tiny_v5_bpcells.h5seurat
                            Seurat v5 layout; this script writes names and
                            metadata, scripts/make_tiny_fixtures_bpcells.R adds
                            the BPCells-encoded counts matrix
    tiny_v5.h5seurat        Seurat v5 layout with dgCMatrix assays/RNA/layers/counts
    tiny_edge.h5ad          fidelity edge cases (expected.json "edge"): int X,
                            ordered categorical, int64 beyond i32, nullable
                            string with NA, non-ASCII level, duplicate var
                            names, a dense and a CSC layer
    tiny_edge.zarr          the same AnnData as a Zarr v3 store
    tiny_raw_gzip.h5ad, tiny_raw_unsorted_gzip.h5ad  tiny_raw, gzip and f32
                            (unsorted: each row's indices reversed)
    tiny_raw.h5ad           normalised CSR X with the counts in raw.X, no
                            counts layer (the common scanpy layout)
    tiny_raw_subset.h5ad    X keeps genes 0-3, raw.X keeps all 5 genes (raw
                            frozen before gene filtering)
    tiny_legacy.h5ad        the anndata < 0.7 layout (scanpy's pbmc3k files):
                            compound obs/var/obsm/varm, an h5sparse CSR X,
                            categorical levels in uns/<col>_categories, the
                            graph in uns/neighbors
    tiny_legacy_vlen.h5ad   the same with variable-length string fields
                            (scvelo's dentategyrus and pancreas files)
    tiny.h5mu               MuData (written by mudata): modality rna (CSR
                            counts) and prot (the ADT counts, dense)

tiny_v4.h5seurat also carries a second assay (ADT, 2 features x 6 cells) that
an RNA-only conversion drops.

Row 1 has no counts and gene 2 is expressed in one cell only, so empty rows
and sparse columns are always exercised.

The H5Seurat files are written by hand (h5py) following SeuratDisk's
SaveH5Seurat layout, as in prepare_h5seurat_test.R: SeuratDisk itself no
longer installs alongside Seurat 5.

Deterministic: rerunning produces the same data.

usage: pixi run -e py make-tiny-fixtures
"""

import gzip
import json
import shutil
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests/fixtures/tiny"

COUNTS = np.array(
    [
        [1, 0, 0, 2, 0],
        [0, 0, 0, 0, 0],
        [0, 3, 0, 0, 4],
        [5, 0, 6, 0, 0],
        [0, 0, 0, 0, 7],
        [8, 9, 0, 0, 0],
    ],
    dtype=np.int32,
)
X = (COUNTS * 0.5).astype(np.float32)  # stands in for normalised data
CELLS = [f"cell{i}" for i in range(6)]
GENES = [f"gene{j}" for j in range(5)]
SYMBOLS = ["CD3E", "MS4A1", "NKG7", "LYZ", "GNLY"]

CELL_TYPE = ["B", "T", None, "B", "NK", "T"]  # None = NA
CELL_TYPE_LEVELS = ["B", "NK", "T"]
BATCH = [1, None, 2, 2, 1, None]  # nullable int
FLAG = [True, None, False, True, None, False]  # nullable bool
SCORE = [0.5, 1.5, float("nan"), -2.0, 0.0, 3.25]
IS_DOUBLET = [False, False, True, False, False, False]
DONOR = ["d0", "d1", "d0", "d1", "d0", "d1"]  # plain strings
N_COUNTS = COUNTS.sum(axis=1).tolist()

PCA = np.arange(12, dtype=np.float32).reshape(6, 2) / 10
PCS = np.arange(10, dtype=np.float32).reshape(5, 2) / 10
CONN = sp.csr_matrix(
    ([1.0, 0.5, 0.5, 1.0], ([0, 2, 3, 5], [3, 5, 0, 2])), shape=(6, 6), dtype=np.float32
)


# tiny_edge.h5ad
STAGE = ["late", "early", "mid", "early", "late", None]
STAGE_LEVELS = ["early", "mid", "late"]  # ordered
BIG = [0, 1, 2**31, -(2**31) - 1, 2**40, 5]  # int64; 3 values overflow i32
NOTE = ["a", None, "b", "c", None, "d"]  # pandas nullable string
LABEL = ["CD4⁺ T", "B", "CD4⁺ T", "B", "B", "CD4⁺ T"]  # non-ASCII level
EDGE_GENES = ["gene0", "gene1", "gene1", "gene3", "gene4"]  # duplicate name
ADT = np.array([[3, 0, 1, 0, 2, 0], [0, 4, 0, 0, 1, 7]], dtype=np.int32)  # features x cells
ADT_FEATURES = ["CD3", "CD19"]


def write_expected():
    nan_to_none = lambda xs: [None if isinstance(x, float) and np.isnan(x) else x for x in xs]
    expected = {
        "n_obs": 6,
        "n_vars": 5,
        "obs_names": CELLS,
        "var_names": GENES,
        "X": X.tolist(),
        "counts": COUNTS.tolist(),
        "obs": {
            "cell_type": {"type": "categorical", "levels": CELL_TYPE_LEVELS, "values": CELL_TYPE},
            "batch": {"type": "int", "values": BATCH},
            "flag": {"type": "bool", "values": FLAG},
            "score": {"type": "float", "values": nan_to_none(SCORE)},
            "is_doublet": {"type": "bool", "values": IS_DOUBLET},
            "donor": {"type": "string", "values": DONOR},
            "n_counts": {"type": "int", "values": N_COUNTS},
        },
        "var": {"gene_symbol": {"type": "string", "values": SYMBOLS}},
        "obsm": {"X_pca": PCA.tolist()},
        "varm": {"PCs": PCS.tolist()},
        "obsp": {"connectivities": CONN.toarray().tolist()},
        "uns": {
            "title": "tiny",
            "n_pcs": 2,
            "params": {"resolution": 0.5, "use_raw": False},
            "colors": ["red", "blue"],
            "weights": [0.25, 0.75],
        },
        "adt": {"features": ADT_FEATURES, "counts": ADT.T.tolist()},
        "edge": {
            "X": COUNTS.tolist(),
            "var_names": EDGE_GENES,
            "obs": {
                "stage": {"type": "categorical", "ordered": True, "levels": STAGE_LEVELS, "values": STAGE},
                "big": {"type": "int64", "values": BIG},
                "note": {"type": "string", "values": NOTE},
                "label": {"type": "categorical", "levels": ["B", "CD4⁺ T"], "values": LABEL},
            },
            "layers": {"dense": X.tolist(), "csc": X.tolist()},
        },
    }
    (OUT / "expected.json").write_text(
        json.dumps(expected, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def write_h5ad():
    obs = pd.DataFrame(index=CELLS)
    obs["cell_type"] = pd.Categorical(CELL_TYPE, categories=CELL_TYPE_LEVELS)
    obs["batch"] = pd.array(BATCH, dtype="Int32")
    obs["flag"] = pd.array(FLAG, dtype="boolean")
    obs["score"] = np.array(SCORE)
    obs["is_doublet"] = np.array(IS_DOUBLET)
    obs["donor"] = np.array(DONOR, dtype=object)
    obs["n_counts"] = np.array(N_COUNTS, dtype=np.int32)
    var = pd.DataFrame(index=GENES)
    var["gene_symbol"] = np.array(SYMBOLS, dtype=object)

    a = ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=var)
    a.layers["counts"] = sp.csr_matrix(COUNTS)
    a.obsm["X_pca"] = PCA
    a.varm["PCs"] = PCS
    a.obsp["connectivities"] = CONN
    a.uns["title"] = "tiny"
    a.uns["n_pcs"] = 2
    a.uns["params"] = {"resolution": 0.5, "use_raw": False}
    a.uns["colors"] = np.array(["red", "blue"], dtype=object)
    a.uns["weights"] = np.array([0.25, 0.75])
    a.write_h5ad(OUT / "tiny.h5ad")

    ad.AnnData(X=X, obs=pd.DataFrame(index=CELLS), var=pd.DataFrame(index=GENES)).write_h5ad(
        OUT / "tiny_dense.h5ad"
    )


def write_raw_h5ad():
    var = pd.DataFrame(index=GENES)
    a = ad.AnnData(X=sp.csr_matrix(COUNTS.astype(np.float32)), obs=pd.DataFrame(index=CELLS), var=var)
    a.raw = a
    a.X = sp.csr_matrix(X)
    a.write_h5ad(OUT / "tiny_raw.h5ad")

    a = a[:, :4].copy()  # raw keeps all 5 genes
    a.write_h5ad(OUT / "tiny_raw_subset.h5ad")


def write_raw_gzip_h5ad():
    """tiny_raw with gzip and float32 X: scx copies X and raw.X into a
    dgCMatrix h5seurat as stored. The _unsorted twin has each row's indices
    reversed, so it must fall back to streaming, which sorts them."""
    def tiny_raw(order):
        def csr(m):
            m = sp.csr_matrix(m)
            for r in range(m.shape[0]):
                a, b = m.indptr[r], m.indptr[r + 1]
                m.indices[a:b], m.data[a:b] = m.indices[a:b][order], m.data[a:b][order]
            m.has_sorted_indices = False  # else scipy may re-sort on write
            return m
        a = ad.AnnData(X=csr(COUNTS.astype(np.float32)), obs=pd.DataFrame(index=CELLS), var=pd.DataFrame(index=GENES))
        a.raw = a
        a.X = csr(X.astype(np.float32))
        return a
    tiny_raw(slice(None)).write_h5ad(OUT / "tiny_raw_gzip.h5ad", compression="gzip")
    tiny_raw(slice(None, None, -1)).write_h5ad(OUT / "tiny_raw_unsorted_gzip.h5ad", compression="gzip")


def write_edge_h5ad():
    obs = pd.DataFrame(index=CELLS)
    obs["stage"] = pd.Categorical(STAGE, categories=STAGE_LEVELS, ordered=True)
    obs["big"] = np.array(BIG, dtype=np.int64)
    obs["note"] = pd.array(NOTE, dtype="string")
    obs["label"] = pd.Categorical(LABEL)
    a = ad.AnnData(X=sp.csr_matrix(COUNTS), obs=obs, var=pd.DataFrame(index=EDGE_GENES))
    a.layers["dense"] = X
    a.layers["csc"] = sp.csc_matrix(X)
    ad.settings.allow_write_nullable_strings = True  # else "note" becomes categorical
    a.write_h5ad(OUT / "tiny_edge.h5ad", convert_strings_to_categoricals=False)
    shutil.rmtree(OUT / "tiny_edge.zarr", ignore_errors=True)
    a.write_zarr(OUT / "tiny_edge.zarr", convert_strings_to_categoricals=False)


def write_legacy_h5ad(name="tiny_legacy.h5ad", vlen=False):
    """The anndata < 0.7 layout, written with h5py as that anndata did.
    `vlen` stores the strings as h5py `object` (variable-length) fields, as in
    scvelo's dentategyrus and pancreas files."""
    gz = dict(compression="gzip")
    if vlen:
        S = lambda xs: np.array(list(xs), dtype=h5py.string_dtype())
    else:
        S = lambda xs: np.array([x.encode() for x in xs])  # fixed-length bytes
    with h5py.File(OUT / name, "w") as f:
        x = sp.csr_matrix(X)
        g = f.create_group("X")
        g.attrs["h5sparse_format"] = "csr"
        g.attrs["h5sparse_shape"] = np.array(x.shape)
        for k in ["data", "indices", "indptr"]:
            g.create_dataset(k, data=getattr(x, k), **gz)
        codes = np.array(
            [-1 if c is None else CELL_TYPE_LEVELS.index(c) for c in CELL_TYPE], dtype=np.int8
        )
        obs = np.rec.fromarrays(
            [S(CELLS), codes, np.array(SCORE, np.float32), np.array(IS_DOUBLET),
             S(DONOR), np.array(N_COUNTS, np.int64)],
            names=["index", "cell_type", "score", "is_doublet", "donor", "n_counts"],
        )
        var = np.rec.fromarrays([S(GENES), S(SYMBOLS)], names=["index", "gene_symbol"])
        if vlen:  # np.rec drops h5py's string tag from object fields
            str_t = h5py.string_dtype()
            obs = obs.astype([(n, str_t if obs.dtype[n] == object else obs.dtype[n]) for n in obs.dtype.names])
            var = var.astype([(n, str_t) for n in var.dtype.names])
        f.create_dataset("obs", data=obs, **gz)
        f.create_dataset("var", data=var, **gz)
        sub = lambda name, m: np.array(
            [(row,) for row in m], dtype=[(name, m.dtype, (m.shape[1],))]
        )
        f.create_dataset("obsm", data=sub("X_pca", PCA), **gz)
        f.create_dataset("varm", data=sub("PCs", PCS), **gz)
        f.create_dataset("uns/cell_type_categories", data=S(CELL_TYPE_LEVELS), **gz)
        f.create_dataset("uns/title", data=S(["tiny"]), **gz)
        c = f.create_group("uns/neighbors/connectivities")
        c.attrs["h5sparse_format"] = "csr"
        c.attrs["h5sparse_shape"] = np.array(CONN.shape)
        for k in ["data", "indices", "indptr"]:
            c.create_dataset(k, data=getattr(CONN, k), **gz)
        f.create_dataset("uns/neighbors/params/n_neighbors", data=np.array([2]), **gz)


def write_10x():
    # Cell Ranger stores features x barcodes CSC, i.e. CSR over cells.
    m = sp.csr_matrix(COUNTS)
    with h5py.File(OUT / "tiny_10x.h5", "w") as f:
        g = f.create_group("matrix")
        g["barcodes"] = np.array(CELLS, dtype="S")
        g["data"] = m.data.astype(np.int32)
        g["indices"] = m.indices.astype(np.int64)
        g["indptr"] = m.indptr.astype(np.int64)
        g["shape"] = np.array([len(GENES), len(CELLS)], dtype=np.int32)
        feat = g.create_group("features")
        feat["id"] = np.array(GENES, dtype="S")
        feat["name"] = np.array(SYMBOLS, dtype="S")
        feat["feature_type"] = np.array(["Gene Expression"] * len(GENES), dtype="S")
        feat["genome"] = np.array(["GRCh38"] * len(GENES), dtype="S")
        feat["_all_tag_keys"] = np.array([b"genome"])


def gz_write(path: Path, data: bytes):
    # mtime=0 keeps the output byte-identical across runs.
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(data)


def write_mtx():
    d = OUT / "tiny_mtx"
    d.mkdir(exist_ok=True)
    tmp = d / "matrix.mtx"
    # genes x cells, entries ordered by cell as Cell Ranger writes them
    # (scx streams MatrixMarket by cell and needs that order).
    cells, genes = np.nonzero(COUNTS)
    coo = sp.coo_matrix((COUNTS[cells, genes], (genes, cells)), shape=COUNTS.T.shape)
    scipy.io.mmwrite(tmp, coo, field="integer")
    gz_write(d / "matrix.mtx.gz", tmp.read_bytes())
    tmp.unlink()
    gz_write(d / "barcodes.tsv.gz", "".join(f"{c}\n" for c in CELLS).encode())
    gz_write(
        d / "features.tsv.gz",
        "".join(f"{g}\t{s}\tGene Expression\n" for g, s in zip(GENES, SYMBOLS)).encode(),
    )


def write_seurat_common(f: h5py.File, version: str):
    """Names, metadata and attributes shared by both H5Seurat layouts."""
    str_dt = h5py.string_dtype()
    f.attrs["active.assay"] = "RNA"
    f.attrs["version"] = version
    f.attrs["project"] = "tiny"
    f.create_dataset("cell.names", data=CELLS, dtype=str_dt)
    rna = f.create_group("assays/RNA")
    rna.attrs["key"] = "rna_"
    rna.create_dataset("features", data=GENES, dtype=str_dt)

    meta = f.create_group("meta.data")
    meta.attrs["_class"] = "data.frame"
    cols = ["cell_type", "batch", "flag", "score", "is_doublet", "donor", "n_counts"]
    meta.attrs["colnames"] = cols
    na_int = np.iinfo(np.int32).min  # R's NA_integer_
    ct = meta.create_group("cell_type")  # factor: 1-based codes, NA = NA_integer_
    ct["values"] = np.array(
        [na_int if v is None else CELL_TYPE_LEVELS.index(v) + 1 for v in CELL_TYPE], dtype=np.int32
    )
    ct.create_dataset("levels", data=CELL_TYPE_LEVELS, dtype=str_dt)
    meta["batch"] = np.array([na_int if v is None else v for v in BATCH], dtype=np.int32)
    # SeuratDisk logicals: 0 = FALSE, 1 = TRUE, 2 = NA, listed in the `logicals` attr.
    meta["flag"] = np.array([2 if v is None else int(v) for v in FLAG], dtype=np.int32)
    meta["is_doublet"] = np.array(IS_DOUBLET, dtype=np.int32)
    meta.attrs["logicals"] = ["flag", "is_doublet"]
    meta["score"] = np.array(SCORE)
    donor = meta.create_group("donor")  # character columns are saved as factors
    levels = sorted(set(DONOR))
    donor["values"] = np.array([levels.index(v) + 1 for v in DONOR], dtype=np.int32)
    donor.create_dataset("levels", data=levels, dtype=str_dt)
    meta["n_counts"] = np.array(N_COUNTS, dtype=np.float64)
    return rna


def write_dgc(grp: h5py.Group, dense: np.ndarray, dtype):
    # dgCMatrix is genes x cells CSC == cells x genes CSR.
    m = sp.csr_matrix(dense)
    grp["data"] = m.data.astype(dtype)
    grp["indices"] = m.indices.astype(np.int32)
    grp["indptr"] = m.indptr.astype(np.int32)
    grp.attrs["dims"] = np.array(dense.shape[::-1], dtype=np.int32)


def write_h5seurat():
    with h5py.File(OUT / "tiny_v4.h5seurat", "w") as f:
        rna = write_seurat_common(f, "4.4.0")
        write_dgc(rna.create_group("counts"), COUNTS, np.float64)
        write_dgc(rna.create_group("data"), X, np.float64)
        pca = f.create_group("reductions/pca")
        # R matrices are column-major: an (ncells, k) matrix lands as (k, ncells).
        pca["cell.embeddings"] = PCA.T.astype(np.float64)
        pca.attrs["key"] = "PC_"
        pca.attrs["active.assay"] = "RNA"
        adt = f.create_group("assays/ADT")
        adt.attrs["key"] = "adt_"
        adt.create_dataset("features", data=ADT_FEATURES, dtype=h5py.string_dtype())
        write_dgc(adt.create_group("counts"), ADT.T, np.float64)

    with h5py.File(OUT / "tiny_v5_bpcells.h5seurat", "w") as f:
        write_seurat_common(f, "5.0.0")

    with h5py.File(OUT / "tiny_v5.h5seurat", "w") as f:
        rna = write_seurat_common(f, "5.0.0")
        write_dgc(rna.create_group("layers/counts"), COUNTS, np.float64)


def write_h5mu():
    import mudata as md

    rna = ad.AnnData(
        X=sp.csr_matrix(COUNTS.astype(np.float32)),
        obs=pd.DataFrame(index=CELLS),
        var=pd.DataFrame(index=GENES),
    )
    prot = ad.AnnData(
        X=ADT.T.astype(np.float32),
        obs=pd.DataFrame(index=CELLS),
        var=pd.DataFrame(index=ADT_FEATURES),
    )
    md.MuData({"rna": rna, "prot": prot}).write_h5mu(OUT / "tiny.h5mu")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write_expected()
    write_h5ad()
    write_raw_h5ad()
    write_raw_gzip_h5ad()
    write_edge_h5ad()
    write_legacy_h5ad()
    write_legacy_h5ad("tiny_legacy_vlen.h5ad", vlen=True)
    write_h5mu()
    write_10x()
    write_mtx()
    write_h5seurat()
    print(f"wrote {OUT}; now run make-tiny-fixtures-bpcells")


if __name__ == "__main__":
    main()
