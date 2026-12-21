from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np

from . import picklerick_py_native as _native
from .picklerick_py_native import MatrixChunk

# anndata costs ~0.7 s to import and only read() needs it at runtime, so
# open_stream/convert/inspect users don't pay for it.
if TYPE_CHECKING:
    import anndata as ad

Pathish = str | os.PathLike[str]

_DTYPES = ("f32", "f64", "i32", "u32")


def _path(p: Pathish) -> str:
    return str(Path(p).expanduser())


def convert(
    input: Pathish,
    output: Pathish,
    *,
    dtype: str = "f32",
    assay: str | None = None,
    layer: str = "counts",
    x_slot: str = "X",
    chunk_size: int = 5000,
    gene_major: bool = False,
    feature_major: bool = False,
    transpose_mem: float = 4.0,
    where: Mapping[str, object] | None = None,
) -> Path:
    """Convert a single-cell dataset to ``.h5ad``, ``.h5seurat`` or ``.zarr``.

    The input format is detected from the file (H5AD, H5Seurat, BPCells,
    10x HDF5, MatrixMarket, AnnData Zarr). The output format is chosen by
    the extension of ``output``; ``.zarr`` is an AnnData Zarr v3 store. The matrix is streamed in chunks of
    ``chunk_size`` cells, so peak memory does not grow with the cell count.

    Parameters
    ----------
    input, output
        Source and destination paths.
    dtype
        Value type of the written matrix: ``"f32"``, ``"f64"``, ``"i32"``
        or ``"u32"``.
    assay, layer
        Seurat assay and layer to read from Seurat input. ``assay=None``
        reads ``"RNA"`` from H5Seurat and the object's active assay from a
        ``.rds``. From MuData ``.h5mu`` ``assay`` names the modality
        (default: the only one, else ``"rna"``). ``assay`` is also the assay name written to H5Seurat
        output (``"RNA"`` when ``None``).
    x_slot
        Where the matrix goes in ``.h5ad`` output: ``"X"`` (default) or
        ``"layers/<name>"``, which writes it there and leaves ``X`` absent.
        A source layer of that name is dropped. Applies to ``.h5ad`` and
        ``.zarr`` output; ignored for ``.h5seurat``.
    chunk_size
        Cells per streamed chunk.
    gene_major
        Write ``X`` stored by gene (CSC), so :func:`open_stream` with
        ``axis="var"`` reads blocks of whole genes; ``.h5ad`` output only.
        The same as ``scx convert --gene-major``. anndata reads it as a
        ``csc_matrix``.
    feature_major
        Another name for ``gene_major``.
    transpose_mem
        With ``gene_major``: GB of transposed nonzeros held at a time. Less
        memory means more passes over the input.
    where
        Write only the cells matching ``{column: value}`` or
        ``{column: [values]}`` over ``obs``, matched as in
        :func:`open_stream`: every column must hold one of its values,
        compared as text (``str(v)``, booleans as ``True``/``False``); NA
        never matches. X, layers, raw.X, obs and obsm keep the matching
        rows, obsp those rows and columns; var, varm and uns are unchanged.
        The matrix still streams. h5ad, Zarr, h5seurat (dgCMatrix) and 10x
        HDF5 input read only the matching rows of X. No match writes a file
        with 0 cells; an unknown column raises. The same as
        ``scx convert --where col=value``.

    Returns
    -------
    Path
        ``output``.
    """
    if dtype not in _DTYPES:
        raise ValueError(f"unknown dtype {dtype!r}: use one of {_DTYPES}")
    gene_major = gene_major or feature_major
    if gene_major and not transpose_mem > 0:
        raise ValueError("transpose_mem must be a positive GB budget")
    out = Path(output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    mem = int(transpose_mem * 1e9) if gene_major else None
    _native.scx_convert(
        _path(input), str(out), chunk_size, dtype, assay, layer, x_slot, mem,
        _filters(where),
    )
    return out


def _filters(where: Mapping[str, object] | None) -> list[tuple[str, list[str]]] | None:
    """``where=`` as the engine takes it: each column with its values as text."""
    if where is None:
        return None
    return [
        (col, [str(v) for v in (vals if isinstance(vals, (list, tuple, set)) else [vals])])
        for col, vals in where.items()
    ]


def read(
    path: Pathish,
    *,
    assay: str | None = None,
    layer: str = "counts",
    dtype: str = "f32",
    chunk_size: int = 5000,
) -> ad.AnnData:
    """Read any supported dataset into memory as an AnnData object.

    H5AD files are read with :func:`anndata.read_h5ad` directly and the
    other arguments are ignored. Other formats are first converted to a
    temporary H5AD (see :func:`convert`).

    Parameters
    ----------
    path
        File or directory in any format :func:`convert` reads.
    assay, layer
        Seurat assay and layer to read from Seurat input. ``assay=None``
        reads ``"RNA"`` from H5Seurat and the object's active assay from a
        ``.rds``. From MuData ``.h5mu`` ``assay`` names the modality
        (default: the only one, else ``"rna"``).
    dtype
        Value type of the matrix: ``"f32"``, ``"f64"``, ``"i32"`` or
        ``"u32"``.
    chunk_size
        Cells per streamed chunk of the conversion.

    Returns
    -------
    anndata.AnnData
        The whole dataset, in memory.
    """
    import anndata as ad

    if Path(path).suffix.lower() == ".h5ad":
        return ad.read_h5ad(_path(path))
    with TemporaryDirectory(prefix="picklerick-") as tmp:
        h5ad = convert(
            path,
            Path(tmp) / "read.h5ad",
            dtype=dtype,
            assay=assay,
            layer=layer,
            chunk_size=chunk_size,
        )
        return ad.read_h5ad(h5ad)


def write_h5seurat(
    adata: ad.AnnData,
    path: Pathish,
    *,
    assay: str = "RNA",
    chunk_size: int = 5000,
) -> Path:
    """Write an AnnData object to H5Seurat (SeuratDisk layout).

    The object is written to a temporary H5AD first and then converted.

    Parameters
    ----------
    adata
        The object to write.
    path
        Destination ``.h5seurat`` path.
    assay
        Seurat assay name to write the matrix under.
    chunk_size
        Cells per streamed chunk of the conversion.

    Returns
    -------
    Path
        ``path``.
    """
    with TemporaryDirectory(prefix="picklerick-") as tmp:
        h5ad = Path(tmp) / "write.h5ad"
        adata.write_h5ad(h5ad)
        return convert(h5ad, path, assay=assay, chunk_size=chunk_size)


def inspect(path: Pathish, *, names: bool = False) -> dict:
    """Describe a dataset without reading its matrix.

    Parameters
    ----------
    path
        File or directory in any format :func:`convert` reads.
    names
        Also return the cell and feature names.

    Returns
    -------
    dict
        ``format``, ``n_obs``, ``n_vars``, ``obs_cols``, ``obs_dtypes``,
        ``var_cols``, ``var_dtypes``, ``obsm_keys``, ``varm_keys``,
        ``uns_keys``, ``layers`` and ``obsp`` (lists of dicts with name,
        shape and per-row nnz quartiles), and ``x_axis``: ``"obs"`` when X
        is cell-major, ``"var"`` when it is gene-major (stream it with
        ``open_stream(axis="var")``). ``x_stats`` holds nnz quartiles per
        cell, or per gene for gene-major X, when X is sparse. With
        ``names=True`` it also has ``obs_names`` and ``var_names`` (lists of
        str), e.g. to key per-cell results from :func:`open_stream` without
        opening the file with anndata.
    """
    return _native.scx_inspect(_path(path), names)


Rows = Sequence[tuple[int, int]] | Sequence[int] | np.ndarray


def open_stream(
    path: Pathish,
    *,
    chunk_size: int = 5000,
    assay: str | None = None,
    layer: str = "counts",
    rows: Rows | None = None,
    where: Mapping[str, object] | None = None,
    axis: str = "obs",
    genes: Rows | None = None,
    readahead_mb: float = 128,
) -> Iterator[MatrixChunk]:
    """Iterate over the matrix X in chunks of ``chunk_size`` rows, or of
    ``chunk_size`` genes with ``axis="var"``.

    Decoding runs on a background thread ahead of the consumer: up to 8
    chunks, and no more than ``readahead_mb`` of them, so peak memory is
    bounded by the chunk size and that budget, not the file.

    ``rows`` and ``where`` select rows; with both, a row must satisfy both.
    On h5ad, Zarr, h5seurat (dgCMatrix) and 10x HDF5 only the selected rows
    are read (their part of the row pointer, then their slices of
    ``data``/``indices``), so filtering costs what the matching rows cost;
    BPCells and MatrixMarket input is still read through. Chunks never span
    a gap in the selection, and ``chunk.row_offset`` is each chunk's first
    row in the full matrix.

    ``axis="var"`` streams blocks of whole genes over every cell, for
    per-gene work such as one GLM per gene. It needs X stored by gene: an
    h5ad with CSC X, as ``scx convert --gene-major`` writes. Other files raise
    rather than reading all of X per block. Each chunk's ``to_scipy()`` is a
    ``csc_array`` of shape ``(n_obs, chunk.ncols)``, and
    ``chunk.var_offset`` is its first gene. ``genes`` selects genes the way
    ``rows`` selects rows, so jobs can split the genes between them.

    Parameters
    ----------
    path
        File or directory in any format :func:`convert` reads.
    chunk_size
        Maximum rows (cells) per chunk.
    assay, layer
        Seurat assay and layer to read from Seurat input. ``assay=None``
        reads ``"RNA"`` from H5Seurat and the object's active assay from a
        ``.rds``. From MuData ``.h5mu`` ``assay`` names the modality
        (default: the only one, else ``"rna"``).
    rows
        A boolean mask over all rows, a sequence of row indices, or a
        sequence of ``(start, stop)`` half-open ranges.
    where
        ``{column: value}`` or ``{column: [values]}`` over ``obs``: a row
        is kept when every column's value is one of the given ones. Values
        are compared as text (``str(v)``, booleans as ``True``/``False``);
        NA never matches.
    axis
        ``"obs"`` (default) to stream rows, ``"var"`` to stream genes.
    genes
        With ``axis="var"``: like ``rows``, over genes. Default: all genes.
    readahead_mb
        Most decoded data, in MB, the background thread holds ahead of the
        consumer. One chunk is always read ahead, however large.

    Returns
    -------
    Iterator[MatrixChunk]
        CSR row blocks, in row order.

    Examples
    --------
    >>> for chunk in pk.open_stream("atlas.h5ad", chunk_size=5000):
    ...     X = chunk.to_scipy()  # csr_array sharing chunk.data / chunk.indices
    >>> a549 = pk.open_stream("emt.h5ad", where={"CellLine": "A549", "Time": ["3d", "7d"]})
    >>> # job i of 4 over a gene-major copy (scx convert atlas.h5ad atlas_by_gene.h5ad --gene-major)
    >>> lo, hi = i * n_vars // 4, (i + 1) * n_vars // 4
    >>> for chunk in pk.open_stream("atlas_by_gene.h5ad", axis="var", genes=[(lo, hi)], chunk_size=512):
    ...     Y = chunk.to_scipy()  # csc_array: cells x genes var_offset .. var_offset + ncols
    """
    if axis not in ("obs", "var"):
        raise ValueError(f'axis must be "obs" or "var", got {axis!r}')
    if axis == "var" and (rows is not None or where is not None):
        raise ValueError('rows= and where= select cells; they do not apply with axis="var"')
    if axis == "obs" and genes is not None:
        raise ValueError('genes= applies only with axis="var"')
    return _native.scx_open_stream(
        _path(path), chunk_size, assay, layer, _ranges(rows), _filters(where),
        axis == "var", _ranges(genes), int(readahead_mb * 2**20),
    )



def open_dask(
    path: Pathish,
    *,
    chunk_size: int = 5000,
    assay: str | None = None,
    layer: str = "counts",
):
    """X as a lazy :class:`dask.array.Array` of scipy CSR row blocks.

    Block ``i`` holds rows ``i * chunk_size`` up to the next block, over every
    gene, and is read only when dask computes it, through the same reader as
    :func:`open_stream` with ``rows=``. That is the layout scanpy's dask code
    expects, e.g. ``sc.pp.pca(adata, svd_solver="covariance_eigh")`` on an
    AnnData whose ``X`` is this array computes an exact PCA block by block.

    Needs ``dask`` (``pip install dask[array]``). Blocks are read where dask
    runs them; the reader's inflate threads come from one pool shared by the
    process (``RAYON_NUM_THREADS``), so with many dask threads a smaller pool
    can be faster.

    Parameters
    ----------
    path
        File or directory in any format :func:`convert` reads, with X stored
        by cell (for gene-major X use :func:`open_stream` with ``axis="var"``).
    chunk_size
        Rows (cells) per block.
    assay, layer
        Seurat assay and layer to read from Seurat input. ``assay=None``
        reads ``"RNA"`` from H5Seurat and the object's active assay from a
        ``.rds``. From MuData ``.h5mu`` ``assay`` names the modality
        (default: the only one, else ``"rna"``).

    Returns
    -------
    dask.array.Array
        Shape ``(n_obs, n_vars)``, chunks ``(chunk_size, n_vars)``.

    Examples
    --------
    >>> X = pk.open_dask("atlas.h5ad", chunk_size=10_000)
    >>> X[:20_000].sum(axis=0).compute()
    """
    import dask.array as da
    import scipy.sparse as sp

    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    info = inspect(path)
    if info.get("x_axis") == "var":
        raise ValueError(
            f"{path}: X is stored by gene; open_dask reads row blocks. "
            'Stream it by gene with open_stream(axis="var").'
        )
    n_obs, n_vars = info["n_obs"], info["n_vars"]
    path = _path(path)

    def block(a: int, b: int):
        (chunk,) = open_stream(path, chunk_size=b - a, assay=assay, layer=layer, rows=[(a, b)])
        return chunk.to_scipy()

    # One row up front: the dtype, and a bad path or layer fails here, not
    # inside a dask worker.
    dtype = block(0, 1).dtype if n_obs else np.dtype("float32")
    starts = range(0, n_obs, chunk_size)
    name = f"picklerick-{os.path.basename(path)}-{chunk_size}-{id(info):x}"
    graph = {(name, i, 0): (block, a, min(a + chunk_size, n_obs)) for i, a in enumerate(starts)}
    chunks = (tuple(min(chunk_size, n_obs - a) for a in starts) or (0,), (n_vars,))
    return da.Array(graph, name, chunks, dtype=dtype, meta=sp.csr_array((0, 0), dtype=dtype))


def _ranges(rows: Rows | None) -> list[tuple[int, int]] | None:
    """``rows`` as sorted, merged ``(start, stop)`` ranges."""
    if rows is None:
        return None
    arr = np.asarray(rows)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return [(int(a), int(b)) for a, b in arr]
    if arr.dtype == bool:
        idx = np.flatnonzero(arr)
    else:
        idx = np.unique(arr.astype(np.int64))
        if idx.size and idx[0] < 0:
            raise ValueError("row indices must be non-negative")
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) != 1) + 1
    starts = np.concatenate(([idx[0]], idx[breaks]))
    stops = np.concatenate((idx[breaks - 1] + 1, [idx[-1] + 1]))
    return [(int(a), int(b)) for a, b in zip(starts, stops)]
