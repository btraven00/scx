# Gene-major X: transpose once, stream by gene

## The pattern

Per-gene work (one GLM per gene, per-gene dispersion, gene-wise tests)
needs all of a gene's cells at once, many times over. Most files store cells
as rows (h5ad CSR, 10x, Seurat, BPCells). In memory, `adata.X.tocsc()` holds
the CSR and the CSC at once, about twice the matrix. At atlas scale that's
beyond a workstation.

scx splits the job into two steps, each with bounded memory:

```sh
# 1. Once per dataset: write a gene-major copy, holding at most 8 GB.
scx convert atlas.h5ad atlas_by_gene.h5ad --gene-major --transpose-mem 8
```

```python
# 2. Every fit: stream blocks of whole genes.
import picklerick as pk

for chunk in pk.open_stream("atlas_by_gene.h5ad", axis="var", chunk_size=512):
    Y = chunk.to_scipy()   # csc_array, cells x genes [var_offset, var_offset + ncols)
    fit(Y)                 # the next block decodes on a background thread meanwhile
```

To split the genes across jobs (SLURM array tasks, GPUs), give each job its
own range:

```python
i, n_jobs = int(os.environ["SLURM_ARRAY_TASK_ID"]), 16
n_vars = pk.inspect("atlas_by_gene.h5ad")["n_vars"]
lo, hi = i * n_vars // n_jobs, (i + 1) * n_vars // n_jobs
for chunk in pk.open_stream("atlas_by_gene.h5ad", axis="var", genes=[(lo, hi)]):
    ...
```

Each job reads only its genes' slices of the file.

Step 1 costs `1 + blocks` reads of X, once per dataset. Step 2 costs one read
of the selected genes per fit, and holds a few blocks of `chunk_size` genes.
If one fit runs over the data only once, step 1 doesn't pay off. Stream cells
with `open_stream` and accumulate per-gene statistics instead.

The gene-major copy is a plain h5ad (`csc_matrix` X), so other tools read it
too. `anndata.read_h5ad` returns a `csc_matrix`, backed `adata.X[:, genes]`
reads only those genes, and HDF5Array reads it by column in R.

## Step 1: `scx convert --gene-major`

```sh
scx convert atlas.h5ad atlas_by_gene.h5ad --gene-major                       # 4 GB budget
scx convert atlas.h5ad atlas_by_gene.h5ad --gene-major --transpose-mem 0.5   # 0.5 GB budget
```

The flag says gene-major rather than CSC on purpose: whether CSC is
gene-major depends on orientation. h5ad is cells × genes, so its gene-major
X is anndata's `csc_matrix`. 10x and Seurat are genes × cells, so their CSC
is cell-major.

Any input scx reads works, and the output must be `.h5ad`. obs, var and the
other slots are written as usual. Layers and obsp stay CSR. From Rust, it's
`scx_core::transpose::write_x_csc(reader, writer, mem_bytes)`.

How it works:

1. **Count.** Stream the cell chunks and count each gene's nonzeros. That
   count is the CSC `indptr`.
2. **Block.** Split the genes into consecutive blocks whose nonzeros fit the
   budget. A gene with more nonzeros than the budget gets a block of its own.
3. **Fill.** For each block, stream X again and keep only that block's
   genes. Each value goes straight to its gene's next free slot. Cells arrive
   in order, so they come out sorted within each gene. Append the block to
   the output.

The budget covers the block being filled: cell id, value, and the i32 copy
of the ids made on write. One reader chunk (`--chunk-size` cells) and the
`n_vars + 1` indptr come on top. Writes only ever append, so `--compress`
works too. If a later read sees different nonzeros from the counting read,
the conversion fails rather than writing a wrong matrix.

Cost on a synthetic 200,000 × 2,000 f32 matrix, 5% dense (20M nonzeros,
160 MB as CSR, 169 MB h5ad), release build, one machine:

| run                                | blocks | reads | wall   | peak RSS |
|------------------------------------|-------:|------:|-------:|---------:|
| `scx convert` (CSR, baseline)      |      — |     1 | 0.55 s |    56 MB |
| `--gene-major --transpose-mem 4`    |      1 |     2 | 0.69 s |   295 MB |
| `--gene-major --transpose-mem 0.1`  |      3 |     4 | 0.93 s |   158 MB |
| `--gene-major --transpose-mem 0.04` |      7 |     8 | 1.13 s |   100 MB |
| `--gene-major --transpose-mem 0.01` |     25 |    26 | 2.71 s |    61 MB |
| anndata `read` → `tocsc` → `write` |      — |     — | 1.13 s |   453 MB |

Peak RSS above the CSR baseline tracks the budget. Halving the budget
roughly doubles the blocks. On real atlases, decoding X dominates each read,
so the wall time grows roughly with `1 + blocks`. Give it what the machine
can spare. If `2 × matrix` fits in RAM, one block is as fast as the
in-memory route.

## Step 2: `open_stream(axis="var")`

- `chunk_size` counts genes. Each chunk spans every cell: `row_offset` is 0,
  `nrows` is `n_obs`, and `var_offset`/`ncols` give its genes.
- `chunk.to_scipy()` is a `csc_array` sharing `data` and `indices` with the
  chunk, so there's no copy. `chunk.indptr` holds per-gene pointers, and
  `chunk.indices` holds cell ids, ascending within each gene.
- `genes=` takes what `rows=` takes: `(start, stop)` ranges, indices or a
  boolean mask. Chunks never span a gap in the selection.
- `rows=` and `where=` select cells, so they're refused with `axis="var"`.
  Subset cells inside the fit, or write a filtered copy first.

To tell which axis a file streams along, run `scx inspect`, which prints
`X layout: gene-major` and per-gene nnz quartiles. In Python,
`pk.inspect(path)["x_axis"]` is `"var"` for gene-major X and `"obs"`
otherwise.

The storage has to match the axis, and the mismatch is an error, not a slow
path:

- **`axis="var"` on X stored by cell:** an error pointing to `scx convert
  --gene-major`. Reading all of X for every gene block would be a full pass per
  block.
- **`axis="obs"` (the default) on CSC X:** an error. Reading the gene
  pointer as a row pointer would transpose the matrix silently.

In Rust, step 2 is `DatasetReader::x_stream_cols(ranges)`. `H5AdReader` and
`ZarrAdReader` on CSC X implement it, and so does the `.rds` reader (below);
every other reader returns the error above.

## R objects in `.rds`: no gene-major copy

A Seurat, SingleCellExperiment or SpatialExperiment `.rds` is one gzip
stream, so a gene-major copy saves nothing: the reader inflates the file
once at open (it must, to find the object's structure) and records an
access point every 4 MB of output (the bit position and the 32 KB before
it, as zlib's `zran.c`). Every later read then starts at the nearest point
and is split across points to inflate in parallel. `x_stream_cols` reads
`@i`, counts each selected gene's nonzeros, and transposes `@x` block by
block, threads writing disjoint slots; memory is 12 bytes per kept nonzero
plus 4 bytes per nonzero of the matrix.

In R, `read_genes(path, genes)` returns those genes as a cells x genes
`dgCMatrix`, and `gene_blocks(path, block_size)` opens the file once and
reads one block at a time (`$next_block()`, or `$read(k)` from forked
workers). In Python, `open_stream(path, axis="var", genes=...)` works as
above.

On a 10x Visium HD 8 um SpatialExperiment (443,765 bins x 18,082 genes,
48.5 M nonzeros, 124 MB gzip, 16 cores), from Rust: open 0.95 s (the one
serial inflate is 0.65 s of it), then 2,000 genes in 0.3 s and all genes
in 0.6 s. In R, `gene_blocks` with 2,000-gene blocks costs about 0.4 s per
block after the open. `readRDS` alone takes 4.3 s. Only the first gzip
member is indexed; GEO's gzip-in-gzip `.rds.gz` is read sequentially, one
inflate per pass.

## Limits

- Gene-axis streaming reads h5ad and Zarr CSC X, and `.rds` objects through
  their gzip index. In R, `read_genes()` / `gene_blocks()` read gene subsets;
  HDF5Array also reads CSC h5ad by column.
- `.h5ad` output only. Zarr, h5seurat and BPCells output refuse `--gene-major`.
- `scx convert` on a gene-major input keeps it gene-major in `.h5ad` output,
  copied by gene with bounded memory. Other outputs take X by cell, so X is
  transposed within `--transpose-mem` (default 4 GB), with a warning: in one
  read when the matrix and its transpose fit, else with the passes above
  swapped (count each cell's nonzeros, then one read per block of cells
  that fits). `scx diff` and R's eager `read_h5ad()` do the same with the
  default budget.
- `concat` and `snapshot` refuse a gene-major input up front, because they
  stream X by cell. Convert it to CSR with anndata first.
- Every read in step 1 decodes all of X. A single-read alternative would
  spill per-block buckets to temporary files and read each one back. Add it
  if the number of reads ever dominates.
