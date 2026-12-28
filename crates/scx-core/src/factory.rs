//! Unified reader factory: `open(input, opts) -> Box<dyn DatasetReader>`.
//!
//! One entry point that detects the format of a path (or, with the `net`
//! feature, a URL) and constructs the matching reader — replacing the
//! sniff-and-`match Format` blocks that were duplicated across the CLI
//! subcommands and the Python/R bindings.

use std::future::Future;
use std::path::Path;
use std::pin::Pin;

use crate::bpcells::BpcellsDatasetReader;
use crate::detect::{self, Format};
use crate::error::{Result, ScxError};
use crate::h5ad::H5AdReader;
use crate::h5seurat::open_h5seurat;
use crate::npy::NpyIrReader;
use crate::stream::DatasetReader;
use crate::tenx::TenxH5Reader;

/// Options for [`open`]. Fields not relevant to the detected format are ignored,
/// so a caller can set only what it needs (e.g. `assay`/`layer` for H5Seurat,
/// `n_vars`/`genes` for Parquet).
#[derive(Clone, Debug)]
pub struct OpenOptions {
    /// Cells per streaming chunk.
    pub chunk_size: usize,
    /// H5Seurat assay (default "RNA" when `None`); for a Seurat `.rds`, the
    /// object's active assay when `None`; for an `.h5mu`, the modality (see
    /// [`crate::h5mu::resolve_modality`]).
    pub assay: Option<String>,
    /// H5Seurat layer (default "counts" when `None`).
    pub layer: Option<String>,
    /// For an `.rds`/`.rda` holding several objects, the one to read
    /// (see [`crate::rds::RdsReader::open_object`]).
    pub object: Option<String>,
    /// Open only enough to serve metadata (uses BPCells' metadata-only path).
    pub metadata_only: bool,
    /// Parquet gene axis, when no dictionary is supplied (`net` feature).
    pub n_vars: Option<usize>,
    /// Parquet gene dictionary — path or URL to `gene_metadata` (`net` feature).
    pub genes: Option<String>,
    /// How a downloaded or piped source is hashed for
    /// [`DatasetReader::source_hash`] (`net` feature, stdin).
    pub source_hash: crate::provenance::HashAlgo,
}

impl OpenOptions {
    /// Options with the given chunk size and everything else defaulted.
    pub fn new(chunk_size: usize) -> Self {
        Self {
            chunk_size,
            assay: None,
            layer: None,
            object: None,
            metadata_only: false,
            n_vars: None,
            genes: None,
            source_hash: Default::default(),
        }
    }
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self::new(1000)
    }
}

/// The future an [`OpenFn`] returns.
pub type OpenFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Box<dyn DatasetReader + Send>>> + Send + 'a>>;

/// How `concat` and `merge` open their inputs: [`open`] by default. A crate
/// that reads more formats (scx-bixverse) passes its own.
pub type OpenFn = for<'a> fn(&'a str, &'a OpenOptions) -> OpenFuture<'a>;

pub(crate) fn open_boxed<'a>(input: &'a str, opts: &'a OpenOptions) -> OpenFuture<'a> {
    Box::pin(open(input, opts))
}

/// Detect the format of `input` and open the matching [`DatasetReader`].
///
/// `input` is a filesystem path, or — with the `net` feature — an object-store
/// URL (`s3://`, `https://`, …): a `.parquet` URL is read in place by byte
/// ranges; anything else is downloaded to a temporary file (hashed on the way,
/// see [`DatasetReader::source_hash`]), detected by content and read from there.
pub async fn open(input: &str, opts: &OpenOptions) -> Result<Box<dyn DatasetReader + Send>> {
    #[cfg(feature = "net")]
    if crate::net::is_network_url(input) {
        if crate::net::reads_by_range(input) {
            return open_parquet(input, opts).await;
        }
        let spool = crate::spool::spool(input, opts.source_hash).await?;
        let path = spool.path().to_string_lossy().into_owned();
        let inner = Box::pin(open(&path, opts)).await.map_err(|e| match e {
            ScxError::InvalidFormat(m) if m.starts_with("could not detect format") => {
                ScxError::InvalidFormat(format!("could not detect the format of '{input}'"))
            }
            e => e,
        })?;
        return Ok(Box::new(crate::spool::Spooled::new(inner, spool)));
    }

    #[cfg(not(feature = "net"))]
    if input.contains("://") && !Path::new(input).exists() {
        return Err(ScxError::InvalidFormat(format!(
            "'{input}' is a URL, but this scx was built without network support; \
             rebuild with the `net` feature (cargo install scx-cli --features net)"
        )));
    }

    let path = Path::new(input);
    if !path.exists() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("no such file or directory: '{input}'"),
        )
        .into());
    }
    let fmt = detect::detect(path).ok_or_else(|| {
        let hint = if path.join("binned_outputs").is_dir() {
            "; for Visium HD, pass one bin, e.g. binned_outputs/square_008um"
        } else {
            ""
        };
        ScxError::InvalidFormat(format!("could not detect format of '{input}'{hint}"))
    })?;
    let cs = opts.chunk_size;

    let reader: Box<dyn DatasetReader + Send> = match fmt {
        Format::H5Ad => Box::new(H5AdReader::open(path, cs)?),
        // As for h5ad, `layer` (an H5Seurat default of "counts") is not used.
        Format::H5Mu => Box::new(H5AdReader::open_modality(
            path,
            cs,
            opts.assay.as_deref(),
            None,
        )?),
        Format::TenxH5 => Box::new(TenxH5Reader::open(path, cs)?),
        Format::Visium => Box::new(TenxH5Reader::open_visium(path, cs)?),
        Format::Mtx => Box::new(crate::mtx::MtxReader::open(path, cs)?),
        Format::NpyDir => Box::new(NpyIrReader::open(path, cs)?),
        Format::BPCells if opts.metadata_only => {
            Box::new(BpcellsDatasetReader::open_metadata_only(path)?)
        }
        Format::BPCells => Box::new(BpcellsDatasetReader::open(path, cs)?),
        Format::Rds => Box::new(crate::rds::RdsReader::open_object(
            path,
            cs,
            opts.assay.as_deref(),
            opts.layer.as_deref(),
            opts.object.as_deref(),
        )?),
        Format::H5Seurat => open_h5seurat(path, cs, opts.assay.as_deref(), opts.layer.as_deref())?,
        #[cfg(feature = "zarr")]
        Format::ZarrAd => Box::new(crate::zarr_ad::ZarrAdReader::open(path, cs)?),
        #[cfg(not(feature = "zarr"))]
        Format::ZarrAd => {
            return Err(ScxError::InvalidFormat(format!(
                "'{input}' is a Zarr store, which requires building with the `zarr` feature"
            )));
        }
        // The reader lives in scx-bixverse, whose `open` wraps this one.
        Format::Bixverse => {
            return Err(ScxError::InvalidFormat(format!(
                "'{input}' is a bixverse store, which requires building with the `bixverse` \
                 feature (in Rust: open it with the scx-bixverse crate)"
            )));
        }
        Format::Parquet => {
            #[cfg(feature = "net")]
            {
                return open_parquet(input, opts).await;
            }
            #[cfg(not(feature = "net"))]
            {
                return Err(ScxError::InvalidFormat(format!(
                    "'{input}' is Parquet, which requires building with the `net` feature"
                )));
            }
        }
        Format::PlainH5 => {
            return Err(ScxError::InvalidFormat(format!(
                "'{input}' is an unrecognized HDF5 file — use 'inspect' to explore it"
            )));
        }
    };
    Ok(reader)
}

/// Construct a Parquet reader over object storage, loading the gene dictionary
/// first when `opts.genes` is set. Both flow through the `net` transport.
#[cfg(feature = "net")]
async fn open_parquet(input: &str, opts: &OpenOptions) -> Result<Box<dyn DatasetReader + Send>> {
    use crate::net::resolve_store;
    use crate::parquet::{GeneDict, ParquetReader};

    let gene_dict = match opts.genes.as_deref() {
        Some(loc) => {
            let (store, path) = resolve_store(loc)?;
            Some(GeneDict::load(store, path, opts.chunk_size).await?)
        }
        None => None,
    };
    let (store, path) = resolve_store(input)?;
    Ok(Box::new(
        ParquetReader::open(store, path, opts.n_vars, gene_dict, opts.chunk_size).await?,
    ))
}
