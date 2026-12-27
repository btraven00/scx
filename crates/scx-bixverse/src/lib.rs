//! bixverse stores as scx input.
//!
//! A separate crate because bixverse's own export crate depends on `scx-core`:
//! with the reader in there, the two would depend on each other.

mod reader;

use std::path::Path;

pub use reader::{BixverseLayer, BixverseReader};
use scx_core::detect::{detect, Format};
use scx_core::error::Result;
use scx_core::stream::DatasetReader;
use scx_core::OpenOptions;

/// [`scx_core::open`] that also opens bixverse stores.
///
/// `opts.layer` picks the layer of a store: `"norm"` for the normalised one,
/// anything else for the raw counts.
pub async fn open(input: &str, opts: &OpenOptions) -> Result<Box<dyn DatasetReader + Send>> {
    #[cfg(feature = "net")]
    if scx_core::net::is_network_url(input) && !scx_core::net::reads_by_range(input) {
        use scx_core::error::ScxError;
        use scx_core::spool::{spool, Spooled};

        let spool = spool(input, opts.source_hash).await?;
        let path = spool.path().to_string_lossy().into_owned();
        let inner = open_local(&path, opts).await.map_err(|e| match e {
            // Name the URL, not the temporary file.
            ScxError::InvalidFormat(m) if m.starts_with("could not detect format") => {
                ScxError::InvalidFormat(format!("could not detect the format of '{input}'"))
            }
            e => e,
        })?;
        return Ok(Box::new(Spooled::new(inner, spool)));
    }
    open_local(input, opts).await
}

async fn open_local(input: &str, opts: &OpenOptions) -> Result<Box<dyn DatasetReader + Send>> {
    let path = Path::new(input);
    if detect(path) != Some(Format::Bixverse) {
        return scx_core::open(input, opts).await;
    }
    let layer = match opts.layer.as_deref() {
        Some("norm") => BixverseLayer::Norm,
        _ => BixverseLayer::Raw,
    };
    Ok(Box::new(BixverseReader::open(
        path,
        opts.chunk_size,
        layer,
    )?))
}
