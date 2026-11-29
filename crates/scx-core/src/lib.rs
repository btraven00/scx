// Row-range APIs and zarrs subsets take `Vec<Range>`; a one-range vec is
// the intended value there, not a mistyped `(a..b).collect()`.
#![allow(clippy::single_range_in_vec_init)]
// Test fixtures may write timed HDF5; only writers must stay untimed.
#![cfg_attr(test, allow(clippy::disallowed_methods))]

// The raw-byte paths (HDF5 chunk fast path, NPY) treat buffers as
// little-endian values in place.
#[cfg(target_endian = "big")]
compile_error!("scx-core assumes a little-endian target");

pub mod api;
#[cfg(feature = "bixverse")]
pub mod bixverse;
pub mod bpcells;
pub(crate) mod categorical;
pub mod concat;
pub mod detect;
pub mod diff;
pub mod dtype;
pub mod error;
mod factory;
pub use factory::{open, OpenOptions};
pub mod h5;
pub mod h5_chunk;
mod h5_json;
pub mod h5_str;
pub mod h5ad;
pub mod h5bpcells;
pub mod h5mu;
pub mod h5seurat;
pub mod ir;
pub mod merge;
pub mod mtx;
#[cfg(feature = "net")]
pub mod net;
pub mod npy;
#[cfg(feature = "net")]
pub mod parquet;
pub mod provenance;
pub mod rds;
pub mod sparse;
pub mod spool;
pub mod stream;
pub mod subset;
pub mod tenx;
pub mod transpose;
pub mod validate;
pub mod visium;
#[cfg(feature = "zarr")]
pub mod zarr_ad;

#[cfg(test)]
#[path = "../tests/common/golden.rs"]
mod golden;
