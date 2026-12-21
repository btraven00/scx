//! Integration coverage for `scx convert --only/--exclude` (auxiliary-slot
//! filtering). Uses the committed `norman_subset.h5ad` fixture: asserts an
//! excluded slot is dropped from the output while X survives, and that
//! `--only`/`--exclude` are mutually exclusive.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use scx_core::h5ad::H5AdReader;
use scx_core::stream::DatasetReader;

fn binary() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_scx"))
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures")
        .join(name)
}

fn convert(input: &Path, out: &Path, extra: &[&str]) -> Output {
    let mut cmd = Command::new(binary());
    cmd.arg("convert").arg(input).arg(out);
    for a in extra {
        cmd.arg(a);
    }
    cmd.output().expect("failed to run scx convert")
}

fn layer_names(path: &Path) -> Vec<String> {
    let mut r = H5AdReader::open(path, 500).unwrap();
    futures::executor::block_on(r.layer_metas())
        .unwrap()
        .into_iter()
        .map(|m| m.name)
        .collect()
}

#[test]
fn exclude_drops_the_slot_but_keeps_x() {
    let input = fixture("norman_subset.h5ad");
    assert!(input.exists(), "committed fixture missing: {input:?}");

    // Control: a plain convert carries the source layer through, so the fixture
    // genuinely has a slot to drop.
    let plain = tempfile::NamedTempFile::with_suffix(".h5ad").unwrap();
    assert_eq!(convert(&input, plain.path(), &[]).status.code(), Some(0));
    assert!(
        !layer_names(plain.path()).is_empty(),
        "fixture must ship a layer for this test to mean anything"
    );

    // --exclude layers removes it; X still round-trips.
    let excl = tempfile::NamedTempFile::with_suffix(".h5ad").unwrap();
    let out = convert(&input, excl.path(), &["--exclude", "layers"]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        layer_names(excl.path()).is_empty(),
        "layers should be dropped by --exclude layers"
    );
    let r = H5AdReader::open(excl.path(), 500).unwrap();
    assert!(r.shape().0 > 0, "X/obs must survive slot filtering");
}

#[test]
fn only_and_exclude_are_mutually_exclusive() {
    let out = tempfile::NamedTempFile::with_suffix(".h5ad").unwrap();
    let res = convert(
        &fixture("norman_subset.h5ad"),
        out.path(),
        &["--only", "obsm", "--exclude", "obsp"],
    );
    assert_ne!(
        res.status.code(),
        Some(0),
        "--only + --exclude must conflict"
    );
    assert!(String::from_utf8_lossy(&res.stderr).contains("cannot be used with"));
}

/// `--x-slot layers/<name>` on h5ad output writes the matrix there, leaves /X
/// absent, and drops a source layer of the same name instead of writing it twice.
#[test]
fn x_slot_layer_on_h5ad_output() {
    let input = fixture("norman_subset.h5ad");
    let (src_nnz, src_layers) = {
        let mut r = H5AdReader::open(&input, 500).unwrap();
        (count_nnz(&mut r), layer_names(&input))
    };
    assert!(
        src_layers.contains(&"counts".to_string()),
        "fixture must have a counts layer"
    );

    let out = tempfile::NamedTempFile::with_suffix(".h5ad").unwrap();
    let res = convert(&input, out.path(), &["--x-slot", "layers/counts"]);
    assert_eq!(
        res.status.code(),
        Some(0),
        "stderr:\n{}",
        String::from_utf8_lossy(&res.stderr)
    );
    // The reader only falls back to a layer when /X is absent.
    let mut r = H5AdReader::open(out.path(), 500).unwrap();
    assert_eq!(r.x_source(), "layers/counts");
    assert_eq!(
        count_nnz(&mut r),
        src_nnz,
        "layers/counts must hold the source X"
    );
    assert!(!layer_names(out.path()).contains(&"counts".to_string()));

    let bad = convert(&input, out.path(), &["--x-slot", "obsm/counts"]);
    assert_ne!(
        bad.status.code(),
        Some(0),
        "non-layer slot must be rejected"
    );
}

fn count_nnz(r: &mut H5AdReader) -> usize {
    use futures::StreamExt;
    futures::executor::block_on(async {
        let mut n = 0;
        let mut s = r.x_stream();
        while let Some(c) = s.next().await {
            n += c.unwrap().data.indices.len();
        }
        n
    })
}

/// Regression: tiny_edge.h5ad has a CSC layer, which failed every conversion
/// of the file, even with `--exclude layers`. It now converts, carrying the
/// CSC layer through, and `--only` naming one layer keeps just that one.
#[test]
fn file_with_a_csc_layer_converts() {
    let input = fixture("tiny/tiny_edge.h5ad");
    let out = tempfile::NamedTempFile::with_suffix(".h5ad").unwrap();
    let res = convert(&input, out.path(), &[]);
    assert!(
        res.status.success(),
        "{}",
        String::from_utf8_lossy(&res.stderr)
    );
    let mut names = layer_names(out.path());
    names.sort();
    assert_eq!(names, ["csc", "dense"]);

    let res = convert(&input, out.path(), &["--exclude", "layers"]);
    assert!(
        res.status.success(),
        "{}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert!(layer_names(out.path()).is_empty());

    let res = convert(&input, out.path(), &["--only", "obs,var,layers:dense"]);
    assert!(
        res.status.success(),
        "{}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert_eq!(layer_names(out.path()), ["dense"]);
}

/// `--only obsm:<key>` keeps that embedding: the slot is read when only one of
/// its keys is named, as it already was for layers and obsp. Likewise varm.
#[test]
fn only_obsm_key_keeps_that_embedding() {
    let input = fixture("zarr/varied.h5ad");
    let out = tempfile::NamedTempFile::with_suffix(".h5ad").unwrap();
    let res = convert(
        &input,
        out.path(),
        &["--only", "obsm:int32,obsm:sparse_csr,varm:float32"],
    );
    assert_eq!(
        res.status.code(),
        Some(0),
        "stderr:\n{}",
        String::from_utf8_lossy(&res.stderr)
    );
    let mut r = H5AdReader::open(out.path(), 500).unwrap();
    let mut obsm: Vec<String> = futures::executor::block_on(r.obsm())
        .unwrap()
        .map
        .into_keys()
        .collect();
    obsm.sort();
    assert_eq!(obsm, ["int32", "sparse_csr"]);
    let varm = futures::executor::block_on(r.varm()).unwrap().map;
    assert_eq!(varm.keys().collect::<Vec<_>>(), ["float32"]);
}

/// `--shard-size` is refused for output other than Zarr.
#[test]
fn shard_size_is_refused_for_h5ad_output() {
    let input = fixture("norman_subset.h5ad");
    let dir = tempfile::tempdir().unwrap();
    let run = convert(&input, &dir.path().join("out.h5ad"), &["--shard-size", "1"]);
    assert!(!run.status.success());
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(stderr.contains("only applies to .zarr"), "{stderr}");
}

/// `--shard-size 1` writes 1 MiB shards: X with a little over one chunk of
/// values takes two files, where the default fits it in one two-chunk shard.
#[cfg(feature = "zarr")]
#[test]
fn shard_size_sets_the_shard_of_zarr_output() {
    use scx_core::dtype::{DataType, TypedVec};
    use scx_core::ir::{MatrixChunk, ObsTable, SparseMatrixCSR, VarTable};
    use scx_core::stream::DatasetWriter;
    use scx_core::zarr_ad::ZarrAdWriter;

    let n = (1usize << 18) + 5;
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("in.zarr");
    let mut w = ZarrAdWriter::create(&input, 1, n, DataType::F32).unwrap();
    futures::executor::block_on(async {
        let obs = ObsTable {
            index: vec!["c0".into()],
            columns: vec![],
        };
        let var = VarTable {
            index: (0..n).map(|i| format!("g{i}")).collect(),
            columns: vec![],
        };
        w.write_obs(&obs).await.unwrap();
        w.write_var(&var).await.unwrap();
        let chunk = MatrixChunk {
            row_offset: 0,
            nrows: 1,
            data: SparseMatrixCSR {
                shape: (1, n),
                indptr: vec![0, n as u64],
                indices: (0..n as u32).collect(),
                data: TypedVec::F32(vec![1.0; n]),
            },
        };
        w.write_x_chunk(&chunk).await.unwrap();
        w.finalize().await.unwrap();
    });

    for (name, extra, shard, files) in [
        ("default.zarr", &[][..], 1u64 << 19, 1),
        ("small.zarr", &["--shard-size", "1"][..], 1 << 18, 2),
    ] {
        let out = dir.path().join(name);
        let run = convert(&input, &out, extra);
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(run.status.success(), "{stderr}");
        let arr = out.join("X/data");
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(arr.join("zarr.json")).unwrap()).unwrap();
        assert_eq!(
            meta["chunk_grid"]["configuration"]["chunk_shape"],
            serde_json::json!([shard]),
            "{name}"
        );
        assert_eq!(std::fs::read_dir(arr.join("c")).unwrap().count(), files);
    }
}
