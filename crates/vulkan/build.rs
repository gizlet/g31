//! Fingerprint the code generator and cache format, independent of the
//! checkout path, directory enumeration order and source timestamps.
#[path = "../../abi/link.rs"]
mod link;
use sha2::{Digest, Sha256};
use std::{env, fs, io, path::Path};
fn hash(path: &Path, sum: &mut Sha256) -> io::Result<()> {
    if path.is_dir() {
        let mut paths = fs::read_dir(path)?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<io::Result<Vec<_>>>()?;
        paths.sort();
        for child in paths {
            if child.is_dir() || child.extension().is_some_and(|e| e == "rs") {
                hash(&child, sum)?
            }
        }
    } else {
        let data = fs::read(path)?;
        sum.update(path.as_os_str().as_encoded_bytes());
        sum.update([0]);
        sum.update((data.len() as u64).to_le_bytes());
        sum.update(data);
    }
    Ok(())
}
fn main() -> io::Result<()> {
    link::main();
    let mut hash_state = Sha256::new();
    for root in [
        "build.rs",
        "../../rust-toolchain.toml",
        "../compiler/src",
        "../bifrost/src",
        "../core/src/compute.rs",
        "../core/src/graphics.rs",
        "src/device/cache/blob.rs",
    ] {
        println!("cargo::rerun-if-changed={root}");
        hash(Path::new(root), &mut hash_state)?;
    }
    hash_state.update(env::var("TARGET").unwrap().as_bytes());
    println!(
        "cargo::rustc-env=G31_VK_COMPILER={:x}",
        hash_state.finalize()
    );
    Ok(())
}
