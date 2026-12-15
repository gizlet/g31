//! Data-only reproductions. Never execute a command from a failure bundle.
use crate::build::digest;
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{fs, path::Path};
#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Encoding {
    Glsl,
    Spirv,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    schema: u32,
    encoding: Encoding,
    input_sha256: String,
    expected: String,
    #[serde(default)]
    entry: Option<String>,
    #[serde(default)]
    specialization: Vec<(u32, u32)>,
}
fn read(path: &Path, max: u64) -> Result<Vec<u8>> {
    let meta = path.symlink_metadata()?;
    ensure!(meta.is_file() && meta.len() <= max, "invalid input file");
    Ok(fs::read(path)?)
}
fn compute(c: &Case, bytes: &[u8]) -> Result<String> {
    ensure!(
        c.schema == 1 && digest(bytes) == c.input_sha256,
        "unknown schema or input mismatch"
    );
    let kernel = match c.encoding {
        Encoding::Glsl => {
            ensure!(
                c.entry.is_none() && c.specialization.is_empty(),
                "invalid GLSL options"
            );
            g31_compiler::glsl::compile_compute(std::str::from_utf8(bytes)?)
                .map(|m| m.kernel)
                .map_err(|d| d.to_string())
        }
        Encoding::Spirv => g31_compiler::spirv::compile_spirv(
            bytes,
            c.entry.as_deref().unwrap_or("main"),
            &c.specialization,
        )
        .map(|m| m.kernel)
        .map_err(|d| format!("{d:?}")),
    };
    Ok(match kernel {
        Ok(k) => format!("code:{}", digest(k.code())),
        Err(msg) => format!("error:{msg}"),
    })
}
pub fn replay(directory: &Path) -> Result<()> {
    let c: Case = toml::from_str(std::str::from_utf8(&read(
        &directory.join("case.toml"),
        65536,
    )?)?)?;
    let bytes = read(&directory.join("input"), 4 * 1024 * 1024)?;
    let got = compute(&c, &bytes)?;
    ensure!(
        got == c.expected,
        "replay mismatch: expected {:?}, got {:?}",
        c.expected,
        got
    );
    eprintln!("{} matched {got}", directory.display());
    Ok(())
}
pub fn suite() -> Result<()> {
    let mut paths = fs::read_dir("tests/replay")?
        .map(|p| p.map(|e| e.path()))
        .collect::<Result<Vec<_>, _>>()?;
    paths.sort();
    ensure!(!paths.is_empty(), "empty replay suite");
    for path in paths {
        ensure!(path.symlink_metadata()?.is_dir(), "non-directory in suite");
        replay(&path)?
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_digest_checked_before_compile() {
        let c: Case =
            toml::from_str(include_str!("../../../tests/replay/short-spirv/case.toml")).unwrap();
        let input = include_bytes!("../../../tests/replay/short-spirv/input");
        assert_eq!(compute(&c, input).unwrap(), c.expected);
        assert!(compute(&c, &input[..3]).is_err());
    }
}
