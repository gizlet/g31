//! A cold build reads the exact XML, UAPI and SDK inputs from the checkout.
//! Never extract an archive-supplied path or install a partially checked set.
use super::{SDK_LOCK, Source, inputs, sources};
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    io::{Read, Write},
    path::Path,
    process::{Command, Stdio},
};

const ARCHIVE: &str = "registry/inputs.tar.xz";
const CAP: u64 = 16 * 1024 * 1024;

fn xz() -> Command {
    let mut cmd = Command::new("xz");
    cmd.env_remove("XZ_OPT")
        .env_remove("XZ_DEFAULTS")
        .args(["--threads=1", "--stdout"]);
    cmd
}
fn decompress(path: &Path) -> Result<Vec<u8>> {
    ensure!(
        path.is_file() && !path.is_symlink() && path.metadata()?.len() <= CAP,
        "missing regular registry bundle"
    );
    let mut child = xz()
        .args(["--decompress", "--memlimit-decompress=64MiB"])
        .arg(path)
        .stdout(Stdio::piped())
        .spawn()
        .context("decompressing registry inputs requires xz")?;
    let mut raw = Vec::new();
    let read = child
        .stdout
        .take()
        .context("missing xz pipe")?
        .take(CAP + 1)
        .read_to_end(&mut raw);
    let status = child.wait()?;
    ensure!(
        read? as u64 <= CAP && status.success(),
        "invalid or oversized registry archive"
    );
    Ok(raw)
}
fn encode(list: &[Source<'_>], contents: &[Vec<u8>]) -> Result<Vec<u8>> {
    let mut tar = tar::Builder::new(Vec::new());
    for (src, data) in list.iter().zip(contents) {
        let mut h = tar::Header::new_gnu();
        h.set_mode(0o644);
        h.set_mtime(0);
        h.set_uid(0);
        h.set_gid(0);
        h.set_entry_type(tar::EntryType::Regular);
        h.set_size(data.len() as u64);
        tar.append_data(&mut h, &src.file, data.as_slice())?;
    }
    Ok(tar.into_inner()?)
}

fn validate(raw: &[u8], list: &[Source<'_>]) -> Result<Vec<Vec<u8>>> {
    let mut tar = tar::Archive::new(raw);
    let mut entries = tar.entries()?.raw(true);
    let mut contents = Vec::new();
    for src in list {
        let mut entry = entries.next().context("truncated registry bundle")??;
        ensure!(
            entry.path_bytes() == src.file.as_bytes()
                && entry.header().entry_type() == tar::EntryType::Regular,
            "expected regular input {}",
            src.file
        );
        let mut data = Vec::new();
        entry.read_to_end(&mut data)?;
        ensure!(
            crate::build::digest(&data) == src.sha,
            "registry digest mismatch for {}",
            src.file
        );
        contents.push(data);
    }
    ensure!(
        entries.next().is_none() && encode(list, &contents)? == raw,
        "extra data or unexpected registry archive metadata"
    );
    Ok(contents)
}

fn notices(list: &[Source<'_>]) -> Result<()> {
    let dir = Path::new("registry/licenses");
    let mut checked = std::collections::BTreeSet::new();
    let manifest = fs::read_to_string(dir.join("SHA256SUMS"))?;
    for line in manifest.lines() {
        let (sha, name) = line.split_once("  ").context("invalid notice checksum")?;
        ensure!(
            Path::new(name)
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)))
                && checked.insert(name)
                && crate::build::file_hash(dir.join(name))? == sha,
            "unexpected or modified notice {name}"
        );
    }
    ensure!(
        checked.contains("inputs.tsv") && checked.contains("sources.tsv"),
        "missing upstream inventory"
    );
    let mut remaining = list
        .iter()
        .map(|s| (s.file.as_str(), s))
        .collect::<std::collections::BTreeMap<_, _>>();
    for row in fs::read_to_string(dir.join("inputs.tsv"))?.lines().skip(1) {
        let mut fields = row.split('\t');
        let name = fields.next().context("missing archive path")?;
        let src = remaining
            .remove(name)
            .with_context(|| format!("unrecognized notice {name}"))?;
        ensure!(
            fields.next() == Some(src.sha)
                && fields.next().is_some_and(|s| !s.is_empty())
                && fields
                    .next()
                    .is_some_and(|s| s.split('|').all(|file| checked.contains(file)))
                && fields.next() == Some(src.url.as_str())
                && fields.next().is_none(),
            "stale notice for {name}"
        );
    }
    ensure!(remaining.is_empty(), "missing input notices");
    Ok(())
}

pub(super) fn check(install: bool) -> Result<()> {
    let list = sources(SDK_LOCK)?;
    notices(&list)?;
    let raw = decompress(Path::new(ARCHIVE))?;
    let contents = validate(&raw, &list)?;
    if install {
        for (src, data) in list.iter().zip(contents) {
            let path = src.cache_path()?;
            if !path.try_exists()? {
                fs::create_dir_all(path.parent().context("registry path")?)?;
                let stage = path.with_extension(format!("part-{}", std::process::id()));
                let mut file = fs::File::create_new(&stage)?;
                let result = file
                    .write_all(&data)
                    .and_then(|_| fs::rename(&stage, &path));
                if result.is_err() {
                    let _ = fs::remove_file(stage);
                }
                result?;
            }
            src.materialize(false)?;
        }
    }
    Ok(())
}

/// Explicit maintainer action. Load exactly the locked files, never local
/// object files, stale headers or symlinks left over from previous runs.
pub fn pack() -> Result<()> {
    inputs(true)?;
    let list = sources(SDK_LOCK)?;
    let data = list
        .iter()
        .map(|src| Ok(fs::read(src.cache_path()?)?))
        .collect::<Result<Vec<_>>>()?;
    let raw = encode(&list, &data)?;
    validate(&raw, &list)?;
    let stage = Path::new(ARCHIVE).with_extension(format!("part-{}", std::process::id()));
    let stage_file = fs::File::create_new(&stage)?;
    let result = (|| -> Result<()> {
        let mut child = xz()
            .args(["-6", "--check=crc64"])
            .stdin(Stdio::piped())
            .stdout(stage_file)
            .spawn()?;
        let write = child
            .stdin
            .take()
            .context("missing compression pipe")?
            .write_all(&raw);
        let status = child.wait()?;
        write?;
        ensure!(
            status.success() && decompress(&stage)? == raw,
            "registry compression failed"
        );
        fs::rename(&stage, ARCHIVE)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(stage);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bundle_is_a_closed_ordered_set_of_locked_inputs() {
        let sha = crate::build::digest(b"pinned");
        let entry = |name: &str| Source {
            file: name.into(),
            sha: &sha,
            url: String::new(),
        };
        let files = [entry("gl.xml"), entry("sdk/include/gbm.h")];
        let data = [b"pinned".to_vec(), b"pinned".to_vec()];
        let raw = encode(&files, &data).unwrap();
        assert_eq!(validate(&raw, &files).unwrap(), data);
        for invalid in [
            encode(&files[..1], &data).unwrap(),
            encode(&[entry("gl.xml"), entry("gl.xml")], &data).unwrap(),
            encode(&files, &[Vec::new(), data[1].clone()]).unwrap(),
            [raw.as_slice(), b"trailing"].concat(),
            raw[..raw.len() - 512].to_vec(),
        ] {
            assert!(validate(&invalid, &files).is_err());
        }
    }
}
