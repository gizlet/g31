//! Materialize only the six distributable candidate files. Pin all
//! sources before copying and independently verify the staged archives.
use super::super::{Candidate, hash, regular};
use anyhow::{Context, Result, ensure};
use std::{
    fs::{self, File, Metadata, OpenOptions},
    io::{self, Read},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
};

// Copy the manifest last. Candidate::load verifies this exact inventory,
// including the member hashes, target and ABI of each shared library.
const FILES: [&str; 6] = [
    "g31-runtime-aarch64.tar",
    "g31-weston-aarch64.tar",
    "g31-sdk-aarch64.tar",
    "g31-fixtures-aarch64.tar",
    "g31-symbols-aarch64.tar",
    "graphics.json",
];

pub(super) fn stage(manifest: &Path, expected_sha256: &str, directory: &Path) -> Result<()> {
    snapshot(manifest, expected_sha256, directory, |p| {
        Ok(Candidate::load(p)?.digest)
    })
}

fn check_dir(dir: &Path) -> Result<()> {
    for path in dir.ancestors().take_while(|p| !p.as_os_str().is_empty()) {
        ensure!(
            path.symlink_metadata()?.is_dir(),
            "invalid staging path {}",
            path.display()
        );
    }
    Ok(())
}

fn same(a: &Metadata, b: &Metadata) -> bool {
    a.is_file() && b.is_file() && a.dev() == b.dev() && a.ino() == b.ino()
}

fn unchanged(path: &Path, original: &Metadata) -> Result<()> {
    let now = path.symlink_metadata()?;
    ensure!(
        same(&now, original)
            && now.len() == original.len()
            && now.modified()? == original.modified()?
            && now.ctime() == original.ctime()
            && now.ctime_nsec() == original.ctime_nsec(),
        "candidate file changed: {}",
        path.display()
    );
    Ok(())
}

fn snapshot(
    manifest: &Path,
    expected: &str,
    directory: &Path,
    verify: impl Fn(&Path) -> Result<String>,
) -> Result<()> {
    ensure!(
        hash(expected) && manifest.file_name().is_some_and(|n| n == "graphics.json"),
        "invalid candidate identity"
    );
    ensure!(
        directory.is_absolute(),
        "staging directory must be absolute"
    );
    let source = manifest.parent().context("missing candidate directory")?;
    check_dir(source)?;
    check_dir(directory)?;
    ensure!(
        directory.read_dir()?.next().is_none(),
        "staging directory must be empty"
    );

    let mut inputs = Vec::with_capacity(FILES.len());
    for name in FILES {
        let path = regular(source, name)?;
        let input = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&path)?;
        let meta = input.metadata()?;
        unchanged(&path, &meta)?;
        inputs.push((path, input, meta));
    }
    ensure!(
        verify(manifest)? == expected,
        "source manifest digest mismatch"
    );

    let mut created: Vec<(PathBuf, File)> = Vec::with_capacity(FILES.len());
    let result = (|| {
        let mut copied = Vec::with_capacity(FILES.len());
        for (name, (_, input, meta)) in FILES.into_iter().zip(&mut inputs) {
            let path = directory.join(name);
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)?;
            created.push((path, file));
            let out = &mut created.last_mut().context("missing staged file")?.1;
            ensure!(
                io::copy(&mut input.take(meta.len()), out)? == meta.len(),
                "short or changed candidate file {name}"
            );
            out.sync_all()?;
            copied.push(out.metadata()?);
        }
        ensure!(
            verify(&directory.join("graphics.json"))? == expected,
            "staged manifest digest mismatch"
        );
        ensure!(
            verify(manifest)? == expected,
            "source changed during staging"
        );
        check_dir(source)?;
        check_dir(directory)?;
        for (path, _, meta) in &inputs {
            unchanged(path, meta)?;
        }
        for ((path, _), meta) in created.iter().zip(&copied) {
            ensure!(meta.nlink() == 1, "staged file must be independent");
            unchanged(path, meta)?;
        }
        ensure!(
            directory.read_dir()?.count() == FILES.len(),
            "unexpected entries in staging directory"
        );
        Ok(())
    })();
    if result.is_err() {
        // Do not remove files that another writer created or replaced.
        for (path, file) in created.into_iter().rev() {
            if let (Ok(current), Ok(ours)) = (path.symlink_metadata(), file.metadata())
                && same(&current, &ours)
            {
                let _ = fs::remove_file(path);
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build, package};
    use std::{collections::BTreeMap, os::unix::fs::symlink};

    struct Fixture(PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
    impl Fixture {
        fn new(label: &str) -> Self {
            let parent = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
            fs::create_dir_all(&parent).unwrap();
            let root = parent
                .canonicalize()
                .unwrap()
                .join(format!("stage-{}-{label}", std::process::id()));
            fs::create_dir(&root).unwrap();
            let f = Self(root);
            fs::create_dir(f.dst()).unwrap();
            let mut inventory = BTreeMap::new();
            for part in ["runtime", "weston", "sdk", "fixtures", "symbols"] {
                let key = format!("g31-{part}-aarch64.tar");
                let file = f.0.join(&key);
                let mut tar = tar::Builder::new(File::create_new(&file).unwrap());
                let mut header = tar::Header::new_gnu();
                header.set_size(part.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                tar.append_data(&mut header, "member", part.as_bytes())
                    .unwrap();
                tar.finish().unwrap();
                fs::create_dir(f.0.join(part)).unwrap();
                let member = format!("{part}/member");
                fs::write(f.0.join(&member), part).unwrap();
                inventory.insert(member, build::digest(part.as_bytes()));
                inventory.insert(key, build::file_hash(&file).unwrap());
            }
            fs::write(f.manifest(), serde_json::to_vec(&inventory).unwrap()).unwrap();
            fs::write(f.0.join("SHA256SUMS"), "extra files stay in the source").unwrap();
            f
        }
        fn dst(&self) -> PathBuf {
            self.0.join("out")
        }
        fn manifest(&self) -> PathBuf {
            self.0.join("graphics.json")
        }
        fn digest(&self) -> String {
            build::file_hash(self.manifest()).unwrap()
        }
        fn copy(&self) -> Result<()> {
            snapshot(&self.manifest(), &self.digest(), &self.dst(), verify)
        }
    }
    // Only the ELF and SDK checks need an actual packaged build. Exercise
    // both levels of the real archive validation with tiny in-memory data.
    fn verify(path: &Path) -> Result<String> {
        let data = fs::read(path)?;
        let files = serde_json::from_slice(&data)?;
        package::verify_archives(path.parent().unwrap(), &files)?;
        Ok(build::digest(&data))
    }
    #[test]
    fn six_independent_files_without_loose_payloads() {
        let f = Fixture::new("valid");
        assert!(stage(&f.manifest(), &f.digest(), &f.dst()).is_err());
        assert!(snapshot(&f.manifest(), &"1".repeat(64), &f.dst(), verify).is_err());
        f.copy().unwrap();
        assert_eq!(f.dst().read_dir().unwrap().count(), 6);
        for name in FILES {
            let src = f.0.join(name);
            let dst = f.dst().join(name);
            assert_eq!(fs::read(&dst).unwrap(), fs::read(&src).unwrap());
            assert!(!same(&src.metadata().unwrap(), &dst.metadata().unwrap()));
        }
        fs::write(f.0.join(FILES[1]), b"new generation").unwrap();
        assert_eq!(verify(&f.dst().join("graphics.json")).unwrap(), f.digest());
        assert!(f.copy().is_err());
    }
    #[test]
    fn links_and_existing_entries_are_never_replaced() {
        let f = Fixture::new("links");
        let archive = f.0.join(FILES[4]);
        let old = f.0.join("original");
        fs::rename(&archive, &old).unwrap();
        symlink(&old, &archive).unwrap();
        assert!(f.copy().is_err());
        fs::remove_file(&archive).unwrap();
        fs::hard_link(&old, &archive).unwrap();
        let independent = f.0.join("independent");
        fs::create_dir(&independent).unwrap();
        snapshot(&f.manifest(), &f.digest(), &independent, verify).unwrap();
        assert_eq!(independent.join(FILES[4]).metadata().unwrap().nlink(), 1);
        fs::remove_file(&old).unwrap();
        let link = f.0.join("destination-link");
        symlink(f.dst(), &link).unwrap();
        assert!(snapshot(&f.manifest(), &f.digest(), &link, verify).is_err());
        let existing = f.dst().join(FILES[3]);
        let result = snapshot(&f.manifest(), &f.digest(), &f.dst(), |path| {
            let digest = verify(path)?;
            fs::write(&existing, b"preserve")?;
            Ok(digest)
        });
        assert!(result.is_err());
        assert_eq!(fs::read(existing).unwrap(), b"preserve");
        assert_eq!(f.dst().read_dir().unwrap().count(), 1);
    }
    #[test]
    fn a_mixed_or_changed_candidate_never_leaves_a_manifest() {
        for (label, name) in [("mixed", FILES[2]), ("manifest", "graphics.json")] {
            let f = Fixture::new(label);
            let result = snapshot(&f.manifest(), &f.digest(), &f.dst(), |p| {
                let digest = verify(p)?;
                if p == f.manifest() {
                    fs::write(f.0.join(name), b"other")?;
                }
                Ok(digest)
            });
            assert!(result.is_err());
            assert!(f.dst().read_dir().unwrap().next().is_none());
        }
    }
}
