use crate::{
    build::{self, LIBS, file_hash},
    run,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

pub fn files(root: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for path in fs::read_dir(root)? {
        let e = path?;
        let ty = e.file_type()?;
        if ty.is_dir() {
            out.extend(files(&e.path())?);
        } else {
            ensure!(ty.is_file(), "unexpected file type: {}", e.path().display());
            out.push(e.path());
        }
    }
    out.sort();
    Ok(out)
}

/// Include modules newly created in the working tree. Profiles and probe
/// results are independent of the binary generation.
pub fn source_id() -> Result<String> {
    let mut hash = Sha256::new();
    for name in [
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        ".cargo",
        "abi",
        "crates",
        "tools",
        "packaging",
        "registry",
    ] {
        let p = Path::new(name);
        if name == "registry" && !p.exists() {
            continue;
        }
        for item in if p.is_dir() {
            files(p)?
        } else {
            vec![p.to_owned()]
        } {
            let name = item.to_str().context("non-UTF8 source path")?;
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            hash.update(file_hash(&item)?);
        }
    }
    Ok(format!("{:x}", hash.finalize()))
}
fn put(root: &Path, name: &str, data: impl AsRef<[u8]>) -> Result<()> {
    let p = root.join(name);
    fs::create_dir_all(p.parent().context("invalid destination")?)?;
    fs::write(&p, data)?;
    Ok(())
}
fn arch(root: &Path, archive: &Path) -> Result<()> {
    let mut tar = tar::Builder::new(fs::File::create(archive)?);
    for file in files(root)? {
        let rel = file.strip_prefix(root)?;
        let mut h = tar::Header::new_gnu();
        h.set_entry_type(tar::EntryType::Regular);
        h.set_uid(0);
        h.set_gid(0);
        h.set_mtime(1704067200);
        h.set_mode(if rel.starts_with("bin") { 0o755 } else { 0o644 });
        h.set_size(file.metadata()?.len());
        tar.append_data(&mut h, rel, fs::File::open(&file)?)?;
    }
    tar.finish()?;
    Ok(())
}
fn objcopy() -> PathBuf {
    if let Some(cmd) = env::var_os("OBJCOPY") {
        return cmd.into();
    }
    if cfg!(target_os = "macos") {
        for p in [
            "/opt/homebrew/opt/llvm/bin/llvm-objcopy",
            "/opt/homebrew/opt/llvm@22/bin/llvm-objcopy",
        ] {
            if Path::new(p).is_file() {
                return p.into();
            }
        }
        return "llvm-objcopy".into();
    }
    "objcopy".into()
}

fn payload(staged: &Path, root: &Path) -> Result<()> {
    let stamp: Value = serde_json::from_slice(
        &fs::read(staged.join("built.json")).context("run cargo xtask build first")?,
    )?;
    let source = source_id()?;
    ensure!(stamp["source"] == source, "sources changed after build");
    let mut abi = vec![];
    for (name, soname, required) in LIBS {
        let src = staged.join(soname);
        ensure!(
            stamp[soname] == file_hash(&src)?,
            "stale build output {soname}"
        );
        let part = if name == "glx" { "weston" } else { "runtime" };
        let metadata = build::audit(&fs::read(&src)?, soname, required)?;
        let id = metadata["build_id"].as_str().context("build id")?;
        let debug = root.join(format!(
            "symbols/lib/debug/.build-id/{}/{}.debug",
            &id[..2],
            &id[2..]
        ));
        let dest = root.join(part).join("lib").join(soname);
        fs::create_dir_all(debug.parent().unwrap())?;
        fs::create_dir_all(dest.parent().unwrap())?;
        run(Command::new(objcopy())
            .arg("--only-keep-debug")
            .arg(&src)
            .arg(&debug))?;
        run(Command::new(objcopy())
            .arg("--strip-unneeded")
            .arg(&src)
            .arg(&dest))?;
        let stripped = build::audit(&fs::read(&dest)?, soname, required)?;
        ensure!(stripped == metadata, "ABI changed stripping {soname}");
        abi.push(metadata);
    }
    let probe = staged.join("g31-probe");
    ensure!(
        stamp["g31-probe"] == file_hash(&probe)?,
        "stale board probe"
    );
    put(root, "fixtures/bin/g31-probe", fs::read(&probe)?)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(
            root.join("fixtures/bin/g31-probe"),
            fs::Permissions::from_mode(0o755),
        )?;
    }
    put(
        root,
        "runtime/share/glvnd/egl_vendor.d/50_g31.json",
        fs::read("packaging/50_g31.json")?,
    )?;
    put(
        root,
        "runtime/share/vulkan/icd.d/g31_icd.json",
        fs::read("packaging/g31_icd.json")?,
    )?;
    for part in ["runtime", "weston", "sdk", "fixtures"] {
        put(
            root,
            &format!("{part}/share/doc/g31/NOTICE"),
            fs::read("packaging/NOTICE")?,
        )?;
    }
    for path in files(Path::new("abi/include"))? {
        put(
            root,
            &format!("sdk/{}", path.strip_prefix("abi")?.display()),
            fs::read(&path)?,
        )?;
    }
    put(root, "sdk/examples/check.c", fs::read("abi/check.c")?)?;
    let parts = ["runtime", "weston", "sdk", "fixtures", "symbols"];
    let mut manifest = BTreeMap::new();
    for part in parts {
        arch(
            &root.join(part),
            &root.join(format!("g31-{part}-aarch64.tar")),
        )?;
    }
    for path in files(root)? {
        manifest.insert(path.strip_prefix(root)?.to_owned(), file_hash(&path)?);
    }
    let doc = json!({"schema":1,"source_sha256":source,"target":build::TARGET,
        "toolchain_sha256":file_hash("rust-toolchain.toml")?,"lock_sha256":file_hash("Cargo.lock")?,
        "abi":abi,"files":manifest,"qualification":"development"});
    put(root, "graphics.json", serde_json::to_vec_pretty(&doc)?)?;
    manifest.insert(
        PathBuf::from("graphics.json"),
        file_hash(root.join("graphics.json"))?,
    );
    let sums = manifest
        .iter()
        .map(|(p, h)| format!("{h}  {}\n", p.display()))
        .collect::<String>();
    put(root, "SHA256SUMS", sums)?;
    Ok(())
}
pub fn package(staged: &Path, out: &Path) -> Result<()> {
    // Never recursively delete an arbitrary output directory. Swap complete
    // payloads only after all inputs and the stripped ABI have been checked.
    let parent = out.parent().context("invalid output")?;
    let tmp = parent.join(format!(".g31-stage-{}", std::process::id()));
    fs::create_dir(&tmp)?;
    if let Err(e) = payload(staged, &tmp) {
        fs::remove_dir_all(&tmp)?;
        return Err(e);
    }
    if out.exists() {
        let old = parent.join(format!(".g31-old-{}", std::process::id()));
        ensure!(
            out.is_dir() && !out.is_symlink() && !old.exists(),
            "invalid existing output"
        );
        ensure!(
            matches_existing(out)?,
            "refusing to replace unrecognized or modified package"
        );
        fs::rename(out, &old)?;
        if let Err(e) = fs::rename(&tmp, out) {
            fs::rename(old, out)?;
            return Err(e.into());
        }
        fs::remove_dir_all(old)?;
    } else {
        fs::rename(tmp, out)?;
    }
    Ok(())
}

fn matches_existing(out: &Path) -> Result<bool> {
    let sums = out.join("SHA256SUMS");
    if !sums.is_file() {
        return Ok(false);
    }
    let mut content = String::new();
    for f in files(out)? {
        if f != sums {
            content.push_str(&format!(
                "{}  {}\n",
                file_hash(&f)?,
                f.strip_prefix(out)?.display()
            ));
        }
    }
    Ok(content == fs::read_to_string(sums)?)
}

pub fn probe_egl() -> Result<()> {
    ensure!(
        build::native(),
        "Linux AArch64 is required for a staged EGL loader probe"
    );
    let runtime = Path::new("dist/runtime").canonicalize()?;
    let path = Path::new("target/g31-egl-loader");
    fs::create_dir_all("target")?;
    run(Command::new("cc")
        .args([
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "abi/egl_loader.c",
            "-ldl",
            "-o",
        ])
        .arg(path))?;
    run(Command::new(path)
        .env_remove("__EGL_VENDOR_LIBRARY_FILENAMES")
        .env(
            "__EGL_VENDOR_LIBRARY_DIRS",
            runtime.join("share/glvnd/egl_vendor.d"),
        )
        .env("LD_LIBRARY_PATH", runtime.join("lib"))
        .arg(runtime.join("lib")))
}

/// Compare two clean builds, including stripped ELF files and debug indices.
pub fn reproduce() -> Result<()> {
    let tmp = PathBuf::from(format!("target/repro-{}", std::process::id()));
    fs::create_dir_all("target")?;
    fs::create_dir(&tmp)?;
    let a = tmp.join("a");
    let b = tmp.join("b");
    let one = build::build(&a)?;
    package(&one, &a.join("dist"))?;
    let two = build::build(&b)?;
    package(&two, &b.join("dist"))?;
    for name in ["g31/built.json", "dist/SHA256SUMS"] {
        ensure!(
            fs::read(a.join(name))? == fs::read(b.join(name))?,
            "non-reproducible {name}, inspect {}",
            tmp.display()
        );
    }
    package(&one, Path::new("dist"))?;
    ensure!(
        fs::read(a.join("dist/SHA256SUMS"))? == fs::read("dist/SHA256SUMS")?,
        "package changed during staging"
    );
    fs::remove_dir_all(tmp)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn archive_order_and_metadata_are_stable() {
        let base = env::current_dir()
            .unwrap()
            .join("../../target")
            .join(format!("pack-test-{}", std::process::id()));
        fs::create_dir_all(&base).unwrap();
        let tree = base.join("tree");
        put(&tree, "share/data", "bytes").unwrap();
        put(&tree, "bin/probe", "test").unwrap();
        let output = base.join("package.tar");
        arch(&tree, &output).unwrap();
        let a = file_hash(&output).unwrap();
        fs::remove_file(tree.join("share/data")).unwrap();
        put(&tree, "share/data", "bytes").unwrap();
        arch(&tree, &output).unwrap();
        assert_eq!(a, file_hash(&output).unwrap());
        let mut tar = tar::Archive::new(fs::File::open(output).unwrap());
        let mut entries = tar.entries().unwrap();
        let h = entries.next().unwrap().unwrap();
        assert_eq!(h.path().unwrap().as_ref(), Path::new("bin/probe"));
        assert_eq!(h.header().mode().unwrap(), 0o755);
        assert_eq!(h.header().mtime().unwrap(), 1704067200);
        assert!(!matches_existing(&tree).unwrap());
        fs::remove_dir_all(base).unwrap();
    }
}
