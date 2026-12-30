use crate::{profile, run};
use anyhow::{Context, Result, ensure};
use goblin::elf::{Elf, dynamic, header};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

pub const TARGET: &str = "aarch64-unknown-linux-gnu";
pub const LIBS: [(&str, &str, &[&str]); 5] = [
    ("core", "libg31_core.so.1", &["g31_get_api_v1"]),
    ("egl", "libEGL_g31.so.0", &["__egl_Main"]),
    (
        "gbm",
        "libgbm.so.1",
        &[
            "gbm_create_device",
            "gbm_device_destroy",
            "gbm_bo_create",
            "gbm_bo_destroy",
            "gbm_bo_get_fd",
            "gbm_bo_get_handle",
        ],
    ),
    ("glx", "libGLX_g31.so.0", &["__glx_Main"]),
    (
        "vulkan",
        "libvulkan_g31.so",
        &[
            "vk_icdGetInstanceProcAddr",
            "vk_icdGetPhysicalDeviceProcAddr",
            "vk_icdNegotiateLoaderICDInterfaceVersion",
        ],
    ),
];

pub fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
pub fn file_hash(p: impl AsRef<Path>) -> Result<String> {
    Ok(digest(&fs::read(p.as_ref()).with_context(|| {
        format!("reading {}", p.as_ref().display())
    })?))
}
pub fn native() -> bool {
    cfg!(all(target_arch = "aarch64", target_os = "linux"))
}
pub fn audit(bytes: &[u8], soname: &str, expected: &[&str]) -> Result<Value> {
    let elf = Elf::parse(bytes)?;
    ensure!(
        elf.is_64
            && elf.little_endian
            && elf.header.e_machine == header::EM_AARCH64
            && elf.header.e_type == header::ET_DYN,
        "requires little endian ARM64 ELF shared object"
    );
    ensure!(
        elf.soname == Some(soname) && elf.interpreter.is_none(),
        "unexpected SONAME or interpreter for {soname}"
    );
    ensure!(
        elf.rpaths.is_empty() && elf.runpaths.is_empty(),
        "unexpected search path"
    );
    let dyns = &elf
        .dynamic
        .as_ref()
        .context("missing dynamic section")?
        .dyns;
    ensure!(
        !dyns.iter().any(|d| d.d_tag == dynamic::DT_TEXTREL
            || (d.d_tag == dynamic::DT_FLAGS && d.d_val & dynamic::DF_TEXTREL != 0)),
        "text relocations"
    );
    let core = LIBS[0].1;
    let has_core = elf.libraries.contains(&core);
    ensure!(
        has_core == (core != soname),
        "only front ends must link the shared core"
    );
    if soname == core {
        ensure!(
            dyns.iter()
                .any(|d| d.d_tag == dynamic::DT_FLAGS_1 && d.d_val & dynamic::DF_1_NODELETE != 0),
            "core must have DF_1_NODELETE"
        );
    }
    for name in &elf.libraries {
        ensure!(
            matches!(
                *name,
                "libc.so.6"
                    | "libm.so.6"
                    | "libgcc_s.so.1"
                    | "libdl.so.2"
                    | "libpthread.so.0"
                    | "ld-linux-aarch64.so.1"
                    | "librt.so.1"
            ) || *name == core,
            "unexpected dependency {name}"
        );
    }
    let mut symbols = BTreeSet::new();
    let mut query = false;
    for s in &elf.dynsyms {
        let name = elf
            .dynstrtab
            .get_at(s.st_name)
            .context("missing dynamic symbol name")?;
        if s.st_shndx == 0 {
            query |= name == "g31_get_api_v1";
            continue;
        }
        if s.st_bind() != 0 && !name.is_empty() {
            symbols.insert(name);
        }
    }
    ensure!(query == has_core, "bad private table reference");
    for s in expected {
        ensure!(symbols.contains(s), "missing {s} from {soname}");
    }
    for s in &symbols {
        ensure!(
            expected.contains(s) || (soname == "libgbm.so.1" && s.starts_with("gbm_")),
            "unexpected export {s}"
        );
    }
    let mut versions = BTreeSet::new();
    for need in elf.verneed.iter().flat_map(|v| v.iter()) {
        for aux in need.iter() {
            let v = elf
                .dynstrtab
                .get_at(aux.vna_name)
                .context("bad symbol version")?;
            if let Some(version) = v.strip_prefix("GLIBC_") {
                let vnum = version
                    .split('.')
                    .map(str::parse::<u32>)
                    .collect::<Result<Vec<_>, _>>()?;
                ensure!(vnum.as_slice() <= &[2, 43][..], "requires unsupported {v}");
            }
            versions.insert(v);
        }
    }
    let mut id = None;
    for note in elf.iter_note_headers(bytes).context("missing note")? {
        let n = note?;
        if n.name == "GNU" && n.n_type == 3 {
            ensure!(
                n.desc.len() == 20 && id.is_none(),
                "expected a single SHA1 build ID"
            );
            id = Some(
                n.desc
                    .iter()
                    .map(|x| format!("{x:02x}"))
                    .collect::<String>(),
            );
        }
    }
    Ok(
        json!({"build_id":id.context("missing GNU build ID")?,"soname":soname,"needed":elf.libraries,"symbols":symbols,"versions":versions}),
    )
}
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Driver,
    /// One that writes down which code runs.
    Recorder,
}
fn cargo(target: &Path, kind: Kind) -> Result<Command> {
    let mut c = Command::new("cargo");
    let root = env::current_dir()?;
    let home = env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env::var_os("HOME").unwrap_or_default()).join(".cargo"));
    ensure!(
        !root.to_string_lossy().contains(' ') && !home.to_string_lossy().contains(' '),
        "use a path without spaces for reproducible remapping"
    );
    let profile = match kind {
        Kind::Driver => profile::uses(&root)?,
        Kind::Recorder => profile::RECORDS.into(),
    };
    profile::build_with_plain_names(&mut c)?;
    if kind == Kind::Recorder && !native() {
        profile::build_with_zig(&mut c)?;
    }
    c.env("SOURCE_DATE_EPOCH","1704067200").env("LC_ALL","C").env("TZ","UTC")
     .env("CARGO_TARGET_DIR",target).env_remove("CARGO_ENCODED_RUSTFLAGS")
     .env("RUSTFLAGS",format!("--remap-path-prefix={}=. --remap-path-prefix={}=/cargo --remap-path-prefix={}=/target{profile}",root.display(),home.display(),target.display()))
     .arg(if native(){"build"}else{"zigbuild"})
     .args(["--offline","--locked","--release","--target",TARGET]);
    Ok(c)
}
pub fn build(target: &Path) -> Result<PathBuf> {
    build_as(target, Kind::Driver)
}
pub fn build_recorder(target: &Path) -> Result<PathBuf> {
    build_as(target, Kind::Recorder)
}
fn build_as(target: &Path, kind: Kind) -> Result<PathBuf> {
    // Direct builds and archive jobs must reject the same stale contracts
    // as a full verify, even when an earlier CI job used a different tree.
    crate::registry::check(false)?;
    let source = crate::package::source_id()?;
    fs::create_dir_all(target)?;
    let target = target.canonicalize()?;
    let staged = target.join("g31");
    fs::create_dir_all(&staged)?;
    let commit = staged.join("built.json");
    if commit.exists() {
        fs::remove_file(&commit)?
    }
    let out = target.join(TARGET).join("release");
    let mut c = cargo(&target, kind)?;
    c.args(["-p", "g31-core"]);
    if kind == Kind::Driver {
        c.args(["-p", "g31-probe"]);
    }
    run(&mut c)?;
    fs::copy(out.join("libg31_core.so"), staged.join(LIBS[0].1))?;
    if kind == Kind::Driver {
        fs::copy(out.join("g31-probe"), staged.join("g31-probe"))?;
    }
    let mut c = cargo(&target, kind)?;
    c.env("G31_CORE_DIR", &staged);
    for (name, _, _) in &LIBS[1..] {
        c.arg("-p").arg(format!("g31-{name}"));
    }
    run(&mut c)?;
    let mut table = serde_json::Map::new();
    table.insert("source".into(), json!(source));
    for (name, soname, exports) in LIBS {
        let dst = staged.join(soname);
        if name != "core" {
            fs::copy(out.join(format!("libg31_{name}.so")), &dst)?;
        }
        let data = fs::read(dst)?;
        audit(&data, soname, exports).with_context(|| format!("checking {soname}"))?;
        table.insert(soname.into(), json!(digest(&data)));
    }
    if kind == Kind::Recorder {
        return Ok(staged);
    }
    table.insert(
        "g31-probe".into(),
        json!(file_hash(staged.join("g31-probe"))?),
    );
    if native() {
        let path = staged.join("abi-check");
        run(Command::new("cc")
            .args(["-Iabi/include", "abi/check.c", "-o"])
            .arg(&path)
            .arg("-L")
            .arg(&staged)
            .arg("-l:libg31_core.so.1"))?;
        run(Command::new(path).env("LD_LIBRARY_PATH", &staged))?;
    }
    ensure!(
        source == crate::package::source_id()?,
        "driver sources changed during build"
    );
    fs::write(commit, serde_json::to_vec_pretty(&table)?)?;
    Ok(staged)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn corrupt_elf_is_rejected() {
        for bytes in [b"MZ".as_slice(), b"\x7fELF", &[0; 128]] {
            assert!(audit(bytes, "x", &[]).is_err());
        }
    }
}
