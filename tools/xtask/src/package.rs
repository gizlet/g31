mod compute;
mod discard;
mod images;
mod notice;
pub(crate) mod sdk;
mod texels;
use crate::{
    build::{self, LIBS, file_hash},
    run,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::Read,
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
        "tests",
    ] {
        let p = Path::new(name);
        ensure!(
            !p.is_symlink() && p.exists(),
            "missing or symlinked source root {name}"
        );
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
    ensure!(
        !staged.is_symlink() && !staged.join("built.json").is_symlink(),
        "symlinked build inputs"
    );
    let mut abi = vec![];
    for (name, soname, required) in LIBS {
        let src = staged.join(soname);
        ensure!(
            !src.is_symlink() && stamp[soname] == file_hash(&src)?,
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
        !probe.is_symlink() && stamp["g31-probe"] == file_hash(&probe)?,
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
    let notice = notice::bundle(Path::new("."))?;
    for part in ["runtime", "weston", "sdk", "fixtures", "symbols"] {
        put(
            root,
            &format!("{part}/share/doc/g31/NOTICE"),
            notice.as_bytes(),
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
    sdk::install(root)?;
    for (source, name) in [
        ("crates/egl/tests/board.c", "egl-board.c"),
        ("crates/egl/tests/compute.c", "egl-compute.c"),
        ("crates/egl/tests/indirect.c", "egl-indirect.c"),
        ("crates/egl/tests/copy.c", "egl-copy.c"),
        ("crates/egl/tests/gl-probe.h", "gl-probe.h"),
        ("crates/egl/tests/uniforms.c", "egl-uniforms.c"),
        ("crates/egl/tests/texels.c", "egl-texels.c"),
        ("crates/egl/tests/flat.c", "egl-flat.c"),
        ("crates/egl/tests/integers.c", "egl-integers.c"),
        ("crates/egl/tests/images.c", "egl-images.c"),
        ("crates/egl/tests/sampler.c", "egl-sampler.c"),
        ("crates/egl/tests/discard.c", "egl-discard.c"),
        ("crates/egl/tests/occlusion.c", "egl-occlusion.c"),
        ("crates/egl/tests/alpha.c", "egl-alpha.c"),
        ("crates/egl/tests/blocks.c", "egl-blocks.c"),
        ("crates/egl/tests/msaa.c", "egl-msaa.c"),
        ("crates/egl/tests/mrt.c", "egl-mrt.c"),
        ("crates/egl/tests/blend.c", "egl-blend.c"),
        ("crates/egl/tests/advanced.c", "egl-advanced.c"),
        ("crates/egl/tests/feedback.c", "egl-feedback.c"),
        ("crates/egl/tests/primitives.c", "egl-primitives.c"),
        ("crates/egl/tests/polygon.c", "egl-polygon.c"),
        ("crates/egl/tests/geometry.c", "egl-geometry.c"),
        ("crates/egl/tests/tessellation.c", "egl-tessellation.c"),
        ("crates/egl/tests/interop_loader.c", "egl-interop.c"),
        ("crates/glx/tests/loader.c", "glx-loader.c"),
        ("crates/glx/tests/probe.c", "glx-vendor.c"),
        ("crates/vulkan/tests/wsi_loader.c", "vulkan-wsi.c"),
        ("abi/egl_loader.c", "egl-loader.c"),
    ] {
        put(root, &format!("fixtures/src/{name}"), fs::read(source)?)?;
    }
    for input in COMPUTE_INPUTS {
        put(
            root,
            &format!("fixtures/src/{input}"),
            fs::read(format!("crates/compiler/tests/shaders/{input}"))?,
        )?;
    }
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
    ensure!(source_id()? == source, "sources changed while packaging");
    Ok(())
}
pub fn package(staged: &Path, out: &Path) -> Result<()> {
    let parent = out.parent().context("invalid output")?;
    let tmp = parent.join(format!(".g31-stage-{}", std::process::id()));
    fs::create_dir(&tmp)?;
    let result = payload(staged, &tmp).and_then(|()| install(&tmp, out));
    if result.is_err() && tmp.is_dir() {
        fs::remove_dir_all(tmp)?;
    }
    result
}

fn install(tmp: &Path, out: &Path) -> Result<()> {
    let old = tmp.with_file_name(format!(".g31-old-{}", std::process::id()));
    ensure!(
        !out.is_symlink() && !old.is_symlink() && !old.try_exists()?,
        "invalid package destination"
    );
    if !out.try_exists()? {
        fs::rename(tmp, out)?;
        return Ok(());
    }
    ensure!(
        matches_existing(out)?,
        "refusing to replace unrecognized or modified package"
    );
    fs::rename(out, &old)?;
    if let Err(e) = fs::rename(tmp, out) {
        fs::rename(old, out)?;
        return Err(e.into());
    }
    fs::remove_dir_all(old)?;
    Ok(())
}

// Even a valid SHA256SUMS alone does not authorize deleting unrelated data.
// Require a complete, unmodified development package and its exact inventory.
fn matches_existing(out: &Path) -> Result<bool> {
    let sums = out.join("SHA256SUMS");
    let manifest = out.join("graphics.json");
    if !out.is_dir()
        || out.is_symlink()
        || !sums.is_file()
        || !manifest.is_file()
        || sums.is_symlink()
        || manifest.is_symlink()
    {
        return Ok(false);
    }
    let doc: Value = serde_json::from_slice(&fs::read(&manifest)?)?;
    if doc["schema"] != 1 || doc["target"] != build::TARGET || doc["qualification"] != "development"
    {
        return Ok(false);
    }
    let inventory: BTreeMap<String, String> = serde_json::from_value(doc["files"].clone())?;
    let mut actual = BTreeMap::new();
    let mut content = String::new();
    for file in files(out)? {
        if file == sums {
            continue;
        }
        let relative = file
            .strip_prefix(out)?
            .to_str()
            .context("non-UTF8 output")?;
        let digest = file_hash(&file)?;
        content.push_str(&format!("{digest}  {relative}\n"));
        if file != manifest {
            actual.insert(relative.to_owned(), digest);
        }
    }
    if content != fs::read_to_string(sums)? || inventory != actual {
        return Ok(false);
    }
    // An untracked empty directory may also belong to the user.
    let mut pending = vec![out.to_owned()];
    while let Some(dir) = pending.pop() {
        let mut entries = fs::read_dir(dir)?.peekable();
        if entries.peek().is_none() {
            return Ok(false);
        }
        for entry in entries {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                pending.push(entry.path());
            }
        }
    }
    let libraries = verify_archives(out, &inventory)?;
    Ok(LIBS
        .iter()
        .all(|(_, soname, _)| libraries.contains_key(*soname)))
}

const COMPUTE_INPUTS: [&str; 3] = [
    "indexed-es.comp",
    "indexed-fma-es.comp",
    "indexed-local-es.comp",
];

/// Build from the actual development package. Keep the system software
/// vendor separate from the staged libraries and from any device evidence.
pub fn gles_reference() -> Result<()> {
    ensure!(build::native(), "the GLES reference requires Linux AArch64");
    crate::verdict::verify_package(Path::new("dist/graphics.json"))?;
    let inputs = Path::new("dist/fixtures/src").canonicalize()?;
    let dir = Path::new("target/gles-reference");
    fs::create_dir_all(dir)?;
    for (fixture, name, verify) in [
        (
            "uniforms",
            "UBO",
            verify_recorded_uniforms as fn(&str) -> Result<()>,
        ),
        ("texels", "texture selector", texels::recorded),
        ("flat", "flat selector", texels::flat_recorded),
        ("integers", "integer texel", texels::integer_recorded),
        ("images", "image store", images::recorded),
    ] {
        record_fixture(
            &inputs.join(format!("egl-{fixture}.c")),
            &dir.join(format!("{fixture}-record")),
            name,
            verify,
            fixture,
        )?;
    }
    for fixture in [
        "board",
        "compute",
        "indirect",
        "copy",
        "uniforms",
        "texels",
        "flat",
        "integers",
        "images",
        "sampler",
        "discard",
        "occlusion",
        "alpha",
        "blocks",
        "msaa",
        "mrt",
        "blend",
        "advanced",
        "feedback",
        "primitives",
        "polygon",
        "geometry",
        "tessellation",
    ] {
        let app = dir.join(fixture);
        let mut cc = Command::new("cc");
        cc.args([
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-Idist/sdk/include",
            "-Ldist/sdk/lib",
        ])
        .arg(inputs.join(format!("egl-{fixture}.c")))
        .arg("-lEGL");
        if !matches!(fixture, "board" | "compute" | "indirect" | "advanced") {
            cc.args(["-Wl,--no-as-needed", "-lOpenGL"]);
        }
        cc.args(["-lGLESv2", "-lgbm"]);
        if fixture == "advanced" {
            cc.arg("-lm");
        }
        run(cc.arg("-o").arg(&app))?;
        run_gles_reference(fixture, &app, &inputs, false)?;
        if matches!(
            fixture,
            "compute"
                | "uniforms"
                | "texels"
                | "flat"
                | "integers"
                | "images"
                | "occlusion"
                | "alpha"
        ) {
            // Mesa version overrides are process-wide.
            run_gles_reference(fixture, &app, &inputs, true)?;
        }
    }
    Ok(())
}

// Some AArch64 toolchains list the ELF interpreter in DT_NEEDED as
// well as PT_INTERP. Neither form needs a system graphics library.
fn recorder_libraries(needed: &[&str]) -> bool {
    let core = LIBS[0].1;
    needed.contains(&core)
        && needed
            .iter()
            .all(|&lib| lib == core || matches!(lib, "libc.so.6" | "ld-linux-aarch64.so.1"))
}

#[test]
fn recorder_accepts_the_optional_arm64_loader_but_no_other_provider() {
    let core = LIBS[0].1;
    let libc = "libc.so.6";
    let loader = "ld-linux-aarch64.so.1";
    assert!(recorder_libraries(&[core, libc]));
    assert!(recorder_libraries(&[core, libc, loader]));
    assert!(!recorder_libraries(&[libc, loader]));
    for other in [
        "libEGL.so.1",
        "libOpenGL.so.0",
        "libGL.so.1",
        "libGLESv2.so.2",
        "ld-linux-x86-64.so.2",
        "/lib/ld-linux-aarch64.so.1",
    ] {
        assert!(!recorder_libraries(&[core, libc, loader, other]), "{other}");
    }
}

// Link the packaged core directly. This arm has no window system or
// renderer and does not associate a render device with the GL contexts.
fn record_fixture(
    source: &Path,
    app: &Path,
    name: &str,
    verify: fn(&str) -> Result<()>,
    fixture: &str,
) -> Result<()> {
    let runtime = Path::new("dist/runtime/lib").canonicalize()?;
    let core = LIBS[0].1;
    run(Command::new("cc")
        .args([
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-DG31_UBO_RECORD",
            "-Idist/sdk/include",
        ])
        .arg(source)
        .arg(runtime.join(core))
        .arg("-o")
        .arg(app))?;
    let bytes = fs::read(app)?;
    let elf = goblin::elf::Elf::parse(&bytes)?;
    ensure!(
        elf.rpaths.is_empty() && elf.runpaths.is_empty() && recorder_libraries(&elf.libraries),
        "unexpected {name} recorder linkage {:?}",
        elf.libraries
    );
    let uses_ubo = fixture != "images";
    let check = |general: bool, full_view: bool| -> Result<String> {
        let mut command = Command::new("timeout");
        command
            .arg("30")
            .arg(app)
            .arg("--record")
            .env_clear()
            .env("LD_LIBRARY_PATH", &runtime);
        if general {
            command.env("G31_GL_UBO_GATHER", "general");
        }
        if full_view {
            command.env("G31_GL_TEXEL_EXTENT", "full");
        }
        let output = command.output()?;
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        ensure!(
            output.status.success(),
            "G31 {name} recorder returned {} (general={general} full_view={full_view})",
            output.status
        );
        let log = String::from_utf8(output.stdout)?;
        verify(&log)?;
        Ok(log)
    };
    let direct = check(false, false)?;
    if uses_ubo {
        ensure!(
            direct == check(true, false)?,
            "inconsistent {name} recordings"
        );
    }
    if fixture == "texels" {
        for general in [false, true] {
            ensure!(
                direct == check(general, true)?,
                "inconsistent count-only and full-view texture recordings"
            );
        }
        println!("G31 texture size recording matched full storage in both UBO modes");
    }
    print!("{direct}");
    if uses_ubo {
        println!("G31 {name} recording matched general gather");
    }
    Ok(())
}

fn run_gles_reference(fixture: &str, app: &Path, inputs: &Path, alternate: bool) -> Result<()> {
    let mut command = Command::new("timeout");
    command
        // The cold blend run compiles all sixteen logic operations
        // across eight outputs at both single and four-sample counts.
        .arg(
            if matches!(fixture, "blend" | "advanced" | "tessellation" | "blocks") {
                "240"
            } else {
                "60"
            },
        )
        .arg(app)
        .env_remove("LD_LIBRARY_PATH")
        .env_remove("LD_PRELOAD")
        .env_remove("G31_DIAGNOSTIC")
        .env("GALLIUM_DRIVER", "llvmpipe")
        .env("LIBGL_ALWAYS_SOFTWARE", "1")
        .env("EGL_PLATFORM", "surfaceless")
        .env(
            "LP_NUM_THREADS",
            if matches!(
                fixture,
                "board"
                    | "uniforms"
                    | "texels"
                    | "flat"
                    | "integers"
                    | "images"
                    | "discard"
                    | "occlusion"
                    | "alpha"
            ) {
                "1"
            } else {
                "2"
            },
        )
        .env("MESA_SHADER_CACHE_DISABLE", "true")
        .arg(if alternate && matches!(fixture, "compute" | "images") {
            "--es31-reference"
        } else if alternate {
            "--compat-reference"
        } else {
            "--reference"
        });
    if fixture == "compute" {
        command.args(COMPUTE_INPUTS.map(|s| inputs.join(s)));
    }
    if matches!(
        fixture,
        "board"
            | "compute"
            | "feedback"
            | "discard"
            | "occlusion"
            | "alpha"
            | "indirect"
            | "copy"
            | "uniforms"
            | "texels"
            | "flat"
            | "integers"
            | "images"
    ) {
        for bits in ["128", "256"] {
            command.env("LP_NATIVE_VECTOR_WIDTH", bits);
            let outcome = command.output()?;
            let log = String::from_utf8_lossy(&outcome.stdout);
            print!("{log}");
            eprint!("{}", String::from_utf8_lossy(&outcome.stderr));
            ensure!(
                outcome.status.success(),
                "{fixture} reference returned {}",
                outcome.status
            );
            match fixture {
                "board" => verify_windows(&log, bits)?,
                "compute" => compute::reference(&log, bits, alternate)?,
                "feedback" => verify_feedback(&log, bits)?,
                "discard" => discard::reference(&log, bits)?,
                "occlusion" => discard::occlusion(&log, bits, alternate)?,
                "alpha" => discard::alpha(&log, bits, alternate)?,
                "indirect" => verify_indirect(&log, bits)?,
                "copy" => verify_copy(&log, bits)?,
                "uniforms" => verify_uniforms(&log, bits, alternate)?,
                "texels" => texels::reference(&log, bits, alternate)?,
                "flat" => texels::flat_reference(&log, bits, alternate)?,
                "integers" => texels::integer_reference(&log, bits, alternate)?,
                "images" => images::reference(&log, bits, alternate)?,
                _ => unreachable!(),
            }
        }
    } else {
        run(&mut command)?;
    }
    Ok(())
}

// The packaged board example has a separate software-only entry point.
fn verify_windows(log: &str, bits: &str) -> Result<()> {
    ensure!(
        matches!(bits, "128" | "256"),
        "invalid window reference width"
    );
    let mut lines = log.lines();
    let suffix = format!(", {bits} bits) retained windows and reuse passed");
    let version = lines
        .next()
        .and_then(|row| row.strip_prefix("CPU reference ES llvmpipe (LLVM "))
        .and_then(|tail| tail.strip_suffix(&suffix))
        .context("missing ES window reference")?;
    let release = version.strip_suffix("git").unwrap_or(version);
    ensure!(
        !release.starts_with('0')
            && release.split('.').count() <= 3
            && release
                .split('.')
                .all(|x| !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())),
        "invalid window LLVM version"
    );
    let expected = format!("CPU reference GL llvmpipe (LLVM {version}{suffix}");
    ensure!(
        lines.next() == Some(expected.as_str()) && lines.next().is_none(),
        "missing, inconsistent or duplicate window results"
    );
    Ok(())
}
#[test]
fn window_reference_requires_each_profile_and_a_single_device() {
    for bits in ["128", "256"] {
        let log = format!(
            "CPU reference ES llvmpipe (LLVM 19.1.7, {bits} bits) retained windows and reuse passed\nCPU reference GL llvmpipe (LLVM 19.1.7, {bits} bits) retained windows and reuse passed\n"
        );
        verify_windows(&log, bits).unwrap();
        for bad in [
            log.replacen("ES", "GL", 1),
            log.replacen("llvmpipe", "G31", 1),
            log.replace("19.1.7", "fake"),
            log.replacen("19.1.7", "19.1.8", 1),
            log.replacen(bits, "64", 1),
            log.replacen('\n', " ", 1),
            format!("{log}{log}"),
        ] {
            assert!(verify_windows(&bad, bits).is_err());
        }
    }
}
fn renderer(provider: &str, profile: &str, bits: &str) -> Result<()> {
    ensure!(
        ["Mesa", "Mesa/X.org"]
            .into_iter()
            .any(|vendor| provider.starts_with(&format!(
                "CPU reference {profile} vendor={vendor} renderer=llvmpipe ("
            )))
            && provider.ends_with(&format!(", {bits} bits)")),
        "unexpected {profile} renderer {provider}"
    );
    Ok(())
}

fn uniform_results(profile: &str, record: bool) -> [String; 2] {
    let namespace = if profile == "GL compat" {
        "plain"
    } else {
        "qualified"
    };
    let (prefix, check) = if record {
        ("G31 record ", "pending=1 pixels=not-read")
    } else {
        ("", "pixels=256")
    };
    [
        format!(
            "{prefix}uniforms {profile} namespace={namespace} block=Scene bytes=80 offsets=0/32/40/48 matrix=16 array=16 active=5 aliases=2 nonzero=invalid draws=4 rebinds=2 orphans=1 rejected=3 {check} buffer_bytes=768"
        ),
        format!(
            "{prefix}dynamic uniforms {profile} namespace={namespace} block=Palette bytes=48 offsets=0/32 array=16 selector=int picks=0/1/0/1 draws=4 {check} buffer_bytes=512"
        ),
    ]
}

fn verify_recorded_uniforms(log: &str) -> Result<()> {
    let mut lines = log.lines();
    for profile in ["GL core", "GLES", "GL compat"] {
        let [expected, palette] = uniform_results(profile, true);
        ensure!(
            lines.next() == Some(expected.as_str()),
            "missing or invalid recorded {profile} UBO result"
        );
        ensure!(
            lines.next() == Some(palette.as_str()),
            "missing or invalid recorded {profile} dynamic UBO result"
        );
    }
    ensure!(
        lines.next() == Some("G31 record uniform blocks verified profiles=3")
            && lines.next().is_none(),
        "missing or duplicate G31 UBO recording results"
    );
    Ok(())
}

fn verify_uniforms(log: &str, bits: &str, compat: bool) -> Result<()> {
    let mut lines = log.lines();
    let profiles: &[&str] = if compat {
        &["GL compat"]
    } else {
        &["GL core", "GLES"]
    };
    for &profile in profiles {
        renderer(lines.next().context("missing UBO renderer")?, profile, bits)?;
        let [expected, palette] = uniform_results(profile, false);
        let alternate = expected.replace("nonzero=invalid", "nonzero=mesa-alias");
        let observed = lines.next();
        ensure!(
            observed == Some(expected.as_str()) || observed == Some(alternate.as_str()),
            "incomplete {profile} UBO results"
        );
        ensure!(
            lines.next() == Some(palette.as_str()),
            "incomplete {profile} dynamic UBO result"
        );
    }
    let end = format!("uniform blocks verified profiles={}", profiles.len());
    ensure!(
        lines.next() == Some(end.as_str()) && lines.next().is_none(),
        "missing or duplicate UBO results"
    );
    Ok(())
}

#[test]
fn packaged_uniform_recording_requires_three_strict_non_pixel_profiles() {
    let log="G31 record uniforms GL core namespace=qualified block=Scene bytes=80 offsets=0/32/40/48 matrix=16 array=16 active=5 aliases=2 nonzero=invalid draws=4 rebinds=2 orphans=1 rejected=3 pending=1 pixels=not-read buffer_bytes=768
G31 record dynamic uniforms GL core namespace=qualified block=Palette bytes=48 offsets=0/32 array=16 selector=int picks=0/1/0/1 draws=4 pending=1 pixels=not-read buffer_bytes=512
G31 record uniforms GLES namespace=qualified block=Scene bytes=80 offsets=0/32/40/48 matrix=16 array=16 active=5 aliases=2 nonzero=invalid draws=4 rebinds=2 orphans=1 rejected=3 pending=1 pixels=not-read buffer_bytes=768
G31 record dynamic uniforms GLES namespace=qualified block=Palette bytes=48 offsets=0/32 array=16 selector=int picks=0/1/0/1 draws=4 pending=1 pixels=not-read buffer_bytes=512
G31 record uniforms GL compat namespace=plain block=Scene bytes=80 offsets=0/32/40/48 matrix=16 array=16 active=5 aliases=2 nonzero=invalid draws=4 rebinds=2 orphans=1 rejected=3 pending=1 pixels=not-read buffer_bytes=768
G31 record dynamic uniforms GL compat namespace=plain block=Palette bytes=48 offsets=0/32 array=16 selector=int picks=0/1/0/1 draws=4 pending=1 pixels=not-read buffer_bytes=512
G31 record uniform blocks verified profiles=3";
    verify_recorded_uniforms(log).unwrap();
    for (from, to) in [
        ("nonzero=invalid", "nonzero=mesa-alias"),
        ("pixels=not-read", "pixels=256"),
        ("pending=1", "pending=0"),
        ("buffer_bytes=768", "buffer_bytes=767"),
        ("selector=int", "selector=float"),
        ("picks=0/1/0/1", "picks=0/1/1/1"),
        ("buffer_bytes=512", "buffer_bytes=511"),
        ("GLES", "GL core"),
        ("GL compat", "GLES"),
        ("profiles=3", "profiles=2"),
    ] {
        assert!(
            verify_recorded_uniforms(&log.replacen(from, to, 1)).is_err(),
            "{from}"
        );
    }
    assert!(verify_recorded_uniforms(&format!("{log}\n{log}")).is_err());
    assert!(verify_uniforms(log, "128", false).is_err());
}

#[test]
fn uniform_blocks_require_complete_reflection_and_pixels_for_each_profile() {
    let log="CPU reference GL core vendor=Mesa renderer=llvmpipe (LLVM, 128 bits)
uniforms GL core namespace=qualified block=Scene bytes=80 offsets=0/32/40/48 matrix=16 array=16 active=5 aliases=2 nonzero=invalid draws=4 rebinds=2 orphans=1 rejected=3 pixels=256 buffer_bytes=768
dynamic uniforms GL core namespace=qualified block=Palette bytes=48 offsets=0/32 array=16 selector=int picks=0/1/0/1 draws=4 pixels=256 buffer_bytes=512
CPU reference GLES vendor=Mesa/X.org renderer=llvmpipe (LLVM, 128 bits)
uniforms GLES namespace=qualified block=Scene bytes=80 offsets=0/32/40/48 matrix=16 array=16 active=5 aliases=2 nonzero=invalid draws=4 rebinds=2 orphans=1 rejected=3 pixels=256 buffer_bytes=768
dynamic uniforms GLES namespace=qualified block=Palette bytes=48 offsets=0/32 array=16 selector=int picks=0/1/0/1 draws=4 pixels=256 buffer_bytes=512
uniform blocks verified profiles=2";
    let legacy="CPU reference GL compat vendor=Mesa renderer=llvmpipe (LLVM, 128 bits)
uniforms GL compat namespace=plain block=Scene bytes=80 offsets=0/32/40/48 matrix=16 array=16 active=5 aliases=2 nonzero=invalid draws=4 rebinds=2 orphans=1 rejected=3 pixels=256 buffer_bytes=768
dynamic uniforms GL compat namespace=plain block=Palette bytes=48 offsets=0/32 array=16 selector=int picks=0/1/0/1 draws=4 pixels=256 buffer_bytes=512
uniform blocks verified profiles=1";
    for (data, compat) in [(log, false), (legacy, true)] {
        verify_uniforms(data, "128", compat).unwrap();
        let without_palette = data
            .lines()
            .filter(|line| !line.starts_with("dynamic uniforms"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(verify_uniforms(&without_palette, "128", compat).is_err());
        assert!(
            verify_uniforms(
                &data.replace("picks=0/1/0/1", "picks=0/1/0/0"),
                "128",
                compat
            )
            .is_err()
        );
        verify_uniforms(
            &data.replace("nonzero=invalid", "nonzero=mesa-alias"),
            "128",
            compat,
        )
        .unwrap();
        assert!(
            verify_uniforms(
                &data.replace("nonzero=invalid", "nonzero=unrelated"),
                "128",
                compat
            )
            .is_err()
        );
        verify_uniforms(&data.replace("128 bits", "256 bits"), "256", compat).unwrap();
        assert!(verify_uniforms(data, "256", compat).is_err());
        assert!(verify_uniforms(data, "128", !compat).is_err());
        assert!(verify_uniforms(&format!("{data}\n{data}"), "128", compat).is_err());
        for field in data.split_whitespace().filter(|f| f.contains('=')) {
            assert!(
                verify_uniforms(&data.replacen(field, "", 1), "128", compat).is_err(),
                "{field}"
            );
        }
    }
}

fn verify_copy(log: &str, bits: &str) -> Result<()> {
    let mut lines = log.lines();
    for (profile, label, full, rejected) in [("GL core", "GL", 8, 11), ("GLES", "GLES", 6, 13)] {
        let provider = lines.next().context("missing texture copy renderer")?;
        renderer(provider, profile, bits)?;
        // GLES rejects the two linear-to-sRGB image definitions. The
        // subimage updates to preallocated storage still succeed.
        let expected = format!(
            "copy texture {label} full={full} sub=12 rejected={rejected} checks=21 pixels=5376 mips=3 pbo=2 srgb=55/30/90/109"
        );
        ensure!(
            lines.next() == Some(expected.as_str()),
            "incomplete {profile} texture copy results"
        );
    }
    ensure!(
        lines.next()
            == Some("copy integers GLES source-mip=1 full=2 sub=4 clamped=6 rejected=10 words=180"),
        "incomplete GLES integer texture copy results"
    );
    ensure!(
        lines.next() == Some("copy texture verified profiles=2") && lines.next().is_none(),
        "missing or duplicate texture copy results"
    );
    Ok(())
}

#[test]
fn texture_copy_requires_both_profiles_and_all_results_at_the_selected_width() {
    let log = "CPU reference GL core vendor=Mesa/X.org renderer=llvmpipe (LLVM, 128 bits)
copy texture GL full=8 sub=12 rejected=11 checks=21 pixels=5376 mips=3 pbo=2 srgb=55/30/90/109
CPU reference GLES vendor=Mesa renderer=llvmpipe (LLVM, 128 bits)
copy texture GLES full=6 sub=12 rejected=13 checks=21 pixels=5376 mips=3 pbo=2 srgb=55/30/90/109
copy integers GLES source-mip=1 full=2 sub=4 clamped=6 rejected=10 words=180
copy texture verified profiles=2";
    verify_copy(log, "128").unwrap();
    verify_copy(&log.replace("128 bits", "256 bits"), "256").unwrap();
    assert!(verify_copy(log, "256").is_err());
    assert!(verify_copy(&format!("{log}\n{log}"), "128").is_err());
    for key in [
        "GL core",
        "GLES",
        "Mesa/X.org",
        "vendor=Mesa ",
        "llvmpipe",
        "128 bits",
        "full=8",
        "full=6",
        "sub=12",
        "rejected=11",
        "rejected=13",
        "checks=21",
        "pixels=5376",
        "mips=3",
        "pbo=2",
        "srgb=55/30/90/109",
        "copy integers GLES",
        "source-mip=1",
        "full=2",
        "sub=4",
        "clamped=6",
        "rejected=10",
        "words=180",
        "profiles=2",
    ] {
        assert!(
            verify_copy(&log.replacen(key, "", 1), "128").is_err(),
            "{key}"
        );
    }
}

fn verify_indirect(log: &str, bits: &str) -> Result<()> {
    let mut lines = log.lines();
    let provider = lines.next().context("missing indirect renderer")?;
    renderer(provider, "GLES", bits)?;
    for width in [1, 2, 4] {
        let offset = 2 * width;
        let expected = format!(
            "index_width={width} first_index=2 byte_offset={offset} phases=A/B/A active_pairs=3 empty_pairs=7"
        );
        ensure!(
            lines.next() == Some(expected.as_str()),
            "missing replay for {width}-byte indices"
        );
    }
    ensure!(
        lines.next() == Some("CPU reference GLES indirect generated_primitives=45"),
        "missing primitive counts"
    );
    ensure!(
        lines.next()
            == Some(
                "GLES indirect verified dispatches=60 arrays=30 indexed=30 base=-5/+1 pixels=7680 colored=1296 command_words=270 guarded_words=4530"
            )
            && lines.next().is_none(),
        "missing or duplicated indirect results"
    );
    Ok(())
}

#[test]
fn gpu_generated_gles_draws_require_each_window_and_a_complete_image_check() {
    let data="CPU reference GLES vendor=Mesa renderer=llvmpipe (LLVM, 128 bits)
index_width=1 first_index=2 byte_offset=2 phases=A/B/A active_pairs=3 empty_pairs=7
index_width=2 first_index=2 byte_offset=4 phases=A/B/A active_pairs=3 empty_pairs=7
index_width=4 first_index=2 byte_offset=8 phases=A/B/A active_pairs=3 empty_pairs=7
CPU reference GLES indirect generated_primitives=45
GLES indirect verified dispatches=60 arrays=30 indexed=30 base=-5/+1 pixels=7680 colored=1296 command_words=270 guarded_words=4530";
    verify_indirect(data, "128").unwrap();
    verify_indirect(
        &data
            .replace("Mesa ", "Mesa/X.org ")
            .replace("128 bits", "256 bits"),
        "256",
    )
    .unwrap();
    assert!(verify_indirect(data, "256").is_err());
    assert!(verify_indirect(&format!("{data}\n{data}"), "128").is_err());
    for k in [
        "Mesa",
        "llvmpipe",
        "width=1",
        "width=2",
        "width=4",
        "byte_offset=8",
        "A/B/A",
        "generated_primitives=45",
        "base=-5/+1",
        "pixels=7680",
        "colored=1296",
        "guarded_words=4530",
    ] {
        assert!(
            verify_indirect(&data.replacen(k, "", 1), "128").is_err(),
            "{k}"
        );
    }
}

fn verify_feedback(log: &str, bits: &str) -> Result<()> {
    for proof in [
        "GL core multi-draw verified 6 primitives, 18 vertices and stream guards",
        "GL core timer result widths, reuse, ordering and framebuffer readback verified",
        "llvmpipe feedback reference passed",
    ] {
        ensure!(
            log.lines().filter(|s| *s == proof).count() == 1,
            "missing or duplicate {proof}"
        );
    }
    for profile in ["GL core", "GLES"] {
        let prefix = format!("CPU reference {profile} vendor=Mesa renderer=llvmpipe (");
        let suffix = format!(", {bits} bits)");
        ensure!(
            log.lines()
                .filter(|s| s.starts_with(&prefix) && s.ends_with(&suffix))
                .count()
                == 1,
            "missing {profile} on {bits}-bit llvmpipe"
        );
    }
    let mut frames = log.lines().filter_map(|s| s.strip_prefix("GL clock "));
    let mut widths = None;
    for frame in 0..3 {
        let mut fields = frames
            .next()
            .context("missing timer sample")?
            .split_whitespace();
        let mut field = |prefix: &str| {
            fields
                .next()
                .and_then(|word| word.strip_prefix(prefix))
                .context("invalid timer sample")
        };
        ensure!(
            field("frame=")?.parse::<u32>()? == frame,
            "unexpected timer frame"
        );
        let elapsed = field("elapsed_bits=")?.parse::<u32>()?;
        let stamp = field("timestamp_bits=")?.parse::<u32>()?;
        let first = field("first=")?.parse::<u64>()?;
        let last = field("last=")?.parse::<u64>()?;
        let duration = field("elapsed=")?.parse::<u64>()?;
        let server = field("server=")?.parse::<i64>()?;
        ensure!(
            fields.next().is_none() && server != i64::MIN,
            "invalid GL server sample"
        );
        let fits =
            |width: u32, n: u64| matches!(width, 0 | 30..=64) && (width == 64 || (n >> width) == 0);
        ensure!(
            *widths.get_or_insert((elapsed, stamp)) == (elapsed, stamp)
                && fits(elapsed, duration)
                && fits(stamp, first)
                && fits(stamp, last)
                && (stamp != 64 || first <= last),
            "invalid GL timer width or result"
        );
    }
    ensure!(frames.next().is_none(), "duplicate clock result");
    Ok(())
}

#[test]
fn require_timer_and_multi_draw_in_the_same_process() {
    let log = "CPU reference GL core vendor=Mesa renderer=llvmpipe (LLVM, 128 bits)
GL core multi-draw verified 6 primitives, 18 vertices and stream guards
GL clock frame=0 elapsed_bits=0 timestamp_bits=0 first=0 last=0 elapsed=0 server=0
GL clock frame=1 elapsed_bits=0 timestamp_bits=0 first=0 last=0 elapsed=0 server=0
GL clock frame=2 elapsed_bits=0 timestamp_bits=0 first=0 last=0 elapsed=0 server=0
GL core timer result widths, reuse, ordering and framebuffer readback verified
CPU reference GLES vendor=Mesa renderer=llvmpipe (LLVM, 128 bits)
llvmpipe feedback reference passed";
    verify_feedback(log, "128").unwrap();
    let full = log
        .replace("bits=0", "bits=64")
        .replace("first=0 last=0", "first=20 last=20");
    verify_feedback(&full, "128").unwrap();
    for bad in [
        log.replacen("last=0", "last=1", 1),
        log.replace("elapsed_bits=0", "elapsed_bits=29"),
        log.replace("timestamp_bits=0", "timestamp_bits=65"),
        log.replacen("elapsed=0", "elapsed=1", 1),
        full.replace("last=20", "last=19"),
        full.replacen("elapsed_bits=64", "elapsed_bits=36", 1),
    ] {
        assert!(verify_feedback(&bad, "128").is_err());
    }
    assert!(verify_feedback(log, "256").is_err());
    assert!(verify_feedback(&format!("{log}\n{log}"), "128").is_err());
    for key in [
        "multi-draw",
        "GLES",
        "GL core timer",
        "frame=1",
        "18 vertices",
        "feedback reference passed",
    ] {
        assert!(verify_feedback(&log.replacen(key, "", 1), "128").is_err());
    }
}

/// Verify both levels of the manifest using only the shipped tar archives.
/// Optional loose copies in a local dist/ must describe exactly the same bytes.
pub(super) fn verify_archives(
    root: &Path,
    expected: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut seen = BTreeSet::new();
    let mut libraries = BTreeMap::new();
    for part in ["runtime", "weston", "sdk", "fixtures", "symbols"] {
        let name = format!("g31-{part}-aarch64.tar");
        let path = root.join(&name);
        ensure!(
            !path.is_symlink() && path.is_file(),
            "missing archive {name}"
        );
        ensure!(
            expected.get(&name) == Some(&file_hash(&path)?),
            "archive hash mismatch {name}"
        );
        seen.insert(name);
        let loose = root.join(part);
        let expanded = loose.try_exists()? || loose.is_symlink();
        let mut loose_members = BTreeSet::new();
        if expanded {
            ensure!(
                loose.is_dir() && !loose.is_symlink(),
                "invalid loose tree {part}"
            );
            for file in files(&loose)? {
                let key = file
                    .strip_prefix(root)?
                    .to_str()
                    .context("non-UTF8 payload")?;
                ensure!(
                    expected.get(key) == Some(&file_hash(&file)?),
                    "loose payload mismatch {key}"
                );
                loose_members.insert(key.to_owned());
            }
        }
        let mut tar = tar::Archive::new(fs::File::open(path)?);
        for entry in tar.entries()? {
            let mut entry = entry?;
            let path = entry.path()?.into_owned();
            let rel = path.to_str().context("non-UTF8 archive path")?;
            ensure!(
                entry.header().entry_type() == tar::EntryType::Regular
                    && rel.split('/').all(|c| !matches!(c, "" | "." | ".."))
                    && !rel.contains(['\\', '\r', '\n']),
                "invalid archive member {rel}"
            );
            let key = format!("{part}/{rel}");
            ensure!(
                !expanded || loose_members.remove(&key),
                "missing loose member {key}"
            );
            ensure!(seen.insert(key.clone()), "duplicate archive member {key}");
            let digest = if matches!(part, "runtime" | "weston") && rel.starts_with("lib/") {
                let mut data = Vec::new();
                entry.read_to_end(&mut data)?;
                let digest = build::digest(&data);
                ensure!(
                    libraries.insert(rel[4..].into(), data).is_none(),
                    "duplicate DSO {rel}"
                );
                digest
            } else {
                let mut hash = Sha256::new();
                std::io::copy(&mut entry, &mut hash)?;
                format!("{:x}", hash.finalize())
            };
            ensure!(
                expected.get(&key) == Some(&digest),
                "archive member digest mismatch {key}"
            );
        }
        ensure!(loose_members.is_empty(), "unmatched loose files in {part}");
    }
    ensure!(
        seen.len() == expected.len(),
        "manifest references missing members"
    );
    Ok(libraries)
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
        .arg(runtime.join("lib")))?;
    let interop = Path::new("target/g31-egl-interop");
    run(Command::new("cc")
        .args([
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "crates/egl/tests/interop_loader.c",
            "-lEGL",
            "-o",
        ])
        .arg(interop))?;
    for diagnostic in ["0", "1"] {
        run(Command::new(interop)
            .env("G31_DIAGNOSTIC", diagnostic)
            .env(
                "__EGL_VENDOR_LIBRARY_FILENAMES",
                runtime.join("share/glvnd/egl_vendor.d/50_g31.json"),
            )
            .env("LD_LIBRARY_PATH", runtime.join("lib")))?;
    }
    Ok(())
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
    fn repacking_protects_untracked_payloads_and_rejects_corrupt_archives() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("repack-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let dist = root.join("dist");
        let stage = root.join("stage");
        fs::create_dir(&dist).unwrap();
        fs::create_dir(&stage).unwrap();
        fs::write(dist.join("SHA256SUMS"), "").unwrap();
        assert!(install(&stage, &dist).is_err());
        fs::remove_file(dist.join("SHA256SUMS")).unwrap();
        for (name, soname, _) in LIBS {
            let part = if name == "glx" { "weston" } else { "runtime" };
            put(&dist, &format!("{part}/lib/{soname}"), soname).unwrap();
        }
        for part in ["runtime", "weston", "sdk", "fixtures", "symbols"] {
            put(&dist, &format!("{part}/share/doc/g31/NOTICE"), b"test").unwrap();
            arch(
                &dist.join(part),
                &dist.join(format!("g31-{part}-aarch64.tar")),
            )
            .unwrap();
        }
        let mut inventory = BTreeMap::new();
        for path in files(&dist).unwrap() {
            inventory.insert(
                path.strip_prefix(&dist)
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_owned(),
                file_hash(&path).unwrap(),
            );
        }
        let doc = json!({"schema":1,"target":build::TARGET,"qualification":"development","files":inventory});
        put(&dist, "graphics.json", serde_json::to_vec(&doc).unwrap()).unwrap();
        let sums = files(&dist)
            .unwrap()
            .iter()
            .map(|p| {
                format!(
                    "{}  {}\n",
                    file_hash(p).unwrap(),
                    p.strip_prefix(&dist).unwrap().display()
                )
            })
            .collect::<String>();
        put(&dist, "SHA256SUMS", sums).unwrap();
        assert!(matches_existing(&dist).unwrap());

        let notes = dist.join("local-notes");
        fs::create_dir(&notes).unwrap();
        assert!(install(&stage, &dist).is_err());
        fs::write(notes.join("object"), b"keep").unwrap();
        assert!(install(&stage, &dist).is_err());
        assert_eq!(fs::read(notes.join("object")).unwrap(), b"keep");
        fs::remove_dir_all(&notes).unwrap();

        let dso = dist.join("runtime/lib/libgbm.so.1");
        fs::remove_file(&dso).unwrap();
        assert!(verify_archives(&dist, &inventory).is_err());
        fs::write(&dso, b"broken").unwrap();
        assert!(verify_archives(&dist, &inventory).is_err());
        assert!(install(&stage, &dist).is_err());
        // A CI artifact only contains archives, checksums and the manifest.
        for part in ["runtime", "weston", "sdk", "fixtures", "symbols"] {
            fs::remove_dir_all(dist.join(part)).unwrap();
        }
        assert_eq!(verify_archives(&dist, &inventory).unwrap().len(), 5);
        let mut corrupt = inventory.clone();
        corrupt.insert("runtime/lib/libgbm.so.1".into(), build::digest(b"wrong"));
        assert!(verify_archives(&dist, &corrupt).is_err());
        let archive = dist.join("g31-runtime-aarch64.tar");
        fs::write(&archive, b"truncated").unwrap();
        assert!(verify_archives(&dist, &inventory).is_err());
        #[cfg(unix)]
        {
            let link = root.join("link");
            std::os::unix::fs::symlink(&dist, &link).unwrap();
            assert!(install(&stage, &link).is_err());
            assert_eq!(fs::read(archive).unwrap(), b"truncated");
        }
        fs::remove_dir_all(root).unwrap();
    }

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
