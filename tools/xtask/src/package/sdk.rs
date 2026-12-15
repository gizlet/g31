//! Application-facing headers and link names. Runtime 1 and Weston remain
//! the owners of the versioned libraries, including the system dispatchers.
use super::{build, put, run};
use anyhow::{Context, Result, ensure};
use goblin::elf::{Elf, header};
use std::{fs, path::Path, process::Command};

// pkg-config module, unversioned link name, target ABI, header API.
const MODULES: [(&str, &str, &str, &str); 7] = [
    ("egl", "EGL", "libEGL.so.1", "1.5"),
    ("glesv2", "GLESv2", "libGLESv2.so.2", "3.2"),
    ("opengl", "OpenGL", "libOpenGL.so.0", "3.3"),
    ("glx", "GLX", "libGLX.so.0", "1.4"),
    ("gl", "GL", "libGL.so.1", "3.3"),
    ("gbm", "gbm", "libgbm.so.1", env!("CARGO_PKG_VERSION")),
    ("vulkan", "vulkan", "libvulkan.so.1", "1.3.281"),
];
const SAMPLES: [(&str, &[&str]); 3] = [
    ("egl-gles", &["egl", "glesv2", "gbm"]),
    ("glx", &["glx", "opengl"]),
    ("vulkan", &["vulkan"]),
];
const REQUIRED: [&str; 9] = [
    "include/EGL/egl.h",
    "include/EGL/eglext.h",
    "include/gbm.h",
    "include/GL/glcorearb.h",
    "include/GL/glxext.h",
    "include/GLES2/gl2.h",
    "include/GLES3/gl32.h",
    "include/vulkan/vulkan.h",
    "include/vulkan/vulkan_core.h",
];

fn pc(lib: &str, version: &str) -> String {
    format!(
        r#"prefix=${{pcfiledir}}/../..
includedir=${{prefix}}/include
libdir=${{prefix}}/lib

Name: {lib}
Description: {lib} application interface for the Gizlet development sysroot
Version: {version}
Libs: -L${{libdir}} -l{lib}
Cflags: -I${{includedir}}
"#
    )
}
fn link(abi: &str) -> String {
    format!("/* GNU ld script */\nINPUT ( {abi} )\n")
}

pub(super) fn install(root: &Path) -> Result<()> {
    let sdk = root.join("sdk");
    let sources = crate::registry::public_sdk()?;
    for key in REQUIRED {
        ensure!(sources.contains_key(key), "public SDK is missing {key}");
    }
    for (name, bytes) in sources {
        ensure!(!sdk.join(&name).try_exists()?, "duplicate SDK path {name}");
        put(&sdk, &name, bytes)?;
    }
    for (module, lib, abi, version) in MODULES {
        put(
            &sdk,
            &format!("lib/pkgconfig/{module}.pc"),
            pc(lib, version),
        )?;
        // This is a regular file in a deterministic archive. It resolves
        // within the consumer's sysroot, never through a host absolute path.
        put(&sdk, &format!("lib/lib{lib}.so"), link(abi))?;
    }
    for (name, _) in SAMPLES {
        let file = format!("examples/{name}.c");
        put(
            &sdk,
            &file,
            fs::read(Path::new("packaging/sdk").join(&file))?,
        )?;
    }
    put(
        &sdk,
        "share/doc/g31/headers.lock",
        crate::registry::SDK_LOCK,
    )?;
    put(
        &sdk,
        "share/doc/g31/registry.lock",
        fs::read("registry/sources.lock")?,
    )?;
    put(&sdk, "README.md", fs::read("packaging/sdk/README.md")?)?;
    Ok(())
}

fn pkg(sdk: &Path, flag: &str, module: &str) -> Result<String> {
    let output = Command::new("pkg-config")
        .args([flag, module])
        .env("PKG_CONFIG_LIBDIR", sdk.join("lib/pkgconfig"))
        .env_remove("PKG_CONFIG_PATH")
        .env_remove("PKG_CONFIG_SYSROOT_DIR")
        .output()
        .context("pkg-config is required for probe-sdk")?;
    ensure!(output.status.success(), "pkg-config failed for {module}");
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}
pub fn manifest(entries: &std::collections::BTreeMap<String, String>) -> Result<()> {
    crate::registry::check_sdk_manifest(entries)?;
    let verify = |name: &str, content: &[u8]| -> Result<()> {
        ensure!(
            entries.get(name) == Some(&build::digest(content)),
            "incorrect application SDK member {name}"
        );
        Ok(())
    };
    verify(
        "sdk/share/doc/g31/headers.lock",
        crate::registry::SDK_LOCK.as_bytes(),
    )?;
    for (module, lib, abi, version) in MODULES {
        verify(
            &format!("sdk/lib/pkgconfig/{module}.pc"),
            pc(lib, version).as_bytes(),
        )?;
        verify(&format!("sdk/lib/lib{lib}.so"), link(abi).as_bytes())?;
    }
    for (path, data) in [
        (
            "sdk/share/doc/g31/registry.lock",
            include_bytes!("../../../../registry/sources.lock").as_slice(),
        ),
        (
            "sdk/README.md",
            include_bytes!("../../../../packaging/sdk/README.md"),
        ),
        (
            "sdk/examples/egl-gles.c",
            include_bytes!("../../../../packaging/sdk/examples/egl-gles.c"),
        ),
        (
            "sdk/examples/glx.c",
            include_bytes!("../../../../packaging/sdk/examples/glx.c"),
        ),
        (
            "sdk/examples/vulkan.c",
            include_bytes!("../../../../packaging/sdk/examples/vulkan.c"),
        ),
        (
            "sdk/examples/check.c",
            include_bytes!("../../../../abi/check.c"),
        ),
    ] {
        verify(path, data)?;
    }
    Ok(())
}
pub fn probe() -> Result<()> {
    ensure!(
        build::native(),
        "Linux AArch64 is required for the public SDK probe"
    );
    // Prevent a missing staged provider from passing via the system GBM.
    // A present loose tree must match every entry of the reviewed archive.
    crate::verdict::verify_package(Path::new("dist/graphics.json"))?;
    let sdk = Path::new("dist/sdk").canonicalize()?;
    let runtime = Path::new("dist/runtime/lib").canonicalize()?;
    let dir = Path::new("target/sdk-check");
    fs::create_dir_all(dir)?;
    for (name, bytes) in crate::registry::public_sdk()? {
        ensure!(
            fs::read(sdk.join(&name))? == bytes,
            "changed public header {name}"
        );
    }
    for (module, lib, abi, version) in MODULES {
        ensure!(
            fs::read_to_string(sdk.join(format!("lib/lib{lib}.so")))? == link(abi)
                && fs::read_to_string(sdk.join(format!("lib/pkgconfig/{module}.pc")))?
                    == pc(lib, version),
            "unexpected link target or metadata for {module}"
        );
        for (flag, subdir) in [
            ("--variable=libdir", "lib"),
            ("--variable=includedir", "include"),
        ] {
            ensure!(
                Path::new(&pkg(&sdk, flag, module)?).canonicalize()? == sdk.join(subdir),
                "foreign SDK search path for {module}"
            );
        }
        ensure!(
            pkg(&sdk, "--libs-only-l", module)? == format!("-l{lib}"),
            "wrong public library for {module}"
        );
    }
    for (sample, modules) in SAMPLES.into_iter().chain([("glx", ["gl"].as_slice())]) {
        let source = format!("examples/{sample}.c");
        ensure!(
            fs::read(sdk.join(&source))? == fs::read(Path::new("packaging/sdk").join(&source))?,
            "changed SDK example {sample}"
        );
        let binary = dir.join(if modules == ["gl"] {
            "glx-legacy-link"
        } else {
            sample
        });
        let mut cc = Command::new("cc");
        cc.args(["-std=c11", "-Werror", "-Wall", "-Wextra", "-I"])
            .arg(sdk.join("include"))
            .arg("-L")
            .arg(sdk.join("lib"))
            .arg("-L")
            .arg(&runtime)
            .arg("-Wl,-rpath-link")
            .arg(format!("-Wl,{}", runtime.display()))
            .arg(sdk.join(&source))
            .arg("-o")
            .arg(&binary);
        let mut expected = Vec::new();
        for module in modules {
            let (_, _, abi, _) = MODULES
                .iter()
                .find(|(m, _, _, _)| m == module)
                .context("unknown SDK module")?;
            cc.arg(pkg(&sdk, "--libs-only-l", module)?);
            expected.push(*abi);
        }
        if sample == "glx" {
            cc.arg("-lX11");
            expected.push("libX11.so.6");
        }
        run(&mut cc)?;
        let bytes = fs::read(&binary)?;
        let elf = Elf::parse(&bytes)?;
        ensure!(
            elf.header.e_machine == header::EM_AARCH64
                && expected.iter().all(|lib| elf.libraries.contains(lib))
                && elf
                    .libraries
                    .iter()
                    .all(|lib| !lib.contains("g31") && !lib.contains("mesa")),
            "{sample} links the wrong ABI: {:?}",
            elf.libraries
        );
        if sample == "egl-gles" {
            let trace = Command::new(&binary)
                .env("LD_TRACE_LOADED_OBJECTS", "1")
                .env_remove("LD_PRELOAD")
                .env("LD_LIBRARY_PATH", &runtime)
                .output()?;
            ensure!(
                trace.status.success(),
                "cannot inspect the SDK sample's load paths"
            );
            let paths = String::from_utf8(trace.stdout)?;
            for soname in ["libgbm.so.1", "libg31_core.so.1"] {
                let prefix = format!("{soname} => {} (", runtime.join(soname).display());
                ensure!(
                    paths
                        .lines()
                        .any(|line| line.trim_start().starts_with(&prefix)),
                    "the SDK example did not load the staged {soname}"
                );
            }
        }
        run(Command::new("timeout")
            .arg("20")
            .arg(&binary)
            .env("LD_LIBRARY_PATH", &runtime)
            .env("LD_BIND_NOW", "1")
            .env_remove("LD_PRELOAD")
            .env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY"))?;
    }
    Ok(())
}

#[test]
fn public_link_names_stay_relocatable_and_avoid_private_dsos() {
    for (_, lib, abi, version) in MODULES {
        assert!(link(abi).contains(&format!("INPUT ( {abi} )")));
        assert!(!link(abi).contains("g31"));
        let entry = pc(lib, version);
        assert!(entry.contains("${pcfiledir}/../.."));
        assert!(!entry.contains("/usr/"));
    }
}
