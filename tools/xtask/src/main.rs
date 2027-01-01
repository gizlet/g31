//! Run from the repository root via cargo xtask.
mod accept;
mod bench;
mod build;
mod cts;
mod package;
mod preflight;
mod profile;
mod registry;
mod replay;
mod stats;
mod verdict;
use anyhow::{Context, Result, bail, ensure};
use serde_json::json;
use std::{
    env,
    path::Path,
    process::{Command, ExitCode},
};

fn run(cmd: &mut Command) -> Result<()> {
    eprintln!("+ {cmd:?}");
    let status = cmd.status().with_context(|| format!("spawning {cmd:?}"))?;
    ensure!(status.success(), "{cmd:?} returned {status}");
    Ok(())
}

fn verify() -> Result<()> {
    cts::verify_lock()?;
    verdict::verify_plan()?;
    registry::check(false)?;
    replay::suite()?;
    run(Command::new("cargo").args(["fmt", "--all", "--", "--check"]))?;
    run(Command::new("cargo").args(["test", "--workspace", "--locked", "--offline"]))?;
    run(Command::new("cc").args([
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        "-fsyntax-only",
        "-Iabi/include",
        "abi/check.c",
    ]))?;
    run(Command::new("cargo").args([
        "check",
        "--workspace",
        "--target",
        "aarch64-unknown-linux-gnu",
        "--offline",
        "--locked",
    ]))?;
    Ok(())
}

/// Build the programs that check a driver on a board. They load the driver at
/// run time, so building them takes only the headers.
fn build_checks() -> Result<()> {
    let out = Path::new("target/checks");
    std::fs::create_dir_all(out)?;
    for name in ["glcheck", "vkcheck"] {
        let mut cc = Command::new(if build::native() { "cc" } else { "zig" });
        if !build::native() {
            cc.args(["cc", "-target", "aarch64-linux-gnu.2.36"]);
        }
        run(cc
            .args(["-std=gnu11", "-O1", "-Wall", "-Wextra", "-Werror"])
            .args(["-isystem", "target/registry/sdk/include"])
            .arg(format!("tests/device/{name}.c"))
            .args(["-ldl", "-lm", "-lpthread", "-o"])
            .arg(out.join(name)))?;
    }
    Ok(())
}

fn probe_glx() -> Result<()> {
    ensure!(build::native(), "GLX testing requires Linux AArch64");
    let cwd = env::current_dir()?;
    let libs = env::join_paths([cwd.join("dist/runtime/lib"), cwd.join("dist/weston/lib")])?;
    let temp = cwd.join("target/x11");
    std::fs::create_dir_all(&temp)?;
    for fixture in ["probe", "loader"] {
        let bin = temp.join(fixture);
        run(Command::new("cc")
            .args(["-std=c11", "-Wall", "-Wextra", "-Werror"])
            .arg(format!("crates/glx/tests/{fixture}.c"))
            .args(["-lGLX", "-lX11", "-ldl", "-o"])
            .arg(&bin))?;
        // Only the client uses the staged driver. Xvfb has no G31 hardware, and
        // it starts slowly while the host builds something else.
        let mut cmd = Command::new("timeout");
        cmd.env_remove("__GLX_VENDOR_LIBRARY_NAME")
            .env("TMPDIR", &temp)
            .args([
                "90",
                "xvfb-run",
                "-a",
                "-s",
                "-screen 0 640x480x24 -screen 1 320x240x24 +extension GLX -nolisten tcp -noreset",
                "env",
            ])
            .arg(format!("LD_LIBRARY_PATH={}", libs.to_string_lossy()));
        if fixture == "loader" {
            cmd.arg("__GLX_VENDOR_LIBRARY_NAME=g31");
        }
        run(cmd.arg(bin))?;
    }
    Ok(())
}

fn dispatch(args: &[String]) -> Result<()> {
    match args {
        [cmd, opt, case] if cmd == "replay" && opt == "--case" => replay::replay(case.as_ref()),
        [cmd, p, h, s, suite]
            if cmd == "test"
                && p == "--profile"
                && h == "host"
                && s == "--suite"
                && suite == "required" =>
        {
            verify()
        }
        [cmd, p, h, t, plan]
            if cmd == "bench"
                && p == "--profile"
                && h == "host"
                && t == "--plan"
                && plan == "profiles/bench.toml" =>
        {
            bench::host()
        }
        [cmd] if cmd == "fetch" => registry::fetch(),
        [cmd] if cmd == "bundle-registry" => registry::pack(),
        [cmd] if cmd == "generate" => registry::check(true),
        [cmd] if cmd == "registry" => registry::check(false),
        [cmd] if cmd == "probe-egl" => package::probe_egl(),
        [cmd] if cmd == "probe-sdk" => package::sdk::probe(),
        [cmd] if cmd == "probe-dispatch" => verdict::dispatch::probe(),
        [cmd] if cmd == "probe-vk-reference" => accept::reference(),
        [cmd] if cmd == "probe-vk-commands" => accept::vk_commands(),
        [cmd] if cmd == "probe-gles-reference" => package::gles_reference(),
        [cmd] if cmd == "probe-wsi" => accept::wsi(),
        [cmd] if cmd == "probe-wayland-wire" => accept::wayland_wire(),
        [cmd] if cmd == "probe-glx" => probe_glx(),
        [cmd] if cmd == "build-checks" => build_checks(),
        [cmd] if cmd == "reproduce" => package::reproduce(),
        [cmd, opt, p] if cmd == "package" && opt == "--manifest" && p == "dist/graphics.json" => {
            package::package(Path::new("target/driver/g31"), Path::new("dist"))
        }
        [cmd, t, target, r]
            if cmd == "build" && t == "--target" && target == build::TARGET && r == "--release" =>
        {
            build::build(Path::new("target/driver")).map(|_| ())
        }
        [cmd] if cmd == "build-recorder" => {
            build::build_recorder(Path::new("target/profile")).map(|_| ())
        }
        [cmd, folders @ ..] if cmd == "merge-profile" => profile::merge(folders),
        [cmd] if cmd == "verify" => verify(),
        _ => bail!(
            "expected verify, build --target aarch64-unknown-linux-gnu --release, package --manifest dist/graphics.json or reproduce"
        ),
    }
}

fn main() -> ExitCode {
    if let Some(code) = profile::stand_in() {
        return code;
    }
    let args = env::args().skip(1).collect::<Vec<_>>();
    let report = match args.as_slice() {
        [cmd] if cmd == "cts-inventory" => Some(cts::inventory()),
        [cmd, key, id, input, list, output, log]
            if cmd == "cts-check" && key == "--id" && input == "--list" && output == "--log" =>
        {
            Some(cts::evaluate(id, list.as_ref(), log.as_ref()))
        }
        [cmd, opt, path] if cmd == "analyze" && opt == "--input" => {
            Some(stats::evaluate(path.as_ref()))
        }
        [cmd, opt, profile] if cmd == "probe" && opt == "--profile" => {
            Some(preflight::inspect(profile))
        }
        [cmd, opt, plan, options @ ..]
            if cmd == "accept" && opt == "--plan" && plan == "profiles/p0.toml" =>
        {
            Some(accept::assess(cmd, options))
        }
        [cmd, opt, profile, kind, what, options @ ..]
            if opt == "--profile"
                && profile == "all"
                && ((cmd == "test" && kind == "--suite" && what == "required")
                    || (cmd == "bench" && kind == "--plan" && what == "profiles/bench.toml")) =>
        {
            Some(accept::assess(cmd, options))
        }
        _ => None,
    };
    if let Some(report) = report {
        let report = report
            .unwrap_or_else(|e| json!({"status":"incomplete","exit":2,"error":format!("{e:#}")}));
        println!("{report}");
        return ExitCode::from(match report["exit"].as_u64() {
            Some(0) => 0,
            Some(1) => 1,
            _ => 2,
        });
    }
    if let [cmd, m, manifest, r, runs] = args.as_slice()
        && cmd == "verdict"
        && m == "--manifest"
        && r == "--runs"
    {
        let (code, report) = verdict::evaluate(manifest.as_ref(), runs.as_ref());
        println!("{report}");
        return ExitCode::from(code);
    }
    let result = dispatch(&args);
    let code = match &result {
        Ok(()) => 0,
        Err(_) => 1,
    };
    println!(
        "{}",
        json!({"command":args.first(),"exit":code,"error":result.err().map(|e|format!("{e:#}"))})
    );
    ExitCode::from(code)
}
