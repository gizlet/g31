//! Run from the repository root via cargo xtask.
mod bench;
mod build;
mod package;
mod registry;
mod replay;
mod stats;
mod verdict;
use anyhow::{Context, Result, bail, ensure};
use serde_json::json;
use std::{
    env,
    process::{Command, ExitCode},
};

fn run(cmd: &mut Command) -> Result<()> {
    eprintln!("+ {cmd:?}");
    let status = cmd.status().with_context(|| format!("spawning {cmd:?}"))?;
    ensure!(status.success(), "{cmd:?} returned {status}");
    Ok(())
}

fn verify() -> Result<()> {
    verdict::verify_plan()?;
    registry::check(false)?;
    replay::suite()?;
    run(Command::new("cargo").args(["fmt", "--all", "--", "--check"]))?;
    run(Command::new("cargo").args(["test", "--workspace", "--locked", "--offline"]))?;
    run(Command::new("cc").args([
        "-std=c11",
        "-Wall",
        "-Wextra",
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
        [cmd] if cmd == "generate" => registry::check(true),
        [cmd] if cmd == "registry" => registry::check(false),
        [cmd] if cmd == "probe-egl" => package::probe_egl(),
        [cmd] if cmd == "reproduce" => package::reproduce(),
        [cmd, opt, p] if cmd == "package" && opt == "--manifest" && p == "dist/graphics.json" => {
            package::package(
                std::path::Path::new("target/driver/g31"),
                std::path::Path::new("dist"),
            )
        }
        [cmd, t, target, r]
            if cmd == "build" && t == "--target" && target == build::TARGET && r == "--release" =>
        {
            build::build(std::path::Path::new("target/driver")).map(|_| ())
        }
        [cmd] if cmd == "verify" => verify(),
        _ => bail!(
            "expected verify, build --target aarch64-unknown-linux-gnu --release, package --manifest dist/graphics.json or reproduce"
        ),
    }
}

fn main() -> ExitCode {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if let [cmd, opt, path] = args.as_slice()
        && cmd == "analyze"
        && opt == "--input"
    {
        let report = stats::evaluate(path.as_ref())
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
