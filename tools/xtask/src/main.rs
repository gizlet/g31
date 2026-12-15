//! Run from the repository root via cargo xtask.
mod build;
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
        [cmd, t, target, r]
            if cmd == "build" && t == "--target" && target == build::TARGET && r == "--release" =>
        {
            build::build(std::path::Path::new("target/driver")).map(|_| ())
        }
        [cmd] if cmd == "verify" => verify(),
        _ => bail!("expected cargo xtask verify"),
    }
}

fn main() -> ExitCode {
    let args = env::args().skip(1).collect::<Vec<_>>();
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
