//! A record of which code of the driver runs, and how often. The compiler
//! uses it to put that code together and to spend its effort there. See
//! tools/pgo/README.md for how to make one.
use crate::run;
use anyhow::{Context, Result, bail, ensure};
use std::{
    env,
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
};

/// The record that belongs to the sources.
const FILE: &str = "tools/pgo/driver.profdata";
/// The compiler that `FILE` is for. Another one gives the functions other
/// names, and would not find any of them in there.
const COMPILER: &str = "tools/pgo/rustc.txt";
/// Set while this program stands in for `zig`, to where that is.
const ZIG: &str = "G31_REAL_ZIG";

/// Flags for the ordinary build.
pub fn uses(root: &Path) -> Result<String> {
    if !Path::new(FILE).exists() {
        return Ok(String::new());
    }
    let wanted = fs::read_to_string(COMPILER)?;
    let found = version()?;
    ensure!(
        wanted.trim() == found,
        "{FILE} is for {}, not for {found}: make a new one or remove it, see tools/pgo/README.md",
        wanted.trim()
    );
    // Functions that have changed since then go without.
    let quiet = "-Cllvm-args=-no-pgo-warn-mismatch";
    Ok(format!(
        " -Cprofile-use={} {quiet}",
        root.join(FILE).display()
    ))
}

/// Flags for a driver that counts what runs.
pub const RECORDS: &str = " -Cprofile-generate --cfg g31_profile";

fn version() -> Result<String> {
    let out = Command::new("rustc").arg("--version").output()?;
    ensure!(out.status.success(), "rustc --version failed");
    Ok(String::from_utf8(out.stdout)?.trim().to_owned())
}

/// The compiler asks for the symbol that starts the counters with an option
/// that `zig cc` does not have. The driver refers to it as well, so do without.
pub fn build_with_zig(cargo: &mut Command) -> Result<()> {
    let zig = env::var_os("CARGO_ZIGBUILD_ZIG_PATH").unwrap_or_else(|| "zig".into());
    cargo
        .env(ZIG, zig)
        .env("CARGO_ZIGBUILD_ZIG_PATH", env::current_exe()?);
    Ok(())
}

/// Run `zig` without that option, if this is what the program is for.
pub fn stand_in() -> Option<ExitCode> {
    let zig = env::var_os(ZIG)?;
    let mut command = Command::new(zig);
    command.env_remove(ZIG);
    let mut args = env::args_os().skip(1);
    while let Some(arg) = args.next() {
        if arg == "-u" {
            args.next();
        } else {
            command.arg(arg);
        }
    }
    let code = match command.status() {
        Ok(status) => status.code().unwrap_or(1),
        Err(e) => {
            eprintln!("zig: {e}");
            1
        }
    };
    Some(ExitCode::from(u8::try_from(code).unwrap_or(1)))
}

fn tool() -> Result<PathBuf> {
    if let Some(path) = env::var_os("LLVM_PROFDATA") {
        return Ok(path.into());
    }
    let out = Command::new("rustc")
        .args(["--print", "target-libdir"])
        .output()?;
    let lib = PathBuf::from(String::from_utf8(out.stdout)?.trim());
    let path = lib.with_file_name("bin").join("llvm-profdata");
    ensure!(
        path.exists(),
        "no {}: run rustup component add llvm-tools, or set LLVM_PROFDATA",
        path.display()
    );
    Ok(path)
}

/// Make the record from what programs have left. A folder stands for one
/// kind of work. Each kind counts the same, however long it took.
pub fn merge(folders: &[String]) -> Result<()> {
    ensure!(!folders.is_empty(), "expected folders with .profraw files");
    let tool = tool()?;
    let temp = Path::new("target/profile/merge");
    fs::create_dir_all(temp)?;
    let mut parts = Vec::new();
    for (i, folder) in folders.iter().enumerate() {
        let mut raw = Vec::new();
        for entry in fs::read_dir(folder).with_context(|| format!("reading {folder}"))? {
            let path = entry?.path();
            if path.extension() == Some(OsStr::new("profraw")) {
                raw.push(path);
            }
        }
        if raw.is_empty() {
            bail!("no .profraw file in {folder}");
        }
        raw.sort();
        let part = temp.join(format!("{i}.profdata"));
        // A program that is killed can leave a file with an end missing.
        run(Command::new(&tool)
            .args(["merge", "--sparse", "--failure-mode=all", "-o"])
            .arg(&part)
            .args(&raw))?;
        let shown = Command::new(&tool).arg("show").arg(&part).output()?;
        let shown = String::from_utf8(shown.stdout)?;
        let total = total_count(&shown).with_context(|| format!("counting {folder}"))?;
        eprintln!("{folder}: {total} in all");
        parts.push((part, total));
    }
    let most = parts.iter().map(|p| p.1).max().unwrap_or(1);
    let mut command = Command::new(&tool);
    command.args(["merge", "--sparse", "-o", FILE]);
    for (part, total) in &parts {
        let weight = (most as f64 / *total as f64).round().max(1.) as u64;
        command.arg(format!("--weighted-input={weight},{}", part.display()));
    }
    run(&mut command)?;
    fs::write(COMPILER, version()? + "\n")?;
    Ok(())
}

fn total_count(shown: &str) -> Option<u64> {
    let line = shown
        .lines()
        .find_map(|l| l.strip_prefix("Total count: "))?;
    line.trim().parse().ok().filter(|&n| n > 0)
}

#[test]
fn the_record_is_for_the_compiler_of_the_workspace() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    if !root.join(FILE).exists() {
        return;
    }
    let compiler = fs::read_to_string(root.join(COMPILER)).unwrap();
    let pinned = fs::read_to_string(root.join("rust-toolchain.toml")).unwrap();
    let channel = pinned
        .lines()
        .find_map(|l| l.strip_prefix("channel = "))
        .unwrap()
        .trim_matches('"');
    assert!(
        compiler.starts_with(&format!("rustc {channel} ")),
        "make a new record, see tools/pgo/README.md"
    );
}

#[test]
fn counts_come_from_the_summary_of_the_tool() {
    let shown = "Total functions: 3\nMaximum function count: 9\nTotal count: 1234\n";
    assert_eq!(total_count(shown), Some(1234));
    assert_eq!(total_count("Total count: 0"), None);
    assert_eq!(total_count(""), None);
}
