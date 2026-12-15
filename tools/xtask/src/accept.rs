//! Qualification is deliberately separate from publication and baseline changes.
//! Keep all successful host checks when a board or external workload is absent.
use crate::{bench, build, package, preflight, probe_glx, run, verdict, verify};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

fn loaders() -> Result<()> {
    package::sdk::probe()?;
    package::probe_egl()?;
    probe_glx()?;
    run(Command::new("cargo").args([
        "test",
        "--offline",
        "--locked",
        "-p",
        "g31-vulkan",
        "loader_vk04_submit",
        "--",
        "--ignored",
    ]))?;
    let root = Path::new("dist/runtime").canonicalize()?;
    run(Command::new("cargo")
        .args([
            "test",
            "--locked",
            "--offline",
            "-p",
            "g31-vulkan",
            "system_loader",
            "--",
            "--ignored",
        ])
        .env("LD_LIBRARY_PATH", root.join("lib"))
        .env("VK_LOADER_LAYERS_DISABLE", "~implicit~")
        .env(
            "VK_DRIVER_FILES",
            root.join("share/vulkan/icd.d/g31_icd.json"),
        ))
}
fn step(steps: &mut Vec<Value>, name: &str, f: impl FnOnce() -> Result<()>) -> bool {
    let r = f();
    steps.push(json!({"name":name,"status":if r.is_ok(){"pass"}else{"fail"},"error":r.as_ref().err().map(|e|format!("{e:#}"))}));
    r.is_ok()
}
fn outcome(failed: bool, missing: bool) -> (u8, &'static str) {
    if failed {
        (1, "fail")
    } else if missing {
        (2, "incomplete")
    } else {
        (0, "pass")
    }
}
pub fn assess(command: &str) -> Result<Value> {
    ensure!(
        matches!(command, "accept" | "bench" | "test"),
        "unexpected action"
    );
    let mut steps = Vec::new();
    let profile = preflight::inspect("all")?;
    let mut failed = false;
    if command != "bench" {
        failed |= !step(&mut steps, "host", verify);
    }
    if command != "test" {
        failed |= !step(&mut steps, "host benchmarks", bench::host);
    }
    let manifest = Path::new("dist/graphics.json");
    let built = if command == "accept" {
        let ok = step(
            &mut steps,
            "two clean builds and packaging",
            package::reproduce,
        );
        failed |= !ok;
        ok
    } else {
        manifest.is_file()
    };
    let current = if built {
        let doc: Value =
            serde_json::from_slice(&fs::read(manifest).context("reading staged manifest")?)?;
        doc["source_sha256"] == package::source_id()?
    } else {
        false
    };
    let mut incomplete = !current;
    if current && command != "bench" {
        if build::native() {
            failed |= !step(&mut steps, "system loaders", loaders);
        } else {
            incomplete = true;
            steps.push(json!({"name":"system loaders","status":"incomplete","reason":"requires Linux AArch64"}));
        }
    }
    // On a failed rebuild never score an earlier package left under dist/.
    let evidence = if current {
        let (status, evidence) = verdict::evaluate(manifest, Path::new("runs"));
        failed |= status == 1;
        incomplete |= status != 0;
        evidence
    } else {
        json!({"status":"incomplete","reason":"no staged build for the current source"})
    };
    let (code, status) = outcome(failed, incomplete);
    Ok(
        json!({"command":command,"exit":code,"status":status,"steps":steps,
        "preflight":profile,"qualification":evidence,"submitted":false,"published":false}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failure_dominates_missing_evidence() {
        assert_eq!(outcome(true, true), (1, "fail"));
        assert_eq!(outcome(false, true), (2, "incomplete"));
        assert_eq!(outcome(false, false), (0, "pass"));
    }
}
