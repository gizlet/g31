//! Qualification is deliberately separate from publication and baseline changes.
//! Keep all successful host checks when a board or external workload is absent.
mod indexed;
use crate::{bench, build, package, preflight, probe_glx, run, verdict, verify};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

/// A separate CPU implementation checks the validity and expected pixels of
/// the Vulkan workload. No output from this process enters board evidence.
pub fn reference() -> Result<()> {
    ensure!(
        build::native(),
        "the Vulkan reference requires Linux AArch64"
    );
    let manifest = if let Some(file) = std::env::var_os("G31_REFERENCE_LVP") {
        std::path::PathBuf::from(file)
    } else {
        let mut found = Vec::new();
        for e in fs::read_dir("/usr/share/vulkan/icd.d")? {
            let e = e?;
            if e.file_name()
                .to_str()
                .is_some_and(|s| s.starts_with("lvp_icd.") && s.ends_with(".json"))
            {
                found.push(e.path());
            }
        }
        ensure!(
            found.len() == 1,
            "set G31_REFERENCE_LVP to exactly one Lavapipe manifest"
        );
        found.remove(0)
    };
    let manifest = manifest.canonicalize()?;
    ensure!(
        manifest.is_file() && fs::read_to_string(&manifest)?.contains("libvulkan_lvp.so"),
        "expected a Lavapipe manifest"
    );
    // Run in separate processes so LLVM's native vector width is fixed
    // before the first device is created. Lavapipe can reuse cached code
    // compiled for a different forced width even across processes.
    // Disable its disk cache here and check the observed width too.
    for (bits, width) in [("128", 4), ("256", 8)] {
        let env = [
            ("LP_NATIVE_VECTOR_WIDTH", bits),
            ("MESA_SHADER_CACHE_DISABLE", "true"),
        ];
        let clock = fixture_with_env(
            "device::tests::timestamp::software_timestamp_reference",
            false,
            Some(&manifest),
            &env,
        )?;
        timestamps(&clock, Some(bits))?;
        let draws = fixture_with_env(
            "device::tests::draw::direct::software_direct_reference",
            false,
            Some(&manifest),
            &env,
        )?;
        draw_parameters(&draws, Some(bits))?;
        let indexed_draws = fixture_with_env(
            "device::tests::draw::direct::indexed::software_indexed_draw_reference",
            false,
            Some(&manifest),
            &env,
        )?;
        indexed::reference(&indexed_draws, bits)?;
        let indirect_draws = fixture_with_env(
            "device::tests::draw::direct::indexed::indirect::software_indirect_draw_reference",
            false,
            Some(&manifest),
            &env,
        )?;
        indexed::indirect_reference(&indirect_draws, bits)?;
        let shared = fixture_with_env(
            "device::tests::draw::direct::jm::software_shared_secondary_reference",
            false,
            Some(&manifest),
            &env,
        )?;
        indexed::shared_reference(&shared, bits)?;
        let images = fixture_with_env(
            "device::tests::draw::events::software_image_event_reference",
            false,
            Some(&manifest),
            &env,
        )?;
        for modern in [false, true] {
            let suffix = format!(
                " image events sync2={modern} primaries=2 phases=3 pixels=768 row_guards=192 copy and clear verified"
            );
            ensure!(
                images
                    .lines()
                    .filter(|s| software_row(s) == Some((bits, suffix.as_str())))
                    .count()
                    == 1,
                "missing image event reference for {bits} bits with sync2={modern}"
            );
        }
        let robust = fixture_with_env(
            "device::tests::compute_cases::robust::reference::software_robust_reference",
            false,
            Some(&manifest),
            &env,
        )?;
        robust_buffers(&robust, Some(width))?;
        let shared = fixture_with_env(
            "device::tests::compute_cases::workgroup::software_workgroup_reference",
            false,
            Some(&manifest),
            &env,
        )?;
        workgroup(&shared, Some(bits))?;
        let atomics = fixture_with_env(
            "device::tests::compute_cases::atomic_reference::software_atomic_reference",
            false,
            Some(&manifest),
            &env,
        )?;
        atomic_workload(&atomics, Some(bits))?;
        let ballots = fixture_with_env(
            "device::tests::ballots::reference::software_ballot_reference",
            false,
            Some(&manifest),
            &env,
        )?;
        ballot_workload(&ballots, true, width)?;
        let subgroups = fixture_with_env(
            "device::tests::subgroups::reference::software_subgroup_reference",
            false,
            Some(&manifest),
            &env,
        )?;
        subgroup_workload(&subgroups, true, width)?;
    }
    let vertices = fixture_with_env(
        "device::tests::draw::robust::software_vertex_reference",
        false,
        Some(&manifest),
        &[("MESA_SHADER_CACHE_DISABLE", "true")],
    )?;
    robust_vertices(&vertices, true)?;
    let targets = fixture_with_env(
        "device::tests::draw::imageless::software_imageless_reference",
        false,
        Some(&manifest),
        &[("MESA_SHADER_CACHE_DISABLE", "true")],
    )?;
    imageless(&targets, true)?;
    let arithmetic = fixture_with_env(
        "device::tests::compute_cases::reference::software_arithmetic_reference",
        false,
        Some(&manifest),
        &[("MESA_SHADER_CACHE_DISABLE", "true")],
    )?;
    arithmetic_workload(&arithmetic, true)?;
    let visibility = fixture(
        "device::tests::visibility::software_visibility_reference",
        false,
        Some(&manifest),
    )?;
    visibility_workload(&visibility, true)?;
    let addresses = fixture(
        "device::tests::address_reference::software_address_reference",
        false,
        Some(&manifest),
    )?;
    ensure!(
        addresses.lines().any(|line| line.ends_with(
            "physical buffer pointers, table, shared storage and alias guards verified"
        )),
        "missing device-address readback and guards"
    );
    let uniforms = fixture(
        "device::tests::uniform_reference::software_uniform_reference",
        false,
        Some(&manifest),
    )?;
    for mode in UNIFORM_MODES {
        let passed = format!("software {mode} uniform readback and guards verified");
        let skip = format!("software {mode} skipped unsupported update-after-bind");
        ensure!(
            uniforms
                .lines()
                .any(|line| line == passed || (mode.ends_with("Late") && line == skip)),
            "missing software descriptor evidence for {mode}"
        );
    }
    let promoted = fixture(
        "device::tests::promotion::software_promoted_reference",
        false,
        Some(&manifest),
    )?;
    promoted_workload(&promoted, "software")?;
    let diagnostics = fixture(
        "device::tests::draw::reference::software_draw_reference",
        false,
        Some(&manifest),
    )?;
    ensure!(
        ["dynamic=false", "dynamic=true"]
            .into_iter()
            .all(|mode| diagnostics
                .lines()
                .any(|s| s.contains(mode) && s.ends_with("draw and pixel checks passed"))),
        "Vulkan validation and pixel checks did not finish in both rendering modes"
    );
    let sampled = fixture(
        "device::tests::draw::sampled::software_sampled_reference",
        false,
        Some(&manifest),
    )?;
    partial_samples(&sampled, true)?;
    // Require every baseline format in both modes. Mesa builds can expose
    // additional ETC2/EAC or ASTC formats, which the workload checks too.
    for dynamic in [false, true] {
        let decoded = format!("dynamic={dynamic}, decoded_formats=50, decoded_blits=50");
        ensure!(
            sampled.lines().any(|line| line.ends_with(&decoded)),
            "missing decoded texture reference, {decoded}"
        );
        for format in ["RGBA8", "SRGBA8", "BGRA8", "SBGRA8"]
            .map(String::from)
            .into_iter()
            .chain((131..=142).map(|n| format!("VkFormat({n})")))
        {
            for proof in [
                "sampler and raw block checks passed",
                "flipped scaled blit and guards verified",
            ] {
                let signal = format!("dynamic={dynamic}, format={format}, {proof}");
                ensure!(
                    sampled.lines().any(|line| line.ends_with(&signal)),
                    "missing sampled-image reference, {signal}"
                );
            }
        }
    }
    let msaa = fixture(
        "device::tests::draw::reference::software_msaa_reference",
        false,
        Some(&manifest),
    )?;
    clear_workload(&msaa, true)?;
    for dynamic in [false, true] {
        for format in ["RGBA8", "BGRA8"] {
            let proof =
                format!("dynamic={dynamic}, format={format}, 4x mask and resolve checks passed");
            ensure!(
                msaa.lines().any(|line| line.ends_with(&proof)),
                "missing multisample reference for {format}, dynamic={dynamic}"
            );
        }
    }
    let regions = fixture(
        "device::tests::draw::reference::software_region_resolve_reference",
        false,
        Some(&manifest),
    )?;
    for command in ["vkCmdResolveImage", "vkCmdResolveImage2"] {
        for format in ["RGBA8", "BGRA8"] {
            let proof =
                format!("command={command}, format={format}, 4x regions and guards verified");
            ensure!(
                regions.lines().any(|line| line.ends_with(&proof)),
                "missing region resolve for {format}, {command}"
            );
        }
    }
    let dispatches = fixture(
        "device::tests::indexed::software_indexed_reference",
        false,
        Some(&manifest),
    )?;
    for groups in [1, 19, 4093] {
        ensure!(
            dispatches.lines().any(|line| line.ends_with(&format!(
                "groups={groups} local=7 indexed dispatch and guards verified"
            ))),
            "missing validated Vulkan compute output for {groups} groups"
        );
    }
    let presentation = fixture(
        "device::tests::draw::reference::present::software_present_reference",
        false,
        Some(&manifest),
    )?;
    ensure!(
        presentation.contains("XCB FIFO screen pixels verified"),
        "no software swapchain readback"
    );
    Ok(())
}

// These Linux tests need their own loader or window server. Select named
// tests explicitly: running all ignored tests would include real GPU work.
fn fixture(test: &str, xvfb: bool, reference: Option<&Path>) -> Result<String> {
    fixture_with_env(test, xvfb, reference, &[])
}

fn fixture_with_env(
    test: &str,
    xvfb: bool,
    reference: Option<&Path>,
    env: &[(&str, &str)],
) -> Result<String> {
    let mut cmd = Command::new("timeout");
    cmd.envs(env.iter().copied()).arg("120");
    if xvfb {
        cmd.args([
            "xvfb-run",
            "-a",
            "-s",
            "-screen 0 128x96x24 -nolisten tcp -noreset",
        ]);
    }
    if let Some(file) = reference {
        cmd.env("G31_REFERENCE_LVP", file);
    }
    let result = cmd
        .args([
            "cargo",
            "test",
            "--offline",
            "--locked",
            "-p",
            "g31-vulkan",
            test,
            "--",
            "--exact",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env_remove("G31_REFERENCE_CHILD")
        .env_remove("G31_VK04_TEST_CHILD")
        .env_remove("G31_WSI_TEST_CHILD")
        .env_remove("G31_VK_CACHE_CHECK_CHILD")
        .env_remove("G31_DIAGNOSTIC")
        .env_remove("G31_RENDER_NODE")
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET")
        .env("G31_TEST_XVFB", "1")
        .output()
        .with_context(|| format!("running {test}"))?;
    let text = String::from_utf8_lossy(&result.stdout);
    let diagnostics = String::from_utf8_lossy(&result.stderr);
    eprint!("{diagnostics}{text}");
    ensure!(
        result.status.success() && text.contains("test result: ok. 1 passed; 0 failed"),
        "fixture {test} did not pass ({})",
        result.status
    );
    Ok(diagnostics.into_owned())
}

pub fn wsi() -> Result<()> {
    ensure!(build::native(), "the WSI checks require Linux AArch64");
    let dist = Path::new("dist").canonicalize()?;
    let src = dist.join("fixtures/src/vulkan-wsi.c");
    ensure!(
        fs::read(&src)? == fs::read("crates/vulkan/tests/wsi_loader.c")?,
        "unexpected Vulkan WSI probe source"
    );
    let exe = Path::new("target/wsi-loader");
    run(Command::new("cc")
        .args(["-Wall", "-Wextra", "-Werror", "-std=c11", "-I"])
        .arg(dist.join("sdk/include"))
        .arg(src)
        .args(["-ldl", "-o"])
        .arg(exe))?;
    let lib = dist.join("runtime/lib");
    run(Command::new("timeout")
        .arg("30")
        .arg(exe)
        .arg(lib.join("libvulkan_g31.so"))
        .env("LD_LIBRARY_PATH", &lib)
        .env("LD_BIND_NOW", "1")
        .env_remove("LD_PRELOAD")
        .env_remove("G31_DIAGNOSTIC")
        .env_remove("G31_RENDER_NODE")
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .env_remove("WAYLAND_SOCKET"))?;
    fixture("device::swapchain::tests::loader_wsi06", false, None)?;
    fixture(
        "wsi::x11::present_queue::tests::xvfb_private_present_events_release_and_borrowed_display_lifetime",
        true,
        None,
    )?;
    Ok(())
}
pub fn wayland_wire() -> Result<()> {
    ensure!(
        build::native(),
        "the Wayland protocol checks require Linux AArch64"
    );
    for test in [
        "real_queue_orders_callbacks_release_and_retired_storage",
        "new_surface_feedback_obsoletes_old_imports_without_losing_their_releases",
    ] {
        fixture(&format!("wsi::wayland::tests::wire::{test}"), false, None)?;
    }
    Ok(())
}

const UNIFORM_MODES: [&str; 7] = [
    "Inline",
    "InlineLate",
    "InlineTemplate",
    "Ubo",
    "UboDynamic",
    "UboLate",
    "UboTemplate",
];

fn promoted_workload(proof: &str, implementation: &str) -> Result<()> {
    for event in [
        "private data slots and maintenance4 resource requirements verified",
        "dynamic=false, cached vec4 to vec3 pipeline draw verified",
        "dynamic=true, cached vec4 to vec3 pipeline draw verified",
        "LocalSizeId=1 dispatch and pipeline cache verified",
        "LocalSizeId=7 dispatch and pipeline cache verified",
        "LocalSizeId=13 dispatch and pipeline cache verified",
        "graphics and compute cache round trips verified",
    ] {
        let expected = format!("{implementation} {event}");
        ensure!(
            proof.lines().any(|line| line == expected),
            "missing workload observation {expected}"
        );
    }
    Ok(())
}

fn robust_buffers(log: &str, software: Option<u32>) -> Result<()> {
    for dynamic in [false, true] {
        let cases = format!("dynamic={dynamic} storage=343 uniform=16 indirect=6");
        let late = if dynamic { 0 } else { 6 };
        let ok = if let Some(width) = software {
            let tag = format!(", robust width={width} {cases} late=");
            log.lines().any(|line| {
                let Some((name, values)) = line.split_once(&tag) else {
                    return false;
                };
                let Some(values) = values.strip_suffix(" binding guards verified") else {
                    return false;
                };
                let Some((n, alt)) = values.split_once(" storage_alternatives=") else {
                    return false;
                };
                let Some((s, u)) = alt.split_once(" uniform_alternatives=") else {
                    return false;
                };
                // Reference ICDs may not expose update-after-bind. RBA1
                // permits other in-allocation values for short accesses.
                name.starts_with("software ")
                    && n.parse::<u32>().is_ok_and(|n| n == 0 || n == late)
                    && s.parse::<u32>().is_ok_and(|n| n <= 343 + 6 + late)
                    && u.parse::<u32>().is_ok_and(|n| n <= 16 + late)
            })
        } else {
            let marker =
                format!("loader robust {cases} late={late} ranges, zero fill and replay verified");
            log.lines().any(|s| s == marker)
        };
        ensure!(ok, "missing robust buffer result for {cases}");
    }
    Ok(())
}

fn draw_parameters(log: &str, vector: Option<&str>) -> Result<()> {
    let mut expected = std::collections::BTreeSet::new();
    let (suffix, tail) = if vector.is_some() {
        (
            "pixels=3072 A/B/A base values and guards verified",
            "two instances and guards verified",
        )
    } else {
        expected.insert("disabled, 8 modules rejected".to_owned());
        (
            "batches=192 split and resources verified",
            "staged vertices and identity verified",
        )
    };
    for promoted in [false, true] {
        for dynamic in [false, true] {
            for format in [37, 44] {
                expected.insert(format!("promoted={promoted} dynamic={dynamic} format={format} modules=8 submissions=24 {suffix}"));
            }
        }
    }
    expected.insert(format!("robust tail, {tail}"));
    for line in log.lines() {
        let Some((device, proof)) = line.split_once(" direct parameters ") else {
            continue;
        };
        let matches = match vector {
            Some(bits) => software_row(device) == Some((bits, "")),
            None => device == "loader",
        };
        ensure!(
            matches && expected.remove(proof),
            "unexpected draw parameters result {line}"
        );
    }
    ensure!(
        expected.is_empty(),
        "missing draw parameters checks {expected:?}"
    );
    Ok(())
}

fn indirect_dispatch(log: &str) -> Result<()> {
    for expected in [
        "loader indirect slots=[12, 6, 194, 6, 12, 6] fences=236 zero=90 failed=7 address=1 early_cpu_reads=0",
        "loader indirect ABI, 12-byte arguments, guarded replay, zero-work fences and rejected grids verified",
        "loader subgroup indirect replay 3 -> 4 rejected the short range at fence completion",
    ] {
        ensure!(
            log.lines().filter(|line| *line == expected).count() == 1,
            "missing or duplicate indirect trace: {expected}"
        );
    }
    Ok(())
}

fn timestamps(log: &str, vector: Option<&str>) -> Result<()> {
    let rows = log
        .lines()
        .filter_map(|l| {
            let (device, payload) = l.split_once(" timestamp ")?;
            let fits = match vector {
                Some(bits) => software_row(device) == Some((bits, "")),
                None => device == "loader",
            };
            fits.then_some(payload)
        })
        .collect::<Vec<_>>();
    ensure!(
        rows.len() == 5,
        "expected three timestamp modes and two rendering checks"
    );
    let mut width = None;
    for (mode, count, early) in [
        ("standalone", 8, 4),
        ("promoted", 8, 4),
        ("queue-only", 5, 1),
    ] {
        let prefix = format!("mode={mode} bits=");
        let suffix =
            format!(" dispatches={count} early_waits={early} reset, replay and copies verified");
        let bits = rows
            .iter()
            .find_map(|s| {
                s.strip_prefix(&prefix)?
                    .strip_suffix(&suffix)?
                    .parse::<u32>()
                    .ok()
            })
            .with_context(|| format!("missing timestamp result for {mode}"))?;
        ensure!(
            (36..=64).contains(&bits)
                && (vector.is_some() || bits == 36)
                && width.is_none_or(|n| n == bits),
            "inconsistent timestamp width"
        );
        width = Some(bits);
    }
    let proof = if vector.is_some() {
        "pixels verified"
    } else {
        "order captured"
    };
    for dynamic in [false, true] {
        let marker = format!("dynamic={dynamic}, HOST, clear and draw {proof}");
        ensure!(
            rows.contains(&marker.as_str()),
            "missing timestamp {marker}"
        );
    }
    Ok(())
}

fn workgroup(log: &str, bits: Option<&str>) -> Result<()> {
    for (robust, count) in [(false, 1170), (true, 1752)] {
        let prefix = format!("workgroup robust={robust}, zero and peer");
        let ok = if let Some(bits) = bits {
            let marker = format!(" {prefix} checks passed, dispatches={count} alternatives=");
            log.lines().any(|line| {
                let Some((width, rest)) = software_row(line) else {
                    return false;
                };
                let Some(n) = rest.strip_prefix(&marker) else {
                    return false;
                };
                // Only 582 of the robust dispatches have partial descriptors.
                width == bits && n.parse::<u32>().is_ok_and(|n| n == 0 || robust && n <= 582)
            })
        } else {
            let marker = format!("loader {prefix} dispatches captured, dispatches={count}");
            log.lines().any(|line| line == marker)
        };
        ensure!(ok, "missing {prefix} evidence");
    }
    if bits.is_some() {
        ensure!(log.lines().any(|line| matches!(line,
            "workgroup robustness2 alignment=1, 582 short writes and payload guards verified"
            | "workgroup robustness2 alignment=4, 582 short writes and payload guards verified"
            | "workgroup robustness2 skipped, CPU lacks VK_EXT_robustness2 buffer access"
        )), "missing workgroup robustness2 result or unsupported-device report");
    }
    Ok(())
}

fn imageless(log: &str, software: bool) -> Result<()> {
    for samples in [1, 4] {
        let label = format!("imageless samples={samples}, A/B/A");
        let ok = if software {
            let suffix = format!(", {label} pixels verified");
            log.lines()
                .any(|l| l.starts_with("software reference ") && l.ends_with(&suffix))
        } else {
            let tag = format!("loader {label} targets captured");
            log.lines().any(|l| l == tag)
        };
        ensure!(ok, "missing {label} attachment rotation");
    }
    Ok(())
}

fn robust_vertices(log: &str, software: bool) -> Result<()> {
    for dynamic in [false, true] {
        let ok = if software {
            let suffix = format!(", dynamic={dynamic}, robust vertices and clear verified");
            log.lines()
                .any(|line| line.starts_with("software reference ") && line.ends_with(&suffix))
        } else {
            let marker =
                format!("loader dynamic={dynamic}, robust vertex transfer and draw captured");
            log.lines().any(|line| line == marker)
        };
        ensure!(ok, "missing robust vertex check for dynamic={dynamic}");
    }
    Ok(())
}

// Parse the first device label once. A second width or a concatenated
// record can never stand in for the width associated with this observation.
fn software_row(line: &str) -> Option<(&str, &str)> {
    let (version, body) = line
        .strip_prefix("software llvmpipe (LLVM")?
        .split_once(", ")?;
    if !version.is_empty() {
        let v = version.strip_prefix(' ')?;
        if !v.as_bytes().first()?.is_ascii_digit()
            || !v
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._+-~".contains(&b))
        {
            return None;
        }
    }
    let (bits, rest) = body.split_once(" bits),")?;
    if bits.starts_with('0')
        || !bits.bytes().all(|b| b.is_ascii_digit())
        || bits.parse::<u16>().is_err()
    {
        return None;
    }
    Some((bits, rest))
}

#[test]
fn a_report_has_one_llvm_device_and_one_vector_width() {
    for llvm in ["LLVM", "LLVM 20", "LLVM 19.1.7", "LLVM 21.0.0git"] {
        let row = format!("software llvmpipe ({llvm}, 128 bits), detail");
        assert_eq!(software_row(&row), Some(("128", " detail")));
    }
    for bad in [
        "LLVM ",
        "LLVM 19, 256 bits), other",
        "LLVM 19.1 extra",
        "unknown",
        "",
    ] {
        let row = format!("software llvmpipe ({bad}, 128 bits), detail");
        assert_ne!(software_row(&row), Some(("128", " detail")));
    }
}

fn graphics_prefix<'a>(first: &'a str, label: &str, software: bool) -> Result<&'a str> {
    if !software {
        return Ok("loader ");
    }
    let (prefix, _) = first.split_once(label).context("missing graphics device")?;
    let device = prefix
        .strip_prefix("software reference ")
        .context("unknown graphics reference")?;
    let line = format!("software {device}");
    ensure!(
        matches!(software_row(&line), Some((_, " "))),
        "invalid graphics reference device"
    );
    Ok(prefix)
}

fn partial_samples(log: &str, software: bool) -> Result<()> {
    const LABEL: &str = "partial indexed sampler dynamic=";
    let rows: Vec<_> = log.lines().filter(|l| l.contains(LABEL)).collect();
    ensure!(
        rows.len() == 4,
        "incomplete or duplicate partial sampler trace"
    );
    let prefix = graphics_prefix(rows[0], LABEL, software)?;
    let proof = if software {
        "pixels and guards"
    } else {
        "gathers and callbacks"
    };
    for dynamic in [false, true] {
        for format in ["RGBA8", "BGRA8"] {
            let line = format!("{prefix}{LABEL}{dynamic}, format={format}, A/B/A {proof} verified");
            ensure!(
                rows.contains(&line.as_str()),
                "missing partial sampler result for {format}, dynamic={dynamic}"
            );
        }
    }
    Ok(())
}

fn clear_workload(log: &str, software: bool) -> Result<()> {
    const LABEL: &str = "vkCmdClearAttachments dynamic=";
    let rows: Vec<_> = log.lines().filter(|l| l.contains(LABEL)).collect();
    ensure!(
        rows.len() == 4,
        "incomplete or duplicate attachment clear trace"
    );
    let prefix = graphics_prefix(rows[0], LABEL, software)?;
    let proof = if software {
        "replay and guards"
    } else {
        "A/B/A callbacks"
    };
    const PARTIAL: &str = "partial renderArea dynamic=";
    let partial: Vec<_> = log.lines().filter(|l| l.contains(PARTIAL)).collect();
    ensure!(partial.len() == 4, "incomplete or duplicate scissor trace");
    for dynamic in [false, true] {
        for format in ["RGBA8", "BGRA8"] {
            let clipped =
                format!("{prefix}{PARTIAL}{dynamic}, format={format}, 1x and 4x {proof} verified");
            ensure!(
                partial.contains(&clipped.as_str()),
                "missing scissor result for {format}, dynamic={dynamic}"
            );
            let expected =
                format!("{prefix}{LABEL}{dynamic}, format={format}, 1x and 4x {proof} verified");
            ensure!(
                rows.contains(&expected.as_str()),
                "missing clear result for {format}, dynamic={dynamic}"
            );
        }
    }
    Ok(())
}

fn atomic_workload(log: &str, bits: Option<&str>) -> Result<()> {
    let mut found = log
        .lines()
        .filter(|line| line.contains(" atomic int/uint "));
    let row = found.next().context("missing atomic SSBO results")?;
    ensure!(found.next().is_none(), "duplicate atomic SSBO results");
    let common = "atomic int/uint modules=32 direct=36 indirect=72 empty=36";
    let valid = match bits {
        Some(bits) => software_row(row).is_some_and(|(actual, rest)| {
            bits == actual
                && rest
                    == format!(" {common} old=1386 discarded=1386 guards=5418 arguments verified")
        }),
        None => {
            row == format!(
                "loader {common} commands=268 ranges=4/256 program, push and guard checks verified"
            )
        }
    };
    ensure!(valid, "incomplete atomic SSBO results");
    Ok(())
}

#[test]
fn atomic_evidence_separates_captured_commands_from_software_values() {
    let loader = "loader atomic int/uint modules=32 direct=36 indirect=72 empty=36 commands=268 ranges=4/256 program, push and guard checks verified";
    let software = "software llvmpipe (LLVM, 128 bits), atomic int/uint modules=32 direct=36 indirect=72 empty=36 old=1386 discarded=1386 guards=5418 arguments verified";
    for (line, width) in [(loader, None), (software, Some("128"))] {
        atomic_workload(line, width).unwrap();
        assert!(atomic_workload("", width).is_err());
        assert!(atomic_workload(&format!("{line}\n{line}"), width).is_err());
        for token in line
            .split_whitespace()
            .skip_while(|token| *token != "atomic")
        {
            assert!(
                atomic_workload(&line.replacen(token, "", 1), width).is_err(),
                "{token}"
            );
        }
    }
    assert!(atomic_workload(loader, Some("128")).is_err());
    assert!(atomic_workload(software, None).is_err());
    assert!(atomic_workload(software, Some("256")).is_err());
    assert!(atomic_workload(&software.replace("llvmpipe", "unknown"), Some("128")).is_err());
    for bad in [
        format!("{software}{software}"),
        software.replace("LLVM", ""),
        software.replace("LLVM", "LLVM 19.1.7, 256 bits), extra"),
        software.replace("LLVM", "LLVM placeholder"),
        software.replace("LLVM", "LLVM 19.1, 128 bits), extra"),
    ] {
        assert!(atomic_workload(&bad, Some("128")).is_err());
    }
    atomic_workload(&software.replace("128 bits", "256 bits"), Some("256")).unwrap();
}

fn arithmetic_workload(log: &str, reference: bool) -> Result<()> {
    let mut renderer = None;
    let mut proof = |mode: String, software: &str, loader: &str| -> Result<()> {
        let prefix = format!(" {mode} ");
        let mut records = log.lines().filter(|s| s.contains(&prefix));
        let row = records
            .next()
            .with_context(|| format!("missing Vulkan arithmetic check for {mode}"))?;
        ensure!(
            records.next().is_none(),
            "duplicate Vulkan arithmetic check for {mode}"
        );
        if reference {
            let (_, rest) = software_row(row).context("invalid arithmetic renderer")?;
            let name = &row[..row.len() - rest.len()];
            ensure!(
                *renderer.get_or_insert(name) == name
                    && rest == format!(" {mode} {software} verified"),
                "wrong arithmetic observation for {mode}"
            );
        } else {
            ensure!(
                row == format!("loader {mode} {loader} verified"),
                "wrong loader observation for {mode}"
            );
        }
        Ok(())
    };
    ensure!(
        log.lines().filter(|s| s.contains(" i32 input=")).count() == 2,
        "missing or duplicate signed compute trace"
    );
    for input in ["Buffer", "Dynamic"] {
        proof(
            format!("i32 input={input} specs=-7/3/-1 replay=A/B/A dispatches=9"),
            "values and guards",
            "uniform values and ranges",
        )?;
    }
    // The scalar-only controls are for reference drivers exposing that
    // optional feature. Neither the ICD nor its acceptance gate requires it.
    for (profile, count) in [("Extended", 138), ("Standard", 216)] {
        for input in ["Buffer", "Dynamic", "Inline"] {
            proof(
                format!("layout={profile} input={input} dispatches={count}"),
                "values and guards",
                "uniform values and ranges",
            )?;
        }
    }
    for (shape, count) in [
        ("Packed", 128),
        ("Byte", 192),
        ("Half", 192),
        ("Word", 192),
        ("Specialized", 4096),
    ] {
        proof(
            format!("dot={shape} dispatches={count}"),
            "integer results and guards",
            "shapes, parameters and ranges",
        )?;
    }
    if !reference {
        ensure!(
            log.lines()
                .any(|s| s
                    == "loader layout and dot features, 30 scalar acceleration flags verified"),
            "missing promoted and standalone integer dot properties"
        );
    }
    Ok(())
}

fn ballot_workload(log: &str, reference: bool, width: u32) -> Result<()> {
    ensure!(
        width == 4 || reference && width == 8,
        "invalid ballot width {width}"
    );
    // Exhaust all sources and predicate masks, then repeat representative
    // masks for raw and specialized modules. An SSA load of a constant also
    // needs dynamic broadcast enablement, even without a push source.
    let dynamic = width * ((1 << width) + 9 * 6) + 6;
    for (name, count) in [
        ("Fixed", 13 * 6),
        ("Dynamic", dynamic),
        ("Packed", 6 * width),
    ] {
        let mode = format!("width={width} ballot={name} dispatches={count}");
        let ok = if reference {
            let suffix = format!(", {mode} broadcast values and guards verified");
            log.lines()
                .any(|line| line.starts_with("software ") && line.ends_with(&suffix))
        } else {
            let marker = format!("loader {mode} features, push words and ranges verified");
            log.lines().any(|line| line == marker)
        };
        ensure!(ok, "missing Vulkan broadcast or ballot check for {mode}");
    }
    Ok(())
}

fn subgroup_workload(log: &str, reference: bool, width: u32) -> Result<()> {
    // Six fixed inputs, four additional specializations and X=1..64.
    // For both features, add the Vulkan memory model input in all six
    // pipeline configurations. The number of legal full grids varies.
    let aligned = match width {
        4 => 23,
        8 if reference => 14,
        _ => anyhow::bail!("unexpected subgroup size {width}"),
    };
    for (control, full, count) in [
        (false, false, 74),
        (false, true, 74 + aligned),
        (true, false, 222),
        (true, true, 222 + 3 * aligned + 6),
    ] {
        let mode = format!("width={width} cases={count} control={control} full={full}");
        let verified = if reference {
            let suffix = format!(", {mode} subgroup IDs, lanes, elections and guards verified");
            log.lines()
                .any(|s| s.starts_with("software ") && s.ends_with(&suffix))
        } else {
            let marker = format!("loader {mode} subgroup dispatch and specialization verified");
            log.lines().any(|s| s == marker)
        };
        ensure!(verified, "missing subgroup result for {mode}");
    }
    Ok(())
}

fn visibility_workload(log: &str, reference: bool) -> Result<()> {
    let source = if reference { "software" } else { "loader" };
    let marker = format!("{source} Vulkan memory model and physical pointers verified");
    ensure!(
        log.lines().any(|s| s == marker),
        "missing {source} pointer-table checks"
    );
    for scope in [false, true] {
        for sync2 in [false, true] {
            let mode = format!("device_scope={scope} sync2={sync2}");
            let verified = if reference {
                let suffix = format!(", {mode} data, atomic return and transfer guards verified");
                log.lines()
                    .any(|s| s.starts_with("software ") && s.ends_with(&suffix))
            } else {
                let signal = format!("loader {mode} release, acquire and transfer verified");
                log.lines().any(|s| s == signal)
            };
            ensure!(verified, "missing Vulkan memory-model check for {mode}");
        }
    }
    Ok(())
}

fn loader_fixtures(mut run: impl FnMut(&str) -> Result<String>) -> Result<String> {
    const DONE: &str = "G31 loader finished ";
    let mut proof = String::new();
    for part in ["compute", "attachments", "draw", "indirect"] {
        let test = format!("device::tests::loader::loader_vk04_{part}");
        let log = run(&test)?;
        let mut done = log.lines().filter_map(|s| s.strip_prefix(DONE));
        ensure!(
            done.next() == Some(test.as_str()) && done.next().is_none(),
            "missing or mismatched loader fixture completion for {test}"
        );
        proof.push_str(&log);
        proof.push('\n');
    }
    Ok(proof)
}

pub fn vk_commands() -> Result<()> {
    ensure!(
        build::native(),
        "Vulkan loader checks require Linux AArch64"
    );
    let proof = loader_fixtures(|test| {
        let start = std::time::Instant::now();
        eprintln!("running {test}");
        let result = fixture(test, false, None);
        eprintln!("{test} elapsed {:.2}s", start.elapsed().as_secs_f64());
        result
    })?;
    clear_workload(&proof, false)?;
    partial_samples(&proof, false)?;
    timestamps(&proof, None)?;
    draw_parameters(&proof, None)?;
    indexed::loader(&proof)?;
    indexed::indirect_loader(&proof)?;
    ensure!(
        proof
            .lines()
            .filter(|s| *s == "loader sync2 image event clear, wait and two copy rows verified")
            .count()
            == 1,
        "missing Sync2 image wait and copy result"
    );
    ensure!(
        proof
            .lines()
            .filter(|s| *s
                == "loader legacy image events host+transfer, clear and two copy rows verified")
            .count()
            == 1,
        "missing legacy image wait and copy result"
    );
    indirect_dispatch(&proof)?;
    robust_buffers(&proof, None)?;
    workgroup(&proof, None)?;
    atomic_workload(&proof, None)?;
    robust_vertices(&proof, false)?;
    imageless(&proof, false)?;
    arithmetic_workload(&proof, false)?;
    ballot_workload(&proof, false, 4)?;
    subgroup_workload(&proof, false, 4)?;
    visibility_workload(&proof, false)?;
    promoted_workload(&proof, "loader")?;
    for mode in UNIFORM_MODES {
        for gaps in [false, true] {
            let marker = format!(
                "loader {mode} explicit_gaps={gaps}, descriptor offsets and both submissions verified"
            );
            ensure!(
                proof.lines().any(|line| line == marker),
                "missing loader trace for {mode} gaps={gaps}"
            );
        }
    }
    let cache = fixture(
        "device::cache::implicit::tests::cross_process_warmup",
        false,
        None,
    )?;
    ensure!(cache.contains("cross-process cache, application isolation, revision, corruption and memory fallback verified"),"missing pipeline cache recovery checks");
    for signal in [
        "loader address closure verified for 2 direct, 3 publish and 4 indirect allocations",
        "loader indirect dispatch, disjoint suballocations and surviving alias verified",
        "loader dynamic=false, sampled views, transfers and blits verified for 54 formats",
        "loader dynamic=true, sampled views, transfers and blits verified for 54 formats",
        "loader dynamic=false, sampled update after recording verified",
        "loader dynamic=true, sampled update after recording verified",
        "loader dynamic=false, 4x draw and resolve callbacks verified",
        "loader dynamic=true, 4x draw and resolve callbacks verified",
        "loader command=vkCmdResolveImage, 4x region callbacks verified",
        "loader command=vkCmdResolveImage2, 4x region callbacks verified",
    ] {
        ensure!(
            proof.contains(signal),
            "incomplete loader trace, missing {signal}"
        );
    }
    Ok(())
}

fn loaders() -> Result<()> {
    package::sdk::probe()?;
    package::probe_egl()?;
    probe_glx()?;
    vk_commands()?;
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
pub fn assess(command: &str, options: &[String]) -> Result<Value> {
    ensure!(
        matches!(command, "accept" | "bench" | "test"),
        "unexpected action"
    );
    let mut steps = Vec::new();
    let profile = preflight::inspect("all")?;
    let runs = Path::new("runs");
    let selected = verdict::dispatch::Mode::parse(options)?;
    let _coordinator = verdict::dispatch::lock(runs)?;
    let session = verdict::dispatch::Session::begin(command, selected, runs, &_coordinator)?;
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
    let pinned = if built {
        let bytes = fs::read(manifest).context("reading staged manifest")?;
        let doc: Value = serde_json::from_slice(&bytes)?;
        (doc["source_sha256"] == package::source_id()?).then(|| build::digest(&bytes))
    } else {
        None
    };
    let current = pinned.is_some();
    let mut incomplete = !current;
    if current && command != "bench" {
        if build::native() {
            failed |= !step(&mut steps, "system loaders", loaders);
            if std::env::var_os("G31_TEST_GLES_REFERENCE").as_deref()
                == Some(std::ffi::OsStr::new("1"))
            {
                failed |= !step(
                    &mut steps,
                    "GL and GLES CPU reference",
                    package::gles_reference,
                );
            }
            failed |= !step(&mut steps, "Vulkan swapchain and X11 events", wsi);
            if std::env::var_os("G31_TEST_WAYLAND_WIRE").as_deref()
                == Some(std::ffi::OsStr::new("1"))
            {
                failed |= !step(&mut steps, "Wayland dma-buf protocol", wayland_wire);
            }
            if std::env::var_os("G31_REFERENCE_LVP").is_some() {
                failed |= !step(&mut steps, "Vulkan CPU reference", reference);
            }
        } else {
            incomplete = true;
            steps.push(json!({"name":"system loaders","status":"incomplete","reason":"requires Linux AArch64"}));
        }
    }
    // On a failed rebuild never score an earlier package left under dist/.
    let mut submitted = false;
    let mut dispatch = Value::Null;
    let mut simulation = false;
    let mut issue = None;
    if let (Some(session), Some(pin)) = (session, pinned.as_deref()) {
        match session.execute(manifest, pin) {
            Ok(report) => {
                submitted = report.submitted;
                simulation = report.simulation;
                failed |= report.failed;
                if !report.errors.is_empty() && !submitted {
                    issue = Some("no new campaign was completed");
                }
                incomplete |= simulation || !report.errors.is_empty();
                dispatch = serde_json::to_value(report)?;
            }
            Err(e) => {
                incomplete = true;
                issue = Some("could not complete current dispatch");
                dispatch = json!({"error":format!("{e:#}")});
            }
        }
    }
    let evidence = if let Some(reason) = issue {
        json!({"status":"incomplete","passed":0,"reason":reason})
    } else if simulation {
        json!({"status":"incomplete","passed":0,"reason":"simulation produces no device evidence"})
    } else if current {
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
        "preflight":profile,"qualification":evidence,"submitted":submitted,"dispatch":dispatch,"published":false}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_sampler_trace_is_complete_and_backend_specific() {
        for (software, prefix, proof) in [
            (
                true,
                "software reference llvmpipe (LLVM 19.1.7, 128 bits), ",
                "pixels and guards",
            ),
            (false, "loader ", "gathers and callbacks"),
        ] {
            let mut log = String::new();
            for mode in [false, true] {
                for f in ["RGBA8", "BGRA8"] {
                    log.push_str(&format!("{prefix}partial indexed sampler dynamic={mode}, format={f}, A/B/A {proof} verified\n"));
                }
            }
            partial_samples(&log, software).unwrap();
            assert!(partial_samples(&log, !software).is_err());
            for invalid in [
                log.replacen("RGBA8", "BGRA8", 1),
                log.replacen("true", "false", 1),
                log.replacen("A/B/A", "A/B", 1),
                log.replacen('\n', " ", 1),
                format!("{log}{log}"),
            ] {
                assert!(partial_samples(&invalid, software).is_err());
            }
            if software {
                assert!(partial_samples(&log.replacen("128 bits", "256 bits", 1), true).is_err());
            }
        }
    }

    #[test]
    fn loader_parts_are_required_once_and_errors_stop_the_run() {
        let parts = ["compute", "attachments", "draw", "indirect"];
        let mut asked = Vec::new();
        let complete = |test: &str| format!("proof {test}\nG31 loader finished {test}\n");
        let log = loader_fixtures(|test| {
            asked.push(test.to_owned());
            Ok(complete(test))
        })
        .unwrap();
        let expected = parts.map(|name| format!("device::tests::loader::loader_vk04_{name}"));
        assert_eq!(asked, expected);
        assert_eq!(
            log.lines()
                .filter(|line| line.starts_with("proof "))
                .collect::<Vec<_>>(),
            expected.each_ref().map(|test| format!("proof {test}"))
        );
        for missing in &expected {
            for bad in [
                String::new(),
                complete(missing).repeat(2),
                complete("device::tests::loader::loader_vk04_submit"),
            ] {
                let result = loader_fixtures(|test| {
                    Ok(if test == missing {
                        bad.clone()
                    } else {
                        complete(test)
                    })
                });
                assert!(result.is_err());
            }
            let mut last = String::new();
            let result = loader_fixtures(|test| {
                last = test.to_owned();
                ensure!(test != missing, "timeout exit code 124");
                Ok(complete(test))
            });
            assert!(result.is_err());
            assert_eq!(&last, missing);
        }
    }
    #[test]
    fn clear_evidence_requires_each_pass_format_and_backend_once() {
        for (software, prefix, evidence) in [
            (
                true,
                "software reference llvmpipe (LLVM 19.1.7, 128 bits), ",
                "replay and guards",
            ),
            (false, "loader ", "A/B/A callbacks"),
        ] {
            let mut log = String::new();
            for dynamic in [false, true] {
                for fmt in ["RGBA8", "BGRA8"] {
                    log.push_str(&format!("{prefix}vkCmdClearAttachments dynamic={dynamic}, format={fmt}, 1x and 4x {evidence} verified\n"));
                    log.push_str(&format!("{prefix}partial renderArea dynamic={dynamic}, format={fmt}, 1x and 4x {evidence} verified\n"));
                }
            }
            clear_workload(&log, software).unwrap();
            assert!(clear_workload(&log, !software).is_err());
            for bad in [
                log.replacen("partial renderArea", "missing", 1),
                log.replacen("BGRA8", "RGBA8", 1),
                log.replacen("1x and 4x", "4x", 1),
                log.replacen('\n', " ", 1),
                log.replacen(prefix, "unverified ", 1),
                log.repeat(2),
            ] {
                assert!(clear_workload(&bad, software).is_err());
            }
            if software {
                assert!(clear_workload(&log.replacen("128 bits", "256 bits", 1), true).is_err());
            }
        }
    }
    #[test]
    fn direct_and_indirect_evidence_cannot_cross_devices_or_hide_an_early_cpu_read() {
        let mut loader = String::from(
            "loader direct parameters disabled, 8 modules rejected\nloader direct parameters robust tail, staged vertices and identity verified\n",
        );
        let mut cpu = String::from(
            "software llvmpipe (LLVM 20, 128 bits), direct parameters robust tail, two instances and guards verified\n",
        );
        for promoted in [true, false] {
            for dynamic in [true, false] {
                for format in [44, 37] {
                    let tag = format!(
                        "direct parameters promoted={promoted} dynamic={dynamic} format={format} modules=8 submissions=24"
                    );
                    loader.push_str(&format!(
                        "loader {tag} batches=192 split and resources verified\n"
                    ));
                    cpu.push_str(&format!("software llvmpipe (LLVM 20, 128 bits), {tag} pixels=3072 A/B/A base values and guards verified\n"));
                }
            }
        }
        for (s, bits) in [(&loader, None), (&cpu, Some("128"))] {
            draw_parameters(s, bits).unwrap();
            for field in [
                "format=37",
                "modules=8",
                "submissions=24",
                "robust tail",
                "promoted=true",
                "dynamic=false",
            ] {
                assert!(draw_parameters(&s.replacen(field, "absent", 1), bits).is_err());
            }
            assert!(draw_parameters(&s.repeat(2), bits).is_err());
            assert!(draw_parameters(s, Some("256")).is_err());
        }
        let indirect = concat!(
            "loader indirect ABI, 12-byte arguments, guarded replay, zero-work fences and rejected grids verified\n",
            "loader subgroup indirect replay 3 -> 4 rejected the short range at fence completion\n",
            "loader indirect slots=[12, 6, 194, 6, 12, 6] fences=236 zero=90 failed=7 address=1 early_cpu_reads=0\n",
        );
        indirect_dispatch(indirect).unwrap();
        assert!(indirect_dispatch(&indirect.repeat(2)).is_err());
        for field in [
            "zero=90",
            "failed=7",
            "address=1",
            "early_cpu_reads=0",
            "12-byte",
            "fence completion",
        ] {
            assert!(indirect_dispatch(&indirect.replace(field, "")).is_err());
        }
    }

    #[test]
    fn timestamp_evidence_needs_consistent_width_both_resets_and_render_scopes() {
        let mut loader = String::new();
        for (mode, dispatches, waits) in [
            ("standalone", 8, 4),
            ("promoted", 8, 4),
            ("queue-only", 5, 1),
        ] {
            loader.push_str(&format!("loader timestamp mode={mode} bits=36 dispatches={dispatches} early_waits={waits} reset, replay and copies verified\n"));
        }
        for dynamic in [false, true] {
            loader.push_str(&format!(
                "loader timestamp dynamic={dynamic}, HOST, clear and draw order captured\n"
            ));
        }
        let software = loader
            .replace("loader", "software llvmpipe (LLVM 20.1.2, 128 bits),")
            .replace("bits=36", "bits=64")
            .replace("order captured", "pixels verified");
        for (log, vector) in [(&loader, None), (&software, Some("128"))] {
            timestamps(log, vector).unwrap();
            for bad in [
                "standalone",
                "promoted",
                "queue-only",
                "early_waits=4",
                "dispatches=5",
                "dynamic=false",
                "dynamic=true",
                "copies verified",
            ] {
                assert!(timestamps(&log.replace(bad, "missing"), vector).is_err());
            }
            assert!(timestamps(&log.replacen("bits=", "bits=9", 1), vector).is_err());
            assert!(timestamps(&log.repeat(2), vector).is_err());
            assert!(timestamps(log, Some("256")).is_err());
        }
        assert!(timestamps(&software, None).is_err());
        assert!(timestamps(&loader.replace("bits=36", "bits=64"), None).is_err());
        assert!(timestamps(&software.replacen("bits=64", "bits=43", 1), Some("128")).is_err());
        assert!(timestamps(&software.replace("bits=64", "bits=0"), Some("128")).is_err());
    }

    #[test]
    fn workgroup_requires_replay_partial_descriptors_and_the_expected_backend() {
        let mut loader = String::new();
        let mut software = String::new();
        for (robust, count) in [(false, 1170), (true, 1752)] {
            let tag = format!("workgroup robust={robust}, zero and peer");
            loader.push_str(&format!(
                "loader {tag} dispatches captured, dispatches={count}\n"
            ));
            software.push_str(&format!("software llvmpipe (LLVM 20, 128 bits), {tag} checks passed, dispatches={count} alternatives=0\n"));
        }
        let width = Some("128");
        assert!(workgroup(&software, width).is_err());
        let optional =
            "workgroup robustness2 alignment=4, 582 short writes and payload guards verified";
        software.push_str(optional);
        workgroup(&software, width).unwrap();
        workgroup(&loader, None).unwrap();
        workgroup(
            &software.replace(
                optional,
                "workgroup robustness2 skipped, CPU lacks VK_EXT_robustness2 buffer access",
            ),
            width,
        )
        .unwrap();
        workgroup(
            &software.replace("1752 alternatives=0", "1752 alternatives=582"),
            width,
        )
        .unwrap();
        assert!(workgroup(&software, Some("256")).is_err());
        assert!(workgroup(&software, None).is_err());
        assert!(workgroup(&loader, width).is_err());
        assert!(
            workgroup(
                &software.replace("1170 alternatives=0", "1170 alternatives=1"),
                width
            )
            .is_err()
        );
        assert!(
            workgroup(
                &software.replace("1752 alternatives=0", "1752 alternatives=583"),
                width
            )
            .is_err()
        );
        for (log, width) in [(&software, width), (&loader, None)] {
            assert!(workgroup(&log.replace("1752", "1751"), width).is_err());
            assert!(workgroup(&log.replace("false", "true"), width).is_err());
        }
    }

    #[test]
    fn imageless_requires_both_sample_counts_and_independent_pixels() {
        let loader = "loader imageless samples=1, A/B/A targets captured\nloader imageless samples=4, A/B/A targets captured";
        let cpu = "software reference llvmpipe, imageless samples=1, A/B/A pixels verified\nsoftware reference llvmpipe, imageless samples=4, A/B/A pixels verified";
        for (log, software) in [(loader, false), (cpu, true)] {
            imageless(log, software).unwrap();
            assert!(imageless(log, !software).is_err());
            for broken in [
                log.replace("samples=4", "samples=1"),
                log.replace("samples=1", "samples=4"),
                log.replace("A/B/A", "A/B/B"),
                log.replace("software reference", "hardware")
                    .replace("loader", "hardware"),
            ] {
                assert!(imageless(&broken, software).is_err());
            }
        }
    }

    #[test]
    fn robust_probes_need_replay_both_vertex_modes_and_the_expected_driver() {
        let mut loader = String::new();
        let mut software = String::new();
        for (dynamic, late) in [(false, 6), (true, 0)] {
            let common = format!("dynamic={dynamic} storage=343 uniform=16 indirect=6 late={late}");
            loader += &format!(
                "loader robust {common} ranges, zero fill and replay verified\nloader dynamic={dynamic}, robust vertex transfer and draw captured\n"
            );
            software += &format!(
                "software llvmpipe, robust width=4 {common} storage_alternatives=0 uniform_alternatives=6 binding guards verified\nsoftware reference llvmpipe, dynamic={dynamic}, robust vertices and clear verified\n"
            );
        }
        robust_buffers(&loader, None).unwrap();
        robust_buffers(&software, Some(4)).unwrap();
        robust_buffers(&software.replace("late=6", "late=0"), Some(4)).unwrap();
        robust_vertices(&software, true).unwrap();
        robust_vertices(&loader, false).unwrap();
        assert!(robust_buffers(&loader.replace("late=6", "late=0"), None).is_err());
        assert!(robust_buffers(&software, Some(8)).is_err());
        assert!(robust_buffers(&software.replace("indirect=6", "indirect=5"), Some(4)).is_err());
        assert!(
            robust_buffers(
                &software.replace("storage_alternatives=0", "storage_alternatives=?"),
                Some(4)
            )
            .is_err()
        );
        for (log, is_software) in [(&loader, false), (&software, true)] {
            assert!(robust_vertices(log, !is_software).is_err());
            assert!(
                robust_vertices(&log.replace("dynamic=true", "dynamic=false"), is_software)
                    .is_err()
            );
            assert!(robust_buffers(log, if is_software { None } else { Some(4) }).is_err());
        }
    }
    #[test]
    fn arithmetic_evidence_needs_every_input_grid_and_its_own_backend() {
        for reference in [false, true] {
            let mut lines = Vec::new();
            for input in ["Buffer", "Dynamic"] {
                let mode = format!("i32 input={input} specs=-7/3/-1 replay=A/B/A dispatches=9");
                lines.push(if reference {
                    format!("software llvmpipe (LLVM, 128 bits), {mode} values and guards verified")
                } else {
                    format!("loader {mode} uniform values and ranges verified")
                });
            }
            for (profile, n) in [("Extended", 138), ("Standard", 216)] {
                for input in ["Buffer", "Inline", "Dynamic"] {
                    let mode = format!("layout={profile} input={input} dispatches={n}");
                    lines.push(if reference {
                        format!(
                            "software llvmpipe (LLVM, 128 bits), {mode} values and guards verified"
                        )
                    } else {
                        format!("loader {mode} uniform values and ranges verified")
                    });
                }
            }
            for (shape, n) in [
                ("Packed", 128),
                ("Byte", 192),
                ("Half", 192),
                ("Word", 192),
                ("Specialized", 4096),
            ] {
                let mode = format!("dot={shape} dispatches={n}");
                lines.push(if reference {
                    format!("software llvmpipe (LLVM, 128 bits), {mode} integer results and guards verified")
                } else {
                    format!("loader {mode} shapes, parameters and ranges verified")
                });
            }
            if !reference {
                lines.push(
                    "loader layout and dot features, 30 scalar acceleration flags verified".into(),
                );
            }
            let log = lines.join("\n");
            arithmetic_workload(&log, reference).unwrap();
            assert!(arithmetic_workload(&log, !reference).is_err());
            if reference {
                assert!(
                    arithmetic_workload(
                        &log.replace("software llvmpipe (", "software unknown ("),
                        true
                    )
                    .is_err()
                );
            }
            if reference {
                for changed in ["LLVM 21, 256 bits), extra", "", "LLVM 21"] {
                    assert!(arithmetic_workload(&log.replacen("LLVM", changed, 1), true).is_err());
                }
                assert!(
                    arithmetic_workload(&log.replacen(&lines[0], &lines[0].repeat(2), 1), true)
                        .is_err()
                );
            }
            assert!(arithmetic_workload(&log.replace("-7/3/-1", "7/3/1"), reference).is_err());
            assert!(
                arithmetic_workload(&log.replace("replay=A/B/A", "replay=A/A/A"), reference)
                    .is_err()
            );
            assert!(arithmetic_workload(&format!("{log}\n{}", lines[0]), reference).is_err());
            for line in lines {
                assert!(arithmetic_workload(&log.replace(&line, ""), reference).is_err());
            }
            assert!(arithmetic_workload(&log.replace("4096", "4095"), reference).is_err());
        }
    }

    #[test]
    fn ballot_evidence_distinguishes_modes_widths_and_backends() {
        for (reference, width, counts) in [
            (false, 4, [78, 286, 24]),
            (true, 4, [78, 286, 24]),
            (true, 8, [78, 2486, 48]),
        ] {
            let lines = ["Fixed", "Dynamic", "Packed"]
                .into_iter()
                .zip(counts)
                .map(|(name, n)| {
                    let row = format!("width={width} ballot={name} dispatches={n}");
                    if reference {
                        format!("software llvmpipe, {row} broadcast values and guards verified")
                    } else {
                        format!("loader {row} features, push words and ranges verified")
                    }
                })
                .collect::<Vec<_>>();
            let log = lines.join("\n");
            ballot_workload(&log, reference, width).unwrap();
            assert!(ballot_workload(&log, !reference, width).is_err());
            assert!(ballot_workload(&log, reference, 12 - width).is_err());
            for marker in lines {
                assert!(ballot_workload(&log.replace(&marker, ""), reference, width).is_err());
            }
            assert!(
                ballot_workload(
                    &log.replace("dispatches=78", "dispatches=77"),
                    reference,
                    width
                )
                .is_err()
            );
        }
    }

    #[test]
    fn subgroup_evidence_requires_the_observed_width_and_all_independent_modes() {
        for (width, counts) in [(4, [74, 97, 222, 297]), (8, [74, 88, 222, 270])] {
            let lines=counts.into_iter().enumerate().map(|(index,count)|format!(
                "software llvmpipe, width={width} cases={count} control={} full={} subgroup IDs, lanes, elections and guards verified",
                index>=2,index%2==1
            )).collect::<Vec<_>>();
            let log = lines.join("\n");
            subgroup_workload(&log, true, width).unwrap();
            assert!(subgroup_workload(&log, true, 12 - width).is_err());
            assert!(subgroup_workload(&log, false, width).is_err());
            for line in lines {
                assert!(subgroup_workload(&log.replace(&line, ""), true, width).is_err());
            }
            assert!(subgroup_workload(&log.replace("cases=74", "cases=73"), true, width).is_err());
        }
    }

    #[test]
    fn each_memory_model_mode_and_physical_pointer_probe_must_finish() {
        for reference in [true, false] {
            let source = if reference { "software" } else { "loader" };
            let mut lines = vec![format!(
                "{source} Vulkan memory model and physical pointers verified"
            )];
            for scope in [false, true] {
                for sync2 in [false, true] {
                    let mode = format!("device_scope={scope} sync2={sync2}");
                    lines.push(if reference {
                        format!("software llvmpipe, {mode} data, atomic return and transfer guards verified")
                    } else {
                        format!("loader {mode} release, acquire and transfer verified")
                    });
                }
            }
            let proof = lines.join("\n");
            visibility_workload(&proof, reference).unwrap();
            assert!(visibility_workload(&proof, !reference).is_err());
            for line in &lines {
                let partial = proof.replace(line, "incomplete");
                assert!(visibility_workload(&partial, reference).is_err());
            }
        }
    }

    #[test]
    fn failure_dominates_missing_evidence() {
        assert_eq!(outcome(true, true), (1, "fail"));
        assert_eq!(outcome(false, true), (2, "incomplete"));
        assert_eq!(outcome(false, false), (0, "pass"));
    }
}
