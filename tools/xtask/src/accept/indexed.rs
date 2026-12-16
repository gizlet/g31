//! A successful reference process must prove every indexed replay.
use super::*;
use std::collections::BTreeSet;

fn cases() -> BTreeSet<String> {
    let mut cases = BTreeSet::new();
    for promoted in [false, true] {
        for dynamic in [false, true] {
            for format in [37, 44] {
                for index in [16, 32] {
                    for copy in [false, true] {
                        cases.insert(format!("promoted={promoted} dynamic={dynamic} format={format} index={index} copy={copy}"));
                    }
                }
            }
        }
    }
    cases
}

const PROOF: &str =
    "modules=8 submissions=24 pixels=3072 A/B/A signed offsets, timeline and guards verified";
pub(super) fn reference(log: &str, bits: &str) -> Result<()> {
    collect_reference(log, bits, " indexed draw ", PROOF, cases())
}

fn indirect_cases() -> BTreeSet<String> {
    let mut cases = BTreeSet::new();
    for shape in ["Arrays", "U16", "U32"] {
        for count in [false, true] {
            for dynamic in [false, true] {
                for format in [37, 44] {
                    cases.insert(format!(
                        "{shape} count_buffer={count} dynamic={dynamic} format={format}"
                    ));
                }
            }
        }
    }
    cases
}

const INDIRECT_PROOF: &str =
    "modules=8 submissions=24 pixels=3072 producer, DrawIndex, timeline and guards verified";

pub(super) fn indirect_reference(log: &str, bits: &str) -> Result<()> {
    // A machine that can only run fixed-count control draws cannot
    // supply the cross-check against a GPU-produced draw count.
    ensure!(
        !log.contains("indirect count commands skipped"),
        "indirect draw count reference unavailable"
    );
    collect_reference(
        log,
        bits,
        " indirect draw ",
        INDIRECT_PROOF,
        indirect_cases(),
    )
}

fn collect_reference(
    log: &str,
    bits: &str,
    marker: &str,
    proof: &str,
    mut missing: BTreeSet<String>,
) -> Result<()> {
    let mut clock = None;
    for (name, rest) in log.lines().filter_map(|s| s.split_once(marker)) {
        let (case, stats) = rest.split_once(" timestamp_bits=").context("draw clock")?;
        let (width, result) = stats.split_once(' ').context("draw results")?;
        let width = width.parse::<u32>()?;
        ensure!(
            name.starts_with("software llvmpipe (")
                && name.ends_with(&format!(", {bits} bits),"))
                && matches!(width, 0 | 36..=64)
                && *clock.get_or_insert(width) == width
                && result == proof
                && missing.remove(case),
            "unexpected{marker}{rest}"
        );
    }
    ensure!(missing.is_empty(), "missing{marker}cases {missing:?}");
    Ok(())
}

#[test]
fn indirect_reference_requires_live_producers_and_both_count_forms() {
    let log=indirect_cases().into_iter().map(|case|format!("software llvmpipe (LLVM, 256 bits), indirect draw {case} timestamp_bits=64 {INDIRECT_PROOF}\n")).collect::<String>();
    assert_eq!(log.lines().count(), 24);
    indirect_reference(&log, "256").unwrap();
    assert!(indirect_reference(&log, "128").is_err());
    assert!(indirect_reference(&log.repeat(2), "256").is_err());
    assert!(indirect_reference(log.split_once('\n').unwrap().1, "256").is_err());
    assert!(
        indirect_reference(
            &format!(
                "{log}software indirect count commands skipped, drawIndirectCount unavailable"
            ),
            "256"
        )
        .is_err()
    );
    for field in [
        "count_buffer=true",
        "count_buffer=false",
        "producer",
        "DrawIndex",
        "timestamp_bits=64",
        "dynamic=false",
        "U32",
    ] {
        assert!(indirect_reference(&log.replacen(field, "", 1), "256").is_err());
    }
}

const CAPTURE: &str =
    "modules=8 submissions=24 gathers=192 signed offsets, input replay and fences verified";

pub(super) fn loader(log: &str) -> Result<()> {
    let mut missing = cases();
    for rest in log
        .lines()
        .filter_map(|line| line.strip_prefix("loader indexed draw "))
    {
        let (case, result) = rest
            .split_once(" modules=")
            .context("indexed loader capture")?;
        ensure!(
            CAPTURE.strip_prefix("modules=") == Some(result) && missing.remove(case),
            "unexpected indexed capture {rest}"
        );
    }
    ensure!(
        missing.is_empty(),
        "missing indexed loader cases {missing:?}"
    );
    Ok(())
}

#[test]
fn require_all_replays_at_the_loader_boundary() {
    let log = cases()
        .into_iter()
        .map(|case| format!("loader indexed draw {case} {CAPTURE}\n"))
        .collect::<String>();
    loader(&log).unwrap();
    for change in [
        "gathers=192",
        "signed offsets",
        "promoted=false",
        "format=44",
        "index=32",
        "copy=true",
    ] {
        assert!(loader(&log.replacen(change, "", 1)).is_err());
    }
    assert!(loader(&log.repeat(2)).is_err());
}

#[test]
fn require_both_index_widths_and_sources_in_every_mode() {
    let log = cases().into_iter().map(|case| {
        format!("software llvmpipe (LLVM, 128 bits), indexed draw {case} timestamp_bits=64 {PROOF}\n")
    }).collect::<String>();
    assert_eq!(log.lines().count(), 32);
    reference(&log, "128").unwrap();
    assert!(reference(&log, "256").is_err());
    assert!(reference(&log.repeat(2), "128").is_err());
    assert!(reference(log.split_once('\n').unwrap().1, "128").is_err());
    for key in [
        "timestamp_bits=64",
        "copy=true",
        "index=16",
        "A/B/A",
        "pixels=3072",
    ] {
        assert!(reference(&log.replacen(key, "", 1), "128").is_err());
    }
}
