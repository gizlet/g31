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

const SHARED: &str = "primaries=2 executions=6 pixels=768 GPU dispatch and draw records, device event and timeline verified";

pub(super) fn shared_reference(log: &str, bits: &str) -> Result<()> {
    collect_reference(
        log,
        bits,
        " shared secondary ",
        SHARED,
        BTreeSet::from(["counted=false".to_owned(), "counted=true".to_owned()]),
    )
}

fn loader_cases() -> BTreeSet<String> {
    let mut required = BTreeSet::from([
        "loader indirect draw feature gates, zero ranges and empty command clear verified"
            .to_owned(),
    ]);
    for counted in [false, true] {
        required.insert(format!("loader shared secondary counted={counted} executions=6 copies=6 fills=12 dispatches=12 slices=48 argument replay verified"));
        required.insert(format!(
            "G31 shared secondary counted={counted} SHA-256 stable across 3 paired submissions"
        ));
    }
    for width in [0, 2, 4] {
        required.insert(format!("loader indirect count width={width} records=12 slices=96 separate and shared counter replay verified"));
        for samples in [1, 4] {
            let indexed = width != 0;
            required.insert(format!("loader indirect draw indexed={indexed} width={width} samples={samples} records=12 slices=96 zero and replay verified"));
        }
    }
    required
}

pub(super) fn indirect_loader(log: &str) -> Result<()> {
    let mut required = loader_cases();
    for line in log.lines().filter(|line| {
        line.starts_with("loader indirect draw ")
            || line.starts_with("loader indirect count ")
            || line.starts_with("loader shared secondary ")
            || line.starts_with("G31 shared secondary ")
    }) {
        ensure!(
            required.remove(line),
            "unexpected indirect draw check {line}"
        );
    }
    ensure!(
        required.is_empty(),
        "missing indirect draw checks {required:?}"
    );
    Ok(())
}

#[test]
fn indirect_loader_requires_all_index_forms_and_both_shared_slots() {
    let log = loader_cases().into_iter().collect::<Vec<_>>().join("\n");
    assert_eq!(log.lines().count(), 14);
    indirect_loader(&log).unwrap();
    for field in [
        "samples=1",
        "width=4",
        "width=0",
        "width=2",
        "slices=96",
        "copies=6",
        "fills=12",
        "dispatches=12",
        "zero ranges",
        "shared counter",
        "slices=48",
        "SHA-256",
        "counted=true",
    ] {
        assert!(indirect_loader(&log.replacen(field, "", 1)).is_err());
    }
    assert!(indirect_loader(&format!("{log}\n{log}")).is_err());
    let record=[false,true].into_iter().map(|c|format!("software llvmpipe (LLVM, 128 bits), shared secondary counted={c} timestamp_bits=36 {SHARED}\n")).collect::<String>();
    assert!(shared_reference(record.lines().next().unwrap(), "128").is_err());
    shared_reference(&record, "128").unwrap();
    assert!(shared_reference(&record, "256").is_err());
    assert!(shared_reference(&record.repeat(2), "128").is_err());
    for field in [
        "pixels=768",
        "primaries=2",
        "timestamp_bits=36",
        "device event",
    ] {
        assert!(shared_reference(&record.replace(field, ""), "128").is_err());
    }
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
