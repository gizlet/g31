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
    let mut missing = cases();
    let mut clock = None;
    for (name, rest) in log.lines().filter_map(|s| s.split_once(" indexed draw ")) {
        let (case, stats) = rest
            .split_once(" timestamp_bits=")
            .context("indexed draw clock")?;
        let (width, result) = stats.split_once(' ').context("indexed draw results")?;
        let width = width.parse::<u32>()?;
        ensure!(
            name.starts_with("software llvmpipe (")
                && name.ends_with(&format!(", {bits} bits),"))
                && matches!(width, 0 | 36..=64)
                && *clock.get_or_insert(width) == width
                && result == PROOF
                && missing.remove(case),
            "unexpected indexed draw {rest}"
        );
    }
    ensure!(missing.is_empty(), "missing indexed draws {missing:?}");
    Ok(())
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
