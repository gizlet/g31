//! Host microbenchmarks measure CPU work only. They never write board evidence.
mod blocks;
mod commands;
mod feedback;
mod geometry;
mod polygon;
mod tessellation;
use crate::build::file_hash;
use anyhow::{Context, Result, ensure};
use g31_bifrost::{
    blend::Advanced,
    isa::{PREFETCH_PADDING, blend},
    raster::{BlendMode, ColorState, TargetFormat},
};
use g31_execution::Buffers;
use serde_json::{Value, json};
use std::{
    fs,
    hint::black_box,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

fn quantile(x: &[f64], p: usize) -> Result<f64> {
    ensure!(
        !x.is_empty() && (1..=100).contains(&p) && x.iter().all(|n| n.is_finite()),
        "invalid quantile input"
    );
    let mut copy = x.to_vec();
    copy.sort_unstable_by(f64::total_cmp);
    Ok(copy[(copy.len() * p).div_ceil(100) - 1])
}
fn median(x: &[f64]) -> Result<f64> {
    let lo = quantile(x, 50)?;
    if x.len() % 2 == 1 {
        return Ok(lo);
    }
    let mut copy = x.to_vec();
    let (_, hi, _) = copy.select_nth_unstable_by(x.len() / 2, f64::total_cmp);
    Ok(lo * 0.5 + *hi * 0.5)
}
fn compare(aa: &[[f64; 2]], ab: &[[f64; 2]], throughput: bool) -> Result<Value> {
    ensure!(
        aa.len() >= 7 && ab.len() >= 7,
        "need seven A/A and A/B pairs"
    );
    ensure!(
        aa.iter()
            .chain(ab)
            .flatten()
            .all(|v| *v > 0. && v.is_finite()),
        "non-positive or missing measurement"
    );
    let reference = aa.iter().flatten().copied().collect::<Vec<_>>();
    let mid = median(&reference)?;
    let noise = median(
        &reference
            .iter()
            .map(|v| (v - mid).abs())
            .collect::<Vec<_>>(),
    )? / mid;
    let limit = (3. * noise).max(0.05);
    let ratios = ab
        .iter()
        .map(|[a, b]| if throughput { (a - b) / a } else { (b - a) / a })
        .collect::<Vec<_>>();
    let delta = median(&ratios)?;
    let count = ratios.iter().filter(|v| **v * delta > 0.).count();
    let strong = delta.abs() > limit && count * 6 >= ab.len() * 5;
    Ok(
        json!({"aa":aa,"ab":ab,"relative_mad":noise,"threshold":limit,"median_degradation":delta,
        "same_direction":count,"strong_signal":strong,"needs_review":delta.abs()>limit,
        "ratios":ratios,"screen_only":true}),
    )
}
fn run_upload(size: usize, pinned: bool, partial: bool) -> Result<(f64, Value)> {
    // Identical final bytes for A (whole store update) and B (only dirty range).
    let offset = size / 4;
    let length = size / 2;
    let mut pool = Buffers::new(size * 2);
    let before = vec![0x31; size];
    let mut after = before.clone();
    after[offset..offset + length].fill(0xcf);
    let object = pool.create(1, &before, false)?;
    let repetitions = (2_097_152 / size).clamp(4, 2048);
    let mut elapsed = 0;
    for i in 0..repetitions {
        let (old, new) = if i % 2 == 0 {
            (&before, &after)
        } else {
            (&after, &before)
        };
        let retained = pinned.then(|| object.snapshot());
        let (dst, src) = if partial {
            (offset, &new[offset..offset + length])
        } else {
            (0, &new[..])
        };
        let start = Instant::now();
        black_box(pool.update(1, dst, black_box(src))?);
        elapsed += start.elapsed().as_nanos();
        let fresh = object.snapshot();
        ensure!(fresh.bytes() == new, "new bytes differ");
        if let Some(stale) = retained {
            ensure!(
                stale.bytes() == old && !stale.same_storage(&fresh),
                "in-flight bytes overwritten"
            );
        }
    }
    let stats = pool.stats();
    let time = elapsed as f64 / repetitions as f64;
    ensure!(time > 0., "insufficient host clock resolution");
    let submitted = if partial { length } else { size } * repetitions;
    Ok((
        time,
        json!({"iterations":repetitions,"bytes":submitted,"peak":stats.peak,"live":stats.live,
        "renamed":stats.renamed,"preserved_bytes":stats.preserved_bytes,"blocked":stats.blocked,
        "mib_per_second":submitted as f64*1e9/elapsed as f64/1048576.0}),
    ))
}
fn workload(size: usize, pinned: bool, pairs: usize) -> Result<Value> {
    let mut aa = vec![];
    let mut ab = vec![];
    let mut counters = vec![];
    for index in 0..pairs {
        aa.push([
            run_upload(size, pinned, false)?.0,
            run_upload(size, pinned, false)?.0,
        ]);
        let reverse = index % 2 == 1;
        let mut round = [
            run_upload(size, pinned, reverse)?,
            run_upload(size, pinned, !reverse)?,
        ];
        if reverse {
            round.swap(0, 1)
        }
        ab.push([round[0].0, round[1].0]);
        counters.push(json!({"order":if reverse{"BA"}else{"AB"},"a":round[0].1,"b":round[1].1}));
    }
    Ok(json!({"size":size,"pinned":pinned,"counters":counters,
        "comparison_ns_per_update":compare(&aa,&ab,false)?}))
}
fn distribution(samples: &[f64]) -> Result<Value> {
    let (i, worst) = samples
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .context("missing samples")?;
    Ok(json!({
        "p50":quantile(samples,50)?,"p95":quantile(samples,95)?,"p99":quantile(samples,99)?,
        "worst":worst,"worst_index":i,"raw_ns":samples
    }))
}
fn compile_case() -> Result<Value> {
    let source = include_str!("../../../crates/compiler/tests/shaders/fused-es.comp");
    let mut samples = Vec::new();
    let reference = g31_compiler::glsl::compile_compute(source)
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .kernel;
    for _ in 0..256 {
        let start = Instant::now();
        let compiled = g31_compiler::glsl::compile_compute(black_box(source))
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .kernel;
        samples.push(start.elapsed().as_nanos() as f64);
        ensure!(
            compiled.code() == reference.code(),
            "nondeterministic shader bytes"
        );
    }
    let mut result = distribution(&samples)?;
    result["case"] = json!("es320.fused");
    result["flags"] = json!("fresh compile");
    result["code_sha256"] = json!(crate::build::digest(reference.code()));
    result["bytes"] = json!(reference.code().len());
    result["clauses"] = json!(reference.stats().clauses);
    result["registers"] = json!(reference.stats().peak_registers);
    Ok(result)
}

// Time only the tile program generator. Hashing, equality checks, image
// allocation and the API shader front end are outside each timed sample.
fn advanced_blends(iterations: usize) -> Result<Vec<Value>> {
    let mut cases = Vec::with_capacity(Advanced::ALL.len() * 2);
    let format = TargetFormat::default();
    for equation in Advanced::ALL {
        let color = ColorState {
            blend: BlendMode::Advanced(equation),
            mask: 15,
        };
        for samples in [1, 4] {
            let reference = blend::compile(0, color, format, false, samples == 4)?;
            let mut times = Vec::with_capacity(iterations);
            for _ in 0..iterations {
                let start = Instant::now();
                let bytes =
                    blend::compile(0, black_box(color), format, false, black_box(samples == 4))?;
                times.push(start.elapsed().as_nanos() as f64);
                ensure!(bytes == reference, "unstable {equation:?} blend program");
            }
            cases.push(json!({
                "equation": format!("{equation:?}"), "samples": samples,
                "format":"RGBA8", "mask":color.mask, "bytes":reference.len(),
                "prefetch_bytes":PREFETCH_PADDING, "code_sha256":crate::build::digest(&reference),
                "compile_ns":distribution(&times)?
            }));
        }
    }
    Ok(cases)
}
pub fn host() -> Result<()> {
    let plan: toml::Value = toml::from_str(&fs::read_to_string("profiles/bench.toml")?)?;
    let pairs = plan["minimum_pairs"].as_integer().context("pair count")?;
    ensure!((7..=100).contains(&pairs), "invalid pair count");
    let mut rows = Vec::new();
    for size in [256, 4096, 262144, 4194304] {
        for pinned in [false, true] {
            rows.push(workload(size, pinned, pairs as usize)?)
        }
    }
    let report = json!({"schema":1,"profile":"host","qualification":false,
        "os":std::env::consts::OS,"arch":std::env::consts::ARCH,
        "debug":cfg!(debug_assertions),"source_sha256":crate::package::source_id()?,
        "plan":file_hash("profiles/bench.toml")?,"uploads":rows,"compiler":compile_case()?,
        "commands":commands::measure()?,
        "advanced_blends":advanced_blends(128)?,"feedback":feedback::measure(128)?,
        "blocks":blocks::measure(8)?,
        "polygon":polygon::measure(32)?,"geometry":geometry::measure(32)?,"tessellation":tessellation::measure(8)?});
    fs::create_dir_all("runs/host")?;
    let output = format!(
        "runs/host/bench-{}.json",
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    );
    fs::write(&output, serde_json::to_vec_pretty(&report)?)?;
    eprintln!("host only: {output}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_blend_programs_report_both_sample_counts_and_untrimmed_measurements() {
        let cases = advanced_blends(3).unwrap();
        assert_eq!(cases.len(), 30);
        for (pair, mode) in cases.as_chunks::<2>().0.iter().zip(Advanced::ALL) {
            for (case, count) in pair.iter().zip([1, 4]) {
                assert_eq!(case["samples"], count);
                assert_eq!(case["equation"], format!("{mode:?}"));
                let bytes = case["bytes"].as_u64().unwrap() as usize;
                assert!((PREFETCH_PADDING + 16..=blend::MAX_BYTES).contains(&bytes));
                assert_eq!(case["prefetch_bytes"], PREFETCH_PADDING);
                let values = case["compile_ns"]["raw_ns"].as_array().unwrap();
                assert_eq!(values.len(), 3);
                let worst = case["compile_ns"]["worst_index"].as_u64().unwrap() as usize;
                assert_eq!(case["compile_ns"]["worst"], values[worst]);
            }
            assert_ne!(pair[0]["code_sha256"], pair[1]["code_sha256"]);
        }
    }
    #[test]
    fn degradation_is_paired_before_aggregation() {
        let aa = [[10., 10.]; 7];
        let mut ab = [[10., 11.]; 7];
        ab[6] = [1000., 1.];
        assert_eq!(compare(&aa, &ab, false).unwrap()["strong_signal"], true);
        assert_eq!(compare(&aa, &ab, true).unwrap()["median_degradation"], -0.1);
        ab[5] = [10., 9.];
        assert_eq!(compare(&aa, &ab, false).unwrap()["strong_signal"], false);
        assert!(compare(&aa[..6], &ab, false).is_err());
        ab[0][0] = 0.;
        assert!(compare(&aa, &ab, false).is_err());
        assert_eq!(median(&[0., 2., 4., 20.]).unwrap(), 3.);
        assert_eq!(quantile(&[2., 4., 1., 3.], 99).unwrap(), 4.);
    }
    #[test]
    fn both_paths_copy_actual_bytes() {
        for pinned in [true, false] {
            let (_, stats) = run_upload(4096, pinned, true).unwrap();
            assert_eq!(stats["peak"], if pinned { 8192 } else { 4096 });
            assert_eq!(stats["live"], 4096);
        }
    }
}
