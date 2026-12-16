//! Offline, paired experiments. The sampling unit is an independent replay
//! round. Within each selected round we resample contiguous *input windows*
//! in both arms together. Differing frame counts are expected. No part of
//! this command edits a baseline, submits hardware work or issues a release.
//!
//! Use `cargo xtask analyze --input experiment.json`. See tests::synthetic
//! for the JSON schema. A window contains the work counted off the VSync
//! limit and its matching visible reference checkpoint. Its frames are in
//! presentation order. The unwrapped KMS target of each subsequent frame
//! is the previous actual flip plus the configured number of panel periods.
//! Supply the same input timeline in A and B, even if their frame rates differ.

use crate::build;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs, path::Path};

pub(crate) mod qualification;
#[cfg(test)]
mod tests;

#[derive(Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Comparison {
    History,
    Optimization,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    schema: u32,
    comparison: Comparison,
    reference: Arm,
    candidate: Arm,
    plan: Plan,
    experiment: Series,
    confirmation: Series,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Group {
    board: String,
    revision: String,
    kernel_sha256: String,
    common_runtime_sha256: String,
    build_config_sha256: String,
    threads: u32,
    queue_depth: u32,
    scenario_sha256: String,
    tools_sha256: String,
    display_mode: String,
    refresh_ns: u64,
    cache: String,
    workload_sha256: String,
    power_policy: String,
    temperature_band: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Arm {
    group: Group,
    driver_sha256: String,
    image_sha256: String,
    /// Identical for history. Only this declared variable changes for A/B.
    feature: String,
    enabled: bool,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    seed: u64,
    resamples: usize,
    confidence: f64,
    min_rounds: usize,
    min_frames: usize,
    block_windows: usize,
    correlation_windows: usize,
    throughput: bool,
    max_relative_mad: f64,
    relative_tolerance: f64,
    p99_tolerance_ns: u64,
    missed_tolerance: f64,
    target_periods: u32,
    max_missed_ratio: f64,
    max_over_budget_ratio: f64,
    max_stall_periods: u64,
    max_repeats: u64,
    max_inflight: u32,
    max_peak_bytes: u64,
    max_p99_ns: u64,
    max_input_by_phase_ns: Vec<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Series {
    /// Independent A/A runs for the positive, uncapped primary metric.
    aa: Vec<[f64; 2]>,
    rounds: Vec<Pair>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    id: String,
    order: String,
    a: Vec<Window>,
    b: Vec<Window>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Window {
    /// Relative replay positions in nanoseconds on the common input trace.
    start_ns: u64,
    end_ns: u64,
    units: u64,
    uncapped_ns: u64,
    image_sha256: String,
    frames: Vec<Frame>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    work_ns: u64,
    peak_bytes: u64,
    inflight: u32,
    /// Unwrapped KMS counters and a measured input-to-flip pair, in one clock.
    target_sequence: u64,
    flip_sequence: u64,
    frame_id: u64,
    input_ns: u64,
    flip_ns: u64,
    phase: usize,
}

fn hash(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
        && s.bytes().any(|c| c != b'0')
}

fn controls(g: &Group, p: &Plan) -> Result<u64> {
    ensure!(
        g.threads > 0
            && g.queue_depth > 0
            && g.refresh_ns > 0
            && [
                &g.board,
                &g.revision,
                &g.display_mode,
                &g.cache,
                &g.power_policy,
                &g.temperature_band
            ]
            .iter()
            .all(|s| !s.trim().is_empty()),
        "incomplete group key"
    );
    ensure!(
        [
            &g.kernel_sha256,
            &g.common_runtime_sha256,
            &g.build_config_sha256,
            &g.scenario_sha256,
            &g.tools_sha256,
            &g.workload_sha256,
        ]
        .iter()
        .all(|s| hash(s)),
        "invalid group digest"
    );
    ensure!(
        p.min_rounds >= 7
            && p.min_frames >= 100
            && p.correlation_windows > 0
            && p.block_windows >= p.correlation_windows
            && p.block_windows <= usize::MAX / 2,
        "invalid sampling plan"
    );
    ensure!(
        p.confidence > 0.0
            && p.confidence < 1.0
            && p.resamples > 0
            && (p.resamples as f64) * 0.5 - (p.resamples as f64 * 0.5) * p.confidence >= 1.0,
        "insufficient resamples for interval tails"
    );
    ensure!(
        [
            p.relative_tolerance,
            p.missed_tolerance,
            p.max_relative_mad,
            p.max_missed_ratio,
            p.max_over_budget_ratio
        ]
        .iter()
        .all(|v| (0.0..=1.0).contains(v))
            && p.max_peak_bytes > 0
            && p.max_p99_ns > 0
            && p.max_inflight > 0
            && p.max_inflight <= g.queue_depth
            && !p.max_input_by_phase_ns.is_empty()
            && !p.max_input_by_phase_ns.contains(&0),
        "incomplete guard budgets"
    );
    g.refresh_ns
        .checked_mul(u64::from(p.target_periods))
        .filter(|x| *x > 0)
        .ok_or_else(|| anyhow::anyhow!("invalid refresh budget"))
}

impl Input {
    fn validate(&self) -> Result<u64> {
        let a = &self.reference;
        let b = &self.candidate;
        let g = &a.group;
        ensure!(
            self.schema == 1 && g == &b.group,
            "unmatched experimental conditions"
        );
        ensure!(
            [
                &a.driver_sha256,
                &b.driver_sha256,
                &a.image_sha256,
                &b.image_sha256
            ]
            .iter()
            .all(|s| hash(s)),
            "invalid input identity"
        );
        ensure!(a.feature == b.feature, "different intervention");
        match self.comparison {
            Comparison::History => ensure!(
                a.driver_sha256 != b.driver_sha256 && a.enabled == b.enabled,
                "history must identify another build with matching switches"
            ),
            Comparison::Optimization => ensure!(
                !a.feature.trim().is_empty()
                    && !a.enabled
                    && b.enabled
                    && a.driver_sha256 == b.driver_sha256
                    && a.image_sha256 == b.image_sha256,
                "optimization requires one image, feature off then on"
            ),
        }
        let p = &self.plan;
        let budget = controls(g, p)?;
        let mut ids = BTreeSet::new();
        let mut timeline = None;
        for series in [&self.experiment, &self.confirmation] {
            ensure!(
                series.aa.len() >= p.min_rounds
                    && series.rounds.len() >= p.min_rounds
                    && series
                        .aa
                        .iter()
                        .flatten()
                        .all(|x| x.is_finite() && *x > 0.0),
                "missing positive A/A or independent A/B rounds"
            );
            ensure!(
                p.resamples
                    .checked_mul(series.rounds.len())
                    .and_then(|draws| draws.checked_mul(series.rounds[0].a.len()))
                    .is_some(),
                "bootstrap work count overflow"
            );
            for (i, pair) in series.rounds.iter().enumerate() {
                ensure!(
                    !pair.id.is_empty() && pair.id.trim() == pair.id && ids.insert(&pair.id),
                    "reused round identity"
                );
                ensure!(
                    matches!(pair.order.as_str(), "AB" | "BA")
                        && (i == 0 || pair.order != series.rounds[i - 1].order),
                    "interleave AB and BA"
                );
                ensure!(
                    pair.a.len() == pair.b.len() && pair.a.len() >= 2 * p.block_windows,
                    "not enough aligned windows"
                );
                let expected = timeline.get_or_insert(&pair.a);
                ensure!(
                    expected.len() == pair.a.len(),
                    "different replay window count"
                );
                let mut prev = None;
                for ((a, b), locked) in pair.a.iter().zip(&pair.b).zip(expected.iter()) {
                    ensure!(
                        (locked.start_ns, locked.end_ns, locked.units)
                            == (a.start_ns, a.end_ns, a.units),
                        "replay timeline or work differs between rounds"
                    );
                    ensure!(
                        a.start_ns == b.start_ns
                            && a.end_ns == b.end_ns
                            && a.end_ns > a.start_ns
                            && prev.is_none_or(|end| end == a.start_ns),
                        "noncontiguous or unmatched input time"
                    );
                    ensure!(
                        a.units > 0
                            && a.units == b.units
                            && a.uncapped_ns > 0
                            && b.uncapped_ns > 0
                            && hash(&a.image_sha256)
                            && hash(&b.image_sha256),
                        "mismatched work or missing readback"
                    );
                    prev = Some(a.end_ns);
                }
            }
        }
        Ok(budget)
    }
}

// SplitMix64, fixed across hosts. Rejection avoids reducing a partial bin.
struct Random(u64);
impl Random {
    fn index(&mut self, n: usize) -> usize {
        let n = n as u64;
        let threshold = n.wrapping_neg() % n;
        loop {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            if z >= threshold {
                return (z % n) as usize;
            }
        }
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    let i = v.len() / 2;
    v[(v.len() - 1) / 2].midpoint(v[i])
}
fn p99(values: &mut [u64]) -> u64 {
    let rank = values.len() - values.len() / 100;
    *values.select_nth_unstable(rank - 1).1
}

fn draw_blocks(n: usize, length: usize, rng: &mut Random, mut visit: impl FnMut(usize)) {
    let length = length.min(n);
    let mut left = n;
    while left != 0 {
        let start = rng.index(n - length + 1);
        let take = length.min(left);
        (start..start + take).for_each(&mut visit);
        left -= take;
    }
}

#[cfg(test)]
fn blocks(n: usize, length: usize, rng: &mut Random) -> Vec<usize> {
    let mut positions = Vec::with_capacity(n);
    draw_blocks(n, length, rng, |i| positions.push(i));
    positions
}

// Each selection has the same multiplicities in A and B, including for
// windows with different numbers of frames. The (N - floor(N / 100))th
// smallest duration is the (1 + floor(N / 100))th largest. Sort once
// per original arm and walk the weighted tail instead of allocating a
// new expanded frame stream on every bootstrap draw.
struct Timings {
    windows: Vec<(u64, usize, u64)>,
    longest_first: Vec<(u64, usize)>,
}

impl Timings {
    fn new(windows: &[Window], plan: &Plan) -> Self {
        let mut longest_first = Vec::new();
        let windows = windows
            .iter()
            .enumerate()
            .map(|(i, window)| {
                longest_first.extend(window.frames.iter().map(|f| (f.work_ns, i)));
                let missed = window.frames.iter().map(|f| f.missed(plan)).sum();
                (window.uncapped_ns, window.frames.len(), missed)
            })
            .collect();
        longest_first.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        Self {
            windows,
            longest_first,
        }
    }

    fn measure(&self, weights: &[usize]) -> (u128, u64, u128, u128) {
        let (mut ns, mut count, mut misses) = (0u128, 0u128, 0u128);
        for (&(time, len, missed), &weight) in self.windows.iter().zip(weights) {
            let w = weight as u128;
            ns += u128::from(time) * w;
            count += len as u128 * w;
            misses += u128::from(missed) * w;
        }
        let mut skip = count / 100;
        for &(duration, index) in &self.longest_first {
            let w = weights[index] as u128;
            if skip < w {
                return (ns, duration, misses, count);
            }
            skip -= w;
        }
        unreachable!("every sampled window has frames")
    }
}

#[derive(Clone, Copy)]
struct Difference {
    primary: f64,
    // Doubled to preserve the midpoint of two integer nanosecond deltas.
    tail: i128,
    missed: f64,
}

struct Round {
    a: Timings,
    b: Timings,
}

impl Round {
    fn delta(&self, weights: &[usize], throughput: bool) -> Result<Difference> {
        let (a, ta, ma, na) = self.a.measure(weights);
        let (b, tb, mb, nb) = self.b.measure(weights);
        // The paired work-unit totals cancel. For throughput degradation
        // (rate_A - rate_B) / rate_A the denominator is B's elapsed time.
        let relative = |x: u128, y: u128, den: f64| {
            let value = x.abs_diff(y) as f64 / den;
            if x < y { -value } else { value }
        };
        // Cross multiply before subtracting so two very high miss ratios
        // do not spuriously become equal when rounded separately.
        let ratio = |m: u128, n: u128| {
            m.checked_mul(n)
                .ok_or_else(|| anyhow::anyhow!("refresh exposure overflow"))
        };
        Ok(Difference {
            primary: relative(b, a, if throughput { b } else { a } as f64),
            tail: 2 * (i128::from(tb) - i128::from(ta)),
            missed: relative(
                ratio(mb, na)?,
                ratio(ma, nb)?,
                (ma + na) as f64 * (mb + nb) as f64,
            ),
        })
    }
}

impl Difference {
    fn median(values: &mut [Self]) -> Self {
        let lo = (values.len() - 1) / 2;
        let hi = values.len() / 2;
        values.sort_unstable_by(|a, b| a.primary.total_cmp(&b.primary));
        let primary = values[lo].primary.midpoint(values[hi].primary);
        values.sort_unstable_by_key(|x| x.tail);
        let tail = (values[lo].tail + values[hi].tail) / 2;
        values.sort_unstable_by(|a, b| a.missed.total_cmp(&b.missed));
        let missed = values[lo].missed.midpoint(values[hi].missed);
        Self {
            primary,
            tail,
            missed,
        }
    }
}

impl Frame {
    fn missed(&self, plan: &Plan) -> u64 {
        (self.flip_sequence - self.target_sequence).div_ceil(u64::from(plan.target_periods))
    }
}

fn guards(windows: &[Window], p: &Plan, period: u64) -> Result<Value> {
    let mut work = Vec::new();
    let mut inputs = vec![Vec::new(); p.max_input_by_phase_ns.len()];
    let (mut missed, mut over, mut repeats, mut stall, mut longest) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut last: Option<&Frame> = None;
    let (mut peak, mut inflight) = (0, 0);
    for window in windows {
        ensure!(
            !window.frames.is_empty(),
            "missing frame trace in an input window"
        );
        for f in &window.frames {
            ensure!(
                f.work_ns > 0
                    && f.peak_bytes > 0
                    && f.inflight > 0
                    && f.flip_ns >= f.input_ns
                    && f.flip_sequence >= f.target_sequence
                    && f.phase < inputs.len(),
                "invalid frame sample"
            );
            if let Some(prev) = last {
                ensure!(
                    prev.flip_sequence.checked_add(u64::from(p.target_periods))
                        == Some(f.target_sequence)
                        && f.flip_sequence > prev.flip_sequence
                        && f.flip_ns > prev.flip_ns
                        && f.input_ns >= prev.input_ns
                        && f.frame_id >= prev.frame_id,
                    "out-of-order display sequence"
                );
                repeats += u64::from(prev.frame_id == f.frame_id);
            }
            let repeated = last.is_some_and(|prev| prev.frame_id == f.frame_id);
            last = Some(f);
            inputs[f.phase].push(f.flip_ns - f.input_ns);
            peak = peak.max(f.peak_bytes);
            inflight = inflight.max(f.inflight);
            work.push(f.work_ns);
            if f.work_ns > period {
                over += 1;
            }
            missed += f.missed(p);
            stall += f.flip_sequence - f.target_sequence;
            if repeated {
                stall += u64::from(p.target_periods);
            }
            longest = longest.max(stall);
            if !repeated {
                stall = 0;
            }
        }
    }
    ensure!(
        work.len() >= p.min_frames && inputs.iter().all(|v| !v.is_empty()),
        "insufficient frames or missing input phase"
    );
    let (position, worst) = work
        .iter()
        .enumerate()
        .max_by_key(|(_, x)| *x)
        .map(|(i, x)| (i, *x))
        .unwrap();
    let tail = p99(&mut work);
    let tail_position = windows
        .iter()
        .flat_map(|w| &w.frames)
        .position(|f| f.work_ns == tail)
        .unwrap();
    let exposure = u128::from(missed) + work.len() as u128;
    let misses = missed as f64 / exposure as f64;
    let over_ratio = over as f64 / work.len() as f64;
    let phase: Vec<_> = inputs.iter_mut().map(|v| p99(v)).collect();
    // A per-phase maximum is a hard cap. One late input among a hundred
    // still violates it even if the 99th percentile is within budget.
    let phase_max: Vec<_> = inputs.iter().map(|v| *v.iter().max().unwrap()).collect();
    let phase_counts: Vec<_> = inputs.iter().map(Vec::len).collect();
    let phase_periods: Vec<_> = phase
        .iter()
        .map(|n| n.div_ceil(period / u64::from(p.target_periods)))
        .collect();
    let ok = phase_max
        .iter()
        .zip(&p.max_input_by_phase_ns)
        .all(|(v, cap)| v <= cap)
        && tail <= p.max_p99_ns
        && misses <= p.max_missed_ratio
        && over_ratio <= p.max_over_budget_ratio
        && longest <= p.max_stall_periods
        && repeats <= p.max_repeats
        && peak <= p.max_peak_bytes
        && inflight <= p.max_inflight;
    Ok(
        json!({"ok":ok, "p99_ns":tail,"p99_index":tail_position,"nearest_rank":work.len()-work.len()/100,"worst_ns":worst,"worst_index":position,
        "frames":work.len(),"target_slots":exposure.to_string(),"missed":missed,"missed_ratio":misses,"over_budget_ratio":over_ratio,
        "longest_stall_periods":longest,"repeats":repeats,"peak_bytes":peak,"inflight":inflight,"phase_max_ns":phase_max, "phase_p99_ns":phase, "phase_counts":phase_counts,"phase_p99_periods":phase_periods}),
    )
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Finding {
    Improvement,
    Equivalent,
    Regression,
    Inconclusive,
    NoEvents,
}

fn classify<T: PartialOrd + Copy + std::ops::Neg<Output = T>>(
    low: T,
    high: T,
    tolerance: T,
) -> Finding {
    if low > tolerance {
        Finding::Regression
    } else if high < -tolerance {
        Finding::Improvement
    } else if low >= -tolerance && high <= tolerance {
        Finding::Equivalent
    } else {
        Finding::Inconclusive
    }
}

fn agree(a: Finding, b: Finding) -> Finding {
    if a == b { a } else { Finding::Inconclusive }
}

struct Analysis {
    report: Value,
    findings: [Finding; 3],
    correctness_failure: bool,
    budget_failure: bool,
    reference_budget_failure: bool,
    noisy: bool,
}

fn quantile_ranks(p: &Plan) -> (usize, usize) {
    // Subtract only after scaling so e.g. 20 resamples at 90% confidence
    // have exactly one observation in each tail.
    let half = p.resamples as f64 * 0.5;
    let tail = half - half * p.confidence;
    (
        tail.ceil() as usize - 1,
        p.resamples - 1 - tail.floor() as usize,
    )
}

fn analyze(series: &Series, p: &Plan, period: u64, rng: &mut Random) -> Result<Analysis> {
    let (mut correctness_failure, mut budget_failure, mut reference_budget_failure) =
        (false, false, false);
    let mut rounds = Vec::new();
    let mut no_misses = true;
    let mut primary = Vec::new();
    let mut measured = Vec::new();
    let mut weights = vec![1usize; series.rounds[0].a.len()];
    for pair in &series.rounds {
        let a = guards(&pair.a, p, period)?;
        let b = guards(&pair.b, p, period)?;
        let identical = pair
            .a
            .iter()
            .zip(&pair.b)
            .all(|(a, b)| a.image_sha256 == b.image_sha256);
        correctness_failure |= !identical;
        budget_failure |= b["ok"] != true;
        reference_budget_failure |= a["ok"] != true;
        no_misses &= a["missed"] == 0 && b["missed"] == 0;
        let trial = Round {
            a: Timings::new(&pair.a, p),
            b: Timings::new(&pair.b, p),
        };
        let diff = trial.delta(&weights, p.throughput)?;
        measured.push((trial, diff));
        primary.push(diff.primary);
        rounds.push(
            json!({"round":pair.id,"order":pair.order,"a":a,"b":b,"same_images":identical,
            "primary_degradation":diff.primary,"p99_delta_ns":diff.tail as f64/2.,"missed_ratio_delta":diff.missed}),
        );
    }
    let mut control: Vec<_> = series.aa.iter().flatten().copied().collect();
    let baseline = median(&mut control);
    for v in &mut control {
        *v = (*v - baseline).abs();
    }
    let noise = median(&mut control) / baseline;
    ensure!(noise.is_finite(), "invalid noise estimate");
    let threshold = 0.05f64.max(3.0 * noise);
    let center = median(&mut primary);
    let same = primary.iter().filter(|&&v| v * center > 0.).count();
    let strong = center.abs() > threshold && same >= primary.len() - primary.len() / 6;
    let mut sensitivity = vec![];
    let mut findings: Option<[Finding; 3]> = None;
    let (lo, hi) = quantile_ranks(p);
    let mut estimates = Vec::new();
    estimates.try_reserve_exact(p.resamples)?;
    let mut sampled = Vec::with_capacity(measured.len());
    for length in [p.block_windows, p.block_windows * 2, usize::MAX] {
        estimates.clear();
        for _ in 0..p.resamples {
            sampled.clear();
            for _ in &measured {
                let (trial, whole) = &measured[rng.index(measured.len())];
                let draw = if length >= weights.len() {
                    // Keep the same SplitMix stream as a single whole block.
                    rng.index(1);
                    *whole
                } else {
                    weights.fill(0);
                    draw_blocks(weights.len(), length, rng, |i| weights[i] += 1);
                    trial.delta(&weights, p.throughput)?
                };
                sampled.push(draw);
            }
            estimates.push(Difference::median(&mut sampled));
        }
        estimates.sort_unstable_by(|a, b| a.primary.total_cmp(&b.primary));
        let main = [estimates[lo].primary, estimates[hi].primary];
        estimates.sort_unstable_by_key(|v| v.tail);
        let tail = [estimates[lo].tail, estimates[hi].tail];
        estimates.sort_unstable_by(|a, b| a.missed.total_cmp(&b.missed));
        let missed = [estimates[lo].missed, estimates[hi].missed];
        let current = [
            classify(main[0], main[1], p.relative_tolerance),
            classify(tail[0], tail[1], 2 * i128::from(p.p99_tolerance_ns)),
            if no_misses {
                Finding::NoEvents
            } else {
                classify(missed[0], missed[1], p.missed_tolerance)
            },
        ];
        let intervals = json!([
            main,
            tail.map(|n| n as f64 / 2.),
            (!no_misses).then_some(missed)
        ]);
        sensitivity.push(json!({"windows":(length!=usize::MAX).then_some(length),"intervals":intervals,"p99_twice_ns":tail.map(|n|n.to_string()),"findings":current}));
        findings = Some(match findings {
            None => current,
            Some(previous) => std::array::from_fn(|i| agree(previous[i], current[i])),
        });
    }
    Ok(Analysis {
        findings: findings.unwrap(),
        correctness_failure,
        budget_failure,
        reference_budget_failure,
        noisy: noise > p.max_relative_mad,
        report: json!({"rounds":rounds,"relative_mad":noise,"threshold":threshold,
            "median_primary_degradation":center,"same_direction":same,
            "same_direction_ratio":same as f64/primary.len() as f64,
            "aa_pairs":series.aa.len(),"ab_pairs":measured.len(),
            "strong_signal":strong,"sensitivity":sensitivity}),
    })
}

fn compute(data: &Input) -> Result<Value> {
    let budget = data.validate()?;
    let mut random = Random(data.plan.seed);
    let first = analyze(&data.experiment, &data.plan, budget, &mut random)?;
    let confirmed = analyze(&data.confirmation, &data.plan, budget, &mut random)?;
    let findings: [Finding; 3] =
        std::array::from_fn(|i| agree(first.findings[i], confirmed.findings[i]));
    let correctness_failure = first.correctness_failure || confirmed.correctness_failure;
    let budget_failure = first.budget_failure || confirmed.budget_failure;
    let reference_budget_failure =
        first.reference_budget_failure || confirmed.reference_budget_failure;
    let guard_failure = correctness_failure || budget_failure;
    let noisy = first.noisy || confirmed.noisy;
    let (exit, status) = if guard_failure || findings.contains(&Finding::Regression) {
        (1, "fail")
    } else if noisy
        || findings.contains(&Finding::Inconclusive)
        || (data.comparison == Comparison::Optimization && findings[0] != Finding::Improvement)
    {
        (2, "incomplete")
    } else {
        (0, "pass")
    };
    Ok(json!({"exit":exit,"status":status,"offline":true,
        "group_sha256":build::digest(&serde_json::to_vec(&data.reference.group)?),
        "plan_sha256":build::digest(&serde_json::to_vec(&data.plan)?),
        "reference_driver":data.reference.driver_sha256,"candidate_driver":data.candidate.driver_sha256,
        "reference_image":data.reference.image_sha256,"candidate_image":data.candidate.image_sha256,
        "metrics":["primary_degradation","p99_delta_ns","missed_ratio_delta"],"findings":findings,
        "correctness_failure":correctness_failure,"budget_failure":budget_failure,
        "reference_budget_failure":reference_budget_failure,
        "guard_failure":guard_failure,"noise_limit_exceeded":noisy,"frame_budget_ns":budget,
        "experiment":first.report,"confirmation":confirmed.report}))
}

pub fn evaluate(path: &Path) -> Result<Value> {
    let bytes = fs::read(path)?;
    let mut report = compute(&serde_json::from_slice(&bytes)?)?;
    report["input_sha256"] = json!(build::digest(&bytes));
    Ok(report)
}
