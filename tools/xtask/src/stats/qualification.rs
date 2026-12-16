//! Bind the offline analysis to a reviewed policy and a real device.
//! No threshold, baseline choice or comparison direction comes from a result.
use super::*;
use anyhow::Context;
use std::collections::BTreeMap;

#[derive(Deserialize, Clone, Copy)]
#[serde(deny_unknown_fields)]
pub(crate) struct Sampling {
    pub warmup_frames: usize,
    pub minimum_frames: usize,
    pub minimum_duration_ns: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Policy {
    schema: u32,
    scenes: Vec<Scene>,
}

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Unit {
    NsPerUnit,
    UnitsPerSecond,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
enum Baseline {
    First,
    History {
        driver_sha256: String,
        image_sha256: String,
    },
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Output {
    resolution: [u32; 2],
    format: String,
    samples: u32,
    quality: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Scene {
    pub id: String,
    pub conditions_sha256: String,
    case: String,
    feature: String,
    unit: Unit,
    primary_limit: f64,
    /// Each row locks [input start ns, input end ns, work units].
    timeline: Vec<[u64; 3]>,
    output: Output,
    group: Group,
    plan: Plan,
    baseline: Baseline,
}

// The small numeric summary remains sufficient for the offline analyzer.
// P0 also requires each original pair of A replays, bound to its reference.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Controls {
    optimization: ControlSeries,
    history: Option<ControlSeries>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ControlSeries {
    reference: Arm,
    experiment: Vec<Control>,
    confirmation: Vec<Control>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Control {
    id: String,
    arms: [Vec<Window>; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Trial {
    schema: u32,
    board: String,
    case: String,
    probe_sha256: String,
    id: String,
    output: Output,
    warmup_frames: BTreeMap<String, [usize; 2]>,
    controls: Controls,
    optimization: Input,
    history: Option<Input>,
}

/// The driver digest denotes the entire checked graphics.json, not a
/// single frontend. It must not participate in the common group hash.
pub(crate) struct Identity<'a> {
    pub board: &'a str,
    pub case: &'a str,
    pub revision: &'a str,
    pub kernel: &'a str,
    pub image: &'a str,
    pub manifest: &'a str,
    pub probe_sha256: &'a str,
}

pub(crate) fn valid_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s != "policy"
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

impl Policy {
    pub fn validate(&self, min_pairs: usize, sampling: Sampling) -> Result<()> {
        ensure!(
            self.schema == 1 && !self.scenes.is_empty(),
            "missing reviewed scenarios"
        );
        let mut names = BTreeSet::new();
        for s in &self.scenes {
            controls(&s.group, &s.plan)?;
            ensure!(
                hash(&s.conditions_sha256)
                    && valid_id(&s.id)
                    && names.insert((&s.group.board, &s.case, &s.id)),
                "invalid or duplicate benchmark scene"
            );
            ensure!(
                matches!(s.group.board.as_str(), "r36s" | "r36max2" | "h700")
                    && matches!(s.case.as_str(), "CPU-COMMAND" | "GPU-MEMORY" | "END-TO-END")
                    && !s.feature.trim().is_empty(),
                "unknown benchmark or missing intervention"
            );
            ensure!(
                s.output.resolution.iter().all(|x| *x > 0)
                    && s.output.samples > 0
                    && !s.output.format.trim().is_empty()
                    && !s.output.quality.trim().is_empty(),
                "missing quality or format"
            );
            ensure!(
                (s.unit == Unit::UnitsPerSecond) == s.plan.throughput
                    && s.primary_limit.is_finite()
                    && s.primary_limit > 0.,
                "wrong metric unit or absolute budget"
            );
            ensure!(
                s.plan.min_rounds >= min_pairs && s.plan.min_frames >= sampling.minimum_frames,
                "scenario below the frozen sampling floor"
            );
            ensure!(
                s.timeline.len() >= 2 * s.plan.block_windows
                    && s.timeline.iter().all(|[a, b, units]| a < b && *units > 0)
                    && s.timeline.windows(2).all(|pair| pair[0][1] == pair[1][0]),
                "missing, short or invalid benchmark timeline"
            );
            if let Baseline::History {
                driver_sha256,
                image_sha256,
            } = &s.baseline
            {
                ensure!(
                    hash(driver_sha256) && hash(image_sha256),
                    "missing history identity"
                );
            }
        }
        Ok(())
    }
    pub fn cases<'a>(&'a self, board: &'a str, case: &'a str) -> impl Iterator<Item = &'a Scene> {
        self.scenes
            .iter()
            .filter(move |s| s.group.board == board && s.case == case)
    }
}

pub(crate) type Checkpoint = (u64, u64, u64, String);

// Timestamps and KMS counters must refer to the same flips. Check the
// nearest measured panel period both locally and over the whole replay,
// so a padded duration or cumulative drift cannot hide lost refreshes.
fn cadence(a: &Frame, b: &Frame, refresh: u64) -> Result<u64> {
    let ns = b
        .flip_ns
        .checked_sub(a.flip_ns)
        .context("backward flip time")?;
    let ticks = b
        .flip_sequence
        .checked_sub(a.flip_sequence)
        .context("backward KMS sequence")?;
    ensure!(
        ticks != 0
            && refresh != 0
            && (u128::from(ns) + u128::from(refresh / 2)) / u128::from(refresh)
                == u128::from(ticks),
        "flip timestamps disagree with KMS sequence"
    );
    Ok(ns)
}

impl Scene {
    fn replay(
        &self,
        windows: &[Window],
        previous: Option<u64>,
        sampling: Sampling,
    ) -> Result<(u64, u64)> {
        ensure!(
            windows
                .iter()
                .map(|w| [w.start_ns, w.end_ns, w.units])
                .eq(self.timeline.iter().copied()),
            "replay changed the frozen input timeline or work"
        );
        let mut frames = windows.iter().flat_map(|w| &w.frames);
        let first = frames.next().context("empty replay")?;
        ensure!(
            previous.is_none_or(|stop| stop <= first.input_ns),
            "replays overlap or contradict the recorded order"
        );
        let mut last = first;
        let mut completed = 1;
        for f in frames {
            cadence(last, f, self.group.refresh_ns)?;
            // Repeats remain in the raw trace and are charged by guards().
            // Only distinct frames count toward the sampling floor.
            completed += usize::from(f.frame_id > last.frame_id);
            last = f;
        }
        ensure!(
            completed >= self.plan.min_frames.max(sampling.minimum_frames),
            "insufficient distinct completed frames"
        );
        ensure!(
            cadence(first, last, self.group.refresh_ns)? >= sampling.minimum_duration_ns,
            "short measured duration"
        );
        Ok((first.input_ns, last.flip_ns))
    }

    fn primary(&self, windows: &[Window]) -> f64 {
        let elapsed = windows
            .iter()
            .map(|w| u128::from(w.uncapped_ns))
            .sum::<u128>() as f64;
        let units = windows.iter().map(|w| u128::from(w.units)).sum::<u128>() as f64;
        if self.plan.throughput {
            units * 1e9 / elapsed
        } else {
            elapsed / units
        }
    }

    fn control(
        &self,
        control: &Control,
        reported: [f64; 2],
        warm: [usize; 2],
        sampling: Sampling,
        period: u64,
        mut previous: Option<u64>,
    ) -> Result<[(u64, u64); 2]> {
        let mut spans = [(0, 0); 2];
        for (i, windows) in control.arms.iter().enumerate() {
            ensure!(warm[i] >= sampling.warmup_frames, "short control warmup");
            let span = self.replay(windows, previous, sampling)?;
            previous = Some(span.1);
            spans[i] = span;
            ensure!(
                windows
                    .iter()
                    .all(|w| w.uncapped_ns > 0 && hash(&w.image_sha256)),
                "missing A/A work or image"
            );
            // Validate sequence, phase, sample and memory evidence. The
            // reference's absolute budgets are not candidate-side gates.
            guards(windows, &self.plan, period)?;
            let expected = self.primary(windows);
            // Accept the measured ratio or its exact JSON round trip. The
            // default float reader can differ by one ULP from the writer.
            ensure!(
                reported[i] == expected
                    || reported[i]
                        == serde_json::from_slice::<f64>(&serde_json::to_vec(&expected)?)?,
                "control metric differs from measured work"
            );
        }
        ensure!(
            control.arms[0]
                .iter()
                .zip(&control.arms[1])
                .all(|(a, b)| a.image_sha256 == b.image_sha256),
            "control images differ"
        );
        Ok(spans)
    }

    pub fn audit(
        &self,
        t: &Trial,
        identity: &Identity<'_>,
        sampling: Sampling,
        checkpoints: &mut Vec<BTreeSet<Checkpoint>>,
    ) -> Result<Value> {
        ensure!(
            t.schema == 1
                && t.id == self.id
                && t.board == identity.board
                && t.case == identity.case
                && hash(&t.probe_sha256)
                && t.probe_sha256 == identity.probe_sha256
                && t.output == self.output
                && identity.board == self.group.board
                && identity.case == self.case
                && identity.revision == self.group.revision
                && identity.kernel == self.group.kernel_sha256,
            "wrong board, scene, kernel or output"
        );
        let mut ids = BTreeSet::new();
        let mut groups = Vec::new();
        let mut analyses = vec![];
        for (kind, d, control) in [
            (
                "optimization",
                Some(&t.optimization),
                Some(&t.controls.optimization),
            ),
            ("history", t.history.as_ref(), t.controls.history.as_ref()),
        ] {
            let history = kind == "history";
            if history && matches!(self.baseline, Baseline::First) {
                ensure!(
                    d.is_none() && control.is_none(),
                    "unexpected historical comparison"
                );
                continue;
            }
            let d = d.context("required historical comparison missing")?;
            ensure!(
                d.candidate.group == self.group
                    && d.candidate.feature == self.feature
                    && d.candidate.enabled
                    && d.candidate.driver_sha256 == identity.manifest
                    && d.candidate.image_sha256 == identity.image
                    && serde_json::to_value(&d.plan)? == serde_json::to_value(&self.plan)?,
                "trace changed candidate, intervention, group or frozen budget"
            );
            if history {
                let Baseline::History {
                    driver_sha256,
                    image_sha256,
                } = &self.baseline
                else {
                    unreachable!()
                };
                ensure!(
                    d.comparison == Comparison::History
                        && &d.reference.driver_sha256 == driver_sha256
                        && &d.reference.image_sha256 == image_sha256,
                    "wrong reference build"
                );
            } else {
                ensure!(
                    d.comparison == Comparison::Optimization,
                    "expected a same-build feature comparison"
                );
            }
            let period = d.validate()?;
            let control = control.context("missing A/A evidence")?;
            let a = &control.reference;
            ensure!(
                a.group == d.reference.group
                    && a.enabled == d.reference.enabled
                    && a.feature == d.reference.feature
                    && a.driver_sha256 == d.reference.driver_sha256
                    && a.image_sha256 == d.reference.image_sha256,
                "control uses another reference"
            );
            // A historical comparison can come from another boot. Only
            // impose physical time order inside one comparison, from its
            // first experiment through its independent confirmation.
            let mut previous = None;
            let mut checks = BTreeSet::new();
            let mut primary_failure = false;
            for (series, observed) in [
                (&d.experiment, &control.experiment),
                (&d.confirmation, &control.confirmation),
            ] {
                ensure!(series.aa.len() == observed.len(), "wrong A/A pair count");
                // The A/A and A/B streams may interleave. Each has its own
                // recorded order and both must finish before confirmation.
                let mut spans = Vec::new();
                let mut prior = previous;
                for (control, &metrics) in observed.iter().zip(&series.aa) {
                    ensure!(
                        !control.id.is_empty()
                            && control.id.trim() == control.id
                            && ids.insert(&control.id),
                        "invalid or reused control id"
                    );
                    let warm = *t
                        .warmup_frames
                        .get(&control.id)
                        .context("missing control warmup")?;
                    let pair = self.control(control, metrics, warm, sampling, period, prior)?;
                    prior = Some(pair[1].1);
                    spans.extend(pair);
                }
                for pair in &series.rounds {
                    ensure!(ids.insert(&pair.id), "reused replay id");
                    let warm = t
                        .warmup_frames
                        .get(&pair.id)
                        .context("missing warmup evidence")?;
                    let order = if pair.order == "AB" { [0, 1] } else { [1, 0] };
                    for i in order {
                        let windows = [&pair.a, &pair.b][i];
                        ensure!(warm[i] >= sampling.warmup_frames, "short warmup");
                        let span = self.replay(windows, previous, sampling)?;
                        previous = Some(span.1);
                        spans.push(span);
                        if i == 1 {
                            let value = self.primary(windows);
                            primary_failure |= if d.plan.throughput {
                                value < self.primary_limit
                            } else {
                                value > self.primary_limit
                            };
                            for w in windows {
                                let f = w.frames.last().context("no displayed checkpoint")?;
                                checks.insert((
                                    f.frame_id,
                                    f.input_ns,
                                    f.flip_ns,
                                    w.image_sha256.clone(),
                                ));
                            }
                        }
                    }
                }
                spans.sort_unstable();
                ensure!(
                    spans.windows(2).all(|w| w[0].1 <= w[1].0),
                    "A/A and A/B replays overlap"
                );
                previous = spans.last().map(|v| v.1);
            }
            let mut result = compute(d)?;
            result["comparison"] = json!(kind);
            result["primary_budget_failure"] = json!(primary_failure);
            result["primary_limit"] = json!(self.primary_limit);
            result["unit"] = json!(if self.plan.throughput {
                "units_per_second"
            } else {
                "ns_per_unit"
            });
            if primary_failure {
                result["exit"] = json!(1);
                result["status"] = json!("fail");
            }
            groups.push(checks);
            analyses.push(result);
        }
        ensure!(ids.len() == t.warmup_frames.len(), "unknown warmup round");
        checkpoints.extend(groups);
        let failed = analyses
            .iter()
            .any(|r| r["exit"] == 1 || r["primary_budget_failure"] == true);
        let ready = analyses.iter().all(|r| r["exit"] == 0);
        Ok(
            json!({"id":self.id,"exit":if failed {1}else if ready {0}else{2},
            "first_baseline":matches!(self.baseline,Baseline::First),"analyses":analyses}),
        )
    }
}

#[cfg(test)]
mod tests;
