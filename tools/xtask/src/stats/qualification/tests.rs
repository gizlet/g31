//! Synthetic replays only. Small clocks and thresholds here are not P0 budgets.
use super::*;

const CURRENT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const OLD: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const PERIOD: u64 = 17_000_000;
const FLOOR: Sampling = Sampling {
    warmup_frames: 120,
    minimum_frames: 100,
    minimum_duration_ns: 99 * PERIOD,
};

fn device() -> Identity<'static> {
    Identity {
        board: "r36s",
        case: "CPU-COMMAND",
        revision: "R",
        kernel: CURRENT,
        image: CURRENT,
        manifest: CURRENT,
        probe_sha256: CURRENT,
    }
}

fn fixture() -> (Policy, Trial) {
    let output = json!({"resolution":[640,480],"format":"RGBA8","samples":1,"quality":"fixture"});
    let group = json!({"board":"r36s","revision":"R","kernel_sha256":CURRENT,
        "common_runtime_sha256":CURRENT,"build_config_sha256":CURRENT,"threads":1,
        "queue_depth":2,"scenario_sha256":CURRENT,"tools_sha256":CURRENT,"display_mode":"kms",
        "refresh_ns":PERIOD,"cache":"warm","workload_sha256":CURRENT,
        "power_policy":"fixed","temperature_band":"matched"});
    let plan = json!({"seed":17,"resamples":64,"confidence":0.95,"min_rounds":7,"min_frames":100,
        "block_windows":1,"correlation_windows":1,"throughput":false,"max_relative_mad":0.1,
        "relative_tolerance":0.05,"p99_tolerance_ns":2,"missed_tolerance":0.01,"target_periods":1,
        "max_missed_ratio":0.01,"max_over_budget_ratio":0.01,"max_stall_periods":2,"max_repeats":2,
        "max_inflight":2,"max_peak_bytes":128,"max_p99_ns":80,"max_input_by_phase_ns":[25]});
    let timeline = [[0, 50 * PERIOD, 50], [50 * PERIOD, 100 * PERIOD, 50]];
    let policy = serde_json::from_value(json!({"schema":1,"scenes":[{
        "id":"fixture","conditions_sha256":CURRENT,"case":"CPU-COMMAND","feature":"toggle","unit":"ns_per_unit",
        "primary_limit":10.,"output":output,"group":group,"plan":plan,"timeline":timeline,
        "baseline":{"kind":"history","driver_sha256":OLD,"image_sha256":OLD}
    }]}))
    .unwrap();
    let mut warmup = BTreeMap::new();
    let mut input = |history: bool| {
        let mut slot = if history { 0u64 } else { 1000 };
        let mut arm = |time| {
            let base = slot * 120;
            slot += 1;
            timeline
                .map(|[start_ns, end_ns, units]| Window {
                    start_ns,
                    end_ns,
                    units,
                    uncapped_ns: time,
                    image_sha256: CURRENT.into(),
                    frames: (start_ns / PERIOD + 1..=end_ns / PERIOD)
                        .map(|i| Frame {
                            work_ns: 50,
                            peak_bytes: 100,
                            inflight: 1,
                            frame_id: i,
                            target_sequence: i,
                            flip_sequence: i,
                            input_ns: (base + i) * PERIOD,
                            flip_ns: (base + i) * PERIOD + 20,
                            phase: 0,
                        })
                        .collect(),
                })
                .into()
        };
        let mut series = |name: &str| {
            let rounds = (0..7)
                .map(|i| {
                    let id = format!("{history}-{name}-{i}");
                    warmup.insert(id.clone(), [120, 120]);
                    let (order, a, b) = if i % 2 == 0 {
                        ("AB", arm(500), arm(400))
                    } else {
                        let b = arm(400);
                        ("BA", arm(500), b)
                    };
                    Pair {
                        id,
                        order: order.into(),
                        a,
                        b,
                    }
                })
                .collect();
            let controls = (0..7)
                .map(|i| {
                    let id = format!("{history}-{name}-control-{i}");
                    warmup.insert(id.clone(), [120, 120]);
                    Control {
                        id,
                        arms: [arm(500), arm(500)],
                    }
                })
                .collect();
            (
                Series {
                    aa: vec![[10., 10.]; 7],
                    rounds,
                },
                controls,
            )
        };
        let build = |digest: &str, enabled| Arm {
            driver_sha256: digest.into(),
            image_sha256: digest.into(),
            group: serde_json::from_value(group.clone()).unwrap(),
            feature: "toggle".into(),
            enabled,
        };
        let (experiment, e) = series("e");
        let (confirmation, c) = series("c");
        let reference = || build(if history { OLD } else { CURRENT }, history);
        (
            Input {
                schema: 1,
                comparison: if history {
                    Comparison::History
                } else {
                    Comparison::Optimization
                },
                reference: reference(),
                candidate: build(CURRENT, true),
                plan: serde_json::from_value(plan.clone()).unwrap(),
                experiment,
                confirmation,
            },
            ControlSeries {
                reference: reference(),
                experiment: e,
                confirmation: c,
            },
        )
    };
    let (optimization, raw) = input(false);
    let (history, prior) = input(true);
    let trial = Trial {
        schema: 1,
        id: "fixture".into(),
        output: serde_json::from_value(output).unwrap(),
        board: "r36s".into(),
        case: "CPU-COMMAND".into(),
        probe_sha256: CURRENT.into(),
        optimization,
        history: Some(history),
        controls: Controls {
            optimization: raw,
            history: Some(prior),
        },
        warmup_frames: warmup,
    };
    (policy, trial)
}

#[test]
fn physical_order_is_checked_inside_each_boot_timeline() {
    let (p, mut t) = fixture();
    p.validate(7, FLOOR).unwrap();
    let audit = |t: &Trial, anchors: &mut Vec<_>| p.scenes[0].audit(t, &device(), FLOOR, anchors);
    let mut anchors = Vec::new();
    assert_eq!(audit(&t, &mut anchors).unwrap()["exit"], 0);
    assert_eq!(anchors.len(), 2);
    assert!(anchors.iter().all(|s| s.len() == 28));
    assert!(anchors[0].is_disjoint(&anchors[1]));
    // Declared alternation alone is not evidence of physical execution order.
    let pair = &mut t.optimization.experiment.rounds[1];
    std::mem::swap(&mut pair.a, &mut pair.b);
    assert!(audit(&t, &mut anchors).is_err());
    let pair = &mut t.optimization.experiment.rounds[1];
    std::mem::swap(&mut pair.a, &mut pair.b);
    let history = t.history.as_mut().unwrap();
    std::mem::swap(&mut history.experiment, &mut history.confirmation);
    assert!(audit(&t, &mut anchors).is_err());
    assert_eq!(
        anchors.len(),
        2,
        "a failed audit cannot publish partial anchors"
    );
}

#[test]
fn matching_local_arms_cannot_change_the_frozen_work_or_capture() {
    let (mut p, mut t) = fixture();
    let scene = &mut p.scenes[0];
    let reject = |t: &Trial| assert!(scene.audit(t, &device(), FLOOR, &mut Vec::new()).is_err());
    t.board = "r36max2".into();
    reject(&t);
    t.board = "r36s".into();
    t.case = "GPU-MEMORY".into();
    reject(&t);
    t.case = "CPU-COMMAND".into();
    t.probe_sha256 = OLD.into();
    reject(&t);
    t.probe_sha256 = CURRENT.into();
    let d = t.history.as_mut().unwrap();
    for series in [&mut d.experiment, &mut d.confirmation] {
        for pair in &mut series.rounds {
            for w in pair.a.iter_mut().chain(&mut pair.b) {
                w.units *= 100;
            }
        }
    }
    d.validate().unwrap();
    reject(&t);
    scene.timeline[0][2] = 0;
    assert!(p.validate(7, FLOOR).is_err());
    p.scenes[0].timeline[0][2] = 50;
    p.scenes[0].timeline[1][0] += 1;
    assert!(p.validate(7, FLOOR).is_err());
}

#[test]
fn duration_and_completed_frames_do_not_count_queued_inputs_or_repeats() {
    let (p, mut t) = fixture();
    let scene = &p.scenes[0];
    let arm = &mut t.optimization.experiment.rounds[0].a;
    let check = |arm: &[Window], sampling| scene.replay(arm, None, sampling);
    assert!(check(arm, FLOOR).is_ok());
    // The input arrived before the first measured flip.
    assert!(
        check(
            arm,
            Sampling {
                minimum_duration_ns: FLOOR.minimum_duration_ns + 1,
                ..FLOOR
            }
        )
        .is_err()
    );
    arm[1].frames[0].frame_id = 50;
    assert!(check(arm, FLOOR).is_err());
    arm[1].frames[0].frame_id = 51;
    arm[1].frames[0].flip_ns += PERIOD;
    assert!(check(arm, FLOOR).is_err());
    arm[1].frames[0].flip_ns -= PERIOD;
    arm[1].frames[0].flip_sequence += 1;
    assert!(check(arm, FLOOR).is_err());
    arm[1].frames[0].flip_sequence -= 1;
    for w in arm {
        for f in &mut w.frames {
            f.flip_ns += f.frame_id * (PERIOD / 50);
        }
    }
    assert!(check(&t.optimization.experiment.rounds[0].a, FLOOR).is_err());
}

#[test]
fn control_pairs_are_independent_and_tied_to_each_comparison() {
    for edit in 0..12 {
        let (policy, mut trial) = fixture();
        let series = &mut trial.controls.optimization;
        let row = &mut series.experiment[0];
        match edit {
            0 => {
                series.confirmation.pop();
            }
            1 => row.id = trial.optimization.experiment.rounds[0].id.clone(),
            2 => {
                row.id = trial.controls.history.as_ref().unwrap().experiment[0]
                    .id
                    .clone()
            }
            3 => series.reference.enabled = true,
            4 => trial.controls.history = None,
            5 => trial.warmup_frames.get_mut(&row.id).unwrap()[1] -= 1,
            6 => trial.optimization.experiment.aa[0][0] = 10.01,
            7 => row.arms[0][0].uncapped_ns = 0,
            8 => {
                for window in &mut row.arms[0] {
                    window.units *= 2;
                    window.uncapped_ns *= 2;
                }
            }
            9 => row.arms[0][1].image_sha256 = OLD.into(),
            10 => {
                row.arms[0][1].frames.pop();
            }
            _ => {
                trial
                    .controls
                    .history
                    .as_mut()
                    .unwrap()
                    .reference
                    .driver_sha256 = CURRENT.into()
            }
        }
        let mut checks = Vec::new();
        assert!(
            policy.scenes[0]
                .audit(&trial, &device(), FLOOR, &mut checks)
                .is_err(),
            "edit={edit}"
        );
        assert!(checks.is_empty());
    }
}

#[test]
fn controls_cannot_reuse_ab_time_or_run_after_confirmation_starts() {
    for duplicate in [false, true] {
        let (p, mut t) = fixture();
        let control = &mut t.controls.optimization.experiment;
        if duplicate {
            // Reuse A's clock under a new ID while keeping valid work,
            // KMS deltas and the right control metric in both control arms.
            let replay = &t.optimization.experiment.rounds[0].a;
            for (f, copy) in control[0].arms[0]
                .iter_mut()
                .flat_map(|w| &mut w.frames)
                .zip(replay.iter().flat_map(|w| &w.frames))
            {
                f.input_ns = copy.input_ns;
                f.flip_ns = copy.flip_ns;
            }
        } else {
            // Internally ordered but entirely after this trial's confirmation.
            for row in control {
                for f in row.arms.iter_mut().flatten().flat_map(|w| &mut w.frames) {
                    f.input_ns += PERIOD * 10000;
                    f.flip_ns += PERIOD * 10000;
                }
            }
        }
        assert!(
            p.scenes[0]
                .audit(&t, &device(), FLOOR, &mut Vec::new())
                .is_err()
        );
    }
}

#[test]
fn controls_use_the_frozen_metric_and_both_windows() {
    let (mut p, mut t) = fixture();
    let scene = &mut p.scenes[0];
    scene.plan.throughput = true;
    scene.unit = Unit::UnitsPerSecond;
    for input in [&mut t.optimization, t.history.as_mut().unwrap()] {
        input.plan.throughput = true;
        for s in [&mut input.experiment, &mut input.confirmation] {
            s.aa.fill([100_000_000.; 2]);
        }
    }
    // The aggregate work is unchanged, but the per-window rates differ.
    let row = &mut t.controls.optimization.confirmation[0];
    row.arms[1][0].uncapped_ns = 250;
    row.arms[1][1].uncapped_ns = 750;
    assert_eq!(
        scene.audit(&t, &device(), FLOOR, &mut Vec::new()).unwrap()["exit"],
        0
    );
    t.optimization.confirmation.aa[0][1] = 10.;
    assert!(scene.audit(&t, &device(), FLOOR, &mut Vec::new()).is_err());
}
