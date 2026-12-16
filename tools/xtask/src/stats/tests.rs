//! Purely synthetic traces exercise the math. They are never board evidence.
use super::*;

fn synthetic() -> Value {
    let hash = build::digest(b"fixture only");
    let group = json!({
        "board":"r36s","revision":"A","kernel_sha256":hash,"common_runtime_sha256":hash,
        "build_config_sha256":hash,"threads":1,"queue_depth":2,"scenario_sha256":hash,
        "tools_sha256":hash,"display_mode":"test","refresh_ns":100,"cache":"cold",
        "workload_sha256":hash,"power_policy":"fixed","temperature_band":"matched"
    });
    let reference = json!({"group":group,"driver_sha256":hash,"image_sha256":hash,"feature":"split","enabled":false});
    let mut candidate = reference.clone();
    candidate["enabled"] = json!(true);
    let arm =
        |uncapped_ns: u64| {
            (0..4).map(|w|{
        let frames=(0..25).map(|i|{
            let id=w*25+i+1;
            json!({"work_ns":50,"peak_bytes":100,"inflight":1,"frame_id":id,"target_sequence":id,
                   "flip_sequence":id,"input_ns":id*100,"flip_ns":id*100+20,"phase":id%2})
        }).collect::<Vec<_>>();
        json!({"start_ns":w*2500,"end_ns":(w+1)*2500,"units":25,"uncapped_ns":uncapped_ns,
               "frames":frames,"image_sha256":hash})
    }).collect::<Vec<_>>()
        };
    let a = arm(1000);
    let b = arm(800);
    let series = |name: &str| {
        let rounds=(0..7).map(|i|json!({"id":format!("{name}{i}"),"order":if i%2==0{"AB"}else{"BA"},"a":a,"b":b})).collect::<Vec<_>>();
        json!({"aa":[[1,1],[1,1],[1,1],[1,1],[1,1],[1,1],[1,1]],"rounds":rounds})
    };
    json!({
        "schema":1,"comparison":"optimization","reference":reference,"candidate":candidate,
        "plan":{"seed":17,"resamples":64,"confidence":0.95,"min_rounds":7,"min_frames":100,
            "block_windows":1,"correlation_windows":1,"throughput":false,"max_relative_mad":0.1,
            "relative_tolerance":0.05,"p99_tolerance_ns":2,"missed_tolerance":0.01,
            "target_periods":1,"max_missed_ratio":0.01,"max_over_budget_ratio":0.01,
            "max_stall_periods":2,"max_repeats":0,"max_inflight":2,"max_peak_bytes":128,
            "max_p99_ns":80,"max_input_by_phase_ns":[25,25]},
        "experiment":series("e"),"confirmation":series("c")
    })
}

fn sample() -> Input {
    serde_json::from_value(synthetic()).unwrap()
}

#[test]
fn nearest_rank_and_equivalence_endpoints() {
    assert_eq!(p99(&mut (1..=100).rev().collect::<Vec<_>>()), 99);
    assert_eq!(p99(&mut (1..=101).collect::<Vec<_>>()), 100);
    assert!(classify(-0.05, 0.05, 0.05) == Finding::Equivalent);
    assert!(classify(-0.07, -0.05, 0.05) == Finding::Inconclusive);
    assert!(classify(0.06, 0.09, 0.05) == Finding::Regression);
}

#[test]
fn seeded_blocks_are_contiguous_in_both_arms() {
    let mut a = Random(4);
    let mut b = Random(4);
    for _ in 0..128 {
        let x = blocks(17, 5, &mut a);
        assert_eq!(x, blocks(17, 5, &mut b));
        assert_eq!(x.len(), 17);
        assert!(x.iter().all(|i| *i < 17));
        for block in x.chunks(5) {
            assert!(block.windows(2).all(|w| w[0] + 1 == w[1]));
        }
    }
    assert_eq!(blocks(5, usize::MAX, &mut a), [0, 1, 2, 3, 4]);
}

#[test]
fn offline_determinism_exposure_and_metric_direction() {
    let input = synthetic();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
    fs::create_dir_all(&root).unwrap();
    let path = root.join(format!("stats-{}.json", std::process::id()));
    fs::write(&path, serde_json::to_vec(&input).unwrap()).unwrap();
    let first = evaluate(&path).unwrap();
    assert_eq!(evaluate(&path).unwrap(), first);
    assert_eq!(first["exit"], 0);
    assert_eq!(
        first["findings"],
        json!(["improvement", "equivalent", "no_events"])
    );
    assert!(first["experiment"]["sensitivity"][0]["intervals"][2].is_null());
    assert_eq!(first["experiment"]["rounds"][0]["b"]["frames"], 100);
    assert_eq!(first["experiment"]["rounds"][0]["b"]["nearest_rank"], 99);
    assert_eq!(first["experiment"]["strong_signal"], true);
    fs::remove_file(path).unwrap();
    let mut data: Input = serde_json::from_value(input).unwrap();
    data.plan.throughput = true;
    let result = compute(&data).unwrap();
    assert_eq!(result["experiment"]["median_primary_degradation"], -0.25);
}

#[test]
fn no_confirmation_no_gain_and_hard_failure_overrides_improvement() {
    let mut data = sample();
    for pair in &mut data.confirmation.rounds {
        for window in &mut pair.b {
            window.uncapped_ns = 1300;
        }
    }
    assert_eq!(compute(&data).unwrap()["exit"], 2);
    for pair in &mut data.experiment.rounds {
        for window in &mut pair.b {
            window.uncapped_ns = 1300;
        }
    }
    assert_eq!(compute(&data).unwrap()["exit"], 1);
    let mut data = sample();
    data.experiment.rounds[0].b[0].frames[0].peak_bytes = 129;
    let result = compute(&data).unwrap();
    assert_eq!(result["findings"][0], "improvement");
    assert_eq!(result["guard_failure"], true);
    assert_eq!(result["exit"], 1);
}

#[test]
fn only_treatment_can_differ_and_round_ids_cannot_be_reused() {
    let mut data = sample();
    data.candidate.group.queue_depth = 3;
    assert!(compute(&data).is_err());
    data.candidate.group.queue_depth = 2;
    data.candidate.driver_sha256 = build::digest(b"different");
    assert!(compute(&data).is_err());
    data.comparison = Comparison::History;
    data.candidate.enabled = false;
    assert_eq!(compute(&data).unwrap()["exit"], 0);
    data.confirmation.rounds[0].id = data.experiment.rounds[0].id.clone();
    assert!(compute(&data).is_err());
    data.confirmation.rounds.pop();
    assert!(compute(&data).is_err());
}

#[test]
fn reject_misaligned_or_missing_evidence_and_zero_control_points() {
    let mut data = sample();
    data.experiment.rounds[0].b[0].end_ns -= 1;
    assert!(compute(&data).is_err());
    data.experiment.rounds[0].b[0].end_ns += 1;
    data.experiment.aa[0][0] = 0.;
    assert!(compute(&data).is_err());
    data.experiment.aa[0][0] = 1.;
    data.experiment.rounds[0].b[0].frames.clear();
    assert!(compute(&data).is_err());
}

#[test]
fn one_late_flip_can_miss_multiple_refresh_slots() {
    let mut data = sample();
    let b = &mut data.experiment.rounds[0].b;
    let last = b.last_mut().unwrap().frames.last_mut().unwrap();
    last.flip_sequence += 4;
    last.flip_ns += 400;
    let result = guards(b, &data.plan, 100).unwrap();
    assert_eq!(result["missed"], 4);
    assert_eq!(result["missed_ratio"], 4.0 / 104.0);
    assert_eq!(result["longest_stall_periods"], 4);
    assert_eq!(result["ok"], false);
}

#[test]
fn weighted_windows_match_expanded_frames_with_different_cadences() {
    let mut data = sample();
    let pair = &mut data.experiment.rounds[0];
    for (windows, counts) in [
        (&mut pair.a, [3, 280, 16, 20]),
        (&mut pair.b, [80, 12, 150, 1]),
    ] {
        let mut seq = 0;
        for (i, (w, n)) in windows.iter_mut().zip(counts).enumerate() {
            w.frames = (0..n)
                .map(|j| {
                    let target = seq + 1;
                    seq = target + u64::from(j % 13 == 6);
                    Frame {
                        work_ns: (j * 71 + i as u64 * 5) % 1000 + 1,
                        peak_bytes: 1,
                        inflight: 1,
                        target_sequence: target,
                        flip_sequence: seq,
                        frame_id: seq,
                        input_ns: seq * 100,
                        flip_ns: seq * 100 + 10,
                        phase: (j % 2) as usize,
                    }
                })
                .collect();
        }
        let timings = Timings::new(windows, &data.plan);
        let mut rng = Random(17);
        for length in [1, 2, 3, 4, usize::MAX] {
            for _ in 0..100 {
                let selected = blocks(4, length, &mut rng);
                let mut weights = [0; 4];
                let (mut elapsed, mut missed) = (0u128, 0u128);
                let mut durations = Vec::new();
                for i in selected {
                    weights[i] += 1;
                    elapsed += u128::from(windows[i].uncapped_ns);
                    for f in &windows[i].frames {
                        durations.push(f.work_ns);
                        missed += u128::from(f.flip_sequence - f.target_sequence);
                    }
                }
                durations.sort_unstable();
                let n = durations.len();
                assert_eq!(
                    timings.measure(&weights),
                    (elapsed, durations[n - n / 100 - 1], missed, n as u128)
                );
            }
        }
    }
    // Different frame counts are legal. Timing windows, work and order
    // still match both arms, the other rounds and the confirmation.
    assert!(compute(&data).is_ok());
}

#[test]
fn replay_alignment_includes_other_rounds_and_the_confirmation() {
    for change in 0..6 {
        let mut data = sample();
        let pair = &mut data.confirmation.rounds[4];
        match change {
            0 => {
                for windows in [&mut pair.a, &mut pair.b] {
                    for w in windows {
                        w.start_ns += 1;
                        w.end_ns += 1;
                    }
                }
            }
            1 => {
                for windows in [&mut pair.a, &mut pair.b] {
                    windows[1].units += 1;
                }
            }
            2 => pair.id = format!("{} ", data.experiment.rounds[3].id),
            3 => pair.order = "BA".into(),
            4 => {
                data.experiment.aa.pop();
            }
            _ => {
                pair.a.pop();
                pair.b.pop();
            }
        }
        assert!(compute(&data).is_err(), "{change}");
    }
}

#[test]
fn display_sequence_phase_and_exposure_are_checked_across_window_boundaries() {
    for change in 0..6 {
        let mut d = sample();
        let w = &mut d.experiment.rounds[0].b;
        let f = &mut w[1].frames[0];
        match change {
            0 => f.flip_sequence -= 1,
            1 => f.target_sequence -= 1,
            2 => f.input_ns = 1,
            3 => f.flip_ns -= 100,
            4 => f.frame_id = 1,
            _ => f.phase = 2,
        }
        assert!(guards(w, &d.plan, 100).is_err(), "{change}");
    }
    let mut d = sample();
    d.plan.target_periods = 3;
    let w = &mut d.experiment.rounds[0].a;
    let mut seq = 0;
    for (i, f) in w.iter_mut().flat_map(|w| &mut w.frames).enumerate() {
        f.target_sequence = seq + 3;
        f.flip_sequence = f.target_sequence + if i == 25 { 4 } else { 0 };
        seq = f.flip_sequence;
        f.input_ns = seq * 100;
        f.flip_ns = f.input_ns + 20;
        if (24..=25).contains(&i) {
            f.frame_id = 24;
        }
    }
    let guard = guards(w, &d.plan, 300).unwrap();
    assert_eq!(guard["missed"], 2);
    assert_eq!(guard["target_slots"], "102");
    assert_eq!(guard["longest_stall_periods"], 10);
    assert_eq!(guard["repeats"], 2);
}

#[test]
fn a_single_input_cap_violation_is_visible_even_if_the_phase_p99_passes() {
    let mut d = sample();
    d.plan.max_input_by_phase_ns = vec![25];
    for series in [&mut d.experiment, &mut d.confirmation] {
        for pair in &mut series.rounds {
            for window in pair.a.iter_mut().chain(&mut pair.b) {
                for frame in &mut window.frames {
                    frame.phase = 0;
                }
            }
        }
    }
    d.experiment.rounds[0].a[0].frames[2].peak_bytes = 300;
    let r = compute(&d).unwrap();
    assert_eq!(r["reference_budget_failure"], true);
    assert_eq!(r["guard_failure"], false);
    let b = &mut d.confirmation.rounds[0].b;
    b[0].frames[0].input_ns -= 6;
    let r = compute(&d).unwrap();
    let guard = &r["confirmation"]["rounds"][0]["b"];
    assert_eq!(guard["phase_p99_ns"], json!([20]));
    assert_eq!(guard["phase_max_ns"], json!([26]));
    assert_eq!(r["budget_failure"], true);
    assert_eq!(r["correctness_failure"], false);
    assert_eq!(r["exit"], 1);
    let mut d = sample();
    d.confirmation.rounds[0].b[2].image_sha256 = build::digest(b"changed");
    let r = compute(&d).unwrap();
    assert_eq!(r["correctness_failure"], true);
    assert_eq!(r["budget_failure"], false);
    assert_eq!(r["exit"], 1);
}

#[test]
fn screening_is_separate_from_noise_equivalence_and_retesting() {
    let mut d = sample();
    for (i, strong) in [(0, true), (1, false)] {
        for w in &mut d.experiment.rounds[i].b {
            w.uncapped_ns = 1200;
        }
        let r = compute(&d).unwrap();
        assert_eq!(r["experiment"]["strong_signal"], strong);
        assert_eq!(r["experiment"]["same_direction_ratio"], (6 - i) as f64 / 7.);
    }
    let mut d = sample();
    d.confirmation.aa.fill([90., 110.]);
    d.plan.max_relative_mad = 0.09;
    let r = compute(&d).unwrap();
    assert_eq!(r["noise_limit_exceeded"], true);
    assert_eq!(r["exit"], 2);
    assert_eq!(r["confirmation"]["strong_signal"], false);
    d.plan.max_relative_mad = 0.10;
    assert_eq!(compute(&d).unwrap()["exit"], 0);
    for series in [&mut d.experiment, &mut d.confirmation] {
        for pair in &mut series.rounds {
            for w in &mut pair.b {
                w.uncapped_ns = 950;
            }
        }
    }
    let r = compute(&d).unwrap();
    assert_eq!(r["findings"][0], "equivalent");
    assert_eq!(r["experiment"]["strong_signal"], false);
    assert_eq!(r["exit"], 2);
    d.comparison = Comparison::History;
    d.candidate.driver_sha256 = build::digest(b"new revision");
    d.candidate.enabled = false;
    assert_eq!(compute(&d).unwrap()["exit"], 0);
}

#[test]
fn a_confirmed_tail_regression_blocks_a_faster_primary() {
    let mut d = sample();
    for pair in &mut d.confirmation.rounds {
        for window in &mut pair.b {
            for f in &mut window.frames {
                f.work_ns = 53;
            }
        }
    }
    let r = compute(&d).unwrap();
    assert_eq!(r["exit"], 2);
    assert_eq!(r["findings"][1], "inconclusive");
    for pair in &mut d.experiment.rounds {
        for window in &mut pair.b {
            for f in &mut window.frames {
                f.work_ns = 53;
            }
        }
    }
    let r = compute(&d).unwrap();
    assert_eq!(r["guard_failure"], false);
    assert_eq!(
        r["findings"],
        json!(["improvement", "regression", "no_events"])
    );
    assert_eq!(r["exit"], 1);
}

#[test]
fn interval_and_counter_boundaries_keep_one_nanosecond_distinctions() {
    let mut d = sample();
    d.plan.resamples = 20;
    d.plan.confidence = 0.9;
    assert_eq!(quantile_ranks(&d.plan), (0, 18));
    d.plan.relative_tolerance = 0.;
    d.plan.p99_tolerance_ns = 1 << 53;
    d.plan.max_p99_ns = u64::MAX;
    d.reference.group.refresh_ns = u64::MAX;
    d.candidate.group.refresh_ns = u64::MAX;
    for series in [&mut d.experiment, &mut d.confirmation] {
        for pair in &mut series.rounds {
            for (a, b) in pair.a.iter_mut().zip(&mut pair.b) {
                a.uncapped_ns = u64::MAX - 1;
                b.uncapped_ns = u64::MAX;
                for f in &mut a.frames {
                    f.work_ns = 1;
                }
                for f in &mut b.frames {
                    f.work_ns = (1 << 53) + 2;
                }
            }
        }
    }
    for throughput in [false, true] {
        d.plan.throughput = throughput;
        let r = compute(&d).unwrap();
        assert_eq!(
            r["findings"],
            json!(["regression", "regression", "no_events"])
        );
        assert_eq!(r["guard_failure"], false);
        assert_eq!(r["exit"], 1);
    }
    d.plan.target_periods = 2;
    assert!(compute(&d).is_err());
    d.plan.target_periods = 1;
    d.plan.resamples = usize::MAX;
    assert!(compute(&d).is_err());
    d.plan.resamples = 19;
    assert!(compute(&d).is_err());
}

#[test]
fn missed_slots_use_signed_absolute_ratios_and_require_matching_retests() {
    let mut d = sample();
    d.plan.max_missed_ratio = 0.5;
    for series in [&mut d.experiment, &mut d.confirmation] {
        for pair in &mut series.rounds {
            for (k, f) in pair.b.iter_mut().flat_map(|w| &mut w.frames).enumerate() {
                f.target_sequence = 2 * k as u64 + 1;
                f.flip_sequence = f.target_sequence + 1;
                f.flip_ns = f.flip_sequence * 100 + 20;
                f.input_ns = f.flip_ns - 20;
            }
        }
    }
    let r = compute(&d).unwrap();
    assert_eq!(r["experiment"]["rounds"][0]["missed_ratio_delta"], 0.5);
    assert_eq!(r["findings"][2], "regression");
    assert_eq!(r["budget_failure"], false);
    assert_eq!(r["exit"], 1);
    d.plan.missed_tolerance = 0.5;
    assert_eq!(compute(&d).unwrap()["findings"][2], "equivalent");
    d.plan.missed_tolerance = 0.01;
    for pair in &mut d.confirmation.rounds {
        std::mem::swap(&mut pair.a, &mut pair.b);
    }
    assert_eq!(compute(&d).unwrap()["findings"][2], "inconclusive");
    for pair in &mut d.experiment.rounds {
        std::mem::swap(&mut pair.a, &mut pair.b);
    }
    let r = compute(&d).unwrap();
    assert_eq!(r["findings"][2], "improvement");
    assert_eq!(r["exit"], 1); // A faster display cannot erase a slower primary.
}
