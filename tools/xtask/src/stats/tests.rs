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
