use super::*;

// A complete on-disk fixture. It deliberately belongs to a development
// package and cannot be used as a real board result.
#[test]
fn performance_is_recomputed_from_checked_bytes_for_verdict_and_resume() {
    let mut f = Fixture::new("raw-trace");
    let device = build::digest(b"component");
    let pixels = build::digest(b"pixels");
    let source = build::digest(b"fixture group");
    let period = 17_000_000u64;
    let units = 450;
    let group = json!({"board":"r36s","revision":"V30","kernel_sha256":device,
        "common_runtime_sha256":source,"build_config_sha256":source,"threads":1,
        "queue_depth":2,"scenario_sha256":source,"tools_sha256":source,"display_mode":"kms",
        "refresh_ns":period,"cache":"warm","workload_sha256":source,
        "power_policy":"fixed","temperature_band":"matched"});
    let output = json!({"resolution":[640,480],"format":"RGBA8","samples":1,"quality":"native"});
    let plan = json!({"seed":17,"resamples":64,"confidence":0.95,"min_rounds":7,"min_frames":1800,
        "block_windows":1,"correlation_windows":1,"throughput":false,"max_relative_mad":0.1,
        "relative_tolerance":0.05,"p99_tolerance_ns":2,"missed_tolerance":0.01,
        "target_periods":1,"max_missed_ratio":0.01,"max_over_budget_ratio":0.01,
        "max_stall_periods":2,"max_repeats":0,"max_inflight":2,"max_peak_bytes":128,
        "max_p99_ns":80,"max_input_by_phase_ns":[25,25]});
    let timeline: Vec<_> = (0..4)
        .map(|i| [i * period * units, (i + 1) * period * units, units])
        .collect();
    let policy = serde_json::to_vec(&json!({"schema":1,"scenes":[{
        "case":"CPU-COMMAND","id":"test","conditions_sha256":build::digest(b"frozen"),"feature":"switch","unit":"ns_per_unit",
        "primary_limit":10.0,"timeline":timeline,"output":output,"plan":plan,"group":group,
        "baseline":{"kind":"first"}
    }]}))
    .unwrap();
    let base = f.root.join("raw/r36s/bench/CPU-COMMAND");
    fs::create_dir_all(&base).unwrap();
    fs::write(base.join("policy.json"), &policy).unwrap();
    let digest = build::digest(&policy);
    f.matrix.bench.policy_sha256 = digest.clone();
    f.matrix.digest = build::digest(b"pinned policy on development fixture");
    let mut probe: Value = strict::decode(&f.fresh()).unwrap();
    probe["plan_sha256"] = json!(f.matrix.digest);
    let bytes = serde_json::to_vec(&probe).unwrap();
    fs::write(f.root.join("raw/r36s/probe.json"), &bytes).unwrap();
    f.probe["sha256"] = json!(build::digest(&bytes));

    let arm = |enabled| {
        json!({"group":group,"driver_sha256":f.candidate.digest,"image_sha256":device,
        "feature":"switch","enabled":enabled})
    };
    let mut warmup = serde_json::Map::new();
    let mut slot = 0u64;
    let mut replay = |time: u64| {
        let start = slot * 2000;
        slot += 1;
        (0..4)
            .map(|w| {
                let frames = (1..=units)
                    .map(|i| {
                        let id = w * units + i + start;
                        json!({"work_ns":50,"peak_bytes":100,"inflight":1,"frame_id":id,
                    "target_sequence":id,"flip_sequence":id,"phase":id%2,
                    "input_ns":id*period,"flip_ns":id*period+20})
                    })
                    .collect::<Vec<_>>();
                json!({"start_ns":w*units*period,"end_ns":(w+1)*units*period,"units":units,
                "uncapped_ns":time,"image_sha256":pixels,"frames":frames})
            })
            .collect::<Vec<_>>()
    };
    let mut series = |name: &str| {
        let rounds = (0..7)
            .map(|i| {
                let id = format!("{name}{i}");
                warmup.insert(id.clone(), json!([120, 120]));
                let (order, a, b) = if i % 2 == 0 {
                    ("AB", replay(1000), replay(800))
                } else {
                    let b = replay(800);
                    ("BA", replay(1000), b)
                };
                json!({"id":id,"a":a,"b":b,"order":order})
            })
            .collect::<Vec<_>>();
        let controls = (0..7)
            .map(|i| {
                let id = format!("aa-{name}{i}");
                warmup.insert(id.clone(), json!([120, 120]));
                json!({"id":id,"arms":[replay(1000),replay(1000)]})
            })
            .collect::<Vec<_>>();
        let mut paired = json!({"aa":vec![[1000. / units as f64;2];7]});
        paired["rounds"] = Value::Array(rounds);
        (paired, Value::Array(controls))
    };
    let (experiment, initial) = series("e");
    let (confirmation, repeat) = series("c");
    let mut trial = json!({"schema":1,"board":"r36s","case":"CPU-COMMAND","probe_sha256":f.probe["sha256"],"id":"test","output":output,"warmup_frames":warmup,
        "controls":{"optimization":{"reference":arm(false)}},
        "optimization":{"schema":1,"comparison":"optimization","plan":plan,
        "reference":arm(false),"candidate":arm(true)}});
    // Move the large generated arrays into place without cloning the frames.
    trial["optimization"]["experiment"] = experiment;
    trial["optimization"]["confirmation"] = confirmation;
    trial["controls"]["optimization"]["experiment"] = initial;
    trial["controls"]["optimization"]["confirmation"] = repeat;
    let checkpoint = |id: u64| {
        json!({"frame_id":id,"submit_id":id,"input_ns":id*period,
        "flip_ns":id*period+20,"readback_sha256":pixels})
    };
    let mut item = f.capture.clone();
    item["mode"] = json!("benchmark");
    item["case"] = json!("CPU-COMMAND");
    item["plan_sha256"] = json!(f.matrix.digest);
    item["probe_sha256"] = f.probe["sha256"].clone();
    item["frames"] = json!([checkpoint(2450), checkpoint(2900)]);
    let install = |row: &mut Value, t: &Value| {
        let data = serde_json::to_vec(t).unwrap();
        fs::write(base.join("test.json"), &data).unwrap();
        row["performance"] = json!({"policy_sha256":digest,"conditions_sha256":build::digest(b"frozen"),"trials":[{"id":"test","sha256":build::digest(&data)}]});
    };
    let inspect = |row: &Value| f.assess(std::slice::from_ref(&f.probe), &[f.row(row)]);
    let action = || {
        f.preview(Scope::Bench, &[("r36s", &bytes)])
            .tasks
            .into_iter()
            .find(|task| task.board == "r36s" && task.case == "CPU-COMMAND")
            .unwrap()
            .action
    };
    install(&mut item, &trial);
    let run = |row: &Value| {
        crate::verdict::dispatch::roundtrip(&f.matrix, &f.candidate, &bytes, &base, row).unwrap()
    };
    assert_eq!(run(&item), Outcome::Pass);
    let good = inspect(&item);
    assert_eq!(
        good["cases"]["r36s"]["CPU-COMMAND"], "pass",
        "{:?}",
        good["benchmarks"]
    );
    assert!(matches!(action(), Action::Reuse { .. }));
    fs::write(base.join("test.json"), b"{}").unwrap();
    assert_eq!(
        action(),
        Action::Run {
            reason: Reason::Incomplete
        }
    );
    install(&mut item, &trial);
    item["frames"][0]["flip_ns"] = json!(2450 * period + 21);
    assert_eq!(inspect(&item)["passed"], 0);
    item["frames"][0] = checkpoint(2450);
    // Keep all digests valid. A capture's asserted pass does not decide a regression.
    for series in ["experiment", "confirmation"] {
        for pair in trial["optimization"][series]["rounds"]
            .as_array_mut()
            .unwrap()
        {
            for window in pair["b"].as_array_mut().unwrap() {
                window["uncapped_ns"] = json!(1250);
            }
        }
    }
    install(&mut item, &trial);
    // An interrupted coordinator still has verifiable regression data.
    let mut interrupted = item.clone();
    interrupted["result"] = json!("incomplete");
    assert_eq!(run(&interrupted), Outcome::Fail);
    let failed = inspect(&item);
    assert_eq!(failed["cases"]["r36s"]["CPU-COMMAND"], "fail");
    assert_eq!(
        failed["benchmarks"][0]["analyses"][0]["findings"][0],
        "regression"
    );
    assert_eq!(
        action(),
        Action::Run {
            reason: Reason::Failed
        }
    );
    trial["optimization"]["plan"]["relative_tolerance"] = json!(0.5);
    install(&mut item, &trial);
    assert_eq!(inspect(&item)["cases"]["r36s"]["CPU-COMMAND"], "incomplete");
}
