//! Isolate the checkpoint transport. These synthetic files never reach a
//! performance verdict or represent measured hardware work.
use super::*;
use std::os::unix::fs::symlink;

const BOARD: &str = "r36s";
const CASE: &str = "CPU-COMMAND";
const POLICY: &[u8] = br#"{"fixture":"reviewed"}"#;
const TRACE: &[u8] = br#"{"trial":"offline"}"#;
fn task() -> Task {
    Task {
        board: BOARD.into(),
        case: CASE.into(),
        mode: "benchmark".into(),
        probe_sha256: Some(build::digest(b"{}")),
        task_sha256: Some(build::digest(b"fixture")),
        action: Action::Run {
            reason: Reason::Failed,
        },
    }
}
fn session(lab: &Lab, id: &str) -> Journal {
    let session = unique(&lab.runs, id).unwrap();
    let live = BTreeMap::from([(
        BOARD.to_owned(),
        Live {
            probe: b"{}".to_vec(),
            conditions: build::digest(b"conditions"),
        },
    )]);
    let checkpoint = Journal::create(
        lab.runs.clone(),
        id,
        &session,
        &lab.matrix,
        &lab.candidate,
        &live,
        None,
    )
    .unwrap();
    checkpoint.start().unwrap();
    checkpoint
}
fn data(id: &str) -> Value {
    json!({
      "board":BOARD,"case":CASE,"mode":"benchmark","source":"hardware",
      "result":"pass","probe_sha256":task().probe_sha256,
      "manifest_sha256":build::digest(b"fixture"),"plan_sha256":build::digest(b"matrix"),
      "checks":[{"name":"fixture","expected":0,"observed":0}],
      "performance":{"policy_sha256":build::digest(POLICY),"conditions_sha256":build::digest(b"conditions"),
          "trials":[{"id":id,"sha256":build::digest(TRACE)}]}
    })
}
fn stage(path: &Path, id: &str) -> PathBuf {
    let dir = unique(&unique(path, "bench").unwrap(), CASE).unwrap();
    journal::write(&dir.join("policy.json"), POLICY).unwrap();
    journal::write(&dir.join(format!("{id}.json")), TRACE).unwrap();
    journal::write(&dir.join("unrelated.json"), b"ignore").unwrap();
    dir
}
fn save(journal: &mut Journal, source: &Path, item: &Value) -> Result<()> {
    let bytes = serde_json::to_vec(item)?;
    let capture = strict::decode(&bytes)?;
    journal.save(&task(), &bytes, &capture, source)
}

#[test]
fn a_carried_failure_keeps_its_exact_policy_and_trials_until_a_valid_retry() {
    let lab = Lab::new();
    let original = unique(&lab.runs, "original").unwrap();
    let id = "run-A_1";
    let artifacts = stage(&original, id);
    let mut initial = session(&lab, "1");
    let mut partial = data(id);
    // A verified budget failure can occur in a partial capture.
    partial["result"] = json!("incomplete");
    save(&mut initial, &original, &partial).unwrap();
    let first = initial.evidence.join("raw").join(BOARD);
    fs::write(artifacts.join("policy.json"), b"modified").unwrap();
    assert_eq!(
        protocol::bench_file(&first, CASE, "policy.json").unwrap(),
        POLICY
    );
    assert!(protocol::bench_file(&first, CASE, "unrelated.json").is_err());

    let mut next = session(&lab, "2");
    next.carry_failure(&task(), &initial.evidence).unwrap();
    assert!(next.retry(&task()));
    let raw = next.evidence.join("raw").join(BOARD);
    let index = next.evidence.join("index.json");
    let before = fs::read(&index).unwrap();
    let replacement = unique(&lab.runs, "replacement").unwrap();
    let dir = stage(&replacement, "next");
    let item = data("next");
    for leaf in ["next.json", "policy.json"] {
        let file = dir.join(leaf);
        let bytes = fs::read(&file).unwrap();
        fs::write(&file, b"changed after collection").unwrap();
        assert!(save(&mut next, &replacement, &item).is_err());
        fs::remove_file(&file).unwrap();
        assert!(save(&mut next, &replacement, &item).is_err());
        let outside = dir.join("other");
        fs::write(&outside, &bytes).unwrap();
        symlink(&outside, &file).unwrap();
        assert!(save(&mut next, &replacement, &item).is_err());
        fs::remove_file(&file).unwrap();
        fs::write(&file, bytes).unwrap();
        assert!(next.retry(&task()));
        assert_eq!(fs::read(&index).unwrap(), before);
        assert_eq!(
            protocol::bench_file(&raw, CASE, "run-A_1.json").unwrap(),
            TRACE
        );
        assert_eq!(
            protocol::bench_file(&raw, CASE, "policy.json").unwrap(),
            POLICY
        );
    }
    save(&mut next, &replacement, &item).unwrap();
    assert!(!next.retry(&task()));
    assert!(protocol::bench_file(&raw, CASE, "run-A_1.json").is_err());
    assert_eq!(
        protocol::bench_file(&raw, CASE, "next.json").unwrap(),
        TRACE
    );
    assert_eq!(
        protocol::bench_file(&raw, CASE, "policy.json").unwrap(),
        POLICY
    );
    let idx: Index = strict::decode(&fs::read(index).unwrap()).unwrap();
    assert_eq!(idx.records.len(), 1);
    assert_eq!(
        idx.records[0].sha256,
        build::digest(&serde_json::to_vec(&item).unwrap())
    );
}

#[test]
fn direct_or_unique_check_failures_do_not_depend_on_optional_files() {
    let lab = Lab::new();
    for id in ["1", "2"] {
        let mut checkpoint = session(&lab, id);
        let mut value = data("missing");
        if id == "1" {
            value["result"] = json!("fail");
        } else {
            value["checks"][0]["observed"] = json!(1);
        }
        save(&mut checkpoint, &lab.runs, &value).unwrap();
        let dir = checkpoint.evidence.join("raw").join(BOARD);
        assert!(!dir.join("bench").exists());
        assert!(dir.join(format!("{CASE}.json")).is_file());
    }
}

#[test]
fn checkpoint_material_must_be_regular_case_local_and_bounded() {
    let lab = Lab::new();
    let origin = unique(&lab.runs, "new").unwrap();
    let dir = stage(&origin, "x");
    for bad in [
        "../x.json",
        "./x.json",
        "x.txt",
        "1.2.json",
        ".json",
        "!x.json",
        "Y/X.json",
    ] {
        assert!(protocol::bench_file(&origin, CASE, bad).is_err());
    }
    assert!(protocol::bench_file(&origin, "END-TO-END", "x.json").is_err());
    let file = dir.join("x.json");
    fs::File::options()
        .write(true)
        .open(&file)
        .unwrap()
        .set_len(performance::MAX_BYTES + 1)
        .unwrap();
    assert!(protocol::bench_file(&origin, CASE, "x.json").is_err());
    let other = origin.join("other");
    fs::rename(&dir, &other).unwrap();
    symlink(&other, &dir).unwrap();
    assert!(protocol::bench_file(&origin, CASE, "policy.json").is_err());
}
