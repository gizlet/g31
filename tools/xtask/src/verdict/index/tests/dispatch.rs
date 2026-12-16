//! Use the verdict's own temporary index fixtures and typed observations.
//! A synthetic fixture belongs here only. It never reaches runs/evidence.
use super::*;
use crate::verdict::plan::{self, Action, Draft, Reason, Scope};

impl Fixture {
    fn preview(&self, scope: Scope, probes: &[(&str, &[u8])]) -> Draft {
        plan::plan(scope, &self.matrix, &self.candidate, &self.root, probes).unwrap()
    }
    fn fresh(&self) -> Vec<u8> {
        fs::read(self.root.join("raw/r36s/probe.json")).unwrap()
    }
}
fn select<'a>(draft: &'a Draft, case: &str) -> &'a plan::Task {
    draft
        .tasks
        .iter()
        .find(|t| t.board == "r36s" && t.case == case)
        .unwrap()
}

#[test]
fn scopes_partition_the_matrix_and_never_change_identity() {
    let f = Fixture::new("scope");
    let fresh = f.fresh();
    let current = [("r36s", fresh.as_slice())];
    let all = f.preview(Scope::Accept, &current);
    let tests = f.preview(Scope::Test, &current);
    let bench = f.preview(Scope::Bench, &current);
    assert_eq!(
        (all.tasks.len(), tests.tasks.len(), bench.tasks.len()),
        (210, 201, 9)
    );
    let mut ids = BTreeSet::new();
    for task in tests.tasks.iter().chain(&bench.tasks) {
        let key = (&task.board, &task.case, &task.mode);
        assert!(ids.insert(key));
        let other = all
            .tasks
            .iter()
            .find(|t| (&t.board, &t.case, &t.mode) == key)
            .unwrap();
        assert_eq!(task.task_sha256, other.task_sha256);
        assert_eq!(task.task_sha256.is_some(), task.board == "r36s");
    }
    assert_eq!(ids.len(), all.tasks.len());
    assert!(bench.tasks.iter().all(|t| t.mode == "benchmark"));
    assert!(tests.tasks.iter().all(|t| t.mode != "benchmark"));
    let digests = all
        .tasks
        .iter()
        .filter_map(|t| t.task_sha256.as_deref())
        .collect::<BTreeSet<_>>();
    assert_eq!(digests.len(), 69);
    assert!(digests.into_iter().all(hash));
}

#[test]
fn only_an_independent_exact_current_probe_can_reuse_a_pass() {
    let f = Fixture::new("identity");
    let row = f.row(&f.capture);
    f.assess(std::slice::from_ref(&f.probe), std::slice::from_ref(&row));
    let raw = f.fresh();
    let exact = [("r36s", raw.as_slice())];
    let good = f.preview(Scope::Test, &exact);
    let task = select(&good, "BUF-01");
    assert_eq!(
        task.action,
        Action::Reuse {
            capture_sha256: row["sha256"].as_str().unwrap().into()
        }
    );
    assert_eq!(task.probe_sha256.as_deref(), f.probe["sha256"].as_str());
    assert_eq!(
        select(&good, "OBJ-02").action,
        Action::Run {
            reason: Reason::Incomplete
        }
    );
    // Missing probes, repeated references, and duplicate keys are not identities.
    let duplicate = format!(
        r#"{{"bo\u0061rd":"r36s",{}"#,
        &std::str::from_utf8(&raw).unwrap()[1..]
    );
    for probes in [
        vec![],
        vec![exact[0], exact[0]],
        vec![("r36s", duplicate.as_bytes())],
    ] {
        let absent = f.preview(Scope::Accept, &probes);
        let task = select(&absent, "BUF-01");
        assert_eq!(task.action, Action::NeedProbe);
        assert!(task.task_sha256.is_none() && task.probe_sha256.is_none());
    }
    let value: Value = serde_json::from_slice(&raw).unwrap();
    for (field, changed) in [
        ("panel", json!("B")),
        ("revision", json!("V31")),
        ("kernel_sha256", json!(build::digest(b"other"))),
        ("runtime_id", json!("r1-fedcba98")),
        ("weston_sha256", json!(build::digest(b"new"))),
    ] {
        let mut new = value.clone();
        new[field] = changed;
        let next = f.preview(
            Scope::Accept,
            &[("r36s", &serde_json::to_vec(&new).unwrap())],
        );
        let task2 = select(&next, "BUF-01");
        assert_eq!(
            task2.action,
            Action::Run {
                reason: Reason::ProbeChanged
            }
        );
        assert_ne!(task2.task_sha256, task.task_sha256);
    }
    for (field, changed) in [
        ("source", json!("simulation")),
        ("board", json!("r36max2")),
        ("native", json!([0, 0])),
        ("manifest_sha256", json!(build::digest(b"wrong"))),
        ("plan_sha256", json!(build::digest(b"wrong"))),
        (
            "loaded",
            json!({"wrong":{"sha256":"bad","build_id":"wrong"}}),
        ),
    ] {
        let mut invalid = value.clone();
        invalid[field] = changed;
        let next = f.preview(
            Scope::Accept,
            &[("r36s", &serde_json::to_vec(&invalid).unwrap())],
        );
        assert_eq!(select(&next, "BUF-01").action, Action::NeedProbe);
    }
}

#[test]
fn stale_corrupt_or_ambiguous_records_do_not_hide_independent_work() {
    let f = Fixture::new("partial");
    let current = f.fresh();
    let preview = || f.preview(Scope::Test, &[("r36s", &current)]);
    let mut other = f.capture.clone();
    other["case"] = json!("OBJ-02");
    let probes = std::slice::from_ref(&f.probe);
    let first = f.row(&f.capture);
    let second = f.row(&other);
    f.assess(probes, &[first.clone(), first.clone(), second.clone()]);
    let p = preview();
    assert_eq!(
        select(&p, "BUF-01").action,
        Action::Run {
            reason: Reason::Incomplete
        }
    );
    assert!(matches!(select(&p, "OBJ-02").action, Action::Reuse { .. }));
    let mut fail = f.capture.clone();
    fail["checks"][0]["observed"] = json!(0);
    f.assess(probes, &[f.row(&fail), second.clone()]);
    assert_eq!(
        select(&preview(), "BUF-01").action,
        Action::Run {
            reason: Reason::Failed
        }
    );
    f.assess(probes, &[f.row(&f.capture), second]);
    assert!(matches!(
        select(&preview(), "BUF-01").action,
        Action::Reuse { .. }
    ));
    fs::write(f.root.join("raw/r36s/BUF-01.json"), b"{}").unwrap();
    assert_eq!(
        select(&preview(), "BUF-01").action,
        Action::Run {
            reason: Reason::Incomplete
        }
    );
    let index = f.root.join("index.json");
    let good: Value = strict::decode(&fs::read(&index).unwrap()).unwrap();
    for field in ["manifest_sha256", "plan_sha256"] {
        let mut wrong = good.clone();
        wrong[field] = json!(build::digest(b"foreign"));
        fs::write(&index, serde_json::to_vec(&wrong).unwrap()).unwrap();
        let rejected = preview();
        assert!(
            !rejected
                .tasks
                .iter()
                .any(|t| matches!(t.action, Action::Reuse { .. }))
        );
        assert!(
            rejected
                .diagnostics
                .iter()
                .any(|s| s.contains("another plan or candidate"))
        );
    }
}

#[test]
#[cfg(unix)]
fn late_directory_error_cannot_leak_a_preliminary_pass() {
    let f = Fixture::new("late-error");
    f.assess(std::slice::from_ref(&f.probe), &[f.row(&f.capture)]);
    std::os::unix::fs::symlink("index.json", f.root.join("unreadable-link")).unwrap();
    let p = f.preview(Scope::Test, &[("r36s", &f.fresh())]);
    assert_eq!(
        select(&p, "BUF-01").action,
        Action::Run {
            reason: Reason::Incomplete
        }
    );
    assert!(
        p.diagnostics
            .iter()
            .any(|s| s.contains("unexpected file type"))
    );
}

#[test]
fn an_absent_package_is_not_a_candidate() {
    let f = Fixture::new("no-package");
    assert!(
        plan::draft(
            Scope::Bench,
            &f.root.join("graphics.json"),
            &f.candidate.digest,
            &f.root,
            &[]
        )
        .is_err()
    );
}

#[test]
fn summary_pairs_cannot_qualify_or_hide_a_measured_failure() {
    let mut f = Fixture::new("bench-resume");
    let digest = build::digest(b"benchmark policy fixture");
    f.matrix.bench.policy_sha256 = digest.clone();
    // This is a different synthetic matrix, including its fixture probe.
    f.matrix.digest = build::digest(b"pinned benchmark matrix fixture");
    let path = f.root.join("raw/r36s/probe.json");
    let mut current: Value = strict::decode(&f.fresh()).unwrap();
    current["plan_sha256"] = json!(f.matrix.digest);
    let bytes = serde_json::to_vec(&current).unwrap();
    fs::write(path, &bytes).unwrap();
    f.probe["sha256"] = json!(build::digest(&bytes));
    let mut item = f.capture.clone();
    item["case"] = json!("CPU-COMMAND");
    item["mode"] = json!("benchmark");
    item["plan_sha256"] = json!(f.matrix.digest);
    item["probe_sha256"] = f.probe["sha256"].clone();
    let frame = |id: u64| {
        json!({"frame_id":id,"submit_id":id,"input_ns":id*10,
                              "flip_ns":id*10+1,"readback_sha256":build::digest(b"pixels")})
    };
    item["frames"] = json!([frame(1), frame(2)]);
    let pairs = vec![[0.5, 0.5]; f.matrix.bench.minimum_pairs];
    item["performance"] =
        json!({"policy_sha256":digest,"aa":pairs,"ab":pairs,"confirmation":pairs});
    let preview = |capture: &Value| {
        f.assess(std::slice::from_ref(&f.probe), &[f.row(capture)]);
        f.preview(Scope::Bench, &[("r36s", &bytes)])
    };
    for ab in [[0.5, 0.5], [1., 1000.]] {
        item["performance"]["ab"] = json!(vec![ab; 7]);
        assert_eq!(
            select(&preview(&item), "CPU-COMMAND").action,
            Action::Run {
                reason: Reason::Incomplete
            }
        );
    }
    let mut failed = item.clone();
    failed["checks"][0]["observed"] = json!(0);
    failed["performance"] = json!({"malformed":"independent failure"});
    assert_eq!(
        select(&preview(&failed), "CPU-COMMAND").action,
        Action::Run {
            reason: Reason::Failed
        }
    );
    for k in ["aa", "ab", "confirmation", "policy_sha256"] {
        let mut wrong = item.clone();
        if k == "policy_sha256" {
            wrong["performance"][k] = json!(build::digest(b"different"));
        } else {
            wrong["performance"][k].as_array_mut().unwrap().pop();
        }
        assert_eq!(
            select(&preview(&wrong), "CPU-COMMAND").action,
            Action::Run {
                reason: Reason::Incomplete
            }
        );
    }
}

#[test]
fn current_probe_is_scoped_to_its_board_and_must_match_raw_bytes() {
    let f = Fixture::new("raw-identity");
    f.assess(std::slice::from_ref(&f.probe), &[f.row(&f.capture)]);
    let raw = f.fresh();
    let mut other: Value = strict::decode(&raw).unwrap();
    other["board"] = json!("r36max2");
    other["native"] = json!([1024, 768]);
    let data = serde_json::to_vec(&other).unwrap();
    let current = [("r36max2", data.as_slice()), ("r36s", raw.as_slice())];
    let preview = f.preview(Scope::Accept, &current);
    assert!(matches!(
        select(&preview, "BUF-01").action,
        Action::Reuse { .. }
    ));
    let task = preview
        .tasks
        .iter()
        .find(|t| t.case == "BUF-01" && t.board == "r36max2")
        .unwrap();
    assert_eq!(
        task.action,
        Action::Run {
            reason: Reason::Incomplete
        }
    );
    assert_ne!(task.task_sha256, select(&preview, "BUF-01").task_sha256);
    let reversed = f.preview(Scope::Accept, &[current[1], current[0]]);
    assert_eq!(
        serde_json::to_value(&preview).unwrap(),
        serde_json::to_value(reversed).unwrap()
    );
    let mut changed = raw.clone();
    changed.push(b'\n');
    let shifted = f.preview(Scope::Accept, &[("r36s", &changed)]);
    assert_eq!(
        select(&shifted, "BUF-01").action,
        Action::Run {
            reason: Reason::ProbeChanged
        }
    );
    let missing = f.preview(Scope::Accept, &[]);
    assert_eq!(select(&missing, "BUF-01").action, Action::NeedProbe);
}

#[test]
fn retry_must_replace_the_unique_record_and_capture_together() {
    let f = Fixture::new("dispatch-retry");
    let bytes = f.fresh();
    let probe = std::slice::from_ref(&f.probe);
    let read = || f.preview(Scope::Test, &[("r36s", &bytes)]);
    let decide = |records: &[Value]| {
        f.assess(probe, records);
        read()
    };
    let mut failed = f.capture.clone();
    failed["result"] = json!("incomplete");
    failed["checks"][0]["observed"] = json!(0);
    let pass = f.row(&f.capture);
    let first = decide(std::slice::from_ref(&pass));
    let key = select(&first, "BUF-01").task_sha256.clone();
    assert!(matches!(
        select(&first, "BUF-01").action,
        Action::Reuse { .. }
    ));

    // The old index now points at the replaced file. Neither its pass
    // nor a failure in unmatched bytes can determine a new observation.
    let fail = f.row(&failed);
    let missing = Action::Run {
        reason: Reason::Incomplete,
    };
    assert_eq!(select(&read(), "BUF-01").action, missing);
    let rerun = Action::Run {
        reason: Reason::Failed,
    };
    for rows in [
        vec![fail.clone()],
        vec![pass.clone(), fail.clone()],
        vec![fail.clone(), pass.clone()],
    ] {
        let p = decide(&rows);
        assert_eq!(select(&p, "BUF-01").action, rerun);
        assert_eq!(select(&p, "BUF-01").task_sha256, key);
    }

    // A later successful run still has the same task identity. A stale
    // duplicate blocks reuse even when only the fresh pass bytes survive.
    let mut retry = f.capture.clone();
    retry["checks"][0]["name"] = json!("new-check");
    let latest = f.row(&retry);
    assert_ne!(pass["sha256"], latest["sha256"]);
    for rows in [
        vec![fail.clone(), latest.clone()],
        vec![latest.clone(), fail],
    ] {
        assert_eq!(select(&decide(&rows), "BUF-01").action, missing);
    }
    let p = decide(std::slice::from_ref(&latest));
    let t = select(&p, "BUF-01");
    assert_eq!(t.task_sha256, key);
    assert_eq!(
        t.action,
        Action::Reuse {
            capture_sha256: latest["sha256"].as_str().unwrap().into()
        }
    );
    fs::remove_file(f.root.join("raw/r36s/BUF-01.json")).unwrap();
    assert_eq!(select(&read(), "BUF-01").action, missing);
}

#[test]
fn board_switch_revalidates_every_case_before_its_first_reuse() {
    let f = Fixture::new("dispatch-board");
    let old = f.fresh();
    let mut other = f.capture.clone();
    other["case"] = json!("OBJ-02");
    let rows = [f.row(&f.capture), f.row(&other)];
    f.assess(std::slice::from_ref(&f.probe), &rows);
    let mut probe: Value = strict::decode(&old).unwrap();
    probe["image_sha256"] = json!(build::digest(b"new-image"));
    let fresh = serde_json::to_vec(&probe).unwrap();
    let read = || f.preview(Scope::Test, &[("r36s", &fresh)]);
    let stale = read();
    for id in ["BUF-01", "OBJ-02"] {
        assert_eq!(
            select(&stale, id).action,
            Action::Run {
                reason: Reason::ProbeChanged
            }
        );
    }

    // Installing a replacement probe does not migrate other captures.
    let pin = build::digest(&fresh);
    fs::write(f.root.join("raw/r36s/probe.json"), &fresh).unwrap();
    let new = json!({"board":"r36s","sha256":pin});
    other["probe_sha256"] = json!(pin);
    let rows = [rows[0].clone(), f.row(&other)];
    f.assess(std::slice::from_ref(&new), &rows);
    let p = read();
    assert!(matches!(select(&p, "OBJ-02").action, Action::Reuse { .. }));
    assert_eq!(
        select(&p, "BUF-01").action,
        Action::Run {
            reason: Reason::Incomplete
        }
    );
    f.assess(&[new.clone(), new], &rows);
    assert!(
        !read()
            .tasks
            .iter()
            .any(|t| matches!(t.action, Action::Reuse { .. }))
    );
}

#[test]
fn unverified_or_mismatched_failures_never_decide_another_case() {
    let f = Fixture::new("dispatch-scope");
    let raw = f.fresh();
    let mut failed = f.capture.clone();
    failed["result"] = json!("fail");
    let verdict = |capture: &Value| {
        let row = f.row(capture);
        f.assess(std::slice::from_ref(&f.probe), &[row]);
        f.preview(Scope::Test, &[("r36s", &raw)])
    };
    let missing = Action::Run {
        reason: Reason::Incomplete,
    };
    for (key, value) in [
        ("probe_sha256", build::digest(b"wrong board")),
        ("mode", "gles32_wayland".into()),
        ("source", "simulation".into()),
    ] {
        let mut wrong = failed.clone();
        wrong[key] = json!(value);
        assert_eq!(select(&verdict(&wrong), "BUF-01").action, missing);
    }
    assert_eq!(
        select(&verdict(&failed), "BUF-01").action,
        Action::Run {
            reason: Reason::Failed
        }
    );
    let p = f.preview(Scope::Test, &[]);
    assert_eq!(select(&p, "BUF-01").action, Action::NeedProbe);
    assert!(
        p.diagnostics
            .iter()
            .any(|s| s.contains("r36s/BUF-01: previous failure"))
    );
}

mod benchmark;
