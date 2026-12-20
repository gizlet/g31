//! Exercise the production coordinator without connecting to a board. The
//! matrix is deliberately reduced, the candidate ABI empty and the temporary
//! directory removed after each test. No package can qualify from this data.
use super::*;
use protocol::Adapter;
use std::cell::RefCell;

struct Lab {
    runs: PathBuf,
    matrix: Matrix,
    candidate: Candidate,
    calls: RefCell<Vec<String>>,
    fault: &'static str,
    policy: &'static str,
}
impl Drop for Lab {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.runs);
    }
}
impl Lab {
    fn new() -> Self {
        let mut matrix = Matrix::load().unwrap();
        matrix.tasks.retain(|(board, case), _| {
            board != "h700" && matches!(case.as_str(), "BUF-01" | "BO-LIFE" | "CACHE-08")
        });
        assert_eq!(matrix.tasks.len(), 6);
        // Parallel fixtures can share a process and a clock tick. Each Drop
        // must remove only the directory created by its own Lab.
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT_LAB: AtomicUsize = AtomicUsize::new(0);
        let parent = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
        fs::create_dir_all(&parent).unwrap();
        let id = NEXT_LAB.fetch_add(1, Ordering::Relaxed);
        let runs = unique(&parent, &format!("dispatch-{}-{id}", stamp().unwrap())).unwrap();
        let candidate = Candidate {
            digest: build::digest(b"in-memory"),
            abi: BTreeMap::new(),
            qualification: "development".into(),
        };
        Self {
            runs,
            matrix,
            candidate,
            calls: RefCell::new(vec![]),
            fault: "",
            policy: "cold",
        }
    }

    fn execute(&self, scope: Scope) -> Summary {
        let id = stamp().unwrap();
        self.calls.borrow_mut().clear();
        let root = folder(&self.runs, &self.candidate.digest).unwrap();
        let session = unique(&folder(&root, "campaigns").unwrap(), &id).unwrap();
        let round = Round {
            manifest: &session,
            adapter: self,
            id: &id,
            package: &session,
            matrix: &self.matrix,
            candidate: &self.candidate,
        };
        round
            .execute(
                scope,
                &self.runs,
                root,
                &session,
                BTreeMap::from([("h700".into(), "no hardware".into())]),
            )
            .unwrap()
    }

    fn root(&self) -> PathBuf {
        evidence(&self.runs, &self.candidate, &self.matrix).unwrap()
    }
    fn audit(&self) -> Report {
        let mut report = Report::default();
        report
            .evidence(&self.root(), &self.candidate, &self.matrix)
            .unwrap();
        report
    }
}

impl Adapter for Lab {
    fn verify_source(&self, _: &Path, _: &Candidate) -> Result<()> {
        ensure!(self.fault != "source", "source changed");
        Ok(())
    }
    fn verify_package(&self, _: &Path, _: &Candidate) -> Result<()> {
        ensure!(
            self.fault != "package" || self.calls.borrow().is_empty(),
            "package changed"
        );
        Ok(())
    }
    fn invoke(&self, r: &Value, dir: &Path, _: Duration) -> Result<u8> {
        let b = r["board"].as_str().unwrap();
        let write_json = |path: &str, v: Value| -> Result<String> {
            let bytes = serde_json::to_vec(&v)?;
            journal::write(&dir.join(path), &bytes)?;
            Ok(build::digest(&bytes))
        };
        let component = build::digest(b"fixture");
        if r["phase"] == "stage" {
            let board = &self.matrix.boards[b];
            let probe = write_json(
                "probe.json",
                json!({
                    "board":b,"soc":board.soc,"host":board.host,"native":board.native,
                    "model":"fixture","revision":"v1","panel":"test","source":"hardware","gpu":"mali-g31",
                    "render_node":"/dev/dri/renderD128","kernel_sha256":component,"dtb_sha256":component,
                    "image_sha256":component,"weston_sha256":component,"runtime_id":"r1-1234abcd",
                    "manifest_sha256":r["manifest_sha256"],"plan_sha256":r["plan_sha256"],"loaded":{}
                }),
            )?;
            let policy = if b == "r36s" { self.policy } else { "cold" };
            let id = if self.fault == "stage" && b == "r36s" {
                json!("old")
            } else {
                r["run_id"].clone()
            };
            write_json(
                "deployment.json",
                json!({"run_id":id,"manifest_sha256":r["manifest_sha256"],
                    "plan_sha256":r["plan_sha256"],"probe_sha256":probe,
                    "conditions":{"dependencies_sha256":component,"configuration_sha256":component,
                    "tools_sha256":component,"workloads_sha256":component,"power_sha256":component,
                    "thread_policy":"single","queue_policy":"fifo","cache_policy":policy,"device_mode":"stock"}
                }),
            )?;
            return Ok(0);
        }
        assert_eq!(r["phase"], "run");
        let case = r["case"].as_str().unwrap();
        let culprit = b == "r36max2" && case == "BUF-01";
        self.calls.borrow_mut().push(format!("{b}/{case}"));
        if culprit {
            match self.fault {
                "interrupt" => panic!("simulated interruption"),
                "exit" => return Ok(2),
                "transport" => bail!("lost worker"),
                _ => {}
            }
        }
        let fail = culprit && self.fault == "fail";
        let digest = write_json(
            "capture.json",
            json!({
                "board":b,"case":case,"mode":r["mode"],"source":"hardware",
                "result":if fail{"fail"}else{"pass"},"probe_sha256":r["probe_sha256"],
                "manifest_sha256":r["manifest_sha256"],"plan_sha256":r["plan_sha256"],
                "checks":[{"name":"test","expected":0,"observed":u8::from(fail)}]
            }),
        )?;
        let task = if culprit && self.fault == "receipt" {
            json!("unrelated")
        } else {
            r["task_sha256"].clone()
        };
        write_json(
            "receipt.json",
            json!({"run_id":r["run_id"],"task_sha256":task,
            "conditions_sha256":r["conditions_sha256"],"capture_sha256":digest}),
        )?;
        Ok(if culprit && self.fault == "contradiction" {
            2
        } else {
            u8::from(fail)
        })
    }
}

#[test]
fn failed_attempt_is_retained_until_a_unique_replacement_and_policy_is_bound() {
    let mut t = Lab::new();
    t.fault = "fail";
    let first = t.execute(Scope::Accept);
    assert!(first.failed);
    assert_eq!((first.attempted, first.reused), (6, 0));
    assert_eq!(t.audit().failures.len(), 1);
    t.fault = "";
    let second = t.execute(Scope::Test);
    assert_eq!((second.attempted, second.reused), (1, 5));
    assert_eq!(*t.calls.borrow(), ["r36max2/BUF-01"]);
    assert!(
        first
            .session
            .join("evidence/raw/r36max2/BUF-01.json")
            .exists()
    );
    assert!(t.audit().failures.is_empty());
    t.policy = "warm";
    let third = t.execute(Scope::Accept);
    assert_eq!((third.attempted, third.reused), (3, 3));
    assert!(t.calls.borrow().iter().all(|v| v.starts_with("r36s/")));
    fs::write(t.root().join("raw/r36s/BUF-01.json"), "{}").unwrap();
    let repaired = t.execute(Scope::Test);
    assert_eq!((repaired.attempted, repaired.reused), (1, 5));
}

#[test]
fn abort_is_incomplete_and_only_completed_cases_survive() {
    let mut t = Lab::new();
    t.fault = "interrupt";
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| t.execute(Scope::Test)));
    assert!(result.is_err());
    assert!(evidence(&t.runs, &t.candidate, &t.matrix).is_err());
    let stored = t.calls.borrow().len() - 1;
    assert!(stored > 0);
    t.fault = "";
    let resumed = t.execute(Scope::Test);
    assert_eq!(resumed.reused, stored);
    assert_eq!(resumed.attempted, 6 - stored);
    assert_eq!(t.audit().observations.len(), 6);
}

#[test]
fn stale_receipt_or_missing_capture_cannot_hide_or_block_other_boards() {
    for fault in ["receipt", "transport", "exit", "contradiction"] {
        let mut t = Lab::new();
        t.fault = fault;
        let first = t.execute(Scope::Accept);
        assert_eq!(first.errors.len(), 1);
        assert_eq!(first.attempted, 6);
        assert_eq!(t.audit().observations.len(), 5);
        t.fault = "";
        let resumed = t.execute(Scope::Accept);
        assert_eq!((resumed.attempted, resumed.reused), (1, 5));
    }
    let mut t = Lab::new();
    t.fault = "stage";
    let summary = t.execute(Scope::Test);
    assert!(summary.unavailable.contains_key("r36s"));
    assert_eq!(summary.attempted, 3);
    assert_eq!(t.audit().observations.len(), 3);
}

#[test]
fn three_scope_rehearsals_write_no_evidence_or_submission() {
    let mut t = Lab::new();
    t.matrix = Matrix::load().unwrap();
    for (scope, n) in [(Scope::Test, 201), (Scope::Bench, 9), (Scope::Accept, 210)] {
        let d = unique(&t.runs, &n.to_string()).unwrap();
        let r = simulation::rehearse(scope, &t.matrix, &t.candidate, &d).unwrap();
        assert_eq!(r.selected, n);
        assert!(r.simulation && !r.submitted);
        assert!(!d.join("evidence").exists());
        assert_eq!(package::files(&d).unwrap().len(), 1);
    }
}

#[test]
fn failure_is_preserved_across_other_scopes_and_transport_errors() {
    let mut t = Lab::new();
    t.fault = "fail";
    assert!(t.execute(Scope::Accept).failed);
    t.fault = "";
    let bench = t.execute(Scope::Bench);
    assert_eq!(bench.attempted, 0);
    assert_eq!(t.audit().failures.len(), 1);
    t.fault = "transport";
    assert_eq!(t.execute(Scope::Test).attempted, 1);
    assert_eq!(t.audit().failures.len(), 1);
    t.fault = "";
    assert_eq!(t.execute(Scope::Accept).attempted, 1);
    assert!(t.audit().failures.is_empty());
}

#[test]
fn offline_is_not_reuse_until_that_board_returns_with_exact_conditions() {
    let mut t = Lab::new();
    assert_eq!(t.execute(Scope::Accept).attempted, 6);
    t.fault = "stage";
    assert_eq!(t.execute(Scope::Test).reused, 3);
    assert_eq!(t.audit().observations.len(), 3);
    t.fault = "";
    let retry = t.execute(Scope::Test);
    assert_eq!((retry.reused, retry.attempted), (6, 0));
    t.fault = "stage";
    assert_eq!(t.execute(Scope::Test).reused, 3);
    t.fault = "";
    t.policy = "new";
    let retry = t.execute(Scope::Test);
    assert_eq!((retry.reused, retry.attempted), (3, 3));
}

#[test]
fn concurrent_coordinators_and_ambiguous_runner_flags_are_rejected() {
    let t = Lab::new();
    let g = lock(&t.runs).unwrap();
    assert!(lock(&t.runs).is_err());
    drop(g);
    assert!(lock(&t.runs).is_ok());
    for args in [
        vec!["--runner"],
        vec!["--simulate", "--runner", "/bin/echo"],
        vec!["/bin/echo"],
    ] {
        assert!(Mode::parse(&args.into_iter().map(String::from).collect::<Vec<_>>()).is_err());
    }
}

#[test]
fn a_pointer_to_an_older_policy_cannot_make_that_policy_current() {
    let mut t = Lab::new();
    let cold = t.execute(Scope::Test);
    t.policy = "warm";
    assert_eq!(t.execute(Scope::Test).reused, 3);
    let file = t.runs.join(&t.candidate.digest).join("current.json");
    let mut active: Value = strict::decode(&fs::read(&file).unwrap()).unwrap();
    active["last_seen"]["r36s"] = json!(cold.session.file_name().unwrap().to_str().unwrap());
    fs::write(file, serde_json::to_vec(&active).unwrap()).unwrap();
    let fresh = t.execute(Scope::Test);
    assert_eq!((fresh.attempted, fresh.reused), (3, 3));
}

#[test]
fn interrupt_during_failure_retry_then_narrower_scope_preserves_failure() {
    let mut t = Lab::new();
    t.fault = "fail";
    assert!(t.execute(Scope::Test).failed);
    t.fault = "interrupt";
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| t.execute(Scope::Test))).is_err()
    );
    t.fault = "";
    assert_eq!(t.execute(Scope::Bench).attempted, 0);
    assert_eq!(t.audit().failures.len(), 1);
    let final_run = t.execute(Scope::Accept);
    assert_eq!((final_run.attempted, final_run.reused), (1, 5));
    assert!(t.audit().failures.is_empty());
}

#[test]
fn changed_source_or_snapshot_invalidates_even_in_flight_passes() {
    for fault in ["source", "package"] {
        let mut t = Lab::new();
        t.fault = fault;
        let report = t.execute(Scope::Test);
        assert!(report.submitted && !report.errors.is_empty());
        assert!(evidence(&t.runs, &t.candidate, &t.matrix).is_err());
        t.fault = "";
        assert_eq!(t.execute(Scope::Test).attempted, 6);
    }
}

mod benchmark;

pub(super) mod roundtrip;
