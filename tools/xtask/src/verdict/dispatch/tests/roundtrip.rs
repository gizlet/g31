//! Round-trip the exact raw traces from the offline benchmark fixture
//! through the runner protocol, then audit the independent checkpoint.
use super::*;

struct Replay<'a> {
    material: &'a Path,
    capture: &'a Value,
}
impl Adapter for Replay<'_> {
    fn verify_source(&self, _: &Path, _: &Candidate) -> Result<()> {
        unreachable!()
    }
    fn verify_package(&self, _: &Path, _: &Candidate) -> Result<()> {
        unreachable!()
    }
    fn invoke(&self, r: &Value, dir: &Path, _: Duration) -> Result<u8> {
        let case = r["case"].as_str().unwrap();
        let destination = unique(&unique(dir, "bench")?, case)?;
        for (name, _) in performance::files(&self.capture["performance"])? {
            fs::copy(self.material.join(&name), destination.join(name))?;
        }
        let bytes = serde_json::to_vec(self.capture)?;
        journal::write(&dir.join("capture.json"), &bytes)?;
        let receipt = json!({"run_id":r["run_id"],"task_sha256":r["task_sha256"],
          "conditions_sha256":r["conditions_sha256"],"capture_sha256":build::digest(&bytes)});
        journal::write(&dir.join("receipt.json"), &serde_json::to_vec(&receipt)?)?;
        Ok(if self.capture["result"] == "incomplete" {
            2
        } else {
            0
        })
    }
}

pub(in crate::verdict) fn roundtrip(
    matrix: &Matrix,
    candidate: &Candidate,
    probe: &[u8],
    material: &Path,
    capture: &Value,
) -> Result<Outcome> {
    let tmp = Lab::new();
    let session = unique(&tmp.runs, "session")?;
    let attempt = unique(&tmp.runs, "attempt")?;
    let adapter = Replay { material, capture };
    let runner = Round {
        manifest: &session,
        adapter: &adapter,
        id: "42",
        package: &session,
        matrix,
        candidate,
    };
    let board = capture["board"].as_str().unwrap();
    let case = capture["case"].as_str().unwrap();
    let input = Live {
        probe: probe.to_vec(),
        conditions: build::digest(b"frozen"),
    };
    let pin = build::digest(probe);
    let mut task = Task {
        board: board.into(),
        case: case.into(),
        mode: "benchmark".into(),
        action: Action::Run {
            reason: Reason::Incomplete,
        },
        task_sha256: Some(plan::identity(
            &candidate.digest,
            &matrix.digest,
            board,
            case,
            "benchmark",
            &pin,
        )),
        probe_sha256: Some(pin),
    };
    bind(&mut task, &input.conditions, false)?;
    let (bytes, raw, outcome) = runner.collect(&attempt, &task, &input)?;
    let mut journal = Journal::create(
        tmp.runs.clone(),
        "42",
        &session,
        matrix,
        candidate,
        &BTreeMap::from([(board.into(), input)]),
        None,
    )?;
    journal.start()?;
    journal.save(&task, &bytes, &raw, &attempt)?;
    fs::remove_dir_all(&attempt)?;
    let mut report = Report::default();
    report.evidence(&journal.evidence, candidate, matrix)?;
    let verdict = match report.observations.get(&(task.board, task.case)) {
        Some(Observation::Pass { .. }) => Outcome::Pass,
        Some(Observation::Fail) => Outcome::Fail,
        None => Outcome::Incomplete,
    };
    assert_eq!(outcome, verdict);
    Ok(outcome)
}
