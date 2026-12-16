//! Read-only preview of a resume decision. This module never admits evidence
//! or dispatches work. The caller supplies the selected candidate's digest
//! and independent, current board observations, not historical probe files.
use super::*;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Scope {
    Accept,
    Test,
    Bench,
}

impl Scope {
    pub(super) fn includes(self, mode: &str) -> bool {
        match self {
            Self::Accept => true,
            Self::Test => mode != "benchmark",
            Self::Bench => mode == "benchmark",
        }
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct Draft {
    pub command: Scope,
    pub manifest_sha256: String,
    pub plan_sha256: String,
    pub tasks: Vec<Task>,
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct Task {
    pub board: String,
    pub case: String,
    pub mode: String,
    pub probe_sha256: Option<String>,
    pub task_sha256: Option<String>,
    #[serde(flatten)]
    pub action: Action,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
#[serde(tag = "action", rename_all = "snake_case")]
pub(crate) enum Action {
    NeedProbe,
    Reuse { capture_sha256: String },
    Run { reason: Reason },
}

#[derive(Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Reason {
    Failed,
    Incomplete,
    ProbeChanged,
    ConditionsChanged,
}

// The selection command and previous result are not inputs: accept must
// derive the same key as test or bench for an identical work item.
pub(super) fn identity(
    manifest: &str,
    plan: &str,
    board: &str,
    case: &str,
    mode: &str,
    probe: &str,
) -> String {
    let mut h = Sha256::new();
    h.update(b"g31.task.v1");
    for field in [manifest, plan, board, case, mode, probe] {
        h.update((field.len() as u64).to_le_bytes());
        h.update(field.as_bytes());
    }
    format!("{:x}", h.finalize())
}

fn probe_digest(
    board: &Board,
    probes: &[(&str, &[u8])],
    candidate: &Candidate,
    matrix: &Matrix,
) -> Result<String> {
    let mut matching = probes
        .iter()
        .filter_map(|&(id, data)| (id == board.id).then_some(data));
    let bytes = matching.next().context("missing current probe")?;
    ensure!(matching.next().is_none(), "duplicate current probe");
    check_probe(&strict::decode(bytes)?, board, candidate, matrix)?;
    Ok(build::digest(bytes))
}

#[cfg(test)]
pub(crate) fn draft(
    scope: Scope,
    manifest: &Path,
    expected_manifest_sha256: &str,
    runs: &Path,
    probes: &[(&str, &[u8])],
) -> Result<Draft> {
    let matrix = Matrix::load()?;
    let candidate = Candidate::load(manifest)?;
    ensure!(
        candidate.digest == expected_manifest_sha256,
        "staged candidate changed"
    );
    ensure!(!runs.is_symlink(), "symlinked runs directory");
    plan(scope, &matrix, &candidate, &runs.join("evidence"), probes)
}

pub(super) fn plan(
    scope: Scope,
    matrix: &Matrix,
    candidate: &Candidate,
    evidence: &Path,
    probes: &[(&str, &[u8])],
) -> Result<Draft> {
    ensure!(
        probes.iter().all(|(id, _)| matrix.boards.contains_key(*id)),
        "undeclared probe board"
    );
    let mut diagnostics = matrix.missing.clone();
    if candidate.qualification != "candidate" {
        diagnostics.push("package has no release candidate designation".into());
    }
    let mut report = Report::default();
    // Inspect the entire index before selecting a subset. In particular,
    // duplicate logs and mismatched recovery generations invalidate passes.
    if let Err(e) = report.evidence(evidence, candidate, matrix) {
        // Directory traversal can fail after individual checks passed.
        // Never reuse an observation from an unfinished audit.
        diagnostics.push(format!("evidence: {e:#}"));
        report
            .observations
            .retain(|_, o| matches!(o, Observation::Fail));
    }
    diagnostics.extend(report.incomplete);
    diagnostics.extend(
        report
            .failures
            .into_iter()
            .map(|name| format!("{name}: previous failure")),
    );
    let mut fresh = BTreeMap::new();
    for (id, board) in &matrix.boards {
        match probe_digest(board, probes, candidate, matrix) {
            Ok(hash) => {
                fresh.insert(id, hash);
            }
            Err(e) => diagnostics.push(format!("{id} current probe: {e:#}")),
        }
    }
    let mut tasks = Vec::new();
    for (key, mode) in &matrix.tasks {
        if !scope.includes(mode) {
            continue;
        }
        let (board, case) = key;
        let probe = fresh.get(board);
        let task_sha256 = probe
            .map(|digest| identity(&candidate.digest, &matrix.digest, board, case, mode, digest));
        let action = match (probe, report.observations.get(key)) {
            (None, _) => Action::NeedProbe,
            (
                Some(now),
                Some(Observation::Pass {
                    probe_sha256,
                    capture_sha256,
                }),
            ) if now == probe_sha256 => Action::Reuse {
                capture_sha256: capture_sha256.clone(),
            },
            (_, Some(Observation::Pass { .. })) => Action::Run {
                reason: Reason::ProbeChanged,
            },
            (_, Some(Observation::Fail)) => Action::Run {
                reason: Reason::Failed,
            },
            (_, None) => Action::Run {
                reason: Reason::Incomplete,
            },
        };
        tasks.push(Task {
            board: board.clone(),
            case: case.clone(),
            mode: mode.clone(),
            probe_sha256: probe.cloned(),
            task_sha256,
            action,
        });
    }
    Ok(Draft {
        command: scope,
        manifest_sha256: candidate.digest.clone(),
        plan_sha256: matrix.digest.clone(),
        tasks,
        diagnostics,
    })
}

#[test]
fn identity_binds_every_field_and_its_length() {
    let key = |[m, p, b, c, t, q]: [&str; 6]| identity(m, p, b, c, t, q);
    let fields = ["manifest", "plan", "board", "case", "mode", "probe"];
    let initial = key(fields);
    assert!(hash(&initial));
    for i in 0..fields.len() {
        let mut varied = fields;
        varied[i] = "changed";
        assert_ne!(initial, key(varied));
    }
    assert_ne!(
        initial,
        key(["manifestp", "lan", "board", "case", "mode", "probe"])
    );
}
