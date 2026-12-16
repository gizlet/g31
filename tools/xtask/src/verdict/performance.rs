//! Only pinned traces evaluated locally can satisfy a P0 benchmark.
//! Raw material lives beside its capture to keep receipts small.
use super::*;
use crate::stats::qualification::{self as q, Identity, Policy, Trial};
use std::io::Read;

pub(super) const MAX_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    policy_sha256: String,
    conditions_sha256: String,
    trials: Vec<TraceRef>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TraceRef {
    id: String,
    sha256: String,
}

pub(super) fn files(value: &Value) -> Result<Vec<(String, String)>> {
    let bundle: Bundle = Bundle::deserialize(value)?;
    ensure!(
        hash(&bundle.policy_sha256) && hash(&bundle.conditions_sha256) && !bundle.trials.is_empty(),
        "missing policy or traces"
    );
    let mut names = BTreeSet::new();
    let mut hashes = BTreeSet::new();
    let mut files = vec![("policy.json".into(), bundle.policy_sha256)];
    for r in bundle.trials {
        ensure!(
            q::valid_id(&r.id)
                && names.insert(r.id.clone())
                && hash(&r.sha256)
                && hashes.insert(r.sha256.clone()),
            "invalid or duplicate trace identity"
        );
        files.push((format!("{}.json", r.id), r.sha256));
    }
    Ok(files)
}

pub(super) fn read_bounded(path: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let input = fs::File::open(path)?;
    ensure!(
        input.metadata()?.len() <= MAX_BYTES,
        "oversized performance evidence"
    );
    input.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= MAX_BYTES,
        "oversized performance evidence"
    );
    Ok(bytes)
}

pub(super) fn policy(raw: &[u8], matrix: &Matrix) -> Result<Policy> {
    ensure!(
        hash(&matrix.bench.policy_sha256) && build::digest(raw) == matrix.bench.policy_sha256,
        "unknown or changed benchmark policy"
    );
    let policy: Policy = strict::decode(raw)?;
    policy.validate(matrix.bench.minimum_pairs, matrix.bench.sampling)?;
    Ok(policy)
}

pub(super) fn check(
    capture: &Capture,
    probe: &Probe,
    candidate: &Candidate,
    matrix: &Matrix,
    read: impl FnMut(&str) -> Result<Vec<u8>>,
) -> Result<Outcome> {
    evaluate(capture, probe, candidate, matrix, read, &mut Vec::new())
}

pub(super) fn evaluate(
    capture: &Capture,
    probe: &Probe,
    candidate: &Candidate,
    matrix: &Matrix,
    mut read: impl FnMut(&str) -> Result<Vec<u8>>,
    details: &mut Vec<Value>,
) -> Result<Outcome> {
    let list = files(
        capture
            .performance
            .as_ref()
            .context("missing benchmark measurements")?,
    )?;
    let ((file, digest), traces) = list.split_first().context("missing benchmark policy")?;
    let expected = &matrix.bench.policy_sha256;
    ensure!(
        hash(expected) && digest == expected,
        "unfrozen or unknown benchmark policy"
    );
    let raw = read(file)?;
    let policy = policy(&raw, matrix)?;
    let mut required: BTreeMap<_, _> = policy
        .cases(&capture.board, &capture.case)
        .map(|s| (format!("{}.json", s.id), s))
        .collect();
    ensure!(
        !required.is_empty(),
        "no frozen benchmarks for this device and case"
    );
    let identity = Identity {
        board: &probe.board,
        case: &capture.case,
        revision: &probe.revision,
        kernel: &probe.kernel_sha256,
        image: &probe.image_sha256,
        manifest: &candidate.digest,
        probe_sha256: &capture.probe_sha256,
    };
    let conditions = capture
        .performance
        .as_ref()
        .and_then(|v| v["conditions_sha256"].as_str())
        .context("missing staged conditions")?;
    let mut matched = 0usize;
    let mut seen = BTreeSet::new();
    let mut outcome = Outcome::Pass;
    for (file, expected) in traces {
        let result = (|| -> Result<Value> {
            let scene = required.remove(file).context("unplanned benchmark scene")?;
            ensure!(
                scene.conditions_sha256 == conditions,
                "different execution conditions"
            );
            let raw = read(file)?;
            ensure!(
                build::digest(&raw) == *expected,
                "changed benchmark trace {file}"
            );
            let trial: Trial = strict::decode(&raw)?;
            let mut groups = vec![];
            let detail = scene.audit(&trial, &identity, matrix.bench.sampling, &mut groups)?;
            for anchors in groups {
                ensure!(
                    anchors.iter().all(|a| seen.insert((a.0, a.1, a.2))),
                    "reused frame evidence across experiments"
                );
                let mut last = None;
                let mut submissions = BTreeSet::new();
                let mut count = 0;
                for frame in &capture.frames {
                    if !anchors.contains(&(
                        frame.frame_id,
                        frame.input_ns,
                        frame.flip_ns,
                        frame.readback_sha256.clone(),
                    )) {
                        continue;
                    }
                    ensure!(
                        last.is_none_or(|(id, flip)| frame.frame_id > id && frame.flip_ns > flip)
                            && submissions.insert(frame.submit_id),
                        "out-of-order or repeated presentation checkpoint"
                    );
                    last = Some((frame.frame_id, frame.flip_ns));
                    count += 1;
                }
                ensure!(count >= 2, "missing candidate presentation checkpoints");
                matched += count;
            }
            Ok(detail)
        })();
        let mut detail = result.unwrap_or_else(|e| json!({"exit":2,"error":format!("{e:#}")}));
        detail["file"] = json!(file);
        detail["sha256"] = json!(expected);
        detail["board"] = json!(capture.board);
        detail["case"] = json!(capture.case);
        if detail["exit"] == 1 {
            outcome = Outcome::Fail;
        } else if detail["exit"] != 0 && outcome != Outcome::Fail {
            outcome = Outcome::Incomplete;
        }
        details.push(detail);
    }
    if outcome == Outcome::Fail {
        return Ok(outcome);
    }
    ensure!(required.is_empty(), "missing frozen benchmark scenes");
    ensure!(
        matched == capture.frames.len(),
        "unmatched candidate presentation checkpoints"
    );
    Ok(outcome)
}
