//! Explicit local adapter contract. No command comes from the package,
//! a device profile or a prior run.
use super::*;

pub(super) trait Adapter {
    fn verify_package(&self, dir: &Path, candidate: &Candidate) -> Result<()>;
    fn verify_source(&self, path: &Path, c: &Candidate) -> Result<()>;
    fn invoke(&self, request: &Value, directory: &Path, timeout: Duration) -> Result<u8>;
}

impl Adapter for process::Runner {
    fn verify_source(&self, path: &Path, c: &Candidate) -> Result<()> {
        let before = Candidate::load(path)?;
        let src: super::super::Manifest = strict::decode(&fs::read(path)?)?;
        ensure!(
            before.digest == c.digest
                && src.source_sha256 == package::source_id()?
                && build::file_hash(path)? == c.digest,
            "source or distribution changed during dispatch"
        );
        Ok(())
    }
    fn verify_package(&self, dir: &Path, candidate: &Candidate) -> Result<()> {
        ensure!(
            Candidate::load(&dir.join("graphics.json"))?.digest == candidate.digest,
            "adapter changed its package"
        );
        Ok(())
    }
    fn invoke(&self, request: &Value, directory: &Path, timeout: Duration) -> Result<u8> {
        self.invoke(request, directory, timeout)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Deployment {
    run_id: String,
    manifest_sha256: String,
    plan_sha256: String,
    probe_sha256: String,
    // The collector measures the environment before reporting readiness.
    // These tags must remain stable until it closes this board's cases.
    conditions: Conditions,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Conditions {
    dependencies_sha256: String,
    configuration_sha256: String,
    tools_sha256: String,
    workloads_sha256: String,
    power_sha256: String,
    thread_policy: String,
    queue_policy: String,
    cache_policy: String,
    device_mode: String,
}
impl Conditions {
    fn digest(&self) -> Result<String> {
        for v in [
            &self.dependencies_sha256,
            &self.configuration_sha256,
            &self.tools_sha256,
            &self.workloads_sha256,
            &self.power_sha256,
        ] {
            ensure!(hash(v), "missing execution condition pin");
        }
        for v in [
            &self.thread_policy,
            &self.queue_policy,
            &self.cache_policy,
            &self.device_mode,
        ] {
            ensure!(
                !v.trim().is_empty() && v.len() <= 256,
                "invalid execution policy"
            );
        }
        Ok(build::digest(&serde_json::to_vec(self)?))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    run_id: String,
    task_sha256: String,
    conditions_sha256: String,
    capture_sha256: String,
}

pub(super) struct Live {
    pub(super) probe: Vec<u8>,
    pub(super) conditions: String,
}

fn output(dir: &Path, name: &str) -> Result<Vec<u8>> {
    let path = regular(dir, name)?;
    let mut bytes = Vec::new();
    use std::io::Read;
    const LIMIT: u64 = 16 * 1024 * 1024;
    fs::File::open(path)?
        .take(LIMIT + 1)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= LIMIT, "oversized {name}");
    Ok(bytes)
}

/// Collector and checkpoint paths have the same layout. Keep each trial
/// inside its case and cap individual reads on both execution and resume.
pub(super) fn bench_file(dir: &Path, case: &str, leaf: &str) -> Result<Vec<u8>> {
    ensure!(
        leaf.strip_suffix(".json").is_some_and(|id| !id.is_empty()
            && id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))),
        "invalid benchmark filename"
    );
    let path = regular(dir, &format!("bench/{case}/{leaf}"))?;
    performance::read_bounded(&path)
}

pub(super) struct Round<'a> {
    pub(super) manifest: &'a Path,
    pub(super) adapter: &'a dyn Adapter,
    pub(super) id: &'a str,
    pub(super) package: &'a Path,
    pub(super) matrix: &'a Matrix,
    pub(super) candidate: &'a Candidate,
}

impl Round<'_> {
    pub(super) fn prepare(&self, dir: &Path, board: &Board) -> Result<Live> {
        let request = json!({"schema":1,"phase":"stage","run_id":self.id,"board":board.id,"host":board.host,
            "manifest_sha256":self.candidate.digest,"plan_sha256":self.matrix.digest,
            "package":self.package,"runtime":self.matrix.plan.runtime});
        let code = self
            .adapter
            .invoke(&request, dir, Duration::from_secs(1800))?;
        ensure!(code == 0, "stage exited {code}");
        self.read_stage(dir, board, self.id)
    }
    pub(super) fn read_stage(&self, dir: &Path, board: &Board, id: &str) -> Result<Live> {
        let probe = output(dir, "probe.json")?;
        let data: Probe = strict::decode(&probe)?;
        let d: Deployment = strict::decode(&output(dir, "deployment.json")?)?;
        ensure!(
            d.run_id == id
                && d.manifest_sha256 == self.candidate.digest
                && d.plan_sha256 == self.matrix.digest
                && d.probe_sha256 == build::digest(&probe),
            "unrelated stage receipt"
        );
        check_probe(&data, board, self.candidate, self.matrix)?;
        Ok(Live {
            probe,
            conditions: d.conditions.digest()?,
        })
    }

    pub(super) fn collect(
        &self,
        dir: &Path,
        task: &Task,
        live: &Live,
    ) -> Result<(Vec<u8>, Capture, Outcome)> {
        let task_id = task
            .task_sha256
            .as_deref()
            .context("missing task identity")?;
        let probe = task.probe_sha256.as_deref().context("missing probe")?;
        let request = json!({"schema":1,"phase":"run","run_id":self.id,"board":task.board,
            "case":task.case,"mode":task.mode,"manifest_sha256":self.candidate.digest,
            "plan_sha256":self.matrix.digest,"probe_sha256":probe,"conditions_sha256":live.conditions,
            "task_sha256":task_id});
        journal::write(&dir.join("manifest.json"), &serde_json::to_vec(&request)?)?;
        let code = self
            .adapter
            .invoke(&request, dir, Duration::from_secs(24 * 3600))?;
        let bytes = output(dir, "capture.json")?;
        let r: Receipt = strict::decode(&output(dir, "receipt.json")?)?;
        let digest = build::digest(&bytes);
        ensure!(
            r.run_id == self.id
                && r.task_sha256 == task_id
                && r.conditions_sha256 == live.conditions
                && r.capture_sha256 == digest,
            "stale or mismatched case receipt"
        );
        let capture: Capture = strict::decode(&bytes)?;
        let record = Record {
            board: task.board.clone(),
            case: task.case.clone(),
            mode: task.mode.clone(),
            result: capture.result,
            sha256: digest,
        };
        let mut outcome = capture.check(&record, probe, self.candidate, self.matrix)?;
        if outcome != Outcome::Fail && task.mode == "benchmark" {
            ensure!(
                build::digest(&live.probe) == probe,
                "unrelated benchmark probe"
            );
            ensure!(
                capture
                    .performance
                    .as_ref()
                    .and_then(|v| v["conditions_sha256"].as_str())
                    == Some(live.conditions.as_str()),
                "benchmark conditions differ from staged board"
            );
            let observed: Probe = strict::decode(&live.probe)?;
            ensure!(observed.board == task.board, "foreign benchmark probe");
            let measured =
                performance::check(&capture, &observed, self.candidate, self.matrix, |leaf| {
                    bench_file(dir, &task.case, leaf)
                })?;
            // An actual budget violation survives an interrupted trial set.
            // Conversely, valid measurements cannot complete a partial capture.
            if measured != Outcome::Pass {
                outcome = measured;
            }
        }
        // A measured failure survives an interrupted follow-up observation.
        // A successful capture cannot erase an execution or transport error.
        ensure!(
            outcome == Outcome::Fail || code == 0 || code == 2 && outcome == Outcome::Incomplete,
            "exit {code} contradicts capture"
        );
        Ok((bytes, capture, outcome))
    }
}
