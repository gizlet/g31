//! Each attempt owns its artifacts. Only a completed capture can enter the
//! index, which is atomically replaced before starting the next case.
use super::*;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::OpenOptionsExt;

// QPA files may be several GiB. Never materialize a whole log to hash it.
fn stream_digest(path: &Path) -> Result<String> {
    let mut reader = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        digest.update(&buffer[..n]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

pub(super) fn folder(parent: &Path, name: &str) -> Result<PathBuf> {
    let path = parent.join(name);
    match fs::create_dir(&path) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::AlreadyExists => {
            ensure!(path.symlink_metadata()?.is_dir(), "unsafe run directory");
        }
        Err(e) => return Err(e.into()),
    }
    Ok(path)
}

pub(super) fn unique(parent: &Path, name: &str) -> Result<PathBuf> {
    let path = parent.join(name);
    fs::create_dir(&path).with_context(|| format!("new run directory {}", path.display()))?;
    Ok(path)
}

pub(super) fn write(path: &Path, data: &[u8]) -> Result<()> {
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    f.write_all(data)?;
    f.sync_all()?;
    Ok(())
}

fn replace(dir: &Path, name: &str, data: &impl Serialize) -> Result<()> {
    let tmp = dir.join(format!(".{name}.{}", stamp()?));
    write(&tmp, &serde_json::to_vec(data)?)?;
    fs::rename(tmp, dir.join(name))?;
    File::open(dir)?.sync_all()?;
    Ok(())
}

// A per-build pointer separates managed campaigns from imported evidence.
// A partial campaign can supply independently verified passes for resume,
// but it cannot grant a successful standalone verdict.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Cursor {
    schema: u32,
    manifest_sha256: String,
    plan_sha256: String,
    run_id: String,
    conditions: BTreeMap<String, String>,
    last_seen: BTreeMap<String, String>,
    finished: bool,
}
fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.bytes().all(|v| v.is_ascii_digit() || v == b'-')
}

impl Cursor {
    pub(super) fn read(runs: &Path, c: &Candidate, m: &Matrix) -> Result<Option<Self>> {
        let dir = runs.join(&c.digest);
        match dir.symlink_metadata() {
            Ok(meta) => ensure!(meta.is_dir(), "invalid candidate directory"),
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        }
        match dir.join("current.json").symlink_metadata() {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
            Ok(meta) => ensure!(meta.is_file(), "invalid dispatch pointer"),
        }
        let active: Self = strict::decode(&fs::read(dir.join("current.json"))?)?;
        ensure!(
            active.schema == 1
                && active.manifest_sha256 == c.digest
                && active.plan_sha256 == m.digest
                && valid_id(&active.run_id)
                && active.last_seen.keys().eq(active.conditions.keys())
                && active.last_seen.values().all(|s| valid_id(s))
                && active
                    .conditions
                    .iter()
                    .all(|(b, h)| m.boards.contains_key(b) && hash(h)),
            "stale or invalid dispatch identity"
        );
        Ok(Some(active))
    }

    pub(super) fn evidence(&self, runs: &Path) -> Result<PathBuf> {
        self.resolve(runs, &self.run_id)
    }
    pub(super) fn previous(&self, runs: &Path, board: &str) -> Option<PathBuf> {
        self.resolve(runs, self.last_seen.get(board)?).ok()
    }
    fn resolve(&self, runs: &Path, id: &str) -> Result<PathBuf> {
        let mut path = runs.join(&self.manifest_sha256);
        for component in ["campaigns", id, "evidence"] {
            path.push(component);
            ensure!(
                path.symlink_metadata()?.is_dir(),
                "missing or unsafe campaign"
            );
        }
        Ok(path)
    }

    pub(super) fn matches(&self, board: &str, digest: &str) -> bool {
        self.conditions.get(board).is_some_and(|v| v == digest)
    }

    pub(super) fn complete(&self) -> bool {
        self.finished
    }
}

pub(super) struct Journal {
    pub(super) root: PathBuf,
    pub(super) evidence: PathBuf,
    cursor: Cursor,
    index: Index,
    carried: BTreeSet<CaseId>,
}
impl Journal {
    pub(super) fn create(
        root: PathBuf,
        id: &str,
        session: &Path,
        plan: &Matrix,
        c: &Candidate,
        live: &BTreeMap<String, Live>,
        previous: Option<&Cursor>,
    ) -> Result<Self> {
        let evidence = unique(session, "evidence")?;
        let raw = unique(&evidence, "raw")?;
        let mut probes = Vec::new();
        // Offline boards contribute no evidence. Keep just their last
        // checkpoint address for a subsequent fresh, matching probe.
        let mut conditions = previous.map(|p| p.conditions.clone()).unwrap_or_default();
        let mut last_seen = previous.map(|p| p.last_seen.clone()).unwrap_or_default();
        for (board, current) in live {
            let dir = unique(&raw, board)?;
            write(&dir.join("probe.json"), &current.probe)?;
            probes.push(ProbeRef {
                board: board.clone(),
                sha256: build::digest(&current.probe),
            });
            conditions.insert(board.clone(), current.conditions.clone());
            last_seen.insert(board.clone(), id.to_owned());
        }
        let cursor = Cursor {
            schema: 1,
            run_id: id.into(),
            manifest_sha256: c.digest.clone(),
            plan_sha256: plan.digest.clone(),
            conditions,
            last_seen,
            finished: false,
        };
        let index = Index {
            schema: 1,
            manifest_sha256: c.digest.clone(),
            plan_sha256: plan.digest.clone(),
            probes,
            records: vec![],
        };
        Ok(Self {
            root,
            evidence,
            cursor,
            index,
            carried: BTreeSet::new(),
        })
    }
    pub(super) fn start(&self) -> Result<()> {
        replace(&self.evidence, "index.json", &self.index)?;
        replace(&self.root, "current.json", &self.cursor)
    }
    // A failed identity check poisons this snapshot even if the disk
    // contents later revert. Keep the files for diagnosis.
    pub(super) fn discard(mut self) -> Result<()> {
        self.cursor.last_seen.clear();
        self.cursor.conditions.clear();
        replace(&self.root, "current.json", &self.cursor)
    }
    pub(super) fn finish(mut self) -> Result<()> {
        self.cursor.finished = true;
        replace(&self.root, "current.json", &self.cursor)
    }
    pub(super) fn carry_failure(&mut self, task: &Task, path: &Path) -> Result<()> {
        let dir = path.join("raw").join(&task.board);
        let bytes = fs::read(regular(&dir, &format!("{}.json", task.case))?)?;
        let c: Capture = strict::decode(&bytes)?;
        if Some(&c.probe_sha256) != task.probe_sha256.as_ref() {
            return Ok(());
        }
        let idx: Index = strict::decode(&fs::read(regular(path, "index.json")?)?)?;
        let sha = build::digest(&bytes);
        ensure!(
            idx.records.iter().any(|r| r.board == task.board
                && r.case == task.case
                && r.mode == task.mode
                && r.result == c.result
                && r.sha256 == sha),
            "changed failure during resume"
        );
        self.save(task, &bytes, &c, &dir)?;
        self.carried.insert((task.board.clone(), task.case.clone()));
        Ok(())
    }
    pub(super) fn retry(&self, t: &Task) -> bool {
        self.carried.contains(&(t.board.clone(), t.case.clone()))
    }

    pub(super) fn save(
        &mut self,
        task: &Task,
        bytes: &[u8],
        capture: &Capture,
        origin: &Path,
    ) -> Result<()> {
        let previous = self
            .index
            .records
            .iter()
            .position(|r| r.board == task.board && r.case == task.case);
        ensure!(previous.is_none() || self.retry(task), "duplicate attempt");
        let raw = self.evidence.join("raw").join(&task.board);
        let replacement = previous.is_some();
        let suite = if task.mode == "benchmark" {
            "bench"
        } else {
            "cts"
        };
        let case_root = raw.join(suite).join(&task.case);
        let mut incoming = None;
        // Only copy pinned test lists and QPA logs, never unrelated files.
        if task.case.starts_with("CTS-")
            && capture.result == Outcome::Pass
            && let Some(cts) = &capture.cts
        {
            folder(&raw, "cts")?;
            let dir = unique(
                self.evidence.parent().unwrap(),
                &format!("cts-{}", stamp()?),
            )?;
            incoming = Some(dir.clone());
            for entry in &cts.logs {
                ensure!(
                    !entry.id.is_empty()
                        && entry
                            .id
                            .bytes()
                            .all(|v| v.is_ascii_alphanumeric() || v == b'-' || v == b'_'),
                    "invalid CTS group"
                );
                for (ext, expected) in [("txt", &entry.list_sha256), ("qpa", &entry.qpa_sha256)] {
                    let name = format!("{}.{ext}", entry.id);
                    let path = regular(origin, &format!("cts/{}/{name}", task.case))?;
                    let dst = dir.join(name);
                    let mut out = File::create_new(&dst)?;
                    std::io::copy(&mut File::open(path)?, &mut out)?;
                    out.sync_all()?;
                    ensure!(stream_digest(&dst)? == *expected, "changed CTS output");
                }
            }
        }
        // A direct failure needs no measurements. A statistically derived
        // failure, including one in a partially collected capture, does.
        if task.mode == "benchmark"
            && !capture.explicit_failure()
            && let Some(value) = &capture.performance
        {
            let files = performance::files(value)?;
            folder(&raw, "bench")?;
            let dir = unique(
                self.evidence.parent().unwrap(),
                &format!("bench-{}", stamp()?),
            )?;
            for (leaf, digest) in files {
                let data = protocol::bench_file(origin, &task.case, &leaf)?;
                ensure!(
                    build::digest(&data) == digest,
                    "changed benchmark input {leaf}"
                );
                let dst = dir.join(&leaf);
                write(&dst, &data)?;
                ensure!(
                    stream_digest(&dst)? == digest,
                    "changed benchmark copy {leaf}"
                );
            }
            File::open(&dir)?.sync_all()?;
            incoming = Some(dir);
        }
        // Do not touch any previous failed attempt until every replacement
        // artifact has been copied and independently rehashed.
        if replacement && case_root.exists() {
            fs::rename(
                &case_root,
                self.evidence
                    .parent()
                    .unwrap()
                    .join(format!("prior-{}", stamp()?)),
            )?;
        }
        if let Some(new) = incoming {
            fs::rename(new, &case_root)?;
        }
        let dst = raw.join(format!("{}.json", task.case));
        if let Some(at) = previous {
            let tmp = raw.join(format!(".retry-{}", stamp()?));
            write(&tmp, bytes)?;
            fs::rename(tmp, dst)?;
            self.index.records.remove(at);
            self.carried
                .remove(&(task.board.clone(), task.case.clone()));
        } else {
            write(&dst, bytes)?;
        }
        self.index.records.push(Record {
            board: task.board.clone(),
            case: task.case.clone(),
            mode: task.mode.clone(),
            result: capture.result,
            sha256: build::digest(bytes),
        });
        replace(&self.evidence, "index.json", &self.index)
    }
}
