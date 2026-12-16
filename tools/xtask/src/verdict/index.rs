//! Group references before reading each pinned file once. A duplicate
//! cannot contribute a pass, regardless of which reference appeared first.
//! An authenticated measured failure still survives that ambiguity.
use super::*;
#[cfg(test)]
mod tests;

struct VerifiedProbe {
    data: Probe,
    digest: String,
    ambiguous: bool,
}

struct Evidence<'a> {
    root: &'a Path,
    candidate: &'a Candidate,
    matrix: &'a Matrix,
    files: BTreeSet<String>,
    qpa: BTreeMap<String, CaseId>,
    reused: BTreeSet<CaseId>,
    deployments: BTreeMap<CaseId, recovery::Deployment>,
    benchmarks: Vec<Value>,
}

impl Evidence<'_> {
    fn read(&mut self, name: String) -> Result<(Vec<u8>, String)> {
        ensure!(
            self.files.insert(name.clone()),
            "duplicate evidence file {name}"
        );
        let data = fs::read(regular(self.root, &name)?)?;
        let digest = build::digest(&data);
        Ok((data, digest))
    }

    fn probe(&mut self, board: &str, refs: &[ProbeRef]) -> Result<VerifiedProbe> {
        let profile = self.matrix.boards.get(board).context("undeclared board")?;
        let (data, digest) = self.read(format!("raw/{board}/probe.json"))?;
        ensure!(
            refs.iter().any(|r| r.sha256 == digest),
            "probe digest mismatch"
        );
        let data = strict::decode(&data)?;
        check_probe(&data, profile, self.candidate, self.matrix)?;
        Ok(VerifiedProbe {
            data,
            digest,
            ambiguous: refs.len() != 1,
        })
    }

    fn cts(&mut self, key: &CaseId, cts: &Cts) -> Result<Outcome> {
        let count = crate::cts::audit(&key.1, &cts.logs, |leaf| {
            let file = format!("raw/{}/cts/{}/{}", key.0, key.1, leaf);
            ensure!(
                self.files.insert(file.clone()),
                "duplicate CTS evidence file {file}"
            );
            regular(self.root, &file)
        })?;
        if count.code() == 1 {
            return Ok(Outcome::Fail);
        }
        ensure!(
            count.code() == 0 && count.required == cts.required && count.pass == cts.pass,
            "CTS capture disagrees with the complete raw logs"
        );
        for log in &cts.logs {
            self.claim_log(key, &log.qpa_sha256);
        }
        Ok(Outcome::Pass)
    }

    fn claim_log(&mut self, key: &CaseId, digest: &str) {
        if let Some(previous) = self.qpa.insert(digest.into(), key.clone()) {
            self.reused.insert(previous);
            self.reused.insert(key.clone());
        }
    }

    fn capture(
        &mut self,
        key: &CaseId,
        mode: &str,
        records: &[Record],
        probe: &VerifiedProbe,
    ) -> Result<Option<Observation>> {
        let (bytes, digest) = self.read(format!("raw/{}/{}.json", key.0, key.1))?;
        ensure!(
            records.iter().any(|r| r.sha256 == digest),
            "capture digest mismatch"
        );
        let capture: Capture = strict::decode(&bytes)?;
        let record = records
            .iter()
            .find(|r| r.sha256 == digest && r.mode == mode && r.result == capture.result)
            .context("wrong execution mode or result")?;
        let outcome = capture.check(record, &probe.digest, self.candidate, self.matrix)?;
        if outcome == Outcome::Fail {
            return Ok(Some(Observation::Fail));
        }
        if mode == "benchmark" {
            let result = performance::evaluate(
                &capture,
                &probe.data,
                self.candidate,
                self.matrix,
                |leaf| {
                    let name = format!("raw/{}/bench/{}/{}", key.0, key.1, leaf);
                    ensure!(
                        self.files.insert(name.clone()),
                        "duplicate benchmark file {name}"
                    );
                    performance::read_bounded(&regular(self.root, &name)?)
                },
                &mut self.benchmarks,
            )?;
            match result {
                Outcome::Fail => return Ok(Some(Observation::Fail)),
                Outcome::Incomplete => return Ok(None),
                Outcome::Pass => (),
            }
        }
        let (recovery, deployment) = recovery::check(
            &record.case,
            capture.recovery.as_ref(),
            &probe.data,
            self.candidate,
        )?;
        if let Some(pair) = deployment {
            self.deployments.insert(key.clone(), pair);
        }
        if recovery == Outcome::Fail {
            return Ok(Some(Observation::Fail));
        }
        if outcome != Outcome::Pass || recovery != Outcome::Pass {
            return Ok(None);
        }
        recovery::check_frames(&record.case, capture.recovery.as_ref(), &capture.frames)?;
        if let Some(cts) = &capture.cts
            && self.cts(key, cts)? == Outcome::Fail
        {
            return Ok(Some(Observation::Fail));
        }
        if records.len() != 1 || probe.ambiguous {
            return Ok(None);
        }
        Ok(Some(Observation::Pass {
            probe_sha256: probe.digest.clone(),
            capture_sha256: digest,
        }))
    }
}

impl Report {
    pub(super) fn evidence(
        &mut self,
        root: &Path,
        candidate: &Candidate,
        matrix: &Matrix,
    ) -> Result<()> {
        ensure!(
            root.is_dir() && !root.is_symlink(),
            "missing evidence directory"
        );
        let contents = fs::read(regular(root, "index.json")?)?;
        let index: Index = strict::decode(&contents)?;
        ensure!(
            index.schema == 1
                && index.manifest_sha256 == candidate.digest
                && index.plan_sha256 == matrix.digest,
            "evidence index refers to another plan or candidate"
        );
        let mut input = Evidence {
            root,
            candidate,
            matrix,
            files: BTreeSet::from(["index.json".into()]),
            qpa: BTreeMap::new(),
            reused: BTreeSet::new(),
            deployments: BTreeMap::new(),
            benchmarks: Vec::new(),
        };
        let mut boards = BTreeMap::<_, Vec<_>>::new();
        for r in index.probes {
            boards.entry(r.board.clone()).or_default().push(r);
        }
        let mut probes = BTreeMap::new();
        for (board, refs) in boards {
            if refs.len() != 1 {
                self.incomplete.push(format!("{board}: duplicate probe"));
            }
            match input.probe(&board, &refs) {
                Ok(probe) => {
                    probes.insert(board, probe);
                }
                Err(e) => self.incomplete.push(format!("{board} probe: {e:#}")),
            }
        }
        let mut tasks = BTreeMap::<_, Vec<_>>::new();
        for record in index.records {
            let key = (record.board.clone(), record.case.clone());
            if matrix.tasks.contains_key(&key) {
                tasks.entry(key).or_default().push(record);
            } else {
                self.incomplete
                    .push(format!("{}/{}: undeclared case", key.0, key.1));
            }
        }
        for (key, mode) in &matrix.tasks {
            let name = format!("{}/{}", key.0, key.1);
            let Some(rows) = tasks.get(key) else {
                self.incomplete.push(format!("{name}: missing"));
                continue;
            };
            if rows.len() != 1 {
                self.incomplete.push(format!("{name}: duplicate case"));
            }
            let result = probes
                .get(&key.0)
                .context("no matching device probe")
                .and_then(|probe| input.capture(key, mode, rows, probe));
            match result {
                Ok(Some(observation)) => {
                    if matches!(observation, Observation::Fail) {
                        self.failures.push(name);
                    }
                    self.observations.insert(key.clone(), observation);
                }
                Ok(None) => self.incomplete.push(name),
                Err(e) => self.incomplete.push(format!("{name}: {e:#}")),
            }
        }
        self.benchmarks = input.benchmarks;
        let mut first = BTreeMap::new();
        let mut ambiguous = BTreeSet::new();
        for ((board, _), pair) in &input.deployments {
            if *first.entry(board).or_insert(pair) != pair {
                ambiguous.insert(board);
            }
        }
        for key in input
            .deployments
            .keys()
            .filter(|k| ambiguous.contains(&k.0))
        {
            self.invalidate(key, "conflicting recovery generations");
        }
        for key in input.reused {
            self.invalidate(&key, "reused CTS log");
        }
        for path in package::files(root)? {
            let relative = path
                .strip_prefix(root)?
                .to_str()
                .context("invalid evidence path")?;
            if !input.files.contains(relative) {
                self.incomplete
                    .push(format!("unclaimed sample: {relative}"));
            }
        }
        Ok(())
    }

    fn invalidate(&mut self, key: &CaseId, reason: &str) {
        if matches!(self.observations.get(key), Some(Observation::Pass { .. })) {
            self.observations.remove(key);
        }
        self.incomplete
            .push(format!("{}/{}: {reason}", key.0, key.1));
    }
}
