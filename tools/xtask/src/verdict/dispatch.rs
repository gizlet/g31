//! Optional execution through a caller-selected test adapter. Each campaign
//! has a fresh evidence tree and a single, crash-resumable publication point.
use super::plan::{Action, Reason, Scope, Task};
use super::*;
use anyhow::bail;
use serde::Serialize;
use std::{
    path::PathBuf,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

mod journal;
mod process;
mod protocol;
mod simulation;
mod stage;
use journal::{Cursor, Journal, folder, unique};
use protocol::{Live, Round};

fn stamp() -> Result<String> {
    Ok(format!(
        "{}-{}",
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos(),
        std::process::id()
    ))
}

pub(super) fn evidence(runs: &Path, c: &Candidate, m: &Matrix) -> Result<PathBuf> {
    let Some(cursor) = Cursor::read(runs, c, m)? else {
        return Ok(runs.join("evidence"));
    };
    ensure!(
        cursor.complete(),
        "interrupted dispatch, resume before qualification"
    );
    cursor.evidence(runs)
}

pub(crate) enum Mode<'a> {
    Offline,
    Simulate,
    Runner(&'a Path),
}
impl<'a> Mode<'a> {
    pub(crate) fn parse(args: &'a [String]) -> Result<Self> {
        match args {
            [] => Ok(Self::Offline),
            [flag] if flag == "--simulate" => Ok(Self::Simulate),
            [flag, path] if flag == "--runner" => Ok(Self::Runner(Path::new(path))),
            _ => bail!("expected --simulate or --runner /absolute/path"),
        }
    }
}

/// Hold through the final verdict, including offline builds which share dist/.
pub(crate) fn lock(runs: &Path) -> Result<fs::File> {
    let path = folder(
        Path::new("."),
        runs.to_str().context("invalid runs directory")?,
    )?;
    let guard = fs::File::open(path)?;
    guard
        .try_lock()
        .context("another campaign owns this run directory")?;
    Ok(guard)
}

pub(crate) struct Session {
    scope: Scope,
    id: String,
    matrix: Matrix,
    runs: PathBuf,
    adapter: Option<process::Runner>,
    unavailable: BTreeMap<String, String>,
}

impl Session {
    pub(crate) fn begin(
        command: &str,
        mode: Mode<'_>,
        runs: &Path,
        guard: &fs::File,
    ) -> Result<Option<Self>> {
        let adapter = match mode {
            Mode::Offline => return Ok(None),
            Mode::Simulate => None,
            Mode::Runner(path) => Some(process::Runner::new(path)?.with_lock(guard)?),
        };
        let scope = match command {
            "accept" => Scope::Accept,
            "test" => Scope::Test,
            "bench" => Scope::Bench,
            _ => bail!("unknown scope"),
        };
        let matrix = Matrix::load()?;
        let id = stamp()?;
        let runs = runs.canonicalize()?;
        let mut unavailable = BTreeMap::new();
        if let Some(runner) = &adapter {
            let dir = unique(&folder(&runs, "preflight")?, &id)?;
            for (name, b) in &matrix.boards {
                let request = json!({"schema":1,"phase":"check","run_id":id,"board":name,"host":b.host,
                    "soc":b.soc,"native":b.native,"plan_sha256":matrix.digest,"runtime":matrix.plan.runtime});
                let ready = unique(&dir, name).and_then(|cwd| {
                    let code = runner.invoke(&request, &cwd, Duration::from_secs(120))?;
                    ensure!(code == 0, "check exited {code}");
                    Ok(())
                });
                if let Err(e) = ready {
                    unavailable.insert(name.clone(), format!("{e:#}"));
                }
            }
        }
        Ok(Some(Self {
            scope,
            id,
            matrix,
            runs,
            adapter,
            unavailable,
        }))
    }

    pub(crate) fn execute(self, manifest: &Path, pin: &str) -> Result<Summary> {
        ensure!(hash(pin), "invalid manifest digest");
        let base = if self.adapter.is_some() {
            self.runs.clone()
        } else {
            folder(&self.runs, "simulation")?
        };
        let root = folder(&base, pin)?;
        let session = unique(&folder(&root, "campaigns")?, &self.id)?;
        let package = unique(&session, "package")?;
        stage::stage(manifest, pin, &package)?;
        let candidate = Candidate::load(&package.join("graphics.json"))?;
        ensure!(pin == candidate.digest, "candidate changed during staging");
        let Some(adapter) = self.adapter else {
            return simulation::rehearse(self.scope, &self.matrix, &candidate, &session);
        };
        let round = Round {
            adapter: &adapter,
            manifest,
            id: &self.id,
            package: &package,
            matrix: &self.matrix,
            candidate: &candidate,
        };
        let summary = round.execute(self.scope, &self.runs, root, &session, self.unavailable)?;
        Ok(summary)
    }
}

#[derive(Default, Serialize)]
pub(crate) struct Summary {
    pub(crate) submitted: bool,
    pub(crate) simulation: bool,
    pub(crate) failed: bool,
    pub(crate) errors: Vec<String>,
    pub(crate) selected: usize,
    attempted: usize,
    reused: usize,
    unavailable: BTreeMap<String, String>,
    session: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    rehearsal: Option<Value>,
}

impl Round<'_> {
    // Files under a campaign are reusable only after checking the actual
    // snapshot and receipt, independent of the current.json hint.
    fn history(
        &self,
        runs: &Path,
        live: &BTreeMap<String, Live>,
        cursor: Option<&Cursor>,
    ) -> BTreeMap<String, PathBuf> {
        let mut history = BTreeMap::new();
        let mut checked = BTreeMap::new();
        if let Some(cursor) = cursor {
            for board in live.keys() {
                if let Some(old) = cursor.previous(runs, board) {
                    let valid = *checked.entry(old.clone()).or_insert_with(|| {
                        old.parent().is_some_and(|p| {
                            self.adapter
                                .verify_package(&p.join("package"), self.candidate)
                                .is_ok()
                        })
                    });
                    let receipt = old.parent().and_then(|campaign| {
                        let id = campaign.file_name()?.to_str()?;
                        let path = campaign.join("boards").join(board);
                        regular(campaign, &format!("boards/{board}/deployment.json")).ok()?;
                        self.read_stage(&path, &self.matrix.boards[board], id).ok()
                    });
                    if valid
                        && receipt.is_some_and(|r| {
                            cursor.matches(board, &r.conditions) && r.probe == live[board].probe
                        })
                    {
                        history.insert(board.clone(), old);
                    }
                }
            }
        }

        history
    }

    fn previous_tasks(
        &self,
        session: &Path,
        live: &BTreeMap<String, Live>,
        history: &BTreeMap<String, PathBuf>,
    ) -> Result<Vec<Task>> {
        let inputs: Vec<_> = live
            .iter()
            .map(|(k, v)| (k.as_str(), v.probe.as_slice()))
            .collect();
        // Validate all previous records together. This catches log sharing
        // across cases, and keeps successes from complementary scopes.
        let absent = session.join("no-previous-campaign");
        let mut groups = BTreeSet::new();
        let mut tasks = Vec::new();
        let mut diagnostics = BTreeMap::new();
        for path in self
            .matrix
            .boards
            .keys()
            .map(|b| history.get(b).unwrap_or(&absent))
        {
            if !groups.insert(path) {
                continue;
            }
            let draft = plan::plan(Scope::Accept, self.matrix, self.candidate, path, &inputs)?;
            diagnostics.insert(path, draft.diagnostics);
            tasks.extend(
                draft
                    .tasks
                    .into_iter()
                    .filter(|t| history.get(&t.board).unwrap_or(&absent) == path),
            );
        }

        journal::write(
            &session.join("diagnostics.json"),
            &serde_json::to_vec(&diagnostics)?,
        )?;
        Ok(tasks)
    }

    fn execute(
        &self,
        scope: Scope,
        runs: &Path,
        root: PathBuf,
        session: &Path,
        unavailable: BTreeMap<String, String>,
    ) -> Result<Summary> {
        let mut summary = Summary {
            session: session.to_owned(),
            unavailable,
            ..Summary::default()
        };
        let mut live = BTreeMap::new();
        let boards = unique(session, "boards")?;
        for (name, b) in &self.matrix.boards {
            if summary.unavailable.contains_key(name) {
                continue;
            }
            let result = unique(&boards, name).and_then(|dir| self.prepare(&dir, b));
            match result {
                Ok(observation) => {
                    live.insert(name.clone(), observation);
                }
                Err(e) => {
                    summary.unavailable.insert(name.clone(), format!("{e:#}"));
                }
            }
        }
        // Preserve the last checkpoint when nobody could be contacted,
        // but never present it as the result of this request.
        if live.is_empty() {
            summary.selected = self
                .matrix
                .tasks
                .values()
                .filter(|m| scope.includes(m))
                .count();
            summary.errors.push("no current device probes".into());
            return Ok(summary);
        }
        let previous = Cursor::read(runs, self.candidate, self.matrix);
        let cursor = previous.as_ref().ok().and_then(Option::as_ref);
        self.adapter.verify_package(self.package, self.candidate)?;
        let history = self.history(runs, &live, cursor);
        let tasks = self.previous_tasks(session, &live, &history)?;
        let mut next = Journal::create(
            root,
            self.id,
            session,
            self.matrix,
            self.candidate,
            &live,
            cursor,
        )?;
        let mut work = vec![];
        let mut decisions = vec![];

        for mut task in tasks {
            let old = history.get(&task.board);
            let selected = scope.includes(&task.mode);
            summary.selected += usize::from(selected);
            let Some(current) = live.get(&task.board) else {
                if selected {
                    decisions.push(task);
                }
                continue;
            };
            let matches = cursor.is_some_and(|p| p.matches(&task.board, &current.conditions));
            bind(&mut task, &current.conditions, matches)?;
            if let Action::Reuse { capture_sha256 } = &task.action {
                let path = old.context("missing previous evidence")?;
                let source = path.join("raw").join(&task.board);
                let bytes = fs::read(regular(&source, &format!("{}.json", task.case))?)?;
                ensure!(
                    build::digest(&bytes) == *capture_sha256,
                    "capture changed during resume"
                );
                next.save(&task, &bytes, &strict::decode(&bytes)?, &source)?;
                summary.reused += usize::from(selected);
            } else {
                if matches
                    && matches!(
                        task.action,
                        Action::Run {
                            reason: Reason::Failed
                        }
                    )
                    && let Some(path) = old
                {
                    // Keep the failure in the checkpoint throughout an
                    // interrupted retry and across narrower commands.
                    next.carry_failure(&task, path)?;
                }
                if selected {
                    work.push(decisions.len());
                }
            }
            if selected {
                decisions.push(task);
            }
        }
        journal::write(
            &session.join("selection.json"),
            &serde_json::to_vec(&decisions)?,
        )?;
        // No prior pass scheduled for a retry remains eligible past this point.
        next.start()?;
        for i in work {
            let task = &decisions[i];
            let name = format!("{}/{}", task.board, task.case);
            let mut attempt = || -> Result<()> {
                let board = folder(&next.root, &task.board)?;
                let dir = unique(&folder(&board, &task.case)?, self.id)?;
                summary.attempted += 1;
                summary.submitted = true;
                let (bytes, capture, result) = self.collect(&dir, task, &live[&task.board])?;
                summary.failed |= result == Outcome::Fail;
                ensure!(
                    result != Outcome::Incomplete || !next.retry(task),
                    "retry incomplete, retaining prior failure"
                );
                next.save(task, &bytes, &capture, &dir)?;
                Ok(())
            };
            if let Err(e) = attempt() {
                summary.errors.push(format!("{name}: {e:#}"));
            }
        }
        let verified = self
            .adapter
            .verify_package(self.package, self.candidate)
            .and_then(|_| self.adapter.verify_source(self.manifest, self.candidate));
        if let Err(e) = verified {
            next.discard()?;
            summary.errors.push(format!("changed candidate: {e:#}"));
        } else {
            next.finish()?;
        }

        Ok(summary)
    }
}

// A condition change must force a new attempt, even with the same binary,
// plan and freshly sampled device identity.
fn bind(task: &mut Task, conditions: &str, matched: bool) -> Result<()> {
    let key = task
        .task_sha256
        .as_deref()
        .context("missing probe-bound task key")?;
    task.task_sha256 = Some(build::digest(
        format!("g31.execution.v1:{key}:{conditions}").as_bytes(),
    ));
    if !matched && matches!(task.action, Action::Reuse { .. }) {
        task.action = Action::Run {
            reason: Reason::ConditionsChanged,
        };
    }
    Ok(())
}

/// Exercise the immutable package handoff and all selectors in CI without
/// starting a device adapter or changing the live checkpoint.
pub(crate) fn probe() -> Result<()> {
    let runs = Path::new("runs");
    let _coordinator = lock(runs)?;
    let base = folder(runs, "simulation")?.canonicalize()?;
    let session = unique(&base, &stamp()?)?;
    let package = unique(&session, "package")?;
    let manifest = Path::new("dist/graphics.json");
    let pin = build::file_hash(manifest)?;
    stage::stage(manifest, &pin, &package)?;
    let candidate = Candidate::load(&package.join("graphics.json"))?;
    ensure!(pin == candidate.digest, "snapshot changed");
    let matrix = Matrix::load()?;
    let mut counts = vec![];
    for (scope, name) in [
        (Scope::Accept, "accept"),
        (Scope::Test, "test"),
        (Scope::Bench, "bench"),
    ] {
        let dir = unique(&session, name)?;
        let report = simulation::rehearse(scope, &matrix, &candidate, &dir)?;
        ensure!(
            report.simulation && !report.submitted && !dir.join("evidence").exists(),
            "unexpected device submission"
        );
        counts.push(report.selected);
    }
    ensure!(
        counts == [210, 201, 9] && counts[1] + counts[2] == matrix.tasks.len(),
        "unexpected P0 dispatch coverage"
    );
    println!(
        "G31 rehearsal package=6 accept=210 test=201 bench=9 interruption=verified changed-conditions=verified submitted=0"
    );
    Ok(())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(super) use tests::roundtrip::roundtrip;
