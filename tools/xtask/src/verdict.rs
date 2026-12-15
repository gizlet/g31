//! Read-only P0 evidence verification. Neither the run directory nor a command
//! line option can change the matrix, omit a board or grant a waiver.
use crate::{build, package};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path},
};

const PLAN: &str = include_str!("../../../profiles/p0.toml");
#[cfg(has_requirements)]
const REQUIREMENTS: &str = include_str!("../../../profiles/requirements.json");
#[cfg(not(has_requirements))]
const REQUIREMENTS: &str = "";
const BENCH: &str = include_str!("../../../profiles/bench.toml");
const BOARDS: [&str; 3] = [
    include_str!("../../../profiles/boards/r36s.toml"),
    include_str!("../../../profiles/boards/r36max2.toml"),
    include_str!("../../../profiles/boards/h700.toml"),
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    schema: u32,
    boards: Vec<String>,
    runtime: String,
    benchmark: String,
    required: BTreeMap<String, Vec<String>>,
    workloads: BTreeMap<String, String>,
    game: Game,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Game {
    version: String,
    vanilla_java: u32,
    forge_java: u32,
    stages: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bench {
    schema: u32,
    minimum_pairs: usize,
    policy_sha256: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Board {
    id: String,
    soc: String,
    native: [u32; 2],
    host: String,
    required: Vec<String>,
    #[serde(default)]
    host_bundle_sha256: String,
}

struct Matrix {
    plan: Plan,
    bench: Bench,
    boards: BTreeMap<String, Board>,
    digest: String,
    tasks: BTreeMap<(String, String), String>,
    missing: Vec<String>,
}

fn hash(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        && s.bytes().any(|b| b != b'0')
}

impl Matrix {
    fn load() -> Result<Self> {
        let plan: Plan = toml::from_str(PLAN)?;
        let bench: Bench = toml::from_str(BENCH)?;
        ensure!(
            plan.schema == 1
                && plan.boards == ["r36s", "r36max2", "h700"]
                && plan.runtime.starts_with("//runtime:")
                && plan.benchmark == "bench.toml",
            "wrong P0 identity"
        );
        ensure!(
            bench.schema == 1 && bench.minimum_pairs >= 7,
            "invalid benchmark plan"
        );
        ensure!(
            plan.game.version == "1.7.10"
                && plan.game.vanilla_java == 17
                && plan.game.forge_java == 8
                && plan.game.stages.len() >= 13,
            "incomplete game sequence"
        );
        let mut missing = Vec::new();
        if REQUIREMENTS.trim().is_empty() {
            missing.push("no compiled requirements catalog".into());
        }
        for name in ["cts", "minecraft_vanilla", "minecraft_forge", "forge_mods"] {
            let digest = plan.workloads.get(name).context("workload not declared")?;
            if digest.is_empty() {
                missing.push(format!("missing workload pin: {name}"));
            } else {
                ensure!(hash(digest), "invalid workload pin: {name}");
            }
        }
        if bench.policy_sha256.is_empty() {
            missing.push("benchmark policy and budgets are not frozen".into());
        } else {
            ensure!(hash(&bench.policy_sha256), "invalid benchmark policy pin");
        }
        let mut digest = Sha256::new();
        for text in [PLAN, BENCH]
            .into_iter()
            .chain(BOARDS)
            .chain([crate::cts::LOCK, REQUIREMENTS])
        {
            digest.update((text.len() as u64).to_le_bytes());
            digest.update(text.as_bytes());
        }
        let mut boards = BTreeMap::new();
        let mut tasks = BTreeMap::new();
        for (id, text) in plan.boards.iter().zip(BOARDS) {
            let board: Board = toml::from_str(text)?;
            ensure!(
                &board.id == id && !board.required.is_empty(),
                "invalid board {id}"
            );
            if id == "h700" {
                ensure!(
                    board.soc == "h700"
                        && board.host == "independent-linux"
                        && !board.required.iter().any(|s| s.starts_with("OTA")),
                    "H700 host rollback is distinct from OTA"
                );
                if board.native.contains(&0) || board.host_bundle_sha256.is_empty() {
                    missing.push(
                        "H700 production panel and reproducible host bundle are unbound".into(),
                    );
                } else {
                    ensure!(hash(&board.host_bundle_sha256), "invalid H700 host pin");
                }
            } else {
                ensure!(
                    board.soc == "rk3326"
                        && board.host == "gizlet-os"
                        && board.native
                            == if id == "r36s" {
                                [640, 480]
                            } else {
                                [1024, 768]
                            },
                    "invalid RK3326 profile"
                );
            }
            for (mode, cases) in plan
                .required
                .iter()
                .map(|(m, c)| (m.as_str(), c))
                .chain([(board.host.as_str(), &board.required)])
            {
                ensure!(!cases.is_empty(), "empty mode {mode}");
                for case in cases {
                    ensure!(
                        !case.is_empty()
                            && case
                                .bytes()
                                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'-'),
                        "invalid case ID {case}"
                    );
                    ensure!(
                        tasks
                            .insert((id.clone(), case.clone()), mode.into())
                            .is_none(),
                        "duplicate case {case}"
                    );
                }
            }
            boards.insert(id.clone(), board);
        }
        Ok(Self {
            plan,
            bench,
            boards,
            digest: format!("{:x}", digest.finalize()),
            tasks,
            missing,
        })
    }
}

pub fn verify_plan() -> Result<()> {
    Matrix::load().map(|_| ())
}

pub(crate) fn test_modes() -> Result<BTreeMap<(String, String), String>> {
    Ok(Matrix::load()?.tasks)
}

fn regular(root: &Path, relative: &str) -> Result<std::path::PathBuf> {
    let mut path = root.to_path_buf();
    for c in Path::new(relative).components() {
        ensure!(matches!(c, Component::Normal(_)), "unsafe path {relative}");
        path.push(c);
        ensure!(
            !path.symlink_metadata()?.is_symlink(),
            "symlink in {relative}"
        );
    }
    ensure!(path.is_file(), "missing file {relative}");
    Ok(path)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: u32,
    target: String,
    source_sha256: String,
    qualification: String,
    toolchain_sha256: String,
    lock_sha256: String,
    abi: Vec<Value>,
    files: BTreeMap<String, String>,
}
struct Candidate {
    digest: String,
    abi: BTreeMap<String, Loaded>,
    qualification: String,
}
#[derive(Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Loaded {
    sha256: String,
    build_id: String,
}

pub fn verify_package(path: &Path) -> Result<()> {
    Candidate::load(path).map(drop)
}
impl Candidate {
    fn load(path: &Path) -> Result<Self> {
        ensure!(
            path.file_name().is_some_and(|n| n == "graphics.json") && !path.is_symlink(),
            "expected regular graphics.json"
        );
        let root = path.parent().context("missing dist directory")?;
        let data = fs::read(path).context("missing candidate graphics.json")?;
        let doc: Manifest = serde_json::from_slice(&data)?;
        ensure!(
            doc.schema == 1
                && doc.target == build::TARGET
                && hash(&doc.source_sha256)
                && hash(&doc.toolchain_sha256)
                && hash(&doc.lock_sha256),
            "wrong manifest identity"
        );
        let libraries = package::verify_archives(root, &doc.files)?;
        package::sdk::manifest(&doc.files)?;
        ensure!(
            libraries.len() == build::LIBS.len(),
            "unexpected driver library set"
        );
        for file in [
            "runtime/share/glvnd/egl_vendor.d/50_g31.json",
            "runtime/share/vulkan/icd.d/g31_icd.json",
            "fixtures/bin/g31-probe",
            "fixtures/src/vulkan-wsi.c",
        ] {
            ensure!(doc.files.contains_key(file), "missing payload {file}");
        }
        let mut abi = BTreeMap::new();
        ensure!(doc.abi.len() == build::LIBS.len(), "incomplete ABI set");
        for (lib, soname, symbols) in build::LIBS {
            let part = if lib == "glx" { "weston" } else { "runtime" };
            let relative = format!("{part}/lib/{soname}");
            let sha256 = doc
                .files
                .get(&relative)
                .with_context(|| format!("unlisted {soname}"))?
                .clone();
            let elf = libraries
                .get(soname)
                .with_context(|| format!("missing {soname}"))?;
            ensure!(build::digest(elf) == sha256, "wrong component {soname}");
            let actual = build::audit(elf, soname, symbols)?;
            ensure!(doc.abi.contains(&actual), "ABI mismatch {soname}");
            abi.insert(
                soname.to_owned(),
                Loaded {
                    sha256,
                    build_id: actual["build_id"]
                        .as_str()
                        .context("missing build ID")?
                        .into(),
                },
            );
        }
        Ok(Self {
            digest: build::digest(&data),
            abi,
            qualification: doc.qualification,
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    schema: u32,
    plan_sha256: String,
    manifest_sha256: String,
    probes: Vec<ProbeRef>,
    records: Vec<Record>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProbeRef {
    board: String,
    sha256: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    board: String,
    case: String,
    mode: String,
    result: Outcome,
    sha256: String,
}
#[derive(Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Outcome {
    Pass,
    Fail,
    Incomplete,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    board: String,
    soc: String,
    native: [u32; 2],
    host: String,
    model: String,
    revision: String,
    panel: String,
    source: String,
    gpu: String,
    render_node: String,
    kernel_sha256: String,
    dtb_sha256: String,
    image_sha256: String,
    weston_sha256: String,
    runtime_id: String,
    manifest_sha256: String,
    plan_sha256: String,
    loaded: BTreeMap<String, Loaded>,
    #[serde(default)]
    host_bundle_sha256: String,
}

fn check_probe(probe: &Probe, board: &Board, candidate: &Candidate, plan: &Matrix) -> Result<()> {
    ensure!(
        probe.manifest_sha256 == candidate.digest && probe.plan_sha256 == plan.digest,
        "foreign candidate or plan"
    );
    ensure!(
        probe.board == board.id
            && probe.soc == board.soc
            && probe.host == board.host
            && !probe.native.contains(&0)
            && probe.native == board.native
            && probe.host_bundle_sha256 == board.host_bundle_sha256,
        "wrong host or panel"
    );
    ensure!(
        probe.gpu == "mali-g31"
            && probe.source == "hardware"
            && probe
                .render_node
                .strip_prefix("/dev/dri/renderD")
                .and_then(|n| n.parse::<u32>().ok())
                .is_some_and(|n| n >= 128)
            && [&probe.model, &probe.revision, &probe.panel]
                .iter()
                .all(|v| !v.trim().is_empty()),
        "invalid device provenance"
    );
    ensure!(
        [
            &probe.kernel_sha256,
            &probe.dtb_sha256,
            &probe.image_sha256,
            &probe.weston_sha256
        ]
        .iter()
        .all(|s| hash(s))
            && probe
                .runtime_id
                .strip_prefix("r1-")
                .is_some_and(|id| id.len() == 8 && id.bytes().all(|b| b.is_ascii_hexdigit())),
        "missing system identity"
    );
    ensure!(
        probe.loaded == candidate.abi,
        "unexpected loaded ELF or build ID"
    );
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Capture {
    board: String,
    case: String,
    mode: String,
    result: Outcome,
    source: String,
    manifest_sha256: String,
    plan_sha256: String,
    probe_sha256: String,
    checks: Vec<Check>,
    #[serde(default)]
    boundaries: Option<Value>,
    #[serde(default)]
    frames: Vec<Frame>,
    game: Option<World>,
    cts: Option<Cts>,
    performance: Option<Performance>,
}

/// One concrete device limit or capability, its boundary inputs and the
/// named assertions containing the observed outputs. An input can have
/// multiple observations. Failure never depends on successful metadata.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Boundary {
    clause: String,
    query: BTreeMap<String, serde_json::Number>,
    inputs: BTreeMap<String, serde_json::Number>,
    checks: Vec<String>,
    replay: String,
}

fn check_boundaries(case: &str, rows: &[Boundary], checks: &BTreeSet<&String>) -> Result<()> {
    let required = matches!(
        case,
        "ES-TESS" | "FMT-BLOCK" | "GL-LIMIT" | "VK-REQ" | "VK-QUEUE" | "PACK-FAIL"
    );
    if rows.is_empty() && !required {
        return Ok(());
    }
    let inventory: Value = serde_json::from_str(REQUIREMENTS)?;
    let needed = inventory["tests"][case]["clauses"]
        .as_array()
        .context("no mapped clauses for case")?;
    ensure!(!needed.is_empty(), "case lacks a reviewed requirement");
    let mut seen = BTreeSet::new();
    for row in rows {
        ensure!(
            needed.iter().any(|id| id.as_str() == Some(&row.clause)),
            "unrelated boundary record for {}",
            row.clause
        );
        ensure!(
            !row.query.is_empty()
                && !row.inputs.is_empty()
                && row
                    .query
                    .iter()
                    .chain(&row.inputs)
                    .all(|(k, v)| !k.trim().is_empty() && (v.is_u64() || v.is_i64()))
                && !row.replay.trim().is_empty(),
            "missing query, boundary input or replay for {}",
            row.clause
        );
        ensure!(
            !row.checks.is_empty()
                && row.checks.iter().all(|n| checks.contains(n))
                && row.checks.iter().collect::<BTreeSet<_>>().len() == row.checks.len(),
            "missing or repeated boundary output for {}",
            row.clause
        );
        seen.insert(&row.clause);
    }
    ensure!(
        !required || seen.len() == needed.len(),
        "incomplete boundary coverage for {case}"
    );
    Ok(())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Check {
    name: String,
    expected: serde_json::Number,
    observed: serde_json::Number,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    frame_id: u64,
    submit_id: u64,
    input_ns: u64,
    flip_ns: u64,
    readback_sha256: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct World {
    version: String,
    java: u32,
    workload_sha256: String,
    mods_sha256: Option<String>,
    stages: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cts {
    #[serde(default)]
    logs: Vec<crate::cts::Log>,
    suite_sha256: String,
    required: u64,
    pass: u64,
    fail: u64,
    skip: u64,
    unsupported: u64,
    crash: u64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Performance {
    policy_sha256: String,
    aa: Vec<[f64; 2]>,
    ab: Vec<[f64; 2]>,
    confirmation: Vec<[f64; 2]>,
}

impl Capture {
    fn check(
        &self,
        record: &Record,
        probe: &str,
        candidate: &Candidate,
        matrix: &Matrix,
    ) -> Result<Outcome> {
        ensure!(
            self.source == "hardware"
                && self.manifest_sha256 == candidate.digest
                && self.plan_sha256 == matrix.digest
                && self.probe_sha256 == probe,
            "unrelated or synthetic capture"
        );
        ensure!(
            self.board == record.board
                && self.case == record.case
                && self.mode == record.mode
                && self.result == record.result,
            "record does not match raw data"
        );
        if self.result == Outcome::Incomplete {
            return Ok(Outcome::Incomplete);
        }
        // Failure takes precedence over incomplete supplemental evidence.
        if self.result == Outcome::Fail || self.checks.iter().any(|c| c.expected != c.observed) {
            return Ok(Outcome::Fail);
        }
        let mut checks = BTreeSet::new();
        ensure!(
            !self.checks.is_empty()
                && self.checks.iter().all(|c| !c.name.trim().is_empty()
                    && checks.insert(&c.name)
                    && (c.expected.is_u64() || c.expected.is_i64())),
            "missing or duplicate assertions"
        );
        let rows: Vec<Boundary> = self
            .boundaries
            .as_ref()
            .map(Vec::deserialize)
            .transpose()?
            .unwrap_or_default();
        check_boundaries(&self.case, &rows, &checks)?;
        let game = self.mode.starts_with("minecraft_");
        let api_path = self.case.starts_with("PATH-10-");
        let needs_frames = game
            || api_path
            || self.mode == "benchmark"
            || matches!(
                self.case.as_str(),
                "LAUNCHER" | "RAYLIB-60" | "RAYLIB-62" | "SDL2-KMSDRM" | "FLUTTER-VIDEO" | "OTA-19"
            );
        ensure!(
            !needs_frames || self.frames.len() >= 2,
            "continuous display evidence missing"
        );
        let mut submissions = BTreeSet::new();
        for frame in &self.frames {
            ensure!(
                frame.frame_id > 0
                    && frame.submit_id > 0
                    && submissions.insert(frame.submit_id)
                    && frame.input_ns > 0
                    && frame.input_ns < frame.flip_ns
                    && hash(&frame.readback_sha256),
                "invalid frame evidence"
            );
        }
        ensure!(
            self.frames
                .windows(2)
                .all(|w| w[0].frame_id < w[1].frame_id && w[0].flip_ns < w[1].flip_ns),
            "out-of-order frame evidence"
        );
        ensure!(
            game == self.game.is_some()
                && self.case.starts_with("CTS-") == self.cts.is_some()
                && (self.mode == "benchmark") == self.performance.is_some(),
            "missing or misplaced suite evidence"
        );
        if let Some(world) = &self.game {
            let game = &matrix.plan.game;
            let forge = self.mode == "minecraft_forge";
            ensure!(
                world.version == game.version
                    && world.java
                        == if forge {
                            game.forge_java
                        } else {
                            game.vanilla_java
                        }
                    && hash(&world.workload_sha256)
                    && world.workload_sha256 == matrix.plan.workloads[&self.mode]
                    && world.stages == game.stages,
                "game variant, input or world sequence mismatch"
            );
            if forge {
                ensure!(
                    world.mods_sha256.as_ref().is_some_and(|pin|
                        hash(pin) && pin == &matrix.plan.workloads["forge_mods"]
                    ),
                    "unverified Forge mods"
                );
            } else {
                ensure!(world.mods_sha256.is_none(), "modded vanilla session");
            }
        }
        if let Some(cts) = &self.cts {
            ensure!(
                hash(&cts.suite_sha256) && cts.suite_sha256 == matrix.plan.workloads["cts"],
                "wrong CTS suite"
            );
            if cts.fail != 0 || cts.crash != 0 {
                return Ok(Outcome::Fail);
            }
            ensure!(
                cts.required > 0
                    && cts.pass == cts.required
                    && cts.skip == 0
                    && cts.unsupported == 0,
                "required CTS cases missing"
            );
        }
        if let Some(perf) = &self.performance {
            ensure!(
                hash(&perf.policy_sha256) && perf.policy_sha256 == matrix.bench.policy_sha256,
                "unknown benchmark policy"
            );
            for pairs in [&perf.aa, &perf.ab, &perf.confirmation] {
                ensure!(
                    pairs.len() >= matrix.bench.minimum_pairs
                        && pairs.iter().flatten().all(|x| x.is_finite() && *x > 0.0),
                    "insufficient paired runs"
                );
            }
        }
        Ok(Outcome::Pass)
    }
}

#[derive(Default)]
struct Report {
    passed: usize,
    observations: BTreeMap<(String, String), &'static str>,
    failures: Vec<String>,
    incomplete: Vec<String>,
}

impl Report {
    fn finish(self, matrix: &Matrix, candidate: Option<&Candidate>) -> (u8, Value) {
        let mut cases: BTreeMap<&str, BTreeMap<&str, &str>> = BTreeMap::new();
        for key in matrix.tasks.keys() {
            cases.entry(&key.0).or_default().insert(
                &key.1,
                self.observations.get(key).copied().unwrap_or("incomplete"),
            );
        }
        let (code, status) = if !self.failures.is_empty() {
            (1, "fail")
        } else if !self.incomplete.is_empty()
            || self.passed != matrix.tasks.len()
            || candidate.is_none()
        {
            (2, "incomplete")
        } else {
            (0, "pass")
        };
        (
            code,
            json!({
                "command":"verdict","exit":code,"status":status,
                "manifest_sha256":candidate.map(|c| &c.digest), "plan_sha256":matrix.digest,
                "requirements_sha256":build::digest(REQUIREMENTS.as_bytes()),
                "required":matrix.tasks.len(),"passed":self.passed,
                "cases":cases,
                "failures":self.failures,"incomplete":self.incomplete
            }),
        )
    }

    fn evidence(&mut self, root: &Path, candidate: &Candidate, matrix: &Matrix) -> Result<()> {
        ensure!(
            root.is_dir() && !root.is_symlink(),
            "missing evidence directory"
        );
        let contents = fs::read(regular(root, "index.json")?)?;
        let index: Index = serde_json::from_slice(&contents)?;
        ensure!(
            index.schema == 1
                && index.manifest_sha256 == candidate.digest
                && index.plan_sha256 == matrix.digest,
            "evidence index refers to another plan or candidate"
        );
        let mut files = BTreeSet::from(["index.json".to_string()]);
        fn read(
            root: &Path,
            files: &mut BTreeSet<String>,
            name: String,
            pin: &str,
        ) -> Result<Vec<u8>> {
            ensure!(files.insert(name.clone()), "duplicate evidence file {name}");
            let data = fs::read(regular(root, &name)?)?;
            ensure!(
                hash(pin) && build::digest(&data) == pin,
                "raw file digest mismatch {name}"
            );
            Ok(data)
        }
        let mut probes = BTreeMap::new();
        let mut seen_probes = BTreeSet::new();
        for reference in index.probes {
            let board = &reference.board;
            let mut load = || -> Result<()> {
                let profile = matrix.boards.get(board).context("undeclared board")?;
                ensure!(seen_probes.insert(board.clone()), "duplicate probe");
                let data = read(
                    root,
                    &mut files,
                    format!("raw/{board}/probe.json"),
                    &reference.sha256,
                )?;
                check_probe(&serde_json::from_slice(&data)?, profile, candidate, matrix)
            };
            match load() {
                Ok(()) => {
                    probes.insert(board.clone(), reference.sha256);
                }
                Err(e) => self.incomplete.push(format!("{board} probe: {e:#}")),
            }
        }
        let mut remaining = matrix.tasks.clone();
        let mut seen_qpa = BTreeSet::new();
        for record in index.records {
            let key = (record.board.clone(), record.case.clone());
            let name = format!("{}/{}", record.board, record.case);
            let mut load = || -> Result<Outcome> {
                let mode = remaining
                    .remove(&key)
                    .context("duplicate or undeclared case")?;
                ensure!(mode == record.mode, "wrong execution mode");
                let probe = probes
                    .get(&record.board)
                    .context("no matching device probe")?;
                let bytes = read(root, &mut files, format!("raw/{name}.json"), &record.sha256)?;
                let capture: Capture = serde_json::from_slice(&bytes)?;
                let result = capture.check(&record, probe, candidate, matrix)?;
                if result == Outcome::Pass
                    && let Some(cts) = &capture.cts
                {
                    let count = crate::cts::audit(&record.case, &cts.logs, |leaf| {
                        let file = format!("raw/{}/cts/{}/{}", record.board, record.case, leaf);
                        ensure!(
                            files.insert(file.clone()),
                            "duplicate CTS evidence file {file}"
                        );
                        regular(root, &file)
                    })?;
                    if count.code() == 1 {
                        return Ok(Outcome::Fail);
                    }
                    ensure!(
                        count.code() == 0
                            && count.required == cts.required
                            && count.pass == cts.pass,
                        "CTS capture disagrees with the complete raw logs"
                    );
                    for log in &cts.logs {
                        ensure!(seen_qpa.insert(log.qpa_sha256.clone()), "reused CTS log");
                    }
                }
                Ok(result)
            };
            match load() {
                Ok(Outcome::Pass) => {
                    self.observations.insert(key, "pass");
                    self.passed += 1;
                }
                Ok(Outcome::Fail) => {
                    self.observations.insert(key, "fail");
                    self.failures.push(name);
                }
                Ok(Outcome::Incomplete) => self.incomplete.push(name),
                Err(e) => self.incomplete.push(format!("{name}: {e:#}")),
            }
        }
        for (board, case) in remaining.keys() {
            self.incomplete.push(format!("{board}/{case}: missing"));
        }
        for path in package::files(root)? {
            let relative = path
                .strip_prefix(root)?
                .to_str()
                .context("invalid evidence path")?;
            if !files.contains(relative) {
                self.incomplete
                    .push(format!("unclaimed sample: {relative}"));
            }
        }
        Ok(())
    }
}

/// Return a machine-readable result without mutating evidence or a baseline.
/// Exit 1 means a measured assertion failed. Exit 2 means incomplete evidence.
pub fn evaluate(manifest: &Path, runs: &Path) -> (u8, Value) {
    let matrix = match Matrix::load() {
        Ok(matrix) => matrix,
        Err(e) => {
            return (
                2,
                json!({"command":"verdict","exit":2,"status":"incomplete","incomplete":[format!("P0 plan: {e:#}")]}),
            );
        }
    };
    let mut report = Report {
        incomplete: matrix.missing.clone(),
        ..Report::default()
    };
    let candidate = match Candidate::load(manifest) {
        Ok(candidate) => candidate,
        Err(e) => {
            report.incomplete.push(format!("candidate: {e:#}"));
            return report.finish(&matrix, None);
        }
    };
    if candidate.qualification != "candidate" {
        report
            .incomplete
            .push("package has no release candidate designation".into());
    }
    if let Err(e) = report.evidence(&runs.join("evidence"), &candidate, &matrix) {
        report.incomplete.push(format!("evidence: {e:#}"));
    }
    report.finish(&matrix, Some(&candidate))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate() -> Candidate {
        Candidate {
            digest: build::digest(b"one generation"),
            abi: BTreeMap::new(),
            qualification: "development".into(),
        }
    }

    #[test]
    fn required_hardware_and_workloads_cannot_be_skipped() {
        let matrix = Matrix::load().unwrap();
        assert_eq!(matrix.tasks.len(), 210);
        for board in ["r36s", "r36max2", "h700"] {
            for case in [
                "PATH-10-ES",
                "PATH-10-GL",
                "PATH-10-VK",
                "GL-11",
                "VK-04",
                "BOOT-NEVER-ACCEPT",
            ] {
                assert_eq!(
                    matrix.tasks.contains_key(&(board.into(), case.into())),
                    case != "BOOT-NEVER-ACCEPT"
                );
            }
        }
        assert_ne!(
            matrix.tasks[&("r36s".into(), "MC-1710-VANILLA".into())],
            matrix.tasks[&("r36s".into(), "MC-1710-FORGE".into())]
        );
        assert!(!matrix.tasks.contains_key(&("h700".into(), "OTA-19".into())));
        assert!(
            matrix
                .tasks
                .contains_key(&("h700".into(), "HOST-ROLLBACK".into()))
        );
        assert!(!matrix.missing.is_empty());
        let (code, report) = evaluate(Path::new("missing/graphics.json"), Path::new("missing"));
        assert_eq!(code, 2);
        assert_eq!(report["status"], "incomplete");
        assert_eq!(report["cases"]["r36s"]["VK-QUEUE"], "incomplete");
        assert_eq!(report["cases"]["h700"]["HOST-ROLLBACK"], "incomplete");
        assert!(report["cases"]["h700"].get("OTA-19").is_none());
        assert_eq!(
            report["requirements_sha256"],
            build::digest(REQUIREMENTS.as_bytes())
        );
    }

    #[test]
    fn boundary_records_reference_the_exact_requirements_and_observed_outputs() {
        let catalog: Value = serde_json::from_str(REQUIREMENTS).unwrap();
        let mut rows = Vec::new();
        let output = "reported".to_owned();
        let names = BTreeSet::from([&output]);
        for case in [
            "ES-TESS",
            "FMT-BLOCK",
            "GL-LIMIT",
            "VK-REQ",
            "VK-QUEUE",
            "PACK-FAIL",
        ] {
            rows.clear();
            assert!(check_boundaries(case, &rows, &names).is_err());
            for clause in catalog["tests"][case]["clauses"].as_array().unwrap() {
                rows.push(Boundary {
                    clause: clause.as_str().unwrap().into(),
                    query: BTreeMap::from([("size".into(), u64::MAX.into())]),
                    inputs: BTreeMap::from([("offset".into(), 8188.into())]),
                    checks: vec![output.clone()],
                    replay: "case-7".into(),
                });
            }
            check_boundaries(case, &rows, &names).unwrap();
            let mut last = rows.pop().unwrap();
            assert!(check_boundaries(case, &rows, &names).is_err());
            last.checks.push("missing".into());
            rows.push(last);
            assert!(check_boundaries(case, &rows, &names).is_err());
            let row = rows.last_mut().unwrap();
            row.checks.pop();
            row.query.clear();
            assert!(check_boundaries(case, &rows, &names).is_err());
        }
    }

    #[test]
    fn ordinary_case_can_report_one_boundary_without_claiming_full_coverage() {
        let data: Value = serde_json::from_str(REQUIREMENTS).unwrap();
        let clauses = data["tests"]["PATH-10-ES"]["clauses"].as_array().unwrap();
        assert!(clauses.len() > 1);
        let name = "pixel".to_owned();
        let names = BTreeSet::from([&name]);
        let mut row: Boundary = serde_json::from_value(json!({
            "clause": clauses[0], "query":{"max":u64::MAX}, "inputs":{"x":-1},
            "checks":["pixel"],"replay":"frame-42"}))
        .unwrap();
        check_boundaries("PATH-10-ES", std::slice::from_ref(&row), &names).unwrap();
        row.clause = "UNRELATED".into();
        assert!(check_boundaries("PATH-10-ES", &[row], &names).is_err());
    }

    #[test]
    fn measured_failure_wins_over_missing_while_unrelated_rows_are_rejected() {
        let matrix = Matrix::load().unwrap();
        let candidate = candidate();
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("verdict-{}", std::process::id()));
        let dir = root.join("raw/r36s");
        fs::create_dir_all(&dir).unwrap();
        let sha = build::digest(b"counter");
        let probe = json!({
            "board":"r36s","soc":"rk3326","host":"gizlet-os","native":[640,480],
            "model":"test","revision":"V30","panel":"A","source":"hardware","gpu":"mali-g31",
            "render_node":"/dev/dri/renderD128","kernel_sha256":sha,"dtb_sha256":sha,
            "image_sha256":sha,"weston_sha256":sha,"runtime_id":"r1-1234abcd",
            "manifest_sha256":candidate.digest,"plan_sha256":matrix.digest,"loaded":{}
        });
        let data = serde_json::to_vec(&probe).unwrap();
        let probe_hash = build::digest(&data);
        fs::write(dir.join("probe.json"), data).unwrap();
        let capture = json!({
            "board":"r36s","case":"BUF-01","mode":"gles32_kms","source":"hardware",
            "result":"pass","probe_sha256":probe_hash,"manifest_sha256":candidate.digest,
            "plan_sha256":matrix.digest,"checks":[{"name":"left","expected":1,"observed":2}],
            "boundaries":{"malformed":true}
        });
        let raw = serde_json::to_vec(&capture).unwrap();
        let file = dir.join("BUF-01.json");
        fs::write(&file, &raw).unwrap();
        let row = json!({"board":"r36s","case":"BUF-01","mode":"gles32_kms","result":"pass","sha256":build::digest(&raw)});
        let index = json!({"schema":1,"plan_sha256":matrix.digest,"manifest_sha256":candidate.digest,
            "probes":[{"board":"r36s","sha256":probe_hash}],"records":[row,row]});
        fs::write(root.join("index.json"), serde_json::to_vec(&index).unwrap()).unwrap();
        fs::write(dir.join("orphan.json"), b"unclaimed").unwrap();
        let verify = || {
            let mut report = Report::default();
            report.evidence(&root, &candidate, &matrix).unwrap();
            report
        };
        let report = verify();
        assert_eq!(report.failures, ["r36s/BUF-01"]);
        assert!(report.incomplete.iter().any(|s| s.contains("duplicate")));
        assert!(report.incomplete.iter().any(|s| s.contains("unclaimed")));
        assert_eq!(report.finish(&matrix, Some(&candidate)).0, 1);
        fs::write(&file, b"{}").unwrap();
        let report = verify();
        assert!(
            report
                .incomplete
                .iter()
                .any(|s| s.contains("digest mismatch"))
        );
        assert_eq!(report.finish(&matrix, Some(&candidate)).0, 2);
        for (field, bad) in [
            ("source", "qemu"),
            ("source", "synthetic"),
            ("case", "OBJ-02"),
            ("mode", "minecraft_forge"),
            ("manifest_sha256", "wrong"),
            ("plan_sha256", "wrong"),
            ("probe_sha256", "wrong"),
        ] {
            let mut forged = capture.clone();
            forged[field] = json!(bad);
            let forged: Capture = serde_json::from_value(forged).unwrap();
            let row: Record = serde_json::from_value(row.clone()).unwrap();
            assert!(
                forged
                    .check(&row, &probe_hash, &candidate, &matrix)
                    .is_err(),
                "{field}"
            );
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn game_requires_correct_runtime_complete_world_and_two_correlated_frames() {
        let mut matrix = Matrix::load().unwrap();
        let digest = build::digest(b"test workload");
        matrix
            .plan
            .workloads
            .insert("minecraft_vanilla".into(), digest.clone());
        let candidate = candidate();
        let row = Record {
            board: "r36s".into(),
            case: "MC-1710-VANILLA".into(),
            mode: "minecraft_vanilla".into(),
            result: Outcome::Pass,
            sha256: digest.clone(),
        };
        let capture = json!({
            "board":row.board,"case":row.case,"mode":row.mode,"result":"pass",
            "manifest_sha256":candidate.digest,"plan_sha256":matrix.digest,"probe_sha256":digest,
            "source":"hardware","checks":[{"name":"errors","observed":0,"expected":0}],
            "frames":[
                {"frame_id":1,"submit_id":11,"input_ns":1,"flip_ns":4,"readback_sha256":digest},
                {"frame_id":2,"submit_id":12,"input_ns":2,"flip_ns":5,"readback_sha256":digest}
            ],
            "game":{"version":"1.7.10","java":17,"workload_sha256":digest,"mods_sha256":null,"stages":matrix.plan.game.stages}
        });
        let validate = |value| {
            serde_json::from_value::<Capture>(value)
                .unwrap()
                .check(&row, &digest, &candidate, &matrix)
        };
        assert!(matches!(validate(capture.clone()), Ok(Outcome::Pass)));
        for (pointer, bad) in [
            ("/game/java", json!(8)),
            ("/game/stages", json!(["menu"])),
            ("/frames/1/submit_id", json!(11)),
            ("/frames", json!([])),
            ("/game/mods_sha256", json!(digest)),
        ] {
            let mut invalid = capture.clone();
            *invalid
                .pointer_mut(pointer)
                .unwrap_or_else(|| unreachable!()) = bad;
            assert!(validate(invalid).is_err());
        }
    }
}
