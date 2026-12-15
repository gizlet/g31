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
        for text in [PLAN, BENCH].into_iter().chain(BOARDS) {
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
        for part in ["runtime", "weston", "sdk", "fixtures", "symbols"] {
            ensure!(
                doc.files.contains_key(&format!("g31-{part}-aarch64.tar")),
                "missing archive {part}"
            );
        }
        for (file, expected) in &doc.files {
            let path = regular(root, file)
                .with_context(|| format!("missing or invalid payload {file}"))?;
            ensure!(
                hash(expected) && build::file_hash(path)? == *expected,
                "payload hash mismatch {file}"
            );
        }
        for file in [
            "runtime/share/glvnd/egl_vendor.d/50_g31.json",
            "runtime/share/vulkan/icd.d/g31_icd.json",
            "fixtures/bin/g31-probe",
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
            let actual = build::audit(&fs::read(root.join(relative))?, soname, symbols)?;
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
    frames: Vec<Frame>,
    game: Option<World>,
    cts: Option<Cts>,
    performance: Option<Performance>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Check {
    name: String,
    expected: i64,
    observed: i64,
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
        let mut checks = BTreeSet::new();
        ensure!(
            !self.checks.is_empty()
                && self
                    .checks
                    .iter()
                    .all(|c| !c.name.trim().is_empty() && checks.insert(&c.name)),
            "missing or duplicate assertions"
        );
        // A visible failure is never erased by a pass label or missing optional telemetry.
        if self.result == Outcome::Fail || self.checks.iter().any(|c| c.expected != c.observed) {
            return Ok(Outcome::Fail);
        }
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
    failures: Vec<String>,
    incomplete: Vec<String>,
}

impl Report {
    fn finish(self, matrix: &Matrix, candidate: Option<&Candidate>) -> (u8, Value) {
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
                "required":matrix.tasks.len(),"passed":self.passed,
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
        let mut read = |name: String, pin: &str| -> Result<Vec<u8>> {
            ensure!(files.insert(name.clone()), "duplicate evidence file {name}");
            let data = fs::read(regular(root, &name)?)?;
            ensure!(
                hash(pin) && build::digest(&data) == pin,
                "raw file digest mismatch {name}"
            );
            Ok(data)
        };
        let mut probes = BTreeMap::new();
        let mut seen_probes = BTreeSet::new();
        for reference in index.probes {
            let board = &reference.board;
            let mut load = || -> Result<()> {
                let profile = matrix.boards.get(board).context("undeclared board")?;
                ensure!(seen_probes.insert(board.clone()), "duplicate probe");
                let data = read(format!("raw/{board}/probe.json"), &reference.sha256)?;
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
                let bytes = read(format!("raw/{name}.json"), &record.sha256)?;
                let capture: Capture = serde_json::from_slice(&bytes)?;
                capture.check(&record, probe, candidate, matrix)
            };
            match load() {
                Ok(Outcome::Pass) => self.passed += 1,
                Ok(Outcome::Fail) => self.failures.push(name),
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
