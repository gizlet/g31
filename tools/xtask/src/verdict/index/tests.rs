//! Synthetic inputs exercise only the decision logic. They never enter
//! the application's evidence directory or qualify a real candidate.
use super::*;
mod dispatch;

struct Fixture {
    root: std::path::PathBuf,
    matrix: Matrix,
    candidate: Candidate,
    probe: Value,
    capture: Value,
}

impl Fixture {
    fn new(label: &str) -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("index-{}-{label}", std::process::id()));
        fs::create_dir_all(root.join("raw/r36s")).unwrap();
        let matrix = Matrix::load().unwrap();
        let candidate = Candidate {
            digest: build::digest(b"fixture"),
            abi: BTreeMap::new(),
            qualification: "development".into(),
        };
        let sha = build::digest(b"component");
        let data = serde_json::to_vec(&json!({
            "board":"r36s","soc":"rk3326","host":"gizlet-os","native":[640,480],
            "model":"test","revision":"V30","panel":"A","source":"hardware","gpu":"mali-g31",
            "render_node":"/dev/dri/renderD128","kernel_sha256":sha,"dtb_sha256":sha,
            "image_sha256":sha,"weston_sha256":sha,"runtime_id":"r1-1234abcd",
            "manifest_sha256":candidate.digest,"plan_sha256":matrix.digest,"loaded":{}
        }))
        .unwrap();
        fs::write(root.join("raw/r36s/probe.json"), &data).unwrap();
        let probe = json!({"board":"r36s","sha256":build::digest(&data)});
        let capture = json!({
            "board":"r36s","case":"BUF-01","mode":"gles32_kms","source":"hardware",
            "result":"pass","probe_sha256":probe["sha256"],"manifest_sha256":candidate.digest,
            "plan_sha256":matrix.digest,"checks":[{"name":"left","expected":1,"observed":1}]
        });
        Self {
            root,
            matrix,
            candidate,
            probe,
            capture,
        }
    }
    fn row(&self, capture: &Value) -> Value {
        let data = serde_json::to_vec(capture).unwrap();
        fs::write(
            self.root.join(format!(
                "raw/r36s/{}.json",
                capture["case"].as_str().unwrap()
            )),
            &data,
        )
        .unwrap();
        json!({"board":"r36s","case":capture["case"],"mode":capture["mode"],
               "result":capture["result"],"sha256":build::digest(&data)})
    }
    fn assess(&self, probes: &[Value], records: &[Value]) -> Value {
        let index = json!({"schema":1,"manifest_sha256":self.candidate.digest,"plan_sha256":self.matrix.digest,"probes":probes,"records":records});
        fs::write(
            self.root.join("index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();
        let mut report = Report::default();
        report
            .evidence(&self.root, &self.candidate, &self.matrix)
            .unwrap();
        let (_, out) = report.finish(&self.matrix, Some(&self.candidate));
        assert_eq!(
            out["passed"].as_u64().unwrap() as usize,
            out["verified"].as_array().unwrap().len()
        );
        assert_eq!(
            out["pending"].as_array().unwrap().len() + out["verified"].as_array().unwrap().len(),
            210
        );
        out
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.root).unwrap();
    }
}

#[test]
fn no_first_match_wins_for_ambiguous_or_stale_evidence() {
    let f = Fixture::new("duplicates");
    let probes = std::slice::from_ref(&f.probe);
    let row = f.row(&f.capture);
    let mut second = f.capture.clone();
    second["case"] = json!("OBJ-02");
    let other = f.row(&second);
    let good = f.assess(probes, &[row.clone(), other.clone()]);
    assert_eq!(good["passed"], 2);
    assert_eq!(good["verified"][0]["capture_sha256"], row["sha256"]);
    assert_eq!(good["verified"][0]["probe_sha256"], f.probe["sha256"]);
    let mut stale = row.clone();
    stale["sha256"] = json!(build::digest(b"stale bytes"));
    let mut bad_probe = f.probe.clone();
    bad_probe["sha256"] = stale["sha256"].clone();
    for duplicate in [stale.clone(), row.clone()] {
        let mut rows = [row.clone(), duplicate, other.clone()];
        for _ in 0..2 {
            let out = f.assess(probes, &rows);
            assert_eq!(out["exit"], 2);
            assert_eq!(out["passed"], 1);
            assert_eq!(out["verified"][0]["case"], "OBJ-02");
            assert_eq!(out["cases"]["r36s"]["BUF-01"], "incomplete");
            rows.reverse();
        }
    }
    let rows = [row.clone(), other];
    for ps in [
        [f.probe.clone(), bad_probe.clone()],
        [bad_probe, f.probe.clone()],
        [f.probe.clone(), f.probe.clone()],
    ] {
        assert_eq!(f.assess(&ps, &rows)["passed"], 0);
    }
    // Never reuse a prior in-memory decision after the file changes.
    fs::write(f.root.join("raw/r36s/BUF-01.json"), b"{}").unwrap();
    assert_eq!(f.assess(probes, &rows)["passed"], 1);
}

#[test]
fn ambiguous_or_malformed_assertions_cannot_determine_an_outcome() {
    let f = Fixture::new("assertions");
    let score = |checks: Value| {
        let mut capture = f.capture.clone();
        capture["checks"] = checks;
        f.assess(std::slice::from_ref(&f.probe), &[f.row(&capture)])
    };
    for checks in [
        json!([{"name":" ","expected":0,"observed":1}]),
        json!([{"name":"count","expected":0,"observed":1.5}]),
        json!([{"name":"count","expected":1.5,"observed":0}]),
        json!([{"name":"count","expected":1,"observed":1},{"name":"count","expected":1,"observed":0}]),
    ] {
        let out = score(checks.clone());
        assert_eq!(out["exit"], 2);
        assert_eq!(out["passed"], 0);
        let mut more = checks;
        more.as_array_mut()
            .unwrap()
            .push(json!({"name":"other","expected":1,"observed":0}));
        assert_eq!(score(more)["exit"], 1);
    }
}

#[test]
fn noncanonical_and_out_of_range_render_nodes_are_ineligible() {
    let f = Fixture::new("node");
    let path = f.root.join("raw/r36s/probe.json");
    let mut probe: Probe = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    for minor in [
        "127", "+128", "0128", "128/", "192", "999", "128x", "128", "191",
    ] {
        probe.render_node = format!("/dev/dri/renderD{minor}");
        assert_eq!(
            check_probe(&probe, &f.matrix.boards["r36s"], &f.candidate, &f.matrix).is_ok(),
            matches!(minor, "128" | "191")
        );
    }
}

#[test]
fn an_interruption_cannot_hide_an_authenticated_failure() {
    let f = Fixture::new("interruption");
    let mut partial = f.capture.clone();
    partial["result"] = json!("incomplete");
    let clean = f.row(&partial);
    let probes = std::slice::from_ref(&f.probe);
    assert_eq!(f.assess(probes, std::slice::from_ref(&clean))["exit"], 2);
    partial["checks"][0]["observed"] = json!(2);
    let failed = f.row(&partial);
    let mut rows = [clean, failed.clone()];
    for _ in 0..2 {
        let out = f.assess(probes, &rows);
        assert_eq!(out["exit"], 1);
        assert_eq!(out["failures"], json!(["r36s/BUF-01"]));
        assert!(
            out["pending"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v["case"] == "BUF-01" && v["result"] == "fail")
        );
        rows.reverse();
    }
    partial["probe_sha256"] = json!(build::digest(b"other device"));
    let unrelated = f.row(&partial);
    assert_eq!(f.assess(probes, &[unrelated, failed])["exit"], 2);
}

#[test]
fn only_a_pinned_cts_failure_can_override_an_interruption() {
    let mut f = Fixture::new("cts");
    let suite = build::digest(b"pinned suite");
    f.matrix.plan.workloads.insert("cts".into(), suite.clone());
    let mut item = f.capture.clone();
    item["case"] = json!("CTS-ES32");
    item["result"] = json!("incomplete");
    item["checks"] = json!([]);
    item["cts"] = json!({"suite_sha256":suite,"required":4,"pass":1,
        "fail":0,"skip":0,"unsupported":0,"crash":0});
    let score = |item: &Value| {
        f.assess(std::slice::from_ref(&f.probe), &[f.row(item)])["exit"]
            .as_u64()
            .unwrap()
    };
    assert_eq!(score(&item), 2);
    for counter in ["fail", "crash"] {
        let mut failed = item.clone();
        failed["cts"][counter] = json!(1);
        assert_eq!(score(&failed), 1);
        failed["cts"]["suite_sha256"] = json!(build::digest(b"other suite"));
        assert_eq!(score(&failed), 2);
    }
}

#[test]
fn a_reused_qpa_invalidates_every_owner_including_the_first() {
    let f = Fixture::new("qpa");
    let mut input = Evidence {
        root: &f.root,
        candidate: &f.candidate,
        matrix: &f.matrix,
        files: BTreeSet::new(),
        qpa: BTreeMap::new(),
        reused: BTreeSet::new(),
        deployments: BTreeMap::new(),
        benchmarks: Vec::new(),
    };
    let keys = ["r36s", "r36max2", "h700"].map(|b| (b.to_string(), "CTS-VK13".to_string()));
    let hash = build::digest(b"reused");
    for key in &keys {
        input.claim_log(key, &hash);
    }
    assert_eq!(input.reused, BTreeSet::from(keys));
}

#[test]
fn rollback_and_ota_cannot_validate_different_pairs_on_one_board() {
    let f = Fixture::new("generations");
    let probes = std::slice::from_ref(&f.probe);
    let previous = json!({"generation":"v1.2.2.abcdef","manifest_sha256":"1".repeat(64),
        "runtime_id":"r1-87654321","launcher_sha256":"2".repeat(64),
        "image_sha256":"3".repeat(64),"weston_sha256":"4".repeat(64)});
    let staged = json!({"generation":"v1.2.3.ghijkl","manifest_sha256":f.candidate.digest,
        "runtime_id":"r1-1234abcd","launcher_sha256":"5".repeat(64),
        "image_sha256":build::digest(b"component"),"weston_sha256":build::digest(b"component")});
    let drill = |case: &str, mode: &str, faults: &[&str]| {
        let mut capture = f.capture.clone();
        capture["case"] = json!(case);
        capture["mode"] = json!(mode);
        let rows = faults
            .iter()
            .map(|fault| {
                json!({
                    "fault":fault,"attempted_generation":staged["generation"],"confirmations":0,
                    "restored":previous,"launcher_visible":true,"frame_id":1,
                    "readback_sha256":"6".repeat(64),"saves_before_sha256":"7".repeat(64),
                    "saves_after_sha256":"7".repeat(64),"old_process_intact":true
                })
            })
            .collect::<Vec<_>>();
        capture["recovery"] = json!({"case":case,"staged":staged,"previous":previous,
            "previous_verdict_sha256":"8".repeat(64),"observations":rows});
        capture
    };
    let system = f.row(&drill(
        "ROLLBACK",
        "system",
        &["probe", "application", "display"],
    ));
    let ota = drill(
        "OTA-ROLLBACK",
        "gizlet-os",
        &["manifest", "extension", "no_flip", "interrupted"],
    );
    let unrelated = f.row(&f.capture);
    let assess =
        |input: &Value| f.assess(probes, &[system.clone(), f.row(input), unrelated.clone()]);
    assert_eq!(assess(&ota)["passed"], 3);
    for field in [
        "/recovery/staged/launcher_sha256",
        "/recovery/previous_verdict_sha256",
    ] {
        let mut other = ota.clone();
        *other.pointer_mut(field).unwrap() = json!("9".repeat(64));
        let out = assess(&other);
        assert_eq!(out["passed"], 1);
        assert_eq!(out["verified"][0]["case"], "BUF-01");
        assert_eq!(out["cases"]["r36s"]["ROLLBACK"], "incomplete");
        assert_eq!(out["cases"]["r36s"]["OTA-ROLLBACK"], "incomplete");
        other["recovery"]["observations"][0]["confirmations"] = json!(1);
        let failed = assess(&other);
        assert_eq!(failed["exit"], 1);
        assert_eq!(failed["cases"]["r36s"]["OTA-ROLLBACK"], "fail");
    }
}
