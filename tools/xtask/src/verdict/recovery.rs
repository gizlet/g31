//! Check a device capture against the staged combination and the last
//! verified combination. No rollback action or pointer update runs here.
use super::{Candidate, Frame, Outcome, Probe, hash};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

#[derive(Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Generation {
    generation: String,
    manifest_sha256: String,
    runtime_id: String,
    image_sha256: String,
    weston_sha256: String,
    launcher_sha256: String,
}

impl Generation {
    fn valid(&self) -> bool {
        !self.generation.trim().is_empty()
            && self
                .runtime_id
                .strip_prefix("r1-")
                .is_some_and(|s| s.len() == 8 && s.bytes().all(|c| c.is_ascii_hexdigit()))
            && [
                &self.manifest_sha256,
                &self.image_sha256,
                &self.weston_sha256,
                &self.launcher_sha256,
            ]
            .into_iter()
            .all(|s| hash(s))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Evidence<T> {
    case: String,
    staged: Generation,
    previous: Generation,
    previous_verdict_sha256: String,
    observations: T,
}

/// The Launcher and recovery target must also agree across cases on
/// a board, including fields not present in the ordinary device probe.
#[derive(PartialEq, Eq)]
pub(super) struct Deployment(Generation, Generation, String);

impl<T> Evidence<T> {
    fn deployment(self) -> Deployment {
        Deployment(self.staged, self.previous, self.previous_verdict_sha256)
    }

    fn bind(&self, case: &str, probe: &Probe, candidate: &Candidate) -> Result<()> {
        let new = &self.staged;
        let old = &self.previous;
        ensure!(
            self.case == case
                && new.valid()
                && old.valid()
                && hash(&self.previous_verdict_sha256)
                && new.generation != old.generation
                && new.manifest_sha256 != old.manifest_sha256
                && new.image_sha256 != old.image_sha256
                && new.weston_sha256 != old.weston_sha256
                && new.launcher_sha256 != old.launcher_sha256,
            "missing or ambiguous recovery generations"
        );
        ensure!(
            new.manifest_sha256 == candidate.digest
                && new.manifest_sha256 == probe.manifest_sha256
                && new.image_sha256 == probe.image_sha256
                && new.runtime_id == probe.runtime_id
                && new.weston_sha256 == probe.weston_sha256,
            "recovery refers to another deployment"
        );
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Gate {
    Accepted,
    GenerationMismatch,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pair {
    image_sha256: String,
    weston_sha256: String,
    launcher_sha256: String,
    weston: Gate,
    launcher: Gate,
    activated: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Process {
    pid: u32,
    mapped_image_sha256: String,
    delayed_image_sha256: String,
    cache_namespace: String,
}

impl Process {
    fn retained(&self, image: &str) -> Result<bool> {
        ensure!(
            self.pid != 0
                && hash(&self.mapped_image_sha256)
                && hash(&self.delayed_image_sha256)
                && !self.cache_namespace.trim().is_empty(),
            "missing mapping, delayed load or cache observation"
        );
        Ok(self.mapped_image_sha256 == image && self.delayed_image_sha256 == image)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Grid {
    pairs: [Pair; 4],
    old_process: Process,
    new_process: Process,
}

impl Evidence<Grid> {
    fn grid(&self) -> Result<bool> {
        let grid = &self.observations;
        let mut seen = BTreeSet::new();
        let mut ok = true;
        let known = [&self.previous, &self.staged];
        for row in &grid.pairs {
            let runtime = known
                .iter()
                .position(|g| g.image_sha256 == row.image_sha256)
                .context("unknown Runtime 1 image")?;
            let peer = known
                .iter()
                .position(|g| {
                    g.weston_sha256 == row.weston_sha256 && g.launcher_sha256 == row.launcher_sha256
                })
                .context("unknown Weston and Launcher pair")?;
            ensure!(seen.insert((runtime, peer)), "duplicate generation pair");
            let matched = runtime == peer;
            ok &= matches!(row.weston, Gate::Accepted) == matched
                && matches!(row.launcher, Gate::Accepted) == matched
                && (matched || !row.activated);
        }
        let before = &grid.old_process;
        let after = &grid.new_process;
        ok &= before.retained(&self.previous.image_sha256)?;
        ok &= after.retained(&self.staged.image_sha256)?;
        Ok(ok && before.pid != after.pid && before.cache_namespace != after.cache_namespace)
    }
}

// Immutable fields of runtime/launcher_flip.h, copied at submit and at
// completion. Sequence numbers may wrap and do not identify requests.
#[derive(Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Ticket {
    trial: u64,
    display: u64,
    frame: u64,
    cookie: u64,
    crtc: u32,
    framebuffer: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Completion {
    ticket: Ticket,
    // A wrap to zero is valid. Never identify a completion by sequence.
    #[serde(rename = "sequence")]
    _sequence: u32,
    sec: u32,
    usec: u32,
    current_fb: u32,
    visible: bool,
    drm_master: bool,
    old_bo_releases: u32,
    readback_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Trial {
    request: Ticket,
    page_flip: Completion,
    vendor: String,
    renderer: String,
    gl_error: u32,
    // Relative to the launch of the supervised process, on one clock.
    submitted_ns: u64,
    completed_ns: u64,
    confirm_ns: u64,
    confirm_count: u32,
    confirm_generation: String,
    confirm_manifest_sha256: String,
    confirm_cookie: u64,
    committed_generation: String,
}

// Match gizlet-ota-boot generation_pattern and g31_trial::Trial::begin.
fn trial_tag(g: &Generation) -> Result<u64> {
    let (version, suffix) = g
        .generation
        .strip_prefix('v')
        .and_then(|s| s.rsplit_once('.'))
        .context("missing OTA generation")?;
    let number = |part: &str| {
        (1..=9).contains(&part.len())
            && (part == "0" || !part.starts_with('0'))
            && part.bytes().all(|b| b.is_ascii_digit())
    };
    let (version, dev) = version
        .split_once("-dev.")
        .map_or((version, None), |(v, n)| (v, Some(n)));
    ensure!(
        suffix.len() == 6
            && suffix.bytes().all(|b| b.is_ascii_alphanumeric())
            && version.split('.').count() == 3
            && version.split('.').all(number)
            && dev.is_none_or(number),
        "invalid OTA generation"
    );
    let digest = Sha256::digest(format!("{}\0{}", g.generation, g.manifest_sha256));
    Ok(u64::from_le_bytes(digest[..8].try_into()?).max(1))
}

impl Evidence<Trial> {
    fn trial(&self) -> Result<bool> {
        let t = &self.observations;
        let r = &t.request;
        let flip = &t.page_flip;
        ensure!(
            r.trial == trial_tag(&self.staged)?
                && r.display > 0
                && r.frame > 0
                && r.cookie > 0
                && r.crtc > 0
                && r.framebuffer > 0
                && *r == flip.ticket,
            "unmatched Launcher request or completion"
        );
        ensure!(
            flip.usec < 1_000_000
                && hash(&flip.readback_sha256)
                && !t.vendor.is_empty()
                && !t.renderer.is_empty()
                && hash(&t.confirm_manifest_sha256)
                && !t.confirm_generation.is_empty()
                && !t.committed_generation.is_empty()
                && t.submitted_ns < t.completed_ns,
            "incomplete Launcher observation"
        );
        Ok(flip.current_fb == r.framebuffer
            && flip.visible
            && flip.drm_master
            && flip.old_bo_releases == 1
            && t.vendor == "Gizlet"
            && t.renderer == "Mali-G31 (Gizlet G31)"
            && t.gl_error == 0
            && t.completed_ns <= t.confirm_ns
            && t.confirm_ns < 45_000_000_000
            && t.confirm_count == 1
            && t.confirm_generation == self.staged.generation
            && t.confirm_manifest_sha256 == self.staged.manifest_sha256
            && t.confirm_cookie == r.cookie
            && t.committed_generation == self.staged.generation)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Drill {
    fault: String,
    attempted_generation: String,
    active_before_interrupt: Option<Generation>,
    confirmations: u32,
    restored: Generation,
    launcher_visible: bool,
    frame_id: u64,
    readback_sha256: String,
    saves_before_sha256: String,
    saves_after_sha256: String,
    old_process_intact: bool,
}

impl Evidence<Vec<Drill>> {
    fn drills(&self, faults: &[&str]) -> Result<bool> {
        let mut required = faults.iter().copied().collect::<BTreeSet<_>>();
        let mut ok = true;
        for drill in &self.observations {
            ensure!(
                required.remove(drill.fault.as_str())
                    && drill.attempted_generation == self.staged.generation,
                "foreign or repeated recovery drill"
            );
            ensure!(
                drill.restored.valid()
                    && drill.frame_id > 0
                    && hash(&drill.readback_sha256)
                    && hash(&drill.saves_before_sha256)
                    && hash(&drill.saves_after_sha256),
                "incomplete recovery observation"
            );
            if self.case == "HOST-ROLLBACK" {
                let active = drill
                    .active_before_interrupt
                    .as_ref()
                    .context("missing H700 switch before interruption")?;
                ensure!(active.valid(), "invalid active H700 generation");
                ok &= *active == self.staged;
            } else {
                ensure!(
                    drill.active_before_interrupt.is_none(),
                    "unexpected host switch"
                );
            }
            ok &= drill.confirmations == 0
                && drill.restored == self.previous
                && drill.launcher_visible
                && drill.old_process_intact
                && drill.saves_before_sha256 == drill.saves_after_sha256;
        }
        ensure!(required.is_empty(), "missing recovery drills {required:?}");
        Ok(ok)
    }
}

pub(super) fn check(
    case: &str,
    evidence: Option<&Value>,
    probe: &Probe,
    candidate: &Candidate,
) -> Result<(Outcome, Option<Deployment>)> {
    let read = || evidence.context("missing recovery observations");
    let (ok, deployment) = match case {
        "MIXED-GENERATION" => {
            let data = Evidence::<Grid>::deserialize(read()?)?;
            data.bind(case, probe, candidate)?;
            (data.grid()?, data.deployment())
        }
        "OTA-19" => {
            ensure!(probe.host == "gizlet-os", "OTA requires Gizlet OS");
            let data = Evidence::<Trial>::deserialize(read()?)?;
            data.bind(case, probe, candidate)?;
            (data.trial()?, data.deployment())
        }
        "ROLLBACK" | "OTA-ROLLBACK" | "HOST-ROLLBACK" => {
            let data = Evidence::<Vec<Drill>>::deserialize(read()?)?;
            data.bind(case, probe, candidate)?;
            let ok = match case {
                "OTA-ROLLBACK" => {
                    ensure!(probe.host == "gizlet-os", "OTA requires Gizlet OS");
                    trial_tag(&data.staged)?;
                    data.drills(&["manifest", "extension", "no_flip", "interrupted"])?
                }
                "HOST-ROLLBACK" => {
                    ensure!(
                        probe.host == "independent-linux"
                            && probe.board == "h700"
                            && hash(&probe.host_bundle_sha256),
                        "missing independent H700 host"
                    );
                    data.drills(&["interrupted"])?
                }
                _ => data.drills(&["probe", "application", "display"])?,
            };
            (ok, data.deployment())
        }
        _ => {
            ensure!(
                evidence.is_none(),
                "recovery observations on unrelated case"
            );
            return Ok((Outcome::Pass, None));
        }
    };
    Ok((
        if ok { Outcome::Pass } else { Outcome::Fail },
        Some(deployment),
    ))
}

pub(super) fn check_frames(case: &str, evidence: Option<&Value>, frames: &[Frame]) -> Result<()> {
    if case == "OTA-19" {
        let data = Evidence::<Trial>::deserialize(evidence.context("missing Launcher trial")?)?;
        let flip = data.observations.page_flip;
        // Compare the raw KMS event timestamp in its own clock domain.
        // The watchdog intervals are measured against a different origin.
        let flip_ns = u64::from(flip.sec) * 1_000_000_000 + u64::from(flip.usec) * 1000;
        ensure!(
            frames.iter().any(|f| f.frame_id == flip.ticket.frame
                && f.flip_ns == flip_ns
                && f.readback_sha256 == flip.readback_sha256),
            "no readback for the completed Launcher frame"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn generation(new: bool) -> Value {
        let (id, sha, image, weston, launcher, runtime) = if new {
            ("v1.2.3-dev.7.abc123", "a", "b", "c", "d", "r1-1234abcd")
        } else {
            ("v1.2.2.a0b1c2", "1", "2", "3", "4", "r1-00112233")
        };
        json!({"generation":id,"manifest_sha256":sha.repeat(64),"image_sha256":image.repeat(64),
            "weston_sha256":weston.repeat(64),"launcher_sha256":launcher.repeat(64),"runtime_id":runtime})
    }

    fn data(case: &str, observations: Value) -> Value {
        json!({"case":case,"staged":generation(true),"previous":generation(false),
            "previous_verdict_sha256":"5".repeat(64),"observations":observations})
    }

    fn run(case: &str, value: Option<&Value>, independent: bool) -> Result<Outcome> {
        let new = generation(true);
        let pin = "a".repeat(64);
        let candidate = Candidate {
            digest: pin.clone(),
            abi: Default::default(),
            qualification: "development".into(),
        };
        let (board, host) = if independent {
            ("h700", "independent-linux")
        } else {
            ("r36s", "gizlet-os")
        };
        let probe:Probe = serde_json::from_value(json!({
            "board":board,"soc":if independent {"h700"} else {"rk3326"},"native":[640,480],"host":host,
            "model":"test","revision":"test","panel":"test","gpu":"mali-g31",
            "source":"hardware","render_node":"/dev/dri/renderD128","kernel_sha256":pin,
            "dtb_sha256":pin,"image_sha256":new["image_sha256"], "weston_sha256":new["weston_sha256"],
            "runtime_id":new["runtime_id"],"manifest_sha256":pin,"plan_sha256":pin,
            "loaded":{},"host_bundle_sha256":if independent {pin.as_str()} else {""}
        })).unwrap();
        check(case, value, &probe, &candidate).map(|(outcome, _)| outcome)
    }

    fn mutate(value: &Value, key: &str, bad: Value) -> Result<Outcome> {
        let mut altered = value.clone();
        *altered.pointer_mut(key).unwrap() = bad;
        run(value["case"].as_str().unwrap(), Some(&altered), false)
    }

    #[test]
    fn only_recovery_cases_accept_and_require_their_own_evidence() {
        for case in [
            "OTA-19",
            "MIXED-GENERATION",
            "OTA-ROLLBACK",
            "ROLLBACK",
            "HOST-ROLLBACK",
        ] {
            assert!(run(case, None, false).is_err());
            assert!(run(case, Some(&json!({"passed":true})), false).is_err());
        }
        assert!(matches!(run("LEAKS", None, false), Ok(Outcome::Pass)));
        assert!(run("LEAKS", Some(&json!({})), false).is_err());
    }

    #[test]
    fn pairings_are_exhaustive_and_processes_keep_their_own_image() {
        let pair = |runtime: bool, peer: bool| {
            let status = if runtime == peer {
                "accepted"
            } else {
                "generation_mismatch"
            };
            json!({"image_sha256":generation(runtime)["image_sha256"],
                "weston_sha256":generation(peer)["weston_sha256"],
                "launcher_sha256":generation(peer)["launcher_sha256"],
                "launcher":status,"weston":status,"activated":runtime==peer})
        };
        let process = |new: bool| {
            let image = &generation(new)["image_sha256"];
            json!({"pid":if new {32} else {18},"mapped_image_sha256":image,
                "delayed_image_sha256":image,"cache_namespace":if new {"new"} else {"old"}})
        };
        let case = "MIXED-GENERATION";
        let input = data(
            case,
            json!({
                "pairs":[pair(true,true),pair(false,false),pair(true,false),pair(false,true)],
                "new_process":process(true),"old_process":process(false)
            }),
        );
        assert!(matches!(run(case, Some(&input), false), Ok(Outcome::Pass)));
        for (key, bad) in [
            ("/staged/image_sha256", json!("e".repeat(64))),
            ("/staged/runtime_id", json!("r1-aabbccdd")),
            ("/staged/weston_sha256", json!("e".repeat(64))),
            ("/staged/manifest_sha256", json!("e".repeat(64))),
            ("/previous_verdict_sha256", json!("0".repeat(64))),
            ("/observations/pairs/0", pair(false, false)),
            (
                "/observations/pairs/2/launcher_sha256",
                json!("d".repeat(64)),
            ),
            ("/observations/pairs/1/launcher", json!("unknown")),
        ] {
            assert!(mutate(&input, key, bad).is_err(), "{key}");
        }
        for (key, bad) in [
            (
                "/observations/pairs/0/launcher",
                json!("generation_mismatch"),
            ),
            ("/observations/pairs/1/weston", json!("generation_mismatch")),
            ("/observations/pairs/2/launcher", json!("accepted")),
            ("/observations/pairs/3/activated", json!(true)),
            (
                "/observations/old_process/delayed_image_sha256",
                json!("b".repeat(64)),
            ),
            ("/observations/new_process/cache_namespace", json!("old")),
            ("/observations/new_process/pid", json!(18)),
        ] {
            assert!(
                matches!(mutate(&input, key, bad), Ok(Outcome::Fail)),
                "{key}"
            );
        }
    }

    fn trial() -> Value {
        // Independent SHA-256 prefix 57 1c e8 b9 93 95 b6 7b, little-endian.
        let ticket = json!({"trial":0x7bb6_9593_b9e8_1c57u64,"display":9,"cookie":3,"frame":4,"crtc":14,"framebuffer":15});
        let generation = generation(true);
        data(
            "OTA-19",
            json!({
                "request":ticket,"page_flip":{"ticket":ticket,"sequence":0,"sec":1,"usec":2345,
                    "visible":true,"drm_master":true,"current_fb":15,"old_bo_releases":1,
                    "readback_sha256":"f".repeat(64)},
                "vendor":"Gizlet","renderer":"Mali-G31 (Gizlet G31)","gl_error":0,
                "submitted_ns":1000,"completed_ns":3000,"confirm_ns":4000,"confirm_count":1,
                "confirm_generation":generation["generation"],"confirm_manifest_sha256":generation["manifest_sha256"],
                "confirm_cookie":3,"committed_generation":generation["generation"]
            }),
        )
    }

    #[test]
    fn launcher_correlates_the_private_ticket_including_sequence_wrap() {
        let v = trial();
        assert!(matches!(run("OTA-19", Some(&v), false), Ok(Outcome::Pass)));
        assert!(run("OTA-19", Some(&v), true).is_err());
        let mut frame = Frame {
            frame_id: 4,
            submit_id: 9,
            input_ns: 1,
            flip_ns: 1_002_345_000,
            readback_sha256: "f".repeat(64),
        };
        let frames = |f: &Frame| check_frames("OTA-19", Some(&v), std::slice::from_ref(f));
        frames(&frame).unwrap();
        frame.frame_id += 1;
        assert!(frames(&frame).is_err());
        frame.frame_id -= 1;
        frame.flip_ns += 1000;
        assert!(frames(&frame).is_err());
        frame.flip_ns -= 1000;
        frame.readback_sha256 = "e".repeat(64);
        assert!(frames(&frame).is_err());
        for field in ["trial", "display", "cookie", "frame", "crtc", "framebuffer"] {
            assert!(
                mutate(
                    &v,
                    &format!("/observations/page_flip/ticket/{field}"),
                    json!(1)
                )
                .is_err()
            );
        }
        for (key, bad) in [
            ("page_flip/usec", json!(1_000_000)),
            ("page_flip", Value::Null),
            ("completed_ns", json!(999)),
            ("confirm_manifest_sha256", json!("bad")),
        ] {
            assert!(
                mutate(&v, &format!("/observations/{key}"), bad).is_err(),
                "{key}"
            );
        }
        for (key, bad) in [
            ("page_flip/current_fb", json!(99)),
            ("page_flip/old_bo_releases", json!(2)),
            ("page_flip/visible", json!(false)),
            ("page_flip/drm_master", json!(false)),
            ("vendor", json!("unknown")),
            ("renderer", json!("llvmpipe")),
            ("gl_error", json!(1280)),
            ("confirm_count", json!(2)),
            ("confirm_ns", json!(45_000_000_000u64)),
            ("confirm_ns", json!(2999)),
            ("confirm_cookie", json!(4)),
            ("confirm_generation", json!("stale")),
            ("committed_generation", json!("stale")),
            ("confirm_manifest_sha256", json!("1".repeat(64))),
        ] {
            assert!(
                matches!(
                    mutate(&v, &format!("/observations/{key}"), bad),
                    Ok(Outcome::Fail)
                ),
                "{key}"
            );
        }
    }

    fn drills(case: &str, faults: &[&str]) -> Value {
        let rows = faults.iter().map(|fault| json!({
            "fault":fault,"attempted_generation":generation(true)["generation"],"confirmations":0,
            "active_before_interrupt":(case=="HOST-ROLLBACK").then(|| generation(true)),
            "restored":generation(false),"launcher_visible":true,"frame_id":6,
            "readback_sha256":"f".repeat(64),"saves_before_sha256":"6".repeat(64),
            "saves_after_sha256":"6".repeat(64),"old_process_intact":true
        })).collect();
        data(case, Value::Array(rows))
    }

    #[test]
    fn rollback_checks_the_whole_previous_deployment_without_cross_host_credit() {
        let ota = drills(
            "OTA-ROLLBACK",
            &["manifest", "extension", "no_flip", "interrupted"],
        );
        let host = drills("HOST-ROLLBACK", &["interrupted"]);
        let runtime = drills("ROLLBACK", &["probe", "application", "display"]);
        for (case, v, independent) in [
            ("OTA-ROLLBACK", &ota, false),
            ("HOST-ROLLBACK", &host, true),
            ("ROLLBACK", &runtime, false),
        ] {
            assert!(matches!(run(case, Some(v), independent), Ok(Outcome::Pass)));
            let mut short = v.clone();
            short["observations"].as_array_mut().unwrap().pop();
            assert!(run(case, Some(&short), independent).is_err());
        }
        assert!(run("HOST-ROLLBACK", Some(&host), false).is_err());
        let mut invalid = host.clone();
        invalid["observations"][0]["active_before_interrupt"] = Value::Null;
        assert!(run("HOST-ROLLBACK", Some(&invalid), true).is_err());
        invalid["observations"][0]["active_before_interrupt"] = generation(false);
        assert!(matches!(
            run("HOST-ROLLBACK", Some(&invalid), true),
            Ok(Outcome::Fail)
        ));
        assert!(run("OTA-ROLLBACK", Some(&ota), true).is_err());
        assert!(run("ROLLBACK", Some(&ota), false).is_err());
        assert!(mutate(&ota, "/observations/1/fault", json!("manifest")).is_err());
        assert!(mutate(&ota, "/observations/0/attempted_generation", json!("stale")).is_err());
        for (key, bad) in [
            ("confirmations", json!(1)),
            ("launcher_visible", json!(false)),
            ("saves_after_sha256", json!("7".repeat(64))),
            ("old_process_intact", json!(false)),
            ("restored", generation(true)),
            ("restored/weston_sha256", json!("c".repeat(64))),
        ] {
            assert!(
                matches!(
                    mutate(&ota, &format!("/observations/2/{key}"), bad),
                    Ok(Outcome::Fail)
                ),
                "{key}"
            );
        }
    }
}
