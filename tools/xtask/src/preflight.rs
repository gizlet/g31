//! Local prerequisites only. No device is opened, and no connection, mode
//! change, mount, benchmark, game or driver submission is attempted.
//! External inputs are regular files in G31_ASSETS (default runs/inputs)
//! named after the workload keys, plus benchmark_policy and h700_host.

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env,
    ffi::CString,
    fs,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
};

const PROFILES: [&str; 3] = [
    include_str!("../../../profiles/boards/r36s.toml"),
    include_str!("../../../profiles/boards/r36max2.toml"),
    include_str!("../../../profiles/boards/h700.toml"),
];

#[derive(Deserialize)]
struct Board {
    id: String,
    soc: String,
    native: [u32; 2],
    host: String,
    #[serde(default)]
    host_bundle_sha256: String,
}

#[derive(Deserialize)]
struct Workloads {
    workloads: BTreeMap<String, String>,
}
#[derive(Deserialize)]
struct Budgets {
    policy_sha256: String,
}

fn readable(path: &Path) -> Option<Vec<u8>> {
    if !path.is_file() {
        return None;
    }
    fs::read(path).ok()
}

fn text(path: &Path) -> Option<String> {
    let data = readable(path)?;
    let s = std::str::from_utf8(&data)
        .ok()?
        .trim_matches(['\0', '\n', ' ', '\r']);
    (!s.is_empty()).then(|| s.to_owned())
}

fn effective_access(path: &Path, mode: i32) -> bool {
    let Ok(c) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: the terminated path is live. AT_EACCESS selects the actual
    // calling identity and includes ACLs without opening the device.
    unsafe { libc::faccessat(libc::AT_FDCWD, c.as_ptr(), mode, libc::AT_EACCESS) == 0 }
}

#[cfg(target_os = "linux")]
fn character_device(path: &Path, minor: u32) -> bool {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let Ok(meta) = path.symlink_metadata() else {
        return false;
    };
    meta.file_type().is_char_device()
        && libc::major(meta.rdev()) == 226
        && libc::minor(meta.rdev()) == minor
}

#[cfg(not(target_os = "linux"))]
fn character_device(_: &Path, _: u32) -> bool {
    false
}

fn node(root: &Path, name: &str, minor: u32) -> bool {
    let dev = root.join("dev/dri").join(name);
    if !character_device(&dev, minor) {
        return false;
    }
    let sys = root.join("sys/class/drm").join(name);
    text(&sys.join("dev")).is_some_and(|s| s == format!("226:{minor}"))
        && effective_access(&dev, libc::R_OK | libc::W_OK)
}

fn render_nodes(root: &Path) -> Vec<String> {
    let mut nodes = Vec::new();
    for minor in 128..=191 {
        let name = format!("renderD{minor}");
        let driver = root.join("sys/class/drm").join(&name).join("device/driver");
        if node(root, &name, minor)
            && fs::read_link(driver).is_ok_and(|d| d.file_name().is_some_and(|d| d == "panfrost"))
        {
            nodes.push(format!("/dev/dri/{name}"));
        }
    }
    nodes
}

fn panel(root: &Path, native: [u32; 2]) -> Option<(String, bool)> {
    if native.contains(&0) {
        return None;
    }
    let mode = format!("{}x{}", native[0], native[1]);
    let mut candidates = Vec::new();
    for entry in fs::read_dir(root.join("sys/class/drm")).ok()?.flatten() {
        let name = entry.file_name().into_string().ok()?;
        let Some((card, _)) = name.split_once("-DSI-") else {
            continue;
        };
        let Some(minor) = card
            .strip_prefix("card")
            .and_then(|v| v.parse::<u32>().ok())
        else {
            continue;
        };
        let path = entry.path();
        if minor < 64
            && text(&path.join("status")).as_deref() == Some("connected")
            && text(&path.join("modes")).is_some_and(|s| s.lines().any(|line| line == mode))
        {
            let accessible = node(root, card, minor);
            candidates.push((name, accessible));
        }
    }
    candidates.sort_by_key(|(name, ok)| (!ok, name.clone()));
    candidates.into_iter().next()
}

fn device_tree(root: &Path) -> (Option<String>, Vec<String>) {
    for relative in [
        "sys/firmware/devicetree/base",
        "sys/device-tree",
        "proc/device-tree",
    ] {
        let path = root.join(relative);
        if let Some(data) = readable(&path.join("compatible")) {
            let compatible = data
                .split(|b| *b == 0)
                .filter(|v| !v.is_empty())
                .filter_map(|v| std::str::from_utf8(v).ok().map(str::to_owned))
                .collect();
            return (text(&path.join("model")), compatible);
        }
    }
    (None, Vec::new())
}

fn rk_board(id: &str, model: Option<&str>, compatible: &[String]) -> bool {
    // The R36S DT also lists a generic r35s fallback. Match the board token
    // and the model of the same revision, not the fallback or a substring.
    let Some((family, model)) = compatible.first().zip(model) else {
        return false;
    };
    compatible.iter().any(|s| s == "rockchip,rk3326")
        && matches!(
            (id, family.as_str(), model),
            ("r36s", "gameconsole,r36s-v30", "Game Console R36S V30")
                | ("r36s", "gameconsole,r36s-v12", "Game Console R36S V12")
                | ("r36s", "gameconsole,r36s-v20", "Game Console R36S V20")
                | ("r36max2", "gameconsole,r36max-1024", "R36MAX2 (1024x768)")
        )
}

fn digest(path: &Path) -> Result<String> {
    ensure!(
        path.is_file() && !path.is_symlink(),
        "missing or irregular input"
    );
    let mut hash = Sha256::new();
    let n = std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
    ensure!(n > 0, "empty input");
    Ok(format!("{:x}", hash.finalize()))
}

fn asset(base: &Path, name: &str, pin: &str) -> Value {
    let path = base.join(name);
    let mut blockers = vec![];
    let exists = path.is_file() && !path.is_symlink();
    if !exists {
        blockers.push("missing regular input");
    }
    let mut matched = false;
    if pin.is_empty() {
        blockers.push("no reviewed SHA-256");
    } else if exists {
        match digest(&path) {
            Ok(hash) if hash == pin => matched = true,
            Ok(_) => blockers.push("digest mismatch"),
            Err(_) => blockers.push("empty or unreadable"),
        }
    }
    json!({"name":name,"present":exists,"pinned":!pin.is_empty(),"verified":matched,"blockers":blockers})
}

#[cfg(target_os = "linux")]
fn readonly_mount(path: &Path) -> bool {
    let Ok(c) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    let mut flags = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: the output is read only on successful initialization.
    unsafe {
        libc::statvfs(c.as_ptr(), flags.as_mut_ptr()) == 0
            && flags.assume_init().f_flag & libc::ST_RDONLY != 0
    }
}

#[cfg(not(target_os = "linux"))]
fn readonly_mount(_: &Path) -> bool {
    false
}

fn runtime_checks(runtime: &Path) -> Result<String> {
    let id = text(&runtime.join("runtime-id")).context("missing runtime-id")?;
    ensure!(
        id.strip_prefix("r1-")
            .is_some_and(|s| s.len() == 8 && s.bytes().all(|b| b.is_ascii_hexdigit())),
        "invalid runtime-id"
    );
    let doc: Value = serde_json::from_slice(
        &readable(&runtime.join("share/doc/g31/graphics.json"))
            .context("missing driver manifest")?,
    )?;
    ensure!(
        doc["schema"] == 1 && doc["target"] == crate::build::TARGET,
        "invalid driver manifest"
    );
    for name in [
        "lib/libgbm.so.1",
        "lib/libEGL_g31.so.0",
        "lib/libg31_core.so.1",
        "lib/libvulkan_g31.so",
        "share/glvnd/egl_vendor.d/50_g31.json",
        "share/vulkan/icd.d/g31_icd.json",
        "share/doc/g31/NOTICE",
    ] {
        ensure!(
            doc["files"][format!("runtime/{name}")]
                == digest(&runtime.join(name))
                    .with_context(|| format!("missing runtime file {name}"))?,
            "runtime digest mismatch: {name}"
        );
    }
    ensure!(
        !effective_access(runtime, libc::W_OK) && readonly_mount(runtime),
        "runtime is not mounted read-only"
    );
    Ok(id)
}

struct Host<'a> {
    root: &'a Path,
    assets: &'a Path,
    runtime: &'a Path,
    cache: &'a Path,
    uid: u32,
}

fn inspect_host(host: Host<'_>, profile: &str) -> Result<Value> {
    let root = host.root;
    let mut boards = Vec::new();
    for spec in PROFILES {
        let board: Board = toml::from_str(spec)?;
        if profile == "all" || profile == board.id {
            boards.push(board);
        }
    }
    ensure!(!boards.is_empty(), "expected r36s, r36max2, h700 or all");
    let workloads: Workloads = toml::from_str(include_str!("../../../profiles/p0.toml"))?;
    let budget: Budgets = toml::from_str(include_str!("../../../profiles/bench.toml"))?;
    let mut assets = workloads
        .workloads
        .iter()
        .map(|(k, v)| asset(host.assets, k, v))
        .collect::<Vec<_>>();
    let mut reviewed = asset(host.assets, "benchmark_policy", &budget.policy_sha256);
    if reviewed["verified"] == true
        && let Err(e) =
            crate::verdict::verify_benchmark_policy(&host.assets.join("benchmark_policy"), profile)
    {
        reviewed["verified"] = json!(false);
        reviewed["blockers"] = json!([format!("invalid reviewed benchmark policy: {e:#}")]);
    }
    assets.push(reviewed);
    let (model, compatible) = device_tree(root);
    let kernel = text(&root.join("proc/sys/kernel/osrelease"));
    let nodes = render_nodes(root);
    let runtime = runtime_checks(host.runtime);
    let weston = "weston/lib/libGLX_g31.so.0";
    let manifest = readable(&host.runtime.join("share/doc/g31/graphics.json"))
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
    let weston_pin = manifest
        .as_ref()
        .and_then(|doc| doc["files"][weston].as_str())
        .unwrap_or("");
    assets.push(asset(host.assets, weston, weston_pin));
    let mut profiles = vec![];
    let mut ready = true;
    for board in boards {
        let mut blockers = Vec::new();
        let mut require = |ok: bool, name: &str| {
            if !ok {
                blockers.push(name.to_string());
            }
        };
        require(
            cfg!(all(target_os = "linux", target_arch = "aarch64")),
            "requires Linux AArch64",
        );
        require(
            host.uid != 0,
            "requires the unprivileged application identity",
        );
        require(!nodes.is_empty(), "no accessible Panfrost render node");
        require(
            host.cache.is_dir() && effective_access(host.cache, libc::W_OK | libc::X_OK),
            "no writable cache directory",
        );
        if let Err(e) = &runtime {
            require(false, &format!("Runtime 1: {e:#}"));
        }
        let display = panel(root, board.native);
        require(display.is_some(), "missing native panel mode");
        require(
            display.as_ref().is_some_and(|(_, ok)| *ok),
            "no accessible KMS device for native panel",
        );
        if board.soc == "rk3326" {
            require(
                rk_board(&board.id, model.as_deref(), &compatible),
                "device tree does not match RK3326 board and revision",
            );
            require(
                kernel.as_ref().is_some_and(|k| {
                    k == "7.1.2" || k.starts_with("7.1.2-") || k.starts_with("7.1.2+")
                }),
                "requires the pinned Linux 7.1.2 kernel",
            );
            require(
                root.join("usr/lib/gizlet/gizlet-runtime").is_file(),
                "missing Gizlet OS runtime manager",
            );
        } else {
            assets.push(asset(host.assets, "h700_host", &board.host_bundle_sha256));
            require(kernel.is_some(), "missing H700 Linux version");
            // Until this board is selected, neither a generic family string
            // nor a detected render node can establish identity.
            require(
                false,
                "H700 model, revision, panel and host kernel not bound",
            );
        }
        for input in &assets {
            if input["name"] == "h700_host" && board.id != "h700" {
                continue;
            }
            require(
                input["verified"] == true,
                &format!("unverified asset: {}", input["name"].as_str().unwrap()),
            );
        }
        ready &= blockers.is_empty();
        profiles.push(
            json!({"id":board.id,"soc":board.soc,"host":board.host,"native":board.native,
            "panel":display.as_ref().map(|v|&v.0),"blockers":blockers,"ready":blockers.is_empty()}),
        );
    }
    Ok(
        json!({"command":"preflight","submitted":false,"qualified":false, "unverified":["GPU revision and UAPI","display ownership","live rendering"],
        "exit":if ready{0}else{2},"status":if ready{"ready"}else{"incomplete"},
        "effective_uid":host.uid,"model":model,"compatible":compatible,"kernel":kernel,
        "runtime_id":runtime.ok(),"render_nodes":nodes,"assets":assets,"profiles":profiles}),
    )
}

pub fn inspect(profile: &str) -> Result<Value> {
    let path = |key: &str, fallback: &str| {
        env::var_os(key)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(fallback))
    };
    let assets = path("G31_ASSETS", "runs/inputs");
    let runtime = path("GIZLET_RUNTIME_1", "/data/device/runtime/1");
    let cache = path("XDG_CACHE_HOME", "/data/device/cache");
    // SAFETY: reads the effective uid without changing process credentials.
    let uid = unsafe { libc::geteuid() };
    inspect_host(
        Host {
            root: Path::new("/"),
            assets: &assets,
            runtime: &runtime,
            cache: &cache,
            uid,
        },
        profile,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture(PathBuf);
    impl Fixture {
        fn new(id: &str) -> Self {
            let root = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target")
                .join(format!("preflight-{id}-{}", std::process::id()));
            fs::create_dir_all(&root).unwrap();
            Self(root)
        }
        fn file(&self, name: &str, data: &[u8]) {
            let path = self.0.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, data).unwrap();
        }
        fn inspect(&self, id: &str, uid: u32) -> Result<Value> {
            inspect_host(
                Host {
                    root: &self.0,
                    assets: &self.0.join("inputs"),
                    runtime: &self.0.join("runtime"),
                    cache: &self.0.join("cache"),
                    uid,
                },
                id,
            )
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn exact_device_tree_tokens_and_panel_mode_without_touching_drm() {
        let fs = Fixture::new("boards");
        fs.file("sys/device-tree/model", b"Game Console R36S V30\0");
        fs.file(
            "sys/device-tree/compatible",
            b"gameconsole,r36s-v30\0gameconsole,r35s\0gameconsole,r36s\0rockchip,rk3326\0",
        );
        fs.file("proc/sys/kernel/osrelease", b"7.1.2-gizlet\n");
        fs.file("sys/class/drm/card0-DSI-1/status", b"connected\n");
        fs.file("sys/class/drm/card0-DSI-1/modes", b"640x480\n");
        fs.file("dev/dri/card0", b"regular files are not DRM devices");
        fs.file("dev/dri/renderD128", b"this fixture must never be accepted");
        let report = fs.inspect("all", 1000).unwrap();
        assert_eq!(report["profiles"].as_array().unwrap().len(), 3);
        assert_eq!(report["profiles"][0]["panel"], "card0-DSI-1");
        assert!(report["profiles"][1]["panel"].is_null());
        assert!(report["profiles"][2]["panel"].is_null());
        assert_eq!(report["render_nodes"], json!([]));
        assert_eq!(report["exit"], 2);
        assert_eq!(report["submitted"], false);
        assert_eq!(report["qualified"], false);
        let errors = |i: usize| report["profiles"][i]["blockers"].to_string();
        assert!(!errors(0).contains("device tree"));
        assert!(errors(1).contains("device tree"));
        assert!(errors(2).contains("H700 model"));
        assert!(!errors(0).contains("h700_host"));
        assert!(errors(2).contains("h700_host"));
        assert!(errors(0).contains("unverified asset: cts"));
        assert!(errors(0).contains("unverified asset: forge_mods"));
        assert!(errors(0).contains("no accessible KMS"));
    }

    #[test]
    fn no_substring_or_sibling_board_matches() {
        let ids = [
            "gameconsole,r36max-1024".to_string(),
            "gameconsole,eeclone".into(),
            "rockchip,rk3326".into(),
        ];
        assert!(rk_board("r36max2", Some("R36MAX2 (1024x768)"), &ids));
        assert!(!rk_board("r36s", Some("Game Console R36S V30"), &ids));
        assert!(!rk_board("r36max2", Some("R36MAX2"), &ids));
        assert!(!rk_board("r36max2", Some("R36MAX2 (1024x768)"), &ids[..2]));
        let fs = Fixture::new("kernel");
        fs.file("proc/sys/kernel/osrelease", b"7.1.20");
        let report = fs.inspect("r36s", 0).unwrap();
        let blockers = report["profiles"][0]["blockers"].to_string();
        assert!(blockers.contains("7.1.2 kernel") && blockers.contains("unprivileged"));
        assert!(fs.inspect("r36", 1000).is_err());
    }

    #[test]
    fn missing_unpinned_mismatched_and_symlinked_inputs_are_distinct() {
        let fs = Fixture::new("inputs");
        let content = b"local fixture";
        let pin = crate::build::digest(content);
        assert_eq!(asset(&fs.0, "cts", &pin)["present"], false);
        fs.file("cts", content);
        assert_eq!(asset(&fs.0, "cts", "")["verified"], false);
        assert_eq!(asset(&fs.0, "cts", &pin)["verified"], true);
        fs.file("cts", b"stale bytes");
        assert_eq!(
            asset(&fs.0, "cts", &pin)["blockers"],
            json!(["digest mismatch"])
        );
        std::os::unix::fs::symlink("cts", fs.0.join("alias")).unwrap();
        assert_eq!(asset(&fs.0, "alias", &pin)["present"], false);
    }
}
