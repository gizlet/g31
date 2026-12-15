use super::*;
use std::{fs, os::unix::fs::DirBuilderExt, process::Command, time::Instant};
use vk::PipelineCreateFlags as Flags;

const TEST: &str = "device::cache::implicit::tests::cross_process_warmup";
const MODE: &str = "G31_VK_CACHE_CHECK_CHILD";
fn words(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}
fn programs() -> Vec<Key> {
    let v = words(include_bytes!(
        "../../../../../compiler/tests/shaders/vulkan-sampled.vert.spv"
    ));
    let f = words(include_bytes!(
        "../../../../../compiler/tests/shaders/vulkan-sampled.frag.spv"
    ));
    let c = words(include_bytes!(
        "../../../../../compiler/tests/shaders/local-size-id.spv"
    ));
    let mut programs = vec![Key::graphics(&v, c"main", &f, c"main").unwrap()];
    for lanes in [1, 7, 13] {
        programs.push(Key::compute(&c, c"main", &[[5, lanes]]).unwrap());
    }
    programs
}
fn app(name: &CStr) -> [u8; 32] {
    let info = vk::ApplicationInfo::default()
        .application_name(name)
        .engine_name(c"g31-test")
        .application_version(1)
        .api_version(vk::API_VERSION_1_3);
    unsafe { application(&info) }
}

fn run(mode: &str) {
    let name = if mode == "other-app" {
        c"different"
    } else {
        c"first"
    };
    let id = app(name);
    let revision = if mode == "other-revision" {
        0x2001
    } else {
        0x1000
    };
    let api = unsafe {
        g31_abi::resolve(
            g31_core::g31_get_api_v1,
            g31_abi::COMPUTE | g31_abi::GRAPHICS_TABLE_FEATURES,
        )
        .unwrap()
    };
    // This is a CPU compiler test. The borrowed ABI receives no GPU calls.
    let render = Arc::new(queue::Render {
        api,
        device: ptr::null_mut(),
    });
    let mut d = Logical::new(
        queue::Queue::from_render(render, 4).unwrap(),
        unsafe { &*(api.compute)() },
        false,
        false,
    );
    d.gpu_id = 0x7003;
    d.revision = revision;
    d.cache_control = true;
    d.maintenance4 = true;
    let start = Instant::now();
    d.programs = Programs::with_disk(&d, id);
    d.programs.join();
    let startup = start.elapsed().as_nanos();
    let keys = programs();
    let warm = mode == "warm" || mode == "restored";
    let fail = Flags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
    let mut first = Vec::new();
    let mut reused = Vec::new();
    for key in &keys {
        let start = Instant::now();
        let probe = obtain(&d, None, key.clone(), fail);
        let (p, reported) = if warm {
            probe.unwrap()
        } else {
            assert_eq!(probe.err(), Some(vk::Result::PIPELINE_COMPILE_REQUIRED));
            obtain(&d, None, key.clone(), Flags::empty()).unwrap()
        };
        first.push(start.elapsed().as_nanos());
        // Internal reuse cannot set APPLICATION_PIPELINE_CACHE_HIT.
        assert!(!reported);
        let start = Instant::now();
        let (again, reported) = obtain(&d, None, key.clone(), fail).unwrap();
        reused.push(start.elapsed().as_nanos());
        assert!(Arc::ptr_eq(&p, &again) && !reported);
    }
    drop(d);
    if mode != "disabled" {
        let file = Disk::open(uuid(0x7003, revision), id).unwrap();
        let mut data = file.read().unwrap();
        let found = blob::parse(0x7003, revision, &data).unwrap();
        assert_eq!(keys.len(), found.len());
        assert!(keys.iter().all(|k| found.contains(k)));
        if mode == "warm" {
            *data.last_mut().unwrap() ^= 1;
            file.write(&data).unwrap();
        }
    }
    eprintln!("cache mode={mode} preload_ns={startup} first_ns={first:?} reuse_ns={reused:?}");
}

#[test]
#[ignore = "isolated compiler subprocesses with a private cache directory"]
fn cross_process_warmup() {
    if let Ok(mode) = std::env::var(MODE) {
        run(&mode);
        return;
    }
    let root = std::env::temp_dir().canonicalize().unwrap().join(format!(
        "g31-vk-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::DirBuilder::new().mode(0o700).create(&root).unwrap();
    let exe = std::env::current_exe().unwrap();
    for mode in [
        "cold",
        "other-app",
        "other-revision",
        "warm",
        "damaged",
        "restored",
        "disabled",
    ] {
        let mut cmd = Command::new(&exe);
        cmd.args(["--ignored", "--exact", TEST, "--nocapture"])
            .env(MODE, mode)
            .env_remove("G31_DIAGNOSTIC")
            .env_remove("G31_RENDER_NODE");
        if mode == "disabled" {
            cmd.env_remove("XDG_CACHE_HOME");
        } else {
            cmd.env("XDG_CACHE_HOME", &root);
        }
        let output = cmd.output().unwrap();
        let log = String::from_utf8_lossy(&output.stderr);
        eprint!("{log}");
        assert!(output.status.success() && log.contains(&format!("cache mode={mode} ")));
    }
    fs::remove_dir_all(root).unwrap();
    eprintln!(
        "cross-process cache, application isolation, revision, corruption and memory fallback verified"
    );
}
