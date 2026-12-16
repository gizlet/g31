use super::*;
use std::{
    env, fs,
    os::unix::fs::{PermissionsExt, symlink},
    thread,
};

struct Dir(PathBuf);
impl Dir {
    fn new(label: &str) -> Self {
        let root = env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("g31 runner ; {} {label}", std::process::id()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn sub(&self, name: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::create_dir(&path).unwrap();
        path
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
const LIMIT: Duration = Duration::from_secs(10);

#[test]
fn sends_one_absolute_path_and_keeps_both_logs() {
    let dir = Dir::new("argv");
    let alias = dir.0.join("runner");
    symlink("/bin/echo", &alias).unwrap();
    let echo = Runner::new(&alias).unwrap();
    fs::remove_file(&alias).unwrap();
    symlink("/bin/cat", &alias).unwrap();
    let q = serde_json::json!({"hello":"a file; $HOME", "n": [0,1,2]});
    let run = dir.sub("args");
    // collect() persists the task manifest before invoking its adapter.
    fs::write(run.join("manifest.json"), b"existing request identity").unwrap();
    assert_eq!(echo.invoke(&q, &run, LIMIT).unwrap(), 0);
    assert_eq!(
        fs::read(run.join("manifest.json")).unwrap(),
        b"existing request identity"
    );
    let arg = run.join("request.json");
    let mut want = arg.as_os_str().as_bytes().to_vec();
    want.push(b'\n');
    assert_eq!(fs::read(run.join("stdout.log")).unwrap(), want);
    assert!(fs::read(run.join("stderr.log")).unwrap().is_empty());
    let cat = Runner::new(&alias).unwrap();
    let out = dir.sub("echo");
    assert_eq!(cat.invoke(&q, &out, LIMIT).unwrap(), 0);
    let bytes = serde_json::to_vec(&q).unwrap();
    assert_eq!(fs::read(out.join("request.json")).unwrap(), bytes);
    assert_eq!(fs::read(out.join("stdout.log")).unwrap(), bytes);
    assert!(echo.invoke(&Value::Null, &out, LIMIT).is_err());
    assert_eq!(fs::read(out.join("stdout.log")).unwrap(), bytes);
}

#[test]
fn invalid_inputs_links_and_launch_failures_cannot_clobber_existing_files() {
    let root = Dir::new("paths");
    let exe = root.0.join("runner");
    fs::write(&exe, b"fixture").unwrap();
    fs::set_permissions(&exe, fs::Permissions::from_mode(0o600)).unwrap();
    for path in [Path::new("bin/cat"), root.0.as_path(), &exe] {
        assert!(Runner::new(path).is_err());
    }
    let runner = Runner::new(Path::new("/bin/cat")).unwrap();
    assert!(runner.invoke(&Value::Null, Path::new("."), LIMIT).is_err());
    let linked = root.0.join("linked");
    symlink(root.sub("real"), &linked).unwrap();
    assert!(runner.invoke(&Value::Null, &linked, LIMIT).is_err());
    for name in ["request.json", "stdout.log", "stderr.log"] {
        let dir = root.sub(name);
        symlink(&exe, dir.join(name)).unwrap();
        assert!(runner.invoke(&Value::Null, &dir, LIMIT).is_err());
        assert_eq!(fs::read(&exe).unwrap(), b"fixture");
    }
    fs::set_permissions(&exe, fs::Permissions::from_mode(0o700)).unwrap();
    let removed = Runner::new(&exe).unwrap();
    fs::remove_file(&exe).unwrap();
    let dir = root.sub("removed");
    assert!(removed.invoke(&Value::Null, &dir, LIMIT).is_err());
    for name in ["request.json", "stdout.log", "stderr.log"] {
        assert!(dir.join(name).is_file());
    }
}

const ROLE: &str = "G31_XTASK_PROCESS_TEST_CHILD";
fn probe(dir: &Path, role: &str) -> Command {
    let mut cmd = Command::new(env::current_exe().unwrap());
    let (_, module) = module_path!().split_once("::").unwrap();
    cmd.current_dir(dir)
        .args([
            "--exact",
            &format!("{module}::codes_and_signals"),
            "--nocapture",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .env(ROLE, role);
    cmd
}

fn fixture(role: &str) -> ! {
    match role {
        "signal" => {
            // SAFETY: this is a disposable child, not the parent test.
            unsafe {
                libc::raise(libc::SIGKILL);
            }
            unreachable!()
        }
        "check-inheritance" => {
            check_inheritance(&env::current_dir().unwrap());
            std::process::exit(0)
        }
        "coordinator" => {
            let guard = File::open(".").unwrap();
            guard.try_lock().unwrap();
            let runner = Runner::new(&env::current_exe().unwrap())
                .unwrap()
                .with_lock(&guard)
                .unwrap();
            runner
                .launch(probe(Path::new("."), "adapter"), LIMIT)
                .unwrap();
            std::process::exit(0)
        }
        "adapter" => {
            fs::write("active", b"alive").unwrap();
            wait_for(Path::new("finish"));
            fs::write("finished", b"done").unwrap();
            std::process::exit(0)
        }
        "hold" => {
            let file = File::create_new("worker.lock").unwrap();
            file.lock().unwrap();
            fs::write("ready", b"running").unwrap();
            thread::sleep(Duration::from_secs(30));
            std::process::exit(3)
        }
        "timeout" | "orphan" => {
            fs::write("leader", std::process::id().to_string()).unwrap();
            let mut worker = probe(Path::new("."), "hold").spawn().unwrap();
            if role == "timeout" {
                worker.wait().unwrap();
                std::process::exit(3);
            }
            while !Path::new("ready").exists() {
                thread::sleep(Duration::from_millis(2));
            }
            // Exercise a runner that exits without collecting its worker.
            std::process::exit(0)
        }
        _ => std::process::exit(role.parse::<i32>().unwrap()),
    }
}

#[test]
fn codes_and_signals() {
    if let Ok(role) = env::var(ROLE) {
        fixture(&role);
    }
    let dir = Dir::new("status");
    for code in 0..=2u8 {
        assert_eq!(
            run(&mut probe(&dir.0, &code.to_string()), LIMIT).unwrap(),
            code
        );
    }
    for role in ["3", "127", "signal"] {
        assert!(run(&mut probe(&dir.0, role), LIMIT).is_err());
    }
}

#[test]
fn timeout_and_early_leader_exit_leave_no_live_worker() {
    let root = Dir::new("group");
    for role in ["timeout", "orphan"] {
        let dir = root.sub(role);
        let outcome = run(
            &mut probe(&dir, role),
            if role == "timeout" {
                Duration::from_secs(2)
            } else {
                LIMIT
            },
        );
        if role == "timeout" {
            assert!(outcome.unwrap_err().to_string().contains("timed out"));
        } else {
            assert_eq!(outcome.unwrap(), 0);
        }
        assert!(dir.join("ready").is_file());
        let pid = fs::read_to_string(dir.join("leader"))
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(exited(pid).unwrap_err().raw_os_error(), Some(libc::ECHILD));
        let lock = File::open(dir.join("worker.lock")).unwrap();
        let start = Instant::now();
        while lock.try_lock().is_err() {
            assert!(
                start.elapsed() < Duration::from_secs(2),
                "runner worker survived"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }
}

#[test]
fn repeated_interruptions_do_not_reset_the_budget() {
    let mut calls = 0;
    let result = observe(Duration::from_millis(25), || {
        calls += 1;
        assert!(calls < 20);
        Err(io::ErrorKind::Interrupted.into())
    });
    assert_eq!(result.unwrap_err().kind(), io::ErrorKind::TimedOut);
    assert!(calls > 1);
}

fn wait_for(path: &Path) {
    let start = Instant::now();
    while !path.is_file() {
        assert!(start.elapsed() < LIMIT, "waiting for {path:?}");
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn campaign_lock_survives_coordinator_death_until_adapter_exit() {
    let root = Dir::new("coordinator");
    let mut owner = probe(&root.0, "coordinator").spawn().unwrap();
    wait_for(&root.0.join("active"));
    owner.kill().unwrap();
    assert!(!owner.wait().unwrap().success());

    // An independently opened handle must still conflict after every
    // descriptor in the coordinator was closed by SIGKILL.
    let contender = File::open(&root.0).unwrap();
    let blocked = contender.try_lock();
    fs::write(root.0.join("finish"), b"").unwrap();
    wait_for(&root.0.join("finished"));
    assert!(matches!(blocked, Err(fs::TryLockError::WouldBlock)));
    let start = Instant::now();
    while contender.try_lock().is_err() {
        assert!(start.elapsed() < LIMIT, "lock retained after adapter exit");
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn campaign_lock_is_not_exported_to_unrelated_commands() {
    let root = Dir::new("normal");
    // A concurrent test can fork while this test holds the descriptor.
    // CLOEXEC closes it at exec, leaving a transient extra owner in the
    // fork-to-exec interval. Open the lock in an isolated coordinator so
    // only the intended child can affect the immediate release assertion.
    let status = probe(&root.0, "check-inheritance")
        .stderr(Stdio::inherit())
        .status()
        .unwrap();
    assert!(status.success(), "lock inheritance probe: {status}");
}

fn check_inheritance(root: &Path) {
    let attempt = root.join("attempt");
    fs::create_dir(&attempt).unwrap();
    let guard = File::open(root).unwrap();
    guard.try_lock().unwrap();
    let runner = Runner::new(Path::new("/bin/cat"))
        .unwrap()
        .with_lock(&guard)
        .unwrap();
    assert_eq!(runner.invoke(&Value::Null, &attempt, LIMIT).unwrap(), 0);
    let mut unrelated = probe(root, "adapter").spawn().unwrap();
    wait_for(&root.join("active"));
    let contender = File::open(root).unwrap();
    drop(guard);
    assert!(matches!(
        contender.try_lock(),
        Err(fs::TryLockError::WouldBlock)
    ));
    drop(runner);
    let released = contender.try_lock();
    fs::write(root.join("finish"), b"").unwrap();
    assert!(unrelated.wait().unwrap().success());
    released.unwrap();
}
