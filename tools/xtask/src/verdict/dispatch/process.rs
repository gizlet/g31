//! A runner owns one attempt directory and one private process group.
//! The caller validates any evidence separately from the exit status.
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{
    ffi::CString,
    fs::{File, OpenOptions},
    io,
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{ffi::OsStrExt, fs::OpenOptionsExt, process::CommandExt},
    },
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

#[cfg(test)]
mod tests;

pub(super) struct Runner {
    path: PathBuf,
    lock: Option<File>,
}

fn create(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
}

impl Runner {
    pub(super) fn new(path: &Path) -> Result<Self> {
        ensure!(path.is_absolute(), "runner path must be absolute");
        let path = path.canonicalize().context("resolve runner")?;
        ensure!(path.metadata()?.is_file(), "runner must be a regular file");
        let name = CString::new(path.as_os_str().as_bytes())?;
        // SAFETY: name is NUL-terminated and valid through this call.
        if unsafe { libc::faccessat(libc::AT_FDCWD, name.as_ptr(), libc::X_OK, libc::AT_EACCESS) }
            != 0
        {
            return Err(io::Error::last_os_error()).context("runner is not executable");
        }
        Ok(Self { path, lock: None })
    }

    /// Share the locked open file description. Never explicitly unlock
    /// it: after coordinator death the adapter may be its last owner.
    pub(super) fn with_lock(mut self, lock: &File) -> Result<Self> {
        // Keep the duplicate out of the child's stdio redirections and
        // close-on-exec in the coordinator, including concurrent spawns.
        // SAFETY: lock is live. Success transfers one new descriptor.
        let fd = unsafe { libc::fcntl(lock.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 3) };
        if fd < 0 {
            return Err(io::Error::last_os_error()).context("duplicate campaign lock");
        }
        // SAFETY: the successful duplicate belongs exclusively to us.
        self.lock = Some(unsafe { File::from_raw_fd(fd) });
        Ok(self)
    }

    pub(super) fn invoke(
        &self,
        request: &Value,
        directory: &Path,
        timeout: Duration,
    ) -> Result<u8> {
        ensure!(
            directory.is_absolute() && directory.symlink_metadata()?.is_dir(),
            "expected an absolute attempt directory"
        );
        let path = directory.join("request.json");
        // This fresh attempt is private until the child receives its
        // sole argument. Complete the exclusive write before spawning.
        super::journal::write(&path, &serde_json::to_vec(request)?)
            .context("write runner request")?;
        let stdout = create(&directory.join("stdout.log"))?;
        let stderr = create(&directory.join("stderr.log"))?;
        let mut command = Command::new(&self.path);
        command
            .arg(path)
            .current_dir(directory)
            .stdin(Stdio::null())
            .stdout(stdout)
            .stderr(stderr);
        self.launch(command, timeout)
            .with_context(|| format!("runner {} in {}", self.path.display(), directory.display()))
    }

    fn launch(&self, mut command: Command, timeout: Duration) -> Result<u8> {
        if let Some(lock) = &self.lock {
            let fd = lock.as_raw_fd();
            // SAFETY: this Command never escapes the borrow of the lock.
            // Between fork and exec only async-signal-safe fcntl calls
            // and the immediate errno capture are allowed here.
            unsafe {
                command.pre_exec(move || {
                    let flags = libc::fcntl(fd, libc::F_GETFD);
                    if flags < 0 || libc::fcntl(fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC) < 0 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        run(&mut command, timeout)
    }
}

// Leave the leader waitable until the group has been signalled. Reaping
// first would let the kernel reuse its number for an unrelated process.
fn exited(pid: libc::pid_t) -> io::Result<bool> {
    // SAFETY: zero initializes the POSIX no-result sentinel. waitid
    // fills this record for our one direct child or reports an error.
    unsafe {
        let mut info: libc::siginfo_t = std::mem::zeroed();
        if libc::waitid(
            libc::P_PID,
            pid as libc::id_t,
            &mut info,
            libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
        ) != 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(info.si_pid() == pid)
    }
}

fn observe(timeout: Duration, mut inspect: impl FnMut() -> io::Result<bool>) -> io::Result<()> {
    let start = Instant::now();
    loop {
        match inspect() {
            Ok(true) => return Ok(()),
            Ok(false) => {}
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
        let left = timeout.saturating_sub(start.elapsed());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        std::thread::sleep(left.min(Duration::from_millis(10)));
    }
}

fn run(command: &mut Command, timeout: Duration) -> Result<u8> {
    let mut child = command.process_group(0).spawn().context("start runner")?;
    let pid = libc::pid_t::try_from(child.id())?;
    let result = observe(timeout, || exited(pid));
    if let Err(e) = &result
        && e.raw_os_error() == Some(libc::ECHILD)
    {
        // Another reaper has already relinquished the identity.
        bail!("lost runner child before collection: {e}");
    }
    // Stop stragglers before reading results, including a worker whose
    // parent exited abnormally. Only the child owns this process group.
    // SAFETY: pid is our still-unreaped process group leader.
    let stopped = if unsafe { libc::killpg(pid, libc::SIGKILL) } == 0 {
        Ok(())
    } else {
        let e = io::Error::last_os_error();
        // Darwin reports EPERM for a group containing only the
        // waitable zombie. On timeout, do not infer that it stopped.
        if e.raw_os_error() == Some(libc::ESRCH)
            || cfg!(target_os = "macos") && result.is_ok() && e.raw_os_error() == Some(libc::EPERM)
        {
            Ok(())
        } else {
            Err(e)
        }
    };
    if result.is_err() {
        // The runner itself could have changed groups. Its PID is
        // still reserved, even if the original group no longer exists.
        let _ = child.kill();
    }
    let status = child.wait().context("reap runner")?;
    stopped.context("stop runner process group")?;
    if let Err(e) = result {
        if e.kind() == io::ErrorKind::TimedOut {
            bail!("runner timed out after {timeout:?}");
        }
        return Err(e).context("observe runner");
    }
    match status.code() {
        Some(code @ 0..=2) => Ok(code as u8),
        _ => bail!("unexpected runner termination ({status})"),
    }
}
