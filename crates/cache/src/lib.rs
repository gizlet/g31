//! Files with what an application had compiled in earlier runs, for the
//! drivers of all APIs. They hold inputs of the compiler, never code. All names
//! below the user's own XDG directory are generated here. Relative operations
//! stay anchored to open directory handles, including replacement and eviction.
#[cfg(test)]
mod tests;
use sha2::{Digest, Sha256};
use std::{
    env,
    ffi::{CStr, CString, OsString},
    fs::File,
    io::{self, ErrorKind, Read, Write},
    os::{
        fd::{AsRawFd, FromRawFd, IntoRawFd},
        unix::{ffi::OsStrExt, fs::MetadataExt},
    },
    path::{Component, Path, PathBuf},
};

/// The largest file: 8 MiB, and some room for what is around the inputs.
pub const MAX: usize = (8 << 20) + (64 << 10);
const VERSIONS: usize = 4;
const STAGING: &CStr = c".programs.new";
const DIR: i32 = libc::O_RDONLY | libc::O_DIRECTORY;

/// The file of an application.
pub struct Disk {
    dir: File,
    name: CString,
}

fn require(ok: bool) -> io::Result<()> {
    ok.then_some(())
        .ok_or_else(|| ErrorKind::PermissionDenied.into())
}

fn uid() -> libc::uid_t {
    // SAFETY: reads the effective user ID only.
    unsafe { libc::geteuid() }
}

/// The file of the program that runs. A system can start programs through the
/// dynamic loader, as Gizlet OS does. Then the loader is what the process
/// executes, and its first argument is the program.
fn program(exe: PathBuf, first: Option<OsString>) -> PathBuf {
    let name = exe.file_name().unwrap_or_default().as_bytes();
    if !name.starts_with(b"ld-linux") && !name.starts_with(b"ld-musl") {
        return exe;
    }
    let first = first.filter(|name| !name.is_empty()).map(PathBuf::from);
    first.map_or(exe, |path| path.canonicalize().unwrap_or(path))
}

fn namespace(salt: &[u8], app: [u8; 32]) -> io::Result<CString> {
    // Never accept an application-selected cache for elevated execution.
    // SAFETY: these queries have no arguments or side effects.
    let (real, gid, egid) = unsafe { (libc::getuid(), libc::getgid(), libc::getegid()) };
    require(real == uid() && gid == egid)?;
    let mut hash = Sha256::new()
        .chain_update(salt)
        .chain_update(real.to_le_bytes())
        .chain_update(gid.to_le_bytes())
        .chain_update(app);
    let exe = env::current_exe()?;
    require(exe.is_absolute())?;
    let program = program(exe, env::args_os().next());
    hash.update(program.as_os_str().as_bytes());
    for key in ["FLATPAK_ID", "SteamAppId"] {
        hash.update([0]);
        if let Some(s) = env::var_os(key) {
            hash.update(s.as_bytes());
        }
    }
    // Application-controlled values are only hash inputs, never components.
    Ok(CString::new(format!("{:x}", hash.finalize())).unwrap())
}

fn open_at(fd: i32, name: &CStr, flags: i32) -> io::Result<File> {
    let flags = flags | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_NOCTTY;
    // SAFETY: name is NUL terminated. The last argument is used for creation
    // only. A successful result gives this File exclusive ownership of fd.
    let raw = unsafe { libc::openat(fd, name.as_ptr(), flags, 0o600u32) };
    if raw < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(unsafe { File::from_raw_fd(raw) })
    }
}

fn check_dir(dir: &File, write: bool) -> io::Result<()> {
    let meta = dir.metadata()?;
    let mode = meta.mode() & 0o7777;
    require(meta.is_dir() && meta.uid() == uid() && (mode == 0o700 || (!write && mode == 0o500)))
}

fn child(dir: &File, name: &CStr) -> io::Result<File> {
    let fd = dir.as_raw_fd();
    let sub = match open_at(fd, name, DIR) {
        Err(e) if e.kind() == ErrorKind::NotFound => {
            // SAFETY: one generated component under the validated parent.
            if unsafe { libc::mkdirat(fd, name.as_ptr(), 0o700) } < 0 {
                let e = io::Error::last_os_error();
                if e.kind() != ErrorKind::AlreadyExists {
                    return Err(e);
                }
            }
            open_at(fd, name, DIR)?
        }
        other => other?,
    };
    check_dir(&sub, false)?;
    Ok(sub)
}

/// Open the folder of the user. The folders above it belong to the system. An
/// app may be allowed to search them only, and a link may be among them, both
/// of which is so on Gizlet OS.
fn cache_root(path: &Path) -> io::Result<File> {
    let parts = path.components();
    let plain = |p| matches!(p, Component::RootDir | Component::Normal(_));
    require(path.is_absolute() && path.file_name().is_some() && parts.clone().all(plain))?;
    // Without a slash at the end, a link in the last place is not followed.
    let name = CString::new(parts.as_path().as_os_str().as_bytes())?;
    let dir = open_at(libc::AT_FDCWD, &name, DIR)?;
    let meta = dir.metadata()?;
    require(meta.uid() == uid() && meta.mode() & 0o022 == 0)?;
    Ok(dir)
}

// Use lstat semantics before opening any leaf, including a stale staging
// file. Reject hard links and special files without opening their endpoints.
fn entry(dir: &File, name: &CStr, write: bool) -> io::Result<Option<libc::stat>> {
    let mut stat = std::mem::MaybeUninit::uninit();
    // SAFETY: stat is read only on success, with a valid parent and name.
    let rc = unsafe {
        libc::fstatat(
            dir.as_raw_fd(),
            name.as_ptr(),
            stat.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if rc < 0 {
        let e = io::Error::last_os_error();
        return if e.kind() == ErrorKind::NotFound {
            Ok(None)
        } else {
            Err(e)
        };
    }
    let stat = unsafe { stat.assume_init() };
    check_entry(&stat, write)?;
    Ok(Some(stat))
}

fn check_entry(stat: &libc::stat, write: bool) -> io::Result<()> {
    require(
        stat.st_mode & libc::S_IFMT == libc::S_IFREG && stat.st_nlink == 1 && stat.st_uid == uid(),
    )?;
    let mode = stat.st_mode & 0o7777;
    require(mode == 0o600 || (!write && mode == 0o400))
}

fn same(file: &File, stat: &libc::stat) -> io::Result<()> {
    let mut actual = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: the open fd stays live. fstat initializes actual on success.
    if unsafe { libc::fstat(file.as_raw_fd(), actual.as_mut_ptr()) } < 0 {
        return Err(io::Error::last_os_error());
    }
    let actual = unsafe { actual.assume_init() };
    require(
        actual.st_uid == stat.st_uid
            && actual.st_nlink == 1
            && actual.st_dev == stat.st_dev
            && actual.st_ino == stat.st_ino
            && actual.st_mode == stat.st_mode
            && actual.st_size == stat.st_size,
    )
}

fn unlink(dir: &File, name: &CStr) -> io::Result<()> {
    // SAFETY: only a checked, generated leaf relative to the held directory.
    if unsafe { libc::unlinkat(dir.as_raw_fd(), name.as_ptr(), 0) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

impl Disk {
    /// Below `XDG_CACHE_HOME`, in a folder for `driver` and one for the
    /// program that runs. `uuid` names the file, `app` tells apart what the
    /// same program calls different applications.
    pub fn open(driver: &CStr, salt: &[u8], uuid: [u8; 16], app: [u8; 32]) -> Option<Self> {
        let path = env::var_os("XDG_CACHE_HOME")?;
        Self::at(Path::new(&path), driver, salt, uuid, app).ok()
    }

    pub fn at(
        path: &Path,
        driver: &CStr,
        salt: &[u8],
        uuid: [u8; 16],
        app: [u8; 32],
    ) -> io::Result<Self> {
        let ns = namespace(salt, app)?;
        let root = cache_root(path)?;
        let dir = child(&child(&root, driver)?, &ns)?;
        let name = CString::new(format!("{:032x}.bin", u128::from_be_bytes(uuid))).unwrap();
        Ok(Self { dir, name })
    }

    pub fn read(&self) -> Option<Vec<u8>> {
        check_dir(&self.dir, false).ok()?;
        let stat = entry(&self.dir, &self.name, false).ok()??;
        let len = usize::try_from(stat.st_size).ok()?;
        if !(1..=MAX).contains(&len) {
            return None;
        }
        let mut file = open_at(self.dir.as_raw_fd(), &self.name, libc::O_RDONLY).ok()?;
        same(&file, &stat).ok()?;
        let mut data = Vec::new();
        data.try_reserve_exact(len).ok()?;
        data.resize(len, 0);
        file.read_exact(&mut data).ok()?;
        (file.read(&mut [0]).ok()? == 0).then_some(data)
    }

    /// Replaces the whole file, or fails if somebody else does so just now.
    pub fn write(&self, data: &[u8]) -> io::Result<()> {
        self.publish(data.len(), |file| file.write_all(data))
    }

    fn publish(
        &self,
        len: usize,
        emit: impl FnOnce(&mut File) -> io::Result<()>,
    ) -> io::Result<()> {
        if !(1..=MAX).contains(&len) {
            return Err(ErrorKind::InvalidInput.into());
        }
        // A fresh open file description makes flock independent even for
        // multiple threads sharing one Disk. Close releases the lock.
        let dir = open_at(self.dir.as_raw_fd(), c".", DIR)?;
        check_dir(&dir, true)?;
        let fd = dir.as_raw_fd();
        // SAFETY: the live directory fd is held through publish and cleanup.
        if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } < 0 {
            return Err(io::Error::last_os_error());
        }
        entry(&dir, &self.name, true)?;
        if entry(&dir, STAGING, true)?.is_some() {
            unlink(&dir, STAGING)?;
        }
        let mut stage = open_at(fd, STAGING, libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL)?;
        let result = (|| {
            emit(&mut stage)?;
            stage.sync_all()?;
            let stat = entry(&dir, STAGING, true)?.ok_or(ErrorKind::NotFound)?;
            same(&stage, &stat)?;
            if stat.st_size as usize != len {
                return Err(ErrorKind::WriteZero.into());
            }
            self.evict(&dir)?;
            entry(&dir, &self.name, true)?;
            // SAFETY: renameat replaces one checked component in the same
            // app directory. Readers holding the old inode can finish.
            if unsafe { libc::renameat(fd, STAGING.as_ptr(), fd, self.name.as_ptr()) } < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        })();
        if result.is_err()
            && let Ok(Some(stat)) = entry(&dir, STAGING, true)
            && same(&stage, &stat).is_ok()
        {
            let _ = unlink(&dir, STAGING);
        }
        result?;
        dir.sync_all()
    }

    // Retain at most four generations for this app (4 * MAX bytes). Only
    // exact UUID file names in this driver's directory can be candidates.
    fn evict(&self, dir: &File) -> io::Result<()> {
        let stream = Entries::open(dir)?;
        let mut old: Vec<(_, _, CString)> = Vec::new();
        for _ in 0..256 {
            let Some(name) = stream.next()? else {
                old.sort_unstable();
                for (_, _, name) in old.iter().take(old.len().saturating_sub(VERSIONS - 1)) {
                    if entry(dir, name, true)?.is_some() {
                        unlink(dir, name)?;
                    }
                }
                return Ok(());
            };
            let bytes = name.as_bytes();
            if name == self.name
                || bytes.len() != 36
                || !bytes.ends_with(b".bin")
                || !bytes[..32]
                    .iter()
                    .all(|&b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            {
                continue;
            }
            if let Some(stat) = entry(dir, &name, false)? {
                if stat.st_size < 0 || stat.st_size as u64 > MAX as u64 {
                    return Err(ErrorKind::InvalidData.into());
                }
                old.try_reserve(1).map_err(|_| ErrorKind::OutOfMemory)?;
                old.push((stat.st_mtime, stat.st_mtime_nsec, name));
            }
        }
        Err(ErrorKind::InvalidData.into())
    }
}

struct Entries(*mut libc::DIR);
impl Entries {
    fn open(dir: &File) -> io::Result<Self> {
        let fd = open_at(dir.as_raw_fd(), c".", DIR)?.into_raw_fd();
        // SAFETY: fdopendir takes ownership only on success.
        let stream = unsafe { libc::fdopendir(fd) };
        if stream.is_null() {
            let err = io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(err);
        }
        Ok(Self(stream))
    }

    fn next(&self) -> io::Result<Option<CString>> {
        // SAFETY: this stream is private to the writer. Copy the name
        // before the next call. A null result with errno zero denotes EOF.
        unsafe {
            #[cfg(target_os = "linux")]
            let errno = libc::__errno_location();
            #[cfg(target_os = "macos")]
            let errno = libc::__error();
            *errno = 0;
            let entry = libc::readdir(self.0);
            if entry.is_null() {
                return if *errno == 0 {
                    Ok(None)
                } else {
                    Err(io::Error::last_os_error())
                };
            }
            Ok(Some(CStr::from_ptr((*entry).d_name.as_ptr()).to_owned()))
        }
    }
}
impl Drop for Entries {
    fn drop(&mut self) {
        // SAFETY: sole owner of the directory stream and its fd.
        unsafe { libc::closedir(self.0) };
    }
}

const DIGEST: usize = 32;

/// Adds a digest of `data` behind it.
pub fn seal(data: &mut Vec<u8>) {
    let digest = Sha256::digest(&*data);
    data.extend_from_slice(&digest);
}

/// The data in front of their digest, if they are as they were sealed.
pub fn unseal(data: &[u8]) -> Option<&[u8]> {
    let (data, digest) = data.split_at_checked(data.len().checked_sub(DIGEST)?)?;
    (Sha256::digest(data)[..] == *digest).then_some(data)
}
