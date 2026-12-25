//! Content-addressed, atomic, corruption-safe persistent disk shader cache for
//! GLES programs (`$XDG_CACHE_HOME/g31/gl-shaders-v1/`).
//!
//! Files are written to a staging sibling, `sync_all()`ed, and atomically
//! renamed into place under a non-blocking directory `flock`. Reads verify
//! symlink safety, ownership/mode, magic header, schema version, compiler
//! fingerprint, bounded length, and a trailing SHA-256 checksum; any mismatch
//! cleanly falls back to a cache miss.
//!
//! Under `cfg(test)`, `default_cache()` is disabled so unit tests never touch
//! the caller's real `XDG_CACHE_HOME`; tests construct an isolated cache with
//! `DiskCache::at(path)`.

use std::{
    env,
    ffi::{CStr, CString},
    fs::File,
    io::{self, ErrorKind, Write},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{ffi::OsStrExt, fs::MetadataExt},
    },
    path::{Component, Path},
    sync::OnceLock,
};

const MAGIC: &[u8; 8] = b"G31GLSH1";
const VERSION: u32 = 1;
const MAX_ENTRY_BYTES: usize = 8 << 20;
const DIR_FLAGS: i32 = libc::O_RDONLY | libc::O_DIRECTORY;

/// Standard FIPS 180-4 SHA-256 (self-contained so `g31-core` needs no extra crate).
pub(super) fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).next_multiple_of(64));
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, slot) in w[..16].iter_mut().enumerate() {
            *slot = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(v);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub(super) struct Hasher(Vec<u8>);

impl Hasher {
    pub(super) fn new() -> Self {
        Self(Vec::new())
    }
    pub(super) fn update(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }
    pub(super) fn update_str(&mut self, s: &str) {
        self.update(&(s.len() as u32).to_le_bytes());
        self.update(s.as_bytes());
    }
    pub(super) fn finalize(self) -> [u8; 32] {
        sha256(&self.0)
    }
}

pub(super) fn compiler_fingerprint() -> [u8; 32] {
    static FP: OnceLock<[u8; 32]> = OnceLock::new();
    *FP.get_or_init(|| {
        let mut h = Hasher::new();
        h.update(MAGIC);
        h.update(&VERSION.to_le_bytes());
        h.update_str(env!("CARGO_PKG_NAME"));
        h.update_str(env!("CARGO_PKG_VERSION"));
        h.update_str(std::env::consts::ARCH);
        h.update_str(std::env::consts::OS);
        h.finalize()
    })
}

fn require(ok: bool) -> io::Result<()> {
    ok.then_some(())
        .ok_or_else(|| ErrorKind::PermissionDenied.into())
}

fn uid() -> libc::uid_t {
    // SAFETY: queries effective user ID only.
    unsafe { libc::geteuid() }
}

fn open_at(fd: i32, name: &CStr, flags: i32) -> io::Result<File> {
    let flags = flags | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_NOCTTY;
    // SAFETY: `name` is NUL-terminated; returned fd is exclusively owned by `File`.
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

fn child_dir(dir: &File, name: &CStr) -> io::Result<File> {
    let fd = dir.as_raw_fd();
    let sub = match open_at(fd, name, DIR_FLAGS) {
        Err(e) if e.kind() == ErrorKind::NotFound => {
            // SAFETY: one fixed directory component under the validated parent.
            if unsafe { libc::mkdirat(fd, name.as_ptr(), 0o700) } < 0 {
                let err = io::Error::last_os_error();
                if err.kind() != ErrorKind::AlreadyExists {
                    return Err(err);
                }
            }
            open_at(fd, name, DIR_FLAGS)?
        }
        other => other?,
    };
    check_dir(&sub, false)?;
    Ok(sub)
}

fn open_root(path: &Path) -> io::Result<File> {
    let mut parts = path.components();
    require(parts.next() == Some(Component::RootDir) && parts.clone().next().is_some())?;
    let mut dir = open_at(libc::AT_FDCWD, c"/", DIR_FLAGS)?;
    for part in parts {
        let Component::Normal(part) = part else {
            return Err(ErrorKind::InvalidInput.into());
        };
        let name = CString::new(part.as_bytes())?;
        dir = open_at(dir.as_raw_fd(), &name, DIR_FLAGS)?;
    }
    let meta = dir.metadata()?;
    require(meta.uid() == uid() && meta.mode() & 0o022 == 0)?;
    Ok(dir)
}

fn check_entry(dir: &File, name: &CStr, write: bool) -> io::Result<Option<libc::stat>> {
    let mut stat = std::mem::MaybeUninit::uninit();
    // SAFETY: `fstatat` initializes `stat` on success without following symlinks.
    let rc = unsafe {
        libc::fstatat(
            dir.as_raw_fd(),
            name.as_ptr(),
            stat.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if rc < 0 {
        let err = io::Error::last_os_error();
        return if err.kind() == ErrorKind::NotFound {
            Ok(None)
        } else {
            Err(err)
        };
    }
    let stat = unsafe { stat.assume_init() };
    let mode = stat.st_mode & 0o7777;
    require(
        stat.st_mode & libc::S_IFMT == libc::S_IFREG
            && stat.st_nlink == 1
            && stat.st_uid == uid()
            && (mode == 0o600 || (!write && mode == 0o400)),
    )?;
    Ok(Some(stat))
}

fn file_matches_stat(file: &File, stat: &libc::stat) -> io::Result<()> {
    let mut actual = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: valid open fd.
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

fn unlink_at(dir: &File, name: &CStr) -> io::Result<()> {
    // SAFETY: checked leaf component relative to pinned directory fd.
    if unsafe { libc::unlinkat(dir.as_raw_fd(), name.as_ptr(), 0) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(super) fn key_filename(key: [u8; 32]) -> CString {
    let mut s = String::with_capacity(68);
    for byte in key {
        s.push_str(&format!("{byte:02x}"));
    }
    s.push_str(".bin");
    CString::new(s).unwrap()
}

/// Framed envelope: `MAGIC (8) | VERSION (4) | FINGERPRINT (32) | LEN (4) | PAYLOAD | SHA256 (32)`.
const HEADER_LEN: usize = 8 + 4 + 32 + 4;
const TRAILER_LEN: usize = 32;

pub(super) fn encode_envelope(fingerprint: [u8; 32], payload: &[u8]) -> io::Result<Vec<u8>> {
    if payload.len() > MAX_ENTRY_BYTES {
        return Err(ErrorKind::InvalidInput.into());
    }
    let total = HEADER_LEN + payload.len() + TRAILER_LEN;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&fingerprint);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    let digest = sha256(&out);
    out.extend_from_slice(&digest);
    Ok(out)
}

#[cfg(test)]
pub(super) fn decode_envelope(fingerprint: [u8; 32], raw: &[u8]) -> Option<Vec<u8>> {
    if raw.len() < HEADER_LEN + TRAILER_LEN
        || raw.len() > HEADER_LEN + MAX_ENTRY_BYTES + TRAILER_LEN
    {
        return None;
    }
    let (body, trailer) = raw.split_at(raw.len() - TRAILER_LEN);
    if sha256(body) != trailer {
        return None;
    }
    if &body[0..8] != MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(body[8..12].try_into().ok()?);
    if version != VERSION || body[12..44] != fingerprint {
        return None;
    }
    let len = u32::from_le_bytes(body[44..48].try_into().ok()?) as usize;
    let payload = &body[48..];
    if payload.len() != len {
        return None;
    }
    Some(payload.to_vec())
}

pub(super) struct DiskCache {
    dir: File,
    fingerprint: [u8; 32],
}

impl DiskCache {
    /// Open `$XDG_CACHE_HOME/g31/gl-shaders-v1/` in non-test builds only.
    pub(super) fn open_default() -> Option<Self> {
        if cfg!(test) {
            return None;
        }
        // SAFETY: reads real/effective IDs with no side effects.
        let (real, gid, egid) = unsafe { (libc::getuid(), libc::getgid(), libc::getegid()) };
        if real != uid() || gid != egid {
            return None;
        }
        let xdg = env::var_os("XDG_CACHE_HOME")?;
        Self::at(Path::new(&xdg)).ok()
    }

    pub(super) fn at(xdg_root: &Path) -> io::Result<Self> {
        let root = open_root(xdg_root)?;
        let g31 = child_dir(&root, c"g31")?;
        let dir = child_dir(&g31, c"gl-shaders-v1")?;
        Ok(Self {
            dir,
            fingerprint: compiler_fingerprint(),
        })
    }

    #[cfg(test)]
    pub(super) fn read_entry(&self, key: [u8; 32]) -> Option<Vec<u8>> {
        use std::io::Read;
        check_dir(&self.dir, false).ok()?;
        let name = key_filename(key);
        let stat = check_entry(&self.dir, &name, false).ok()??;
        let len = usize::try_from(stat.st_size).ok()?;
        let max_len = HEADER_LEN + MAX_ENTRY_BYTES + TRAILER_LEN;
        if !(HEADER_LEN + TRAILER_LEN..=max_len).contains(&len) {
            return None;
        }
        let mut file = open_at(self.dir.as_raw_fd(), &name, libc::O_RDONLY).ok()?;
        file_matches_stat(&file, &stat).ok()?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).ok()?;
        buf.resize(len, 0);
        file.read_exact(&mut buf).ok()?;
        if file.read(&mut [0]).ok()? != 0 {
            return None;
        }
        decode_envelope(self.fingerprint, &buf)
    }

    pub(super) fn write_entry(&self, key: [u8; 32], payload: &[u8]) -> io::Result<()> {
        let encoded = encode_envelope(self.fingerprint, payload)?;
        let name = key_filename(key);
        let stage_name = CString::new(format!(
            ".tmp-{:x}",
            u64::from_le_bytes(key[..8].try_into().unwrap())
        ))
        .unwrap();
        let dir = open_at(self.dir.as_raw_fd(), c".", DIR_FLAGS)?;
        check_dir(&dir, true)?;
        let fd = dir.as_raw_fd();
        // SAFETY: live pinned directory fd.
        if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } < 0 {
            return Err(io::Error::last_os_error());
        }
        check_entry(&dir, &name, true)?;
        if check_entry(&dir, &stage_name, true)?.is_some() {
            unlink_at(&dir, &stage_name)?;
        }
        let mut stage = open_at(
            fd,
            &stage_name,
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL,
        )?;
        let result = (|| {
            stage.write_all(&encoded)?;
            stage.sync_all()?;
            let stat = check_entry(&dir, &stage_name, true)?.ok_or(ErrorKind::NotFound)?;
            file_matches_stat(&stage, &stat)?;
            if stat.st_size as usize != encoded.len() {
                return Err(ErrorKind::WriteZero.into());
            }
            check_entry(&dir, &name, true)?;
            // SAFETY: atomic rename inside the pinned cache directory.
            if unsafe { libc::renameat(fd, stage_name.as_ptr(), fd, name.as_ptr()) } < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        })();
        if result.is_err()
            && let Ok(Some(stat)) = check_entry(&dir, &stage_name, true)
            && file_matches_stat(&stage, &stat).is_ok()
        {
            let _ = unlink_at(&dir, &stage_name);
        }
        result?;
        dir.sync_all()
    }
}

/// Process-wide default disk cache (always `None` under `cfg(test)`).
pub(super) fn default_cache() -> Option<&'static DiskCache> {
    static CACHE: OnceLock<Option<DiskCache>> = OnceLock::new();
    CACHE.get_or_init(DiskCache::open_default).as_ref()
}

/// Deterministic link-input manifest stored in the disk cache.
pub(super) fn encode_manifest(
    vs: &str,
    fs: &str,
    flags: u32,
    outputs: &[(&str, u32, u32)],
    feedback: &[&str],
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(vs.len() as u32).to_le_bytes());
    out.extend_from_slice(vs.as_bytes());
    out.extend_from_slice(&(fs.len() as u32).to_le_bytes());
    out.extend_from_slice(fs.as_bytes());
    let mut sorted_outputs: Vec<(&str, u32, u32)> = outputs.to_vec();
    sorted_outputs.sort_unstable();
    out.extend_from_slice(&(sorted_outputs.len() as u32).to_le_bytes());
    for (name, slot, index) in sorted_outputs {
        out.extend_from_slice(&slot.to_le_bytes());
        out.extend_from_slice(&index.to_le_bytes());
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
    }
    out.extend_from_slice(&(feedback.len() as u32).to_le_bytes());
    for name in feedback {
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
    }
    out
}

#[cfg(test)]
pub(super) fn decode_manifest(bytes: &[u8]) -> Option<(u32, String, String)> {
    let mut pos = 0usize;
    let take = |pos: &mut usize, n: usize| -> Option<&[u8]> {
        let end = pos.checked_add(n)?;
        let slice = bytes.get(*pos..end)?;
        *pos = end;
        Some(slice)
    };
    let flags = u32::from_le_bytes(take(&mut pos, 4)?.try_into().ok()?);
    let vlen = u32::from_le_bytes(take(&mut pos, 4)?.try_into().ok()?) as usize;
    let vs = std::str::from_utf8(take(&mut pos, vlen)?).ok()?.to_owned();
    let flen = u32::from_le_bytes(take(&mut pos, 4)?.try_into().ok()?) as usize;
    let fs = std::str::from_utf8(take(&mut pos, flen)?).ok()?.to_owned();
    Some((flags, vs, fs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::DirBuilder;
    use std::os::unix::fs::DirBuilderExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempRoot(PathBuf);
    impl TempRoot {
        fn new() -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let dir = env::temp_dir().canonicalize().unwrap().join(format!(
                "g31-gl-cache-test-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            DirBuilder::new().mode(0o700).create(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn default_cache_is_isolated_under_cfg_test() {
        assert!(default_cache().is_none());
    }

    #[test]
    fn round_trip_miss_and_corruption_recovery() {
        let root = TempRoot::new();
        let cache = DiskCache::at(&root.0).unwrap();
        let key = sha256(b"vs+fs+opts");
        assert!(cache.read_entry(key).is_none());

        let manifest = encode_manifest(
            "void main(){gl_Position=vec4(0.);}",
            "void main(){gl_FragColor=vec4(1.);}",
            0x03,
            &[("outColor", 0, 0)],
            &[],
        );
        cache.write_entry(key, &manifest).unwrap();
        let loaded = cache.read_entry(key).unwrap();
        assert_eq!(loaded, manifest);
        let (flags, vs, fs) = decode_manifest(&loaded).unwrap();
        assert_eq!(flags, 0x03);
        assert!(vs.contains("gl_Position"));
        assert!(fs.contains("gl_FragColor"));

        // Corrupt a byte inside the stored file and verify clean fallback (None).
        let file_path = root
            .0
            .join("g31/gl-shaders-v1")
            .join(key_filename(key).to_str().unwrap());
        let mut raw = std::fs::read(&file_path).unwrap();
        raw[HEADER_LEN] ^= 0xff;
        std::fs::write(&file_path, &raw).unwrap();
        assert!(cache.read_entry(key).is_none());

        // Overwrite with truncated data -> clean miss.
        std::fs::write(&file_path, b"G31GLSH1").unwrap();
        assert!(cache.read_entry(key).is_none());

        // Overwrite cleanly -> recovers.
        cache.write_entry(key, &manifest).unwrap();
        assert_eq!(cache.read_entry(key).unwrap(), manifest);

        // Wrong compiler fingerprint must reject envelope.
        let env = encode_envelope(compiler_fingerprint(), &manifest).unwrap();
        assert!(decode_envelope([0xaa; 32], &env).is_none());
        assert_eq!(
            decode_envelope(compiler_fingerprint(), &env).unwrap(),
            manifest
        );
    }
}
