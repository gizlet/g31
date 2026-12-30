//! Filesystem tests inject a private directory. They never consult or
//! change XDG_CACHE_HOME, including when cargo runs these tests in parallel.
use super::*;
use std::{
    fs::{self, DirBuilder, Permissions},
    os::unix::fs::{DirBuilderExt, PermissionsExt, symlink},
    sync::atomic::{AtomicUsize, Ordering},
};

const APP: [u8; 32] = [7; 32];
const UUID: [u8; 16] = [0x31; 16];

fn disk_at(path: &Path, uuid: [u8; 16], app: [u8; 32]) -> io::Result<Disk> {
    Disk::at(path, c"g31-vulkan", b"g31-vulkan-v1\0", uuid, app)
}

struct Root(PathBuf);

impl Root {
    fn new() -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let base = ["TEST_TMPDIR", "CARGO_TARGET_DIR"]
            .iter()
            .find_map(env::var_os)
            .map(PathBuf::from)
            .unwrap_or_else(env::temp_dir)
            .canonicalize()
            .unwrap();
        let dir = base.join(format!(
            "g31-cache-test-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        DirBuilder::new().mode(0o700).create(&dir).unwrap();
        Self(dir)
    }

    fn disk(&self) -> Disk {
        disk_at(&self.0, UUID, APP).unwrap()
    }
    fn folder(&self) -> PathBuf {
        self.0.join("g31-vulkan").join(
            namespace(b"g31-vulkan-v1\0", APP)
                .unwrap()
                .to_str()
                .unwrap(),
        )
    }
    fn data(&self, d: &Disk) -> PathBuf {
        self.folder().join(d.name.to_str().unwrap())
    }
}
impl Drop for Root {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn mode(path: &Path, mode: u32) {
    fs::set_permissions(path, Permissions::from_mode(mode)).unwrap();
}

#[test]
fn app_identity_uuid_and_private_permissions_survive_reopening() {
    let root = Root::new();
    let d = root.disk();
    let other = disk_at(&root.0, UUID, [9; 32]).unwrap();
    let version = disk_at(&root.0, [0x32; 16], APP).unwrap();
    assert_eq!(d.read(), None);
    d.write(b"hello").unwrap();
    assert_eq!(other.read(), None);
    assert_eq!(version.read(), None);
    other.write(b"other").unwrap();
    version.write(b"version").unwrap();
    assert_eq!(root.disk().read().unwrap(), b"hello");
    assert_eq!(other.read().unwrap(), b"other");
    assert_eq!(version.read().unwrap(), b"version");
    for dir in [root.0.join("g31-vulkan"), root.folder()] {
        assert_eq!(dir.metadata().unwrap().mode() & 0o7777, 0o700);
    }
    let path = root.data(&d);
    assert_eq!(path.metadata().unwrap().mode() & 0o7777, 0o600);
    let mut stat = entry(&d.dir, &d.name, true).unwrap().unwrap();
    stat.st_uid = uid().wrapping_add(1);
    assert!(check_entry(&stat, false).is_err());
    stat.st_uid = uid();
    for kind in [libc::S_IFCHR, libc::S_IFBLK, libc::S_IFSOCK] {
        stat.st_mode = kind | 0o600;
        assert!(check_entry(&stat, false).is_err());
    }
}

#[test]
fn rejects_unsafe_components_and_keeps_open_directory_pinned() {
    let root = Root::new();
    let other = Root::new();
    for path in [
        Path::new("relative"),
        Path::new("/"),
        &root.0.join(".."),
        &root.0.join("absent"),
    ] {
        assert!(disk_at(path, UUID, APP).is_err());
    }
    mode(&root.0, 0o777);
    assert!(disk_at(&root.0, UUID, APP).is_err());
    mode(&root.0, 0o700);
    let linked = root.0.join("redirect");
    symlink(&other.0, &linked).unwrap();
    assert!(disk_at(&linked, UUID, APP).is_err());
    assert!(disk_at(&linked.join(""), UUID, APP).is_err());
    let driver = root.0.join("g31-vulkan");
    symlink(&other.0, &driver).unwrap();
    assert!(disk_at(&root.0, UUID, APP).is_err());
    fs::remove_file(&driver).unwrap();
    DirBuilder::new().mode(0o700).create(&driver).unwrap();
    let dir = root.folder();
    symlink(&other.0, &dir).unwrap();
    assert!(disk_at(&root.0, UUID, APP).is_err());
    fs::remove_file(&dir).unwrap();
    let disk = root.disk();
    let detached = root.0.join("detached");
    fs::rename(&dir, &detached).unwrap();
    symlink(&other.0, &dir).unwrap();
    disk.write(b"stays here").unwrap();
    assert_eq!(disk.read().unwrap(), b"stays here");
    assert!(fs::read_dir(&other.0).unwrap().next().is_none());
}

#[test]
fn folders_above_need_not_be_readable_and_may_be_links() {
    let root = Root::new();
    let system = root.0.join("system");
    let own = system.join("own");
    for dir in [&system, &own] {
        DirBuilder::new().mode(0o700).create(dir).unwrap();
    }
    let link = root.0.join("data");
    symlink(&system, &link).unwrap();
    // Searching is all that the user may do here.
    mode(&system, 0o100);
    let results = [own, link.join("own"), link.join("own/")].map(|path| {
        let disk = disk_at(&path, UUID, APP)?;
        disk.write(b"kept")?;
        Ok::<_, io::Error>(disk.read())
    });
    mode(&system, 0o700);
    for result in results {
        assert_eq!(result.unwrap().unwrap(), b"kept");
    }
}

#[test]
fn no_follow_special_files_multiple_links_or_read_only_endpoints() {
    let root = Root::new();
    let d = root.disk();
    let data = root.data(&d);
    let outside = root.0.join("unrelated");
    fs::write(&outside, b"keep").unwrap();
    mode(&outside, 0o600);
    let reject = || {
        assert!(d.read().is_none());
        assert!(d.write(b"reject").is_err());
        assert_eq!(fs::read(&outside).unwrap(), b"keep");
        fs::remove_file(&data).unwrap();
    };
    symlink(&outside, &data).unwrap();
    reject();
    fs::hard_link(&outside, &data).unwrap();
    reject();
    // SAFETY: create only a private named pipe. No endpoint is opened.
    assert_eq!(
        unsafe { libc::mkfifoat(d.dir.as_raw_fd(), d.name.as_ptr(), 0o600) },
        0
    );
    reject();
    d.write(b"readable").unwrap();
    mode(&data, 0o400);
    assert_eq!(d.read().unwrap(), b"readable");
    assert!(d.write(b"new").is_err());
    mode(&data, 0o644);
    reject();
    d.write(b"old").unwrap();
    mode(&root.folder(), 0o500);
    assert_eq!(root.disk().read().unwrap(), b"old");
    assert!(d.write(b"new").is_err());
    mode(&root.folder(), 0o755);
    assert!(d.read().is_none());
    assert!(disk_at(&root.0, UUID, APP).is_err());
    mode(&root.folder(), 0o700);
    let stage = root.folder().join(STAGING.to_str().unwrap());
    symlink(&outside, &stage).unwrap();
    assert!(d.write(b"new").is_err());
    assert!(stage.is_symlink());
    assert_eq!(d.read().unwrap(), b"old");
}

#[test]
fn concurrent_writers_fail_fast_and_readers_observe_only_complete_versions() {
    let root = Root::new();
    let d = root.disk();
    let other = root.disk();
    d.write(b"old").unwrap();
    d.publish(7, |f| {
        f.write_all(b"partial")?;
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    for writer in [&d, &other] {
                        assert_eq!(
                            writer.write(b"loser").unwrap_err().kind(),
                            ErrorKind::WouldBlock
                        );
                        assert_eq!(writer.read().unwrap(), b"old");
                    }
                })
                .join()
                .unwrap();
        });
        Ok(())
    })
    .unwrap();
    assert_eq!(other.read().unwrap(), b"partial");
    other.write(b"last").unwrap();
    assert_eq!(d.read().unwrap(), b"last");
}

#[test]
fn failed_or_short_write_does_not_publish_and_bounds_precede_allocation() {
    let root = Root::new();
    let d = root.disk();
    d.write(b"good").unwrap();
    let stage = root.folder().join(STAGING.to_str().unwrap());
    fs::write(&stage, b"interrupted").unwrap();
    mode(&stage, 0o600);
    let error = d
        .publish(64, |f| {
            f.write_all(&[2; 10])?;
            Err(io::Error::from_raw_os_error(libc::ENOSPC))
        })
        .unwrap_err();
    assert_eq!(error.raw_os_error(), Some(libc::ENOSPC));
    assert!(!stage.exists());
    assert_eq!(
        d.publish(64, |f| f.write_all(b"short")).unwrap_err().kind(),
        ErrorKind::WriteZero
    );
    assert!(d.publish(MAX + 1, |_| unreachable!()).is_err());
    assert!(d.write(&[]).is_err());
    assert_eq!(d.read().unwrap(), b"good");
    let data = root.data(&d);
    File::options()
        .write(true)
        .open(&data)
        .unwrap()
        .set_len(MAX as u64 + 1)
        .unwrap();
    assert_eq!(d.read(), None);
    d.write(b"fixed").unwrap();
    assert_eq!(d.read().unwrap(), b"fixed");
}

#[test]
fn eviction_keeps_other_applications_and_unrelated_files() {
    let root = Root::new();
    let _ = root.disk();
    let shared = root.folder().join("other.bin");
    fs::write(&shared, b"unrelated").unwrap();
    let other = disk_at(&root.0, UUID, [9; 32]).unwrap();
    other.write(b"keep").unwrap();
    for version in 0..10 {
        let disk = disk_at(&root.0, [version; 16], APP).unwrap();
        disk.write(&[version; 32]).unwrap();
        assert_eq!(disk.read().unwrap(), [version; 32]);
        assert!(fs::read_dir(root.folder()).unwrap().count() <= VERSIONS + 1);
    }
    assert_eq!(fs::read_dir(root.folder()).unwrap().count(), VERSIONS + 1);
    assert_eq!(other.read().unwrap(), b"keep");
    assert_eq!(fs::read(shared).unwrap(), b"unrelated");
}

#[test]
fn a_program_behind_the_loader_is_known_by_its_own_name() {
    let file = |exe: &str, first: Option<&str>| program(exe.into(), first.map(OsString::from));
    let loader = "/system/lib/ld-linux-aarch64.so.1";
    let game = Some("/apps/game/bin/game");
    assert_eq!(file("/apps/other", game), Path::new("/apps/other"));
    assert_eq!(file(loader, game), Path::new("/apps/game/bin/game"));
    assert_eq!(file(loader, None), Path::new(loader));
    assert_eq!(file(loader, Some("")), Path::new(loader));
    let here = env::current_dir().unwrap();
    assert_eq!(file(loader, Some(".")), here.canonicalize().unwrap());
}

#[test]
fn a_digest_belongs_to_its_data() {
    let mut data = b"programs".to_vec();
    seal(&mut data);
    assert_eq!(unseal(&data), Some(&b"programs"[..]));
    for at in [0, 7, 8, data.len() - 1] {
        let mut bad = data.clone();
        bad[at] ^= 0x10;
        assert_eq!(unseal(&bad), None);
        assert_eq!(unseal(&data[..at]), None);
    }
}
