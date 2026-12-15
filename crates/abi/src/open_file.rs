//! Share a GEM-handle namespace across duplicates of the *same* DRM file.
//! A second open of the same device node always gets a separate namespace.
//! The owning DSO supplies the registry and drops the last strong reference.
use std::{
    fs::File,
    io,
    sync::{Arc, Mutex, Weak},
};

pub struct Files<T>(Mutex<Vec<Weak<T>>>);

impl<T> Default for Files<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Files<T> {
    pub const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    pub fn get_or_open(
        &self,
        file: File,
        fd: impl Fn(&T) -> &File,
        create: impl FnOnce(File) -> io::Result<T>,
    ) -> io::Result<Arc<T>> {
        // Serialize lookup and construction. Weak entries never keep a DRM
        // file open or block the kernel from recycling a numerical fd.
        let mut files = self.0.lock().unwrap_or_else(|e| e.into_inner());
        files.retain(|entry| entry.strong_count() != 0);
        for entry in files.iter().filter_map(Weak::upgrade) {
            if same_file(&file, fd(&entry))? {
                return Ok(entry);
            }
        }
        files.try_reserve(1).map_err(io::Error::other)?;
        let value = Arc::new(create(file)?);
        files.push(Arc::downgrade(&value));
        Ok(value)
    }
}

#[cfg(target_os = "linux")]
fn same_file(a: &File, b: &File) -> io::Result<bool> {
    use std::os::{fd::AsRawFd, unix::fs::MetadataExt};
    const F_DUPFD_QUERY: libc::c_int = 1024 + 3;
    // SAFETY: both borrowed descriptors remain live. Linux compares file
    // descriptions, with no side effects on offsets, flags or ownership.
    match unsafe { libc::fcntl(a.as_raw_fd(), F_DUPFD_QUERY, b.as_raw_fd()) } {
        0 => return Ok(false),
        1 => return Ok(true),
        _ => {}
    }
    // Kernels predating F_DUPFD_QUERY may still expose the DRM client id.
    // If neither proof exists, do not create conflicting GEM owners.
    if a.metadata()?.rdev() != b.metadata()?.rdev() {
        return Ok(false);
    }
    let id = |f: &File| -> io::Result<u64> {
        std::fs::read_to_string(format!("/proc/self/fdinfo/{}", f.as_raw_fd()))?
            .lines()
            .find_map(|line| line.strip_prefix("drm-client-id:")?.trim().parse().ok())
            .ok_or(io::ErrorKind::Unsupported.into())
    };
    Ok(id(a)? == id(b)?)
}

#[cfg(not(target_os = "linux"))]
fn same_file(_: &File, _: &File) -> io::Result<bool> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn registry_never_keeps_a_render_file_open() {
        let files = Files::<File>::new();
        let first = files
            .get_or_open(File::open("/dev/null").unwrap(), |f| f, Ok)
            .unwrap();
        let weak = Arc::downgrade(&first);
        drop(first);
        assert!(weak.upgrade().is_none());
        let next = files
            .get_or_open(File::open("/dev/null").unwrap(), |f| f, Ok)
            .unwrap();
        assert_eq!(Arc::strong_count(&next), 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dup_and_reopen_are_different_even_for_same_node() {
        let a = File::open("/dev/null").unwrap();
        let dup = a.try_clone().unwrap();
        let other = File::open("/dev/null").unwrap();
        // /dev/null has no DRM fdinfo fallback on kernels older than 6.10.
        match same_file(&a, &dup) {
            Ok(true) => assert!(!same_file(&a, &other).unwrap()),
            Err(e) if e.kind() == io::ErrorKind::Unsupported => {}
            result => panic!("unexpected descriptor comparison {result:?}"),
        }
    }
}
