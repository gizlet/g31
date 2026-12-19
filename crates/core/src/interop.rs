//! EGL, GBM and GL pass numerical capabilities into this module. Lookup
//! under a lock first, never interpret an application's EGLImage pointer
//! as Rust storage. Each consumer retains an independent strong pin.
use crate::duplicate;
use g31_abi::{
    Handle,
    interop::{ATTACH_SERVER_WAIT, CURRENT_FENCE_FD, INVALID, ImageDesc, Interop},
};
use g31_linux::{Buffer, Device, Fence, Status};
use std::{
    collections::HashMap,
    fs::File,
    os::{
        fd::{AsFd, IntoRawFd, OwnedFd},
        unix::fs::MetadataExt,
    },
    ptr::{null_mut, without_provenance_mut},
    sync::{
        Arc, LazyLock, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

static TABLE: Interop = Interop {
    render_fd,
    import_image,
    describe_image,
    export_image,
    destroy_image,
    create_fence,
    export_fence,
    wait_fence,
    destroy_fence,
    tag_linear,
    untag_linear,
};
pub extern "C" fn table() -> *const Interop {
    &TABLE
}

struct Registry<T>(Mutex<HashMap<usize, Arc<T>>>);
impl<T> Registry<T> {
    fn new() -> Self {
        Self(Mutex::default())
    }
    fn add(&self, value: T) -> Handle {
        static NEXT: AtomicUsize = AtomicUsize::new(0x1000_0001);
        let Ok(id) = NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(2))
        else {
            return null_mut();
        };
        let mut map = self.0.lock().unwrap_or_else(|p| p.into_inner());
        if map.try_reserve(1).is_err() {
            return null_mut();
        }
        map.insert(id, Arc::new(value));
        without_provenance_mut(id)
    }
    fn get(&self, key: Handle) -> Option<Arc<T>> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(key as usize))
            .cloned()
    }
    fn remove(&self, key: Handle) -> bool {
        let old = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(key as usize));
        old.is_some()
    }
}

pub struct ImagePlane {
    pub buffer: Buffer,
    pub stride: u32,
    pub offset: u32,
    pub modifier: u64,
}
pub struct Image {
    pub render: Device,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub planes: Vec<ImagePlane>,
    pub description: ImageDesc,
}
struct Linear {
    identity: (u64, u64),
    desc: ImageDesc,
    _pin: File,
}
enum InteropFence {
    Single(Fence),
    Group(Vec<crate::gl::WaitSource>),
}

static IMAGES: LazyLock<Registry<Image>> = LazyLock::new(Registry::new);
static FENCES: LazyLock<Registry<InteropFence>> = LazyLock::new(Registry::new);
static LINEAR: LazyLock<Registry<Linear>> = LazyLock::new(Registry::new);

pub fn image(key: Handle) -> Option<Arc<Image>> {
    IMAGES
        .get(key)
        .filter(|image| !image.planes.iter().any(|p| p.buffer.image_failed()))
}

unsafe extern "C" fn render_fd(device: Handle) -> i32 {
    // SAFETY: the table is private. Callers borrow the live core Device.
    let Some(d) = (unsafe { device.cast::<Device>().as_ref() }) else {
        return -1;
    };
    d.render_fd()
        .try_clone_to_owned()
        .map_or(-1, IntoRawFd::into_raw_fd)
}

unsafe extern "C" fn tag_linear(fd: i32, input: *const ImageDesc) -> Handle {
    // SAFETY: caller borrows a complete descriptor for the duration of this call.
    let Some(&desc) = (unsafe { input.as_ref() }) else {
        return null_mut();
    };
    let Some(file) = duplicate(fd).map(File::from) else {
        return null_mut();
    };
    let Ok(m) = file.metadata() else {
        return null_mut();
    };
    if desc.count != 1 || desc.planes[0].modifier != 0 || desc.end(0).is_none_or(|n| n > m.len()) {
        return null_mut();
    }
    LINEAR.add(Linear {
        identity: (m.dev(), m.ino()),
        desc,
        _pin: file,
    })
}
extern "C" fn untag_linear(key: Handle) -> bool {
    LINEAR.remove(key)
}

fn known_linear(m: &std::fs::Metadata, desc: &ImageDesc) -> bool {
    LINEAR
        .0
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .values()
        .any(|entry| {
            let layout = &entry.desc;
            entry.identity == (m.dev(), m.ino())
                && layout.width == desc.width
                && layout.height == desc.height
                && layout.format == desc.format
                && layout.count == desc.count
                && layout.planes[0].offset == desc.planes[0].offset
                && layout.planes[0].stride == desc.planes[0].stride
        })
}
fn import(d: &Device, mut desc: ImageDesc) -> Option<Image> {
    if !(1..=4).contains(&desc.count) {
        return None;
    }
    let mut planes = Vec::<ImagePlane>::new();
    planes.try_reserve_exact(desc.count as usize).ok()?;
    for i in 0..desc.count as usize {
        let p = desc.planes[i];
        let end = desc.end(i)?;
        let file = File::from(duplicate(p.fd)?);
        let meta = file.metadata().ok()?;
        if end > meta.len()
            || (p.modifier != 0 && !(p.modifier == INVALID && known_linear(&meta, &desc)))
        {
            return None;
        }
        let buffer = d.import(file.as_fd()).ok()?;
        if end > buffer.size() {
            return None;
        }
        for (j, prior) in planes.iter().enumerate() {
            if prior.buffer.handle() == buffer.handle()
                && u64::from(p.offset) < desc.end(j)?
                && u64::from(prior.offset) < end
            {
                return None;
            }
        }
        planes.push(ImagePlane {
            buffer,
            stride: p.stride,
            offset: p.offset,
            modifier: 0,
        });
        desc.planes[i].fd = -1;
        desc.planes[i].modifier = 0;
    }
    Some(Image {
        render: d.clone(),
        width: desc.width,
        height: desc.height,
        format: desc.format,
        planes,
        description: desc,
    })
}
unsafe extern "C" fn import_image(device: Handle, input: *const ImageDesc) -> Handle {
    // SAFETY: only trusted core Device handles and a borrowed descriptor enter here.
    let (Some(d), Some(&desc)) = (unsafe { device.cast::<Device>().as_ref() }, unsafe {
        input.as_ref()
    }) else {
        return null_mut();
    };
    import(d, desc).map_or(null_mut(), |value| IMAGES.add(value))
}
unsafe extern "C" fn describe_image(key: Handle, out: *mut ImageDesc) -> bool {
    let Some(image) = image(key) else {
        return false;
    };
    if out.is_null() {
        return false;
    }
    // SAFETY: checked lookup, caller supplies one writable record.
    unsafe { out.write(image.description) }
    true
}
extern "C" fn export_image(key: Handle, index: u32) -> i32 {
    image(key)
        .and_then(|i| i.planes.get(index as usize)?.buffer.export().ok())
        .map_or(-1, IntoRawFd::into_raw_fd)
}
extern "C" fn destroy_image(key: Handle) -> bool {
    IMAGES.remove(key)
}

unsafe extern "C" fn create_fence(device: Handle, fd: i32) -> Handle {
    // SAFETY: a live render device is held by the EGLDisplay.
    let Some(d) = (unsafe { device.cast::<Device>().as_ref() }) else {
        return null_mut();
    };
    if fd == CURRENT_FENCE_FD {
        let Some(fences) = crate::gl::snapshot_current_fences(d) else {
            return null_mut();
        };
        if fences.is_empty() {
            return d
                .import_fence(None)
                .map_or(null_mut(), |f| FENCES.add(InteropFence::Single(f)));
        }
        if fences.len() == 1
            && let Some(f) = fences[0].as_ready()
        {
            return FENCES.add(InteropFence::Single(f.clone()));
        }
        return FENCES.add(InteropFence::Group(fences));
    }
    let owned = if fd == -1 {
        None
    } else if let Some(f) = duplicate(fd) {
        Some(f)
    } else {
        return null_mut();
    };
    d.import_fence(owned.as_ref().map(AsFd::as_fd))
        .map_or(null_mut(), |f| FENCES.add(InteropFence::Single(f)))
}

#[cfg(target_os = "linux")]
fn merge_sync_fds(a: OwnedFd, b: OwnedFd) -> Option<OwnedFd> {
    use std::os::fd::{AsRawFd, FromRawFd};
    #[repr(C)]
    struct SyncMergeData {
        name: [u8; 32],
        fd2: i32,
        fence: i32,
        flags: u32,
        pad: u32,
    }
    const SYNC_IOC_MERGE: u32 = 0xc030_3e03;
    let mut data = SyncMergeData {
        name: [0; 32],
        fd2: b.as_raw_fd(),
        fence: -1,
        flags: 0,
        pad: 0,
    };
    // SAFETY: valid Linux sync_file fds and LP64 sync_merge_data struct.
    let rc = unsafe { libc::ioctl(a.as_raw_fd(), SYNC_IOC_MERGE as _, &mut data) };
    if rc == 0 && data.fence >= 0 {
        // SAFETY: SYNC_IOC_MERGE returns a new owned sync_file fd in `data.fence`.
        Some(unsafe { OwnedFd::from_raw_fd(data.fence) })
    } else {
        None
    }
}

#[cfg(not(target_os = "linux"))]
fn merge_sync_fds(_a: OwnedFd, _b: OwnedFd) -> Option<OwnedFd> {
    None
}

extern "C" fn export_fence(key: Handle) -> i32 {
    let Some(entry) = FENCES.get(key) else {
        return -1;
    };
    match entry.as_ref() {
        InteropFence::Single(f) => f.export().ok().map_or(-1, IntoRawFd::into_raw_fd),
        InteropFence::Group(list) => {
            let mut merged: Option<OwnedFd> = None;
            let mut fallback_ready: Option<g31_linux::Fence> = None;
            for ws in list.iter().rev() {
                let Ok(f) = ws.resolve() else {
                    return -1;
                };
                if f.status() == Status::Success {
                    if fallback_ready.is_none() {
                        fallback_ready = Some(f);
                    }
                    continue;
                }
                let Ok(fd) = f.export() else {
                    return -1;
                };
                merged = match merged {
                    None => Some(fd),
                    Some(prev) => match merge_sync_fds(prev, fd) {
                        Some(m) => Some(m),
                        None => return -1,
                    },
                };
            }
            if merged.is_none()
                && let Some(f) = fallback_ready
            {
                merged = f.export().ok();
            }
            merged.map_or(-1, IntoRawFd::into_raw_fd)
        }
    }
}
extern "C" fn wait_fence(key: Handle, ns: u64) -> i32 {
    let Some(entry) = FENCES.get(key) else {
        return -1;
    };
    if ns == ATTACH_SERVER_WAIT {
        return match entry.as_ref() {
            InteropFence::Single(fence) => match fence.status() {
                Status::Success => 1,
                Status::Active => i32::from(crate::gl::push_server_wait(fence.clone())),
                _ => -1,
            },
            InteropFence::Group(_) => 0,
        };
    }
    match entry.as_ref() {
        InteropFence::Single(fence) => {
            if ns != 0 && fence.status() == Status::Active {
                let _ = fence.wait(Duration::from_nanos(ns));
            }
            match fence.status() {
                Status::Success => 1,
                Status::Active => 0,
                _ => -1,
            }
        }
        InteropFence::Group(list) => {
            if ns == 0 {
                let mut active = false;
                for ws in list.iter().rev() {
                    match ws.poll_status() {
                        1 => (),
                        0 => active = true,
                        _ => return -1,
                    }
                }
                return if active { 0 } else { 1 };
            }
            let start = Instant::now();
            for ws in list.iter().rev() {
                let rem = if ns == u64::MAX {
                    Duration::from_nanos(u64::MAX)
                } else {
                    Duration::from_nanos(ns).saturating_sub(start.elapsed())
                };
                match ws.wait_status(rem) {
                    1 => (),
                    0 => return 0,
                    _ => return -1,
                }
            }
            1
        }
    }
}
extern "C" fn destroy_fence(key: Handle) -> bool {
    FENCES.remove(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn destroyed_external_key_does_not_kill_a_retained_sibling() {
        let pool = Registry::new();
        let key = pool.add([1u8, 2, 3, 4]);
        let texture = pool.get(key).unwrap();
        let weak = Arc::downgrade(&texture);
        assert!(pool.remove(key));
        assert!(pool.get(key).is_none());
        assert!(!pool.remove(key));
        assert_eq!(*texture, [1, 2, 3, 4]);
        assert_ne!(pool.add([0; 4]), key);
        drop(texture);
        assert!(weak.upgrade().is_none());
    }
    #[test]
    fn arbitrary_ids_fail_before_dereference() {
        for key in [
            null_mut(),
            without_provenance_mut(1),
            without_provenance_mut(usize::MAX),
        ] {
            assert!(image(key).is_none());
            assert_eq!(export_image(key, 0), -1);
            assert_eq!(export_fence(key), -1);
            assert_eq!(wait_fence(key, 0), -1);
            assert!(!destroy_fence(key));
            assert!(!destroy_image(key));
        }
    }
}
