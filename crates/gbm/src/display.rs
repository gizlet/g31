//! A KMS file has its own GEM namespace. Keep a duplicate of the caller's
//! file, never open another primary node to acquire a second master. Allocate
//! on this side and import dma-buf into the render file for GPU writes.
use super::{Api, Handle, Layout};
use std::{
    collections::HashMap,
    fs::File,
    io,
    os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd},
    sync::{Arc, Mutex, Weak},
};

#[repr(C)]
#[derive(Default)]
struct CreateDumb {
    height: u32,
    width: u32,
    bpp: u32,
    flags: u32,
    handle: u32,
    pitch: u32,
    size: u64,
}

#[repr(C)]
struct Prime {
    handle: u32,
    flags: u32,
    fd: i32,
}

#[repr(C)]
struct Cap {
    id: u64,
    value: u64,
}

const _: () = {
    assert!(size_of::<CreateDumb>() == 32);
    assert!(size_of::<Prime>() == 12);
    assert!(size_of::<Cap>() == 16);
};

// Linux asm-generic/ioctl.h and include/uapi/drm/drm{,_mode}.h (LP64).
const fn request<T>(nr: u32, read: bool) -> u32 {
    (if read { 3 } else { 1 }) << 30 | (size_of::<T>() as u32) << 16 | (b'd' as u32) << 8 | nr
}

fn call<T>(file: &File, nr: u32, read: bool, arg: &mut T) -> io::Result<()> {
    let op = request::<T>(nr, read);
    #[cfg(target_os = "linux")]
    {
        // SAFETY: the callers choose the matching fixed-size DRM record
        // and borrow it exclusively until the syscall returns.
        if unsafe { libc::ioctl(file.as_raw_fd(), op as _, arg as *mut T) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, op, arg);
        Err(io::ErrorKind::Unsupported.into())
    }
}

#[cfg(target_os = "linux")]
fn is_primary(fd: &File) -> io::Result<bool> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let metadata = fd.metadata()?;
    Ok(metadata.file_type().is_char_device()
        && libc::major(metadata.rdev()) == 226
        && libc::minor(metadata.rdev()) < 64)
}

#[cfg(not(target_os = "linux"))]
fn is_primary(_: &File) -> io::Result<bool> {
    Ok(false)
}

struct Kms {
    file: File,
    handles: Mutex<HashMap<u32, Weak<Scanout>>>,
}

pub struct Display(Arc<Kms>);

pub struct Scanout {
    owner: Arc<Kms>,
    pub handle: u32,
    dumb: bool,
}

impl Drop for Scanout {
    fn drop(&mut self) {
        let mut handles = self.owner.handles.lock().unwrap_or_else(|e| e.into_inner());
        handles.remove(&self.handle);
        if self.dumb {
            // MODE_DESTROY_DUMB removes its own GEM handle.
            let _ = call(&self.owner.file, 0xb4, true, &mut self.handle);
        } else {
            let _ = call(&self.owner.file, 0x09, false, &mut [self.handle, 0u32]);
        }
    }
}

impl Scanout {
    pub fn export(&self) -> io::Result<OwnedFd> {
        let mut prime = Prime {
            handle: self.handle,
            flags: (libc::O_CLOEXEC | libc::O_RDWR) as u32,
            fd: -1,
        };
        call(&self.owner.file, 0x2d, true, &mut prime)?;
        if prime.fd < 0 {
            return Err(io::Error::other("display PRIME returned no fd"));
        }
        // SAFETY: the display transferred ownership of its new dma-buf fd.
        Ok(unsafe { OwnedFd::from_raw_fd(prime.fd) })
    }
}

impl Display {
    pub fn open(fd: BorrowedFd<'_>, core: &'static Api) -> io::Result<(Self, Handle)> {
        let file = File::from(fd.try_clone_to_owned()?);
        if !is_primary(&file)? {
            return Err(io::ErrorKind::Unsupported.into());
        }
        for (id, mask) in [(1, 1), (5, 3)] {
            // DUMB_BUFFER, PRIME import & export
            let mut cap = Cap { id, value: 0 };
            call(&file, 0x0c, true, &mut cap)?;
            if cap.value & mask != mask {
                return Err(io::ErrorKind::Unsupported.into());
            }
        }
        static FILES: g31_abi::open_file::Files<Kms> = g31_abi::open_file::Files::new();
        let kms = FILES.get_or_open(
            file,
            |k| &k.file,
            |file| {
                Ok(Kms {
                    file,
                    handles: Mutex::default(),
                })
            },
        )?;
        let mut selected: Handle = std::ptr::null_mut();
        for minor in 128..192 {
            use std::os::unix::fs::OpenOptionsExt;
            let Ok(node) = File::options()
                .read(true)
                .write(true)
                .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC | libc::O_NOCTTY)
                .open(format!("/dev/dri/renderD{minor}"))
            else {
                continue;
            };
            // SAFETY: only a validated G31 render file can open in core.
            let candidate = unsafe { (core.open)(node.as_raw_fd()) };
            if candidate.is_null() {
                continue;
            }
            if !selected.is_null() {
                // Ambiguity requires explicit board pairing, never silently
                // pick an unrelated GPU by the render node's minor number.
                unsafe {
                    (core.close)(candidate);
                    (core.close)(selected);
                }
                return Err(io::ErrorKind::Unsupported.into());
            }
            selected = candidate;
        }
        if selected.is_null() {
            return Err(io::ErrorKind::NotFound.into());
        }
        Ok((Self(kms), selected))
    }

    pub fn allocate(&self, layout: Layout) -> io::Result<(Arc<Scanout>, Layout)> {
        let mut arg = CreateDumb {
            height: layout.height,
            width: layout.stride / layout.cpp,
            bpp: layout.cpp * 8,
            ..Default::default()
        };
        let mut handles = self.0.handles.lock().unwrap_or_else(|e| e.into_inner());
        handles.try_reserve(1).map_err(io::Error::other)?;
        call(&self.0.file, 0xb2, true, &mut arg)?;
        if arg.handle == 0 || handles.contains_key(&arg.handle) {
            return Err(io::Error::other("invalid KMS handle"));
        }
        let owner = Arc::new(Scanout {
            owner: self.0.clone(),
            handle: arg.handle,
            dumb: true,
        });
        handles.insert(arg.handle, Arc::downgrade(&owner));
        drop(handles);
        let actual = accept_layout(layout, &arg)?;
        Ok((owner, actual))
    }

    pub fn import(&self, fd: i32) -> io::Result<Arc<Scanout>> {
        let mut arg = Prime {
            handle: 0,
            flags: 0,
            fd,
        };
        let mut handles = self.0.handles.lock().unwrap_or_else(|e| e.into_inner());
        handles.try_reserve(1).map_err(io::Error::other)?;
        call(&self.0.file, 0x2e, true, &mut arg)?;
        if arg.handle == 0 {
            return Err(io::Error::other("invalid KMS PRIME handle"));
        }
        if let Some(existing) = handles.get(&arg.handle) {
            // PRIME may return the same GEM handle without acquiring a new
            // reference. Do not close a handle that is already retiring.
            return existing.upgrade().ok_or(io::ErrorKind::WouldBlock.into());
        }
        let owner = Arc::new(Scanout {
            owner: self.0.clone(),
            handle: arg.handle,
            dumb: false,
        });
        handles.insert(arg.handle, Arc::downgrade(&owner));
        Ok(owner)
    }
}

fn accept_layout(layout: Layout, dumb: &CreateDumb) -> io::Result<Layout> {
    layout
        .with_pitch(dumb.pitch, 0)
        .filter(|actual| u64::from(actual.bytes) <= dumb.size)
        .ok_or_else(|| io::Error::other("KMS pitch or allocation size is not renderable"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn display_pitch_comes_from_the_kernel() {
        let layout = Layout::linear(31, 3, 1, 5, true).unwrap();
        let mut dumb = CreateDumb {
            pitch: 256,
            size: 768,
            ..Default::default()
        };
        let actual = accept_layout(layout, &dumb).unwrap();
        assert_eq!((actual.width, actual.stride, actual.bytes), (31, 256, 768));
        dumb.size = 767;
        assert!(accept_layout(layout, &dumb).is_err());
        dumb.pitch = 124;
        assert!(accept_layout(layout, &dumb).is_err());
        assert_eq!(request::<CreateDumb>(0xb2, true), 0xc02064b2);
        assert_eq!(request::<[u32; 2]>(0x09, false), 0x40086409);
    }
}
