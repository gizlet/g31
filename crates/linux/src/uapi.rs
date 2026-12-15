//! Linux LP64 UAPI at v7.1.2, include/uapi/{drm/{drm,panfrost_drm},linux/{dma-buf,sync_file}}.h.
//! These bind only requests we use. Requests are tied to their exact struct at compile time.
use std::{
    io,
    marker::PhantomData,
    os::fd::{AsFd, AsRawFd},
};

pub(crate) struct Request<T>(u32, PhantomData<T>);

const RW: u32 = 3;
const DRM: u8 = b'd';

impl<T> Request<T> {
    const fn new(direction: u32, class: u8, nr: u8) -> Self {
        assert!(size_of::<T>() <= 0x3fff);
        Self(
            direction << 30 | (size_of::<T>() as u32) << 16 | (class as u32) << 8 | nr as u32,
            PhantomData,
        )
    }

    pub fn call(&self, fd: impl AsFd, arg: &mut T) -> io::Result<()> {
        let fd = fd.as_fd().as_raw_fd();
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (self.0, fd, arg);
            Err(io::ErrorKind::Unsupported.into())
        }
        #[cfg(target_os = "linux")]
        {
            // SAFETY: T is the exact LP64 kernel layout associated with this request.
            // The pointed-to storage is borrowed until the syscall returns.
            if unsafe { libc::ioctl(fd, self.0 as _, arg as *mut T) } < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
    }
}

macro_rules! layout {
    ($name:ident, $len:literal, { $($field:ident: $ty:ty),+ $(,)? }) => {
        #[repr(C)]
        #[derive(Default)]
        pub(crate) struct $name { $(pub $field: $ty),+ }
        const _: () = assert!(size_of::<$name>() == $len);
    }
}

layout!(Version, 64, {
    major: i32, minor: i32, patchlevel: i32, pad: u32,
    name_len: u64, name: u64, date_len: u64, date: u64, desc_len: u64, desc: u64,
});
layout!(Capability, 16, { id: u64, value: u64 });
layout!(Param, 16, { param: u32, pad: u32, value: u64 });
pub const VERSION: Request<Version> = Request::new(RW, DRM, 0);
pub const GET_CAP: Request<Capability> = Request::new(RW, DRM, 0x0c);
pub const GET_PARAM: Request<Param> = Request::new(RW, DRM, 0x44);
