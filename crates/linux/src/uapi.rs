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

const WRITE: u32 = 1;
layout!(Handle, 8, { handle: u32, flags: u32 });
layout!(CreateBo, 24, { size: u32, flags: u32, handle: u32, pad: u32, offset: u64 });
layout!(MapBo, 16, { handle: u32, flags: u32, offset: u64 });
layout!(WaitBo, 16, { handle: u32, pad: u32, timeout_ns: i64 });
layout!(QueryBo, 16, { handle: u32, extra: u32, flags: u32, pad: u32 });
layout!(SyncOp, 16, { handle: u32, op: u32, offset: u32, size: u32 });
layout!(SyncBo, 16, { ops: u64, count: u32, pad: u32 });
layout!(Prime, 12, { handle: u32, flags: u32, fd: i32 });
layout!(DmaBufSync, 8, { flags: u64 });
pub const CLOSE: Request<Handle> = Request::new(WRITE, DRM, 0x09);
pub const PRIME_EXPORT: Request<Prime> = Request::new(RW, DRM, 0x2d);
pub const PRIME_IMPORT: Request<Prime> = Request::new(RW, DRM, 0x2e);
pub const WAIT_BO: Request<WaitBo> = Request::new(WRITE, DRM, 0x41);
pub const CREATE_BO: Request<CreateBo> = Request::new(RW, DRM, 0x42);
pub const MMAP_BO: Request<MapBo> = Request::new(RW, DRM, 0x43);
pub const GET_BO_OFFSET: Request<MapBo> = Request::new(RW, DRM, 0x45);
pub const SYNC_BO: Request<SyncBo> = Request::new(RW, DRM, 0x4c);
pub const QUERY_BO: Request<QueryBo> = Request::new(RW, DRM, 0x4d);
pub const DMA_BUF_SYNC: Request<DmaBufSync> = Request::new(WRITE, b'b', 0);

layout!(Submit, 48, {
    jc: u64, in_syncs: u64, in_sync_count: u32, out_sync: u32,
    bo_handles: u64, bo_handle_count: u32, requirements: u32, jm_ctx_handle: u32, pad: u32,
});
layout!(SyncHandle, 24, { handle: u32, flags: u32, fd: i32, pad: u32, point: u64 });
layout!(SyncWait, 40, {
    handles: u64, timeout_ns: i64, count: u32, flags: u32,
    first_signaled: u32, pad: u32, deadline_ns: u64,
});
layout!(FileInfo, 56, {
    name: [u8;32], status: i32, flags: u32, num_fences: u32, pad: u32, fences: u64,
});
layout!(FenceInfo, 80, {
    name: [u8;32], driver: [u8;32], status: i32, flags: u32, timestamp_ns: u64,
});
pub const SUBMIT: Request<Submit> = Request::new(WRITE, DRM, 0x40);
pub const SYNC_CREATE: Request<Handle> = Request::new(RW, DRM, 0xbf);
pub const SYNC_DESTROY: Request<Handle> = Request::new(RW, DRM, 0xc0);
pub const SYNC_EXPORT: Request<SyncHandle> = Request::new(RW, DRM, 0xc1);
pub const SYNC_IMPORT: Request<SyncHandle> = Request::new(RW, DRM, 0xc2);
pub const SYNC_WAIT: Request<SyncWait> = Request::new(RW, DRM, 0xc3);
pub const FILE_INFO: Request<FileInfo> = Request::new(RW, b'>', 4);
