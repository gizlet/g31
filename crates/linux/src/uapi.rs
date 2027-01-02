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
layout!(PageFlip, 24, { crtc_id:u32, fb_id:u32, flags:u32, reserved:u32, user_data:u64 });
pub const PAGE_FLIP: Request<PageFlip> = Request::new(RW, DRM, 0xb0);
layout!(Handle, 8, { handle: u32, flags: u32 });
layout!(CreateBo, 24, { size: u32, flags: u32, handle: u32, pad: u32, offset: u64 });
layout!(MapBo, 16, { handle: u32, flags: u32, offset: u64 });
layout!(WaitBo, 16, { handle: u32, pad: u32, timeout_ns: i64 });
layout!(QueryBo, 16, { handle: u32, extra: u32, flags: u32, pad: u32 });
#[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
layout!(SyncOp, 16, { handle: u32, op: u32, offset: u32, size: u32 });
#[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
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
/// The CPU of this driver's devices keeps its caches in step itself.
#[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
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

layout!(Resources,64,{fb_ptr:u64,crtc_ptr:u64,connector_ptr:u64,encoder_ptr:u64,
fb_count:u32,crtc_count:u32,connector_count:u32,encoder_count:u32,min_width:u32,max_width:u32,min_height:u32,max_height:u32});
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub(crate) struct Mode {
    pub clock: u32,
    pub hdisplay: u16,
    pub hsync_start: u16,
    pub hsync_end: u16,
    pub htotal: u16,
    pub hskew: u16,
    pub vdisplay: u16,
    pub vsync_start: u16,
    pub vsync_end: u16,
    pub vtotal: u16,
    pub vscan: u16,
    pub vrefresh: u32,
    pub flags: u32,
    pub kind: u32,
    pub name: [u8; 32],
}
layout!(Crtc,104,{connectors:u64,count:u32,crtc:u32,fb:u32,x:u32,y:u32,gamma:u32,valid:u32,mode:Mode});
layout!(Encoder,20,{id:u32,kind:u32,crtc:u32,possible:u32,clones:u32});
layout!(Connector,80,{encoders:u64,modes:u64,props:u64,values:u64,mode_count:u32,prop_count:u32,encoder_count:u32,
encoder:u32,id:u32,kind:u32,kind_index:u32,status:u32,mm_width:u32,mm_height:u32,subpixel:u32,pad:u32});
pub const GET_RESOURCES: Request<Resources> = Request::new(RW, DRM, 0xa0);
pub const GET_CRTC: Request<Crtc> = Request::new(RW, DRM, 0xa1);
pub const SET_CRTC: Request<Crtc> = Request::new(RW, DRM, 0xa2);
pub const GET_ENCODER: Request<Encoder> = Request::new(RW, DRM, 0xa6);
pub const GET_CONNECTOR: Request<Connector> = Request::new(RW, DRM, 0xa7);

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    // Mirrored by tests/uapi.c against the pinned kernel declarations.
    #[test]
    fn linux_lp64_commands() {
        assert_eq!(VERSION.0, 0xc0406400);
        assert_eq!(GET_RESOURCES.0, 0xc04064a0);
        assert_eq!(GET_CRTC.0, 0xc06864a1);
        assert_eq!(SET_CRTC.0, 0xc06864a2);
        assert_eq!(GET_ENCODER.0, 0xc01464a6);
        assert_eq!(GET_CONNECTOR.0, 0xc05064a7);
        assert_eq!(size_of::<Mode>(), 68);
        assert_eq!(offset_of!(Crtc, mode), 36);
        assert_eq!(offset_of!(Connector, id), 48);
        assert_eq!(PAGE_FLIP.0, 0xc01864b0);
        assert_eq!(offset_of!(PageFlip, user_data), 16);
        assert_eq!(GET_CAP.0, 0xc010640c);
        assert_eq!(CLOSE.0, 0x40086409);
        assert_eq!(PRIME_EXPORT.0, 0xc00c642d);
        assert_eq!(PRIME_IMPORT.0, 0xc00c642e);
        assert_eq!(SUBMIT.0, 0x40306440);
        assert_eq!(WAIT_BO.0, 0x40106441);
        assert_eq!(CREATE_BO.0, 0xc0186442);
        assert_eq!(MMAP_BO.0, 0xc0106443);
        assert_eq!(GET_PARAM.0, 0xc0106444);
        assert_eq!(GET_BO_OFFSET.0, 0xc0106445);
        #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
        assert_eq!(SYNC_BO.0, 0xc010644c);
        assert_eq!(QUERY_BO.0, 0xc010644d);
        assert_eq!(SYNC_CREATE.0, 0xc00864bf);
        assert_eq!(SYNC_DESTROY.0, 0xc00864c0);
        assert_eq!(SYNC_EXPORT.0, 0xc01864c1);
        assert_eq!(SYNC_IMPORT.0, 0xc01864c2);
        assert_eq!(SYNC_WAIT.0, 0xc02864c3);
        assert_eq!(FILE_INFO.0, 0xc0383e04);
        assert_eq!(DMA_BUF_SYNC.0, 0x40086200);
        assert_eq!(align_of::<Submit>(), 8);
        assert_eq!(offset_of!(Version, name_len), 16);
        assert_eq!(offset_of!(Submit, in_syncs), 8);
        assert_eq!(offset_of!(Submit, in_sync_count), 16);
        assert_eq!(offset_of!(Submit, out_sync), 20);
        assert_eq!(offset_of!(Submit, bo_handles), 24);
        assert_eq!(offset_of!(Submit, bo_handle_count), 32);
        assert_eq!(offset_of!(Submit, requirements), 36);
        assert_eq!(offset_of!(Submit, jm_ctx_handle), 40);
        assert_eq!(offset_of!(CreateBo, offset), 16);
        assert_eq!(offset_of!(QueryBo, flags), 8);
        assert_eq!(offset_of!(SyncHandle, point), 16);
        assert_eq!(offset_of!(FileInfo, fences), 48);
    }
}
