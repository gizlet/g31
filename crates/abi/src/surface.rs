//! GBM/EGL protocol. The core owns slot pins and never calls back into GBM.
//! Surface pointers are lookup keys only. A generation prevents pointer reuse
//! from redirecting an EGL window to a replacement native surface.
use super::Handle;

pub const SLOTS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SurfaceInfo {
    pub generation: u64,
    pub device: Handle,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Slot {
    pub bo: Handle,
    pub storage: Handle,
    pub stride: u32,
    pub offset: u32,
}

/// These handles are borrowed, valid until publish or cancel consumes the ticket.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Image {
    pub ticket: u64,
    pub render: Handle,
    pub storage: Handle,
    pub stride: u32,
    pub offset: u32,
}

#[repr(C)]
pub struct SurfaceRegistry {
    pub register: unsafe extern "C" fn(Handle, Handle, *const SurfaceInfo, *const Slot) -> u64,
    pub unregister: extern "C" fn(Handle, u64),
    pub describe: unsafe extern "C" fn(Handle, *mut SurfaceInfo) -> bool,
    pub acquire: unsafe extern "C" fn(Handle, u64, *mut Image) -> bool,
    pub publish: extern "C" fn(Handle, u64, u64) -> bool,
    pub cancel: extern "C" fn(Handle, u64, u64) -> bool,
    pub lock_front: extern "C" fn(Handle, u64) -> Handle,
    pub release: extern "C" fn(Handle, u64, Handle) -> bool,
    pub has_free: extern "C" fn(Handle, u64) -> bool,
    pub register_device: unsafe extern "C" fn(Handle, Handle) -> u64,
    pub unregister_device: extern "C" fn(Handle, u64),
    /// The result is owned by the caller and must be released by Api.close.
    pub pin_device: extern "C" fn(Handle, u64) -> Handle,
    pub device_generation: extern "C" fn(Handle) -> u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lp64_layout() {
        assert_eq!(size_of::<SurfaceInfo>(), 32);
        assert_eq!(size_of::<Slot>(), 24);
        assert_eq!(size_of::<Image>(), 32);
        assert_eq!(size_of::<SurfaceRegistry>(), 104);
    }
}
