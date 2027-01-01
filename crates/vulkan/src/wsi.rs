// Platform resources are keyed by non-reused image identities. Display
// handles are borrowed from the application for the surface's lifetime.
use crate::{device::swapchain, entry, physical, queue::Render};
use ash::vk::{self, Handle as _};
use std::{
    ffi::{CStr, c_char},
    os::fd::{FromRawFd, OwnedFd},
    ptr,
    sync::{Arc, Mutex},
};
pub(crate) mod display;
#[cfg(test)]
pub(crate) mod fixture;
mod queries;
mod wayland;
mod x11;
pub(crate) type Result<T = ()> = std::result::Result<T, vk::Result>;

#[derive(Clone, Copy)]
pub(crate) struct Caps {
    pub extent: Option<[u32; 2]>,
    pub format: vk::Format,
    pub alpha: vk::CompositeAlphaFlagsKHR,
}
#[derive(Clone, Copy)]
pub(crate) struct Frame {
    pub mode: vk::PresentModeKHR,
    pub key: u64,
    pub size: [u32; 2],
    pub format: vk::Format,
    pub alpha: vk::CompositeAlphaFlagsKHR,
}
pub(crate) struct External {
    pub fd: OwnedFd,
    pub stride: u32,
    pub bytes: u64,
}
pub(crate) trait Platform: Send + Sync {
    fn synchronous_present(&self) -> bool {
        false
    }
    fn mailbox(&self) -> bool {
        false
    }
    fn caps(&self, render: &Render) -> Result<Caps>;
    // A cached health/resize check. Never perform a new blocking roundtrip
    // in the zero-timeout acquire path.
    fn status(&self, _frame: Frame) -> Result {
        Ok(())
    }
    // Display-owned allocation with implicit registration, for direct KMS.
    // Window protocols take a renderer-exported dma-buf via register.
    fn allocate(&self, _frame: Frame) -> Result<Option<External>> {
        Ok(None)
    }
    fn register(&self, frame: Frame, fd: OwnedFd, stride: u32) -> Result;
    // Return NOT_READY only if no request has been submitted, e.g. FIFO
    // pacing. No polling method may block the GPU progress thread.
    fn present(&self, key: u64) -> Result;
    fn released(&self, key: u64) -> Result<bool>;
    fn retire(&self, key: u64);
}

const INVALID: vk::Result = vk::Result::ERROR_INITIALIZATION_FAILED;
pub(crate) const LOST: vk::Result = vk::Result::ERROR_SURFACE_LOST_KHR;
pub(crate) const STALE: vk::Result = vk::Result::ERROR_OUT_OF_DATE_KHR;
pub(crate) const MAX_IMAGES: u32 = 8;
pub(crate) const MIN_IMAGES: u32 = 2;
pub(crate) const USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw()
        | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

fn render_fd(render: &Render) -> Result<OwnedFd> {
    if render.device.is_null()
        || !render.api.header.supports(
            g31_abi::MAJOR,
            g31_abi::MINOR,
            g31_abi::API_BYTES,
            g31_abi::INTEROP,
        )
    {
        return Err(LOST);
    }
    // SAFETY: Render owns the core device and the table returns a fresh
    // CLOEXEC duplicate. No platform closes the original render file.
    unsafe {
        let ops = (render.api.interop)().as_ref().ok_or(LOST)?;
        let fd = (ops.render_fd)(render.device);
        if fd < 0 {
            return Err(LOST);
        }
        Ok(OwnedFd::from_raw_fd(fd))
    }
}

const SURFACE: u16 = 1;
const DISPLAY: u16 = 2;
const DIRECT: u16 = 4;
const ACQUIRE_DRM: u16 = 8;
const WAYLAND: u16 = 16;
const XCB: u16 = 32;
const XLIB: u16 = 64;
#[cfg(test)]
const HEADLESS: u16 = 128;
/// Queries with chains of structures, which have nothing to do with a display.
const PROPERTIES2: u16 = 256;
const EXTENSIONS: &[(u16, &CStr, u32)] = &[
    (SURFACE, vk::KHR_SURFACE_NAME, vk::KHR_SURFACE_SPEC_VERSION),
    (DISPLAY, vk::KHR_DISPLAY_NAME, vk::KHR_DISPLAY_SPEC_VERSION),
    (
        DIRECT,
        vk::EXT_DIRECT_MODE_DISPLAY_NAME,
        vk::EXT_DIRECT_MODE_DISPLAY_SPEC_VERSION,
    ),
    (
        ACQUIRE_DRM,
        vk::EXT_ACQUIRE_DRM_DISPLAY_NAME,
        vk::EXT_ACQUIRE_DRM_DISPLAY_SPEC_VERSION,
    ),
    (
        WAYLAND,
        vk::KHR_WAYLAND_SURFACE_NAME,
        vk::KHR_WAYLAND_SURFACE_SPEC_VERSION,
    ),
    (
        XCB,
        vk::KHR_XCB_SURFACE_NAME,
        vk::KHR_XCB_SURFACE_SPEC_VERSION,
    ),
    (
        XLIB,
        vk::KHR_XLIB_SURFACE_NAME,
        vk::KHR_XLIB_SURFACE_SPEC_VERSION,
    ),
    #[cfg(test)]
    (
        HEADLESS,
        vk::EXT_HEADLESS_SURFACE_NAME,
        vk::EXT_HEADLESS_SURFACE_SPEC_VERSION,
    ),
    (
        PROPERTIES2,
        vk::KHR_GET_PHYSICAL_DEVICE_PROPERTIES2_NAME,
        vk::KHR_GET_PHYSICAL_DEVICE_PROPERTIES2_SPEC_VERSION,
    ),
];

pub(crate) fn supported() -> u16 {
    PROPERTIES2 | surfaces()
}

/// Whether an instance with these extensions can show images.
pub(crate) fn presents(extensions: u16) -> bool {
    extensions & SURFACE != 0
}

fn surfaces() -> u16 {
    #[cfg(test)]
    if fixture::enabled() {
        return SURFACE | HEADLESS;
    }
    // Extension discovery alone never opens a DRM file or a connection.
    if cfg!(test)
        || !cfg!(all(target_os = "linux", target_arch = "aarch64"))
        || std::env::var_os("G31_DIAGNOSTIC").as_deref() != Some(std::ffi::OsStr::new("1"))
    {
        return 0;
    }
    let mut flags = 0;
    if display::available() {
        flags |= DISPLAY | DIRECT | ACQUIRE_DRM
    }
    if wayland::available() {
        flags |= WAYLAND
    }
    if x11::xcb_available() {
        flags |= XCB
    }
    if x11::xlib_available() {
        flags |= XLIB
    }
    if flags == 0 { 0 } else { flags | SURFACE }
}

pub(crate) fn properties(name: &CStr, version: u32) -> vk::ExtensionProperties {
    let mut p = vk::ExtensionProperties {
        spec_version: version,
        ..Default::default()
    };
    for (dst, &byte) in p.extension_name.iter_mut().zip(name.to_bytes()) {
        *dst = byte as c_char
    }
    p
}
pub(crate) unsafe fn enumerate<T: Copy>(
    count: *mut u32,
    out: *mut T,
    items: impl Iterator<Item = T>,
) -> vk::Result {
    if count.is_null() || !count.is_aligned() || !out.is_aligned() {
        return INVALID;
    }
    // SAFETY: capacity belongs to the caller. The count-only route must not
    // read an uninitialized input count or write any output records.
    unsafe {
        let cap = if out.is_null() {
            u32::MAX
        } else {
            count.read()
        };
        let mut n = 0;
        for item in items {
            if n == cap {
                count.write(n);
                return vk::Result::INCOMPLETE;
            }
            if !out.is_null() {
                out.add(n as usize).write(item)
            }
            n += 1;
        }
        count.write(n);
    }
    vk::Result::SUCCESS
}
pub(crate) unsafe fn extensions(count: *mut u32, out: *mut vk::ExtensionProperties) -> vk::Result {
    let available = supported();
    unsafe {
        enumerate(
            count,
            out,
            EXTENSIONS
                .iter()
                .filter(|e| available & e.0 != 0)
                .map(|e| properties(e.1, e.2)),
        )
    }
}
pub(crate) unsafe fn requested(n: u32, pp: *const *const c_char) -> Result<u16> {
    if n == 0 {
        return Ok(0);
    }
    if pp.is_null() || !pp.is_aligned() {
        return Err(INVALID);
    }
    let mut flags = 0;
    let available = supported();
    for i in 0..n {
        let name = unsafe { pp.add(i as usize).read() };
        if name.is_null() {
            return Err(INVALID);
        }
        let s = unsafe { CStr::from_ptr(name) };
        let bit = EXTENSIONS
            .iter()
            .find(|e| e.1 == s && available & e.0 != 0)
            .ok_or(vk::Result::ERROR_EXTENSION_NOT_PRESENT)?
            .0;
        flags |= bit;
    }
    if (flags & !PROPERTIES2 != 0 && !presents(flags))
        || (flags & DIRECT != 0 && flags & DISPLAY == 0)
        || (flags & ACQUIRE_DRM != 0 && flags & DIRECT == 0)
    {
        return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
    }
    Ok(flags)
}
unsafe fn enabled(instance: vk::Instance) -> u16 {
    let p = ptr::with_exposed_provenance::<crate::Instance>(instance.as_raw() as usize);
    unsafe { p.as_ref() }.map_or(0, |i| i.extensions)
}

pub(crate) struct Surface {
    pub synchronous: bool,
    pub mailbox: bool,
    pub instance: vk::Instance,
    pub platform: Mutex<Option<Arc<dyn Platform>>>,
    pub active: Mutex<Option<u64>>,
}
impl Surface {
    pub(crate) fn caps(&self, render: &Render) -> Result<Caps> {
        self.platform
            .lock()
            .unwrap()
            .as_ref()
            .ok_or(LOST)?
            .caps(render)
    }
}

// Instance functions are returned before a physical device is selected.
// The dynamic entry points re-check the calling instance on every call.
macro_rules! create {
    ($func:ident,$info:ident,$kind:ident,$bit:expr,$op:expr) => {
        unsafe extern "system" fn $func(
            instance: vk::Instance,
            info: *const vk::$info<'_>,
            alloc: *const vk::AllocationCallbacks<'_>,
            out: *mut vk::SurfaceKHR,
        ) -> vk::Result {
            if out.is_null() || !out.is_aligned() || info.is_null() || !info.is_aligned() {
                return INVALID;
            }
            unsafe {
                out.write(vk::SurfaceKHR::null());
                if enabled(instance) & $bit == 0 {
                    return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
                }
                let info = &*info;
                if info.s_type != vk::StructureType::$kind || !info.flags.is_empty() {
                    return INVALID;
                }
                let platform = match ($op)(instance, info) {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                swapchain::surface(instance, platform, alloc, out)
            }
        }
    };
}
create!(
    wl_surface,
    WaylandSurfaceCreateInfoKHR,
    WAYLAND_SURFACE_CREATE_INFO_KHR,
    WAYLAND,
    |_, i| wayland::create(i)
);
create!(
    xcb_surface,
    XcbSurfaceCreateInfoKHR,
    XCB_SURFACE_CREATE_INFO_KHR,
    XCB,
    |_, i| x11::xcb_create(i)
);
create!(
    xlib_surface,
    XlibSurfaceCreateInfoKHR,
    XLIB_SURFACE_CREATE_INFO_KHR,
    XLIB,
    |_, i| x11::xlib_create(i)
);
create!(
    display_surface,
    DisplaySurfaceCreateInfoKHR,
    DISPLAY_SURFACE_CREATE_INFO_KHR,
    DISPLAY,
    display::create
);
#[cfg(test)]
create!(
    headless,
    HeadlessSurfaceCreateInfoEXT,
    HEADLESS_SURFACE_CREATE_INFO_EXT,
    HEADLESS,
    |_, i| fixture::create(i)
);

pub(crate) unsafe fn lookup(
    instance: vk::Instance,
    name: &[u8],
    physical_only: bool,
) -> vk::PFN_vkVoidFunction {
    let mask = unsafe { enabled(instance) };
    if mask & SURFACE == 0 {
        return None;
    }
    if !physical_only {
        match name {
            b"vkCreateWaylandSurfaceKHR" if mask & WAYLAND != 0 => {
                return entry!(wl_surface, vk::PFN_vkCreateWaylandSurfaceKHR);
            }
            b"vkCreateXcbSurfaceKHR" if mask & XCB != 0 => {
                return entry!(xcb_surface, vk::PFN_vkCreateXcbSurfaceKHR);
            }
            b"vkCreateXlibSurfaceKHR" if mask & XLIB != 0 => {
                return entry!(xlib_surface, vk::PFN_vkCreateXlibSurfaceKHR);
            }
            b"vkCreateDisplayPlaneSurfaceKHR" if mask & DISPLAY != 0 => {
                return entry!(display_surface, vk::PFN_vkCreateDisplayPlaneSurfaceKHR);
            }
            b"vkDestroySurfaceKHR" => {
                return entry!(swapchain::destroy_surface, vk::PFN_vkDestroySurfaceKHR);
            }
            #[cfg(test)]
            b"vkCreateHeadlessSurfaceEXT" if mask & HEADLESS != 0 => {
                return entry!(headless, vk::PFN_vkCreateHeadlessSurfaceEXT);
            }
            _ => (),
        }
    }
    let requested = match name {
        b"vkAcquireDrmDisplayEXT" | b"vkGetDrmDisplayEXT" => ACQUIRE_DRM,
        b"vkReleaseDisplayEXT" => DIRECT,
        _ => DISPLAY,
    };
    queries::lookup(mask, name).or_else(|| {
        if mask & requested != 0 {
            display::lookup(name)
        } else {
            None
        }
    })
}
