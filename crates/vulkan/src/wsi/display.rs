//! Direct display on the current full-screen primary plane. Discover only
//! connectors supplied through vkGetDrmDisplayEXT. The caller configures
//! its KMS mode and atomic client capability, and keeps the previous FB
//! alive until release. We never open a primary node or consume its events.
mod drm;
mod session;

use super::{Caps, External, Frame, Platform, Render, Result};
use crate::{
    entry,
    physical::{self, Physical},
};
use ash::vk::{self, Handle};
use drm::{Card, Output};
use session::Session;
use std::{
    ffi::CString,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

const INIT: vk::Result = vk::Result::ERROR_INITIALIZATION_FAILED;
const UNKNOWN: vk::Result = vk::Result::ERROR_UNKNOWN;
const OOM: vk::Result = vk::Result::ERROR_OUT_OF_HOST_MEMORY;
const IDENTITY: vk::SurfaceTransformFlagsKHR = vk::SurfaceTransformFlagsKHR::IDENTITY;
const OPAQUE: vk::DisplayPlaneAlphaFlagsKHR = vk::DisplayPlaneAlphaFlagsKHR::OPAQUE;

pub(super) fn available() -> bool {
    cfg!(all(target_os = "linux", target_pointer_width = "64"))
}

// Do not use connector IDs as Vulkan handles. They can be recycled on a
// hotplug, can match another card's ID, and outlive a surface's session.
fn serial() -> Result<u64> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .map_err(|_| OOM)
}
fn extent([width, height]: [u32; 2]) -> vk::Extent2D {
    vk::Extent2D { width, height }
}

struct Display {
    node: u64,
    output: Output,
    display: vk::DisplayKHR,
    mode: vk::DisplayModeKHR,
    name: CString,
    session: Option<Arc<Session>>,
}
impl Display {
    fn properties<'a>(&self) -> vk::DisplayPropertiesKHR<'a> {
        // The backing CString is stable through physical device destruction.
        vk::DisplayPropertiesKHR {
            display: self.display,
            display_name: self.name.as_ptr(),
            physical_dimensions: extent(self.output.dimensions),
            physical_resolution: extent(self.output.size),
            supported_transforms: IDENTITY,
            ..Default::default()
        }
    }
    fn mode_properties(&self) -> vk::DisplayModePropertiesKHR {
        vk::DisplayModePropertiesKHR {
            display_mode: self.mode,
            parameters: vk::DisplayModeParametersKHR {
                visible_region: extent(self.output.size),
                refresh_rate: self.output.millihz,
            },
        }
    }
    fn caps(&self) -> vk::DisplayPlaneCapabilitiesKHR {
        let size = extent(self.output.size);
        vk::DisplayPlaneCapabilitiesKHR {
            supported_alpha: OPAQUE,
            min_src_extent: size,
            max_src_extent: size,
            min_dst_extent: size,
            max_dst_extent: size,
            ..Default::default()
        }
    }
    fn check_surface(&self, info: &vk::DisplaySurfaceCreateInfoKHR<'_>) -> Result {
        if self.display == vk::DisplayKHR::null()
            || self.mode != info.display_mode
            || info.s_type != vk::StructureType::DISPLAY_SURFACE_CREATE_INFO_KHR
            || !info.p_next.is_null()
            || !info.flags.is_empty()
            || info.plane_stack_index != 0
            || info.transform != IDENTITY
            || info.alpha_mode != OPAQUE
            || info.image_extent != extent(self.output.size)
        {
            return Err(INIT);
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct Displays(Mutex<Vec<Display>>);

impl Displays {
    fn remember(
        &self,
        node: u64,
        connector: u32,
        output: Option<Output>,
    ) -> Result<vk::DisplayKHR> {
        let mut entries = self.0.lock().map_err(|_| INIT)?;
        if let Some(old) = entries
            .iter_mut()
            .find(|d| d.node == node && d.output.connector == connector)
        {
            if old.display != vk::DisplayKHR::null() && Some(old.output) == output {
                return Ok(old.display);
            }
            // A second, less privileged file may see fewer resources.
            // A query on it must never revoke another live acquisition.
            if old.session.as_ref().is_some_and(|s| s.live()) {
                return Ok(vk::DisplayKHR::null());
            }
            if let Some(s) = old.session.take() {
                s.invalidate();
            }
            old.display = vk::DisplayKHR::null();
            old.mode = vk::DisplayModeKHR::null();
            if let Some(output) = output {
                old.output = output;
                old.mode = vk::DisplayModeKHR::from_raw(serial()?);
                old.display = vk::DisplayKHR::from_raw(serial()?);
            }
            return Ok(old.display);
        }
        let Some(output) = output else {
            return Ok(vk::DisplayKHR::null());
        };
        if entries.len() >= 4096 {
            return Err(OOM);
        }
        entries.try_reserve(1).map_err(|_| OOM)?;
        let display = vk::DisplayKHR::from_raw(serial()?);
        let mode = vk::DisplayModeKHR::from_raw(serial()?);
        let name = CString::new(format!("DRM {node} connector {connector}")).map_err(|_| INIT)?;
        entries.push(Display {
            node,
            output,
            display,
            mode,
            name,
            session: None,
        });
        Ok(display)
    }
}
impl Drop for Displays {
    fn drop(&mut self) {
        for d in self.0.get_mut().unwrap_or_else(|e| e.into_inner()) {
            if let Some(s) = d.session.take() {
                let _ = s.release();
            }
        }
    }
}

fn result(f: impl FnOnce() -> Result) -> vk::Result {
    f().map_or_else(|e| e, |_| vk::Result::SUCCESS)
}
unsafe fn device<'a>(p: vk::PhysicalDevice) -> Result<&'a Physical> {
    // SAFETY: the loader passes a live physical device to each PFN.
    unsafe { physical::get(p) }.ok_or(UNKNOWN)
}

unsafe extern "system" fn get_drm(
    p: vk::PhysicalDevice,
    fd: i32,
    connector: u32,
    out: *mut vk::DisplayKHR,
) -> vk::Result {
    result(|| {
        if out.is_null() || !out.is_aligned() {
            return Err(UNKNOWN);
        }
        // SAFETY: one writable output and a live loader dispatch object.
        unsafe { out.write(vk::DisplayKHR::null()) };
        let p = unsafe { device(p) }?;
        let card = Card::duplicate(fd).map_err(|_| UNKNOWN)?;
        let output = card.observe(connector).map_err(|_| UNKNOWN)?.map(|v| v.0);
        if output.is_some() {
            card.can_share(&p.render).map_err(|_| UNKNOWN)?;
        }
        let handle = p.displays.remember(card.node, connector, output)?;
        unsafe { out.write(handle) };
        Ok(())
    })
}

unsafe extern "system" fn acquire(
    p: vk::PhysicalDevice,
    fd: i32,
    id: vk::DisplayKHR,
) -> vk::Result {
    result(|| {
        let p = unsafe { device(p) }?;
        let card = Card::duplicate(fd).map_err(|_| UNKNOWN)?;
        let mut entries = p.displays.0.lock().map_err(|_| INIT)?;
        let d = entries
            .iter_mut()
            .find(|d| d.display == id && id != vk::DisplayKHR::null() && d.node == card.node)
            .ok_or(UNKNOWN)?;
        if d.session.as_ref().is_some_and(|s| s.live()) {
            return Err(INIT);
        }
        let (route, fb) = card.acquire(d.output).map_err(|_| INIT)?;
        card.can_share(&p.render).map_err(|_| INIT)?;
        d.session = Some(Session::acquire(card, p.render.clone(), route, fb).map_err(|_| INIT)?);
        Ok(())
    })
}

unsafe extern "system" fn release(p: vk::PhysicalDevice, id: vk::DisplayKHR) -> vk::Result {
    result(|| {
        let p = unsafe { device(p) }?;
        let lease = p
            .displays
            .0
            .lock()
            .map_err(|_| UNKNOWN)?
            .iter_mut()
            .find(|d| d.display == id && id != vk::DisplayKHR::null())
            .and_then(|d| d.session.take())
            .ok_or(UNKNOWN)?;
        // Detach exactly once. A restoration error cannot resurrect the
        // acquisition or authorize a retry of an ambiguous commit.
        lease.release()
    })
}

unsafe fn enumerate<T: Copy>(
    count: *mut u32,
    out: *mut T,
    items: impl Iterator<Item = T>,
) -> Result {
    // SAFETY: Vulkan supplies capacity writable entries and one count word.
    match unsafe { super::enumerate(count, out, items) } {
        vk::Result::SUCCESS => Ok(()),
        error => Err(error),
    }
}
unsafe extern "system" fn displays(
    p: vk::PhysicalDevice,
    count: *mut u32,
    out: *mut vk::DisplayPropertiesKHR<'_>,
) -> vk::Result {
    result(|| unsafe {
        let d = device(p)?.displays.0.lock().map_err(|_| INIT)?;
        enumerate(
            count,
            out,
            d.iter()
                .filter(|e| e.display != vk::DisplayKHR::null())
                .map(Display::properties),
        )
    })
}
unsafe extern "system" fn planes(
    p: vk::PhysicalDevice,
    count: *mut u32,
    out: *mut vk::DisplayPlanePropertiesKHR,
) -> vk::Result {
    result(|| unsafe {
        let d = device(p)?.displays.0.lock().map_err(|_| INIT)?;
        enumerate(
            count,
            out,
            d.iter().map(|e| vk::DisplayPlanePropertiesKHR {
                current_display: e.display,
                current_stack_index: 0,
            }),
        )
    })
}
unsafe extern "system" fn supported(
    p: vk::PhysicalDevice,
    index: u32,
    count: *mut u32,
    out: *mut vk::DisplayKHR,
) -> vk::Result {
    result(|| unsafe {
        let d = device(p)?.displays.0.lock().map_err(|_| INIT)?;
        let handle = d.get(index as usize).ok_or(INIT)?.display;
        enumerate(
            count,
            out,
            std::iter::once(handle).filter(|&h| h != vk::DisplayKHR::null()),
        )
    })
}
unsafe extern "system" fn modes(
    p: vk::PhysicalDevice,
    id: vk::DisplayKHR,
    count: *mut u32,
    out: *mut vk::DisplayModePropertiesKHR,
) -> vk::Result {
    result(|| unsafe {
        let d = device(p)?.displays.0.lock().map_err(|_| INIT)?;
        let entry = d
            .iter()
            .find(|e| e.display == id && id != vk::DisplayKHR::null())
            .ok_or(INIT)?;
        enumerate(count, out, std::iter::once(entry.mode_properties()))
    })
}
unsafe extern "system" fn create_mode(
    p: vk::PhysicalDevice,
    id: vk::DisplayKHR,
    info: *const vk::DisplayModeCreateInfoKHR<'_>,
    _: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::DisplayModeKHR,
) -> vk::Result {
    result(|| unsafe {
        if out.is_null() || !out.is_aligned() || !info.is_aligned() {
            return Err(INIT);
        }
        out.write(vk::DisplayModeKHR::null());
        let info = info.as_ref().ok_or(INIT)?;
        let d = device(p)?.displays.0.lock().map_err(|_| INIT)?;
        let entry = d
            .iter()
            .find(|e| e.display == id && id != vk::DisplayKHR::null())
            .ok_or(INIT)?;
        if info.s_type != vk::StructureType::DISPLAY_MODE_CREATE_INFO_KHR
            || !info.flags.is_empty()
            || !info.p_next.is_null()
            || info.parameters.visible_region != extent(entry.output.size)
            || info.parameters.refresh_rate != entry.output.millihz
        {
            return Err(INIT);
        }
        out.write(entry.mode);
        Ok(())
    })
}
unsafe extern "system" fn caps(
    p: vk::PhysicalDevice,
    mode: vk::DisplayModeKHR,
    index: u32,
    out: *mut vk::DisplayPlaneCapabilitiesKHR,
) -> vk::Result {
    result(|| unsafe {
        if out.is_null() || !out.is_aligned() {
            return Err(INIT);
        }
        let d = device(p)?.displays.0.lock().map_err(|_| INIT)?;
        let plane = d
            .get(index as usize)
            .filter(|e| e.mode == mode && mode != vk::DisplayModeKHR::null())
            .ok_or(INIT)?;
        out.write(plane.caps());
        Ok(())
    })
}

pub(super) unsafe fn create(
    instance: vk::Instance,
    info: &vk::DisplaySurfaceCreateInfoKHR<'_>,
) -> Result<Arc<dyn Platform>> {
    let p = unsafe { physical::for_instance(instance) }.ok_or(INIT)?;
    let entries = p.displays.0.lock().map_err(|_| INIT)?;
    let d = entries.get(info.plane_index as usize).ok_or(INIT)?;
    d.check_surface(info)?;
    d.session.as_ref().ok_or(INIT)?.surface()
}

pub(super) fn lookup(command: &[u8]) -> vk::PFN_vkVoidFunction {
    match command {
        b"vkGetDrmDisplayEXT" => entry!(get_drm, vk::PFN_vkGetDrmDisplayEXT),
        b"vkAcquireDrmDisplayEXT" => entry!(acquire, vk::PFN_vkAcquireDrmDisplayEXT),
        b"vkReleaseDisplayEXT" => entry!(release, vk::PFN_vkReleaseDisplayEXT),
        b"vkGetPhysicalDeviceDisplayPropertiesKHR" => {
            entry!(displays, vk::PFN_vkGetPhysicalDeviceDisplayPropertiesKHR)
        }
        b"vkGetPhysicalDeviceDisplayPlanePropertiesKHR" => {
            entry!(planes, vk::PFN_vkGetPhysicalDeviceDisplayPlanePropertiesKHR)
        }
        b"vkGetDisplayPlaneSupportedDisplaysKHR" => {
            entry!(supported, vk::PFN_vkGetDisplayPlaneSupportedDisplaysKHR)
        }
        b"vkGetDisplayModePropertiesKHR" => entry!(modes, vk::PFN_vkGetDisplayModePropertiesKHR),
        b"vkCreateDisplayModeKHR" => entry!(create_mode, vk::PFN_vkCreateDisplayModeKHR),
        b"vkGetDisplayPlaneCapabilitiesKHR" => {
            entry!(caps, vk::PFN_vkGetDisplayPlaneCapabilitiesKHR)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;
    #[test]
    fn physical_display_pfn_group_includes_no_instance_surface_creator() {
        for name in [
            "vkGetDrmDisplayEXT",
            "vkAcquireDrmDisplayEXT",
            "vkReleaseDisplayEXT",
            "vkGetPhysicalDeviceDisplayPropertiesKHR",
            "vkGetPhysicalDeviceDisplayPlanePropertiesKHR",
            "vkGetDisplayPlaneSupportedDisplaysKHR",
            "vkGetDisplayModePropertiesKHR",
            "vkCreateDisplayModeKHR",
            "vkGetDisplayPlaneCapabilitiesKHR",
        ] {
            assert!(lookup(name.as_bytes()).is_some(), "{name}");
        }
        assert!(lookup(b"vkCreateDisplayPlaneSurfaceKHR").is_none());
        assert!(lookup(b"vkGetDisplayModeProperties2KHR").is_none());
    }

    #[test]
    fn reconnect_invalidates_handles_and_preserves_index_and_name_lifetime() {
        let entries = Displays::default();
        let output = drm::fixture(47);
        let first = entries.remember(77, 47, Some(output)).unwrap();
        assert_eq!(entries.remember(77, 47, Some(output)).unwrap(), first);
        let mode = entries.0.lock().unwrap()[0].mode;
        let label = entries.0.lock().unwrap()[0].properties().display_name;
        assert_ne!(entries.remember(88, 47, Some(output)).unwrap(), first);
        assert_eq!(
            entries.remember(77, 47, None).unwrap(),
            vk::DisplayKHR::null()
        );
        assert_eq!(
            entries.0.lock().unwrap()[0].mode,
            vk::DisplayModeKHR::null()
        );
        let second = entries.remember(77, 47, Some(output)).unwrap();
        assert_ne!(second, first);
        let list = entries.0.lock().unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].display, second);
        assert_ne!(list[0].mode, mode);
        assert_eq!(list[0].properties().display_name, label);
        assert_eq!(list[0].mode_properties().parameters.refresh_rate, 60000);
    }
    #[test]
    fn exact_mode_extent_and_fixed_primary_plane() {
        let entries = Displays::default();
        entries.remember(9, 47, Some(drm::fixture(47))).unwrap();
        let list = entries.0.lock().unwrap();
        let d = &list[0];
        let info = vk::DisplaySurfaceCreateInfoKHR::default()
            .display_mode(d.mode)
            .transform(IDENTITY)
            .alpha_mode(OPAQUE)
            .image_extent(extent([640, 480]));
        assert!(d.check_surface(&info).is_ok());
        for bad in [
            info.image_extent(extent([641, 480])),
            info.plane_stack_index(1),
            info.display_mode(vk::DisplayModeKHR::null()),
            info.transform(vk::SurfaceTransformFlagsKHR::ROTATE_90),
            info.alpha_mode(vk::DisplayPlaneAlphaFlagsKHR::GLOBAL),
        ] {
            assert!(d.check_surface(&bad).is_err());
        }
        let cap = d.caps();
        assert!(
            cap.min_src_extent == cap.max_dst_extent && cap.min_dst_extent == cap.max_src_extent
        );
        assert!(cap.supported_alpha == OPAQUE);
        assert_eq!(cap.max_dst_extent.width, 640);
    }
    #[test]
    fn enumeration_caps_capacity_and_never_writes_past_it() {
        let mut n = 0;
        let mut ids = [0xfeedu32; 2];
        // SAFETY: count and both output words belong to this test.
        unsafe {
            enumerate(&mut n, ptr::null_mut(), [3, 4].into_iter()).unwrap();
            assert_eq!(n, 2);
            n = 1;
            assert_eq!(
                enumerate(&mut n, ids.as_mut_ptr(), [3, 4].into_iter()),
                Err(vk::Result::INCOMPLETE)
            );
            assert_eq!((ids, n), ([3, 0xfeed], 1));
            assert_eq!(
                enumerate(ptr::null_mut(), ids.as_mut_ptr(), [3, 4].into_iter()),
                Err(INIT)
            );
            let mut out = vk::DisplayKHR::from_raw(89);
            assert_eq!(
                get_drm(vk::PhysicalDevice::null(), -1, 1, &mut out),
                UNKNOWN
            );
            assert_eq!(out, vk::DisplayKHR::null());
        }
    }
}
