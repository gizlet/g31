//! Linear swapchain images backed by core BOs. A queue ticket only proves
//! presentation was accepted. The platform independently releases ownership.
use super::*;
use crate::wsi::{self, Frame, Platform, STALE, Surface};
use std::{
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};
mod present;
#[cfg(test)]
mod tests;

impl Object for vk::SurfaceKHR {
    type Data = Arc<Surface>;
}
impl Object for vk::SwapchainKHR {
    type Data = Chain;
}
pub(crate) unsafe fn surface(
    instance: vk::Instance,
    platform: Arc<dyn Platform>,
    alloc: Alloc<'_>,
    out: *mut vk::SurfaceKHR,
) -> vk::Result {
    status(|| unsafe {
        let data = Surface {
            synchronous: platform.synchronous_present(),
            mailbox: platform.mailbox(),
            instance,
            platform: Mutex::new(Some(platform)),
            active: Mutex::new(None),
        };
        out.write(vk::SurfaceKHR::new_handle(
            Arc::new(data),
            Allocator::copy(alloc)?,
            vk::SystemAllocationScope::OBJECT,
        )?);
        Ok(())
    })
}
pub(crate) unsafe fn get_surface<'a>(
    s: vk::SurfaceKHR,
    render: &queue::Render,
) -> Result<&'a Arc<Surface>> {
    let data = unsafe { s.get()? };
    let physical = unsafe { crate::physical::for_instance(data.instance) }.ok_or(wsi::LOST)?;
    if !ptr::eq(physical.render.as_ref(), render) {
        return Err(wsi::LOST);
    }
    Ok(data)
}
pub(crate) unsafe extern "system" fn destroy_surface(
    instance: vk::Instance,
    s: vk::SurfaceKHR,
    _: Alloc<'_>,
) {
    if let Ok(data) = unsafe { s.get() }
        && data.instance == instance
    {
        // Return borrowed protocol objects on this caller's thread. Any
        // pending queue item can now only observe the detached surface.
        let platform = data.platform.lock().unwrap().take();
        drop(platform);
        unsafe { s.release() }
    }
}

fn key() -> Result<u64> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| OOM)
}

// All transitions are serialized by Shared::state. Submitted retains the
// binary wait's ticket until release, including over a FIFO pacing stall.
enum Ownership {
    Available,
    Application,
    Reserved,
    Submitted(Ticket),
    Display(Ticket),
}
struct Slot {
    frame: Frame,
    binding: Arc<image::Binding>,
    owner: Ownership,
}
impl Slot {
    fn mark(&self, acquired: bool) {
        if let Some(v) = &self.binding.acquired {
            v.store(acquired, Ordering::Release)
        }
    }
}
struct Cycle {
    slots: Vec<Slot>,
    next: usize,
    closed: bool,
    failure: Option<vk::Result>,
}
struct Shared {
    surface: Arc<Surface>,
    id: u64,
    state: Mutex<Cycle>,
}
pub(super) struct Chain {
    pub(super) device: vk::Device,
    shared: Arc<Shared>,
    images: Vec<vk::Image>,
}

impl Drop for Chain {
    fn drop(&mut self) {
        {
            let mut active = self.shared.surface.active.lock().unwrap();
            if *active == Some(self.shared.id) {
                *active = None
            }
        }
        // Never run application free callbacks under the presentation lock
        // or on the queue worker. The display retains its own buffer leases.
        let slots = {
            let mut state = self.shared.state.lock().unwrap();
            state.closed = true;
            std::mem::take(&mut state.slots)
        };
        {
            let platform = self.shared.surface.platform.lock().unwrap();
            for slot in &slots {
                slot.mark(false);
                if let Some(p) = &*platform {
                    p.retire(slot.frame.key)
                }
            }
        }
        for handle in self.images.drain(..) {
            // SAFETY: each private image handle is owned exactly once.
            unsafe { handle.release() }
        }
    }
}

fn validate(info: &vk::SwapchainCreateInfoKHR<'_>, caps: wsi::Caps) -> Result {
    if !info.flags.is_empty()
        || info.image_array_layers != 1
        || !(wsi::MIN_IMAGES..=wsi::MAX_IMAGES).contains(&info.min_image_count)
        || info.image_sharing_mode != vk::SharingMode::EXCLUSIVE
        || info.pre_transform != vk::SurfaceTransformFlagsKHR::IDENTITY
        || !matches!(
            info.present_mode,
            vk::PresentModeKHR::FIFO | vk::PresentModeKHR::MAILBOX
        )
        || info.composite_alpha.as_raw().count_ones() != 1
        || !caps.alpha.contains(info.composite_alpha)
        || info.image_color_space != vk::ColorSpaceKHR::SRGB_NONLINEAR
        || info.image_usage.is_empty()
        || !wsi::USAGE.contains(info.image_usage)
        || info.image_format != caps.format
    {
        return Err(UNSUPPORTED);
    }
    let size = [info.image_extent.width, info.image_extent.height];
    if size.iter().any(|n| !(1..=image::MAX_DIMENSION).contains(n))
        || caps.extent.is_some_and(|x| x != size)
    {
        return Err(STALE);
    }
    Ok(())
}

fn allocate(
    render: &Arc<queue::Render>,
    platform: &dyn Platform,
    frame: Frame,
    device: vk::Device,
    usage: vk::ImageUsageFlags,
    limit: u64,
    allocator: Allocator,
) -> Result<(vk::Image, Slot)> {
    let [width, height] = frame.size;
    let minimum = width
        .checked_mul(4)
        .and_then(|n| n.checked_next_multiple_of(64))
        .ok_or(OOM)?;
    let extent = u64::from(minimum) * u64::from(height);
    if extent > limit {
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    }
    let external = platform.allocate(frame)?;
    let (stride, bytes, bo) = if let Some(external) = &external {
        if external.stride < minimum
            || !external.stride.is_multiple_of(64)
            || external.bytes < u64::from(external.stride) * u64::from(height)
            || external.bytes > limit
        {
            return Err(UNSUPPORTED);
        }
        // SAFETY: the platform lends the scanout's dma-buf through import.
        let bo =
            unsafe { (render.api.import)(render.device, external.fd.as_raw_fd(), external.bytes) };
        (external.stride, external.bytes, bo)
    } else {
        (minimum, extent, unsafe {
            (render.api.create)(render.device, extent.try_into().map_err(|_| OOM)?)
        })
    };
    if bo.is_null() {
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    }
    let backing = memory::Allocation::presentation(device, render, bo, bytes);
    let (image, binding) = image::Image::presentation(device, usage, frame, stride, backing)?;
    if external.is_none() {
        let fd = unsafe { (render.api.export)(bo) };
        if fd < 0 {
            return Err(wsi::LOST);
        }
        // SAFETY: export returns a fresh file descriptor on success.
        platform.register(frame, unsafe { OwnedFd::from_raw_fd(fd) }, stride)?;
    }
    let handle = vk::Image::new_handle(image, allocator, vk::SystemAllocationScope::OBJECT)?;
    Ok((
        handle,
        Slot {
            frame,
            binding,
            owner: Ownership::Available,
        },
    ))
}

unsafe extern "system" fn make(
    device: vk::Device,
    info: *const vk::SwapchainCreateInfoKHR<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::SwapchainKHR,
) -> vk::Result {
    status(|| unsafe {
        if out.is_null() || !out.is_aligned() {
            return Err(INVALID);
        }
        out.write(vk::SwapchainKHR::null());
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::SWAPCHAIN_CREATE_INFO_KHR {
            return Err(INVALID);
        }
        let logical = device.get()?;
        if !logical.queue.swapchain {
            return Err(UNSUPPORTED);
        }
        logical.queue.check_live()?;
        let render = logical.queue.backend.render.as_ref().ok_or(LOST)?;
        let surface = get_surface(info.surface, render)?.clone();
        let id = key()?;
        let allocator = Allocator::copy(alloc)?;
        let mut chain = Chain {
            device,
            images: Vec::new(),
            shared: Arc::new(Shared {
                surface: surface.clone(),
                id,
                state: Mutex::new(Cycle {
                    slots: Vec::new(),
                    next: 0,
                    closed: false,
                    failure: None,
                }),
            }),
        };
        {
            let mut active = surface.active.lock().unwrap();
            if info.old_swapchain == vk::SwapchainKHR::null() {
                if active.is_some() {
                    return Err(vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR);
                }
            } else {
                let old = info.old_swapchain.get()?;
                if old.device != device
                    || !Arc::ptr_eq(&old.shared.surface, &surface)
                    || *active != Some(old.shared.id)
                {
                    return Err(STALE);
                }
            }
            // Replacement retires the old chain even if creation fails.
            // Images acquired before retirement may still be presented.
            *active = Some(id);
        }
        let caps = surface.caps(render)?;
        validate(info, caps)?;
        if info.present_mode == vk::PresentModeKHR::MAILBOX && !surface.mailbox {
            return Err(UNSUPPORTED);
        }
        if !info.p_next.is_null() {
            return Err(UNSUPPORTED);
        }
        let count = info.min_image_count as usize;
        chain.images.try_reserve_exact(count).map_err(|_| OOM)?;
        {
            let mut state = chain.shared.state.lock().unwrap();
            state.slots.try_reserve_exact(count).map_err(|_| OOM)?;
            let platform = surface
                .platform
                .lock()
                .unwrap()
                .as_ref()
                .cloned()
                .ok_or(wsi::LOST)?;
            for _ in 0..count {
                let frame = Frame {
                    mode: info.present_mode,
                    key: key()?,
                    size: [info.image_extent.width, info.image_extent.height],
                    format: info.image_format,
                    alpha: info.composite_alpha,
                };
                match allocate(
                    render,
                    platform.as_ref(),
                    frame,
                    device,
                    info.image_usage,
                    logical.max_buffer_size,
                    allocator,
                ) {
                    Ok((handle, slot)) => {
                        chain.images.push(handle);
                        state.slots.push(slot)
                    }
                    Err(e) => {
                        platform.retire(frame.key);
                        return Err(e);
                    }
                }
            }
        }
        out.write(vk::SwapchainKHR::new_handle(
            chain,
            allocator,
            vk::SystemAllocationScope::OBJECT,
        )?);
        Ok(())
    })
}
unsafe extern "system" fn images(
    d: vk::Device,
    s: vk::SwapchainKHR,
    n: *mut u32,
    out: *mut vk::Image,
) -> vk::Result {
    match unsafe { s.get() } {
        Ok(chain) if chain.device == d => unsafe {
            wsi::enumerate(n, out, chain.images.iter().copied())
        },
        _ => INVALID,
    }
}

pub(crate) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCreateSwapchainKHR" => entry!(make, vk::PFN_vkCreateSwapchainKHR),
        b"vkDestroySwapchainKHR" => {
            entry!(destroy::<vk::SwapchainKHR>, vk::PFN_vkDestroySwapchainKHR)
        }
        b"vkGetSwapchainImagesKHR" => entry!(images, vk::PFN_vkGetSwapchainImagesKHR),
        _ => present::lookup(name),
    }
}
