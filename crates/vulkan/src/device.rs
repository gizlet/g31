//! Small compute-only diagnostic device. All public entry points are reached
//! through the loader's PFN tables. The queue never retains caller pointers.

use crate::{LOADER_MAGIC, entry, queue};
use ash::vk::{self, Handle};
use g31_execution::{Error, Ticket};
use std::{
    ffi::{CStr, c_char, c_void},
    ptr,
    sync::{Arc, Mutex},
};

mod binding;
mod command;
mod memory;
mod pipeline;
pub(crate) use pipeline::{Invocation, Recorded};
mod sync;
#[cfg(test)]
mod tests;

type Result<T = ()> = std::result::Result<T, vk::Result>;
const INVALID: vk::Result = vk::Result::ERROR_INITIALIZATION_FAILED;
const UNSUPPORTED: vk::Result = vk::Result::ERROR_FEATURE_NOT_PRESENT;
const OOM: vk::Result = vk::Result::ERROR_OUT_OF_HOST_MEMORY;
const LOST: vk::Result = vk::Result::ERROR_DEVICE_LOST;
type Alloc<'a> = *const vk::AllocationCallbacks<'a>;

fn status(f: impl FnOnce() -> Result) -> vk::Result {
    f().map_or_else(|e| e, |()| vk::Result::SUCCESS)
}
fn error(e: Error) -> vk::Result {
    match e {
        Error::BudgetExceeded | Error::OutOfMemory => OOM,
        Error::Timeout => vk::Result::TIMEOUT,
        Error::FenceFailed(_) | Error::FenceUnknown | Error::DeviceLost | Error::Cancelled => LOST,
        _ => INVALID,
    }
}

/// The Vulkan caller provides an aligned, live array of the specified count.
/// Zero count explicitly permits a null pointer.
unsafe fn items<'a, T>(ptr: *const T, n: u32) -> Result<&'a [T]> {
    if n == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() || !ptr.is_aligned() || (n as usize) > isize::MAX as usize / size_of::<T>() {
        return Err(INVALID);
    }
    Ok(unsafe { std::slice::from_raw_parts(ptr, n as usize) })
}

#[derive(Clone, Copy, Default)]
struct Allocator {
    user: *mut c_void,
    allocate: vk::PFN_vkAllocationFunction,
    free: vk::PFN_vkFreeFunction,
}

impl Allocator {
    unsafe fn copy(input: Alloc<'_>) -> Result<Self> {
        let Some(a) = (unsafe { input.as_ref() }) else {
            return Ok(Self::default());
        };
        if a.pfn_allocation.is_none()
            || a.pfn_reallocation.is_none()
            || a.pfn_free.is_none()
            || a.pfn_internal_allocation.is_some() != a.pfn_internal_free.is_some()
        {
            return Err(INVALID);
        }
        Ok(Self {
            user: a.p_user_data,
            allocate: a.pfn_allocation,
            free: a.pfn_free,
        })
    }
}

// The first word is for the loader, which overwrites the magic on every
// dispatchable object. Non-dispatchable handles share the same ownership model.
#[repr(C)]
struct Slot<T> {
    dispatch: usize,
    allocator: Allocator,
    value: T,
}

trait Object: Handle + Copy {
    type Data;
    fn new_handle(
        value: Self::Data,
        allocator: Allocator,
        scope: vk::SystemAllocationScope,
    ) -> Result<Self> {
        let slot = Slot {
            dispatch: LOADER_MAGIC,
            allocator,
            value,
        };
        let object = if let Some(allocate) = allocator.allocate {
            let ptr = unsafe {
                allocate(
                    allocator.user,
                    size_of::<Slot<Self::Data>>(),
                    align_of::<Slot<Self::Data>>(),
                    scope,
                )
            }
            .cast::<Slot<Self::Data>>();
            if ptr.is_null() {
                return Err(OOM);
            }
            if !ptr.is_aligned() {
                if let Some(free) = allocator.free {
                    unsafe { free(allocator.user, ptr.cast()) };
                }
                return Err(OOM);
            }
            unsafe { ptr.write(slot) };
            ptr
        } else {
            g31_abi::allocate(slot)
        };
        if object.is_null() {
            return Err(OOM);
        }
        Ok(Self::from_raw(object.expose_provenance() as u64))
    }

    /// Handle type and lifetime follow the entry point's Vulkan valid usage.
    unsafe fn get<'a>(self) -> Result<&'a Self::Data> {
        let ptr = ptr::with_exposed_provenance::<Slot<Self::Data>>(self.as_raw() as usize);
        if ptr.is_null() {
            return Err(INVALID);
        }
        Ok(unsafe { &(*ptr).value })
    }

    /// Destroy exactly once with the compatible callbacks saved at creation.
    unsafe fn release(self) {
        let ptr = ptr::with_exposed_provenance_mut::<Slot<Self::Data>>(self.as_raw() as usize);
        if ptr.is_null() {
            return;
        }
        unsafe {
            let allocator = (*ptr).allocator;
            if let Some(free) = allocator.free {
                ptr::drop_in_place(ptr);
                free(allocator.user, ptr.cast());
            } else {
                g31_abi::release(ptr);
            }
        }
    }
}

unsafe fn create<H: Object>(out: *mut H, alloc: Alloc<'_>, value: H::Data) -> Result {
    if out.is_null() {
        return Err(INVALID);
    }
    unsafe { out.write(H::from_raw(0)) };
    let a = unsafe { Allocator::copy(alloc)? };
    let object = H::new_handle(value, a, vk::SystemAllocationScope::OBJECT)?;
    unsafe { out.write(object) };
    Ok(())
}

unsafe extern "system" fn destroy<H: Object>(_: vk::Device, h: H, _: Alloc<'_>) {
    unsafe { h.release() }
}

struct Logical {
    compute: &'static g31_abi::Compute,
    queue: Queue,
    update_after_bind: bool,
    timeline: bool,
}
impl Object for vk::Device {
    type Data = Logical;
}

#[repr(C)]
struct Queue {
    magic: std::cell::UnsafeCell<usize>,
    backend: queue::Queue,
    tail: Mutex<Option<Ticket>>,
    health: g31_execution::Point,
}
impl Queue {
    unsafe fn get<'a>(raw: vk::Queue) -> Result<&'a Queue> {
        let ptr = ptr::with_exposed_provenance::<Queue>(raw.as_raw() as usize);
        unsafe { ptr.as_ref() }.ok_or(INVALID)
    }

    // A permanently satisfied point samples the same stop state and lock
    // as timeline waits, without reserving work. A fence may have no ticket
    // at all if admission failed after a prefix of a multi-submit.
    fn check_live(&self) -> Result {
        self.backend
            .sync()
            .wait(
                std::slice::from_ref(&self.health),
                g31_execution::WaitMode::All,
                std::time::Duration::ZERO,
            )
            .map_err(|_| LOST)
    }

    fn idle(&self) -> Result {
        self.check_live()?;
        let tail = self.tail.lock().unwrap().clone();
        if let Some(ticket) = tail {
            ticket.wait(std::time::Duration::MAX).map_err(error)?;
        }
        Ok(())
    }
}

impl Logical {
    fn new(
        backend: queue::Queue,
        compute: &'static g31_abi::Compute,
        update_after_bind: bool,
        timeline: bool,
    ) -> Self {
        Self {
            compute,
            queue: Queue {
                magic: std::cell::UnsafeCell::new(LOADER_MAGIC),
                health: backend.sync().timeline(0).at(0),
                backend,
                tail: Mutex::new(None),
            },
            update_after_bind,
            timeline,
        }
    }
}

/// Visit input structures without retaining links. Ignore loader-private
/// structures and bound traversal of malformed circular lists.
unsafe fn chain(
    mut link: *const c_void,
    mut visit: impl FnMut(vk::StructureType, *const c_void) -> Result,
) -> Result {
    for _ in 0..256 {
        if link.is_null() {
            return Ok(());
        }
        let head = unsafe { &*link.cast::<vk::BaseInStructure<'_>>() };
        visit(head.s_type, link)?;
        link = head.p_next.cast();
    }
    Err(INVALID)
}

pub(super) unsafe extern "system" fn open(
    physical: vk::PhysicalDevice,
    info: *const vk::DeviceCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Device,
) -> vk::Result {
    status(|| unsafe {
        if out.is_null() {
            return Err(INVALID);
        }
        out.write(vk::Device::null());
        let physical = super::physical::get(physical).ok_or(INVALID)?;
        let info = info.as_ref().ok_or(INVALID)?;
        if info.enabled_extension_count != 0 {
            return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
        }
        if info.queue_create_info_count != 1 || !info.flags.is_empty() {
            return Err(UNSUPPORTED);
        }
        let q = info.p_queue_create_infos.as_ref().ok_or(INVALID)?;
        if q.queue_count != 1 || q.queue_family_index != 0 || !q.flags.is_empty() {
            return Err(UNSUPPORTED);
        }
        let mut timeline = false;
        let mut update = false;
        let mut features = info.p_enabled_features;
        chain(info.p_next, |kind, ptr| {
            match kind {
                vk::StructureType::PHYSICAL_DEVICE_FEATURES_2 => {
                    features = &(*ptr.cast::<vk::PhysicalDeviceFeatures2<'_>>()).features
                }
                vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES => {
                    timeline = (*ptr.cast::<vk::PhysicalDeviceTimelineSemaphoreFeatures<'_>>())
                        .timeline_semaphore
                        != 0
                }
                vk::StructureType::PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES => {
                    let flags = &*ptr.cast::<vk::PhysicalDeviceDescriptorIndexingFeatures<'_>>();
                    update = flags.descriptor_binding_storage_buffer_update_after_bind != 0;
                    let fields = std::slice::from_raw_parts(
                        ptr::addr_of!(flags.shader_input_attachment_array_dynamic_indexing),
                        20,
                    );
                    if fields.iter().any(|x| {
                        *x != 0
                            && !ptr::eq(
                                x,
                                &flags.descriptor_binding_storage_buffer_update_after_bind,
                            )
                    }) {
                        return Err(UNSUPPORTED);
                    }
                }
                _ => (),
            }
            Ok(())
        })?;
        if let Some(features) = features.as_ref() {
            // VkPhysicalDeviceFeatures is a contiguous array of VkBool32.
            let flags = std::slice::from_raw_parts(
                ptr::from_ref(features).cast::<u32>(),
                size_of::<vk::PhysicalDeviceFeatures>() / 4,
            );
            if flags.iter().any(|&x| x != 0) {
                return Err(UNSUPPORTED);
            }
        }
        let queue = queue::Queue::from_render(physical.render.clone(), 64).map_err(error)?;
        let logical = Logical::new(queue, physical.render.compute(), update, timeline);
        out.write(vk::Device::new_handle(
            logical,
            Allocator::copy(alloc)?,
            vk::SystemAllocationScope::DEVICE,
        )?);
        Ok(())
    })
}

unsafe extern "system" fn close(device: vk::Device, _: Alloc<'_>) {
    unsafe { device.release() };
}

unsafe extern "system" fn get_queue(
    device: vk::Device,
    family: u32,
    index: u32,
    out: *mut vk::Queue,
) {
    if out.is_null() {
        return;
    }
    let queue = unsafe { device.get() }
        .ok()
        .filter(|_| family == 0 && index == 0)
        .map_or(vk::Queue::null(), |d| {
            vk::Queue::from_raw(ptr::from_ref(&d.queue).expose_provenance() as u64)
        });
    unsafe { out.write(queue) };
}

unsafe extern "system" fn idle(device: vk::Device) -> vk::Result {
    status(|| unsafe { device.get()?.queue.idle() })
}
unsafe extern "system" fn queue_idle(queue: vk::Queue) -> vk::Result {
    status(|| unsafe { Queue::get(queue)?.idle() })
}

pub(super) unsafe extern "system" fn proc_addr(
    device: vk::Device,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if device == vk::Device::null() || name.is_null() {
        return None;
    }
    lookup(unsafe { CStr::from_ptr(name) }.to_bytes())
}

pub(super) fn lookup(command: &[u8]) -> vk::PFN_vkVoidFunction {
    match command {
        b"vkDestroyDevice" => entry!(close, vk::PFN_vkDestroyDevice),
        b"vkGetDeviceQueue" => entry!(get_queue, vk::PFN_vkGetDeviceQueue),
        b"vkDeviceWaitIdle" => entry!(idle, vk::PFN_vkDeviceWaitIdle),
        b"vkQueueWaitIdle" => entry!(queue_idle, vk::PFN_vkQueueWaitIdle),
        b"vkGetDeviceProcAddr" => entry!(proc_addr, vk::PFN_vkGetDeviceProcAddr),
        _ => memory::lookup(command)
            .or_else(|| binding::lookup(command))
            .or_else(|| pipeline::lookup(command))
            .or_else(|| command::lookup(command))
            .or_else(|| sync::lookup(command)),
    }
}
#[cfg(all(test, target_os = "linux"))]
pub(crate) use tests::loader::fixture;
