//! Diagnostic compute and graphics device. Public entry points are reached
//! through the loader's PFN tables. The queue never retains caller pointers.

use crate::{LOADER_MAGIC, entry, queue};
use ash::vk::{self, Handle};
use g31_execution::{Error, Ticket};
use std::{
    ffi::{CStr, c_char, c_void},
    ptr,
    sync::{Arc, Mutex},
};

pub(crate) mod address;
mod arithmetic;
mod ballot;
pub(crate) mod binding;
pub(super) mod cache;
mod command;
pub(super) mod features;
pub(crate) mod graphics;
pub(crate) mod image;
mod image_ops;
mod maintenance;
mod memory;
mod pipeline;
mod private;
pub(crate) mod rendering;
mod sampling;
pub(crate) use pipeline::{Invocation, Recorded, general};
pub(super) mod subgroup;
pub(crate) mod swapchain;
mod sync;
mod template;
pub(crate) mod texels;
pub(crate) use sync::{event, query};
#[cfg(test)]
mod tests;
pub(crate) mod transfer;

type Result<T = ()> = std::result::Result<T, vk::Result>;
const INVALID: vk::Result = vk::Result::ERROR_INITIALIZATION_FAILED;
const UNSUPPORTED: vk::Result = vk::Result::ERROR_FEATURE_NOT_PRESENT;
const OOM: vk::Result = vk::Result::ERROR_OUT_OF_HOST_MEMORY;
const LOST: vk::Result = vk::Result::ERROR_DEVICE_LOST;
/// Submissions that wait to be encoded. A program may hand over many small ones
/// at once, and to it, having no place left looks like running out of memory.
const MAX_PENDING: usize = 4096;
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
    private: private::State,
    value: T,
}

trait Object: Handle + Copy + private::Register {
    type Data;
    fn new_handle(
        value: Self::Data,
        allocator: Allocator,
        scope: vk::SystemAllocationScope,
    ) -> Result<Self> {
        let slot = Slot {
            dispatch: LOADER_MAGIC,
            allocator,
            private: private::State::default(),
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
        let raw = object.expose_provenance() as u64;
        let handle = Self::from_raw(raw);
        // SAFETY: the freshly initialized slot has its final address, but
        // has not yet been returned to the caller or the loader.
        unsafe {
            match Self::register(&(*object).value, raw) {
                Ok(state) => (*object).private = state,
                Err(err) => {
                    handle.release();
                    return Err(err);
                }
            }
        }
        Ok(handle)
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
            (*ptr).private.retire(Self::TYPE, self.as_raw());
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
    robust: bool,
    compute: &'static g31_abi::Compute,
    private: private::State,
    addresses: Option<Arc<address::Space>>,
    arithmetic: arithmetic::Enabled,
    ballot_mask: u32,
    size_control: bool,
    full_subgroups: bool,
    memory_model: Option<&'static g31_abi::ComputeVisibility>,
    device_scope: bool,
    inline: bool,
    inline_update: bool,
    uniform_update: bool,
    uniform_ops: Option<&'static g31_abi::ComputeUniforms>,
    cache_control: bool,
    maintenance4: bool,
    gpu_id: u32,
    programs: cache::Programs,
    pub(super) vk_fast_cache: cache::VkFastCache,
    revision: u32,
    max_buffer_size: u64,
    queue: Queue,
    update_after_bind: bool,
    sampled_update: bool,
    sampled: bool,
    pub(super) vk_fast: bool,
    /// General compute shaders, if the core has them.
    pub(super) kernels: Option<&'static g31_abi::GraphicsVkKernels>,
    pub(super) input_attachments: bool,
    etc2: bool,
    astc: bool,
    dual_src_blend: bool,
    timeline: bool,
    synchronization2: bool,
    dynamic_rendering: bool,
    imageless: bool,
    draw_parameters: bool,
    draw_indirect_count: bool,
    multi_draw_indirect: bool,
    draw_indirect_first_instance: bool,
    zero_workgroup: bool,
    host_query_reset: bool,
    get_memory_requirements2: bool,
    timestamp_bits: u32,
}
impl Logical {
    fn vector_ops(&self) -> Option<&'static g31_abi::ComputeVector> {
        let render = self.queue.backend.render.as_ref()?;
        // SAFETY: the core table is immutable and process-lifetime.
        unsafe { render.api.compute_vector() }
    }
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
    synchronization2: bool,
    swapchain: bool,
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
    fn msaa_support(&self) -> bool {
        self.vk_fast
            && self
                .queue
                .backend
                .render
                .as_deref()
                .is_some_and(graphics::msaa_support)
    }

    fn d16_support(&self) -> bool {
        self.vk_fast
            && self
                .queue
                .backend
                .render
                .as_deref()
                .is_some_and(graphics::d16_support)
    }

    fn volume_support(&self) -> bool {
        self.vk_fast
            && self
                .queue
                .backend
                .render
                .as_deref()
                .is_some_and(graphics::volume_support)
    }
    fn new(
        backend: queue::Queue,
        compute: &'static g31_abi::Compute,
        update_after_bind: bool,
        timeline: bool,
    ) -> Self {
        let sampled = backend
            .render
            .as_ref()
            .is_some_and(|r| graphics::table(r).is_some());
        let vk_fast = backend.vk_session.is_some();
        // Query the optional tail only through the root ABI, including for
        // test renderers which may provide a different compiler table.
        let uniform_ops = backend
            .render
            .as_ref()
            .and_then(|r| unsafe { r.api.compute_uniforms() });
        #[cfg(test)]
        let uniform_ops = if backend.render.is_none() {
            unsafe {
                g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::COMPUTE_UNIFORMS)
                    .and_then(|api| api.compute_uniforms())
                    .filter(|ops| ptr::eq(&ops.base, compute))
            }
        } else {
            uniform_ops
        };
        Self {
            robust: false,
            sampled,
            vk_fast,
            kernels: backend
                .render
                .as_ref()
                .filter(|_| vk_fast)
                .and_then(|r| graphics::kernels(r)),
            input_attachments: vk_fast
                && backend
                    .render
                    .as_ref()
                    .is_some_and(|r| graphics::input_attachments(r)),
            private: private::State::default(),
            addresses: None,
            arithmetic: arithmetic::Enabled::default(),
            ballot_mask: 0,
            size_control: false,
            full_subgroups: false,
            memory_model: None,
            device_scope: false,
            inline: false,
            inline_update: false,
            uniform_update: false,
            uniform_ops,
            cache_control: false,
            maintenance4: false,
            gpu_id: 0,
            programs: cache::Programs::default(),
            vk_fast_cache: cache::VkFastCache::default(),
            revision: 0,
            sampled_update: false,
            etc2: sampled,
            astc: sampled,
            dual_src_blend: false,
            compute,
            max_buffer_size: u64::from(u32::MAX),
            queue: Queue {
                magic: std::cell::UnsafeCell::new(LOADER_MAGIC),
                health: backend.sync().timeline(0).at(0),
                backend,
                tail: Mutex::new(None),
                synchronization2: false,
                swapchain: false,
            },
            update_after_bind,
            timeline,
            synchronization2: false,
            dynamic_rendering: false,
            imageless: false,
            draw_parameters: false,
            draw_indirect_count: false,
            multi_draw_indirect: false,
            draw_indirect_first_instance: false,
            zero_workgroup: false,
            host_query_reset: false,
            get_memory_requirements2: false,
            timestamp_bits: 0,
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
        if !link.cast::<vk::BaseInStructure>().is_aligned() {
            return Err(INVALID);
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
        if info.s_type != vk::StructureType::DEVICE_CREATE_INFO {
            return Err(INVALID);
        }
        let mut swapchain_enabled = false;
        let mut get_mem_req2_enabled = false;
        for &p in items(
            info.pp_enabled_extension_names,
            info.enabled_extension_count,
        )? {
            if p.is_null() {
                return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
            }
            let name = CStr::from_ptr(p);
            if name == vk::KHR_SWAPCHAIN_NAME {
                if !physical.wsi {
                    return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
                }
                swapchain_enabled = true;
            } else if name == vk::KHR_GET_MEMORY_REQUIREMENTS2_NAME {
                get_mem_req2_enabled = true;
            } else if name == vk::KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_NAME {
                if !physical.vk_fast() {
                    return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
                }
            } else if name != vk::KHR_DEDICATED_ALLOCATION_NAME {
                return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT);
            }
        }
        if info.queue_create_info_count != 1 || !info.flags.is_empty() {
            return Err(UNSUPPORTED);
        }
        let q = info.p_queue_create_infos.as_ref().ok_or(INVALID)?;
        if q.queue_count != 1 || q.queue_family_index != 0 || !q.flags.is_empty() {
            return Err(UNSUPPORTED);
        }
        if q.s_type != vk::StructureType::DEVICE_QUEUE_CREATE_INFO
            || !items(q.p_queue_priorities, q.queue_count)?
                .iter()
                .all(|v| (0.0..=1.0).contains(v))
        {
            return Err(INVALID);
        }
        let enabled = features::requested(info)?;
        if enabled.draw_indirect_count && !physical.indirect_count() {
            return Err(UNSUPPORTED);
        }
        if (enabled.multi_draw_indirect || enabled.draw_indirect_first_instance)
            && !physical.indirect_draw()
        {
            return Err(UNSUPPORTED);
        }
        if enabled.draw_parameters && !physical.draw_parameters() {
            return Err(UNSUPPORTED);
        }
        if enabled.zero_workgroup && !physical.workgroup() {
            return Err(UNSUPPORTED);
        }
        if enabled.anisotropy && !physical.vk_fast()
            || enabled.dual_src_blend && !physical.dual_src_blend()
            || enabled.precise_queries && !physical.counts_samples()
        {
            return Err(UNSUPPORTED);
        }
        if (enabled.dynamic_rendering
            || enabled.imageless
            || enabled.etc2
            || enabled.astc
            || enabled.sampled_update)
            && graphics::table(&physical.render).is_none()
        {
            return Err(UNSUPPORTED);
        }
        let queue =
            queue::Queue::from_render(physical.render.clone(), MAX_PENDING).map_err(error)?;
        let mut logical = Logical::new(
            queue,
            physical.render.compute(),
            enabled.update,
            enabled.timeline,
        );
        if enabled.address {
            logical.addresses = Some(address::Space::new(&physical.render)?);
        }
        if enabled.memory_model {
            logical.memory_model = Some(
                physical
                    .render
                    .api
                    .compute_visibility()
                    .ok_or(UNSUPPORTED)?,
            );
        }
        if enabled.robust && physical.render.api.compute_robust().is_none() {
            return Err(UNSUPPORTED);
        }
        logical.robust = enabled.robust;
        logical.arithmetic = arithmetic::Enabled {
            standard_layout: enabled.standard_layout,
            dot: enabled.dot_product,
            int8: enabled.int8,
            int16: enabled.int16,
        };
        logical.ballot_mask = ballot::enabled(enabled);
        logical.size_control = enabled.size_control;
        logical.full_subgroups = enabled.full_subgroups;
        logical.device_scope = enabled.device_scope;
        logical.private = private::State::new(enabled.private_data, info)?;
        logical.inline = enabled.inline;
        logical.inline_update = enabled.inline_update;
        logical.uniform_update = enabled.uniform_update;
        logical.cache_control = enabled.cache_control;
        logical.maintenance4 = enabled.maintenance4;
        logical.gpu_id = physical.gpu_id;
        logical.revision = physical.revision;
        if physical.gpu_id != 0 {
            logical.programs = cache::Programs::with_disk(&logical, physical.application);
            if let Some(ops) = logical
                .queue
                .backend
                .render
                .as_ref()
                .and_then(|r| r.api.graphics_vk())
            {
                logical.vk_fast_cache = cache::VkFastCache::with_disk(
                    physical.gpu_id,
                    physical.revision,
                    physical.application,
                    ops,
                    logical.kernels,
                );
            }
        }
        logical.sampled_update = enabled.sampled_update;
        logical.etc2 = enabled.etc2;
        logical.astc = enabled.astc;
        logical.dual_src_blend = enabled.dual_src_blend;
        logical.synchronization2 = enabled.synchronization2;
        logical.dynamic_rendering = enabled.dynamic_rendering;
        logical.imageless = enabled.imageless;
        logical.draw_parameters = enabled.draw_parameters;
        logical.draw_indirect_count = enabled.draw_indirect_count;
        logical.multi_draw_indirect = enabled.multi_draw_indirect;
        logical.draw_indirect_first_instance = enabled.draw_indirect_first_instance;
        logical.zero_workgroup = enabled.zero_workgroup;
        logical.host_query_reset = enabled.host_query_reset;
        logical.timestamp_bits = physical.clock().map_or(0, |info| info.valid_bits);
        logical.max_buffer_size = physical.buffer_limit();
        logical.get_memory_requirements2 = get_mem_req2_enabled;
        logical.queue.synchronization2 = enabled.synchronization2;
        logical.queue.swapchain = swapchain_enabled;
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
unsafe extern "system" fn get_queue2(
    device: vk::Device,
    info: *const vk::DeviceQueueInfo2<'_>,
    out: *mut vk::Queue,
) {
    if out.is_null() {
        return;
    }
    // SAFETY: the caller owns a writable queue output, and supplies one
    // live queue lookup record through this call.
    unsafe {
        out.write(vk::Queue::null());
        let Some(info) = info.as_ref() else { return };
        if info.s_type == vk::StructureType::DEVICE_QUEUE_INFO_2 && info.flags.is_empty() {
            get_queue(device, info.queue_family_index, info.queue_index, out)
        }
    }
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
    let command = unsafe { CStr::from_ptr(name) }.to_bytes();
    lookup(command)
        .or_else(|| {
            let p = swapchain::lookup(command)?;
            unsafe { device.get() }.ok()?.queue.swapchain.then_some(p)
        })
        .or_else(|| {
            if !unsafe { device.get() }.ok()?.get_memory_requirements2 {
                return None;
            }
            match command {
                b"vkGetBufferMemoryRequirements2KHR" => {
                    memory::lookup(b"vkGetBufferMemoryRequirements2")
                }
                b"vkGetImageMemoryRequirements2KHR" => {
                    image::lookup(b"vkGetImageMemoryRequirements2")
                }
                _ => None,
            }
        })
}

pub(super) fn lookup(command: &[u8]) -> vk::PFN_vkVoidFunction {
    match command {
        b"vkDestroyDevice" => entry!(close, vk::PFN_vkDestroyDevice),
        b"vkGetDeviceQueue" => entry!(get_queue, vk::PFN_vkGetDeviceQueue),
        b"vkGetDeviceQueue2" => entry!(get_queue2, vk::PFN_vkGetDeviceQueue2),
        b"vkDeviceWaitIdle" => entry!(idle, vk::PFN_vkDeviceWaitIdle),
        b"vkQueueWaitIdle" => entry!(queue_idle, vk::PFN_vkQueueWaitIdle),
        b"vkGetDeviceProcAddr" => entry!(proc_addr, vk::PFN_vkGetDeviceProcAddr),
        _ => memory::lookup(command)
            .or_else(|| address::lookup(command))
            .or_else(|| maintenance::lookup(command))
            .or_else(|| private::lookup(command))
            .or_else(|| cache::lookup(command))
            .or_else(|| rendering::lookup(command))
            .or_else(|| graphics::lookup(command))
            .or_else(|| image::lookup(command))
            .or_else(|| image_ops::lookup(command))
            .or_else(|| transfer::lookup(command))
            .or_else(|| binding::lookup(command))
            .or_else(|| template::lookup(command))
            .or_else(|| texels::lookup(command))
            .or_else(|| sampling::lookup(command))
            .or_else(|| pipeline::lookup(command))
            .or_else(|| command::lookup(command))
            .or_else(|| sync::lookup(command)),
    }
}
#[cfg(all(test, target_os = "linux"))]
pub(crate) use tests::loader::fixture;
