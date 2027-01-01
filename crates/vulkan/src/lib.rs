//! Vulkan ICD loader boundary. Only the three ICD symbols are exported.
//! By default no physical devices are published. Only the opt-in diagnostic
//! path probes a render node. The loader interface has its own version.

use ash::vk::{self, Handle as _};
use std::ffi::{CStr, c_char, c_void};
use std::ptr;

#[cfg(test)]
use g31_core as _;

mod device;
mod physical;
pub mod queue;
#[cfg(test)]
mod tests;
mod wsi;

const LOADER_MAGIC: usize = 0x01cd_c0de;
const MIN_INTERFACE: u32 = 5;
const MAX_INTERFACE: u32 = 7;

#[repr(C)]
struct Instance {
    // vk_icd.h reserves word zero for the loader. It can replace the magic.
    dispatch: usize,
    user: *mut c_void,
    free: vk::PFN_vkFreeFunction,
    physical: Option<physical::Physical>,
    extensions: u16,
}

impl Instance {
    /// The caller owns the callback table and may release it as soon as
    /// vkCreateInstance returns. Copy just the data needed for destruction.
    unsafe fn allocate(
        callbacks: Option<&vk::AllocationCallbacks<'_>>,
        extensions: u16,
        app: *const vk::ApplicationInfo<'_>,
    ) -> Result<vk::Instance, vk::Result> {
        let mut value = Self {
            dispatch: LOADER_MAGIC,
            user: ptr::null_mut(),
            free: None,
            physical: physical::discover().map(|mut p| {
                p.wsi = wsi::presents(extensions);
                p.application = unsafe { device::cache::application(app) };
                p
            }),
            extensions,
        };
        let object = if let Some(cb) = callbacks {
            let (Some(allocate), Some(_), Some(free)) =
                (cb.pfn_allocation, cb.pfn_reallocation, cb.pfn_free)
            else {
                return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
            };
            if cb.pfn_internal_allocation.is_some() != cb.pfn_internal_free.is_some() {
                return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
            }
            value.user = cb.p_user_data;
            value.free = Some(free);
            // SAFETY: Vulkan guarantees the callbacks and user context are live.
            let memory = unsafe {
                allocate(
                    cb.p_user_data,
                    size_of::<Self>(),
                    align_of::<Self>(),
                    vk::SystemAllocationScope::INSTANCE,
                )
            };
            let object = memory.cast::<Self>();
            if !object.is_null() {
                if !object.is_aligned() {
                    // SAFETY: return the allocation unchanged to its owner.
                    unsafe { free(cb.p_user_data, memory) };
                    return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
                }
                // SAFETY: the callback supplied suitably aligned exclusive memory.
                unsafe { object.write(value) };
            }
            object
        } else {
            g31_abi::allocate(value)
        };
        if object.is_null() {
            return Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        }
        Ok(vk::Instance::from_raw(object.expose_provenance() as u64))
    }
}

unsafe extern "system" fn create_instance(
    info: *const vk::InstanceCreateInfo<'_>,
    callbacks: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Instance,
) -> vk::Result {
    if out.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: non-null arguments refer to objects valid for the duration of the call.
    unsafe { out.write(vk::Instance::null()) };
    let Some(info) = (unsafe { info.as_ref() }) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if info.s_type != vk::StructureType::INSTANCE_CREATE_INFO {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    // Ignore loader-private links. Copy the enabled extension mask while
    // the application's array of C strings is still live.
    let extensions = match unsafe {
        wsi::requested(
            info.enabled_extension_count,
            info.pp_enabled_extension_names,
        )
    } {
        Ok(mask) => mask,
        Err(e) => return e,
    };
    if !info.flags.is_empty() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    #[cfg(target_os = "linux")]
    if g31_abi::core(0).is_none() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: the optional allocation table is live only during this call.
    match unsafe { Instance::allocate(callbacks.as_ref(), extensions, info.p_application_info) } {
        Ok(instance) => {
            // SAFETY: the caller supplied one writable output handle.
            unsafe { out.write(instance) };
            vk::Result::SUCCESS
        }
        Err(error) => error,
    }
}

unsafe extern "system" fn destroy_instance(
    instance: vk::Instance,
    _: *const vk::AllocationCallbacks<'_>,
) {
    if instance == vk::Instance::null() {
        return;
    }
    let ptr = ptr::with_exposed_provenance_mut::<Instance>(instance.as_raw() as usize);
    // SAFETY: this is the last externally synchronized invocation for a
    // handle returned by create_instance. The dispatch word is loader-owned.
    unsafe {
        if let Some(free) = (*ptr).free {
            let user = (*ptr).user;
            ptr::drop_in_place(ptr);
            free(user, ptr.cast());
        } else {
            g31_abi::release(ptr);
        }
    }
}

unsafe fn empty(count: *mut u32) -> vk::Result {
    if count.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: even on the count-only path there is one writable count.
    unsafe { count.write(0) };
    vk::Result::SUCCESS
}

unsafe extern "system" fn enumerate_extensions(
    layer: *const c_char,
    count: *mut u32,
    out: *mut vk::ExtensionProperties,
) -> vk::Result {
    if !layer.is_null() {
        return vk::Result::ERROR_LAYER_NOT_PRESENT;
    }
    unsafe { wsi::extensions(count, out) }
}

unsafe extern "system" fn enumerate_layers(
    count: *mut u32,
    _: *mut vk::LayerProperties,
) -> vk::Result {
    // SAFETY: no layers are implemented by this ICD.
    unsafe { empty(count) }
}

unsafe extern "system" fn enumerate_devices(
    instance: vk::Instance,
    count: *mut u32,
    output: *mut vk::PhysicalDevice,
) -> vk::Result {
    if instance == vk::Instance::null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let Some(total) = (unsafe { count.as_mut() }) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(device) = (unsafe { physical::for_instance(instance) }) else {
        *total = 0;
        return vk::Result::SUCCESS;
    };
    if !output.is_null() {
        if *total == 0 {
            return vk::Result::INCOMPLETE;
        }
        unsafe {
            output.write(vk::PhysicalDevice::from_raw(
                ptr::from_ref(device).expose_provenance() as u64,
            ))
        };
    }
    *total = 1;
    vk::Result::SUCCESS
}

use device::proc_addr as device_proc_addr;
type Negotiate = unsafe extern "system" fn(*mut u32) -> vk::Result;

/// # Safety
/// A non-null argument must point to a readable and writable 32-bit integer.
#[unsafe(export_name = "vk_icdNegotiateLoaderICDInterfaceVersion")]
pub unsafe extern "system" fn negotiate(version: *mut u32) -> vk::Result {
    // SAFETY: the caller owns the negotiation word throughout this call.
    let Some(requested) = (unsafe { version.as_mut() }) else {
        return vk::Result::ERROR_INCOMPATIBLE_DRIVER;
    };
    if *requested < MIN_INTERFACE {
        return vk::Result::ERROR_INCOMPATIBLE_DRIVER;
    }
    *requested = (*requested).min(MAX_INTERFACE);
    vk::Result::SUCCESS
}

// Require an exact match to the registry signature before erasing it for
// the Vulkan PFN_vkVoidFunction transport type.
macro_rules! entry {
    ($name:expr, $sig:ty) => {{
        let checked: $sig = $name;
        // SAFETY: the loader recovers the named signature before calling.
        Some(unsafe { std::mem::transmute::<$sig, unsafe extern "system" fn()>(checked) })
    }};
}
use entry;

/// # Safety
/// A non-null name must be a NUL-terminated C string. A non-null instance
/// must be a live instance returned by this driver.
#[unsafe(export_name = "vk_icdGetInstanceProcAddr")]
pub unsafe extern "system" fn instance_proc_addr(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if name.is_null() {
        return None;
    }
    // SAFETY: the loader passes a valid, terminated command name.
    let command = unsafe { CStr::from_ptr(name) }.to_bytes();
    match command {
        b"vk_icdNegotiateLoaderICDInterfaceVersion" => entry!(negotiate, Negotiate),
        b"vk_icdGetPhysicalDeviceProcAddr" => {
            entry!(physical_proc_addr, vk::PFN_vkGetInstanceProcAddr)
        }
        b"vkGetInstanceProcAddr" => entry!(instance_proc_addr, vk::PFN_vkGetInstanceProcAddr),
        b"vkCreateInstance" => entry!(create_instance, vk::PFN_vkCreateInstance),
        b"vkEnumerateInstanceExtensionProperties" => entry!(
            enumerate_extensions,
            vk::PFN_vkEnumerateInstanceExtensionProperties
        ),
        b"vkEnumerateInstanceLayerProperties" => {
            entry!(enumerate_layers, vk::PFN_vkEnumerateInstanceLayerProperties)
        }
        _ if instance == vk::Instance::null() => None,
        b"vkDestroyInstance" => entry!(destroy_instance, vk::PFN_vkDestroyInstance),
        b"vkEnumeratePhysicalDevices" => {
            entry!(enumerate_devices, vk::PFN_vkEnumeratePhysicalDevices)
        }
        b"vkGetDeviceProcAddr" => entry!(device_proc_addr, vk::PFN_vkGetDeviceProcAddr),
        _ => physical::lookup(command)
            .or_else(|| unsafe { wsi::lookup(instance, command, false) })
            .or_else(|| {
                let p = unsafe { physical::for_instance(instance) }?;
                device::lookup(command)
                    .or_else(|| {
                        if p.wsi {
                            device::swapchain::lookup(command)
                        } else {
                            None
                        }
                    })
                    .or_else(|| match command {
                        b"vkGetBufferMemoryRequirements2KHR" => {
                            device::lookup(b"vkGetBufferMemoryRequirements2")
                        }
                        b"vkGetImageMemoryRequirements2KHR" => {
                            device::lookup(b"vkGetImageMemoryRequirements2")
                        }
                        _ => None,
                    })
            }),
    }
}

/// # Safety
/// A non-null name must be a valid NUL-terminated C string.
#[unsafe(export_name = "vk_icdGetPhysicalDeviceProcAddr")]
pub unsafe extern "system" fn physical_proc_addr(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    if name.is_null() || instance == vk::Instance::null() {
        return None;
    }
    // SAFETY: the loader passes a valid, terminated command name.
    let command = unsafe { CStr::from_ptr(name) }.to_bytes();
    physical::lookup(command).or_else(|| unsafe { wsi::lookup(instance, command, true) })
}
