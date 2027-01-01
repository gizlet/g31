use super::*;
use std::alloc::{Layout, alloc, dealloc};

#[test]
fn negotiate_loader_versions_and_reject_deprecated_interfaces() {
    // SAFETY: each non-null negotiation word is live and writable.
    unsafe {
        assert_eq!(
            negotiate(ptr::null_mut()),
            vk::Result::ERROR_INCOMPATIBLE_DRIVER
        );
        for request in 0..=9 {
            let mut version = request;
            if request < 5 {
                assert_eq!(
                    negotiate(&mut version),
                    vk::Result::ERROR_INCOMPATIBLE_DRIVER
                );
                assert_eq!(version, request);
            } else {
                assert_eq!(negotiate(&mut version), vk::Result::SUCCESS);
                assert_eq!(version, request.min(7));
            }
        }
    }
}

#[test]
fn dispatch_domains_and_loader_required_entry_points() {
    let null = vk::Instance::null();
    let mut handle = null;
    // SAFETY: use literal command names and one live instance throughout.
    unsafe {
        for name in [
            c"vkCreateInstance",
            c"vkGetInstanceProcAddr",
            c"vkEnumerateInstanceExtensionProperties",
            c"vk_icdNegotiateLoaderICDInterfaceVersion",
            c"vk_icdGetPhysicalDeviceProcAddr",
        ] {
            assert!(instance_proc_addr(null, name.as_ptr()).is_some());
        }
        let create = instance_proc_addr(null, c"vkCreateInstance".as_ptr()).unwrap();
        let create =
            std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCreateInstance>(create);
        let application = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let mut info = vk::InstanceCreateInfo::default().application_info(&application);
        let private = vk::BaseInStructure::default();
        info.p_next = ptr::from_ref(&private).cast();
        assert_eq!(create(&info, ptr::null(), &mut handle), vk::Result::SUCCESS);
        assert_ne!(handle, null);
        for name in [
            c"vkGetDeviceProcAddr",
            c"vkDestroyInstance",
            c"vkEnumeratePhysicalDevices",
        ] {
            assert!(instance_proc_addr(null, name.as_ptr()).is_none());
            assert!(instance_proc_addr(handle, name.as_ptr()).is_some());
            assert!(physical_proc_addr(handle, name.as_ptr()).is_none());
        }
        for name in [
            c"vkGetPhysicalDeviceFeatures",
            c"vkGetPhysicalDeviceFeatures2",
            c"vkGetPhysicalDeviceProperties2",
            c"vkGetPhysicalDeviceFormatProperties2",
            c"vkGetPhysicalDeviceImageFormatProperties2",
            c"vkGetPhysicalDeviceMemoryProperties2",
            c"vkGetPhysicalDeviceQueueFamilyProperties2",
            c"vkGetPhysicalDeviceSparseImageFormatProperties2",
            c"vkGetPhysicalDeviceFormatProperties",
            c"vkGetPhysicalDeviceImageFormatProperties",
            c"vkGetPhysicalDeviceProperties",
            c"vkGetPhysicalDeviceQueueFamilyProperties",
            c"vkGetPhysicalDeviceMemoryProperties",
            c"vkCreateDevice",
            c"vkEnumerateDeviceExtensionProperties",
            c"vkGetPhysicalDeviceSparseImageFormatProperties",
        ] {
            assert!(instance_proc_addr(null, name.as_ptr()).is_none());
            assert!(physical_proc_addr(null, name.as_ptr()).is_none());
            assert!(instance_proc_addr(handle, name.as_ptr()).is_some());
            assert!(physical_proc_addr(handle, name.as_ptr()).is_some());
        }
        for name in [
            c"vkCmdDraw",
            c"vkCmdBindIndexBuffer",
            c"vkCmdDrawIndexed",
            c"vkCmdBindVertexBuffers2",
            c"vkCmdDrawIndirect",
            c"vkCmdDrawIndexedIndirect",
            c"vkGetPhysicalDeviceSurfaceSupportKHR",
            c"vkNoSuchCommand",
            c"",
        ] {
            assert!(instance_proc_addr(handle, name.as_ptr()).is_none());
            assert!(physical_proc_addr(handle, name.as_ptr()).is_none());
            assert!(device_proc_addr(vk::Device::null(), name.as_ptr()).is_none());
        }
        assert!(instance_proc_addr(handle, ptr::null()).is_none());
        let mut count = u32::MAX;
        assert_eq!(
            enumerate_devices(handle, &mut count, ptr::null_mut()),
            vk::Result::SUCCESS
        );
        assert_eq!(count, 0);
        let mut untouched = vk::PhysicalDevice::from_raw(45);
        count = 1;
        assert_eq!(
            enumerate_devices(handle, &mut count, &mut untouched),
            vk::Result::SUCCESS
        );
        assert_eq!(count, 0);
        assert_eq!(untouched.as_raw(), 45);
        destroy_instance(handle, ptr::null());
    }
}

#[derive(Default)]
struct Calls {
    allocated: usize,
    released: usize,
    refuse: bool,
    has_expected_scope: bool,
    thread: Option<std::thread::ThreadId>,
}

unsafe extern "system" fn allocate(
    data: *mut c_void,
    size: usize,
    alignment: usize,
    scope: vk::SystemAllocationScope,
) -> *mut c_void {
    // SAFETY: points at the test-owned context for these synchronous calls.
    let calls = unsafe { &mut *data.cast::<Calls>() };
    calls.allocated += 1;
    calls.thread = Some(std::thread::current().id());
    calls.has_expected_scope = scope == vk::SystemAllocationScope::INSTANCE;
    if calls.refuse || size != size_of::<Instance>() || alignment != align_of::<Instance>() {
        return ptr::null_mut();
    }
    // SAFETY: nonzero size, released by the matching callback.
    unsafe { alloc(Layout::new::<Instance>()).cast() }
}

pub(crate) unsafe extern "system" fn reallocate(
    _: *mut c_void,
    _: *mut c_void,
    _: usize,
    _: usize,
    _: vk::SystemAllocationScope,
) -> *mut c_void {
    ptr::null_mut()
}

unsafe extern "system" fn free(data: *mut c_void, memory: *mut c_void) {
    // SAFETY: the ICD returns the exact allocation and live context.
    unsafe {
        (*data.cast::<Calls>()).released += 1;
        dealloc(memory.cast(), Layout::new::<Instance>());
    }
}

#[test]
fn allocation_failure_callback_lifetime_and_dispatch_word() {
    let mut calls = Calls::default();
    let callbacks = vk::AllocationCallbacks::default()
        .user_data(ptr::from_mut(&mut calls).cast())
        .pfn_allocation(Some(allocate))
        .pfn_reallocation(Some(reallocate))
        .pfn_free(Some(free));
    let info = vk::InstanceCreateInfo::default();
    // SAFETY: the test owns all input storage and releases each live instance.
    unsafe {
        let mut handle = vk::Instance::null();
        for i in 0..16 {
            let mut local = callbacks;
            assert_eq!(
                create_instance(&info, &local, &mut handle),
                vk::Result::SUCCESS
            );
            local.pfn_free = None;
            assert!(local.pfn_free.is_none());
            let dispatch = ptr::with_exposed_provenance_mut::<usize>(handle.as_raw() as usize);
            assert_eq!(dispatch.read(), LOADER_MAGIC);
            dispatch.write(0xfeed_0000);
            destroy_instance(handle, &callbacks);
            assert_eq!((calls.allocated, calls.released), (i + 1, i + 1));
        }
        assert!(calls.has_expected_scope);
        assert_eq!(calls.thread, Some(std::thread::current().id()));
        calls.refuse = true;
        assert_eq!(
            create_instance(&info, &callbacks, &mut handle),
            vk::Result::ERROR_OUT_OF_HOST_MEMORY
        );
        assert_eq!(handle, vk::Instance::null());
        destroy_instance(handle, &callbacks);
        assert_eq!((calls.allocated, calls.released), (17, 16));
        let partial = vk::AllocationCallbacks::default().pfn_allocation(Some(allocate));
        assert_eq!(
            create_instance(&info, &partial, &mut handle),
            vk::Result::ERROR_INITIALIZATION_FAILED
        );
    }
}

#[test]
fn invalid_inputs_and_unknown_extensions_fail_before_allocation() {
    let names = [c"VK_EXT_unsupported".as_ptr()];
    let info = vk::InstanceCreateInfo::default().enabled_extension_names(&names);
    let mut instance = vk::Instance::null();
    let mut count = 7;
    // SAFETY: nulls exercise defensive paths, other pointers are valid.
    unsafe {
        assert_eq!(
            create_instance(&info, ptr::null(), &mut instance),
            vk::Result::ERROR_EXTENSION_NOT_PRESENT
        );
        assert_eq!(
            create_instance(ptr::null(), ptr::null(), &mut instance),
            vk::Result::ERROR_INITIALIZATION_FAILED
        );
        assert_eq!(
            create_instance(&info, ptr::null(), ptr::null_mut()),
            vk::Result::ERROR_INITIALIZATION_FAILED
        );
        assert_eq!(
            enumerate_extensions(names[0], &mut count, ptr::null_mut()),
            vk::Result::ERROR_LAYER_NOT_PRESENT
        );
        assert_eq!(
            enumerate_extensions(ptr::null(), &mut count, ptr::null_mut()),
            vk::Result::SUCCESS
        );
        assert_eq!(count, 1);
        assert_eq!(instance, vk::Instance::null());
    }
}

#[test]
fn queries_with_chains_need_no_surface() {
    let names = [vk::KHR_GET_PHYSICAL_DEVICE_PROPERTIES2_NAME.as_ptr()];
    let info = vk::InstanceCreateInfo::default().enabled_extension_names(&names);
    let mut instance = vk::Instance::null();
    // SAFETY: all pointers are valid, and the instance is destroyed once.
    unsafe {
        assert_eq!(
            create_instance(&info, ptr::null(), &mut instance),
            vk::Result::SUCCESS
        );
        let find = |name: &CStr| physical_proc_addr(instance, name.as_ptr());
        for (name, other) in [
            (
                c"vkGetPhysicalDeviceFeatures2KHR",
                c"vkGetPhysicalDeviceFeatures2",
            ),
            (
                c"vkGetPhysicalDeviceProperties2KHR",
                c"vkGetPhysicalDeviceProperties2",
            ),
            (
                c"vkGetPhysicalDeviceMemoryProperties2KHR",
                c"vkGetPhysicalDeviceMemoryProperties2",
            ),
        ] {
            assert!(find(name).is_some());
            assert_eq!(
                find(name).map(|f| f as usize),
                find(other).map(|f| f as usize)
            );
        }
        assert!(find(c"vkGetPhysicalDeviceSurfaceCapabilities2KHR").is_none());
        assert!(find(c"vkGetPhysicalDeviceFeaturesKHR").is_none());
        destroy_instance(instance, ptr::null());
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires a staged G31 ICD manifest and the system Vulkan loader"]
fn system_loader() {
    // Run in a fresh process with VK_DRIVER_FILES pointing only to the
    // development manifest and LD_LIBRARY_PATH set to the staged lib/.
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }
    let manifest = std::env::var("VK_DRIVER_FILES").unwrap();
    assert!(
        !manifest.contains(':')
            && std::fs::read_to_string(&manifest)
                .unwrap()
                .contains("libvulkan_g31.so")
    );
    let lib = std::path::Path::new(&manifest)
        .parent()
        .unwrap()
        .join("../../../lib");
    // SAFETY: only the loader exports the application-level Vulkan API.
    // Resolve the exact signatures, release the instance before dlclose.
    unsafe {
        let loader = dlopen(c"libvulkan.so.1".as_ptr(), 2);
        assert!(!loader.is_null());
        let resolve = |name: &CStr| {
            let p = dlsym(loader, name.as_ptr());
            assert!(!p.is_null());
            p
        };
        let create = std::mem::transmute::<*mut c_void, vk::PFN_vkCreateInstance>(resolve(
            c"vkCreateInstance",
        ));
        let enumerate = std::mem::transmute::<*mut c_void, vk::PFN_vkEnumeratePhysicalDevices>(
            resolve(c"vkEnumeratePhysicalDevices"),
        );
        let destroy = std::mem::transmute::<*mut c_void, vk::PFN_vkDestroyInstance>(resolve(
            c"vkDestroyInstance",
        ));
        for _ in 0..4 {
            let mut instance = vk::Instance::null();
            let info = vk::InstanceCreateInfo::default();
            assert_eq!(
                create(&info, ptr::null(), &mut instance),
                vk::Result::SUCCESS
            );
            let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
            for file in ["libvulkan_g31.so", "libg31_core.so.1"] {
                let expected = lib.join(file).canonicalize().unwrap();
                assert!(
                    maps.lines()
                        .any(|line| line.ends_with(expected.to_str().unwrap())),
                    "missing mapping of {}",
                    expected.display()
                );
            }
            let mut count = 0;
            let result = enumerate(instance, &mut count, ptr::null_mut());
            // Some loaders translate zero eligible devices to initialization failure.
            assert!(matches!(
                result,
                vk::Result::SUCCESS | vk::Result::ERROR_INITIALIZATION_FAILED
            ));
            assert_eq!(count, 0);
            destroy(instance, ptr::null());
        }
        assert_eq!(dlclose(loader), 0);
    }
}
