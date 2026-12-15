//! Direct-driver-loading exercises the real system loader in a child process.
//! Only the final allocation, map and submit callbacks are intercepted. The
//! recorder never computes a shader result or writes the mapped bytes.
use super::*;
use g31_abi::{Api, Compute, Handle as Token};
use std::sync::{
    OnceLock,
    atomic::{AtomicUsize, Ordering},
};

thread_local! {
    static ENABLED:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
}

static LIVE: AtomicUsize = AtomicUsize::new(0);
static LOG: Mutex<Vec<(u64, Vec<u8>)>> = Mutex::new(Vec::new());

unsafe extern "C" fn create_bo(_: Token, size: u32) -> Token {
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(vec![0u8; size as usize])).cast()
}
unsafe extern "C" fn destroy_bo(ptr: Token) {
    unsafe { drop(Box::from_raw(ptr.cast::<Vec<u8>>())) };
    LIVE.fetch_sub(1, Ordering::SeqCst);
}
unsafe extern "C" fn map(ptr: Token, offset: u64, bytes: usize) -> *mut u8 {
    let data = unsafe { &mut *ptr.cast::<Vec<u8>>() };
    if (offset as usize)
        .checked_add(bytes)
        .is_none_or(|end| end > data.len())
    {
        return ptr::null_mut();
    }
    unsafe { data.as_mut_ptr().add(offset as usize) }
}
unsafe extern "C" fn unmap(_: Token) {}
unsafe extern "C" fn submit(
    _: Token,
    kernel: Token,
    input: *const u8,
    bytes: usize,
    buffer: Token,
    offset: u64,
) -> Token {
    if kernel.is_null() || buffer.is_null() || input.is_null() || bytes != 12 {
        return ptr::null_mut();
    }
    let push = unsafe { std::slice::from_raw_parts(input, bytes) }.to_vec();
    LOG.lock().unwrap().push((offset, push));
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}
unsafe extern "C" fn poll(ptr: Token) -> i32 {
    let observed = unsafe { &mut *ptr.cast::<bool>() };
    i32::from(std::mem::replace(observed, true))
}
unsafe extern "C" fn destroy_fence(ptr: Token) {
    unsafe { drop(Box::from_raw(ptr.cast::<bool>())) };
    LIVE.fetch_sub(1, Ordering::SeqCst);
}

fn core() -> &'static Api {
    unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::COMPUTE) }.unwrap()
}

extern "C" fn table() -> *const Compute {
    static COMPUTE: OnceLock<Compute> = OnceLock::new();
    COMPUTE.get_or_init(|| {
        let api = unsafe { &*(core().compute)() };
        Compute {
            compile: api.compile,
            reflect: api.reflect,
            destroy: api.destroy,
            submit,
            map,
            unmap,
            gpu_id: api.gpu_id,
        }
    })
}

pub(crate) fn fixture() -> Option<Arc<queue::Render>> {
    if !ENABLED.get() {
        return None;
    }
    static API: OnceLock<Api> = OnceLock::new();
    let api = API.get_or_init(|| {
        // SAFETY: this immutable table contains only a header and function
        // pointers. Keep the real compiler, reflection and release callbacks.
        const {
            assert!(!std::mem::needs_drop::<Api>());
        }
        let original = unsafe { ptr::read(core()) };
        Api {
            create: create_bo,
            destroy: destroy_bo,
            compute: table,
            fence_status: poll,
            fence_destroy: destroy_fence,
            ..original
        }
    });
    Some(Arc::new(queue::Render {
        api,
        device: ptr::null_mut(),
    }))
}

#[test]
#[ignore = "requires a system Vulkan loader with VK_LUNARG_direct_driver_loading"]
fn loader_vk04_submit() {
    // Prevent probing installed ICDs even when an old loader does not
    // recognize direct loading. Isolate loader configuration from other tests.
    if std::env::var_os("G31_VK04_TEST_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "device::tests::loader::loader_vk04_submit",
                "--nocapture",
            ])
            .env("G31_VK04_TEST_CHILD", "1")
            .env_remove("G31_DIAGNOSTIC")
            .env_remove("G31_RENDER_NODE")
            .env_remove("VK_INSTANCE_LAYERS")
            .env_remove("VK_ADD_DRIVER_FILES")
            .env("VK_LOADER_LAYERS_DISABLE", "~implicit~")
            .env("VK_DRIVER_FILES", "/nonexistent-g31-test-manifest.json")
            .env("VK_ICD_FILENAMES", "/nonexistent-g31-test-manifest.json")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }
    // SAFETY: each symbol is cast to its Vulkan registry signature. Destroy
    // all handles before closing the loader and disabling the test table.
    unsafe {
        let library = dlopen(c"libvulkan.so.1".as_ptr(), 2);
        assert!(!library.is_null());
        macro_rules! symbol {
            ($name:literal, $ty:ident) => {{
                let p = dlsym(library, $name.as_ptr());
                assert!(!p.is_null());
                std::mem::transmute::<*mut c_void, vk::$ty>(p)
            }};
        }
        let create = symbol!(c"vkCreateInstance", PFN_vkCreateInstance);
        let enumerate = symbol!(
            c"vkEnumeratePhysicalDevices",
            PFN_vkEnumeratePhysicalDevices
        );
        let open = symbol!(c"vkCreateDevice", PFN_vkCreateDevice);
        let destroy = symbol!(c"vkDestroyInstance", PFN_vkDestroyInstance);
        let get_properties = symbol!(
            c"vkGetPhysicalDeviceProperties",
            PFN_vkGetPhysicalDeviceProperties
        );
        let gpa = symbol!(c"vkGetDeviceProcAddr", PFN_vkGetDeviceProcAddr);
        let names = [c"VK_LUNARG_direct_driver_loading".as_ptr()];
        let providers = [vk::DirectDriverLoadingInfoLUNARG::default()
            .pfn_get_instance_proc_addr(Some(crate::instance_proc_addr))];
        let mut direct = vk::DirectDriverLoadingListLUNARG::default()
            .mode(vk::DirectDriverLoadingModeLUNARG::EXCLUSIVE)
            .drivers(&providers);
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&names)
            .push_next(&mut direct);
        let mut instance = vk::Instance::null();
        ENABLED.set(true);
        assert_eq!(
            create(&info, ptr::null(), &mut instance),
            vk::Result::SUCCESS
        );
        let mut count = 0;
        assert_eq!(
            enumerate(instance, &mut count, ptr::null_mut()),
            vk::Result::SUCCESS
        );
        assert_eq!(count, 1);
        let mut physical = vk::PhysicalDevice::null();
        assert_eq!(
            enumerate(instance, &mut count, &mut physical),
            vk::Result::SUCCESS
        );
        let mut props = vk::PhysicalDeviceProperties::default();
        get_properties(physical, &mut props);
        assert_eq!(
            props.device_name_as_c_str().unwrap(),
            c"Host dispatch recorder"
        );
        assert_eq!(props.api_version, 0);
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(0)
            .queue_priorities(&[1.0])];
        for dynamic in [false, true] {
            let mut indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default()
                .descriptor_binding_storage_buffer_update_after_bind(true);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .push_next(&mut indexing);
            let mut device = vk::Device::null();
            assert_eq!(
                open(physical, &info, ptr::null(), &mut device),
                vk::Result::SUCCESS
            );
            LOADER.set(Some(gpa));
            compute_case(device, dynamic, false);
            LOADER.set(None);
            assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        }
        let push = vec![91, 0, 0, 0, 37, 0, 0, 0, 12, 0, 0, 0];
        assert_eq!(*LOG.lock().unwrap(), [(52, push.clone()), (44, push)]);
        destroy(instance, ptr::null());
        ENABLED.set(false);
        assert_eq!(dlclose(library), 0);
    }
}
