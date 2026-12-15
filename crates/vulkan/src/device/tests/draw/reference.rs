//! Optional CPU oracle, deliberately separate from device qualification.
//! The explicit reference loader runs only in its own test process.
use super::*;
use std::{
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};

static ERRORS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn diagnostic(
    level: vk::DebugUtilsMessageSeverityFlagsEXT,
    _: vk::DebugUtilsMessageTypeFlagsEXT,
    info: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _: *mut c_void,
) -> u32 {
    if level.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        ERRORS.fetch_add(1, Ordering::Relaxed);
    }
    // SAFETY: the debug callback receives a borrowed message string.
    if let Some(info) = unsafe { info.as_ref() }
        && !info.p_message.is_null()
    {
        eprintln!(
            "{}",
            unsafe { CStr::from_ptr(info.p_message) }.to_string_lossy()
        );
    }
    vk::FALSE
}

#[test]
#[ignore = "explicit Lavapipe ICD and Khronos validation layer, no board or qualification"]
fn software_draw_reference() {
    let path = std::env::var("G31_REFERENCE_LVP").expect("select a single Lavapipe ICD JSON");
    assert!(Path::new(&path).is_absolute() && !path.contains(':'));
    assert!(
        std::fs::read_to_string(&path)
            .unwrap()
            .contains("libvulkan_lvp.so")
    );
    if std::env::var_os("G31_REFERENCE_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "device::tests::draw::reference::software_draw_reference",
                "--nocapture",
            ])
            .env("G31_REFERENCE_CHILD", "1")
            .env("VK_DRIVER_FILES", &path)
            .env("VK_ICD_FILENAMES", &path)
            .env_remove("G31_DIAGNOSTIC")
            .env_remove("G31_RENDER_NODE")
            .env_remove("VK_ADD_DRIVER_FILES")
            .env_remove("VK_INSTANCE_LAYERS")
            .env("VK_LOADER_LAYERS_DISABLE", "~implicit~")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    assert_eq!(std::env::var("VK_DRIVER_FILES").unwrap(), path);
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(lib: *mut c_void) -> i32;
    }
    // SAFETY: load exactly the standard registry signature. This loader
    // and messenger outlive the instance, all devices and all queue work.
    unsafe {
        let lib = dlopen(c"libvulkan.so.1".as_ptr(), 2);
        assert!(!lib.is_null());
        let raw = dlsym(lib, c"vkGetInstanceProcAddr".as_ptr());
        assert!(!raw.is_null());
        let get_instance_proc_addr =
            std::mem::transmute::<*mut c_void, vk::PFN_vkGetInstanceProcAddr>(raw);
        let entry = ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr,
        });
        let app = vk::ApplicationInfo::default()
            .application_name(c"G31 optional CPU reference")
            .api_version(vk::API_VERSION_1_3);
        let layers = [c"VK_LAYER_KHRONOS_validation".as_ptr()];
        let extensions = [ash::ext::debug_utils::NAME.as_ptr()];
        let mut debug = vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            )
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                    | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            )
            .pfn_user_callback(Some(diagnostic));
        let info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions)
            .push_next(&mut debug);
        let instance = entry.create_instance(&info, None).unwrap();
        let monitor = ash::ext::debug_utils::Instance::new(&entry, &instance);
        let messenger = monitor.create_debug_utils_messenger(&debug, None).unwrap();
        let physical = instance.enumerate_physical_devices().unwrap();
        assert_eq!(physical.len(), 1);
        let p = physical[0];
        let props = instance.get_physical_device_properties(p);
        let name = props.device_name_as_c_str().unwrap().to_string_lossy();
        assert!(props.device_type == vk::PhysicalDeviceType::CPU && name.contains("llvmpipe"));
        assert!(
            instance.get_physical_device_queue_family_properties(p)[0]
                .queue_flags
                .contains(vk::QueueFlags::GRAPHICS)
        );
        let heaps = instance.get_physical_device_memory_properties(p);
        let flags = vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let coherent = heaps.memory_types[..heaps.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.property_flags.contains(flags))
            .fold(0u32, |mask, (i, _)| mask | (1 << i));
        assert_ne!(coherent, 0);
        let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
        for dynamic in [false, true] {
            let mut flags = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(dynamic)
                .synchronization2(true);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .push_next(&mut flags);
            let d = instance.create_device(p, &info, None).unwrap();
            exercise(&d, dynamic, true, coherent);
            d.destroy_device(None);
            eprintln!("software reference {name}, dynamic={dynamic}, draw and pixel checks passed");
        }
        monitor.destroy_debug_utils_messenger(messenger, None);
        instance.destroy_instance(None);
        assert_eq!(dlclose(lib), 0);
        assert_eq!(ERRORS.load(Ordering::Relaxed), 0);
    }
}
