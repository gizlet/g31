//! Optional CPU oracle, deliberately separate from device qualification.
//! The explicit reference loader runs only in its own test process.
use super::*;
use std::{
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};
mod present;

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

pub(in crate::device::tests) fn reference(
    test: &str,
    extra: &[*const c_char],
    run: impl FnOnce(&ash::Entry, &ash::Instance, vk::PhysicalDevice, &str),
) {
    let path = std::env::var("G31_REFERENCE_LVP").expect("select a single Lavapipe ICD JSON");
    let manifest = Path::new(&path);
    assert!(manifest.is_absolute() && manifest.is_file() && !path.contains(':'));
    let json = std::fs::read_to_string(manifest).unwrap();
    let mut keys = json.split("\"library_path\"");
    keys.next();
    let library = keys
        .next()
        .unwrap()
        .trim_start()
        .strip_prefix(':')
        .unwrap()
        .trim_start()
        .strip_prefix('"')
        .unwrap()
        .split('"')
        .next()
        .unwrap();
    assert!(
        keys.next().is_none()
            && Path::new(library).file_name() == Some(std::ffi::OsStr::new("libvulkan_lvp.so"))
    );
    if std::env::var("G31_REFERENCE_CHILD").as_deref() != Ok(test) {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", test, "--nocapture"])
            .env("G31_REFERENCE_CHILD", test)
            .env("VK_DRIVER_FILES", &path)
            .env("VK_ICD_FILENAMES", &path)
            .env_remove("G31_DIAGNOSTIC")
            .env_remove("G31_RENDER_NODE")
            .env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY")
            .env_remove("WAYLAND_SOCKET")
            .env("XAUTHORITY", "/dev/null")
            .env("LIBGL_ALWAYS_SOFTWARE", "1")
            .env_remove("LD_PRELOAD")
            .env_remove("VK_ADD_DRIVER_FILES")
            .env_remove("VK_INSTANCE_LAYERS")
            .env_remove("VK_LOADER_DRIVERS_SELECT")
            .env_remove("VK_LOADER_DRIVERS_DISABLE")
            .env_remove("VK_LOADER_LAYERS_ENABLE")
            .env("VK_LOADER_LAYERS_DISABLE", "~implicit~")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    assert_eq!(std::env::var("VK_DRIVER_FILES").unwrap(), path);
    assert_eq!(std::env::var("VK_ICD_FILENAMES").unwrap(), path);
    assert!(std::env::var_os("VK_ADD_DRIVER_FILES").is_none());
    assert!(std::env::var_os("DISPLAY").is_none());
    assert!(std::env::var_os("WAYLAND_DISPLAY").is_none());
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
        let mut extensions = vec![ash::ext::debug_utils::NAME.as_ptr()];
        extensions.extend_from_slice(extra);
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
        run(&entry, &instance, p, &name);
        monitor.destroy_debug_utils_messenger(messenger, None);
        instance.destroy_instance(None);
        assert_eq!(dlclose(lib), 0);
        assert_eq!(ERRORS.load(Ordering::Relaxed), 0);
    }
}

#[test]
#[ignore = "explicit Lavapipe ICD and Khronos validation layer, no board or qualification"]
fn software_draw_reference() {
    graphics_reference(
        "device::tests::draw::reference::software_draw_reference",
        None,
    )
}

#[test]
#[ignore = "explicit Lavapipe ICD and Khronos validation layer, no board or qualification"]
fn software_msaa_reference() {
    graphics_reference(
        "device::tests::draw::reference::software_msaa_reference",
        Some(msaa::Mode::Attachment),
    )
}

#[test]
#[ignore = "explicit Lavapipe ICD and Khronos validation layer, no board or qualification"]
fn software_region_resolve_reference() {
    graphics_reference(
        "device::tests::draw::reference::software_region_resolve_reference",
        Some(msaa::Mode::Regions),
    )
}

#[test]
#[ignore = "strict two-axis MSAA scissor comparison with an explicit software ICD"]
fn software_msaa_scissor_edge() {
    run_graphics(
        "device::tests::draw::reference::software_msaa_scissor_edge",
        Some(msaa::Mode::Attachment),
        true,
    )
}
fn graphics_reference(test: &str, mode: Option<msaa::Mode>) {
    run_graphics(test, mode, false)
}
fn run_graphics(test: &str, mode: Option<msaa::Mode>, edge: bool) {
    reference(test, &[], |_, instance, p, name| unsafe {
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
            if let Some(mode) = mode {
                let limits = instance.get_physical_device_properties(p).limits;
                assert_eq!(limits.standard_sample_locations, vk::TRUE);
                for (format, label) in [
                    (vk::Format::R8G8B8A8_UNORM, "RGBA8"),
                    (vk::Format::B8G8R8A8_UNORM, "BGRA8"),
                ] {
                    let props = instance
                        .get_physical_device_image_format_properties(
                            p,
                            format,
                            vk::ImageType::TYPE_2D,
                            vk::ImageTiling::OPTIMAL,
                            mode.source_usage(),
                            vk::ImageCreateFlags::empty(),
                        )
                        .unwrap();
                    assert!(props.sample_counts.contains(vk::SampleCountFlags::TYPE_4));
                    use msaa::ClipCase::*;
                    if edge {
                        msaa::exercise_attachments(&d, dynamic, format, true, true, coherent, Both);
                        continue;
                    }
                    msaa::exercise(&d, dynamic, format, mode, true, coherent);
                    if mode == msaa::Mode::Attachment {
                        for (multi, case) in [
                            (false, Full),
                            (true, Full),
                            (false, Both),
                            (true, Horizontal),
                            (true, Vertical),
                        ] {
                            msaa::exercise_attachments(
                                &d, dynamic, format, multi, true, coherent, case,
                            );
                        }
                        eprintln!(
                            "software reference {name}, partial renderArea dynamic={dynamic}, format={label}, 1x and 4x replay and guards verified"
                        );
                        eprintln!(
                            "software reference {name}, vkCmdClearAttachments dynamic={dynamic}, format={label}, 1x and 4x replay and guards verified"
                        );
                    }
                    if mode == msaa::Mode::Regions {
                        let command = if dynamic {
                            "vkCmdResolveImage2"
                        } else {
                            "vkCmdResolveImage"
                        };
                        eprintln!(
                            "software reference {name}, command={command}, format={label}, 4x regions and guards verified"
                        );
                    } else {
                        eprintln!(
                            "software reference {name}, dynamic={dynamic}, format={label}, 4x mask and resolve checks passed"
                        );
                    }
                }
            } else {
                exercise(&d, dynamic, true, coherent);
                eprintln!(
                    "software reference {name}, dynamic={dynamic}, draw and pixel checks passed"
                );
            }
            d.destroy_device(None);
        }
    });
}
