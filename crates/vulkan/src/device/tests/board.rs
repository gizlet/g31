//! End-to-end checks through the platform Vulkan loader and a staged
//! development ICD. No direct driver loading or recorder is used here.
use super::*;
use std::{
    env,
    ffi::{CStr, CString, OsStr},
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
};

fn runtime() -> PathBuf {
    assert_eq!(env::var("G31_DIAGNOSTIC").as_deref(), Ok("1"));
    let path = PathBuf::from(env::var_os("VK_DRIVER_FILES").expect("explicit G31 manifest"));
    assert!(path.is_absolute());
    assert_eq!(
        env::var_os("VK_ICD_FILENAMES").as_deref(),
        Some(path.as_os_str())
    );
    assert_eq!(
        env::var("VK_LOADER_LAYERS_DISABLE").as_deref(),
        Ok("~implicit~")
    );
    for name in [
        "VK_ADD_DRIVER_FILES",
        "VK_INSTANCE_LAYERS",
        "VK_LOADER_LAYERS_ENABLE",
        "VK_LOADER_DRIVERS_SELECT",
        "VK_LOADER_DRIVERS_DISABLE",
        "LD_PRELOAD",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "WAYLAND_SOCKET",
    ] {
        assert!(env::var_os(name).is_none(), "unexpected {name}");
    }
    let runtime = path.ancestors().nth(4).expect("runtime root").to_owned();
    assert_eq!(path, runtime.join("share/vulkan/icd.d/g31_icd.json"));
    assert_eq!(
        std::fs::read(&path).unwrap(),
        include_bytes!("../../../../../packaging/g31_icd.json")
    );
    let node = env::var("G31_RENDER_NODE").unwrap();
    assert!(crate::physical::valid_node(&node));
    runtime
}

// RTLD_NOLOAD is essential. A test must not make a missing image appear
// to be loaded by opening it for the first time during verification.
fn resident(path: &Path, symbol: &CStr) {
    let expected = path.canonicalize().unwrap();
    let name = CString::new(expected.as_os_str().as_bytes()).unwrap();
    // SAFETY: the instance keeps the ICD loaded. The extra reference
    // acquired here is held through symbol and object-path inspection.
    unsafe {
        let lib = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD);
        assert!(!lib.is_null(), "not loaded: {}", path.display());
        let address = libc::dlsym(lib, symbol.as_ptr());
        assert!(!address.is_null());
        let mut info = std::mem::MaybeUninit::<libc::Dl_info>::uninit();
        assert_ne!(libc::dladdr(address, info.as_mut_ptr()), 0);
        let source = info.assume_init().dli_fname;
        assert!(!source.is_null());
        let actual = Path::new(OsStr::from_bytes(CStr::from_ptr(source).to_bytes()))
            .canonicalize()
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(libc::dlclose(lib), 0);
    }
}

struct Board<'a> {
    instance: &'a ash::Instance,
    physical: vk::PhysicalDevice,
    coherent: u32,
}

fn check(run: impl FnOnce(&Board<'_>)) {
    let runtime = runtime();
    // SAFETY: resolve the standard loader entry point with its registry
    // signature and retain the loader until all Vulkan handles are gone.
    unsafe {
        let library = libc::dlopen(
            c"libvulkan.so.1".as_ptr(),
            libc::RTLD_NOW | libc::RTLD_LOCAL,
        );
        assert!(!library.is_null(), "missing Vulkan loader");
        let raw = libc::dlsym(library, c"vkGetInstanceProcAddr".as_ptr());
        assert!(!raw.is_null());
        let entry = ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: std::mem::transmute::<*mut c_void, vk::PFN_vkGetInstanceProcAddr>(
                raw,
            ),
        });
        let app = vk::ApplicationInfo::default()
            .application_name(c"G31 offscreen diagnostic")
            .api_version(vk::API_VERSION_1_3);
        let instance = entry
            .create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
            .unwrap();
        let devices = instance.enumerate_physical_devices().unwrap();
        let [physical] = devices[..] else {
            panic!("expected exactly one G31 device")
        };
        let props = instance.get_physical_device_properties(physical);
        assert_eq!(props.vendor_id, 0x13b5);
        assert_eq!(props.device_id & 0xf00f, 0x7003);
        assert!(props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU);
        assert_eq!(props.api_version, 0);
        assert_eq!(
            props.device_name_as_c_str().unwrap(),
            c"Mali-G31 (Gizlet diagnostic compute)"
        );
        resident(
            &runtime.join("lib/libvulkan_g31.so"),
            c"vk_icdGetInstanceProcAddr",
        );
        resident(&runtime.join("lib/libg31_core.so.1"), c"g31_get_api_v1");
        let q = instance.get_physical_device_queue_family_properties(physical);
        assert!(
            q[0].queue_count > 0
                && q[0]
                    .queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
        );
        let memory = instance.get_physical_device_memory_properties(physical);
        let visible =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let coherent = memory
            .memory_types_as_slice()
            .iter()
            .enumerate()
            .filter(|(_, t)| t.property_flags.contains(visible))
            .fold(0u32, |mask, (i, _)| mask | (1 << i));
        assert_ne!(coherent, 0);
        eprintln!(
            "G31 packaged Vulkan diagnostic gpu={:#x} coherent={coherent:#x} api=0",
            props.device_id
        );
        run(&Board {
            instance: &instance,
            physical,
            coherent,
        });
        instance.destroy_instance(None);
        assert_eq!(libc::dlclose(library), 0);
    }
}

fn graphics(run: impl Fn(&ash::Device, bool, u32)) {
    graphics_with_parameters(false, run)
}
fn graphics_with_parameters(parameters: bool, run: impl Fn(&ash::Device, bool, u32)) {
    check(|b| {
        for dynamic in [false, true] {
            let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
            let mut features = vk::PhysicalDeviceVulkan13Features::default()
                .synchronization2(true)
                .dynamic_rendering(dynamic);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .push_next(&mut features);
            let mut params = vk::PhysicalDeviceShaderDrawParametersFeatures::default()
                .shader_draw_parameters(true);
            let info = if parameters {
                info.push_next(&mut params)
            } else {
                info
            };
            // SAFETY: the checked physical device owns family zero. Each
            // workload waits for completion before reading or destroying BOs.
            unsafe {
                let device = b.instance.create_device(b.physical, &info, None).unwrap();
                run(&device, dynamic, b.coherent);
                device.device_wait_idle().unwrap();
                device.destroy_device(None);
            }
        }
    });
}

#[test]
#[ignore = "requires the staged ICD, explicit G31 render node and offscreen GPU work"]
fn packaged_draw() {
    graphics(|d, dynamic, mask| {
        draw::exercise(d, dynamic, true, mask);
        eprintln!("G31 Vulkan draw dynamic={dynamic} verified 128 pixels");
    })
}

fn compute(dynamic: bool, mode: Mode) {
    check(|b| {
        assert_ne!(b.coherent & 1, 0);
        let queue = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
        let mut indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default()
            .descriptor_binding_storage_buffer_update_after_bind(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue)
            .push_next(&mut indexing);
        // SAFETY: keep this loader's function table active through all
        // callbacks. compute_case compares the full buffer and destroys
        // its own logical device, including on the indirect path.
        let device = unsafe { b.instance.create_device(b.physical, &info, None) }.unwrap();
        assert!(
            LOADER
                .replace(Some(b.instance.fp_v1_0().get_device_proc_addr))
                .is_none()
        );
        compute_case(device.handle(), dynamic, true, mode, None);
        LOADER.set(None);
        eprintln!("G31 Vulkan compute verified all 256 bytes");
    })
}

macro_rules! compute_test {
    ($name:ident, $dynamic:literal, $mode:ident) => {
        #[test]
        #[ignore = "requires the staged ICD, explicit G31 render node and offscreen GPU work"]
        fn $name() {
            compute($dynamic, Mode::$mode)
        }
    };
}
compute_test!(packaged_compute_scalar, false, Scalar);
compute_test!(packaged_compute_scalar_dynamic, true, Scalar);
compute_test!(packaged_compute_direct, false, Direct);
compute_test!(packaged_compute_direct_dynamic, true, Direct);
compute_test!(packaged_compute_indirect, false, Indirect);
compute_test!(packaged_compute_indirect_dynamic, true, Indirect);
#[test]
#[ignore = "checks partial loads, scissored draws, clears and resolves through the staged ICD"]
fn packaged_partial_area() {
    graphics(|d, dynamic, mask| {
        for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM] {
            for multi in [false, true] {
                use draw::msaa::ClipCase::*;
                draw::msaa::exercise_attachments(d, dynamic, format, multi, true, mask, Both);
                if multi {
                    for axis in [Horizontal, Vertical] {
                        draw::msaa::exercise_attachments(
                            d, dynamic, format, multi, true, mask, axis,
                        );
                    }
                }
            }
        }
        eprintln!(
            "G31 Vulkan partial renderArea dynamic={dynamic} verified RGBA8/BGRA8 1x/4x replay and guards"
        );
    })
}
#[test]
#[ignore = "submits in-pass rectangle clears and checks all pixels and guards through the staged ICD"]
fn packaged_clear_attachments() {
    graphics(|d, dynamic, mask| {
        for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM] {
            for multi in [false, true] {
                draw::msaa::exercise_attachments(
                    d,
                    dynamic,
                    format,
                    multi,
                    true,
                    mask,
                    draw::msaa::ClipCase::Full,
                );
            }
        }
        eprintln!(
            "G31 Vulkan vkCmdClearAttachments dynamic={dynamic} verified RGBA8/BGRA8 1x/4x replay and guards"
        );
    })
}

#[test]
#[ignore = "requires the staged ICD, explicit G31 render node and offscreen GPU work"]
fn packaged_resolve() {
    graphics(|d, dynamic, mask| {
        for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM] {
            for mode in [draw::msaa::Mode::Attachment, draw::msaa::Mode::Regions] {
                draw::msaa::exercise(d, dynamic, format, mode, true, mask);
            }
        }
        eprintln!("G31 Vulkan resolve dynamic={dynamic} verified both orders and modes");
    })
}

#[test]
#[ignore = "requires the staged ICD, explicit G31 render node and offscreen GPU work"]
fn packaged_sampling() {
    graphics(|d, dynamic, mask| {
        for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM] {
            draw::sampled::exercise(d, dynamic, format, true, mask);
            draw::sampled::blit(d, dynamic, format, true, mask);
        }
        eprintln!("G31 Vulkan sampling dynamic={dynamic} verified two formats with draw and blit");
    })
}

#[test]
#[ignore = "samples indexed, scissored partial draws through the staged ICD"]
fn packaged_partial_sampled() {
    graphics_with_parameters(true, |d, dynamic, mask| {
        for (format, label) in [
            (vk::Format::R8G8B8A8_UNORM, "RGBA8"),
            (vk::Format::B8G8R8A8_UNORM, "BGRA8"),
        ] {
            draw::sampled::partial(d, dynamic, format, true, mask);
            eprintln!(
                "G31 Vulkan partial indexed sampler dynamic={dynamic}, format={label}, A/B/A pixels and guards verified"
            );
        }
    })
}

#[test]
#[ignore = "submits hardware timestamp markers, draws and pixel readbacks through a staged ICD"]
fn packaged_timestamps() {
    check(|b| {
        // SAFETY: the instance and device outlive the queries and their fences.
        unsafe {
            let family = b
                .instance
                .get_physical_device_queue_family_properties(b.physical)[0];
            let bits = family.timestamp_valid_bits;
            assert!(
                (36..=64).contains(&bits),
                "missing graphics timestamp counter"
            );
            let flags = vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0]);
            let mut features = vk::PhysicalDeviceVulkan13Features::default()
                .synchronization2(true)
                .dynamic_rendering(true);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&flags))
                .push_next(&mut features);
            let d = b.instance.create_device(b.physical, &info, None).unwrap();
            for dynamic in [false, true] {
                draw::timed(&d, dynamic, true, b.coherent, bits);
                eprintln!(
                    "G31 Vulkan timestamps bits={bits} dynamic={dynamic} verified six queries and pixels"
                );
            }
            d.destroy_device(None);
        }
    });
}

#[test]
#[ignore = "submits strided indexed draws through the staged hardware ICD"]
fn packaged_indexed() {
    check(|b| {
        // SAFETY: each fresh device is destroyed by the shared readback workload.
        unsafe {
            let bits = b
                .instance
                .get_physical_device_queue_family_properties(b.physical)[0]
                .timestamp_valid_bits;
            draw::direct::indexed::readback_indices("G31 hardware", b.coherent, bits, |info| {
                b.instance.create_device(b.physical, info, None).unwrap()
            });
        }
    });
}

#[test]
#[ignore = "submits the storage producer without a graphics consumer"]
fn packaged_producer() {
    check(|b| {
        let queue = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
        let mut flags = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue)
            .push_next(&mut flags);
        // SAFETY: the device stays alive until all guarded readbacks finish.
        unsafe {
            let d = b.instance.create_device(b.physical, &info, None).unwrap();
            let alignment = b
                .instance
                .get_physical_device_properties(b.physical)
                .limits
                .min_storage_buffer_offset_alignment;
            draw::direct::indexed::indirect::producer_only(&d, b.coherent, alignment);
            d.destroy_device(None);
        }
        eprintln!("G31 Vulkan producer verified 18 replays of 80 words and allocation guards");
    });
}

#[test]
#[ignore = "submits GPU-generated indirect draws through the staged hardware ICD"]
fn packaged_indirect_draw() {
    check(|b| {
        draw::direct::indexed::indirect::readback(b.instance, b.physical, "G31 hardware", true)
    });
}

#[test]
#[ignore = "submits compressed texture sampling through the staged hardware ICD"]
fn packaged_block_sampling() {
    check(|b| {
        // SAFETY: each sampled image has a declared format and the
        // reference workload waits on its own queue before inspecting it.
        unsafe {
            let supported = b.instance.get_physical_device_features(b.physical);
            assert_eq!(supported.texture_compression_etc2, vk::TRUE);
            assert_eq!(supported.texture_compression_astc_ldr, vk::TRUE);
            let features = vk::PhysicalDeviceFeatures::default()
                .texture_compression_etc2(true)
                .texture_compression_astc_ldr(true)
                .texture_compression_bc(supported.texture_compression_bc != 0);
            let queue = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
            for dynamic in [false, true] {
                let mut flags = vk::PhysicalDeviceVulkan13Features::default()
                    .synchronization2(true)
                    .dynamic_rendering(dynamic);
                let info = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queue)
                    .enabled_features(&features)
                    .push_next(&mut flags);
                let device = b.instance.create_device(b.physical, &info, None).unwrap();
                let mut count = 0;
                for format in draw::sampled::formats() {
                    if format.as_raw() < vk::Format::BC1_RGB_UNORM_BLOCK.as_raw() {
                        continue;
                    }
                    eprintln!(
                        "G31 Vulkan sampling dynamic={dynamic} format={}",
                        format.as_raw()
                    );
                    draw::sampled::exercise(&device, dynamic, format, true, b.coherent);
                    draw::sampled::blit(&device, dynamic, format, true, b.coherent);
                    count += 1;
                }
                assert_eq!(count, 50);
                device.destroy_device(None);
                eprintln!(
                    "G31 Vulkan compressed textures verified {count} formats, dynamic={dynamic}"
                );
            }
        }
    });
}
