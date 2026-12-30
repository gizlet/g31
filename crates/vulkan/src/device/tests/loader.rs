//! Direct-driver-loading exercises the real system loader in a child process.
//! Only the final allocation, map and submit callbacks are intercepted. The
//! shared-secondary case models a producer on private BOs at this boundary.
use super::*;
use g31_abi::{Api, Compute, ComputeUniforms, Handle as Token};
use std::sync::{
    OnceLock,
    atomic::{AtomicUsize, Ordering},
};

thread_local! {
    static ENABLED:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
}

static LIVE: AtomicUsize = AtomicUsize::new(0);
static LOG: Mutex<Vec<(u64, Vec<u8>)>> = Mutex::new(Vec::new());
type Dispatch = (u64, u32, u64, [u8; 8], u32);
static INDEXED: Mutex<Vec<Dispatch>> = Mutex::new(Vec::new());
static COMMANDS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
mod atomic;
mod ballots;
mod compute_cases;
mod graphics;
mod indirect;
mod jm;
mod ordering;
mod pointers;
mod robust;
mod subgroups;
mod timestamp;
mod transfer;
mod uniforms;
mod workgroup;

unsafe extern "C" fn create_bo(_: Token, size: u32) -> Token {
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(vec![0u8; size as usize])).cast()
}
unsafe extern "C" fn destroy_bo(ptr: Token) {
    unsafe { drop(Box::from_raw(ptr.cast::<Vec<u8>>())) };
    LIVE.fetch_sub(1, Ordering::SeqCst);
}
unsafe extern "C" fn map(ptr: Token, offset: u64, bytes: usize) -> *mut u8 {
    indirect::mapped();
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
unsafe extern "C" fn read_dispatch(_: Token, _: Token, _: u64, _: *mut u32) -> bool {
    // A fallback to the legacy host read must fail even on the BDA path.
    indirect::unexpected_read();
    false
}
unsafe extern "C" fn submit_1d(
    _: Token,
    kernel: Token,
    input: *const u8,
    bytes: usize,
    buffer: Token,
    offset: u64,
    groups: u32,
    range: u64,
) -> Token {
    if kernel.is_null() || buffer.is_null() || input.is_null() || bytes != 8 {
        return ptr::null_mut();
    }
    let mut local = 0;
    let mut indexed = 0;
    // SAFETY: pipeline owners keep a real compiled token and push snapshot.
    if !unsafe { ((*((core().compute)())).grid)(kernel, &mut local, &mut indexed) }
        || !(1..=64).contains(&local)
        || indexed != 1
    {
        return ptr::null_mut();
    }
    let push = unsafe { input.cast::<[u8; 8]>().read_unaligned() };
    compute_cases::specs::submit(kernel);
    INDEXED
        .lock()
        .unwrap()
        .push((offset, groups, range, push, local));
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}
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
    let done = std::mem::replace(observed, true);
    if let Some(status) = jm::poll(ptr, done).or_else(|| indirect::poll(ptr, done)) {
        return status;
    }
    if done {
        timestamp::completed(ptr);
    }
    i32::from(done)
}
unsafe extern "C" fn destroy_fence(ptr: Token) {
    unsafe { drop(Box::from_raw(ptr.cast::<bool>())) };
    LIVE.fetch_sub(1, Ordering::SeqCst);
}

fn core() -> &'static Api {
    unsafe { g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::ATOMIC_FEATURES) }.unwrap()
}

unsafe extern "C" fn read_uniform(_: Token, ptr: Token, offset: u64, out: *mut u32) -> bool {
    if ptr.is_null() || out.is_null() || !offset.is_multiple_of(4) {
        return false;
    }
    // SAFETY: storage belongs to a live fixture allocation.
    let bytes = unsafe { &*ptr.cast::<Vec<u8>>() };
    let Some(value) = bytes
        .get(offset as usize..)
        .and_then(|s| s.first_chunk::<4>())
    else {
        return false;
    };
    robust::uniform_read(offset);
    let word = uniforms::read(ptr, offset, *value);
    unsafe { out.write_unaligned(word) };
    true
}
extern "C" fn table() -> *const Compute {
    unsafe extern "C" fn limit(_: Token) -> u32 {
        64
    }
    static COMPUTE: OnceLock<g31_abi::ComputeAtomic> = OnceLock::new();
    ptr::from_ref(COMPUTE.get_or_init(|| {
        let ext = unsafe { core().compute_uniforms().unwrap() };
        let api = &ext.base;
        let base = g31_abi::ComputeIndirect {
            standard: indirect::submit::<0>,
            visibility: indirect::submit::<1>,
            subgroup: indirect::submit::<2>,
            ballot: indirect::submit::<3>,
            dot: indirect::submit::<4>,
            workgroup: indirect::submit::<5>,
            address: pointers::submit_indirect,
            base: g31_abi::ComputeTimestamp {
                timestamp_info: timestamp::info,
                write_timestamp: timestamp::write,
                read_timestamp: timestamp::read,
                destroy_timestamp: timestamp::destroy,
                base: g31_abi::ComputeWorkgroup {
                    workgroup_limit: limit,
                    compile_workgroup: workgroup::compile,
                    destroy_workgroup: workgroup::destroy,
                    submit_workgroup: workgroup::submit,
                    base: g31_abi::ComputeRobust {
                        standard: robust::submit::<0>,
                        visibility: robust::submit::<1>,
                        subgroup: robust::submit::<2>,
                        ballot: robust::submit::<3>,
                        dot: robust::submit::<4>,
                        uniform_block: unsafe { core().compute_robust().unwrap().uniform_block },
                        base: g31_abi::ComputeDot {
                            compile_dot: compute_cases::compile,
                            destroy_dot: compute_cases::destroy,
                            submit_dot: compute_cases::submit,
                            base: g31_abi::ComputeLayout {
                                compile_layout: compute_cases::specs::compile,
                                base: g31_abi::ComputeBallot {
                                    compile_ballot: ballots::compile,
                                    destroy_ballot: ballots::destroy,
                                    submit_ballot: ballots::submit,
                                    base: g31_abi::ComputeSubgroup {
                                        compile_subgroup: subgroups::compile,
                                        destroy_subgroup: subgroups::destroy,
                                        submit_subgroup: subgroups::submit,
                                        base: g31_abi::ComputeVisibility {
                                            compile_visibility: ordering::compile,
                                            destroy_visibility: ordering::destroy,
                                            submit_visibility: ordering::submit,
                                            base: g31_abi::ComputeAddress {
                                                buffer_address: pointers::va,
                                                compile_address: pointers::compile,
                                                destroy_address: pointers::destroy,
                                                submit_address: pointers::submit,
                                                base: ComputeUniforms {
                                                    uniforms: ext.uniforms,
                                                    read_uniform,
                                                    base: Compute {
                                                        compile: api.compile,
                                                        reflect: api.reflect,
                                                        destroy: api.destroy,
                                                        submit,
                                                        map,
                                                        unmap,
                                                        gpu_id: api.gpu_id,
                                                        grid: api.grid,
                                                        submit_1d,
                                                        read_dispatch,
                                                    },
                                                },
                                            },
                                        },
                                    },
                                },
                            },
                        },
                    },
                },
            },
        };
        g31_abi::ComputeAtomic {
            base,
            compile_atomic: atomic::compile,
            submit_atomic: atomic::submit,
            submit_atomic_indirect: atomic::submit_indirect,
            destroy_atomic: atomic::destroy,
        }
    }))
    .cast()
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
            // The host provider ends at ComputeAtomic.
            header: g31_abi::Header {
                features: original.header.features
                    & !(g31_abi::COMPUTE_SCATTER | g31_abi::GRAPHICS_VK),
                ..original.header
            },
            create: create_bo,
            destroy: destroy_bo,
            compute: table,
            transfer_buffer: transfer::capture,
            graphics: graphics::table,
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    All,
    Compute,
    Attachments,
    Draw,
    Indirect,
}

macro_rules! loader_test {
    ($name:ident, $part:ident) => {
        #[test]
        #[ignore = "requires a system Vulkan loader with VK_LUNARG_direct_driver_loading"]
        fn $name() {
            run_loader(
                concat!("device::tests::loader::", stringify!($name)),
                Part::$part,
            );
        }
    };
}

// Keep the full sequence for manual reproduction, including all shared
// callback state. CI runs each independently bounded fixture below.
loader_test!(loader_vk04_submit, All);
loader_test!(loader_vk04_compute, Compute);
loader_test!(loader_vk04_attachments, Attachments);
loader_test!(loader_vk04_draw, Draw);
loader_test!(loader_vk04_indirect, Indirect);

fn run_loader(test: &str, part: Part) {
    // Prevent probing installed ICDs even when an old loader does not
    // recognize direct loading. Isolate loader configuration from other tests.
    if std::env::var("G31_VK04_TEST_CHILD").as_deref() != Ok(test) {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", test, "--nocapture"])
            .env("G31_VK04_TEST_CHILD", test)
            .env_remove("G31_DIAGNOSTIC")
            .env_remove("G31_RENDER_NODE")
            .env_remove("VK_INSTANCE_LAYERS")
            .env_remove("VK_ADD_DRIVER_FILES")
            .env("VK_LOADER_LAYERS_DISABLE", "~implicit~")
            .env("VK_DRIVER_FILES", "/nonexistent-g31-test-manifest.json")
            .env("VK_ICD_FILENAMES", "/nonexistent-g31-test-manifest.json")
            .status()
            .unwrap();
        assert!(status.success(), "{test} child exited with {status}");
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
        assert_eq!(props.limits.max_compute_work_group_count, [65535, 1, 1]);
        assert_eq!(props.limits.max_compute_work_group_size, [64, 1, 1]);
        assert_eq!(props.limits.max_compute_work_group_invocations, 64);
        assert_eq!(props.limits.max_compute_shared_memory_size, 256);
        assert_eq!(props.limits.max_draw_indexed_index_value, 0x00ff_ffff);
        assert_eq!(props.limits.max_draw_indirect_count, 65535);
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(0)
            .queue_priorities(&[1.0])];
        // Resolve the structured queries through libvulkan, including
        // the loader's physical-device wrapping and dispatch.
        let get_features2 = symbol!(
            c"vkGetPhysicalDeviceFeatures2",
            PFN_vkGetPhysicalDeviceFeatures2
        );
        let mut legacy = vk::PhysicalDeviceFeatures::default().texture_compression_bc(true);
        symbol!(
            c"vkGetPhysicalDeviceFeatures",
            PFN_vkGetPhysicalDeviceFeatures
        )(physical, &mut legacy);
        assert_eq!(
            (
                legacy.multi_draw_indirect,
                legacy.draw_indirect_first_instance
            ),
            (1, 1)
        );
        assert_eq!(
            (
                legacy.texture_compression_etc2,
                legacy.texture_compression_astc_ldr,
                legacy.texture_compression_bc
            ),
            (1, 1, 0)
        );
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut draw = vk::PhysicalDeviceShaderDrawParametersFeatures::default();
        get_features2(
            physical,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut v11),
        );
        get_features2(
            physical,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut draw),
        );
        assert_eq!(
            (v11.shader_draw_parameters, draw.shader_draw_parameters),
            (1, 1)
        );
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f12)
            .push_next(&mut f13);
        get_features2(physical, &mut features);
        assert_eq!(features.features.texture_compression_etc2, 1);
        assert_eq!(
            (
                features.features.multi_draw_indirect,
                features.features.draw_indirect_first_instance
            ),
            (1, 1)
        );
        assert_eq!(features.features.texture_compression_astc_ldr, 1);
        assert_eq!(features.features.texture_compression_bc, 0);
        assert_eq!(f12.draw_indirect_count, 1);
        assert_eq!(f12.descriptor_binding_sampled_image_update_after_bind, 1);
        assert_eq!(f12.timeline_semaphore, 1);
        let mut single = vk::PhysicalDeviceImagelessFramebufferFeatures::default();
        get_features2(
            physical,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut single),
        );
        assert_eq!(
            (f12.imageless_framebuffer, single.imageless_framebuffer),
            (1, 1)
        );
        assert_eq!(f12.descriptor_binding_storage_buffer_update_after_bind, 1);
        assert_eq!(f12.vulkan_memory_model, 1);
        assert_eq!(f12.vulkan_memory_model_device_scope, 1);
        assert_eq!(f12.vulkan_memory_model_availability_visibility_chains, 0);
        let mut model = vk::PhysicalDeviceVulkanMemoryModelFeatures::default()
            .vulkan_memory_model_availability_visibility_chains(true);
        get_features2(
            physical,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut model),
        );
        assert_eq!(
            (
                model.vulkan_memory_model,
                model.vulkan_memory_model_device_scope,
                model.vulkan_memory_model_availability_visibility_chains
            ),
            (1, 1, 0)
        );
        assert_eq!(f12.buffer_device_address, 1);
        assert_eq!(f12.buffer_device_address_capture_replay, 0);
        assert_eq!(f12.buffer_device_address_multi_device, 0);
        let mut single = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        get_features2(
            physical,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut single),
        );
        assert_eq!(
            (
                single.buffer_device_address,
                single.buffer_device_address_capture_replay,
                single.buffer_device_address_multi_device
            ),
            (1, 0, 0)
        );
        assert_eq!(
            (f13.subgroup_size_control, f13.compute_full_subgroups),
            (1, 1)
        );
        assert_eq!(
            (
                f12.uniform_buffer_standard_layout,
                f13.shader_integer_dot_product
            ),
            (1, 1)
        );
        assert_eq!(f13.inline_uniform_block, 1);
        assert_eq!(
            f13.descriptor_binding_inline_uniform_block_update_after_bind,
            1
        );
        assert_eq!(f12.descriptor_binding_uniform_buffer_update_after_bind, 1);
        assert_eq!(f13.private_data, 1);
        assert_eq!(f13.maintenance4, 1);
        assert_eq!(f13.pipeline_creation_cache_control, 1);
        assert_eq!(f13.synchronization2, 1);
        assert_eq!(f13.dynamic_rendering, 1);
        let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut v12)
            .push_next(&mut v13);
        symbol!(
            c"vkGetPhysicalDeviceProperties2",
            PFN_vkGetPhysicalDeviceProperties2
        )(physical, &mut p);
        assert_eq!(p.properties.api_version, 0);
        assert_eq!(v12.max_timeline_semaphore_value_difference, u64::MAX);
        assert_eq!(v13.max_buffer_size, 1 << 20);
        assert_eq!(v13.max_inline_uniform_block_size, 256);
        assert_eq!(v13.max_inline_uniform_total_size, 1024);
        assert_eq!(v13.max_descriptor_set_inline_uniform_blocks, 4);
        assert_eq!(
            v13.max_per_stage_descriptor_update_after_bind_inline_uniform_blocks,
            4
        );
        assert_eq!(v12.max_descriptor_set_update_after_bind_uniform_buffers, 12);
        assert_eq!(props.limits.min_uniform_buffer_offset_alignment, 4);
        assert_eq!(props.limits.max_uniform_buffer_range, 16384);
        let mut inline = vk::PhysicalDeviceInlineUniformBlockProperties::default();
        symbol!(
            c"vkGetPhysicalDeviceProperties2",
            PFN_vkGetPhysicalDeviceProperties2
        )(
            physical,
            &mut vk::PhysicalDeviceProperties2::default().push_next(&mut inline),
        );
        assert_eq!(
            inline.max_inline_uniform_block_size,
            v13.max_inline_uniform_block_size
        );
        assert_eq!(
            inline.max_descriptor_set_update_after_bind_inline_uniform_blocks,
            4
        );
        let mut heaps = vk::PhysicalDeviceMemoryProperties2::default();
        symbol!(
            c"vkGetPhysicalDeviceMemoryProperties2",
            PFN_vkGetPhysicalDeviceMemoryProperties2
        )(physical, &mut heaps);
        assert_eq!(
            heaps.memory_properties.memory_heaps[0].size,
            v13.max_buffer_size
        );
        let groups = symbol!(
            c"vkGetPhysicalDeviceQueueFamilyProperties2",
            PFN_vkGetPhysicalDeviceQueueFamilyProperties2
        );
        let mut n = 0;
        groups(physical, &mut n, ptr::null_mut());
        assert_eq!(n, 1);
        let mut family = vk::QueueFamilyProperties2::default();
        groups(physical, &mut n, &mut family);
        let q = family.queue_family_properties;
        assert_eq!(q.queue_count, 1);
        assert!(
            q.queue_flags
                == (vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER | vk::QueueFlags::GRAPHICS)
        );
        let mut props3 = vk::FormatProperties3::default()
            .buffer_features(vk::FormatFeatureFlags2::STORAGE_TEXEL_BUFFER);
        let mut format = vk::FormatProperties2::default().push_next(&mut props3);
        symbol!(
            c"vkGetPhysicalDeviceFormatProperties2",
            PFN_vkGetPhysicalDeviceFormatProperties2
        )(physical, vk::Format::R8G8B8A8_UNORM, &mut format);
        assert!(
            format.format_properties.optimal_tiling_features
                == vk::FormatFeatureFlags::COLOR_ATTACHMENT
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
                    | vk::FormatFeatureFlags::BLIT_SRC
                    | vk::FormatFeatureFlags::BLIT_DST
                    | vk::FormatFeatureFlags::TRANSFER_SRC
                    | vk::FormatFeatureFlags::TRANSFER_DST
        );
        assert!(
            props.limits.framebuffer_color_sample_counts
                == vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4
        );
        assert!(
            format.format_properties.linear_tiling_features.contains(
                vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST
            )
        );
        assert!(
            props3
                .linear_tiling_features
                .contains(vk::FormatFeatureFlags2::TRANSFER_DST)
        );
        assert!(props3.buffer_features.is_empty());
        assert!(
            props3.optimal_tiling_features
                == vk::FormatFeatureFlags2::COLOR_ATTACHMENT
                    | vk::FormatFeatureFlags2::SAMPLED_IMAGE
                    | vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR
                    | vk::FormatFeatureFlags2::BLIT_SRC
                    | vk::FormatFeatureFlags2::BLIT_DST
                    | vk::FormatFeatureFlags2::TRANSFER_SRC
                    | vk::FormatFeatureFlags2::TRANSFER_DST
        );
        let inspect = symbol!(
            c"vkGetPhysicalDeviceImageFormatProperties2",
            PFN_vkGetPhysicalDeviceImageFormatProperties2
        );
        let legacy_format = symbol!(
            c"vkGetPhysicalDeviceFormatProperties",
            PFN_vkGetPhysicalDeviceFormatProperties
        );
        let query_format = symbol!(
            c"vkGetPhysicalDeviceFormatProperties2",
            PFN_vkGetPhysicalDeviceFormatProperties2
        );
        // Check every combination offered to the workload, including the
        // four gaps in the BC enum range, through the system loader.
        for fmt in super::draw::sampled::formats()
            .into_iter()
            .chain((143..=146).map(vk::Format::from_raw))
        {
            use vk::{FormatFeatureFlags as Mask, ImageUsageFlags as U};
            let raw = fmt.as_raw();
            let gap = (143..=146).contains(&raw);
            let mut flags = Mask::TRANSFER_SRC
                | Mask::TRANSFER_DST
                | Mask::BLIT_SRC
                | Mask::SAMPLED_IMAGE
                | Mask::SAMPLED_IMAGE_FILTER_LINEAR;
            if matches!(raw, 37 | 44) {
                flags |= Mask::BLIT_DST | Mask::COLOR_ATTACHMENT;
            }
            if gap {
                flags = Mask::empty();
            }
            let mut old = vk::FormatProperties::default();
            legacy_format(physical, fmt, &mut old);
            let mut wide = vk::FormatProperties3::default();
            let mut pair = vk::FormatProperties2::default().push_next(&mut wide);
            query_format(physical, fmt, &mut pair);
            assert!(old.optimal_tiling_features == flags, "legacy format {raw}");
            assert!(
                pair.format_properties.optimal_tiling_features == flags,
                "format2 {raw}"
            );
            assert_eq!(
                wide.optimal_tiling_features.as_raw(),
                u64::from(flags.as_raw()),
                "format3 {raw}"
            );
            let request = vk::PhysicalDeviceImageFormatInfo2::default()
                .format(fmt)
                .ty(vk::ImageType::TYPE_2D)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(U::TRANSFER_SRC | U::TRANSFER_DST | U::SAMPLED);
            let mut image = vk::ImageFormatProperties2::default();
            let result = inspect(physical, &request, &mut image);
            if !gap {
                assert_eq!(result, vk::Result::SUCCESS, "image {raw}");
                assert!(
                    image.image_format_properties.sample_counts == vk::SampleCountFlags::TYPE_1
                );
                assert!(image.image_format_properties.max_mip_levels >= 2);
            } else {
                assert_eq!(result, vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
            }
            if raw >= 131 {
                let unsupported = request.usage(request.usage | U::COLOR_ATTACHMENT);
                assert_eq!(
                    inspect(physical, &unsupported, &mut image),
                    vk::Result::ERROR_FORMAT_NOT_SUPPORTED
                );
            }
        }
        for (tiling, expected) in [
            (
                vk::ImageTiling::OPTIMAL,
                vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4,
            ),
            (vk::ImageTiling::LINEAR, vk::SampleCountFlags::TYPE_1),
        ] {
            let input = vk::PhysicalDeviceImageFormatInfo2::default()
                .format(vk::Format::B8G8R8A8_UNORM)
                .ty(vk::ImageType::TYPE_2D)
                .tiling(tiling)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT);
            let mut out = vk::ImageFormatProperties2::default();
            assert_eq!(inspect(physical, &input, &mut out), vk::Result::SUCCESS);
            assert!(out.image_format_properties.sample_counts == expected);
            assert_eq!(
                out.image_format_properties.max_mip_levels,
                if tiling == vk::ImageTiling::OPTIMAL {
                    // The recorder heap now accommodates a 16,384-wide level.
                    15
                } else {
                    1
                }
            );
        }
        // Creation and format discovery agree about explicit immutable lists.
        for fmt in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM] {
            let formats = [fmt];
            let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
            let request = vk::PhysicalDeviceImageFormatInfo2::default()
                .ty(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
                .push_next(&mut list);
            let mut image = vk::ImageFormatProperties2::default();
            let status = inspect(physical, &request, &mut image);
            if fmt == request.format {
                assert_eq!(status, vk::Result::SUCCESS);
                assert!(
                    image
                        .image_format_properties
                        .sample_counts
                        .contains(vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4)
                );
            } else {
                assert_eq!(status, vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
                assert_eq!(image.image_format_properties.max_resource_size, 0);
            }
        }
        let bad_info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .ty(vk::ImageType::TYPE_2D)
            .usage(vk::ImageUsageFlags::STORAGE);
        let mut out = vk::ImageFormatProperties2::default();
        assert_eq!(
            symbol!(
                c"vkGetPhysicalDeviceImageFormatProperties2",
                PFN_vkGetPhysicalDeviceImageFormatProperties2
            )(physical, &bad_info, &mut out),
            vk::Result::ERROR_FORMAT_NOT_SUPPORTED
        );
        let mut unsupported =
            vk::PhysicalDeviceVulkan13Features::default().robust_image_access(true);
        let mut bad = vk::Device::null();
        let request = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut unsupported);
        assert_eq!(open(physical, &request, ptr::null(), &mut bad), UNSUPPORTED);
        assert_eq!(bad, vk::Device::null());
        let bc = vk::PhysicalDeviceFeatures::default().texture_compression_bc(true);
        let request = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&bc);
        assert_eq!(open(physical, &request, ptr::null(), &mut bad), UNSUPPORTED);
        assert_eq!(bad, vk::Device::null());
        assert_eq!(props.pipeline_cache_uuid, cache::uuid(0, 0));
        let mut transitive = vk::PhysicalDeviceVulkanMemoryModelFeatures::default()
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true)
            .vulkan_memory_model_availability_visibility_chains(true);
        let request = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut transitive);
        assert_eq!(open(physical, &request, ptr::null(), &mut bad), UNSUPPORTED);
        assert_eq!(bad, vk::Device::null());
        let close = || {
            assert_eq!(LIVE.load(Ordering::SeqCst), 0);
            destroy(instance, ptr::null());
            ENABLED.set(false);
            assert_eq!(dlclose(library), 0);
            // Only a child that actually ran its selected test can attest completion.
            eprintln!("G31 loader finished {test}");
        };
        // Compute callbacks from the early workloads are checked together
        // with the final dispatches by indirect::verify. Keep all of them
        // in one process. Graphics cases must leave those counters alone.
        if !matches!(part, Part::All | Part::Compute) {
            draw_workloads(part, physical, gpa, open);
            assert!(LOG.lock().unwrap().is_empty());
            assert!(INDEXED.lock().unwrap().is_empty());
            assert!(COMMANDS.lock().unwrap().is_empty());
            indirect::no_dispatches();
            close();
            return;
        }
        timestamp::exercise(
            physical,
            gpa,
            open,
            get_features2,
            symbol!(
                c"vkGetPhysicalDeviceProperties2",
                PFN_vkGetPhysicalDeviceProperties2
            ),
            groups,
        );
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        workgroup::exercise(physical, gpa, open, get_features2);
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        robust::exercise(
            physical,
            gpa,
            open,
            get_features2,
            symbol!(
                c"vkGetPhysicalDeviceFeatures",
                PFN_vkGetPhysicalDeviceFeatures
            ),
            symbol!(
                c"vkGetPhysicalDeviceProperties2",
                PFN_vkGetPhysicalDeviceProperties2
            ),
        );
        compute_cases::exercise(
            physical,
            gpa,
            open,
            get_features2,
            symbol!(
                c"vkGetPhysicalDeviceProperties2",
                PFN_vkGetPhysicalDeviceProperties2
            ),
        );
        ballots::exercise(
            physical,
            gpa,
            open,
            get_features2,
            symbol!(
                c"vkGetPhysicalDeviceFeatures",
                PFN_vkGetPhysicalDeviceFeatures
            ),
        );
        subgroups::exercise(
            physical,
            gpa,
            open,
            get_features2,
            symbol!(
                c"vkGetPhysicalDeviceProperties2",
                PFN_vkGetPhysicalDeviceProperties2
            ),
        );
        for scope in [false, true] {
            for sync2 in [false, true] {
                let mut model = vk::PhysicalDeviceVulkanMemoryModelFeatures::default()
                    .vulkan_memory_model(true)
                    .vulkan_memory_model_device_scope(scope);
                let mut promoted = vk::PhysicalDeviceVulkan12Features::default()
                    .buffer_device_address(!scope)
                    .vulkan_memory_model(true)
                    .vulkan_memory_model_device_scope(scope);
                let mut sync =
                    vk::PhysicalDeviceSynchronization2Features::default().synchronization2(sync2);
                let info = vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queues)
                    .push_next(&mut sync);
                let info = if sync2 {
                    info.push_next(&mut promoted)
                } else {
                    info.push_next(&mut model)
                };
                let mut handle = vk::Device::null();
                assert_eq!(
                    open(physical, &info, ptr::null(), &mut handle),
                    vk::Result::SUCCESS
                );
                let d = ash::Device::load_with(
                    |n| gpa(handle, n.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
                    handle,
                );
                ordering::exercise(&d, scope, sync2);
                if sync2 && !scope {
                    pointers::pointers(&d, true);
                }
                d.destroy_device(None);
                assert_eq!(LIVE.load(Ordering::SeqCst), 0);
            }
        }
        let mut addr =
            vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true);
        let mut sync = vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut addr)
            .push_next(&mut sync);
        let mut enabled = vk::Device::null();
        assert_eq!(
            open(physical, &info, ptr::null(), &mut enabled),
            vk::Result::SUCCESS
        );
        let api = ash::Device::load_with(
            |n| gpa(enabled, n.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            enabled,
        );
        pointers::exercise(&api);
        api.destroy_device(None);
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        let mut feature = promotion::flags();
        let mut hint =
            vk::DevicePrivateDataCreateInfo::default().private_data_slot_request_count(2);
        let promoted = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut feature)
            .push_next(&mut hint);
        let mut logical = vk::Device::null();
        assert_eq!(
            open(physical, &promoted, ptr::null(), &mut logical),
            vk::Result::SUCCESS
        );
        let device = ash::Device::load_with(
            |n| gpa(logical, n.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            logical,
        );
        promotion::exercise(&device, 1, 4, true);
        graphics::promoted();
        let got = std::mem::take(&mut *INDEXED.lock().unwrap());
        let values = promotion::PARAMS
            .map(u32::to_ne_bytes)
            .as_flattened()
            .try_into()
            .unwrap();
        assert_eq!(
            got,
            promotion::SIZES.map(|local| (
                320,
                promotion::GROUPS,
                u64::from(local * promotion::GROUPS * 4),
                values,
                local
            ))
        );
        device.destroy_device(None);
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        let mut i13 = vk::PhysicalDeviceInlineUniformBlockFeatures::default()
            .inline_uniform_block(true)
            .descriptor_binding_inline_uniform_block_update_after_bind(true);
        let mut i12 = vk::PhysicalDeviceDescriptorIndexingFeatures::default()
            .descriptor_binding_uniform_buffer_update_after_bind(true);
        let mut sync = vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut sync)
            .push_next(&mut i12)
            .push_next(&mut i13);
        let mut uniform_device = vk::Device::null();
        assert_eq!(
            open(physical, &info, ptr::null(), &mut uniform_device),
            vk::Result::SUCCESS
        );
        uniforms::exercise(uniform_device, gpa);
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        let mut tt = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let mut ss = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let request = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut tt)
            .push_next(&mut ss);
        let mut dev = vk::Device::null();
        assert_eq!(
            open(physical, &request, ptr::null(), &mut dev),
            vk::Result::SUCCESS
        );
        transfer::exercise(dev, gpa);
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        if part == Part::All {
            draw_workloads(part, physical, gpa, open);
        }
        for (dynamic, mode, bad_count) in CASES.map(|(d, m)| (d, m, None)).into_iter().chain([
            (false, Mode::Indirect, Some(4)),
            (true, Mode::Indirect, Some(65536)),
        ]) {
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
            compute_case(device, dynamic, false, mode, bad_count);
            LOADER.set(None);
            assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        }
        let push = vec![91, 0, 0, 0, 37, 0, 0, 0, 12, 0, 0, 0];
        assert_eq!(*LOG.lock().unwrap(), [(52, push.clone()), (44, push)]);
        let values = [91, 0, 0, 0, 37, 0, 0, 0];
        assert_eq!(
            *INDEXED.lock().unwrap(),
            [52, 44, 52, 44].map(|offset| (offset, 3, 84, values, 7))
        );
        assert_eq!(*COMMANDS.lock().unwrap(), [136, 148, 136, 148, 136, 136]);
        indirect::verify(physical, gpa, open);
        close();
    }
}

unsafe fn draw_workloads(
    part: Part,
    physical: vk::PhysicalDevice,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    open: vk::PFN_vkCreateDevice,
) {
    // SAFETY: the caller keeps the exclusive loader and instance live.
    // Each suite destroys all devices before the next suite may start.
    unsafe {
        if matches!(part, Part::All | Part::Attachments) {
            attachments(physical, gpa, open);
        }
        if matches!(part, Part::All | Part::Draw) {
            draws(physical, gpa, open);
        }
        if matches!(part, Part::All | Part::Indirect) {
            graphics::indirect::exercise(physical, gpa, open);
        }
    }
}

unsafe fn attachments(
    physical: vk::PhysicalDevice,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    open: vk::PFN_vkCreateDevice,
) {
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(0)
        .queue_priorities(&[1.0])];
    // SAFETY: each device borrows the same loader and queue family.
    unsafe {
        for dynamic in [false, true] {
            let mut flags = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(dynamic)
                .synchronization2(true);
            let mut d = vk::Device::null();
            let base = vk::PhysicalDeviceFeatures::default()
                .texture_compression_etc2(true)
                .texture_compression_astc_ldr(true);
            let mut indexing = vk::PhysicalDeviceDescriptorIndexingFeatures::default()
                .descriptor_binding_sampled_image_update_after_bind(true);
            let mut params = vk::PhysicalDeviceShaderDrawParametersFeatures::default()
                .shader_draw_parameters(true);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_features(&base)
                .push_next(&mut params)
                .push_next(&mut indexing)
                .push_next(&mut flags);
            assert_eq!(
                open(physical, &info, ptr::null(), &mut d),
                vk::Result::SUCCESS
            );
            graphics::exercise(d, gpa, dynamic);
            assert_eq!(LIVE.load(Ordering::SeqCst), 0);
            let base = vk::PhysicalDeviceFeatures::default().robust_buffer_access(true);
            let mut flags = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(dynamic)
                .synchronization2(true);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_features(&base)
                .push_next(&mut flags);
            let mut handle = vk::Device::null();
            assert_eq!(
                open(physical, &info, ptr::null(), &mut handle),
                vk::Result::SUCCESS
            );
            graphics::robust::exercise(handle, gpa, dynamic);
            let api = ash::Device::load_with(
                |name| gpa(handle, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
                handle,
            );
            api.destroy_device(None);
            assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        }
        {
            let mut f = vk::PhysicalDeviceVulkan12Features::default().imageless_framebuffer(true);
            let mut sync =
                vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
            let request = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .push_next(&mut f)
                .push_next(&mut sync);
            let mut handle = vk::Device::null();
            assert_eq!(
                open(physical, &request, ptr::null(), &mut handle),
                vk::Result::SUCCESS
            );
            graphics::imageless::exercise(handle, gpa);
            let api = ash::Device::load_with(
                |name| gpa(handle, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
                handle,
            );
            api.destroy_device(None);
            assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        }
    }
}

unsafe fn draws(
    physical: vk::PhysicalDevice,
    gpa: vk::PFN_vkGetDeviceProcAddr,
    open: vk::PFN_vkCreateDevice,
) {
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(0)
        .queue_priorities(&[1.0])];
    // SAFETY: the shared-secondary replay retains its original device.
    unsafe {
        for enabled in [None, Some(false), Some(true)] {
            let mut single = vk::PhysicalDeviceShaderDrawParametersFeatures::default()
                .shader_draw_parameters(true);
            let mut aggregate =
                vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
            let mut flags = vk::PhysicalDeviceVulkan13Features::default()
                .synchronization2(true)
                .dynamic_rendering(true);
            let mut timeline = vk::PhysicalDeviceVulkan12Features::default()
                .timeline_semaphore(true)
                .draw_indirect_count(enabled == Some(false));
            let base = vk::PhysicalDeviceFeatures::default()
                .draw_indirect_first_instance(enabled == Some(false))
                .robust_buffer_access(enabled == Some(true));
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_features(&base)
                .push_next(&mut timeline)
                .push_next(&mut flags);
            let request = match enabled {
                Some(true) => info.push_next(&mut aggregate),
                Some(false) => info.push_next(&mut single),
                None => info,
            };
            let mut handle = vk::Device::null();
            assert_eq!(
                open(physical, &request, ptr::null(), &mut handle),
                vk::Result::SUCCESS
            );
            match enabled {
                Some(promoted) => graphics::direct::exercise(handle, gpa, promoted),
                None => graphics::direct::disabled(handle, gpa),
            }
            let api = ash::Device::load_with(
                |name| gpa(handle, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
                handle,
            );
            if enabled == Some(false) {
                jm::exercise(&api);
            }
            api.destroy_device(None);
            graphics::direct::released();
            assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        }
    }
}
