//! Run the same descriptor requests and actual indexed shader through a
//! separate software ICD with Khronos validation enabled.
use super::*;
use uniform::Mode;
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "real GPU work requires G31_DIAGNOSTIC=1 and G31_RENDER_NODE"]
fn hardware_uniform_readback() {
    let p = crate::physical::diagnostic().expect("select a real G31 device");
    let handle = vk::PhysicalDevice::from_raw(ptr::from_ref(&p).expose_provenance() as u64);
    let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
        .inline_uniform_block(true)
        .descriptor_binding_inline_uniform_block_update_after_bind(true)
        .synchronization2(true);
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
        .descriptor_binding_uniform_buffer_update_after_bind(true);
    let queue = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
    let info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue)
        .push_next(&mut features12)
        .push_next(&mut features13);
    // SAFETY: the diagnostic physical device owns the single coherent type
    // and queue. Keep it alive until all seven cases and both waits finish.
    unsafe {
        let mut d = vk::Device::null();
        assert_eq!(
            open(handle, &info, ptr::null(), &mut d),
            vk::Result::SUCCESS
        );
        let device = ash::Device::load_with(
            |name| proc_addr(d, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            d,
        );
        for mode in uniform::MODES {
            uniform::exercise(&device, 1, 4, 4, mode, false, false);
        }
        device.destroy_device(None);
    }
}

const NAME: &str = "device::tests::uniform_reference::software_uniform_reference";
#[test]
#[ignore = "requires an explicit Lavapipe manifest and Khronos validation layer"]
fn software_uniform_reference() {
    draw::reference::reference(NAME, &[], |_, instance, p, _| {
        // SAFETY: the isolated harness owns this device and the loader.
        unsafe {
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            instance.get_physical_device_features2(
                p,
                &mut vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut f12)
                    .push_next(&mut f13),
            );
            let mut limits = vk::PhysicalDeviceVulkan13Properties::default();
            let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut limits);
            instance.get_physical_device_properties2(p, &mut props);
            let limits0 = props.properties.limits;
            assert_eq!(f13.inline_uniform_block, 1);
            assert!(
                limits.max_inline_uniform_block_size >= 256
                    && limits.max_inline_uniform_total_size >= 256
            );
            let late_inline = f13.descriptor_binding_inline_uniform_block_update_after_bind != 0;
            let late_ubo = f12.descriptor_binding_uniform_buffer_update_after_bind != 0;
            let mut needed13 = vk::PhysicalDeviceVulkan13Features::default()
                .inline_uniform_block(true)
                .descriptor_binding_inline_uniform_block_update_after_bind(late_inline)
                .synchronization2(true);
            let mut needed12 = vk::PhysicalDeviceVulkan12Features::default()
                .descriptor_binding_uniform_buffer_update_after_bind(late_ubo);
            let types = instance.get_physical_device_memory_properties(p);
            let need =
                vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
            let coherent = types.memory_types[..types.memory_type_count as usize]
                .iter()
                .enumerate()
                .filter(|(_, t)| t.property_flags.contains(need))
                .fold(0, |mask, (i, _)| mask | 1 << i);
            let q = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&q)
                .push_next(&mut needed12)
                .push_next(&mut needed13);
            let d = instance.create_device(p, &info, None).unwrap();
            for mode in uniform::MODES {
                if mode == Mode::InlineLate && !late_inline || mode == Mode::UboLate && !late_ubo {
                    eprintln!("software {mode:?} skipped unsupported update-after-bind");
                    continue;
                }
                uniform::exercise(
                    &d,
                    coherent,
                    limits0.min_uniform_buffer_offset_alignment,
                    limits0.min_storage_buffer_offset_alignment,
                    mode,
                    false,
                    true,
                );
                eprintln!("software {mode:?} uniform readback and guards verified");
            }
            d.destroy_device(None);
        }
    });
}
