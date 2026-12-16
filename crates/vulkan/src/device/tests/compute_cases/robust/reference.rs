use super::*;
const TEST: &str = "device::tests::compute_cases::robust::reference::software_robust_reference";

#[test]
#[ignore = "requires isolated Lavapipe with the Vulkan validation layer"]
fn software_robust_reference() {
    draw::reference::reference(TEST, &[], |_, instance, p, name| unsafe {
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut props = vk::PhysicalDeviceVulkan12Properties::default();
        let mut basic = vk::PhysicalDeviceSubgroupProperties::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut v12);
        instance.get_physical_device_features2(p, &mut features);
        assert_eq!(features.features.robust_buffer_access, 1);
        let mut output = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut props)
            .push_next(&mut basic);
        instance.get_physical_device_properties2(p, &mut output);
        let limits = output.properties.limits;
        let width = basic.subgroup_size;
        let memory = instance.get_physical_device_memory_properties(p);
        let need = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let coherent = memory.memory_types[..memory.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.property_flags.contains(need))
            .fold(0, |m, (i, _)| m | 1 << i);
        let late = props.robust_buffer_access_update_after_bind == 1
            && v12.descriptor_binding_storage_buffer_update_after_bind == 1
            && v12.descriptor_binding_uniform_buffer_update_after_bind == 1;
        modes(late, |dynamic, info| {
            let d = instance.create_device(p, info, None).unwrap();
            let target = Target {
                device: &d,
                coherent,
                uniform_align: limits.min_uniform_buffer_offset_alignment,
                storage_align: limits.min_storage_buffer_offset_alignment,
                recorder: false,
            };
            let counts = exercise(target, dynamic, width, false, late);
            d.destroy_device(None);
            eprintln!(
                "software {name}, robust width={width} dynamic={dynamic} storage={} uniform={} indirect={} late={} storage_alternatives={} uniform_alternatives={} binding guards verified",
                counts.storage,
                counts.uniform,
                counts.indirect,
                counts.late,
                counts.storage_alt,
                counts.uniform_alt
            );
        });
    })
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "real robust buffer work on an explicitly selected G31"]
fn hardware_robust_reference() {
    let p = crate::physical::diagnostic().expect("select an explicit G31 render node");
    let handle = vk::PhysicalDevice::from_raw(ptr::from_ref(&p).expose_provenance() as u64);
    modes(true, |dynamic, info| unsafe {
        let mut device = vk::Device::null();
        assert_eq!(
            open(handle, info, ptr::null(), &mut device),
            vk::Result::SUCCESS
        );
        let d = ash::Device::load_with(
            |name| proc_addr(device, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            device,
        );
        let counts = exercise(Target::diagnostic(&d, false), dynamic, 4, true, true);
        assert_eq!((counts.storage_alt, counts.uniform_alt), (0, 0));
        d.destroy_device(None);
        eprintln!("hardware robust dynamic={dynamic} {counts:?} verified");
    });
}
