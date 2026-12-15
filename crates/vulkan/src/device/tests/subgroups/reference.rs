use super::*;
const TEST: &str = "device::tests::subgroups::reference::software_subgroup_reference";

#[test]
#[ignore = "isolated CPU Vulkan driver with the Khronos validation layer"]
fn software_subgroup_reference() {
    draw::reference::reference(TEST, &[], |_, instance, p, name| unsafe {
        let mut supported = vk::PhysicalDeviceVulkan13Features::default();
        instance.get_physical_device_features2(
            p,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut supported),
        );
        assert_eq!(
            (
                supported.subgroup_size_control,
                supported.compute_full_subgroups,
                supported.maintenance4
            ),
            (1, 1, 1)
        );
        let mut core = vk::PhysicalDeviceVulkan11Properties::default();
        let mut sizes = vk::PhysicalDeviceVulkan13Properties::default();
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut core)
            .push_next(&mut sizes);
        instance.get_physical_device_properties2(p, &mut props);
        let align = props.properties.limits.min_storage_buffer_offset_alignment;
        let width = core.subgroup_size;
        assert!(
            core.subgroup_supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
        );
        assert!(
            core.subgroup_supported_operations
                .contains(vk::SubgroupFeatureFlags::BASIC)
        );
        assert!(
            sizes
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
        );
        // This test targets a fixed-width Lavapipe implementation. Query
        // that width instead of using G31's value as a software oracle.
        assert_eq!(
            (sizes.min_subgroup_size, sizes.max_subgroup_size),
            (width, width)
        );
        let mem = instance.get_physical_device_memory_properties(p);
        let need = vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let coherent = mem.memory_types[..mem.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.property_flags.contains(need))
            .fold(0, |m, (i, _)| m | 1 << i);
        modes(|mode, info| {
            let d = instance.create_device(p, info, None).unwrap();
            let count = exercise(
                &d,
                mode,
                width,
                coherent,
                align,
                Readback::Software(sizes.max_compute_workgroup_subgroups),
            );
            d.destroy_device(None);
            eprintln!(
                "software {name}, width={width} cases={count} control={} full={} subgroup IDs, lanes, elections and guards verified",
                mode.control, mode.full
            );
        });
    })
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "submits real subgroup work on an explicitly selected G31"]
fn hardware_subgroup_reference() {
    let p = crate::physical::diagnostic().expect("select an explicit G31 render node");
    let handle = vk::PhysicalDevice::from_raw(ptr::from_ref(&p).expose_provenance() as u64);
    modes(|mode, info| unsafe {
        let mut device = vk::Device::null();
        assert_eq!(
            open(handle, info, ptr::null(), &mut device),
            vk::Result::SUCCESS
        );
        let d = ash::Device::load_with(
            |name| proc_addr(device, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            device,
        );
        let count = exercise(&d, mode, g31_abi::SUBGROUP_SIZE, 1, 4, Readback::G31);
        d.destroy_device(None);
        eprintln!("hardware {mode:?} subgroup cases={count} verified");
    });
}
