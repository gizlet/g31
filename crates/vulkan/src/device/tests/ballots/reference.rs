use super::*;
const TEST: &str = "device::tests::ballots::reference::software_ballot_reference";

#[test]
#[ignore = "requires an isolated CPU Vulkan implementation and validation layers"]
fn software_ballot_reference() {
    draw::reference::reference(TEST, &[], |_, instance, p, name| unsafe {
        let mut core = vk::PhysicalDeviceVulkan12Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut core);
        instance.get_physical_device_features2(p, &mut features);
        assert_eq!(
            (
                features.features.shader_int16,
                features.features.shader_int64
            ),
            (1, 1)
        );
        assert_eq!(
            (
                core.shader_float16,
                core.shader_int8,
                core.shader_subgroup_extended_types,
                core.subgroup_broadcast_dynamic_id
            ),
            (1, 1, 1, 1)
        );
        let mut basic = vk::PhysicalDeviceSubgroupProperties::default();
        let mut sizes = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut basic)
            .push_next(&mut sizes);
        instance.get_physical_device_properties2(p, &mut props);
        let align = props.properties.limits.min_storage_buffer_offset_alignment;
        assert!(basic.supported_stages.contains(Stage::COMPUTE));
        assert!(
            basic
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::BALLOT)
        );
        let width = basic.subgroup_size;
        assert_eq!(
            (sizes.min_subgroup_size, sizes.max_subgroup_size),
            (width, width)
        );
        let mem = instance.get_physical_device_memory_properties(p);
        let need = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let coherent = mem.memory_types[..mem.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.property_flags.contains(need))
            .fold(0, |m, (i, _)| m | 1 << i);
        modes(|mode, info| {
            let d = instance.create_device(p, info, None).unwrap();
            let count = exercise(&d, mode, width, coherent, align, false);
            d.destroy_device(None);
            eprintln!(
                "software {name}, width={width} ballot={mode:?} dispatches={count} broadcast values and guards verified"
            );
        })
    })
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "submits real ballot and packed broadcast work on an explicitly selected G31"]
fn hardware_ballot_reference() {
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
        let count = exercise(&d, mode, abi::SUBGROUP_SIZE, 1, 4, false);
        d.destroy_device(None);
        eprintln!(
            "hardware ballot={mode:?} dispatches={count} broadcast values and guards verified"
        );
    });
}
