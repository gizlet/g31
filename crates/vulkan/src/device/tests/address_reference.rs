//! Run the actual pointer-table producer and consumer in a separate ICD.
use super::*;
const TEST: &str = "device::tests::address_reference::software_address_reference";

#[test]
#[ignore = "requires explicit Lavapipe and Khronos validation, never a board"]
fn software_address_reference() {
    draw::reference::reference(TEST, &[], |_, instance, p, name| {
        // SAFETY: the isolated test owns the instance until device teardown.
        unsafe {
            let mut supported = vk::PhysicalDeviceVulkan12Features::default();
            instance.get_physical_device_features2(
                p,
                &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut supported),
            );
            assert_eq!(supported.buffer_device_address, 1);
            let properties = instance.get_physical_device_memory_properties(p);
            let required =
                vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
            let coherent = properties.memory_types[..properties.memory_type_count as usize]
                .iter()
                .enumerate()
                .filter(|(_, t)| t.property_flags.contains(required))
                .fold(0, |m, (i, _)| m | 1 << i);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
            let queue = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue)
                .push_next(&mut f12)
                .push_next(&mut f13);
            let d = instance.create_device(p, &info, None).unwrap();
            address::exercise(&d, coherent, false);
            address::shared(&d, coherent, false);
            address::aliases(&d, coherent, false);
            d.destroy_device(None);
            eprintln!(
                "software {name}, physical buffer pointers, table, shared storage and alias guards verified"
            );
        }
    })
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "submits real device-address work on an explicitly selected G31"]
fn hardware_address_reference() {
    let p = crate::physical::diagnostic().expect("select an explicit G31 render node");
    let handle = vk::PhysicalDevice::from_raw(ptr::from_ref(&p).expose_provenance() as u64);
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
    let queue = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
    let info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue)
        .push_next(&mut f12)
        .push_next(&mut f13);
    unsafe {
        let mut device = vk::Device::null();
        assert_eq!(
            open(handle, &info, ptr::null(), &mut device),
            vk::Result::SUCCESS
        );
        let d = ash::Device::load_with(
            |name| proc_addr(device, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            device,
        );
        address::exercise(&d, 1, false);
        address::shared(&d, 1, false);
        address::aliases(&d, 1, false);
        d.destroy_device(None);
    }
}
