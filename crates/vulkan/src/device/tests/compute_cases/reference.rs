use super::*;
const TEST: &str = "device::tests::compute_cases::reference::software_arithmetic_reference";

fn run(target: Target<'_>, profile: layouts::Profile, input: Input, name: &str) {
    if profile == layouts::Profile::Extended && input != Input::Inline {
        let n = signed::exercise(target, input);
        eprintln!(
            "{name} i32 input={input:?} specs=-7/3/-1 replay=A/B/A dispatches={n} values and guards verified"
        );
    }
    let count = layouts::exercise(target, profile, input);
    eprintln!(
        "{name} layout={profile:?} input={input:?} dispatches={count} values and guards verified"
    );
}
fn dot(target: Target<'_>, mode: dots::Mode, name: &str) {
    let count = dots::exercise(target, mode);
    eprintln!("{name} dot={mode:?} dispatches={count} integer results and guards verified");
}

#[test]
#[ignore = "requires an isolated CPU Vulkan driver and validation layers"]
fn software_arithmetic_reference() {
    draw::reference::reference(TEST, &[], |_, instance, p, name| unsafe {
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut supported = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f12)
            .push_next(&mut f13);
        instance.get_physical_device_features2(p, &mut supported);
        assert_eq!(supported.features.shader_int16, 1);
        assert_eq!(
            (f12.uniform_buffer_standard_layout, f12.shader_int8),
            (1, 1)
        );
        assert_eq!(
            (
                f13.inline_uniform_block,
                f13.shader_integer_dot_product,
                f13.maintenance4
            ),
            (1, 1, 1)
        );
        let limits = instance.get_physical_device_properties(p).limits;
        let mem = instance.get_physical_device_memory_properties(p);
        let need = vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let coherent = mem.memory_types[..mem.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.property_flags.contains(need))
            .fold(0, |m, (i, _)| m | 1 << i);
        let name = format!("software {name},");
        let with = |info: &vk::DeviceCreateInfo<'_>, test: &dyn Fn(Target<'_>)| {
            let device = instance.create_device(p, info, None).unwrap();
            test(Target {
                device: &device,
                coherent,
                uniform_align: limits.min_uniform_buffer_offset_alignment,
                storage_align: limits.min_storage_buffer_offset_alignment,
                recorder: false,
            });
            device.destroy_device(None);
        };
        layouts::modes(f12.scalar_block_layout != 0, |profile, input, info| {
            with(info, &|target| run(target, profile, input, &name));
        });
        dots::modes(|mode, info| with(info, &|target| dot(target, mode, &name)));
    })
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "real standard-layout and integer dot work on an explicitly selected G31"]
fn hardware_arithmetic_reference() {
    let p = crate::physical::diagnostic().expect("select an explicit G31 render node");
    let handle = vk::PhysicalDevice::from_raw(ptr::from_ref(&p).expose_provenance() as u64);
    let with = |info: &vk::DeviceCreateInfo<'_>, test: &dyn Fn(Target<'_>)| unsafe {
        let mut device = vk::Device::null();
        assert_eq!(
            open(handle, info, ptr::null(), &mut device),
            vk::Result::SUCCESS
        );
        let d = ash::Device::load_with(
            |name| proc_addr(device, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            device,
        );
        test(Target::diagnostic(&d, false));
        d.destroy_device(None);
    };
    layouts::modes(false, |profile, input, info| {
        with(info, &|target| run(target, profile, input, "hardware"))
    });
    dots::modes(|mode, info| with(info, &|target| dot(target, mode, "hardware")));
}
