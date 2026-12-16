//! The same command stream is used by the diagnostic ICD, the system
//! loader recorder and the isolated software reference. Only the real
//! device and the software reference execute the compute shader.
use super::{
    compute_cases::Target,
    storage::{GUARD, Storage},
    *,
};
use vk::{PipelineStageFlags as Stage, QueryResultFlags as Flags};

mod commands;
mod results;

const SOFTWARE: &str = "device::tests::timestamp::software_timestamp_reference";
pub(super) const GROUPS: u32 = 37;
pub(super) const WORDS: u32 = GROUPS * 7;
pub(super) const HOST: [u32; 2] = [3, 0xffff_fff6];
pub(super) const QUEUED: [u32; 2] = [0xffff_fffb, 43];
pub(super) const MODES: [&str; 3] = ["standalone", "promoted", "queue-only"];

pub(super) fn modes(mut run: impl FnMut(&'static str, &vk::DeviceCreateInfo<'_>)) {
    let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
    for mode in MODES {
        let mut single = vk::PhysicalDeviceHostQueryResetFeatures::default().host_query_reset(true);
        let mut aggregate = vk::PhysicalDeviceVulkan12Features::default().host_query_reset(true);
        let mut sync = vk::PhysicalDeviceSynchronization2Features::default().synchronization2(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .push_next(&mut sync);
        let mut dynamic =
            vk::PhysicalDeviceDynamicRenderingFeatures::default().dynamic_rendering(true);
        let info = info.push_next(&mut dynamic);
        let info = match mode {
            "standalone" => info.push_next(&mut single),
            "promoted" => info.push_next(&mut aggregate),
            _ => info,
        };
        run(mode, &info)
    }
}

pub(super) fn capabilities(
    p: vk::PhysicalDevice,
    features: vk::PFN_vkGetPhysicalDeviceFeatures2,
    properties: vk::PFN_vkGetPhysicalDeviceProperties2,
    queues: vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties2,
) -> (u32, f32) {
    // SAFETY: the caller keeps p and its matching PFNs alive. The two
    // promoted feature forms use separate chains.
    unsafe {
        let mut host = vk::PhysicalDeviceHostQueryResetFeatures::default();
        let mut sync = vk::PhysicalDeviceSynchronization2Features::default();
        features(
            p,
            &mut vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut host)
                .push_next(&mut sync),
        );
        let mut promoted = vk::PhysicalDeviceVulkan12Features::default();
        features(
            p,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut promoted),
        );
        assert_eq!(
            (
                host.host_query_reset,
                promoted.host_query_reset,
                sync.synchronization2
            ),
            (1, 1, 1)
        );
        let mut props = vk::PhysicalDeviceProperties2::default();
        properties(p, &mut props);
        let limits = props.properties.limits;
        let mut n = 0;
        queues(p, &mut n, ptr::null_mut());
        assert_ne!(n, 0);
        let mut families = vec![vk::QueueFamilyProperties2::default(); n as usize];
        queues(p, &mut n, families.as_mut_ptr());
        assert_eq!(n as usize, families.len());
        for record in &families {
            let f = record.queue_family_properties;
            let bits = f.timestamp_valid_bits;
            assert!(bits == 0 || (36..=64).contains(&bits));
            if limits.timestamp_compute_and_graphics == 1
                && f.queue_flags
                    .intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS)
            {
                assert_ne!(bits, 0);
            }
            if bits != 0 {
                assert!(limits.timestamp_period.is_finite() && limits.timestamp_period > 0.);
            }
        }
        let family = families[0].queue_family_properties;
        assert!(family.queue_flags.contains(vk::QueueFlags::COMPUTE));
        (family.timestamp_valid_bits, limits.timestamp_period)
    }
}

pub(super) fn exercise(target: Target<'_>, mode: &str, bits: u32, label: &str) -> Vec<[u64; 2]> {
    use commands::Op::*;
    use results::{LAST, NONE, PAIR, inspect};

    assert!((36..=64).contains(&bits));
    let mask = u64::MAX >> (64 - bits);
    let d = target.device;
    let commands = commands::Commands::new(target);
    let pool = commands.queries;
    let host = mode != "queue-only";
    for op in [ResetAll, ResetFirst, Direct, Copy] {
        commands.record(op);
    }
    if host {
        unsafe { d.reset_query_pool(pool, 0, 4) };
    } else {
        commands.submit(ResetAll);
        commands.finish();
    }
    inspect(d, pool, NONE, mask);
    let mut ticks = Vec::new();
    let mut early_waits = 0;
    let mut run = |queued: bool| {
        commands.output.initialize(&[]);
        commands.copies.initialize(&[]);
        commands.submit(if queued { Queued } else { Direct });
        // WAIT after a reset that has already executed. A queued reset
        // still pending could return values from the preceding generation.
        let early = (!queued).then(|| {
            early_waits += 1;
            results::wait(d, pool)
        });
        commands.finish();
        let values = inspect(d, pool, PAIR, mask);
        if let Some(before) = early {
            assert_eq!(before, values);
        }
        let pair = [values[1], values[2]];
        let delta = pair[1].wrapping_sub(pair[0]) & mask;
        // This short, single submission must fit within half the counter
        // domain. Equality and a wrap at the reported width are legal.
        assert!(delta <= mask / 2, "backwards or ambiguous ticks {pair:?}");
        ticks.push(pair);
        commands.submit(Copy);
        commands.finish();
        if !target.recorder {
            let [factor, bias] = if queued { QUEUED } else { HOST };
            commands.output.inspect(|words| {
                for (x, &word) in words.iter().enumerate() {
                    assert_eq!(word, (x as u32).wrapping_mul(factor).wrapping_add(bias));
                }
            });
            commands
                .copies
                .inspect(|words| results::copies(words, pair));
        }
        values
    };
    if host {
        for _ in 0..3 {
            let values = run(false);
            unsafe { d.reset_query_pool(pool, 1, 1) };
            assert_eq!(inspect(d, pool, LAST, mask)[2], values[2]);
            unsafe { d.reset_query_pool(pool, 2, 1) };
            inspect(d, pool, NONE, mask);
        }
    }
    let before = run(false);
    commands.record(Queued);
    // Recording a reset cannot alter committed availability.
    assert_eq!(inspect(d, pool, PAIR, mask), before);
    for _ in 0..4 {
        let values = run(true);
        commands.submit(ResetFirst);
        commands.finish();
        assert_eq!(inspect(d, pool, LAST, mask)[2], values[2]);
    }
    commands.submit(ResetAll);
    commands.finish();
    inspect(d, pool, NONE, mask);
    let dispatches = ticks.len();
    assert_eq!(
        (dispatches, early_waits),
        if host { (8, 4) } else { (5, 1) }
    );
    eprintln!(
        "{label} timestamp mode={mode} bits={bits} dispatches={dispatches} early_waits={early_waits} reset, replay and copies verified"
    );
    ticks
}

#[test]
#[ignore = "isolated Lavapipe ICD with the Khronos validation layer"]
fn software_timestamp_reference() {
    draw::reference::reference(SOFTWARE, &[], |_, instance, p, name| unsafe {
        let fp = instance.fp_v1_1();
        let (bits, _) = capabilities(
            p,
            fp.get_physical_device_features2,
            fp.get_physical_device_properties2,
            fp.get_physical_device_queue_family_properties2,
        );
        assert_ne!(
            bits, 0,
            "timestamp exercise requires a CPU family with a clock"
        );
        let limits = instance.get_physical_device_properties(p).limits;
        let memory = instance.get_physical_device_memory_properties(p);
        let need = vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let coherent = memory.memory_types[..memory.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.property_flags.contains(need))
            .fold(0, |m, (i, _)| m | 1 << i);
        modes(|mode, info| {
            let d = instance.create_device(p, info, None).unwrap();
            let target = Target {
                device: &d,
                coherent,
                storage_align: limits.min_storage_buffer_offset_alignment,
                uniform_align: limits.min_uniform_buffer_offset_alignment,
                recorder: false,
            };
            exercise(target, mode, bits, &format!("software {name},"));
            if mode == "queue-only" {
                for dynamic in [false, true] {
                    draw::timed(&d, dynamic, true, coherent, bits);
                    eprintln!(
                        "software {name}, timestamp dynamic={dynamic}, HOST, clear and draw pixels verified"
                    );
                }
            }
            d.destroy_device(None);
        });
    });
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "requires an explicitly selected G31 and submits real timestamp jobs"]
fn hardware_timestamp_readback() {
    let physical = crate::physical::diagnostic().expect("select a G31 render node");
    let p = vk::PhysicalDevice::from_raw(ptr::from_ref(&physical).expose_provenance() as u64);
    // SAFETY: each diagnostic lookup is converted to its precise registry PFN.
    unsafe {
        macro_rules! get {
            ($name:literal,$ty:ident) => {
                std::mem::transmute::<unsafe extern "system" fn(), vk::$ty>(
                    crate::physical::lookup($name).unwrap(),
                )
            };
        }
        let (bits, period) = capabilities(
            p,
            get!(
                b"vkGetPhysicalDeviceFeatures2",
                PFN_vkGetPhysicalDeviceFeatures2
            ),
            get!(
                b"vkGetPhysicalDeviceProperties2",
                PFN_vkGetPhysicalDeviceProperties2
            ),
            get!(
                b"vkGetPhysicalDeviceQueueFamilyProperties2",
                PFN_vkGetPhysicalDeviceQueueFamilyProperties2
            ),
        );
        if bits == 0 {
            eprintln!("hardware timestamp unavailable, family 0 reports zero valid bits");
            return;
        }
        eprintln!("hardware timestamp bits={bits} period={period} ns/tick");
        modes(|mode, info| {
            let mut handle = vk::Device::null();
            assert_eq!(open(p, info, ptr::null(), &mut handle), vk::Result::SUCCESS);
            let d = ash::Device::load_with(
                |n| proc_addr(handle, n.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
                handle,
            );
            exercise(Target::diagnostic(&d, false), mode, bits, "hardware");
            if mode == "queue-only" {
                for dynamic in [false, true] {
                    let ticks = draw::timed(&d, dynamic, true, 1, bits);
                    eprintln!(
                        "hardware timestamp dynamic={dynamic}, ticks={ticks:?}, HOST, clear and draw pixels verified"
                    );
                }
            }
            d.destroy_device(None);
        });
    }
}
