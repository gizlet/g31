//! One Vulkan 1.3 workload, selected explicitly for the dispatch recorder
//! and for Lavapipe with the Khronos validation layer.
use super::*;
use vk::{
    Pipeline as Pipe, PipelineCache as Cache, PipelineCreateFlags as Flags,
    PipelineCreationFeedback as Feedback, PipelineCreationFeedbackFlags as Status,
};

const FAIL: Flags = Flags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
pub(super) const SIZES: [u32; 3] = [1, 7, 13];
pub(super) const GROUPS: u32 = 5;
pub(super) const PARAMS: [u32; 2] = [0xffff_fffd, 41];

pub(super) fn exercise(d: &ash::Device, coherent: u32, alignment: u64, recorder: bool) {
    objects::exercise(d);
    requirements::exercise(d);
    let source = if recorder { "loader" } else { "software" };
    eprintln!("{source} private data slots and maintenance4 resource requirements verified");
    for dynamic in [false, true] {
        draw::draw_case(d, dynamic, !recorder, coherent, true);
        eprintln!("{source} dynamic={dynamic}, cached vec4 to vec3 pipeline draw verified");
    }
    for local in SIZES {
        indexed::specialized(d, coherent, alignment, local, recorder);
        eprintln!("{source} LocalSizeId={local} dispatch and pipeline cache verified");
    }
    eprintln!("{source} graphics and compute cache round trips verified");
}

pub(super) fn round_trip(
    d: &ash::Device,
    recorder: bool,
    create: impl Fn(
        Cache,
        Flags,
        &mut Feedback,
    ) -> std::result::Result<Vec<Pipe>, (Vec<Pipe>, vk::Result)>,
) -> Pipe {
    // SAFETY: device and pipeline inputs remain valid. None of these
    // handles are in flight. A returned pipeline owns its executable.
    unsafe {
        let open = |data: &[u8]| {
            d.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(data),
                None,
            )
            .unwrap()
        };
        let cache = open(&[]);
        let probe = |cache, expect: bool| {
            let mut report = Feedback::default();
            match create(cache, FAIL, &mut report) {
                Ok(p) => {
                    if recorder {
                        assert!(expect);
                        assert!(
                            report
                                .flags
                                .contains(Status::VALID | Status::APPLICATION_PIPELINE_CACHE_HIT)
                        );
                    }
                    Some(p[0])
                }
                Err((p, why)) => {
                    assert_eq!(why, vk::Result::PIPELINE_COMPILE_REQUIRED);
                    assert_eq!(p, [Pipe::null()]);
                    assert!(!recorder || !expect);
                    None
                }
            }
        };
        if let Some(ready) = probe(cache, false) {
            d.destroy_pipeline(ready, None)
        }
        let first = create(cache, Flags::empty(), &mut Feedback::default()).unwrap()[0];
        d.destroy_pipeline(first, None);
        if let Some(hit) = probe(cache, true) {
            d.destroy_pipeline(hit, None)
        }
        let snapshot = d.get_pipeline_cache_data(cache).unwrap();
        assert!(snapshot.len() >= 32);
        d.destroy_pipeline_cache(cache, None);
        let from = open(&snapshot);
        let merged = open(&[]);
        d.merge_pipeline_caches(merged, &[from]).unwrap();
        d.destroy_pipeline_cache(from, None);
        // Other ICDs are free to omit entries when serializing. The G31
        // recorder must retain this program without another compile here.
        let warm = probe(merged, true).unwrap_or_else(|| {
            create(merged, Flags::empty(), &mut Feedback::default()).unwrap()[0]
        });
        d.destroy_pipeline_cache(merged, None);
        warm
    }
}

const TEST: &str = "device::tests::promotion::software_promoted_reference";
#[test]
#[ignore = "requires the explicit Lavapipe manifest and Khronos validation layer"]
fn software_promoted_reference() {
    draw::reference::reference(TEST, &[], |_, instance, p, _| {
        // SAFETY: the isolated reference harness owns the instance.
        unsafe {
            let mut supported = vk::PhysicalDeviceVulkan13Features::default();
            instance.get_physical_device_features2(
                p,
                &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut supported),
            );
            assert_eq!(
                (
                    supported.maintenance4,
                    supported.pipeline_creation_cache_control,
                    supported.private_data
                ),
                (1, 1, 1)
            );
            let limits = instance.get_physical_device_properties(p).limits;
            let types = instance.get_physical_device_memory_properties(p);
            let need =
                vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
            let coherent = types.memory_types[..types.memory_type_count as usize]
                .iter()
                .enumerate()
                .filter(|(_, t)| t.property_flags.contains(need))
                .fold(0, |mask, (i, _)| mask | 1 << i);
            let mut features = flags();
            let mut hint =
                vk::DevicePrivateDataCreateInfo::default().private_data_slot_request_count(2);
            let q = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&q)
                .push_next(&mut features)
                .push_next(&mut hint);
            let d = instance.create_device(p, &info, None).unwrap();
            exercise(
                &d,
                coherent,
                limits.min_storage_buffer_offset_alignment,
                false,
            );
            d.destroy_device(None);
        }
    });
}
pub(super) fn flags() -> vk::PhysicalDeviceVulkan13Features<'static> {
    vk::PhysicalDeviceVulkan13Features::default()
        .pipeline_creation_cache_control(true)
        .maintenance4(true)
        .private_data(true)
        .synchronization2(true)
        .dynamic_rendering(true)
}
