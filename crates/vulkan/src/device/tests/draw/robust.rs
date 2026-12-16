//! Exercise short vertex bindings after an earlier GPU buffer update. The
//! loader checks command order. Lavapipe checks permitted pixel outcomes.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::device::tests) enum Case {
    Full,
    Missing,
    Half,
    Empty,
}
pub(in crate::device::tests) const CASES: [Case; 4] =
    [Case::Full, Case::Missing, Case::Half, Case::Empty];
const CLEAR: [u8; 4] = [0, 255, 0, 255];
const TEST: &str = "device::tests::draw::robust::software_vertex_reference";

impl Case {
    pub(in crate::device::tests) fn size(self) -> usize {
        match self {
            Self::Full => 60,    // complete triangle
            Self::Missing => 84, // final vec2 starts exactly at the buffer limit
            Self::Half => 88,    // four bytes of that vec2 are in bounds
            Self::Empty => 12,   // binding offset 8 is valid but no attribute fits
        }
    }
    pub(super) fn count(self) -> u32 {
        if matches!(self, Self::Missing | Self::Half) {
            6
        } else {
            3
        }
    }

    pub(super) unsafe fn vertices(
        self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        coherent: u32,
    ) -> (vk::Buffer, vk::DeviceMemory) {
        // SAFETY: the fixture keeps every Vulkan object live through the fence.
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(self.size() as u64)
                        .usage(
                            vk::BufferUsageFlags::TRANSFER_DST
                                | vk::BufferUsageFlags::VERTEX_BUFFER,
                        ),
                    None,
                )
                .unwrap();
            let (base, total, alloc) =
                allocation(d.get_buffer_memory_requirements(buffer), 32, 64, coherent);
            let mem = d.allocate_memory(&alloc, None).unwrap();
            d.bind_buffer_memory(buffer, mem, base).unwrap();
            // All bytes are initialized, including the entire allocation in
            // the empty case. The coordinates themselves come from transfer.
            let p = d
                .map_memory(mem, 0, total, vk::MemoryMapFlags::empty())
                .unwrap()
                .cast::<u8>();
            p.write_bytes(0, total as usize);
            d.unmap_memory(mem);
            let mut upload = [0u8; 96];
            for (i, point) in [
                [-0.75f32, -0.75],
                [0.75, -0.75],
                [0., 0.625],
                [-0.75, 0.75],
                [0.75, 0.75],
                // Half retains a nonzero X but has no Y. The strict
                // policy must replace the entire incomplete attribute.
                [0.875, 0.],
            ]
            .into_iter()
            .enumerate()
            {
                let at = 24 + 12 * i;
                upload[at..at + 8].copy_from_slice(point.map(f32::to_ne_bytes).as_flattened());
            }
            d.cmd_update_buffer(cmd, buffer, 0, &upload[..self.size()]);
            upload.fill(0xff);
            std::hint::black_box(upload);
            let dependency = [vk::BufferMemoryBarrier2::default()
                .buffer(buffer)
                .src_stage_mask(Stage::ALL_TRANSFER)
                .src_access_mask(Access::TRANSFER_WRITE)
                .dst_stage_mask(Stage::VERTEX_INPUT)
                .dst_access_mask(Access::VERTEX_ATTRIBUTE_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .size(vk::WHOLE_SIZE)];
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().buffer_memory_barriers(&dependency),
            );
            (buffer, mem)
        }
    }

    pub(super) fn verify(self, x: usize, y: usize, bgra: bool, pixel: &[u8], strict: bool) {
        let first = expected(x, y, bgra);
        let color = tint((2 * x + 1) as i32, (2 * y + 1) as i32, bgra);
        let shaded = pixel.iter().zip(color).all(|(&a, b)| a.abs_diff(b) <= 1);
        // RBA permits any converted value from the bound buffer or zero.
        // A partial second triangle may add coverage. The same shader
        // interpolates the same normalized position wherever it lands.
        let valid = match self {
            Self::Empty => pixel == CLEAR,
            Self::Full if first == CLEAR => pixel == CLEAR,
            Self::Missing | Self::Half if first == CLEAR && strict => {
                // G31 replaces the final vec2 with (0,0). In doubled
                // pixel coordinates this triangle has vertices (4,14),
                // (28,14), (16,8). No pixel center lies on its edges.
                let (u, v) = (2 * x as i32 + 1, 2 * y as i32 + 1);
                if v > 8 && v < 14 && (u - 16).abs() < 2 * (v - 8) {
                    shaded
                } else {
                    pixel == CLEAR
                }
            }
            Self::Missing | Self::Half if first == CLEAR => pixel == CLEAR || shaded,
            _ => shaded,
        };
        assert!(
            valid,
            "{self:?} pixel ({x},{y}) {pixel:?}, first {first:?}, gradient {color:?}"
        );
    }
}

pub(in crate::device::tests) fn exercise(
    d: &ash::Device,
    dynamic: bool,
    readback: bool,
    coherent: u32,
    case: Case,
) {
    super::draw_with_vertices(
        d,
        dynamic,
        readback,
        coherent,
        false,
        Some((case, false)),
        None,
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "real robust vertex work on an explicitly selected G31"]
fn hardware_vertex_reference() {
    super::hardware_features(false, true, |d, dynamic| {
        for case in CASES {
            super::draw_with_vertices(d, dynamic, true, 1, false, Some((case, true)), None);
        }
    });
}

#[test]
#[ignore = "requires a private Lavapipe ICD and Khronos validation layers"]
fn software_vertex_reference() {
    reference::reference(TEST, &[], |_, instance, p, name| unsafe {
        let mut available = vk::PhysicalDeviceVulkan13Features::default();
        let mut supported = vk::PhysicalDeviceFeatures2::default().push_next(&mut available);
        instance.get_physical_device_features2(p, &mut supported);
        assert_eq!(supported.features.robust_buffer_access, 1);
        assert_eq!(
            (available.dynamic_rendering, available.synchronization2),
            (1, 1)
        );
        let props = instance.get_physical_device_memory_properties(p);
        let access = vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let coherent = props.memory_types[..props.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.property_flags.contains(access))
            .fold(0, |mask, (i, _)| mask | 1 << i);
        let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
        let base = vk::PhysicalDeviceFeatures::default().robust_buffer_access(true);
        for dynamic in [false, true] {
            let mut flags = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(dynamic)
                .synchronization2(true);
            let info = vk::DeviceCreateInfo::default()
                .enabled_features(&base)
                .queue_create_infos(&queues)
                .push_next(&mut flags);
            let d = instance.create_device(p, &info, None).unwrap();
            for case in CASES {
                exercise(&d, dynamic, true, coherent, case);
            }
            d.destroy_device(None);
            eprintln!(
                "software reference {name}, dynamic={dynamic}, robust vertices and clear verified"
            );
        }
    });
}
