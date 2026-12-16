//! Shared memory begins at zero, then exchanges a reversed row of dirty
//! values across a workgroup. Only hardware and Lavapipe produce
//! compute output. The loader checks ownership and exact submission inputs.
use super::*;

const TEST: &str = "device::tests::compute_cases::workgroup::software_workgroup_reference";
pub(in crate::device::tests) const GROUPS: u32 = 5;

#[derive(Clone, Copy)]
pub(in crate::device::tests) struct Case {
    code: &'static [u8],
    specialized: bool,
    pub local: u32,
    pub maintenance4: bool,
}
#[derive(Clone, Copy)]
pub(in crate::device::tests) struct Run {
    pub bias: u32,
    pub range: u64,
    replay: bool,
}
impl Case {
    fn bytes(self) -> u64 {
        u64::from(GROUPS * self.local) * 8
    }

    pub fn runs(self, robust: bool) -> Vec<Run> {
        let full = |bias, replay| Run {
            bias,
            replay,
            range: self.bytes(),
        };
        // A dirty predecessor, wraparound and an unchanged command buffer
        // all require a fresh initialization for each workgroup.
        let mut runs = vec![
            full(0x6419_0317, false),
            full(0xffff_fff3, false),
            full(0xffff_fff3, true),
        ];
        if robust {
            // Only the first row of group 2 fits. Its source still comes
            // from the last lane, which may have no writable SSBO row.
            runs.push(Run {
                bias: 0x8721_0043,
                range: u64::from(2 * self.local + 1) * 8,
                replay: false,
            });
            if matches!(self.local, 1 | 3 | 7 | 31 | 32 | 33 | 64) {
                for range in [1, 4, 7, self.bytes() - 1] {
                    runs.push(Run {
                        bias: 0x1375_05a3,
                        range,
                        replay: false,
                    });
                }
            }
        }
        runs
    }
}

pub(in crate::device::tests) fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    macro_rules! add {
        ($kind:literal,$env:literal,$mode:literal,$spec:expr,$id:expr) => {
            for local in if $spec { 1..=64 } else { 7..=7 } {
                out.push(Case {
                    local,
                    specialized: $spec,
                    maintenance4: $id,
                    code: include_bytes!(concat!(
                        "../../../../../compiler/tests/shaders/workgroup/",
                        $kind,
                        "-vulkan",
                        $env,
                        "-",
                        $mode,
                        ".spv"
                    )),
                });
            }
        };
    }
    macro_rules! target {
        ($v:literal,$id:expr) => {
            add!("wls", $v, "opt", false, false);
            add!("wls", $v, "raw", false, false);
            add!("specialized", $v, "opt", true, $id);
            add!("specialized", $v, "raw", true, $id);
        };
    }
    target!("1.1", false);
    target!("1.2", false);
    target!("1.3", true);
    out
}

pub(in crate::device::tests) fn modes(mut run: impl FnMut(bool, &vk::DeviceCreateInfo<'_>)) {
    let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
    for robust in [false, true] {
        let base = vk::PhysicalDeviceFeatures::default().robust_buffer_access(robust);
        let mut enabled = vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures::default()
            .shader_zero_initialize_workgroup_memory(true);
        let mut maintenance = vk::PhysicalDeviceMaintenance4Features::default().maintenance4(true);
        let mut all = vk::PhysicalDeviceVulkan13Features::default()
            .shader_zero_initialize_workgroup_memory(true)
            .maintenance4(true);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&base);
        let info = if robust {
            info.push_next(&mut enabled).push_next(&mut maintenance)
        } else {
            info.push_next(&mut all)
        };
        run(robust, &info);
    }
}

fn matches(words: &[u32], local: u32, run: Run) -> bool {
    let limit = (run.range / 4) as usize;
    words.iter().enumerate().all(|(i, &value)| {
        let x = (i / 2) as u32;
        let peer = x / local * local + (local - 1 - x % local);
        value
            == if i >= limit {
                GUARD
            } else if i % 2 == 0 {
                0
            } else {
                peer.wrapping_add(run.bias)
            }
    })
}

// RBA2 forbids redirecting stores elsewhere in the bound allocation. A
// partial uvec2 can be dropped as a unit or checked one word at a time.
// An implementation can also round the descriptor range up to its
// advertised storage alignment. Only the final row can differ.
fn matches_rba2(words: &[u32], local: u32, run: Run, alignment: u64) -> bool {
    assert!(matches!(alignment, 1 | 4));
    [
        run.range,
        run.range / 8 * 8,
        run.range.next_multiple_of(alignment),
    ]
    .into_iter()
    .any(|range| matches(words, local, Run { range, ..run }))
}

#[test]
fn only_the_partial_row_may_vary_under_robustness2() {
    let run = Run {
        bias: 17,
        range: 13,
        replay: false,
    };
    // The first row needs the last lane's value, although that lane's own
    // output is outside the descriptor. The second row has five bytes.
    let mut words = [GUARD; 30];
    words[..2].copy_from_slice(&[0, 19]);
    assert!(matches_rba2(&words, 3, run, 1));
    assert!(!matches(&words, 3, run));
    words[2] = 0;
    assert!(matches(&words, 3, run));
    words[3] = 18;
    assert!(!matches_rba2(&words, 3, run, 1));
    assert!(matches_rba2(&words, 3, run, 4));
    for index in 0..words.len() {
        let mut bad = words;
        bad[index] ^= 1;
        assert!(!matches_rba2(&bad, 3, run, 4), "word {index}");
    }
}

fn reference_alignment(instance: &ash::Instance, p: vk::PhysicalDevice) -> Option<u64> {
    // SAFETY: the isolated CPU instance owns p and both chains are local.
    unsafe {
        if !instance
            .enumerate_device_extension_properties(p)
            .unwrap()
            .iter()
            .any(|e| e.extension_name_as_c_str().unwrap() == ash::ext::robustness2::NAME)
        {
            return None;
        }
        let mut feature = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        instance.get_physical_device_features2(
            p,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut feature),
        );
        if feature.robust_buffer_access2 != vk::TRUE {
            return None;
        }
        let mut props = vk::PhysicalDeviceRobustness2PropertiesEXT::default();
        instance.get_physical_device_properties2(
            p,
            &mut vk::PhysicalDeviceProperties2::default().push_next(&mut props),
        );
        Some(props.robust_storage_buffer_access_size_alignment)
    }
}

fn check_short_rows(target: Target<'_>, alignment: u64) {
    let shift = 256u64.next_multiple_of(target.storage_align) as u32;
    let mut count = 0;
    for case in cases() {
        let mut runner = Runner::with_shift(target, Input::Push(4), case.bytes(), shift);
        runner.compile(case.code, case.specialized.then_some(case.local));
        for run in case
            .runs(true)
            .into_iter()
            .filter(|r| r.range < case.bytes())
        {
            runner.storage_range(run.range);
            runner.record(GROUPS, &[shift], &[run.bias]);
            runner.submit();
            runner.output.inspect(|words| {
                assert!(
                    matches_rba2(words, case.local, run, alignment),
                    "bad robustness2 result local={} range={} bias={:#x} alignment={alignment}",
                    case.local,
                    run.range,
                    run.bias
                );
            });
            count += 1;
        }
    }
    assert_eq!(count, 582);
    eprintln!(
        "workgroup robustness2 alignment={alignment}, {count} short writes and payload guards verified"
    );
}

pub(in crate::device::tests) fn exercise(
    target: Target<'_>,
    robust: bool,
    strict: bool,
) -> (usize, usize) {
    let shift = if robust {
        256u64.next_multiple_of(target.storage_align) as u32
    } else {
        0
    };
    let (mut count, mut alternatives) = (0, 0);
    for case in cases() {
        let bytes = case.bytes();
        let mut runner = Runner::with_shift(target, Input::Push(4), bytes, shift);
        runner.compile(case.code, case.specialized.then_some(case.local));
        for run in case.runs(robust) {
            if !run.replay {
                if run.range != bytes {
                    runner.storage_range(run.range);
                }
                runner.record(GROUPS, &[shift][..usize::from(robust)], &[run.bias]);
            }
            runner.submit();
            if !target.recorder {
                // RBA1 permits an OOB store to affect any location in the
                // binding. Check unbound guards in every case and demand
                // exact word-level suppression on the G31 only.
                let exact = strict || run.range == bytes;
                runner.output.readback(exact, |words| {
                    if !matches(words, case.local, run) {
                        assert!(
                            !exact,
                            "bad workgroup result local={} range={} bias={:#x}",
                            case.local, run.range, run.bias
                        );
                        alternatives += 1;
                    }
                });
            }
            count += 1;
        }
    }
    assert_eq!(count, if robust { 1752 } else { 1170 });
    (count, alternatives)
}

#[test]
#[ignore = "requires an isolated Lavapipe ICD and Khronos validation"]
fn software_workgroup_reference() {
    draw::reference::reference(TEST, &[], |_, instance, p, name| unsafe {
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut supported = vk::PhysicalDeviceFeatures2::default().push_next(&mut f13);
        instance.get_physical_device_features2(p, &mut supported);
        assert_eq!(supported.features.robust_buffer_access, 1);
        assert_eq!(
            (
                f13.shader_zero_initialize_workgroup_memory,
                f13.maintenance4
            ),
            (1, 1)
        );
        let limits = instance.get_physical_device_properties(p).limits;
        assert!(limits.max_compute_shared_memory_size >= 64 * 4);
        let memory = instance.get_physical_device_memory_properties(p);
        let need = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let coherent = memory.memory_types[..memory.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.property_flags.contains(need))
            .fold(0, |mask, (i, _)| mask | 1 << i);
        modes(|robust, info| {
            let d = instance.create_device(p, info, None).unwrap();
            let target = Target {
                device: &d,
                coherent,
                storage_align: limits.min_storage_buffer_offset_alignment,
                uniform_align: limits.min_uniform_buffer_offset_alignment,
                recorder: false,
            };
            let (dispatches, alternatives) = exercise(target, robust, false);
            d.destroy_device(None);
            eprintln!(
                "software {name}, workgroup robust={robust}, zero and peer checks passed, dispatches={dispatches} alternatives={alternatives}"
            );
            if robust {
                // Keep the original RBA1 checks independent of extension support.
                let Some(alignment) = reference_alignment(instance, p) else {
                    eprintln!(
                        "workgroup robustness2 skipped, CPU lacks VK_EXT_robustness2 buffer access"
                    );
                    return;
                };
                let extensions = [ash::ext::robustness2::NAME.as_ptr()];
                let mut rba2 =
                    vk::PhysicalDeviceRobustness2FeaturesEXT::default().robust_buffer_access2(true);
                let extra = (*info)
                    .enabled_extension_names(&extensions)
                    .push_next(&mut rba2);
                let reference = instance.create_device(p, &extra, None).unwrap();
                check_short_rows(
                    Target {
                        device: &reference,
                        ..target
                    },
                    alignment,
                );
                reference.destroy_device(None);
            }
        });
    })
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "requires an explicitly selected G31 and submits real compute jobs"]
fn hardware_workgroup_readback() {
    let device = crate::physical::diagnostic().expect("select a G31 render node");
    let handle = vk::PhysicalDevice::from_raw(ptr::from_ref(&device).expose_provenance() as u64);
    modes(|robust, info| unsafe {
        let mut d = vk::Device::null();
        assert_eq!(open(handle, info, ptr::null(), &mut d), vk::Result::SUCCESS);
        let d = ash::Device::load_with(
            |n| proc_addr(d, n.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            d,
        );
        let (dispatches, alternatives) = exercise(Target::diagnostic(&d, false), robust, true);
        assert_eq!(alternatives, 0);
        d.destroy_device(None);
        eprintln!(
            "hardware workgroup robust={robust}, zero and peer checks passed, dispatches={dispatches}"
        );
    })
}
