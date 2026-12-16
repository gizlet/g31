//! Short ranges exercise the real descriptor paths. Only the G31 recorder
//! checks callback arguments. Software and board tests inspect bound memory.
use super::*;
mod output;
mod reference;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::device::tests) enum Kernel {
    Scalar,
    Indexed,
    Producer,
    Consumer,
    Subgroup,
    Ballot,
    Packed,
    Dot,
}
use self::Kernel::*;
pub(in crate::device::tests) const KERNELS: [Kernel; 8] = [
    Scalar, Indexed, Producer, Consumer, Subgroup, Ballot, Packed, Dot,
];
const GROUPS: u32 = 3;
pub(in crate::device::tests) const UBO_RANGES: [u64; 16] =
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 248, 251, 252, 253, 254, 255, 256];
const FACTOR: u32 = 0xffff_fffb;
const BIAS: u32 = 0x1724_6b81;

impl Kernel {
    pub fn stride(self) -> u64 {
        match self {
            Scalar | Indexed => 4,
            Producer | Consumer => 16,
            Subgroup | Dot => 32,
            Ballot => 128,
            Packed => 64,
        }
    }
    pub fn local(self) -> u32 {
        match self {
            Scalar => 1,
            Indexed | Producer | Consumer | Dot => 7,
            Subgroup | Ballot | Packed => 8,
        }
    }
    pub fn groups(self) -> u32 {
        if self == Scalar { 1 } else { GROUPS }
    }
    pub fn push(self) -> &'static [u32] {
        match self {
            Scalar => &[5, 7, 13],
            Indexed => &[3, 17],
            Producer => &[3, 17, 7],
            Consumer | Subgroup => &[],
            Ballot => &[0, u32::MAX],
            Packed => &[0],
            Dot => &[1, 1, 4],
        }
    }
    fn module(self) -> &'static [u8] {
        macro_rules! code {
            ($name:literal) => {
                include_bytes!(concat!(
                    "../../../../../compiler/tests/shaders/",
                    $name,
                    ".spv"
                ))
            };
        }
        match self {
            Scalar => code!("mad"),
            Indexed => code!("indexed-vk"),
            Producer => code!("visibility-producer-family"),
            Consumer => code!("visibility-consumer-family"),
            Subgroup => code!("subgroup-8"),
            Ballot => code!("ballot/ballot-vulkan1.2-opt"),
            Packed => code!("ballot/types-vulkan1.2-opt"),
            Dot => code!("dot/packed-vulkan1.2-opt"),
        }
    }
    fn size(self, groups: u32) -> u64 {
        self.stride() * u64::from(self.local() * groups)
    }
    pub fn ranges(self) -> Vec<u64> {
        // Cover every byte position in the final record, as well as
        // allocations with at most one visible row and no complete word.
        let size = self.size(self.groups());
        let s = self.stride();
        let mut ranges = vec![1, 2, 3, 4, s - 1, s, s + 1];
        ranges.extend(size - s + 1..=size);
        ranges.retain(|n| *n <= size);
        ranges.sort_unstable();
        ranges.dedup();
        ranges
    }
}

pub(in crate::device::tests) fn modes(
    late: bool,
    mut run: impl FnMut(bool, &vk::DeviceCreateInfo<'_>),
) {
    let q = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
    for dynamic in [false, true] {
        let base = vk::PhysicalDeviceFeatures::default()
            .robust_buffer_access(true)
            .shader_int16(true)
            .shader_int64(true);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_int8(true)
            .shader_float16(true)
            .subgroup_broadcast_dynamic_id(true)
            .shader_subgroup_extended_types(true)
            .descriptor_binding_storage_buffer_update_after_bind(late)
            .descriptor_binding_uniform_buffer_update_after_bind(late)
            .vulkan_memory_model(true);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
            .compute_full_subgroups(true)
            .shader_integer_dot_product(true);
        let mut f = vk::PhysicalDeviceFeatures2::default().features(base);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q)
            .push_next(&mut v12)
            .push_next(&mut v13);
        let info = if dynamic {
            info.push_next(&mut f)
        } else {
            info.enabled_features(&base)
        };
        run(dynamic, &info);
    }
}

#[derive(Default, Debug)]
pub(in crate::device::tests) struct Counts {
    pub storage: usize,
    pub uniform: usize,
    pub indirect: usize,
    pub late: usize,
    pub storage_alt: usize,
    pub uniform_alt: usize,
}

fn dispatch(
    target: Target<'_>,
    shift: u32,
    kernel: Kernel,
    width: u32,
    strict: bool,
    totals: &mut Counts,
) {
    let groups = kernel.groups();
    let push = kernel.push();
    let mut r = Runner::with_shift(
        target,
        Input::Push(push.len() as u32 * 4),
        kernel.size(groups),
        shift,
    );
    let flags = if matches!(kernel, Subgroup | Ballot | Packed) {
        vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
    } else {
        vk::PipelineShaderStageCreateFlags::empty()
    };
    r.compile_flags(kernel.module(), None, flags);
    let initial = if kernel == Consumer {
        (0..groups * kernel.local())
            .map(|x| [0x64000000 + x, 0x51000000 + x, GUARD, GUARD])
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    for range in kernel.ranges() {
        r.storage_range(range);
        r.record(groups, &[shift][..usize::from(shift != 0)], push);
        r.submit_with(&initial);
        if !target.recorder {
            r.output.readback(strict || range == r.output.size, |data| {
                let exact = output::verify(data, kernel, groups, range, width, strict)
                    .unwrap_or_else(|e| panic!("{kernel:?} shift={shift} range={range} {e}"));
                totals.storage_alt += usize::from(!exact);
            })
        }
        totals.storage += 1;
    }
}

pub(in crate::device::tests) fn uniform_words(range: u64) -> [u32; 2] {
    [
        if range >= 8 { FACTOR } else { 0 },
        if range >= 256 { BIAS } else { 0 },
    ]
}

pub(in crate::device::tests) const LATE: [(u64, u64); 6] = [
    (1, 84),
    (255, 84),
    (256, 84),
    (256, 80),
    (256, 1),
    (256, 84),
];

fn uniforms(target: Target<'_>, shift: u32, strict: bool, late: bool, totals: &mut Counts) {
    let dynamic = shift != 0;
    let input = if dynamic {
        Input::Dynamic
    } else {
        Input::Buffer
    };
    let step = 256u64.next_multiple_of(target.uniform_align);
    let delta = if dynamic { step * 2 } else { 0 };
    let source = Storage::new(
        target.device,
        target.coherent,
        step + delta,
        256,
        Usage::UNIFORM_BUFFER,
    );
    let mut data = [[GUARD; 4]; 16];
    data[0][1] = FACTOR;
    data[15][3] = BIAS;
    let mut r = Runner::bindings(target, input, 84, shift, late);
    r.compile(
        include_bytes!("../../../../../compiler/tests/shaders/uniform-vk.spv"),
        None,
    );
    if late {
        // The command captures neither buffer range. Reuse it while both
        // descriptor bindings change, then restore their original lengths.
        r.uniform(input, source.buffer, step);
        r.record(3, &[], &[]);
    }
    let cases = UBO_RANGES.map(|range| (range, 84));
    let cases = if late { &LATE[..] } else { &cases[..] };
    for &(range, output) in cases {
        r.uniform_range(input, source.buffer, step, range);
        if late {
            r.storage_range(output);
        } else {
            r.record(
                3,
                &[shift, delta as u32][..if dynamic { 2 } else { 0 }],
                &[],
            );
        }
        source.initialize(&data);
        r.submit();
        source.verify(&data);
        if !target.recorder {
            let [a, b] = uniform_words(range);
            let mut exact = true;
            r.output.readback(strict || output == 84, |words| {
                for (x, &got) in words.iter().enumerate() {
                    let calc = |m: u32, n: u32| (x as u32).wrapping_mul(m).wrapping_add(n);
                    let expected = if x as u64 * 4 + 4 <= output {
                        calc(a, b)
                    } else {
                        GUARD
                    };
                    if got == expected {
                        continue;
                    }
                    exact = false;
                    if !strict && output < 84 {
                        continue;
                    }
                    let allowed = |word: u32| [word, GUARD, FACTOR, BIAS, 0];
                    // The software driver may select a bound word instead
                    // of zero. Keep the fully available inputs exact.
                    assert!(
                        !strict
                            && allowed(a).into_iter().any(|m| {
                                (range < 8 || m == a)
                                    && allowed(b)
                                        .into_iter()
                                        .any(|n| (range < 256 || n == b) && got == calc(m, n))
                            }),
                        "UBO range={range}, output word {x} received {got:#x}"
                    );
                }
            });
            if output < 84 {
                totals.storage_alt += usize::from(!exact);
            } else {
                totals.uniform_alt += usize::from(!exact);
            }
        }
        if late {
            totals.late += 1;
        } else {
            totals.uniform += 1;
        }
    }
}

pub(in crate::device::tests) const REPLAY: [u32; 3] = [3, 4, 0];
pub(in crate::device::tests) const RANGES: [u64; 2] = [672, 896];
fn replay(target: Target<'_>, shift: u32, width: u32, strict: bool, totals: &mut Counts) {
    let count = Storage::new(
        target.device,
        target.coherent,
        12,
        16,
        Usage::INDIRECT_BUFFER,
    );
    let mut r = Runner::with_shift(target, Input::Push(12), Dot.size(4), shift);
    r.compile(Dot.module(), None);
    for range in RANGES {
        r.storage_range(range);
        r.dispatch(
            0,
            &[shift][..usize::from(shift != 0)],
            Dot.push(),
            Some(&count),
        );
        for groups in REPLAY {
            let data = [[groups, 1, 1, GUARD]];
            count.initialize(&data);
            r.submit();
            count.verify(&data);
            if !target.recorder {
                r.output
                    .readback(strict || Dot.size(groups) <= range, |words| {
                        let exact = output::verify(words, Dot, groups, range, width, strict)
                            .unwrap_or_else(|e| {
                                panic!("indirect groups={groups}, range={range}: {e}")
                            });
                        totals.storage_alt += usize::from(!exact);
                    });
            }
            totals.indirect += 1;
        }
    }
}

pub(in crate::device::tests) fn exercise(
    target: Target<'_>,
    dynamic: bool,
    width: u32,
    strict: bool,
    late: bool,
) -> Counts {
    let mut totals = Counts::default();
    let shift = if dynamic {
        256u64.next_multiple_of(target.storage_align) as u32
    } else {
        0
    };
    for kernel in KERNELS {
        dispatch(target, shift, kernel, width, strict, &mut totals);
    }
    uniforms(target, shift, strict, false, &mut totals);
    if late && !dynamic {
        uniforms(target, 0, strict, true, &mut totals);
    }
    replay(target, shift, width, strict, &mut totals);
    totals
}
