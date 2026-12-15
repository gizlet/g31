//! Uniform Block compatibility is checked against complete declarations.
//! A compact block with dead members can need a different feature after
//! optimization, even when the two active byte offsets remain unchanged.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::device::tests) enum Profile {
    Extended,
    Standard,
    Scalar,
}
use self::Profile::*;
pub(in crate::device::tests) const GROUPS: u32 = 19;
pub(in crate::device::tests) const OUTPUT: u64 = GROUPS as u64 * 7 * 4;
#[derive(Clone, Copy)]
pub(in crate::device::tests) struct Case {
    code: &'static [u8],
    pub name: &'static str,
    pub factor: usize,
    pub bias: usize,
}
impl Case {
    pub fn pair(self, index: usize, step: usize) -> [u32; 2] {
        let id = (2 * index + step) as u32;
        [0xffff_fffb_u32.wrapping_sub(17 * id), 0x1652_0340 ^ id]
    }
    pub fn block(self, index: usize, step: usize) -> [[u32; 4]; 8] {
        let mut words =
            std::array::from_fn(|i| std::array::from_fn(|j| 0x8314_4500 + (i * 4 + j) as u32));
        let [a, b] = self.pair(index, step);
        words.as_flattened_mut()[self.factor / 4] = a;
        words.as_flattened_mut()[self.bias / 4] = b;
        words
    }
}
pub(in crate::device::tests) fn cases(profile: Profile) -> Vec<Case> {
    let mut cases = Vec::new();
    macro_rules! input {
        ($name:literal,$env:literal,$which:literal,$a:literal,$b:literal,$required:expr) => {
            if profile == $required || profile == Standard && $required == Extended {
                cases.push(Case {
                    name: concat!($name, "-vulkan", $env, "-", $which),
                    code: include_bytes!(concat!(
                        "../../../../../compiler/tests/shaders/standard-layout/",
                        $name,
                        "-vulkan",
                        $env,
                        "-",
                        $which,
                        ".spv"
                    )),
                    factor: $a,
                    bias: $b,
                });
            }
        };
    }
    macro_rules! block {
        ($name:literal,$a:literal,$b:literal,$raw:expr,$opt:expr) => {
            input!($name, "1.1", "raw", $a, $b, $raw);
            input!($name, "1.1", "opt", $a, $b, $opt);
            input!($name, "1.2", "raw", $a, $b, $raw);
            input!($name, "1.2", "opt", $a, $b, $opt);
            input!($name, "1.3", "raw", $a, $b, $raw);
            input!($name, "1.3", "opt", $a, $b, $opt);
        };
    }
    block!("uint4-std430", 4, 12, Standard, Standard);
    block!("uint4-std140", 16, 48, Extended, Extended);
    block!("uvec2-std430", 12, 16, Standard, Standard);
    block!("uvec2-std140", 20, 32, Extended, Extended);
    block!("nested-std430", 8, 12, Standard, Standard);
    block!("nested-std140", 32, 36, Extended, Extended);
    block!("rows-std430", 12, 16, Standard, Standard);
    block!("rows-std140", 20, 32, Extended, Extended);
    block!("tail-std430", 4, 8, Standard, Standard);
    block!("tail-std140", 4, 16, Extended, Extended);
    block!("aligned-std430", 4, 28, Extended, Extended);
    block!("aligned-std140", 4, 28, Extended, Extended);
    block!("scalar-std430", 0, 4, Extended, Extended);
    block!("scalar-std140", 0, 4, Extended, Extended);
    block!("latent-std430", 0, 4, Standard, Extended);
    block!("latent-std140", 0, 4, Extended, Extended);
    block!("straddle-std430", 20, 24, Standard, Standard);
    block!("straddle-std140", 52, 64, Extended, Extended);
    block!("straddle-scalar", 16, 20, Scalar, Scalar);
    cases
}

pub(in crate::device::tests) fn modes(
    scalar_reference: bool,
    mut run: impl FnMut(Profile, Input, &vk::DeviceCreateInfo<'_>),
) {
    let queue = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
    for profile in [Extended, Standard, Scalar] {
        if profile == Scalar && !scalar_reference {
            continue;
        }
        for input in [Input::Buffer, Input::Dynamic, Input::Inline] {
            let mut flags = vk::PhysicalDeviceVulkan12Features::default()
                .uniform_buffer_standard_layout(profile == Standard)
                .scalar_block_layout(profile == Scalar);
            let mut layout = vk::PhysicalDeviceUniformBufferStandardLayoutFeatures::default()
                .uniform_buffer_standard_layout(profile == Standard);
            let mut inline = vk::PhysicalDeviceInlineUniformBlockFeatures::default()
                .inline_uniform_block(input == Input::Inline);
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue)
                .push_next(&mut inline);
            let info = if input == Input::Dynamic && profile != Scalar {
                info.push_next(&mut layout)
            } else {
                info.push_next(&mut flags)
            };
            run(profile, input, &info);
        }
    }
}

pub(in crate::device::tests) fn exercise(
    target: Target<'_>,
    profile: Profile,
    input: Input,
) -> usize {
    let unit = 256u64.next_multiple_of(target.uniform_align);
    let dynamic = input == Input::Dynamic;
    let source = (input != Input::Inline).then(|| {
        Storage::new(
            target.device,
            target.coherent,
            unit,
            if dynamic { unit + 128 } else { 128 },
            Usage::UNIFORM_BUFFER,
        )
    });
    let mut runner = Runner::new(target, input, OUTPUT);
    if let Some(src) = &source {
        runner.uniform(input, src.buffer, unit);
    }
    let cases = cases(profile);
    for (index, case) in cases.iter().enumerate() {
        runner.compile(case.code, None);
        for step in 0..2 {
            let block = case.block(index, step);
            let [factor, bias] = case.pair(index, step);
            if let Some(src) = &source {
                // Record once for the static binding. The second submission
                // must read new data. Dynamic offsets select disjoint copies.
                let shift = if dynamic { step * unit as usize } else { 0 };
                let mut memory = vec![[GUARD; 4]; src.size as usize / 16];
                memory[shift / 16..shift / 16 + 8].copy_from_slice(&block);
                let offsets = [shift as u32];
                if step == 0 || dynamic {
                    runner.record(GROUPS, &offsets[..usize::from(dynamic)], &[]);
                }
                src.initialize(&memory);
                runner.submit();
                src.verify(&memory);
            } else {
                if step == 0 {
                    let mut bytes: Vec<_> = block
                        .as_flattened()
                        .iter()
                        .flat_map(|w| w.to_ne_bytes())
                        .collect();
                    runner.inline(0, &bytes);
                    bytes.fill(0xcd);
                    std::hint::black_box(bytes);
                } else {
                    runner.inline(case.bias as u32, &bias.to_ne_bytes());
                    runner.inline(case.factor as u32, &factor.to_ne_bytes());
                }
                runner.record(GROUPS, &[], &[]);
                runner.submit();
            }
            if !target.recorder {
                runner.output.inspect(|data| {
                    for (x, &got) in data.iter().enumerate() {
                        assert_eq!(
                            got,
                            (x as u32).wrapping_mul(factor).wrapping_add(bias),
                            "{} {input:?} step={step} x={x}",
                            case.name
                        );
                    }
                });
            }
        }
    }
    cases.len() * 2
}
