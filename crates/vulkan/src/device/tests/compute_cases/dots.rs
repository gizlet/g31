//! Compare all six operations with a wide-integer oracle. Keep every
//! component product and possible partial sum in the 32-bit result range
//! for the AccSat cases. Only adding the final accumulator can saturate.
use super::*;
pub(in crate::device::tests) const INPUTS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::device::tests) enum Mode {
    Packed,
    Byte,
    Half,
    Word,
    Specialized,
}
use self::Mode::*;
pub(in crate::device::tests) fn modes(mut run: impl FnMut(Mode, &vk::DeviceCreateInfo<'_>)) {
    let q = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
    for mode in [Packed, Byte, Half, Word, Specialized] {
        let base = vk::PhysicalDeviceFeatures::default().shader_int16(mode == Half);
        let mut types =
            vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_int8(mode == Byte);
        let mut single = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
            .shader_integer_dot_product(true);
        let mut aggregate = vk::PhysicalDeviceVulkan13Features::default()
            .shader_integer_dot_product(true)
            .maintenance4(mode == Specialized);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q)
            .enabled_features(&base);
        let info = match mode {
            Byte => info.push_next(&mut types).push_next(&mut single),
            Packed => info.push_next(&mut single),
            _ => info.push_next(&mut aggregate),
        };
        run(mode, &info);
    }
}

#[derive(Clone, Copy)]
pub(in crate::device::tests) struct Case {
    pub info: g31_abi::DotInfo,
    code: &'static [u8],
    spec: Option<u32>,
}
impl Case {
    pub fn groups(self) -> u32 {
        (96 / self.info.local_x).min(5)
    }
    pub fn bytes(self) -> u64 {
        u64::from(self.groups() * self.info.local_x) * 32
    }
    pub fn push(self, i: usize) -> Vec<u32> {
        let width = self.info.width;
        let n = self.info.components;
        let words = (n * width).div_ceil(32) as usize;
        let mut push = vec![0u32; words * 2 + 1];
        let sign = 1u32 << (width - 1);
        let mask = u32::MAX >> (32 - width);
        let max = i32::MAX as u32;
        let min = i32::MIN as u32;
        let acc = [0, max, min, u32::MAX, max, min, u32::MAX - 1, 0x4567_89ab][i];
        for k in 0..n {
            let (a, b) = match i {
                0 => (7 + k * 3, 13 - k * 2),
                1 => (sign - 1, 1),
                2 => (sign, 1),
                3 => (mask, 1),
                4 => (1 + k, mask - k),
                5 => (mask - k, if k % 2 == 0 { 2 } else { 3 }),
                6 => (sign + 5, sign - 9),
                _ => (
                    0xab37_5e83u32.rotate_left(k * 5),
                    0x9631_7bf0u32.rotate_right(k * 3),
                ),
            };
            // For wide types use one extremal lane, or several small
            // lanes. In the 32-bit case the X perturbation affects all
            // bits of the low component, so put the large B in lane one.
            let (a, b) = match (width, i) {
                (32, 1..=3) => {
                    if k == 0 {
                        (a, 1)
                    } else {
                        (0, 0)
                    }
                }
                (32, 4) => {
                    if k == 1 {
                        (1, max)
                    } else {
                        (0, 0)
                    }
                }
                (32, 5) => {
                    if k == 0 {
                        (1, 127)
                    } else {
                        (0, 0)
                    }
                }
                (32, 6) => {
                    if k == 1 {
                        (0x4000_0001, 1)
                    } else {
                        (0, 0)
                    }
                }
                (32, 7) => (a & 0x1fff, b & 0xfff),
                (16, 6..=7) => {
                    if k == 0 {
                        (a, b)
                    } else {
                        (0, 0)
                    }
                }
                _ => (a, b),
            };
            let at = (k * width / 32) as usize;
            let shift = k * width % 32;
            push[at] |= (a & mask) << shift;
            push[words + at] |= (b & mask) << shift;
        }
        if !(n * width).is_multiple_of(32) {
            let ignored = u32::MAX << (n * width % 32);
            push[words - 1] |= 0xdead_beef & ignored;
            push[2 * words - 1] |= 0x55aa_55aa & ignored;
        }
        push[words * 2] = acc;
        push
    }
}

pub(in crate::device::tests) fn cases(mode: Mode) -> Vec<Case> {
    let mut cases = Vec::new();
    let mut add = |code: &'static [u8], width, components, id| {
        let special = mode == Specialized;
        for local_x in if special { 1..=64 } else { 7..=7 } {
            let info = g31_abi::DotInfo {
                set: 0,
                binding: 0,
                local_x,
                width,
                components,
                packed: u32::from(matches!(mode, Packed | Specialized)),
                maintenance4: u32::from(special && id),
            };
            cases.push(Case {
                info,
                code,
                spec: special.then_some(local_x),
            });
        }
    };
    macro_rules! shader {
        ($name:literal,$variant:literal) => {
            include_bytes!(concat!(
                "../../../../../compiler/tests/shaders/dot/",
                $name,
                "-",
                $variant,
                ".spv"
            ))
        };
    }
    macro_rules! pair {
        ($name:literal,$width:literal,$components:literal,$version:literal,$id:literal) => {{
            add(
                include_bytes!(concat!(
                    "../../../../../compiler/tests/shaders/dot/",
                    $name,
                    "-",
                    $version,
                    "-opt.spv"
                )),
                $width,
                $components,
                $id,
            );
            add(
                include_bytes!(concat!(
                    "../../../../../compiler/tests/shaders/dot/",
                    $name,
                    "-",
                    $version,
                    "-raw.spv"
                )),
                $width,
                $components,
                $id,
            );
        }};
    }
    macro_rules! matrix {
        ($name:literal,$width:literal,$components:literal) => {{
            pair!($name, $width, $components, "vulkan1.0", false);
            pair!($name, $width, $components, "vulkan1.1", false);
            pair!($name, $width, $components, "vulkan1.2", false);
            pair!($name, $width, $components, "vulkan1.3", true);
        }};
    }
    match mode {
        Packed => {
            matrix!("packed", 8, 4);
            pair!("packed", 8, 4, "spirv1.1", false);
            pair!("packed", 8, 4, "spirv1.2", false);
            pair!("packed", 8, 4, "spirv1.4", false);
            add(shader!("packed", "core"), 8, 4, false);
            add(shader!("packed", "storage"), 8, 4, false);
        }
        Byte => {
            matrix!("v2i8", 8, 2);
            matrix!("v3i8", 8, 3);
            matrix!("v4i8", 8, 4);
        }
        Half => {
            matrix!("v2i16", 16, 2);
            matrix!("v3i16", 16, 3);
            matrix!("v4i16", 16, 4);
        }
        Word => {
            matrix!("v2i32", 32, 2);
            matrix!("v3i32", 32, 3);
            matrix!("v4i32", 32, 4);
        }
        Specialized => matrix!("specialized", 8, 4),
    }
    cases
}

fn expected(case: Case, push: &[u32], x: u32) -> [u32; 8] {
    let width = case.info.width;
    let words = (push.len() - 1) / 2;
    let extract = |base: usize, i: u32| {
        let index = i * width;
        let mut v = push[base + (index / 32) as usize];
        if base == 0 && index < 32 {
            v ^= x;
        }
        let u = i128::from(v >> (index % 32)) & ((1i128 << width) - 1);
        let sign = 1i128 << (width - 1);
        ((u ^ sign) - sign, u)
    };
    let mut sum = [0i128; 3];
    let mut positive = [0i128; 3];
    let mut negative = [0i128; 3];
    for i in 0..case.info.components {
        let (a, u) = extract(0, i);
        let (b, v) = extract(words, i);
        for (op, p) in [a * b, u * v, a * v].into_iter().enumerate() {
            sum[op] += p;
            positive[op] += p.max(0);
            negative[op] += p.min(0);
        }
    }
    let mut out = [GUARD; 8];
    for op in 0..3 {
        let c = push[words * 2];
        let (lo, hi, acc) = if op == 1 {
            (0, u32::MAX as i128, i128::from(c))
        } else {
            (i32::MIN as i128, i32::MAX as i128, i128::from(c as i32))
        };
        assert!(
            positive[op] <= hi && negative[op] >= lo,
            "undefined intermediate for {:?}, x={x}, op={op}, push={push:x?}",
            case.info
        );
        out[op] = sum[op] as u32;
        out[op + 3] = (sum[op] + acc).clamp(lo, hi) as u32;
    }
    out
}
#[test]
fn every_dispatched_dot_has_defined_accumulations_and_guards() {
    let mut count = 0;
    let mut lower = [false; 3];
    let mut upper = [false; 3];
    for mode in [Packed, Byte, Half, Word, Specialized] {
        for case in cases(mode) {
            for i in 0..INPUTS {
                let push = case.push(i);
                for x in 0..case.groups() * case.info.local_x {
                    let row = expected(case, &push, x);
                    assert_eq!(&row[6..], &[GUARD; 2]);
                    for k in 0..3 {
                        lower[k] |= row[3 + k] == i32::MIN as u32;
                        upper[k] |= row[3 + k] == if k == 1 { u32::MAX } else { i32::MAX as u32 };
                    }
                }
                count += 1;
            }
        }
    }
    assert_eq!(count, 4800);
    assert!(lower[0] && lower[2] && upper.into_iter().all(|v| v));
}

pub(in crate::device::tests) fn exercise(target: Target<'_>, mode: Mode) -> usize {
    let cases = cases(mode);
    for &case in &cases {
        let push_bytes = case.push(0).len() as u32 * 4;
        let mut runner = Runner::new(target, Input::Push(push_bytes), case.bytes());
        runner.compile(case.code, case.spec);
        for i in 0..INPUTS {
            let push = case.push(i);
            let rows: Vec<_> = (0..case.groups() * case.info.local_x)
                .map(|x| expected(case, &push, x))
                .collect();
            runner.record(case.groups(), &[], &push);
            runner.submit();
            if !target.recorder {
                runner.output.inspect(|data| {
                    for (x, row) in data.as_chunks::<8>().0.iter().enumerate() {
                        assert_eq!(
                            *row, rows[x],
                            "mode={mode:?} case={:?} x={x} input={i}",
                            case.info
                        );
                    }
                });
            }
        }
    }
    cases.len() * INPUTS
}
