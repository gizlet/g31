//! One compiled module, three signed specialization choices. Re-submit
//! each recorded command with A/B/A uniform data and untouched guard words.
use super::*;

pub(in crate::device::tests) const CODE: &[u8] =
    include_bytes!("../../../../../compiler/tests/shaders/signed-vk.spv");
pub(in crate::device::tests) const GROUPS: u32 = 5;
const LANES: usize = GROUPS as usize * 7;
pub(in crate::device::tests) const RANGE: u64 = 160;

// (SpecId 3 override, push constant, two signed uniform values)
pub(in crate::device::tests) const CASES: [(Option<i32>, i32, [i32; 2]); 3] = [
    (None, 0, [i32::MAX, -16_777_217]),
    (Some(3), -16_777_217, [i32::MIN, -123]),
    (Some(-1), -7, [16_777_217, i32::MAX]),
];

pub(in crate::device::tests) fn exercise(target: Target<'_>, input: Input) -> usize {
    let dynamic = input == Input::Dynamic;
    assert!(dynamic || input == Input::Buffer);
    let unit = 256u64.next_multiple_of(target.uniform_align);
    let offset = if dynamic { unit * 2 } else { 0 };
    let shift = if dynamic {
        256u64.next_multiple_of(target.storage_align)
    } else {
        0
    };
    let src = Storage::new(
        target.device,
        target.coherent,
        unit,
        offset + 32,
        Usage::UNIFORM_BUFFER,
    );
    let mut runner = Runner::configured(target, input, RANGE, shift.try_into().unwrap(), false, 4);
    runner.uniform_range(input, src.buffer, unit, 32);
    let mut memory = vec![[GUARD; 4]; (src.size / 16) as usize];
    let mut total = 0;
    for (specialization, bias, values) in CASES {
        runner.specialize(
            CODE,
            specialization.map(|n| (3, n as u32)),
            vk::PipelineShaderStageCreateFlags::empty(),
        );
        let mut offsets = [shift.try_into().unwrap(), offset.try_into().unwrap()];
        runner.record(GROUPS, if dynamic { &offsets } else { &[] }, &[bias as u32]);
        offsets.fill(u32::MAX);
        std::hint::black_box(offsets);
        for index in [0, 1, 0] {
            let uniform = values[index];
            memory.as_flattened_mut()[offset as usize / 4 + 4] = uniform as u32;
            src.initialize(&memory);
            runner.submit();
            src.verify(&memory);
            runner.output.inspect(|data| {
                assert_eq!(data.len(), RANGE as usize / 4);
                let factor = i64::from(specialization.unwrap_or(-7));
                for (x, &word) in data.iter().enumerate() {
                    let expected = if !target.recorder && x < LANES {
                        let value = (x as i64 - i64::from(bias)) * factor + i64::from(uniform);
                        i32::try_from(value).unwrap() as u32
                    } else {
                        GUARD
                    };
                    assert_eq!(
                        word, expected,
                        "{input:?} factor={factor} bias={bias} offset={uniform} x={x}"
                    );
                }
            });
            total += 1;
        }
    }
    total
}
