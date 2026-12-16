//! Offscreen CPU-only reference. One push range, one dynamic or static
//! storage descriptor, one counter, and optional old values in the same BO.
use super::*;
#[path = "../../../../../compiler/tests/shaders/atomic/fixture.rs"]
mod fixture;
pub(in crate::device::tests) use fixture::{Op, module};

const TEST: &str = "device::tests::compute_cases::atomic_reference::software_atomic_reference";
pub(in crate::device::tests) const OPS: [Op; 8] = [
    Op::Add,
    Op::Min,
    Op::Max,
    Op::And,
    Op::Or,
    Op::Xor,
    Op::Exchange,
    Op::CompSwap,
];
const LANES: usize = 7;
const COUNT: usize = 64;

pub(in crate::device::tests) fn operands(op: Op, signed: bool, miss: bool) -> (u32, u32, u32) {
    let lo = i32::MIN as u32;
    let hi = i32::MAX as u32;
    let (seed, step) = match op {
        Op::Add if signed => (hi, (-3i32) as u32),
        Op::Add => (u32::MAX - 28, 3),
        Op::Min if signed => (hi, lo),
        Op::Max if signed => (lo, hi),
        Op::Min => (u32::MAX, 17),
        Op::Max => (17, u32::MAX),
        Op::And => (0xf0ff_9911, 0x8110_8345),
        Op::Or => (0x7000_1700, 0x8010_1055),
        Op::Xor => (0x8000_0001, 0xdead_4488),
        Op::Exchange => (17, 0xfeff_ffff),
        Op::CompSwap => (0xffff_fff9, 0x8000_0000),
    };
    (seed, step, if miss { seed ^ 1 } else { seed })
}

fn next(op: Op, signed: bool, x: u32, y: u32, compare: u32) -> u32 {
    match op {
        Op::Add if signed => (x as i32).checked_add(y as i32).unwrap() as u32,
        Op::Add => x.wrapping_add(y),
        Op::Min if signed => (x as i32).min(y as i32) as u32,
        Op::Max if signed => (x as i32).max(y as i32) as u32,
        Op::Min => x.min(y),
        Op::Max => x.max(y),
        Op::And => x & y,
        Op::Or => x | y,
        Op::Xor => x ^ y,
        Op::Exchange => y,
        Op::CompSwap => {
            if x == compare {
                y
            } else {
                x
            }
        }
    }
}

pub(in crate::device::tests) fn exercise(target: Target<'_>) {
    let command = Storage::new(
        target.device,
        target.coherent,
        12,
        16,
        Usage::INDIRECT_BUFFER,
    );
    let mut checks = 0;
    let mut saved = 0;
    let mut dropped = 0;
    let mut guards = 0;
    let mut empty = 0;
    for signed in [false, true] {
        for returned in [false, true] {
            for op in OPS {
                let shift = if returned {
                    u32::try_from(256u64.next_multiple_of(target.storage_align)).unwrap()
                } else {
                    0
                };
                let push_bytes = if op == Op::CompSwap { 8 } else { 4 };
                let mut runner =
                    Runner::with_shift(target, Input::Push(push_bytes), COUNT as u64 * 4, shift);
                if !returned {
                    runner.storage_range(4);
                }
                let code = module(signed, returned, op);
                runner.compile(&code, None);
                for miss in [false, true] {
                    if miss && op != Op::CompSwap {
                        continue;
                    }
                    let (seed, step, compare) = operands(op, signed, miss);
                    for (groups, indirect) in [(9u32, false), (2, true), (0, true)] {
                        let args = [[groups, 1, 1, 0xc05a_fade]];
                        let mut dynamic = [shift];
                        let mut push = [step, compare];
                        runner.dispatch(
                            groups,
                            &dynamic[..usize::from(returned)],
                            &push[..push_bytes as usize / 4],
                            indirect.then_some(&command),
                        );
                        dynamic.fill(u32::MAX);
                        push.fill(0);
                        std::hint::black_box((dynamic, push));
                        // Update argument storage after recording and before submission.
                        command.initialize(&args);
                        let mut data = [[GUARD; 4]; COUNT / 4];
                        data[0][0] = seed;
                        runner.submit_with(&data);
                        command.verify(&args);
                        let n = groups as usize * LANES;
                        if target.recorder {
                            runner.output.verify(&data);
                        } else {
                            let mut counter = seed;
                            let mut old = Vec::with_capacity(n);
                            for _ in 0..n {
                                if returned {
                                    old.push(counter);
                                }
                                counter = next(op, signed, counter, step, compare);
                            }
                            old.sort_unstable();
                            runner.output.inspect(|words| {
                                assert_eq!(words.len(), COUNT);
                                assert_eq!(
                                    words[0], counter,
                                    "{op:?} signed={signed} groups={groups}"
                                );
                                let mut got = words[1..1 + old.len()].to_vec();
                                got.sort_unstable();
                                assert_eq!(got, old, "{op:?} old values signed={signed}");
                                assert!(
                                    words[1 + old.len()..].iter().all(|&v| v == GUARD),
                                    "{op:?} guard"
                                );
                            });
                        }
                        checks += 1;
                        let writes = if returned { n } else { 0 };
                        saved += writes;
                        dropped += n - writes;
                        guards += COUNT - 1 - writes;
                        empty += usize::from(n == 0);
                    }
                }
            }
        }
    }
    assert_eq!(
        (checks, empty, saved, dropped, guards),
        (108, 36, 1386, 1386, 5418)
    );
}

#[test]
#[ignore = "explicit Lavapipe ICD and Khronos validation layer"]
fn software_atomic_reference() {
    draw::reference::reference(TEST, &[], |_, instance, p, name| unsafe {
        let limits = instance.get_physical_device_properties(p).limits;
        let mem = instance.get_physical_device_memory_properties(p);
        let need = vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_VISIBLE;
        let coherent = mem.memory_types[..mem.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.property_flags.contains(need))
            .fold(0, |m, (i, _)| m | 1 << i);
        let queue = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
        let create = vk::DeviceCreateInfo::default().queue_create_infos(&queue);
        let device = instance.create_device(p, &create, None).unwrap();
        let target = Target {
            device: &device,
            coherent,
            uniform_align: limits.min_uniform_buffer_offset_alignment,
            storage_align: limits.min_storage_buffer_offset_alignment,
            recorder: false,
        };
        exercise(target);
        device.destroy_device(None);
        eprintln!(
            "software {name}, atomic int/uint modules=32 direct=36 indirect=72 empty=36 old=1386 discarded=1386 guards=5418 arguments verified"
        );
    });
}
