//! Pass the EGL fixture's actual SSBO STORE values to the decoded JM
//! helper, then decode the resulting image job. No host grid replaces
//! an argument word or fills in a consumer header.
use super::*;
#[path = "../../../bifrost/tests/image/decode.rs"]
mod decode;
#[path = "../image/fixture.rs"]
mod fixture;
#[path = "../../../bifrost/tests/image/patch.rs"]
mod patch;
use g31_bifrost::image::{
    self,
    indirect::{self as helper, Completion, Plan},
};
use std::collections::BTreeSet;

const BASE: u64 = 0x0400_0000;
const OFFSETS: [usize; 9] = [64, 128, 184, 256, 320, 384, 448, 512, 576];
const COMMANDS: [[u32; 3]; 9] = [
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
    [4, 4, 1],
    [2, 2, 1],
    [3, 3, 1],
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1],
];

fn produce(version: u16) -> [u32; 160] {
    let shader = fixture::shader(version, "cs_args");
    let m = glsl::compile_compute(&shader).unwrap();
    assert_eq!((m.binding, m.local_size, m.indexed), (2, [1; 3], true));
    let mut expected = std::array::from_fn(|i| 0xbaa0_0000 ^ i as u32);
    for (i, cmd) in COMMANDS.iter().enumerate() {
        let first = OFFSETS[i] / 4;
        expected[first..first + 3].copy_from_slice(cmd);
    }
    let mut args = expected;
    let mut seen = BTreeSet::new();
    for (i, n) in [1, 2, 1, 2, 2, 2, 3, 3, 3].into_iter().enumerate() {
        let first = 16 * (i + 1);
        args[first..first + n].fill(if i == 1 { 2 } else { u32::from(i < 3) });
        let words = [
            0,
            if i == 1 { u32::MAX } else { 0 },
            0,
            0,
            COMMANDS[i][if i == 2 { 2 } else { 0 }],
        ];
        let base = BASE + 4 * first as u64;
        let job = m
            .kernel
            .job_1d(JOB, CODE, base, &words, n as u32, 1)
            .unwrap();
        for x in 0..n as u32 {
            let (address, value) = execute_store(&m.kernel, &job, Some(x));
            assert_eq!(address, base + 4 * u64::from(x));
            let k = ((address - BASE) / 4) as usize;
            assert!(seen.insert(k));
            assert_ne!(args[k], value);
            args[k] = value;
        }
    }
    assert_eq!(seen.len(), 19);
    assert_eq!(args, expected);
    args
}

#[test]
fn generated_words_drive_the_image_helper_and_consumer_at_nonzero_offsets() {
    for version in [310, 320] {
        let args = produce(version);
        let shader = fixture::shader(version, "cs_load");
        let glsl::ComputeStage::Image(m) = glsl::compile_compute_stage(&shader).unwrap() else {
            panic!()
        };
        let local = [4, 2];
        assert_eq!(m.local_size, [4, 2, 1]);
        let mut counts = [0; 3];
        for (i, offset) in OFFSETS.into_iter().enumerate() {
            let plane = |gpu, size: [u32; 2]| image::Target {
                gpu,
                size,
                stride: 64,
                bytes: 64 * u64::from(size[1]),
            };
            let small = [6, 3];
            let large = [13, 7];
            let size = match i {
                0..=2 | 8 => [3, 1],
                4 | 7 => small,
                _ => large,
            };
            let dst = plane(0x0500_0000, size);
            let src = (i < 7).then(|| plane(0x0600_0000, if i == 5 { small } else { large }));
            let plan = Plan::new(local, size).unwrap();
            let edge = 0x0700_0000;
            let template = m
                .kernel
                .prepare_with_source(
                    plan.grid(),
                    src,
                    dst,
                    image::Addresses {
                        job: JOB,
                        code: CODE,
                        scratch: Some(edge),
                    },
                    &[if i == 3 { 0.25f32 } else { 1. }.to_bits()],
                )
                .unwrap();
            let p = plan
                .prepare(
                    helper::Addresses {
                        helper: 0x0800_0000,
                        helper_code: 0x0900_0000,
                        arguments: BASE + offset as u64,
                        consumer: JOB,
                    },
                    &template,
                )
                .unwrap();
            let mut h = *p.helper();
            let mut c = *p.consumer();
            let word = ((decode::ptr(&h, 328) - BASE) / 4) as usize;
            let cmd = args[word..word + 3].try_into().unwrap();
            patch::execute(&h, helper::kernel().unwrap(), cmd, &mut c);
            h[0] = 1;
            c[0] = 1;
            let result = p.completed(&h, &c).unwrap();
            if i < 3 {
                assert_eq!(result, Completion::Zero);
                continue;
            }
            let Completion::Executed(grid) = result else {
                panic!()
            };
            let [gx, gy, _] = COMMANDS[i];
            assert_eq!(grid.dimensions(), ([gx, gy], local));
            assert_eq!(decode::dimensions(&c), grid.dimensions());
            let mut touched = BTreeSet::new();
            for y in 0..2 * gy {
                for x in 0..4 * gx {
                    let valid = src.is_some_and(|s| x < s.size[0] && y < s.size[1]);
                    let (va, color) = if let Some(s) = src {
                        decode::with_source(
                            &c,
                            template.code(),
                            x,
                            y,
                            |a| {
                                assert_eq!(
                                    a,
                                    s.gpu + if valid { u64::from(y * 64 + x * 4) } else { 0 }
                                );
                                u32::from_le_bytes([16, 80, 192, 0])
                            },
                            |_, _| {},
                        )
                    } else {
                        decode::invoke(&c, template.code(), x, y)
                    };
                    assert!(touched.insert(va));
                    if x >= size[0] || y >= size[1] {
                        assert!(
                            (edge..edge + plan.grid().scratch_bytes(size).unwrap()).contains(&va)
                        );
                        counts[1] += 1;
                    } else {
                        assert_eq!(va, dst.gpu + u64::from(y * 64 + x * 4));
                        counts[0] += 1;
                        let expected = if !valid {
                            counts[2] += 1;
                            [0, 0, 0, 255]
                        } else if i == 3 {
                            [48, 20, 4, 255]
                        } else {
                            [192, 80, 16, 255]
                        };
                        assert_eq!(color, expected);
                    }
                }
            }
        }
        assert_eq!(counts, [200, 56, 65]);
    }
}
