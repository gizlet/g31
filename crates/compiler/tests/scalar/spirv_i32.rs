//! glslang 16.7.0 and spirv-val 1.4.363.0. The SPIR-V 1.0 and 1.6
//! fixtures retain function-local stores. 1.3 and 1.5 use -Os.
use super::*;
use g31_compiler::spirv::{FrontendError, UniformBlock, UniformWord, compile_spirv};

const MAIN: &[u8] = include_bytes!("../shaders/signed-vk.spv");
const LATEST: &[u8] = include_bytes!("../shaders/signed-vk-1.6.spv");
const MODULES: [&[u8]; 4] = [
    include_bytes!("../shaders/signed-vk-1.0.spv"),
    MAIN,
    include_bytes!("../shaders/signed-vk-1.5.spv"),
    LATEST,
];

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}
fn pack(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn find(w: &[u32], op: u16, mut nth: usize) -> usize {
    let mut at = 5;
    while at < w.len() {
        if w[at] as u16 == op {
            if nth == 0 {
                return at;
            }
            nth -= 1;
        }
        at += (w[at] >> 16) as usize;
    }
    panic!("missing opcode {op}");
}
fn expected(x: u32, bias: i32, factor: i32, offset: i32) -> u32 {
    (x as i32)
        .wrapping_sub(bias)
        .wrapping_mul(factor)
        .wrapping_add(offset) as u32
}

#[test]
fn raw_and_optimized_inputs_keep_signed_uniforms_and_exact_addresses() {
    let reference = compile_spirv(MAIN, "main", &[]).unwrap();
    for src in MODULES {
        for (bias, spec, offset) in [
            (11, None, -16_777_217),
            (-1, Some(-7), 16_777_217),
            (i32::MIN, Some(1), i32::MAX),
            (0, Some(i32::MIN), -1),
            (i32::MAX, Some(0), i32::MIN),
        ] {
            let constants = spec.map(|n| (3, n as u32));
            let m = compile_spirv(src, "main", constants.as_slice()).unwrap();
            assert_eq!(
                (m.set, m.binding, m.push_bytes, m.local_size),
                (0, 0, 4, [7, 1, 1])
            );
            assert_eq!(
                m.uniform_blocks,
                [UniformBlock {
                    set: 0,
                    binding: 3,
                    bytes: 20
                }]
            );
            assert_eq!(
                m.uniforms,
                [UniformWord {
                    set: 0,
                    binding: 3,
                    offset: 16
                }]
            );
            assert!(!m.standard_layout && m.kernel.indexed());
            let stats = m.kernel.stats();
            assert_eq!(
                (stats.output, stats.input_words, stats.literal_words),
                (I32, 2, 1)
            );
            assert_eq!(m.kernel.code(), reference.kernel.code());
            let factor = spec.unwrap_or(-7);
            let input = [bias as u32, offset as u32];
            let job = m.kernel.job_1d(JOB, CODE, OUT, &input, 19, 7).unwrap();
            assert_eq!(
                [load(&job, 328), load(&job, 332), load(&job, 336)],
                [input[0], input[1], factor as u32]
            );
            for x in 0..19 * 7 {
                assert_eq!(
                    execute(&m.kernel, &job, Some(x)),
                    expected(x, bias, factor, offset)
                );
            }
            let n = 65535 * 7;
            let end = (1u64 << 32) - 4 * n;
            let last = m.kernel.job_1d(JOB, CODE, end, &input, 65535, 7).unwrap();
            assert_eq!(
                execute_store(&m.kernel, &last, Some(n as u32 - 1)),
                (0xffff_fffc, expected(n as u32 - 1, bias, factor, offset))
            );
            assert!(
                m.kernel
                    .job_1d(JOB, CODE, end + 4, &input, 65535, 7)
                    .is_err()
            );
        }
        assert!(matches!(
            compile_spirv(src, "main", &[(3, 1), (3, 2)]),
            Err(FrontendError::Specialization)
        ));
        assert!(matches!(
            compile_spirv(src, "main", &[(91, 1)]),
            Err(FrontendError::Specialization)
        ));
    }
}

#[test]
fn integer_arithmetic_uses_bits_but_copies_and_stores_require_the_declared_type() {
    let s = words(MAIN);
    let cast = find(&s, 124, 0);
    let sub = find(&s, 130, 0);
    let uint = s[find(&s, 21, 0) + 1];
    let int = s[cast + 1];
    let x = s[cast + 3];
    let signed_x = s[cast + 2];
    let bias = s[sub + 4];
    let alias = s[3];
    // OpIAdd, OpISub, OpIMul and OpSNegate allow equal widths with
    // differing signedness. Insert an actual i32 -> u32 alias of bias.
    for result in [int, uint] {
        for lhs in [x, signed_x] {
            for rhs in [bias, alias] {
                for op in [126, 128, 130, 132] {
                    let mut w = s.clone();
                    w[3] += 1;
                    let expr = if op == 126 {
                        vec![4 << 16 | op, result, s[sub + 2], lhs]
                    } else {
                        vec![5 << 16 | op, result, s[sub + 2], lhs, rhs]
                    };
                    w.splice(sub..sub + 5, expr);
                    w.splice(sub..sub, [4 << 16 | 124, uint, alias, bias]);
                    let m = compile_spirv(&pack(&w), "main", &[(3, 1)]).unwrap();
                    assert_eq!(m.kernel.stats().output, I32);
                    let b = (-17i32) as u32;
                    let inputs = [b, 0];
                    let job = m
                        .kernel
                        .job_1d(
                            JOB,
                            CODE,
                            OUT,
                            &inputs[..m.kernel.stats().input_words as usize],
                            3,
                            7,
                        )
                        .unwrap();
                    for i in 0u32..21 {
                        let want = match op {
                            126 => i.wrapping_neg(),
                            128 => i.wrapping_add(b),
                            130 => i.wrapping_sub(b),
                            132 => i.wrapping_mul(b),
                            _ => unreachable!(),
                        };
                        assert_eq!(execute(&m.kernel, &job, Some(i)), want);
                    }
                }
            }
        }
    }
    let mut copy = s.clone();
    copy[cast] = 4 << 16 | 83;
    assert!(compile_spirv(&pack(&copy), "main", &[]).is_err());
    let mut store = s.clone();
    store[find(&s, 62, 0) + 2] = x;
    assert!(compile_spirv(&pack(&store), "main", &[]).is_err());
}

#[test]
fn exact_index_survives_bitcasts_but_never_arithmetic_or_a_runtime_value() {
    let s = words(MAIN);
    let cast = find(&s, 124, 0);
    let access = find(&s, 65, 3);
    let int = s[cast + 1];
    let uint = s[find(&s, 21, 0) + 1];
    let alias = s[3];
    let signed_x = s[cast + 2];
    let x = s[cast + 3];
    let zero = s[find(&s, 43, 0) + 2];
    assert_eq!(s[access + 5], x);
    let original = compile_spirv(MAIN, "main", &[]).unwrap();
    for (op, ty, src) in [
        (124, uint, signed_x),
        (124, int, signed_x),
        (83, int, signed_x),
        (124, int, x),
    ] {
        let mut w = s.clone();
        w[3] += 1;
        w[access + 5] = alias;
        w.splice(access..access, [4 << 16 | op, ty, alias, src]);
        let m = compile_spirv(&pack(&w), "main", &[]).unwrap();
        assert_eq!(m.kernel.code(), original.kernel.code());
    }
    for src in [
        zero,
        s[find(&s, 50, 0) + 2],
        s[find(&s, 61, 2) + 2],
        s[find(&s, 128, 0) + 2],
    ] {
        let mut w = s.clone();
        w[access + 5] = src;
        assert!(compile_spirv(&pack(&w), "main", &[]).is_err());
    }
    let mut w = s.clone();
    w[3] += 1;
    w[access + 5] = alias;
    w.splice(access..access, [5 << 16 | 128, uint, alias, x, zero]);
    assert!(compile_spirv(&pack(&w), "main", &[]).is_err());
}

#[test]
fn aliases_keep_one_uniform_mapping_and_one_store() {
    let mut w = words(MAIN);
    let read = find(&w, 61, 2);
    let sum = find(&w, 128, 0);
    let uint = w[find(&w, 21, 0) + 1];
    let int = w[read + 1];
    let offset = w[read + 3];
    let first = w[3];
    let count = 2048;
    w[3] += count + 1;
    // Duplicate the signed descriptor load, then alternate both aliases.
    // None of these operations should add a physical uniform or clause.
    let mut extra = vec![4 << 16 | 61, int, first, offset];
    for i in 1..=count {
        let ty = if i % 2 == 1 { uint } else { int };
        extra.extend([4 << 16 | 124, ty, first + i, first + i - 1]);
    }
    assert_eq!(w[sum + 4], w[read + 2]);
    w[sum + 4] = first + count;
    w.splice(sum..sum, extra);
    let changed = compile_spirv(&pack(&w), "main", &[]).unwrap();
    let direct = compile_spirv(MAIN, "main", &[]).unwrap();
    assert_eq!(changed.uniforms, direct.uniforms);
    assert_eq!(changed.kernel.stats(), direct.kernel.stats());
    assert_eq!(changed.kernel.code(), direct.kernel.code());
}

#[test]
fn signed_specialization_can_define_local_size_but_not_escape_its_domain() {
    let mut w = words(LATEST);
    let mode = find(&w, 16, 0);
    let factor = w[find(&w, 50, 0) + 2];
    let one = w[find(&w, 44, 0) + 4];
    w[mode] = 6 << 16 | 331;
    w[mode + 2..mode + 6].copy_from_slice(&[38, factor, one, one]);
    let bytes = pack(&w);
    assert!(compile_spirv(&bytes, "main", &[]).is_err());
    for n in 1..=64 {
        let m = compile_spirv(&bytes, "main", &[(3, n)]).unwrap();
        assert_eq!(m.local_size, [n, 1, 1]);
        let j = m.kernel.job_1d(JOB, CODE, OUT, &[0, 0], 1, n).unwrap();
        assert_eq!(execute(&m.kernel, &j, Some(n - 1)), (n - 1) * n);
    }
    for bad in [0, 65, 0x8000_0000, u32::MAX] {
        assert!(compile_spirv(&bytes, "main", &[(3, bad)]).is_err());
    }
}

#[test]
fn wrong_shapes_storage_layout_and_noninteger_bitcasts_are_rejected() {
    let s = words(MAIN);
    let cast = find(&s, 124, 0);
    let int = s[cast + 1];
    let ptr = s[find(&s, 65, 0) + 2];
    let vector = s[find(&s, 23, 0) + 1];
    for (pos, bad) in [
        (find(&s, 21, 1) + 2, 64),
        // Replacing the signed type with a duplicate uint declaration
        // must not silently turn the entire shader into an unsigned one.
        (find(&s, 21, 1) + 3, 0),
        (find(&s, 21, 1) + 3, 2),
        (find(&s, 23, 0) + 2, int),
        (find(&s, 71, 1) + 3, 8),
        (find(&s, 72, 2) + 4, 4),
        (find(&s, 72, 3) + 4, 15),
        (cast + 1, vector),
        (cast + 3, ptr),
        (cast + 3, s[cast + 2]),
        (cast + 3, s[3]),
        (cast, 3 << 16 | 124),
        (find(&s, 130, 0), 5 << 16 | 131),
        (find(&s, 65, 2) + 4, s[find(&s, 50, 0) + 2]),
    ] {
        assert_ne!(s[pos], bad);
        let mut w = s.clone();
        w[pos] = bad;
        assert!(compile_spirv(&pack(&w), "main", &[]).is_err(), "word {pos}");
    }
    let mut wrong = s.clone();
    let float = s[3];
    wrong[3] += 1;
    wrong[cast + 1] = float;
    let at = find(&s, 54, 0);
    wrong.splice(at..at, [3 << 16 | 22, float, 32]);
    assert!(matches!(
        compile_spirv(&pack(&wrong), "main", &[]),
        Err(FrontendError::Instruction { opcode: 124, .. })
    ));
    for src in MODULES {
        for bytes in (0..src.len()).step_by(4) {
            assert!(compile_spirv(&src[..bytes], "main", &[]).is_err());
        }
    }
}
