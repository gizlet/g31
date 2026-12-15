//! UBO and inline-uniform descriptors have the same SPIR-V representation.
//! Exercise the packed FAU words using the independent clause interpreter.
use super::*;
use g31_compiler::spirv::{UniformWord, compile_spirv};

const OPTIMIZED: &[u8] = include_bytes!("../shaders/uniform-vk.spv");
const RAW: &[u8] = include_bytes!("../shaders/uniform-vk-raw.spv");
const SET1: &[u8] = include_bytes!("../shaders/uniform-vk-set1.spv");
const MIXED: &[u8] = include_bytes!("../shaders/uniform-vk-mixed.spv");
const FLOAT: &[u8] = include_bytes!("../shaders/uniform-vk-float.spv");

fn word(set: u32, binding: u32, offset: u32) -> UniformWord {
    UniformWord {
        set,
        binding,
        offset,
    }
}

#[test]
fn raw_local_alias_optimized_and_different_sets_share_machine_instructions() {
    let expected = compile_spirv(OPTIMIZED, "main", &[]).unwrap();
    for (source, set) in [(OPTIMIZED, 0), (RAW, 0), (SET1, 1)] {
        let m = compile_spirv(source, "main", &[]).unwrap();
        assert_eq!(
            (m.set, m.binding, m.local_size, m.push_bytes),
            (0, 0, [7, 1, 1], 0)
        );
        assert_eq!(m.uniforms, [word(set, 3, 4), word(set, 3, 252)]);
        assert_eq!(m.kernel.code(), expected.kernel.code());
        assert_eq!(m.kernel.stats().input_words, 2);
        let [factor, bias] = [0xffff_ffc9, 0x8000_0013];
        let job = m
            .kernel
            .job_1d(JOB, CODE, OUT, &[factor, bias], 5, 7)
            .unwrap();
        assert_eq!((load(&job, 328), load(&job, 332)), (factor, bias));
        for x in 0u32..35 {
            assert_eq!(
                execute(&m.kernel, &job, Some(x)),
                x.wrapping_mul(factor).wrapping_add(bias)
            );
        }
    }
}

#[test]
fn push_prefix_three_descriptors_and_a_duplicate_field_are_distinct() {
    let m = compile_spirv(MIXED, "main", &[]).unwrap();
    assert_eq!(m.push_bytes, 8);
    assert_eq!(
        m.uniforms,
        [
            word(0, 3, 4),
            word(0, 3, 252),
            word(0, 4, 16380),
            word(1, 3, 16)
        ]
    );
    assert_eq!(m.kernel.stats().input_words, 6);
    let params = [19, 7, 0xffff_fffb, 0xabc0_0123, 31, 0x7abc_5f09];
    let job = m.kernel.job_1d(JOB, CODE, OUT, &params, 19, 7).unwrap();
    for (i, expected) in params.into_iter().enumerate() {
        assert_eq!(load(&job, 328 + i * 4), expected);
    }
    for x in 0u32..133 {
        let expected = x
            .wrapping_add(19)
            .wrapping_mul(0xffff_fffb)
            .wrapping_add(0xabc0_0123)
            .wrapping_mul(31)
            .wrapping_add(0x7abc_5f09)
            .wrapping_add(0xffff_fffb)
            .wrapping_add(7);
        assert_eq!(execute(&m.kernel, &job, Some(x)), expected);
    }
}

#[test]
fn scalar_f32_keeps_offsets_beyond_the_device_uniform_range() {
    // The last field starts immediately beyond the ICD's 16 KiB limit.
    // Reflection must preserve that offset for descriptor range validation.
    let m = compile_spirv(FLOAT, "main", &[]).unwrap();
    assert_eq!(m.uniforms, [word(1, 2, 0), word(1, 2, 16384)]);
    assert_eq!(m.kernel.stats().input_words, 2);
    assert_eq!(m.kernel.stats().output, F32);
    let out = run(&m.kernel, &[(-2.5f32).to_bits(), 0.75f32.to_bits()]);
    assert_eq!(f32::from_bits(out), 7.);
}

fn words(data: &[u8]) -> Vec<u32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}
fn packed(data: &[u32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn find(words: &[u32], op: u16, mut occurrence: usize) -> usize {
    let mut at = 5;
    while at < words.len() {
        let header = words[at];
        if header as u16 == op {
            if occurrence == 0 {
                return at;
            }
            occurrence -= 1;
        }
        at += (header >> 16) as usize;
    }
    panic!("absent opcode {op}")
}

#[test]
fn offsets_are_not_member_ordinals_and_storage_cannot_alias_uniforms() {
    let source = words(OPTIMIZED);
    let left = find(&source, 72, 2);
    let right = find(&source, 72, 3);
    assert_eq!((source[left + 4], source[right + 4]), (4, 252));
    let mut reordered = source.clone();
    reordered.swap(left + 4, right + 4);
    let m = compile_spirv(&packed(&reordered), "main", &[]).unwrap();
    assert_eq!(m.uniforms, [word(0, 3, 252), word(0, 3, 4)]);
    for (i, v) in [
        (left + 4, 6),
        (right + 4, u32::MAX - 3),
        (left + 4, 252),
        (right + 2, 0),
        (right + 2, u32::MAX),
        (find(&source, 71, 7) + 3, 0),
        (find(&source, 62, 0) + 1, source[find(&source, 65, 1) + 2]), // store through a uniform pointer
        (1, 0x10500), // missing SPIR-V 1.4 global interface IDs
    ] {
        let mut bad = source.clone();
        assert_ne!(bad[i], v);
        bad[i] = v;
        assert!(
            compile_spirv(&packed(&bad), "main", &[]).is_err(),
            "word {i}"
        );
    }
    let mut missing = source.clone();
    missing.drain(right..right + 5);
    assert!(compile_spirv(&packed(&missing), "main", &[]).is_err());
    let mut local = words(RAW);
    let store = find(&local, 62, 0);
    local.drain(store..store + 3);
    assert!(compile_spirv(&packed(&local), "main", &[]).is_err());
}

#[test]
fn declared_push_tail_reserves_space_before_the_first_uniform() {
    let grow = |fields: u32| {
        let mut data = words(MIXED);
        let ty = find(&data, 30, 0);
        assert_eq!(data[ty] >> 16, 4);
        let id = data[ty + 1];
        let member = data[ty + 2];
        data[ty] = (2 + fields) << 16 | 30;
        data.splice(
            ty + 4..ty + 4,
            std::iter::repeat_n(member, (fields - 2) as usize),
        );
        let at = find(&data, 72, 0);
        data.splice(
            at..at,
            (2..fields).flat_map(|i| [(5 << 16) | 72, id, i, 35, i * 4]),
        );
        packed(&data)
    };
    let m = compile_spirv(&grow(58), "main", &[]).unwrap();
    assert_eq!((m.push_bytes, m.kernel.stats().input_words), (58 * 4, 62));
    assert_eq!(m.uniforms.len(), 4);
    assert!(compile_spirv(&grow(59), "main", &[]).is_err());
}
