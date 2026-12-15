//! All four fixtures are built from shaders/indexed-vk.comp by glslang
//! 16.7.0 with -V -g0 -Os. Pass --target-env vulkan1.0, vulkan1.1,
//! vulkan1.2 or vulkan1.3 for SPIR-V 1.0, 1.3, 1.5 or 1.6 respectively.
//! Validate with spirv-val --target-env and that same Vulkan target.
//! The unsuffixed indexed-vk.spv is the 1.3 loader/board fixture.
use g31_compiler::{Expr::*, Type::*, compile_indexed, spirv::compile_spirv};

const LEGACY: &[u8] = include_bytes!("shaders/indexed-vk-1.0.spv");
const DEFAULT: &[u8] = include_bytes!("shaders/indexed-vk.spv");
const FULL: &[u8] = include_bytes!("shaders/indexed-vk-1.5.spv");
const NEW: &[u8] = include_bytes!("shaders/indexed-vk-1.6.spv");
const MODULES: [&[u8]; 4] = [LEGACY, DEFAULT, FULL, NEW];
const JOB: u64 = 0x0200_0000;
const CODE: u64 = 0x0300_0000;
const OUTPUT: u64 = 0x0400_0200;

#[test]
fn vk_global_invocation_modules_link_to_the_same_indexed_shader() {
    let expected = compile_indexed(
        &[
            GlobalInvocationX,
            Input(U32, 0),
            IMul(0, 1),
            Input(U32, 1),
            IAdd(2, 3),
        ],
        4,
    )
    .unwrap();
    for src in MODULES {
        let module = compile_spirv(src, "main", &[]).unwrap();
        assert_eq!(
            (
                module.set,
                module.binding,
                module.push_bytes,
                module.local_size
            ),
            (0, 0, 8, [7, 1, 1])
        );
        assert!(module.kernel.indexed());
        assert_eq!(module.kernel.stats().output, U32);
        assert_eq!(module.kernel.stats().input_words, 2);
        assert_eq!(module.kernel.code(), expected.code());
        let words = [0xffff_fffd, 91];
        assert!(module.kernel.job(JOB, CODE, OUTPUT, &words).is_err());
        let job = module
            .kernel
            .job_1d(JOB, CODE, OUTPUT, &words, 5, module.local_size[0])
            .unwrap();
        assert_eq!(
            job,
            expected.job_1d(JOB, CODE, OUTPUT, &words, 5, 7).unwrap()
        );
        assert_eq!(&job[328..332], &words[0].to_le_bytes());
        assert_eq!(&job[332..336], &words[1].to_le_bytes());
        assert!(compile_spirv(src, "other", &[]).is_err());
    }
}

// Build this alternative with spirv-as --target-env vulkan1.1 and validate
// with spirv-val --target-env vulkan1.1. It uses no push constants.
const VECTOR: &[u8] = include_bytes!("shaders/indexed-vk-vector.spv");
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}
fn pack(module: &[u32]) -> Vec<u8> {
    module.iter().flat_map(|v| v.to_le_bytes()).collect()
}

// Search only an unmodified fixture. Never interpret result IDs as magic
// constants: generator revisions may assign a different order.
fn find(w: &[u32], opcode: u16, mut nth: usize) -> usize {
    let mut i = 5;
    while i < w.len() {
        if w[i] as u16 == opcode {
            if nth == 0 {
                return i;
            }
            nth -= 1;
        }
        i += (w[i] >> 16) as usize;
    }
    panic!("fixture opcode missing: {opcode}")
}
fn reject(w: &[u32], entry: &str, word: usize, value: u32) {
    let mut bad = w.to_vec();
    assert_ne!(bad[word], value);
    bad[word] = value;
    assert!(
        compile_spirv(&pack(&bad), entry, &[]).is_err(),
        "word={word} value={value}"
    );
}

#[test]
fn workgroup_size_is_reflected_and_must_match_the_execution_mode() {
    let original = words(DEFAULT);
    let local = find(&original, 16, 0) + 3;
    let width = find(&original, 43, 3) + 3;
    let composite = find(&original, 44, 0);
    assert_eq!((original[local], original[width]), (7, 7));
    assert_eq!(original[composite + 3], original[width - 1]);
    for n in 1..=64 {
        let mut w = original.clone();
        w[width] = n;
        w[local] = n;
        let module = compile_spirv(&pack(&w), "main", &[]).unwrap();
        assert_eq!(module.local_size, [n, 1, 1]);
        assert!(module.kernel.indexed());
        let job = module
            .kernel
            .job_1d(JOB, CODE, OUTPUT, &[13, 17], 3, n)
            .unwrap();
        let at = |i| u32::from_le_bytes(job[i..i + 4].try_into().unwrap());
        let shift = (at(36) >> 10) & 63;
        assert_eq!((at(32) & ((1 << shift) - 1)) + 1, n);
        assert_eq!((at(32) >> shift) + 1, 3);
    }
    reject(&original, "main", width, 6);
    reject(&original, "main", local, 6);
    reject(&original, "main", composite + 4, original[composite + 3]);
    for n in [0, 65, u32::MAX] {
        let mut w = original.clone();
        w[width] = n;
        w[local] = n;
        assert!(compile_spirv(&pack(&w), "main", &[]).is_err());
    }
    reject(&original, "main", local + 1, 2);
    reject(&original, "main", local + 2, 2);
    // Mutating both declarations cannot turn an old scalar store into a
    // race. No runtime array and no GlobalInvocationId are present.
    let mut scalar = words(include_bytes!("shaders/mad.spv"));
    let local = find(&scalar, 16, 0);
    let one = find(&scalar, 43, 3);
    let vector = find(&scalar, 44, 0);
    assert_eq!(scalar[vector + 3], scalar[one + 2]);
    let new_id = scalar[3];
    scalar[3] += 1;
    scalar[local + 3] = 2;
    scalar[vector + 3] = new_id;
    let ty = scalar[one + 1];
    scalar.splice(vector..vector, [4 << 16 | 43, ty, new_id, 2]);
    assert!(compile_spirv(&pack(&scalar), "main", &[]).is_err());
}

#[test]
fn aliases_of_global_x_are_allowed_but_other_components_and_dynamic_addresses_are_not() {
    let m = compile_spirv(VECTOR, "store", &[]).unwrap();
    assert_eq!(
        (m.set, m.binding, m.push_bytes, m.local_size),
        (1, 3, 0, [1; 3])
    );
    assert!(m.kernel.indexed());
    assert_eq!(m.kernel.stats().output, F32);
    let expected = compile_indexed(&[Literal(F32, 0.125f32.to_bits())], 0).unwrap();
    assert_eq!(m.kernel.code(), expected.code());
    assert_eq!(
        m.kernel.job_1d(JOB, CODE, OUTPUT, &[], 11, 1).unwrap(),
        expected.job_1d(JOB, CODE, OUTPUT, &[], 11, 1).unwrap()
    );
    let w = words(VECTOR);
    for lane in [1, 2, 3, u32::MAX] {
        reject(&w, "store", find(&w, 81, 0) + 4, lane);
    }
    reject(&w, "store", find(&w, 66, 0) + 4, w[find(&w, 43, 0) + 2]);
    reject(&w, "store", find(&w, 83, 0) + 1, w[find(&w, 22, 0) + 1]);

    let w = words(DEFAULT);
    let store = find(&w, 65, 3);
    let y = w[find(&w, 43, 2) + 2];
    let x = w[find(&w, 61, 0) + 2];
    let factor = w[find(&w, 61, 1) + 2];
    let addition = w[find(&w, 128, 0) + 2];
    let literal = w[find(&w, 43, 1) + 2];
    assert_eq!(w[store + 5], x);
    for index in [0, factor, addition, literal, u32::MAX] {
        reject(&w, "main", store + 5, index);
    }
    reject(&w, "main", find(&w, 65, 0) + 4, y);
    reject(&w, "main", store + 4, y);
    reject(&w, "main", find(&w, 62, 0) + 1, w[find(&w, 65, 1) + 2]);
    reject(&w, "main", find(&w, 29, 0) + 2, w[find(&w, 29, 0) + 1]);
}

#[test]
fn validate_storage_class_decorations_and_version_specific_interfaces() {
    let w = words(DEFAULT);
    let legacy = words(LEGACY);
    let full = words(FULL);
    let stride = find(&w, 71, 0);
    let builtin = find(&w, 71, 5);
    assert_eq!((w[stride + 2], w[stride + 3]), (6, 4));
    assert_eq!((w[builtin + 2], w[builtin + 3]), (11, 28));
    reject(&w, "main", stride + 3, 8);
    reject(&w, "main", builtin + 3, 27);
    reject(&w, "main", find(&w, 71, 1) + 2, 3);
    reject(&legacy, "main", find(&legacy, 71, 1) + 2, 2);
    reject(&w, "main", find(&w, 72, 1) + 4, 4);
    reject(&w, "main", find(&w, 72, 3) + 4, 8);
    reject(&w, "main", find(&w, 59, 1) + 3, 9);
    reject(&w, "main", find(&w, 15, 0) + 5, w[find(&w, 59, 0) + 2]);
    let entry = find(&full, 15, 0);
    reject(&full, "main", entry + 5, full[entry + 6]);
    reject(&w, "main", 1, 0x10500);
    reject(&full, "main", 1, 0x10300);
    reject(&w, "main", 1, 0x10000);
    reject(&legacy, "main", 1, 0x10500);
    for where_ in [stride, builtin, find(&w, 71, 3), find(&w, 71, 4)] {
        let mut missing = w.clone();
        missing.drain(where_..where_ + (w[where_] >> 16) as usize);
        assert!(compile_spirv(&pack(&missing), "main", &[]).is_err());
    }
    let mut relocated = full.clone();
    relocated[find(&full, 71, 3) + 3] = 6;
    relocated[find(&full, 71, 4) + 3] = 2;
    relocated.swap(entry + 5, entry + 7);
    let m = compile_spirv(&pack(&relocated), "main", &[]).unwrap();
    assert_eq!((m.set, m.binding), (2, 6));
}

#[test]
fn reject_truncation_and_bound_all_word_mutations() {
    for src in MODULES.into_iter().chain([VECTOR]) {
        let entry = if src == VECTOR { "store" } else { "main" };
        for n in 0..src.len() {
            assert!(compile_spirv(&src[..n], entry, &[]).is_err());
        }
        for i in (0..src.len()).step_by(4) {
            for bad in [0u32, u32::MAX] {
                let mut altered = src.to_vec();
                altered[i..i + 4].copy_from_slice(&bad.to_le_bytes());
                if let Ok(m) = compile_spirv(&altered, entry, &[]) {
                    assert!(m.kernel.indexed());
                    let [width, 1, 1] = m.local_size else {
                        panic!("unexpected dimensions")
                    };
                    assert!((1..=64).contains(&width));
                    assert!(m.kernel.stats().input_words <= 62);
                }
            }
        }
    }
}
