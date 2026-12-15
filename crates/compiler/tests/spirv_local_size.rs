//! Vulkan 1.3 / SPIR-V 1.6. Build local-size-id.comp with glslang 16.7.0
//! -V -g0 --target-env vulkan1.3 with and without -Os, then run spirv-val
//! --target-env vulkan1.3 on each artifact. The unoptimized module also
//! emits a second SpecId 5 and an OpSpecConstantComposite.
use g31_compiler::spirv::{FrontendError, compile_spirv};
const SHADER: &[u8] = include_bytes!("shaders/local-size-id.spv");
const RAW: &[u8] = include_bytes!("shaders/local-size-id-raw.spv");
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}
fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}
fn locate(module: &[u32], opcode: u16, nth: usize) -> usize {
    let mut i = 5;
    let mut n = 0;
    while i < module.len() {
        if module[i] as u16 == opcode {
            if n == nth {
                return i;
            }
            n += 1;
        }
        i += (module[i] >> 16) as usize;
    }
    panic!("fixture lacks instruction {opcode} occurrence {nth}")
}

#[test]
fn local_size_ids_specialize_before_dispatch_without_changing_ssbo_code_or_push_words() {
    let fixed = compile_spirv(include_bytes!("shaders/indexed-vk.spv"), "main", &[]).unwrap();
    for src in [SHADER, RAW] {
        assert_eq!(
            compile_spirv(src, "main", &[]).unwrap().local_size,
            [7, 1, 1]
        );
        for width in 1..=64 {
            let module = compile_spirv(src, "main", &[(5, width)]).unwrap();
            assert_eq!((module.set, module.binding, module.push_bytes), (0, 0, 8));
            assert_eq!(module.local_size, [width, 1, 1]);
            assert!(module.kernel.indexed());
            assert_eq!(module.kernel.code(), fixed.kernel.code());
            assert_eq!(module.kernel.stats().input_words, 2);
            let job = module
                .kernel
                .job_1d(
                    0x200_0000,
                    0x300_0000,
                    0x400_0200,
                    &[17, 11],
                    5,
                    module.local_size[0],
                )
                .unwrap();
            let field = |at| u32::from_le_bytes(job[at..at + 4].try_into().unwrap());
            let shift = (field(36) >> 10) & 63;
            assert_eq!((field(32) & ((1 << shift) - 1)) + 1, width);
            assert_eq!((field(32) >> shift) + 1, 5);
            assert_eq!((field(328), field(332)), (17, 11));
        }
        for width in [0, 65, u32::MAX] {
            assert!(compile_spirv(src, "main", &[(5, width)]).is_err());
        }
        for spec in [&[(7, 4)][..], &[(5, 3), (5, 6)]] {
            assert_eq!(
                compile_spirv(src, "main", spec).unwrap_err(),
                FrontendError::Specialization
            );
        }
    }
}

#[test]
fn execution_mode_operands_are_integer_scalar_constants_not_literals_or_runtime_ssa() {
    let w = words(SHADER);
    let mode = locate(&w, 331, 0);
    let spec = locate(&w, 50, 0);
    assert_eq!((w[mode + 2], w[mode + 3]), (38, w[spec + 2]));
    let x = w[mode + 3];
    let signed = locate(&w, 21, 1);
    let mut typed = w.clone();
    // Reinsert the specialization after the signed type declaration.
    // LocalSizeId consumes its 32 bits as an unsigned quantity.
    let mut declaration: Vec<_> = typed.drain(spec..spec + 4).collect();
    declaration[1] = w[signed + 1];
    typed.splice(signed..signed, declaration);
    assert_eq!(
        compile_spirv(&bytes(&typed), "main", &[(5, 23)])
            .unwrap()
            .local_size,
        [23, 1, 1]
    );
    assert!(compile_spirv(&bytes(&typed), "main", &[(5, u32::MAX)]).is_err());
    let mut float = w.clone();
    let float_type = float[3];
    float[3] += 1;
    float[spec + 1] = float_type;
    float.splice(spec..spec, [3 << 16 | 22, float_type, 32]);
    assert!(compile_spirv(&bytes(&float), "main", &[]).is_err());
    for (at, bad) in [
        (1, 0x10100),
        (mode, 6 << 16 | 16),
        (mode + 2, 17),
        (mode + 1, 0),
        (mode + 3, 0),
        (mode + 3, w[3]),
        (mode + 3, u32::MAX),
        (mode + 3, w[spec + 1]),
        (mode + 3, w[locate(&w, 61, 0) + 2]),
        (mode + 3, w[locate(&w, 59, 0) + 2]),
        (mode + 4, x),
        (mode + 5, x),
        (spec + 3, 0),
        (spec + 3, 65),
    ] {
        let mut bad_words = w.clone();
        bad_words[at] = bad;
        assert!(
            compile_spirv(&bytes(&bad_words), "main", &[]).is_err(),
            "word {at}, value {bad}"
        );
    }
    let mut duplicate = w.clone();
    duplicate.splice(mode..mode, [6 << 16 | 16, w[mode + 1], 17, 7, 1, 1]);
    assert!(compile_spirv(&bytes(&duplicate), "main", &[]).is_err());
    // A fixed OpConstant is legal too. The same ID can supply all axes.
    let mut fixed = w.clone();
    fixed[mode + 3] = fixed[mode + 4];
    assert_eq!(
        compile_spirv(&bytes(&fixed), "main", &[])
            .unwrap()
            .local_size,
        [1; 3]
    );
}

#[test]
fn local_size_id_cannot_introduce_a_racing_scalar_store_or_inconsistent_workgroup() {
    let mut scalar = words(include_bytes!("shaders/mad.spv"));
    let mode = locate(&scalar, 16, 0);
    let one = scalar[locate(&scalar, 44, 0) + 3];
    let spec = scalar[locate(&scalar, 50, 0) + 2];
    scalar[mode] = 6 << 16 | 331;
    scalar[mode + 2..mode + 6].copy_from_slice(&[38, spec, one, one]);
    let vector = locate(&scalar, 44, 0);
    scalar[vector] = 6 << 16 | 51;
    scalar[vector + 3] = spec;
    let scalar = bytes(&scalar);
    let single = compile_spirv(&scalar, "main", &[(3, 1)]).unwrap();
    assert!(!single.kernel.indexed());
    assert!(compile_spirv(&scalar, "main", &[(3, 2)]).is_err());
    let mut raw = words(RAW);
    let composite = locate(&raw, 51, 0);
    raw[composite] = 6 << 16 | 44;
    assert!(compile_spirv(&bytes(&raw), "main", &[]).is_err());
    for source in [SHADER, RAW] {
        let mut w = words(source);
        for end in 0..w.len() {
            assert!(compile_spirv(&bytes(&w[..end]), "main", &[]).is_err());
        }
        for i in 0..w.len() {
            let old = w[i];
            for value in [0, u32::MAX] {
                w[i] = value;
                if let Ok(m) = compile_spirv(&bytes(&w), "main", &[(5, 8)]) {
                    assert!(matches!(m.local_size, [1..=64, 1, 1]));
                    assert!(m.kernel.indexed());
                }
            }
            w[i] = old;
        }
    }
}

#[test]
fn local_size_id_starts_at_spirv_1_2_and_is_independent_of_dead_vector_constants() {
    // The legacy SSBO uses BufferBlock and a valid pre-1.4 interface list,
    // so changing just the version tests the mode rule in isolation.
    let mut legacy = words(include_bytes!("shaders/indexed-vk-1.0.spv"));
    let mode = locate(&legacy, 16, 0);
    let composite = locate(&legacy, 44, 0);
    legacy[mode] = 6 << 16 | 331;
    legacy[mode + 2] = 38;
    legacy.copy_within(composite + 3..composite + 6, mode + 3);
    legacy[1] = 0x10100;
    assert!(compile_spirv(&bytes(&legacy), "main", &[]).is_err());
    legacy[1] = 0x10200;
    assert_eq!(
        compile_spirv(&bytes(&legacy), "main", &[])
            .unwrap()
            .local_size,
        [7, 1, 1]
    );
    // A conflicting BuiltIn WorkgroupSize would invalidate the bounds proof.
    legacy[mode + 3] = legacy[mode + 4];
    assert!(compile_spirv(&bytes(&legacy), "main", &[]).is_err());

    let mut raw = words(RAW);
    let dead = locate(&raw, 51, 0);
    raw[dead + 3] = raw[dead + 4];
    assert_eq!(
        compile_spirv(&bytes(&raw), "main", &[(5, 9)])
            .unwrap()
            .local_size,
        [9, 1, 1]
    );
}
