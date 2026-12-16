//! Exercise ABI negotiation and the exact typed staging path. Tests use
//! real compiler tokens, with neither a command mapping nor a render fd.
use super::*;
use g31_abi as abi;
use std::{
    ptr,
    sync::atomic::{AtomicUsize, Ordering},
};

macro_rules! words {
    ($name:literal) => {{
        let bytes = include_bytes!(concat!(
            "../../../../compiler/tests/shaders/",
            $name,
            ".spv"
        ));
        let (words, tail) = bytes.as_chunks::<4>();
        assert!(tail.is_empty());
        words
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>()
    }};
}
fn root() -> &'static abi::Api {
    // SAFETY: the provider owns immutable static tables.
    unsafe { abi::resolve(crate::g31_get_api_v1, abi::INDIRECT_FEATURES).unwrap() }
}

#[test]
fn only_complete_indirect_prefixes_are_accessible() {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn absent() -> *const abi::Compute {
        CALLS.fetch_add(1, Ordering::Relaxed);
        ptr::null()
    }
    let original = root();
    // SAFETY: all original entries are process-lifetime. The sentinel
    // reports no table and cannot provide a short prefix by accident.
    unsafe {
        let table = original.compute_indirect().unwrap();
        let mut short = abi::Api { ..*original };
        short.header.features = abi::TIMESTAMP_FEATURES;
        assert!(ptr::eq(&table.base, short.compute_timestamp().unwrap()));
        assert!(short.compute_indirect().is_none());
        short.compute = absent;
        let mut bits = abi::INDIRECT_FEATURES;
        while bits != 0 {
            short.header.features = original.header.features & !(1 << bits.trailing_zeros());
            assert!(short.compute_indirect().is_none());
            bits &= bits - 1;
        }
        short.header = original.header;
        short.header.bytes -= 1;
        assert!(short.compute_indirect().is_none());
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);
        short.header = original.header;
        assert!(short.compute_indirect().is_none());
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn malformed_dispatch_metadata_is_rejected_without_reading_any_bo() {
    // This aligned address is used only to exercise structural validation.
    // Every ABI call below lacks a device, so no BO can be borrowed.
    let ok = IndirectDispatch {
        arguments: ptr::dangling_mut::<Buffer>().cast(),
        offset: 4,
        robust: 0,
        reserved: 0,
    };
    assert!(valid(&ok));
    assert!(valid(&IndirectDispatch { robust: 1, ..ok }));
    assert!(robust::span(ok.offset, 12, 16));
    assert!(!robust::span(ok.offset, 12, 15));
    for bad in [
        IndirectDispatch {
            arguments: null_mut(),
            ..ok
        },
        IndirectDispatch {
            arguments: ptr::dangling_mut::<u8>().cast(),
            ..ok
        },
        IndirectDispatch { offset: 2, ..ok },
        IndirectDispatch {
            offset: u64::MAX - 7,
            ..ok
        },
        IndirectDispatch { robust: 2, ..ok },
        IndirectDispatch { reserved: 1, ..ok },
    ] {
        assert!(!valid(&bad));
    }
    unsafe {
        let ops = root().compute_indirect().unwrap();
        for submit in [
            ops.standard,
            ops.visibility,
            ops.subgroup,
            ops.ballot,
            ops.dot,
            ops.workgroup,
        ] {
            for cmd in [
                ptr::null(),
                ptr::from_ref(&ok),
                ptr::dangling::<u8>().cast(),
            ] {
                assert!(
                    submit(
                        null_mut(),
                        null_mut(),
                        ptr::null(),
                        0,
                        null_mut(),
                        0,
                        4,
                        cmd
                    )
                    .is_null()
                );
            }
        }
    }
}

fn staged<'a, P: Program>(
    p: &'a P,
    params: &[u32],
    out: &'a mut [u32; 62],
) -> Option<(RobustProgram<'a>, u32)> {
    let mut bytes = [0u8; 250];
    let n = 4 * params.len();
    for (word, chunk) in params.iter().zip(bytes[1..].as_chunks_mut::<4>().0) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    let raw = bytes[1..].as_ptr();
    // SAFETY: raw contains the complete initialized push block at a
    // potentially unaligned address. Invalid lengths must fail first.
    unsafe {
        for bad in [1, n + 1, n + 4, 252, usize::MAX] {
            assert!(bind(p, raw, bad, out).is_none());
        }
        if n > 0 {
            assert!(bind(p, ptr::null(), n, out).is_none());
        }
        bind(p, if n == 0 { ptr::null() } else { raw }, n, out)
    }
}

#[test]
fn standard_programs_preserve_scalar_and_indexed_semantics() {
    let compute = unsafe { &*(root().compute)() };
    for (code, params, indexed) in [
        (words!("mad"), vec![1, 2, 3], false),
        (words!("indexed-vk"), vec![0xffff_ffff, 0x807f_ffe3], true),
        (words!("uniform-vk-mixed"), vec![9, 8, 7, 6, 5, 4], true),
    ] {
        // SAFETY: the original compiler issues and owns this token.
        unsafe {
            let token =
                (compute.compile)(code.as_ptr(), code.len(), c"main".as_ptr(), ptr::null(), 0);
            assert!(!token.is_null());
            let p = &*token.cast::<Module>();
            let mut out = [0; 62];
            let result = staged(p, &params, &mut out);
            if indexed {
                let Some((RobustProgram::Indexed(k, v), 7)) = result else {
                    panic!("missing indexed program")
                };
                assert!(ptr::eq(k, &p.kernel));
                assert_eq!(v, params);
            } else {
                let Some((RobustProgram::Scalar(k, v), 1)) = result else {
                    panic!("missing scalar program")
                };
                assert!(ptr::eq(k, &p.kernel));
                assert_eq!(v, params);
            }
            (compute.destroy)(token);
        }
    }
}

#[test]
fn nonuniform_local_shapes_and_typed_inputs_survive_staging() {
    let mut out = [0; 62];
    for local in [0, 1, 7, 32, 63, 64, 65, u32::MAX] {
        let p = subgroup::Module {
            set: 0,
            binding: 0,
            local_x: local,
        };
        let result = staged(&p, &[], &mut out);
        if (1..=64).contains(&local) {
            assert!(matches!(result,Some((RobustProgram::Subgroup,x)) if x==local));
        } else {
            assert!(result.is_none());
        }
    }
    for (src, producer) in [
        (words!("visibility-producer"), true),
        (words!("visibility-consumer-family-barrier"), false),
    ] {
        let p = visibility::compile(&src, "main", &[]).unwrap();
        let words = if producer {
            [0x8000_0000, 7, u32::MAX]
        } else {
            [0; 3]
        };
        let input = if producer { &words[..] } else { &[] };
        let Some((RobustProgram::Visibility(flag, v), 7)) = staged(&p, input, &mut out) else {
            panic!("visibility")
        };
        assert_eq!((flag, v), (producer, words));
    }
    let shape = dot::reflect(&words!("dot/v4i32-vulkan1.3-opt"), "main", &[]).unwrap();
    let params = [1, 2, 3, 4, 5, 6, 7, 8, 9];
    let Some((RobustProgram::Dot(s, v), 7)) = staged(&shape, &params, &mut out) else {
        panic!("dot")
    };
    assert_eq!(s, shape.shape);
    assert_eq!(v, params);
}

#[test]
fn ballot_uses_only_initialized_payload_words() {
    let api = unsafe { root().compute_ballot().unwrap() };
    for (code, fixed) in [
        (words!("ballot/fixed-vulkan1.2-opt"), true),
        (words!("ballot/ballot-vulkan1.2-opt"), false),
    ] {
        let mut info = abi::BallotInfo::default();
        // SAFETY: the ballot compiler supplies this exact token type.
        unsafe {
            let token = (api.compile_ballot)(
                code.as_ptr(),
                code.len(),
                c"main".as_ptr(),
                ptr::null(),
                0,
                &mut info,
            );
            assert!(!token.is_null());
            let p = &*token.cast::<ballot::Program>();
            let mut out = [0; 62];
            let params = [u32::MAX, 0xabcdef01];
            let result = staged(p, &params, &mut out);
            if fixed {
                assert!(matches!(
                    result,
                    Some((RobustProgram::Ballot(_, [1, 0xabcdef01]), 8))
                ));
                assert_eq!(out[0], 0);
            } else {
                assert!(result.is_none());
                assert!(matches!(
                    staged(p, &[3, 4], &mut out),
                    Some((RobustProgram::Ballot(_, [3, 4]), 8))
                ));
            }
            (api.destroy_ballot)(token);
        }
    }
}

#[test]
fn signed_i32_core_stages_unaligned_push_and_uniform_words_exactly() {
    let code = words!("signed-vk");
    // SAFETY: the static core API owns the compute table for the entire test.
    let ops = unsafe { &*(root().compute)() };
    for spec in [0x80000000u32, u32::MAX, 0x7f800001, 0x01000001] {
        let mut pairs = [0x77; 10];
        pairs[1..5].copy_from_slice(&3u32.to_ne_bytes());
        pairs[5..9].copy_from_slice(&spec.to_ne_bytes());
        // SAFETY: the packed specialization words have an intentionally
        // unaligned but complete eight-byte window owned by this test.
        unsafe {
            let h = (ops.compile)(
                code.as_ptr(),
                code.len(),
                c"main".as_ptr(),
                pairs.as_ptr().add(1).cast(),
                1,
            );
            assert!(!h.is_null());
            pairs.fill(0);
            let module = &*h.cast::<Module>();
            assert_eq!(module.kernel.stats().output, g31_compiler::Type::I32);
            assert_eq!(module.push_bytes, 4);
            assert_eq!(module.uniforms.len(), 1);
            let mut out = [0; 62];
            for values in [[u32::MAX, 0x7f80_0001], [0x8000_0000, 0x0100_0001]] {
                let Some((RobustProgram::Indexed(k, words), 7)) = staged(module, &values, &mut out)
                else {
                    panic!()
                };
                assert_eq!(words, values);
                let job = k
                    .job_1d(0x04000000, 0x05000000, 0x06000000, words, 1, 7)
                    .unwrap();
                assert_eq!(
                    &job[328..340],
                    [values[0], values[1], spec]
                        .map(u32::to_le_bytes)
                        .as_flattened()
                );
                let (base, n) =
                    crate::compute::constants(module, values.map(u32::to_le_bytes).as_flattened())
                        .unwrap();
                assert_eq!(&base[..n], words);
            }
            (ops.destroy)(h);
        }
    }
}
