//! No device or output handle is fabricated here. Real compiler tokens
//! exercise the same input and grid checks that precede Linux submission.
use super::*;
use g31_abi::{self as abi, Api, ComputeRobust};
use std::{
    mem::offset_of,
    ptr,
    sync::atomic::{AtomicUsize, Ordering},
};

macro_rules! shader {
    ($name:literal) => {
        include_bytes!(concat!(
            "../../../../compiler/tests/shaders/",
            $name,
            ".spv"
        ))
        .as_slice()
    };
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let (words, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    words.iter().copied().map(u32::from_le_bytes).collect()
}
fn api() -> &'static Api {
    // SAFETY: the negotiated root is resident for the test process.
    unsafe { abi::resolve(crate::g31_get_api_v1, abi::ROBUST_FEATURES).unwrap() }
}
fn callbacks() -> &'static ComputeRobust {
    unsafe { api().compute_robust().unwrap() }
}

#[test]
fn no_access_to_a_short_or_partially_negotiated_compute_table() {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn absent() -> *const abi::Compute {
        CALLS.fetch_add(1, Ordering::Relaxed);
        ptr::null()
    }
    assert_eq!(
        abi::ROBUST_FEATURES,
        abi::DOT_FEATURES | abi::COMPUTE_ROBUST
    );
    let root = api();
    let table = callbacks();
    assert_eq!(offset_of!(ComputeRobust, base), 0);
    for (slot, offset) in [
        offset_of!(ComputeRobust, standard),
        offset_of!(ComputeRobust, visibility),
        offset_of!(ComputeRobust, subgroup),
        offset_of!(ComputeRobust, ballot),
        offset_of!(ComputeRobust, dot),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(
            offset,
            size_of::<abi::ComputeDot>() + slot * size_of::<RobustSubmit>()
        );
    }
    let mut old = Api { ..*root };
    old.header.features = abi::DOT_FEATURES;
    // SAFETY: the copied root retains real process-lifetime prefixes.
    // The sentinel returns null and must not be called with a short header.
    unsafe {
        assert!(ptr::eq(old.compute_dot().unwrap(), &table.base));
        assert!(ptr::eq(
            old.compute_ballot().unwrap(),
            &table.base.base.base
        ));
        assert!(old.compute_robust().is_none());
        old.compute = absent;
        let mut required = abi::ROBUST_FEATURES;
        while required != 0 {
            old.header.features = root.header.features & !(1u64 << required.trailing_zeros());
            assert!(old.compute_robust().is_none());
            required &= required - 1;
        }
        old.header = root.header;
        old.header.bytes -= 1;
        assert!(old.compute_robust().is_none());
        old.header = root.header;
        old.header.major += 1;
        assert!(old.compute_robust().is_none());
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);
        old.header = root.header;
        assert!(old.compute_robust().is_none());
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn byte_ranges_include_every_partial_word_but_never_leave_the_backing() {
    for offset in [0u64, 4, 8, 12, (1 << 32) - 4, u64::MAX - 3] {
        for range in 1u64..=3 {
            assert!(span(offset, range, offset + range));
            assert!(!span(offset, range, offset + range - 1));
        }
        assert!(!span(offset, 0, u64::MAX));
        for low in 1..=3 {
            assert!(!span(offset + low, 1, u64::MAX));
        }
    }
    for stride in [4, 16, 32, 64, 128] {
        let end = 65535u64 * 64 * stride;
        for range in [stride - 1, stride, end - 4, end - 1, end, end + 1] {
            assert!(span(12, range, 12 + range));
            assert!(!span(12, range, 11 + range));
        }
    }
    assert!(!span(u64::MAX - 3, 4, u64::MAX));
    assert!(!span(4, u64::MAX, u64::MAX));
}

// Invalid byte counts are tested directly at the production gate as well
// as through the public null-device ABI. The latter cannot reach an ioctl.
fn check_inputs(p: &impl Program, token: Handle, submit: RobustSubmit, count: usize) {
    assert_eq!(p.input_words(), Some(count));
    let raw = [0xabu8; 257];
    let start = raw[1..].as_ptr();
    let expected = count * 4;
    for bytes in (0..=252).chain([usize::MAX - 3, usize::MAX]) {
        assert_eq!(arguments(p, start, bytes, 1), bytes == expected);
        assert_eq!(
            arguments(p, ptr::null(), bytes, 1),
            bytes == 0 && count == 0
        );
    }
    for groups in [0, 1, 2, 65535, 65536, u32::MAX] {
        assert_eq!(
            arguments(p, start, expected, groups),
            (1..=65535).contains(&groups)
        );
        if !(1..=65535).contains(&groups) {
            assert!(p.program(&vec![0; count], groups).is_none());
        }
        // SAFETY: only the matching real token and valid input storage
        // are supplied. Both missing objects must be rejected.
        unsafe {
            for bytes in [0, 1, expected, expected + 1, expected + 4, 252] {
                assert!(
                    submit(null_mut(), token, start, bytes, null_mut(), 4, groups, 3).is_null()
                );
                assert!(
                    submit(
                        null_mut(),
                        token,
                        ptr::null(),
                        bytes,
                        null_mut(),
                        4,
                        groups,
                        1
                    )
                    .is_null()
                );
            }
            assert!(
                submit(
                    null_mut(),
                    null_mut(),
                    start,
                    expected,
                    null_mut(),
                    4,
                    groups,
                    4
                )
                .is_null()
            );
        }
    }
}

#[test]
fn legacy_scalar_indexed_and_uniform_tokens_retain_their_input_order() {
    let table = callbacks();
    let legacy = &unsafe { api().compute_uniforms().unwrap() }.base;
    // SAFETY: the original scalar compiler and destructor own these tokens.
    unsafe {
        for (source, local, n) in [
            (shader!("mad"), 1, 3),
            (shader!("indexed-vk"), 7, 2),
            (shader!("uniform-vk"), 7, 2),
            (shader!("uniform-vk-mixed"), 7, 6),
        ] {
            let mut code = words(source);
            let token =
                (legacy.compile)(code.as_ptr(), code.len(), c"main".as_ptr(), ptr::null(), 0);
            assert!(!token.is_null());
            code.fill(0);
            let p = &*token.cast::<Module>();
            check_inputs(p, token, table.standard, n);
            let values = [
                0x7fff_ffff,
                0x8000_0000,
                0x0102_0304,
                0x0506_0708,
                0x090a_0b0c,
                u32::MAX,
            ];
            let values = &values[..n];
            assert!(p.program(&values[..n - 1], 1).is_none());
            for groups in [1, 2, 65535] {
                if local == 1 && groups != 1 {
                    assert!(p.program(values, groups).is_none());
                    continue;
                }
                let (program, grid) = p.program(values, groups).unwrap();
                assert_eq!(grid.dimensions(), (groups, local));
                let (k, v) = match program {
                    RobustProgram::Scalar(k, v) if local == 1 => (k, v),
                    RobustProgram::Indexed(k, v) if local == 7 => (k, v),
                    _ => panic!("wrong standard operation"),
                };
                assert!(ptr::eq(k, &p.kernel));
                assert_eq!(v, values);
            }
            (legacy.destroy)(token);
        }
    }
}

#[test]
fn compact_ubo_zero_substitution_is_a_word_not_a_missing_argument() {
    let table = callbacks();
    let code = words(shader!("standard-layout/uint4-std430-vulkan1.2-opt"));
    let mut compact = 0;
    // SAFETY: compile_layout shares its immutable token type and destroy
    // callback with the legacy compiler, including reflected UBO words.
    unsafe {
        let token = (table.base.base.compile_layout)(
            code.as_ptr(),
            code.len(),
            c"main".as_ptr(),
            ptr::null(),
            0,
            &mut compact,
        );
        assert!(!token.is_null());
        assert_eq!(compact, 1);
        let p = &*token.cast::<Module>();
        check_inputs(p, token, table.standard, 2);
        let mut reflected = abi::Uniforms::default();
        let uniforms = api().compute_uniforms().unwrap();
        assert!((uniforms.uniforms)(token, &mut reflected));
        assert_eq!(reflected.count, 2);
        assert_eq!(
            [reflected.words[0].offset, reflected.words[1].offset],
            [4, 12]
        );
        for values in [[0, 0], [123, 0], [123, 456]] {
            let (RobustProgram::Indexed(_, actual), grid) = p.program(&values, 3).unwrap() else {
                panic!()
            };
            assert_eq!(actual, values);
            assert_eq!(grid.dimensions(), (3, 7));
        }
        (uniforms.base.destroy)(token);
    }
}

#[test]
fn visibility_and_specialized_subgroup_tokens_keep_their_original_grid() {
    let table = callbacks();
    let subgroup = &table.base.base.base.base;
    let vis = &subgroup.base;
    // SAFETY: source, reflection and specialization arrays remain live
    // during compilation. Each token is destroyed by its original table.
    unsafe {
        for (source, producer) in [
            (shader!("visibility-producer"), true),
            (shader!("visibility-consumer-family-barrier"), false),
        ] {
            let code = words(source);
            let mut info = abi::VisibilityInfo::default();
            let token = (vis.compile_visibility)(
                code.as_ptr(),
                code.len(),
                c"main".as_ptr(),
                ptr::null(),
                0,
                &mut info,
            );
            assert!(!token.is_null());
            let p = &*token.cast::<visibility::Module>();
            let params = [42, 0x8000_0000, u32::MAX];
            let input = if producer { &params[..] } else { &[] };
            check_inputs(p, token, table.visibility, input.len());
            for groups in [1, 3, 65535] {
                let (RobustProgram::Visibility(is_producer, v), grid) =
                    p.program(input, groups).unwrap()
                else {
                    panic!()
                };
                assert_eq!(grid.dimensions(), (groups, 7));
                assert_eq!(is_producer, producer);
                assert_eq!(v, if producer { params } else { [0; 3] });
            }
            (vis.destroy_visibility)(token);
        }
        let code = words(shader!("subgroup-id"));
        for x in [1, 3, 4, 7, 32, 63, 64] {
            let mut info = abi::SubgroupInfo::default();
            let spec = [5, x];
            let token = (subgroup.compile_subgroup)(
                code.as_ptr(),
                code.len(),
                c"main".as_ptr(),
                spec.as_ptr(),
                1,
                &mut info,
            );
            assert!(!token.is_null());
            let p = &*token.cast::<subgroup::Module>();
            check_inputs(p, token, table.subgroup, 0);
            for groups in [1, 3, 65535] {
                let (RobustProgram::Subgroup, grid) = p.program(&[], groups).unwrap() else {
                    panic!()
                };
                assert_eq!(grid.dimensions(), (groups, x));
            }
            (subgroup.destroy_subgroup)(token);
        }
    }
}

#[test]
fn packed_fixed_and_dynamic_ballots_use_only_reflected_words() {
    let table = callbacks();
    let ops = &table.base.base.base;
    for (src, mask, stride) in [
        (shader!("ballot/ballot-vulkan1.2-opt"), 3, 128),
        (shader!("ballot/fixed-vulkan1.2-raw"), 2, 128),
        (shader!("ballot/fixed-vulkan1.2-opt"), 2, 128),
        (shader!("ballot/types-vulkan1.3-opt"), 1, 64),
    ] {
        let code = words(src);
        let mut info = abi::BallotInfo::default();
        // SAFETY: the ballot table alone allocates and releases this type.
        unsafe {
            let token = (ops.compile_ballot)(
                code.as_ptr(),
                code.len(),
                c"main".as_ptr(),
                ptr::null(),
                0,
                &mut info,
            );
            assert!(!token.is_null());
            let p = &*token.cast::<ballot::Program>();
            let n = if stride == 64 { 1 } else { 2 };
            check_inputs(p, token, table.ballot, n);
            assert_eq!(p.info.push_mask, mask);
            assert_eq!(p.used(0), mask & 1 != 0);
            assert_eq!(p.used(1), mask & 2 != 0);
            for source in [0, 1, 2, 3, 4, u32::MAX] {
                let words = [source, 0x8034_ffff];
                let prepared = p.program(&words[..n], 65535);
                if source >= 4 && mask & 1 != 0 {
                    assert!(prepared.is_none());
                    continue;
                }
                let (RobustProgram::Ballot(op, v), grid) = prepared.unwrap() else {
                    panic!()
                };
                assert_eq!(grid.dimensions(), (65535, 8));
                assert_eq!(op, p.op);
                assert_eq!(op.stride(), stride);
                assert_eq!(v[0], if mask & 1 != 0 { source } else { 1 });
                assert_eq!(v[1], if mask & 2 != 0 { words[1] } else { 0 });
            }
            (ops.destroy_ballot)(token);
        }
    }
}

#[test]
fn dot_shapes_consume_exact_packed_words_including_accumulator() {
    let table = callbacks();
    let ops = &table.base;
    for (src, width, lanes, n) in [
        (shader!("dot/packed-vulkan1.2-opt"), 8, 4, 3),
        (shader!("dot/v2i8-vulkan1.1-raw"), 8, 2, 3),
        (shader!("dot/v3i8-vulkan1.2-opt"), 8, 3, 3),
        (shader!("dot/v4i8-vulkan1.3-raw"), 8, 4, 3),
        (shader!("dot/v2i16-vulkan1.0-opt"), 16, 2, 3),
        (shader!("dot/v3i16-vulkan1.2-raw"), 16, 3, 5),
        (shader!("dot/v4i16-vulkan1.3-opt"), 16, 4, 5),
        (shader!("dot/v2i32-vulkan1.0-opt"), 32, 2, 5),
        (shader!("dot/v3i32-vulkan1.2-raw"), 32, 3, 7),
        (shader!("dot/v4i32-vulkan1.3-opt"), 32, 4, 9),
    ] {
        let code = words(src);
        let mut info = abi::DotInfo::default();
        // SAFETY: the dot table alone creates and frees the token.
        unsafe {
            let token = (ops.compile_dot)(
                code.as_ptr(),
                code.len(),
                c"main".as_ptr(),
                ptr::null(),
                0,
                &mut info,
            );
            assert!(!token.is_null());
            let p = &*token.cast::<dot::Module>();
            check_inputs(p, token, table.dot, n);
            let mut params = std::array::from_fn::<_, 9, _>(|i| 0xff80_01f0 + i as u32);
            params[n - 1] = 0x8000_0000;
            for groups in [1, 3, 65535] {
                let (RobustProgram::Dot(shape, data), grid) =
                    p.program(&params[..n], groups).unwrap()
                else {
                    panic!()
                };
                assert_eq!((shape.width(), shape.components()), (width, lanes));
                assert_eq!(data, &params[..n]);
                assert_eq!(grid.dimensions(), (groups, 7));
            }
            (ops.destroy_dot)(token);
        }
    }
}
