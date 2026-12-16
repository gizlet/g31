//! Exercise the real exported core tables. No render node or live BO is
//! supplied to an ABI submission callback.
use super::*;
use g31_abi::{self as abi, DotInfo};
use std::{
    mem::offset_of,
    ptr,
    sync::atomic::{AtomicUsize, Ordering},
};

macro_rules! spv {
    ($file:literal) => {
        include_bytes!(concat!("../../../compiler/tests/shaders/", $file, ".spv")).as_slice()
    };
}

fn root() -> &'static abi::Api {
    // SAFETY: the core owns process-resident immutable tables.
    unsafe { abi::resolve(crate::g31_get_api_v1, abi::DOT_FEATURES).unwrap() }
}
fn words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    chunks.iter().copied().map(u32::from_le_bytes).collect()
}

#[test]
fn workgroup_table_needs_the_full_negotiated_prefix() {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn missing() -> *const Compute {
        CALLS.fetch_add(1, Ordering::Relaxed);
        ptr::null()
    }
    // SAFETY: copied table fields are immutable process-lifetime entries.
    unsafe {
        let root = abi::resolve(crate::g31_get_api_v1, abi::WORKGROUP_FEATURES).unwrap();
        let ext = root.compute_workgroup().unwrap();
        let mut api = abi::Api { ..*root };
        api.header.features = abi::ROBUST_FEATURES;
        assert!(ptr::eq(&ext.base, api.compute_robust().unwrap()));
        assert!(api.compute_workgroup().is_none());
        assert_eq!((ext.workgroup_limit)(null_mut()), 0);
        api.compute = missing;
        let mut bits = abi::WORKGROUP_FEATURES;
        while bits != 0 {
            api.header.features = root.header.features & !(1u64 << bits.trailing_zeros());
            assert!(api.compute_workgroup().is_none());
            bits &= bits - 1;
        }
        api.header = root.header;
        api.header.bytes -= 1;
        assert!(api.compute_workgroup().is_none());
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);
        api.header = root.header;
        assert!(api.compute_workgroup().is_none());
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn workgroup_metadata_and_tokens_own_the_specialized_shape() {
    // SAFETY: all borrowed argument buffers are aligned, live and readable
    // through the call. No device is passed to a submit callback.
    unsafe {
        let api = root().compute_workgroup().unwrap();
        for (src, maintenance4) in [
            (spv!("workgroup/specialized-vulkan1.1-raw"), 0),
            (spv!("workgroup/specialized-vulkan1.2-opt"), 0),
            (spv!("workgroup/specialized-vulkan1.3-raw"), 1),
        ] {
            for n in [0, 1, 3, 7, 32, 33, 64, 65, u32::MAX] {
                let mut code = words(src);
                let mut spec = [5u32, n];
                let mut info = abi::WorkgroupInfo {
                    local_x: 99,
                    ..Default::default()
                };
                let token = (api.compile_workgroup)(
                    code.as_ptr(),
                    code.len(),
                    c"main".as_ptr(),
                    spec.as_ptr(),
                    1,
                    &mut info,
                );
                code.fill(0);
                spec.fill(0);
                if !(1..=64).contains(&n) {
                    assert!(token.is_null());
                    assert_eq!(info, abi::WorkgroupInfo::default());
                    continue;
                }
                assert!(!token.is_null());
                assert_eq!(
                    info,
                    abi::WorkgroupInfo {
                        set: 0,
                        binding: 0,
                        local_x: n,
                        maintenance4
                    }
                );
                let module = &*token.cast::<g31_compiler::workgroup::Module>();
                assert_eq!(module.program.local(), n);
                assert!(
                    (api.submit_workgroup)(
                        null_mut(),
                        token,
                        [1u8; 4].as_ptr(),
                        4,
                        null_mut(),
                        0,
                        1,
                        1
                    )
                    .is_null()
                );
                (api.destroy_workgroup)(token);
            }
        }
        let code = words(spv!("workgroup/wls-vulkan1.2-opt"));
        let mut info = abi::WorkgroupInfo::default();
        for (len, entry, count) in [
            (code.len(), c"missing", 0),
            (4, c"main", 0),
            (code.len(), c"main", 1),
            (code.len(), c"main", 63),
            (code.len() - 1, c"main", 0),
        ] {
            info.local_x = 1;
            assert!(
                (api.compile_workgroup)(
                    code.as_ptr(),
                    len,
                    entry.as_ptr(),
                    ptr::null(),
                    count,
                    &mut info
                )
                .is_null()
            );
            assert_eq!(info, abi::WorkgroupInfo::default());
        }
        (api.destroy_workgroup)(null_mut());
    }
}

#[test]
fn negotiate_each_complete_prefix_before_reading_the_table() {
    static LOOKUPS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn absent() -> *const Compute {
        LOOKUPS.fetch_add(1, Ordering::Relaxed);
        ptr::null()
    }
    extern "C" fn unaligned() -> *const Compute {
        ptr::dangling::<u8>().cast()
    }
    let api = root();
    assert_eq!(
        abi::LAYOUT_FEATURES,
        abi::BALLOT_FEATURES | abi::COMPUTE_LAYOUT
    );
    assert_eq!(abi::DOT_FEATURES, abi::LAYOUT_FEATURES | abi::COMPUTE_DOT);
    assert_eq!(offset_of!(abi::ComputeLayout, base), 0);
    assert_eq!(offset_of!(abi::ComputeDot, base), 0);
    assert_eq!(
        offset_of!(abi::ComputeLayout, compile_layout),
        size_of::<abi::ComputeBallot>()
    );
    assert_eq!(
        offset_of!(abi::ComputeDot, compile_dot),
        size_of::<abi::ComputeLayout>()
    );
    assert_eq!(
        size_of::<abi::ComputeLayout>(),
        size_of::<abi::ComputeBallot>() + size_of::<Handle>()
    );
    assert_eq!(
        size_of::<abi::ComputeDot>(),
        size_of::<abi::ComputeLayout>() + 3 * size_of::<Handle>()
    );
    let mut old = abi::Api { ..*api };
    // SAFETY: the real provider stays live. Test callbacks do not return
    // readable memory and must be rejected before any extension is read.
    unsafe {
        let dot = api.compute_dot().unwrap();
        assert!(ptr::eq(api.compute_layout().unwrap(), &dot.base));
        old.header.features = abi::LAYOUT_FEATURES;
        assert!(old.compute_dot().is_none());
        assert!(ptr::eq(old.compute_layout().unwrap(), &dot.base));
        old.header.features = abi::BALLOT_FEATURES;
        assert!(old.compute_dot().is_none());
        assert!(old.compute_layout().is_none());
        assert!(ptr::eq(old.compute_ballot().unwrap(), &dot.base.base));

        old.compute = absent;
        for needed in [abi::LAYOUT_FEATURES, abi::DOT_FEATURES] {
            let mut remaining = needed;
            while remaining != 0 {
                old.header.features = needed & !(1 << remaining.trailing_zeros());
                if needed == abi::LAYOUT_FEATURES {
                    assert!(old.compute_layout().is_none());
                }
                assert!(old.compute_dot().is_none());
                remaining &= remaining - 1;
            }
        }
        old.header = api.header;
        old.header.bytes -= 1;
        assert!(old.compute_layout().is_none());
        assert!(old.compute_dot().is_none());
        old.header = api.header;
        old.header.major += 1;
        assert!(old.compute_layout().is_none());
        assert!(old.compute_dot().is_none());
        assert_eq!(LOOKUPS.load(Ordering::Relaxed), 0);
        old.header = api.header;
        assert!(old.compute_layout().is_none());
        assert!(old.compute_dot().is_none());
        assert_eq!(LOOKUPS.load(Ordering::Relaxed), 2);
        old.compute = unaligned;
        assert!(old.compute_layout().is_none());
        assert!(old.compute_dot().is_none());
    }
}

#[test]
fn layout_tokens_share_reflection_and_ownership_with_the_original_compute_prefix() {
    let api = root();
    // SAFETY: each successfully created executable is consumed once by
    // the original Compute destructor, after the borrowed queries finish.
    unsafe {
        let old = &*(api.compute)();
        let layout = api.compute_layout().unwrap();
        let uniforms = api.compute_uniforms().unwrap();
        for (bytes, compact, offsets) in [
            (
                spv!("standard-layout/uint4-std430-vulkan1.2-opt"),
                true,
                [4, 12],
            ),
            (
                spv!("standard-layout/uint4-std140-vulkan1.2-opt"),
                false,
                [16, 48],
            ),
            (
                spv!("standard-layout/rows-std430-vulkan1.1-raw"),
                true,
                [12, 16],
            ),
            (
                spv!("standard-layout/rows-std140-vulkan1.3-raw"),
                false,
                [20, 32],
            ),
            (
                spv!("standard-layout/aligned-std430-vulkan1.2-opt"),
                false,
                [4, 28],
            ),
            // Same reflected words. The unused compact member survives
            // only in the unoptimized declaration.
            (
                spv!("standard-layout/latent-std430-vulkan1.2-raw"),
                true,
                [0, 4],
            ),
            (
                spv!("standard-layout/latent-std430-vulkan1.2-opt"),
                false,
                [0, 4],
            ),
        ] {
            let mut code = words(bytes);
            let legacy = (old.compile)(code.as_ptr(), code.len(), c"main".as_ptr(), ptr::null(), 0);
            assert_eq!(legacy.is_null(), compact);
            let mut flag = u32::MAX;
            let handle = (layout.compile_layout)(
                code.as_ptr(),
                code.len(),
                c"main".as_ptr(),
                ptr::null(),
                0,
                &mut flag,
            );
            assert!(!handle.is_null());
            assert_eq!(flag, u32::from(compact));
            code.fill(0);
            for token in [legacy, handle].into_iter().filter(|p| !p.is_null()) {
                let (mut set, mut binding, mut len) = (u32::MAX, u32::MAX, u32::MAX);
                assert!((old.reflect)(token, &mut set, &mut binding, &mut len));
                assert_eq!((set, binding, len), (0, 0, 0));
                let (mut local, mut indexed) = (0, 0);
                assert!((old.grid)(token, &mut local, &mut indexed));
                assert_eq!((local, indexed), (7, 1));
                let mut slots = Uniforms::default();
                assert!((uniforms.uniforms)(token, &mut slots));
                assert_eq!(slots.count, 2);
                assert_eq!(
                    slots.words[..2],
                    offsets.map(|offset| UniformWord {
                        set: 0,
                        binding: 3,
                        offset
                    })
                );
                assert!(
                    slots.words[2..]
                        .iter()
                        .all(|w| *w == UniformWord::default())
                );
                (old.destroy)(token);
            }
        }
        (old.destroy)(null_mut());
    }
}

fn verify_dot(bytes: &[u8], expected: DotInfo, specs: &[[u32; 2]]) {
    let mut code = words(bytes);
    let mut specs = specs.to_vec();
    let mut info = DotInfo::default();
    // SAFETY: the real dot table produces a private dot::Module token.
    // Borrow the token only within this test before its final release.
    unsafe {
        let ops = root().compute_dot().unwrap();
        let token = (ops.compile_dot)(
            code.as_ptr(),
            code.len(),
            c"main".as_ptr(),
            specs.as_ptr().cast(),
            specs.len(),
            &mut info,
        );
        assert!(!token.is_null(), "{expected:?}");
        assert_eq!(info, expected);
        code.fill(0);
        specs.fill([0; 2]);
        let module = &*token.cast::<g31_compiler::dot::Module>();
        assert_eq!(
            (module.shape.width(), module.shape.components()),
            (info.width, info.components)
        );
        assert_eq!(
            (module.packed, module.maintenance4),
            (info.packed != 0, info.maintenance4 != 0)
        );
        let n = 4 * (2 * (info.width * info.components).div_ceil(32) + 1) as usize;
        assert_eq!(module.shape.push_words() * 4, n);
        for groups in [1, 3, 65535] {
            let required = u64::from(groups) * u64::from(info.local_x) * 32;
            let capacity = 12 + required;
            let check =
                |size, offset, range, cap| dot::check(module, size, offset, groups, range, cap);
            let grid = check(n, 12, required, capacity).unwrap();
            assert_eq!(grid.dimensions(), (groups, expected.local_x));
            assert!(check(n, 12, required + 4, capacity + 4).is_some());
            for short in [1, 8] {
                assert!(check(n, 12, required - short, capacity).is_none());
            }
            assert!(check(n - 4, 12, required, capacity).is_none());
            assert!(check(n + 4, 12, required, capacity).is_none());
            assert!(check(n, 10, required, capacity).is_none());
            assert!(check(n, 12, required, capacity - 1).is_none());
            assert!(check(n, 12, u64::MAX, u64::MAX).is_none());
            assert!(check(n, u64::MAX - 3, required, u64::MAX).is_none());
        }
        for groups in [0, 65536, u32::MAX] {
            assert!(dot::check(module, n, 0, groups, 1 << 30, 1 << 30).is_none());
        }
        assert!(
            (ops.submit_dot)(
                null_mut(),
                token,
                ptr::null(),
                n,
                null_mut(),
                12,
                3,
                1 << 20
            )
            .is_null()
        );
        (ops.destroy_dot)(token);
    }
}

#[test]
fn compiler_tokens_preserve_operand_layout_and_specialized_grid_after_the_call() {
    for (bytes, width, components, packed) in [
        (spv!("dot/packed-vulkan1.0-opt"), 8, 4, 1),
        (spv!("dot/packed-core"), 8, 4, 1),
        (spv!("dot/v2i8-vulkan1.1-raw"), 8, 2, 0),
        (spv!("dot/v3i8-vulkan1.2-opt"), 8, 3, 0),
        (spv!("dot/v4i8-vulkan1.3-raw"), 8, 4, 0),
        (spv!("dot/v2i16-vulkan1.0-opt"), 16, 2, 0),
        (spv!("dot/v3i16-vulkan1.2-raw"), 16, 3, 0),
        (spv!("dot/v4i16-vulkan1.3-opt"), 16, 4, 0),
        (spv!("dot/v2i32-vulkan1.0-opt"), 32, 2, 0),
        (spv!("dot/v3i32-vulkan1.2-raw"), 32, 3, 0),
        (spv!("dot/v4i32-vulkan1.3-opt"), 32, 4, 0),
    ] {
        verify_dot(
            bytes,
            DotInfo {
                width,
                components,
                packed,
                local_x: 7,
                ..Default::default()
            },
            &[],
        );
    }
    for (bytes, maintenance4) in [
        (spv!("dot/specialized-vulkan1.2-raw"), 0),
        (spv!("dot/specialized-vulkan1.3-opt"), 1),
    ] {
        for local_x in [1, 7, 16, 64] {
            verify_dot(
                bytes,
                DotInfo {
                    width: 8,
                    components: 4,
                    packed: 1,
                    local_x,
                    maintenance4,
                    ..Default::default()
                },
                &[[5, local_x]],
            );
        }
    }
}

#[test]
fn failures_clear_writable_outputs_and_reject_unusable_pointers() {
    let compact = words(spv!("standard-layout/uint4-std430-vulkan1.2-opt"));
    let packed = words(spv!("dot/specialized-vulkan1.3-opt"));
    let name = c"main".as_ptr();
    let null = ptr::null();
    // SAFETY: non-null inputs stay live. Counts outside the ABI limits
    // are rejected before slicing. The unaligned outputs must not be written.
    unsafe {
        let ops = root().compute_dot().unwrap();
        let layout = ops.base.compile_layout;
        let dot = ops.compile_dot;
        let mut guard = [0xaaaa_aaaau32; 9];
        let misaligned = guard.as_mut_ptr().cast::<u8>().add(1);
        for out in [null_mut(), misaligned.cast()] {
            assert!(layout(compact.as_ptr(), compact.len(), name, null, 0, out).is_null());
            assert!(dot(packed.as_ptr(), packed.len(), name, null, 0, out.cast()).is_null());
        }
        assert_eq!(guard, [0xaaaa_aaaa; 9]);
        let invalid_name = [0xffu8, 0];
        let broken = words(spv!("standard-layout/straddle-scalar-vulkan1.2-raw"));
        for (input, len, entry, specs, count) in [
            (null, packed.len(), name, null, 0),
            (packed.as_ptr(), 4, name, null, 0),
            (packed.as_ptr(), 32769, name, null, 0),
            (packed.as_ptr(), packed.len(), ptr::null(), null, 0),
            (
                packed.as_ptr(),
                packed.len(),
                invalid_name.as_ptr().cast(),
                null,
                0,
            ),
            (packed.as_ptr(), packed.len(), c"missing".as_ptr(), null, 0),
            (packed.as_ptr(), packed.len(), name, null, 1),
            (packed.as_ptr(), packed.len(), name, packed.as_ptr(), 63),
            (broken.as_ptr(), broken.len(), name, null, 0),
        ] {
            let mut flag = u32::MAX;
            assert!(layout(input, len, entry, specs, count, &mut flag).is_null());
            assert_eq!(flag, 0);
            let mut info = DotInfo {
                local_x: 7,
                width: 8,
                components: 4,
                packed: 1,
                maintenance4: 1,
                set: 1,
                binding: 3,
            };
            assert!(dot(input, len, entry, specs, count, &mut info).is_null());
            assert_eq!(info, DotInfo::default());
        }
        for entries in [&[5u32, 0][..], &[5, 65], &[5, 3, 5, 4]] {
            let mut info = DotInfo {
                components: 4,
                ..Default::default()
            };
            assert!(
                dot(
                    packed.as_ptr(),
                    packed.len(),
                    name,
                    entries.as_ptr(),
                    entries.len() / 2,
                    &mut info
                )
                .is_null()
            );
            assert_eq!(info, DotInfo::default());
        }
        let mut info = DotInfo {
            width: 8,
            ..Default::default()
        };
        assert!(
            dot(
                packed.as_ptr(),
                packed.len(),
                name,
                misaligned.cast(),
                1,
                &mut info
            )
            .is_null()
        );
        assert_eq!(info, DotInfo::default());
        (ops.destroy_dot)(null_mut());
    }
}
