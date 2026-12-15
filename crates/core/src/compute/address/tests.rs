//! Exercise the negotiated C callbacks with aligned, caller-owned SPIR-V
//! storage. No dispatch device, render file, or substitute BO is needed.
use super::*;
use g31_abi::{
    ADDRESS_DIRECT, ADDRESS_FEATURES, ADDRESS_INDIRECT, ADDRESS_PUBLISH, Api, COMPUTE, COMPUTE_1D,
    COMPUTE_ADDRESS, COMPUTE_UNIFORMS, Compute, ComputeAddress, ComputeUniforms,
};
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
    };
}

const CASES: [(&[u8], u32, u32, u32); 6] = [
    (shader!("address-publish"), ADDRESS_PUBLISH, 1, 24),
    (shader!("address-publish-raw"), ADDRESS_PUBLISH, 1, 24),
    (shader!("address-direct"), ADDRESS_DIRECT, 7, 24),
    (shader!("address-direct-raw"), ADDRESS_DIRECT, 7, 24),
    (shader!("address-indirect"), ADDRESS_INDIRECT, 7, 16),
    (shader!("address-indirect-raw"), ADDRESS_INDIRECT, 7, 16),
];

fn words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    chunks.iter().copied().map(u32::from_le_bytes).collect()
}

fn provider(features: u64) -> &'static Api {
    // SAFETY: the current core owns a static, immutable C table.
    unsafe { g31_abi::resolve(crate::g31_get_api_v1, features).unwrap() }
}

fn callbacks() -> &'static ComputeAddress {
    // SAFETY: the provider negotiated every feature of this subtable.
    unsafe { provider(ADDRESS_FEATURES).compute_address().unwrap() }
}

#[test]
fn extensions_preserve_both_prefixes_and_check_every_feature_before_query() {
    static QUERIES: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn absent() -> *const Compute {
        QUERIES.fetch_add(1, Ordering::Relaxed);
        ptr::null()
    }
    let prior = COMPUTE | COMPUTE_1D | COMPUTE_UNIFORMS;
    let api = provider(ADDRESS_FEATURES);
    let table = callbacks();
    let older = provider(prior);
    assert!(ptr::eq((provider(COMPUTE).compute)(), &table.base.base));
    assert!(ptr::eq(
        unsafe { older.compute_uniforms().unwrap() },
        &table.base
    ));
    assert_eq!(offset_of!(ComputeAddress, base), 0);
    assert_eq!(
        offset_of!(ComputeAddress, buffer_address),
        size_of::<ComputeUniforms>()
    );
    assert_eq!(
        size_of::<ComputeAddress>(),
        size_of::<ComputeUniforms>() + 4 * size_of::<Handle>()
    );
    assert_eq!(size_of::<AddressInfo>(), 12);
    assert_eq!(offset_of!(AddressInfo, operation), 0);
    assert_eq!(offset_of!(AddressInfo, local_x), 4);
    assert_eq!(offset_of!(AddressInfo, push_bytes), 8);
    assert_eq!(
        (ADDRESS_PUBLISH, ADDRESS_DIRECT, ADDRESS_INDIRECT),
        (1, 2, 3)
    );
    assert_eq!(prior | COMPUTE_ADDRESS, ADDRESS_FEATURES);

    let mut truncated = Api {
        compute: absent,
        ..*api
    };
    // SAFETY: the sentinel only returns null. The first cases must not even
    // invoke it before the complete root and all prefixes are available.
    unsafe {
        for bit in [COMPUTE, COMPUTE_1D, COMPUTE_UNIFORMS, COMPUTE_ADDRESS] {
            truncated.header.features = ADDRESS_FEATURES & !bit;
            assert!(truncated.compute_address().is_none());
        }
        truncated.header = api.header;
        truncated.header.bytes -= 1;
        assert!(truncated.compute_address().is_none());
        truncated.header = api.header;
        truncated.header.major += 1;
        assert!(truncated.compute_address().is_none());
        assert_eq!(QUERIES.load(Ordering::Relaxed), 0);
        truncated.header = api.header;
        assert!(truncated.compute_address().is_none());
        assert_eq!(QUERIES.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn publish_direct_and_indirect_have_stable_reflection_for_raw_and_optimized_modules() {
    let ops = callbacks();
    for (bytes, operation, local_x, push_bytes) in CASES {
        let mut code = words(bytes);
        let mut info = AddressInfo::default();
        // SAFETY: all arrays and outputs live through each function call.
        // Only the matching address destructor receives the owned token.
        unsafe {
            let token = (ops.compile_address)(
                code.as_ptr(),
                code.len(),
                c"main".as_ptr(),
                ptr::null(),
                0,
                &mut info,
            );
            assert!(
                !token.is_null(),
                "{operation} ({len} bytes)",
                len = bytes.len()
            );
            assert_eq!(
                info,
                AddressInfo {
                    operation,
                    local_x,
                    push_bytes
                }
            );
            code.fill(0);
            let module = &*token.cast::<Module>();
            assert_eq!((module.op as u32, module.local_x), (operation, local_x));
            assert_eq!(module.op.push_bytes(), push_bytes as usize);
            // A missing dispatch device must short-circuit before any ioctl.
            let push = [0u8; 24];
            let list = [null_mut()];
            assert!(
                (ops.submit_address)(
                    null_mut(),
                    token,
                    push.as_ptr(),
                    push_bytes as usize,
                    1,
                    list.as_ptr(),
                    1
                )
                .is_null()
            );
            (ops.destroy_address)(token);
        }
    }
}

const DIRTY: AddressInfo = AddressInfo {
    operation: 99,
    local_x: 0xfeed_beef,
    push_bytes: u32::MAX,
};

#[test]
fn incomplete_or_non_address_programs_clear_all_reflection_fields() {
    let ops = callbacks();
    let reject = |code: &[u32], name: &CStr, specs: &[[u32; 2]]| {
        let mut out = DIRTY;
        // SAFETY: even a truncated module has a valid aligned prefix.
        let token = unsafe {
            (ops.compile_address)(
                code.as_ptr(),
                code.len(),
                name.as_ptr(),
                specs.as_ptr().cast(),
                specs.len(),
                &mut out,
            )
        };
        assert!(
            token.is_null(),
            "unexpected success with {} words",
            code.len()
        );
        assert_eq!(out, AddressInfo::default());
    };
    for (bytes, ..) in CASES {
        let code = words(bytes);
        for end in 0..code.len() {
            reject(&code[..end], c"main", &[]);
        }
        reject(&code, c"missing", &[]);
        reject(&code, c"\xff", &[]);
        reject(&code, c"main", &[[5, 1]]);
        reject(&code, c"main", &[[0, 0]; 63]);
        // The original storage-descriptor compiler cannot silently consume
        // a physical-address module as an ordinary compute token.
        let old = unsafe {
            (ops.base.base.compile)(code.as_ptr(), code.len(), c"main".as_ptr(), ptr::null(), 0)
        };
        assert!(old.is_null());
    }
    reject(&vec![0u32; 32769], c"main", &[]);
    for bytes in [
        shader!("indexed-vk").as_slice(),
        shader!("mad"),
        shader!("uniform-vk-mixed"),
    ] {
        let code = words(bytes);
        reject(&code, c"main", &[]);
        // SAFETY: old tokens are released only through the original prefix.
        unsafe {
            let old = &ops.base.base;
            let token = (old.compile)(code.as_ptr(), code.len(), c"main".as_ptr(), ptr::null(), 0);
            assert!(!token.is_null());
            let (mut set, mut binding, mut bytes) = (u32::MAX, u32::MAX, u32::MAX);
            assert!((old.reflect)(token, &mut set, &mut binding, &mut bytes));
            (old.destroy)(token);
        }
    }
}

#[test]
fn reject_null_and_misaligned_arrays_without_touching_the_result_guard() {
    let ops = callbacks();
    let code = words(shader!("address-direct"));
    let specs = [0u32; 4];
    let mut guard = [0xa5a5_a5a5u32; 4];
    // SAFETY: the explicit ABI guards must reject null or misaligned
    // pointers before they are accessed. All non-null pointers point
    // inside live allocations large enough for their stated byte ranges.
    unsafe {
        let call = ops.compile_address;
        let main = c"main".as_ptr();
        let n = code.len();
        let raw = code.as_ptr();
        let odd = raw.cast::<u8>().add(1).cast::<u32>();
        let bad_spec = specs.as_ptr().cast::<u8>().add(1).cast::<u32>();
        let bad_out = guard.as_mut_ptr().cast::<u8>().add(1).cast::<AddressInfo>();
        assert!(call(raw, n, main, ptr::null(), 0, null_mut()).is_null());
        assert!(call(raw, n, main, ptr::null(), 0, bad_out).is_null());
        assert_eq!(guard, [0xa5a5_a5a5; 4]);
        for (data, count, entry, values, pairs) in [
            (ptr::null(), n, main, ptr::null(), 0),
            (odd, n - 1, main, ptr::null(), 0),
            (raw, n, ptr::null(), ptr::null(), 0),
            (raw, n, main, ptr::null(), 1),
            (raw, n, main, bad_spec, 1),
        ] {
            let mut out = DIRTY;
            assert!(call(data, count, entry, values, pairs, &mut out).is_null());
            assert_eq!(out, AddressInfo::default());
        }
        assert_eq!((ops.buffer_address)(null_mut(), null_mut()), 0);
        assert!(
            (ops.submit_address)(null_mut(), null_mut(), ptr::null(), 0, 0, ptr::null(), 0)
                .is_null()
        );
        (ops.destroy_address)(null_mut());
    }
}
