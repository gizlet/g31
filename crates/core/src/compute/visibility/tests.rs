//! Exercise the core ABI with real SPIR-V. Validation of dispatch geometry
//! and packed arguments is independent of a render file.
use super::*;
use g31_abi::{
    ADDRESS_FEATURES, Api, COMPUTE, COMPUTE_1D, COMPUTE_ADDRESS, COMPUTE_UNIFORMS,
    COMPUTE_VISIBILITY, Compute, ComputeAddress, ComputeVisibility, VISIBILITY_FEATURES,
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

const CASES: [(&[u8], bool, bool); 12] = [
    (shader!("visibility-producer"), true, true),
    (shader!("visibility-consumer"), false, true),
    (shader!("visibility-producer-raw"), true, true),
    (shader!("visibility-consumer-raw"), false, true),
    (shader!("visibility-producer-family"), true, false),
    (shader!("visibility-consumer-family"), false, false),
    (shader!("visibility-producer-family-raw"), true, false),
    (shader!("visibility-consumer-family-raw"), false, false),
    (shader!("visibility-producer-barrier"), true, true),
    (shader!("visibility-consumer-barrier"), false, true),
    (shader!("visibility-producer-family-barrier"), true, false),
    (shader!("visibility-consumer-family-barrier"), false, false),
];

fn words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    chunks.iter().copied().map(u32::from_le_bytes).collect()
}

fn api() -> &'static Api {
    // SAFETY: the core returns a process-resident table.
    unsafe { g31_abi::resolve(crate::g31_get_api_v1, VISIBILITY_FEATURES).unwrap() }
}

fn callbacks() -> &'static ComputeVisibility {
    // SAFETY: the complete feature mask was negotiated with the core.
    unsafe { api().compute_visibility().unwrap() }
}

#[test]
fn old_compute_prefixes_stay_usable_without_accessing_the_visibility_tail() {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn absent() -> *const Compute {
        CALLS.fetch_add(1, Ordering::Relaxed);
        ptr::null()
    }
    let api = api();
    let ops = callbacks();
    assert_eq!(offset_of!(ComputeVisibility, base), 0);
    assert_eq!(
        offset_of!(ComputeVisibility, compile_visibility),
        size_of::<ComputeAddress>()
    );
    assert_eq!(
        size_of::<ComputeVisibility>(),
        size_of::<ComputeAddress>() + 3 * size_of::<Handle>()
    );
    assert_eq!(size_of::<VisibilityInfo>(), 5 * size_of::<u32>());
    assert_eq!(offset_of!(VisibilityInfo, device_scope), 16);
    assert_eq!(VISIBILITY_FEATURES, ADDRESS_FEATURES | COMPUTE_VISIBILITY);
    // SAFETY: copied roots contain only metadata and function pointers.
    // The sentinel returns null and must not be called for any short prefix.
    unsafe {
        let mut old = Api { ..*api };
        old.header.features = ADDRESS_FEATURES;
        assert!(ptr::eq(old.compute_address().unwrap(), &ops.base));
        assert!(ptr::eq(old.compute_uniforms().unwrap(), &ops.base.base));
        assert!(ptr::eq((old.compute)(), &ops.base.base.base));
        assert!(old.compute_visibility().is_none());
        old.compute = absent;
        for bit in [
            COMPUTE,
            COMPUTE_1D,
            COMPUTE_UNIFORMS,
            COMPUTE_ADDRESS,
            COMPUTE_VISIBILITY,
        ] {
            old.header.features = VISIBILITY_FEATURES & !bit;
            assert!(old.compute_visibility().is_none());
        }
        old.header = api.header;
        old.header.bytes -= 1;
        assert!(old.compute_visibility().is_none());
        old.header = api.header;
        old.header.major += 1;
        assert!(old.compute_visibility().is_none());
        assert_eq!(CALLS.load(Ordering::Relaxed), 0);
        old.header = api.header;
        assert!(old.compute_visibility().is_none());
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn reflect_scoped_modules_and_copy_their_descriptor_identity() {
    let ops = callbacks();
    for (bytes, producer, device_scope) in CASES {
        for (set, binding) in [(0, 0), (3, 17)] {
            let mut code = words(bytes);
            if set != 0 {
                // Change only OpDecorate Binding / DescriptorSet. Check that
                // reflection reads the actual encoded ID rather than a default.
                let mut at = 5;
                while at < code.len() {
                    let n = (code[at] >> 16) as usize;
                    assert!(n != 0 && at + n <= code.len());
                    if code[at] as u16 == 71 && n == 4 {
                        match code[at + 2] {
                            33 => code[at + 3] = binding,
                            34 => code[at + 3] = set,
                            _ => (),
                        }
                    }
                    at += n;
                }
            }
            let mut info = VisibilityInfo::default();
            // SAFETY: code, string and outputs remain live through compilation.
            // Only the visibility table owns and destroys this typed token.
            unsafe {
                let token = (ops.compile_visibility)(
                    code.as_ptr(),
                    code.len(),
                    c"main".as_ptr(),
                    ptr::null(),
                    0,
                    &mut info,
                );
                assert!(!token.is_null());
                code.fill(0);
                assert_eq!(
                    info,
                    VisibilityInfo {
                        set,
                        binding,
                        local_x: 7,
                        producer: producer.into(),
                        device_scope: device_scope.into()
                    }
                );
                let m = &*token.cast::<Module>();
                assert_eq!(
                    *m,
                    Module {
                        producer,
                        local_x: 7,
                        set,
                        binding,
                        device_scope
                    }
                );
                let params = [0u8; 12];
                let push = if producer { &params[..] } else { &[] };
                assert!(check(m, 12, 3, 336, 348, push).is_some());
                // Null device and BO ensure the failure is before dispatch.
                assert!(
                    (ops.submit_visibility)(
                        null_mut(),
                        token,
                        push.as_ptr(),
                        push.len(),
                        null_mut(),
                        12,
                        3,
                        336
                    )
                    .is_null()
                );
                (ops.destroy_visibility)(token);
            }
        }
    }
}

#[test]
fn exact_record_tail_checked_addition_and_little_endian_push_contract() {
    let params = [0xffff_fffeu32, 0x8060_4020, u32::MAX];
    let packed = params.map(u32::to_le_bytes);
    for producer in [true, false] {
        let values = if producer { packed.as_flattened() } else { &[] };
        let mut m = Module {
            producer,
            local_x: 7,
            set: 0,
            binding: 0,
            device_scope: true,
        };
        for (groups, local) in [(1, 1), (13, 7), (65535, 64)] {
            m.local_x = local;
            let len = 16 * u64::from(groups) * u64::from(local);
            let offset = 12;
            let (grid, decoded) = check(&m, offset, groups, len, offset + len, values).unwrap();
            assert_eq!(grid.dimensions(), (groups, local));
            assert_eq!(decoded, if producer { params } else { [0; 3] });
            assert!(check(&m, offset, groups, len + 4, offset + len + 4, values).is_some());
            for (at, range, capacity) in [
                (offset, len - 1, offset + len),
                (offset, len, offset + len - 1),
                (offset, len + 4, offset + len),
                (offset, len / 4, offset + len),
                (2, len, 2 + len),
                (u64::MAX - 3, len, u64::MAX),
                (offset, u64::MAX, u64::MAX),
            ] {
                assert!(check(&m, at, groups, range, capacity, values).is_none());
            }
        }
        for n in 0..=16 {
            assert_eq!(
                check(&m, 0, 1, 1024, 1024, &[0; 16][..n]).is_some(),
                n == values.len()
            );
        }
        for groups in [0, 65536, u32::MAX] {
            assert!(check(&m, 0, groups, 1 << 32, 1 << 32, values).is_none());
        }
        for local in [0, 65, u32::MAX] {
            m.local_x = local;
            assert!(check(&m, 0, 1, 4096, 4096, values).is_none());
        }
    }
}

#[test]
fn bad_input_clears_reflection_and_never_issues_a_dispatch() {
    let ops = callbacks();
    let call = ops.compile_visibility;
    let reject = |code, count, entry, specs, n| {
        let mut out = VisibilityInfo {
            set: 9,
            binding: 7,
            local_x: 3,
            producer: 1,
            device_scope: 1,
        };
        // SAFETY: backing arrays outlive each call. The explicit input
        // guards must reject null and unaligned inputs before borrowing.
        let token = unsafe { call(code, count, entry, specs, n, &mut out) };
        assert!(token.is_null());
        assert_eq!(out, VisibilityInfo::default());
    };
    let main = c"main".as_ptr();
    for (bytes, ..) in CASES {
        let words = words(bytes);
        for count in [0, 1, 4, 5, words.len() - 1] {
            reject(words.as_ptr(), count, main, ptr::null(), 0);
        }
        for entry in [ptr::null(), c"wrong".as_ptr(), c"\xff".as_ptr()] {
            reject(words.as_ptr(), words.len(), entry, ptr::null(), 0);
        }
        reject(words.as_ptr(), words.len(), main, [9, 3].as_ptr(), 1);
    }
    for bytes in [shader!("address-direct").as_slice(), shader!("indexed-vk")] {
        let code = words(bytes);
        reject(code.as_ptr(), code.len(), main, ptr::null(), 0);
    }
    let code = words(CASES[0].0);
    let (p, n) = (code.as_ptr(), code.len());
    let oversized = vec![0u32; 32769];
    let specs = [0u32; 126];
    reject(oversized.as_ptr(), oversized.len(), main, ptr::null(), 0);
    reject(ptr::null(), n, main, ptr::null(), 0);
    reject(p, n, main, ptr::null(), 1);
    reject(p, n, main, specs.as_ptr(), 63);
    let mut guard = [0xa5a5_a5a5u32; 6];
    // SAFETY: the deliberately misaligned pointers stay inside live storage.
    unsafe {
        reject(p.cast::<u8>().add(1).cast(), n - 1, main, ptr::null(), 0);
        reject(p, n, main, specs.as_ptr().cast::<u8>().add(1).cast(), 1);
        let odd = guard.as_mut_ptr().cast::<u8>().add(1).cast();
        assert!(call(p, n, main, ptr::null(), 0, odd).is_null());
        assert!(call(p, n, main, ptr::null(), 0, null_mut()).is_null());
        assert_eq!(guard, [0xa5a5_a5a5; 6]);
        assert!(
            (ops.submit_visibility)(null_mut(), null_mut(), ptr::null(), 12, null_mut(), 0, 0, 0)
                .is_null()
        );
        (ops.destroy_visibility)(null_mut());
    }
}
