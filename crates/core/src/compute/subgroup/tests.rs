//! Negotiate the actual core table. Compilation owns no render state and
//! geometry checks do not require a device or an addressable allocation.
use super::*;
use g31_abi::{
    Api, COMPUTE_SUBGROUP, Compute, ComputeSubgroup, ComputeVisibility, SUBGROUP_FEATURES,
    SUBGROUP_SIZE, VISIBILITY_FEATURES,
};
use std::{
    mem::offset_of,
    ptr,
    sync::atomic::{AtomicBool, Ordering},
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
const FIXED: [(&[u8], u32); 6] = [
    (shader!("subgroup-4"), 4),
    (shader!("subgroup-7"), 7),
    (shader!("subgroup-7-raw"), 7),
    (shader!("subgroup-8"), 8),
    (shader!("subgroup-16"), 16),
    (shader!("subgroup-barrier"), 8),
];
const SPECIALIZED: [&[u8]; 3] = [
    shader!("subgroup-id"),
    shader!("subgroup-id-raw"),
    shader!("subgroup-id-legacy"),
];

fn words(data: &[u8]) -> Vec<u32> {
    let (chunks, tail) = data.as_chunks::<4>();
    assert!(tail.is_empty());
    chunks.iter().copied().map(u32::from_le_bytes).collect()
}
fn api() -> &'static Api {
    // SAFETY: negotiated process-resident core table.
    unsafe { g31_abi::resolve(crate::g31_get_api_v1, SUBGROUP_FEATURES).unwrap() }
}
fn callbacks() -> &'static ComputeSubgroup {
    unsafe { api().compute_subgroup().unwrap() }
}

#[test]
fn subgroup_tail_requires_the_complete_compute_prefix() {
    static CALLED: AtomicBool = AtomicBool::new(false);
    extern "C" fn missing() -> *const Compute {
        CALLED.store(true, Ordering::Relaxed);
        ptr::null()
    }
    assert_eq!(SUBGROUP_FEATURES, VISIBILITY_FEATURES | COMPUTE_SUBGROUP);
    assert_eq!(SUBGROUP_SIZE, 4);
    assert_eq!(SUBGROUP_STRIDE, 32);
    assert_eq!(size_of::<SubgroupInfo>(), 12);
    assert_eq!(offset_of!(SubgroupInfo, local_x), 8);
    assert_eq!(offset_of!(ComputeSubgroup, base), 0);
    assert_eq!(
        offset_of!(ComputeSubgroup, compile_subgroup),
        size_of::<ComputeVisibility>()
    );
    let table = callbacks();
    let mut old = Api { ..*api() };
    old.header.features = VISIBILITY_FEATURES;
    // SAFETY: this local root copies immutable callbacks only. Querying
    // an absent tail must not dereference a larger table.
    unsafe {
        assert!(ptr::eq(old.compute_visibility().unwrap(), &table.base));
        assert!(old.compute_subgroup().is_none());
        old.compute = missing;
        let mut bits = SUBGROUP_FEATURES;
        while bits != 0 {
            old.header.features = SUBGROUP_FEATURES & !(1 << bits.trailing_zeros());
            assert!(old.compute_subgroup().is_none());
            bits &= bits - 1;
        }
        old.header = api().header;
        old.header.bytes -= 1;
        assert!(old.compute_subgroup().is_none());
        assert!(!CALLED.load(Ordering::Relaxed));
        old.header = api().header;
        assert!(old.compute_subgroup().is_none());
        assert!(CALLED.load(Ordering::Relaxed));
    }
}

fn reflect(mut code: Vec<u32>, mut specs: Vec<[u32; 2]>, expected: SubgroupInfo) {
    let table = callbacks();
    let mut info = SubgroupInfo::default();
    // SAFETY: all arrays are aligned and live through compilation. Only the
    // matching destructor receives the token and dispatch uses no device.
    unsafe {
        let token = (table.compile_subgroup)(
            code.as_ptr(),
            code.len(),
            c"main".as_ptr(),
            specs.as_ptr().cast(),
            specs.len(),
            &mut info,
        );
        assert!(!token.is_null(), "{expected:?}");
        code.fill(0);
        specs.fill([0; 2]);
        assert_eq!(info, expected);
        let m = &*token.cast::<Module>();
        assert_eq!(
            (m.set, m.binding, m.local_x),
            (expected.set, expected.binding, expected.local_x)
        );
        let n = u64::from(m.local_x) * 3 * 32;
        assert_eq!(
            check(m, 4, 3, n, 4 + n).unwrap().dimensions(),
            (3, m.local_x)
        );
        assert!((table.submit_subgroup)(null_mut(), token, null_mut(), 4, 3, n).is_null());
        (table.destroy_subgroup)(token);
    }
}

#[test]
fn raw_optimized_and_specialized_programs_capture_set_binding_and_local_size() {
    for (bytes, local_x) in FIXED {
        let mut code = words(bytes);
        reflect(
            code.clone(),
            vec![],
            SubgroupInfo {
                local_x,
                ..Default::default()
            },
        );
        let mut pos = 5;
        while pos < code.len() {
            let n = (code[pos] >> 16) as usize;
            assert!(n > 0 && n <= code.len() - pos);
            if n == 4 && code[pos] as u16 == 71 {
                match code[pos + 2] {
                    33 => code[pos + 3] = 29,
                    34 => code[pos + 3] = 2,
                    _ => (),
                }
            }
            pos += n;
        }
        reflect(
            code,
            vec![],
            SubgroupInfo {
                set: 2,
                binding: 29,
                local_x,
            },
        );
    }
    for data in SPECIALIZED {
        reflect(
            words(data),
            vec![],
            SubgroupInfo {
                local_x: 4,
                ..Default::default()
            },
        );
        for local_x in [1, 2, 3, 4, 5, 7, 8, 31, 32, 63, 64] {
            reflect(
                words(data),
                vec![[5, local_x]],
                SubgroupInfo {
                    local_x,
                    ..Default::default()
                },
            );
        }
    }
}

#[test]
fn descriptor_must_cover_the_unwritten_guard_on_the_last_lane() {
    for local_x in 1..=64 {
        let m = Module {
            set: 0,
            binding: 0,
            local_x,
        };
        for groups in [1, 2, 3, 257, 65535] {
            let bytes = u64::from(local_x) * u64::from(groups) * 32;
            let cap = 12 + bytes;
            assert_eq!(
                check(&m, 12, groups, bytes, cap).unwrap().dimensions(),
                (groups, local_x)
            );
            assert!(check(&m, 12, groups, bytes + 4, cap + 4).is_some());
            for (base, n, capacity) in [
                (12, bytes - 12, cap),
                (12, bytes - 1, cap),
                (12, bytes, cap - 1),
                (12, bytes + 4, cap),
                (2, bytes, cap),
                (u64::MAX - 3, bytes, u64::MAX),
                (12, u64::MAX, u64::MAX),
            ] {
                assert!(check(&m, base, groups, n, capacity).is_none());
            }
        }
    }
    for (local_x, groups) in [(0, 1), (65, 1), (7, 0), (64, 65536), (1, u32::MAX)] {
        let m = Module {
            set: 0,
            binding: 0,
            local_x,
        };
        assert!(check(&m, 0, groups, 1 << 32, 1 << 32).is_none());
    }
}

#[test]
fn malformed_spirv_specs_and_abi_arguments_never_leave_a_stale_result() {
    let ops = callbacks();
    let compile = ops.compile_subgroup;
    let reject = |code, count, entry, specs, n| {
        let mut out = SubgroupInfo {
            set: 2,
            binding: 29,
            local_x: 7,
        };
        // SAFETY: each null or unaligned pointer is rejected before access.
        assert!(unsafe { compile(code, count, entry, specs, n, &mut out) }.is_null());
        assert_eq!(out, SubgroupInfo::default());
    };
    let main = c"main".as_ptr();
    for data in [
        shader!("visibility-consumer").as_slice(),
        shader!("address-indirect"),
        shader!("indexed-vk"),
    ] {
        let w = words(data);
        reject(w.as_ptr(), w.len(), main, ptr::null(), 0);
    }
    for data in SPECIALIZED {
        let w = words(data);
        let (p, n) = (w.as_ptr(), w.len());
        for count in [0, 4, 5, n - 1] {
            reject(p, count, main, ptr::null(), 0);
        }
        for entry in [ptr::null(), c"absent".as_ptr(), c"\xff".as_ptr()] {
            reject(p, n, entry, ptr::null(), 0);
        }
        for spec in [&[5u32, 0][..], &[5, 65], &[5, 4, 5, 7], &[4, 7]] {
            reject(p, n, main, spec.as_ptr(), spec.len() / 2);
        }
    }
    let w = words(SPECIALIZED[0]);
    let (p, n) = (w.as_ptr(), w.len());
    let spec = [0u32; 126];
    reject(ptr::null(), n, main, ptr::null(), 0);
    reject(p, n, main, ptr::null(), 1);
    reject(p, n, main, spec.as_ptr(), 63);
    let mut guard = [0xabad_1deau32; 4];
    // SAFETY: even the deliberately unaligned pointers point into owned
    // storage. No actual device or buffer handle is passed to submit.
    unsafe {
        reject(p.cast::<u8>().add(1).cast(), n - 1, main, ptr::null(), 0);
        reject(p, n, main, spec.as_ptr().cast::<u8>().add(1).cast(), 1);
        let odd = guard.as_mut_ptr().cast::<u8>().add(1).cast();
        assert!(compile(p, n, main, ptr::null(), 0, odd).is_null());
        assert!(compile(p, n, main, ptr::null(), 0, null_mut()).is_null());
        assert_eq!(guard, [0xabad_1dea; 4]);
        assert!((ops.submit_subgroup)(null_mut(), null_mut(), null_mut(), 0, 0, 0).is_null());
        (ops.destroy_subgroup)(null_mut());
    }
}
