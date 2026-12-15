//! Only the core's compile, reflection, validation and lifetime paths are
//! exercised here. Null device and BO values cannot reach GPU submission.
use super::*;
use std::{
    cell::Cell,
    mem::offset_of,
    ptr,
    sync::atomic::{AtomicBool, Ordering},
};

macro_rules! shader {
    ($name:literal) => {
        include_bytes!(concat!(
            "../../../../compiler/tests/shaders/ballot/",
            $name,
            ".spv"
        ))
        .as_slice()
    };
}
macro_rules! pair {
    ($name:literal) => {
        [
            include_bytes!(concat!(
                "../../../../compiler/tests/shaders/ballot/",
                $name,
                "-opt.spv"
            ))
            .as_slice(),
            include_bytes!(concat!(
                "../../../../compiler/tests/shaders/ballot/",
                $name,
                "-raw.spv"
            ))
            .as_slice(),
        ]
    };
}

const BALLOT: BallotOperation = BallotOperation::Ballot { xor: 0xabcd_0000 };
const PACKED: BallotOperation = BallotOperation::Packed {
    xor: [
        0xff00_807f,
        0x9876_ffff,
        0x8000_7e01,
        0x8000_0000,
        0x6000_0007,
    ],
};
const PREDICATE: u32 = 0x8f00_dea5;

fn api() -> &'static abi::Api {
    // SAFETY: the core owns an immutable, process-resident table.
    unsafe { abi::resolve(crate::g31_get_api_v1, abi::BALLOT_FEATURES).unwrap() }
}
fn ops() -> &'static abi::ComputeBallot {
    unsafe { api().compute_ballot().unwrap() }
}

#[test]
fn complete_abi_negotiation_precedes_any_ballot_table_access() {
    static REACHED: AtomicBool = AtomicBool::new(false);
    extern "C" fn absent() -> *const abi::Compute {
        REACHED.store(true, Ordering::Relaxed);
        ptr::null()
    }
    let root = api();
    let table = ops();
    assert_eq!(offset_of!(abi::ComputeBallot, base), 0);
    assert_eq!(
        offset_of!(abi::ComputeBallot, compile_ballot),
        size_of::<abi::ComputeSubgroup>()
    );
    assert_eq!(
        size_of::<abi::ComputeBallot>(),
        size_of::<abi::ComputeSubgroup>() + 3 * size_of::<Handle>()
    );
    assert_eq!(size_of::<BallotInfo>(), 32);
    assert_eq!(offset_of!(BallotInfo, requires), 20);
    assert_eq!(offset_of!(BallotInfo, push_mask), 24);
    assert_eq!(offset_of!(BallotInfo, declared_push_mask), 28);
    assert_eq!(
        abi::BALLOT_FEATURES,
        abi::SUBGROUP_FEATURES | abi::COMPUTE_BALLOT
    );
    let mut old = abi::Api { ..*root };
    old.header.features = abi::SUBGROUP_FEATURES;
    // SAFETY: use a copied root with a short feature mask. Even the
    // callback supplying the table must be skipped for any missing bit.
    unsafe {
        assert!(ptr::eq(old.compute_subgroup().unwrap(), &table.base));
        assert!(old.compute_ballot().is_none());
        old.compute = absent;
        let mut bits = abi::BALLOT_FEATURES;
        while bits != 0 {
            old.header.features = abi::BALLOT_FEATURES & !(1 << bits.trailing_zeros());
            assert!(old.compute_ballot().is_none());
            bits &= bits - 1;
        }
        old.header = root.header;
        old.header.bytes -= 1;
        assert!(old.compute_ballot().is_none());
        assert!(!REACHED.load(Ordering::Relaxed));
        old.header = root.header;
        assert!(old.compute_ballot().is_none());
        assert!(REACHED.load(Ordering::Relaxed));
    }
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let (words, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    words.iter().copied().map(u32::from_le_bytes).collect()
}

fn compiled(bytes: &[u8], specs: &[[u32; 2]]) -> Program {
    let table = ops();
    let mut code = words(bytes);
    let mut specs = specs.to_vec();
    let mut info = BallotInfo::default();
    // SAFETY: application input is live only for compile. Copy metadata
    // from this test-owned token, then use its matching destructor once.
    unsafe {
        let raw = (table.compile_ballot)(
            code.as_ptr(),
            code.len(),
            c"main".as_ptr(),
            specs.as_ptr().cast(),
            specs.len(),
            &mut info,
        );
        assert!(!raw.is_null());
        code.fill(0);
        specs.fill([0; 2]);
        let p = &*raw.cast::<Program>();
        assert_eq!(p.info, info);
        let program = Program {
            info,
            op: p.op,
            source: p.source,
        };
        let data = [0; 8];
        assert!(
            (table.submit_ballot)(
                null_mut(),
                raw,
                data.as_ptr(),
                info.push_bytes as usize,
                null_mut(),
                0,
                1,
                4096
            )
            .is_null()
        );
        (table.destroy_ballot)(raw);
        program
    }
}

fn params(p: &Program, words: [u32; 2]) -> Option<[u32; 2]> {
    let used = Cell::new(0);
    let result = p.params(|at| {
        assert!(at.is_multiple_of(4));
        used.set(used.get() | 1 << (at / 4));
        words[at / 4]
    });
    if result.is_some() {
        assert_eq!(used.get(), p.info.push_mask);
    }
    result
}

#[test]
fn static_sources_ignore_the_first_word_even_when_an_ssa_id_needs_dynamic_support() {
    let fixed = BallotInfo {
        set: 0,
        binding: 0,
        local_x: 8,
        stride: 128,
        push_bytes: 8,
        requires: 0,
        push_mask: 2,
        declared_push_mask: 2,
    };
    for (data, declared_push_mask) in [
        pair!("fixed-vulkan1.1"),
        pair!("fixed-vulkan1.2"),
        pair!("fixed-vulkan1.3"),
    ]
    .into_iter()
    .flat_map(|pair| pair.into_iter().zip([2, 3]))
    {
        let p = compiled(data, &[]);
        assert_eq!(
            p.info,
            BallotInfo {
                declared_push_mask,
                ..fixed
            }
        );
        assert_eq!(p.op, BALLOT);
        assert_eq!(params(&p, [u32::MAX, PREDICATE]), Some([1, PREDICATE]));
    }
    for (data, (requires, declared_push_mask)) in pair!("runtime-constant-vulkan1.2")
        .into_iter()
        .zip([(0, 2), (abi::BALLOT_DYNAMIC, 3)])
    {
        let p = compiled(data, &[]);
        assert_eq!(
            p.info,
            BallotInfo {
                requires,
                declared_push_mask,
                ..fixed
            }
        );
        assert_eq!(params(&p, [u32::MAX, PREDICATE]), Some([1, PREDICATE]));
    }
    for (data, declared_push_mask) in pair!("static-spec-vulkan1.2")
        .into_iter()
        .zip([2, 3])
        .chain([(shader!("assembly-vulkan1.1-opt"), 2)])
    {
        for lane in 0..4 {
            let p = compiled(data, &[[29, lane]]);
            assert_eq!(
                p.info,
                BallotInfo {
                    declared_push_mask,
                    ..fixed
                }
            );
            assert_eq!(params(&p, [u32::MAX, PREDICATE]), Some([lane, PREDICATE]));
        }
    }
}

#[test]
fn raw_and_optimized_dynamic_sources_preserve_all_bits_and_requirements() {
    for data in [pair!("ballot-vulkan1.2"), pair!("ballot-vulkan1.3")]
        .into_iter()
        .flatten()
    {
        let p = compiled(data, &[]);
        assert_eq!(
            p.info,
            BallotInfo {
                set: 0,
                binding: 0,
                local_x: 8,
                stride: 128,
                push_bytes: 8,
                requires: 1,
                push_mask: 3,
                declared_push_mask: 3,
            }
        );
        assert_eq!(p.op, BALLOT);
        for lane in 0..4 {
            for test in [0, 1, 15, PREDICATE, u32::MAX] {
                assert_eq!(params(&p, [lane, test]), Some([lane, test]));
            }
        }
        for lane in [4, 255, u32::MAX] {
            assert_eq!(params(&p, [lane, 1]), None);
        }
    }
    for data in [pair!("types-vulkan1.2"), pair!("types-vulkan1.3")]
        .into_iter()
        .flatten()
    {
        let p = compiled(data, &[]);
        assert_eq!(
            p.info,
            BallotInfo {
                set: 0,
                binding: 0,
                local_x: 8,
                stride: 64,
                push_bytes: 4,
                requires: 63,
                push_mask: 1,
                declared_push_mask: 1,
            }
        );
        assert_eq!(p.op, PACKED);
        assert_eq!(params(&p, [3, PREDICATE]), Some([3, 0]));
        assert_eq!(params(&p, [4, 0]), None);
    }
}

#[test]
fn partial_groups_do_not_imply_an_active_lane_mask_or_shorten_the_final_stride() {
    for (data, requires) in pair!("specialized-vulkan1.2")
        .into_iter()
        .map(|b| (b, 1))
        .chain(pair!("specialized-vulkan1.3").into_iter().map(|b| (b, 65)))
    {
        for local in [1, 2, 3, 7, 31, 63, 64] {
            let p = compiled(data, &[[5, local]]);
            assert_eq!(p.info.local_x, local);
            assert_eq!(p.info.requires, requires);
            assert_eq!((p.info.push_mask, p.info.declared_push_mask), (3, 3));
            assert_eq!(params(&p, [3, PREDICATE]), Some([3, PREDICATE]));
        }
    }
    for (data, stride, protected, push) in [
        (shader!("ballot-vulkan1.2-opt"), 128, 52, 8),
        (shader!("types-vulkan1.2-opt"), 64, 32, 4),
    ] {
        let p = compiled(data, &[]);
        for groups in [1, 3, 65535] {
            let bytes = u64::from(groups) * 8 * stride;
            assert_eq!(
                p.check(12, groups, bytes, 12 + bytes, push)
                    .unwrap()
                    .dimensions(),
                (groups, 8)
            );
            assert!(p.check(12, groups, bytes + 4, 16 + bytes, push).is_some());
            for (at, range, cap) in [
                (2, bytes, 12 + bytes),
                (12, bytes - 1, 12 + bytes),
                (12, bytes - protected, 12 + bytes),
                (12, bytes, 11 + bytes),
                (12, bytes + 4, 12 + bytes),
                (u64::MAX - 3, bytes, u64::MAX),
                (12, u64::MAX, u64::MAX),
            ] {
                assert!(p.check(at, groups, range, cap, push).is_none());
            }
            for n in 0..=12 {
                assert_eq!(p.check(0, groups, bytes, bytes, n).is_some(), n == push);
            }
        }
        for groups in [0, 65536, u32::MAX] {
            assert!(p.check(0, groups, 1 << 32, 1 << 32, push).is_none());
        }
    }
}

#[test]
fn declared_words_must_cover_the_primitive_shape_and_all_push_reads() {
    for (data, allowed) in [
        (shader!("types-vulkan1.2-raw"), &[1][..]),
        (shader!("fixed-vulkan1.2-raw"), &[2, 3]),
        (shader!("ballot-vulkan1.2-opt"), &[3]),
    ] {
        let mut module = ballot::reflect(&words(data), "main", &[]).unwrap();
        for mask in [0, 1, 2, 3, 4, 6, 7, u32::MAX] {
            module.declared_push_mask = mask;
            assert_eq!(
                Program::new(module).is_some(),
                allowed.contains(&mask),
                "{module:?}"
            );
        }
    }
}

#[test]
fn reject_nonuniform_addresses_bad_specializations_and_invalid_abi_pointers() {
    let call = ops().compile_ballot;
    let reject = |code, count, entry, specs, n| {
        let mut info = BallotInfo {
            set: 1,
            binding: 2,
            local_x: 3,
            stride: 4,
            push_bytes: 5,
            requires: 6,
            push_mask: 7,
            declared_push_mask: 8,
        };
        // SAFETY: malformed or absent pointers are rejected before access.
        assert!(unsafe { call(code, count, entry, specs, n, &mut info) }.is_null());
        assert_eq!(info, BallotInfo::default());
    };
    let main = c"main".as_ptr();
    for data in [pair!("nonuniform-vulkan1.2"), pair!("nonuniform-vulkan1.3")]
        .into_iter()
        .flatten()
    {
        let code = words(data);
        reject(code.as_ptr(), code.len(), main, ptr::null(), 0);
    }
    let static_code = words(shader!("static-spec-vulkan1.2-opt"));
    reject(
        static_code.as_ptr(),
        static_code.len(),
        main,
        [29, 4].as_ptr(),
        1,
    );
    let code = words(shader!("specialized-vulkan1.3-opt"));
    let (p, n) = (code.as_ptr(), code.len());
    for values in [&[5u32, 0][..], &[5, 65], &[5, 3, 5, 4], &[7, 1]] {
        reject(p, n, main, values.as_ptr(), values.len() / 2);
    }
    for bad in [0, 4, 5, n - 1] {
        reject(p, bad, main, ptr::null(), 0);
    }
    for name in [ptr::null(), c"wrong".as_ptr(), c"\xff".as_ptr()] {
        reject(p, n, name, ptr::null(), 0);
    }
    let specs = [0u32; 126];
    reject(ptr::null(), n, main, ptr::null(), 0);
    reject(p, n, main, specs.as_ptr(), 63);
    reject(p, n, main, ptr::null(), 1);
    let mut guard = [u32::MAX; 8];
    // SAFETY: misaligned slices start inside valid, sufficiently long arrays.
    unsafe {
        reject(p.cast::<u8>().add(1).cast(), n - 1, main, ptr::null(), 0);
        reject(p, n, main, specs.as_ptr().cast::<u8>().add(1).cast(), 1);
        let odd = guard.as_mut_ptr().cast::<u8>().add(1).cast();
        assert!(call(p, n, main, ptr::null(), 0, odd).is_null());
        assert!(call(p, n, main, ptr::null(), 0, null_mut()).is_null());
        assert_eq!(guard, [u32::MAX; 8]);
        (ops().destroy_ballot)(null_mut());
    }
}
