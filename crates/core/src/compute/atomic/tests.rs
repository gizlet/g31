//! Exercise the negotiated compiler and the exact staging shared by
//! direct and indirect submit. No BO or GPU command data is required.
use super::*;
use g31_abi as abi;
use g31_linux::AtomicOperation;
use std::{mem::MaybeUninit, ptr};

const CAS: &[u8] = include_bytes!("../../../../compiler/tests/shaders/atomic/uint-cas-return.spv");

fn table() -> &'static abi::ComputeAtomic {
    // SAFETY: both tables are immutable statics in this core.
    unsafe {
        abi::resolve(crate::g31_get_api_v1, abi::ATOMIC_FEATURES)
            .unwrap()
            .compute_atomic()
            .unwrap()
    }
}

fn words() -> Vec<u32> {
    CAS.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}

// Only inspect the well-formed, checked-in fixture. Do not hard-code
// result IDs, since generator revisions may renumber declarations.
fn find(w: &[u32], opcode: u16, mut nth: usize) -> usize {
    let mut at = 5;
    while at < w.len() {
        if w[at] as u16 == opcode {
            if nth == 0 {
                return at;
            }
            nth -= 1;
        }
        at += (w[at] >> 16) as usize;
    }
    panic!("fixture opcode {opcode} not found")
}

fn compile_case(w: &[u32], specs: &[[u32; 2]]) -> (Handle, AtomicInfo) {
    let mut body = vec![0u8; w.len() * 4 + 1];
    let start = usize::from(body.as_ptr().cast::<u32>().is_aligned());
    for (chunk, v) in body[start..].as_chunks_mut::<4>().0.iter_mut().zip(w) {
        *chunk = v.to_le_bytes();
    }
    let code = body[start..].as_ptr().cast::<u32>();
    #[repr(align(4))]
    struct Unaligned([u8; 17]);
    let mut entries = Unaligned([0; 17]);
    assert!(specs.len() <= 2);
    for (chunk, v) in entries.0[1..]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(specs.as_flattened())
    {
        *chunk = v.to_ne_bytes();
    }
    let pairs = entries.0[1..].as_ptr().cast::<u32>();
    assert!(!code.is_aligned() && !pairs.is_aligned());
    let mut info = AtomicInfo {
        local_x: u32::MAX,
        ..Default::default()
    };
    // SAFETY: only the byte windows are borrowed and need to be initialized.
    // The C strings and output remain live for both calls.
    let h = unsafe {
        assert!(
            super::super::compile(code, w.len(), c"main".as_ptr(), pairs, specs.len()).is_null()
        );
        (table().compile_atomic)(
            code,
            w.len(),
            c"main".as_ptr(),
            pairs,
            specs.len(),
            &mut info,
        )
    };
    body.fill(0);
    entries.0.fill(0);
    if h.is_null() {
        assert_eq!(info, AtomicInfo::default());
    }
    (h, info)
}

#[test]
fn sparse_cas_stages_only_the_live_unaligned_words_in_operand_order() {
    let mut w = words();
    let first = find(&w, 72, 1);
    let second = find(&w, 72, 2);
    assert_eq!(&w[first + 2..first + 5], &[0, 35, 0]);
    assert_eq!(&w[second + 2..second + 5], &[1, 35, 4]);
    for (step_at, compare_at) in [(0, 4), (16, 4), (244, 0), (4, 244)] {
        w[first + 4] = step_at;
        w[second + 4] = compare_at;
        let (h, info) = compile_case(&w, &[]);
        assert!(!h.is_null());
        let bytes = step_at.max(compare_at) + 4;
        assert_eq!(info.push_bytes, bytes);
        assert_eq!(
            info.push_mask,
            1u64 << (step_at / 4) | 1u64 << (compare_at / 4)
        );
        assert_eq!((info.return_values, info.local_x, info.reserved), (1, 7, 0));
        #[repr(align(4))]
        struct Sparse([MaybeUninit<u8>; 249]);
        let mut b = Sparse([MaybeUninit::uninit(); 249]);
        let (step, compare) = (0x7f80_0001u32, 0x8000_0000u32);
        for (at, value) in [(step_at, step), (compare_at, compare)] {
            for (i, byte) in value.to_le_bytes().into_iter().enumerate() {
                b.0[1 + at as usize + i].write(byte);
            }
        }
        let push = b.0[1..].as_ptr().cast::<u8>();
        // SAFETY: only the selected fields are initialized. Invalid
        // lengths and a null base must fail before any pointer access.
        unsafe {
            let m = &*h.cast::<Counter>();
            let len = bytes as usize;
            let (p, x) = bind(m, push, len).unwrap();
            assert_eq!(x, 7);
            assert_eq!(
                p,
                AtomicProgram {
                    op: AtomicOperation::CompSwap,
                    step,
                    compare,
                    return_values: true
                }
            );
            assert!(bind(m, ptr::null(), len).is_none());
            for bad in [0, len - 1, len + 1, usize::MAX] {
                assert!(bind(m, push, bad).is_none());
            }
            (table().destroy_atomic)(h);
        }
    }
}

#[test]
fn specialization_owns_the_replacement_bits_and_preserves_the_comparator() {
    let mut w = words();
    // Move the replacement operand from a push load to a dedicated
    // specialization constant. The comparator remains at byte four.
    let cas = find(&w, 230, 0);
    let ty = w[cas + 1];
    let replacement = w[cas + 7];
    let load = find(&w, 61, 2);
    let ptr = find(&w, 65, 3);
    assert_eq!(w[load + 2], replacement);
    assert_eq!(w[ptr + 2], w[load + 3]);
    assert_eq!(ptr + 5, load);
    w.drain(ptr..load + 4);
    let function = find(&w, 54, 0);
    let default = 0x8000_0001;
    w.splice(function..function, [4 << 16 | 50, ty, replacement, default]);
    let declarations = find(&w, 19, 0);
    w.splice(
        declarations..declarations,
        [4 << 16 | 71, replacement, 1, 73],
    );
    for step in [None, Some(0x0100_0001), Some(u32::MAX)] {
        let specs = step.map(|s| [73, s]);
        let (h, info) = compile_case(&w, specs.as_slice());
        assert!(!h.is_null());
        assert_eq!((info.push_mask, info.push_bytes), (2, 8));
        // SAFETY: the immutable token is live until the final destroy.
        unsafe {
            let m = &*h.cast::<Counter>();
            let p = m.kernel.resolve_with(|i| (i == 1).then_some(13)).unwrap();
            assert_eq!((p.step, p.compare), (step.unwrap_or(default), 13));
            (table().destroy_atomic)(h);
        }
    }
    for specs in [&[[73, 1], [73, 2]][..], &[[74, 1]]] {
        assert!(compile_case(&w, specs).0.is_null());
    }
}

#[test]
fn unsupported_scope_or_cas_semantics_returns_no_token_or_metadata() {
    let original = words();
    let op = find(&original, 230, 0);
    let scope = original[op + 4];
    let relaxed = original[op + 5];
    for (at, bad) in [(4, relaxed), (5, scope), (6, scope), (3, scope), (7, 0)] {
        let mut w = original.clone();
        w[op + at] = bad;
        assert!(compile_case(&w, &[]).0.is_null());
    }
}
