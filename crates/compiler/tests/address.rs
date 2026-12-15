//! The raw/optimized glslang programs have distinct ID numbering, debug
//! records, scalar locals and redundant pointer loads. Both must prove
//! exactly the same physical memory effects.
use g31_compiler::address::{
    Module,
    Operation::{self, *},
    compile,
};

const P: &[u8] = include_bytes!("shaders/address-publish.spv");
const D: &[u8] = include_bytes!("shaders/address-direct.spv");
const I: &[u8] = include_bytes!("shaders/address-indirect.spv");
const CASES: [(&[u8], Operation); 6] = [
    (P, Publish),
    (D, Direct),
    (I, Indirect),
    (include_bytes!("shaders/address-publish-raw.spv"), Publish),
    (include_bytes!("shaders/address-direct-raw.spv"), Direct),
    (include_bytes!("shaders/address-indirect-raw.spv"), Indirect),
];
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}
fn find(w: &[u32], op: u16, nth: usize) -> usize {
    let mut remaining = nth;
    let mut i = 5;
    while i < w.len() {
        if w[i] as u16 == op {
            if remaining == 0 {
                return i;
            }
            remaining -= 1;
        }
        i += (w[i] >> 16) as usize;
    }
    panic!("fixture lacks instruction {op}:{nth}")
}
#[test]
fn glslang_reference_and_optimized_programs_reflect_the_same_access_contract() {
    for (src, op) in CASES {
        let w = words(src);
        let result = compile(&w, "main", &[]);
        assert_eq!(
            result,
            Ok(Module {
                op,
                local_x: if op == Publish { 1 } else { 7 }
            }),
            "{op:?}"
        );
        assert!(compile(&w, "renamed", &[]).is_err());
        assert!(compile(&w, "main", &[[5, 1]]).is_err());
        let mut renamed = w;
        let main = find(&renamed, 15, 0);
        renamed[main + 3] = u32::from_le_bytes(*b"draw");
        assert_eq!(compile(&renamed, "draw", &[]), result);
    }
}

fn reject(w: &[u32], at: usize, bad: u32) {
    let mut copy = w.to_vec();
    assert_ne!(copy[at], bad);
    copy[at] = bad;
    assert!(
        compile(&copy, "main", &[]).is_err(),
        "word {at}, value {bad}"
    );
}

#[test]
fn local_size_is_a_proved_dimension_including_id_specialization() {
    for (bytes, op) in CASES {
        let mut w = words(bytes);
        let mode = find(&w, 16, 0);
        let group = find(&w, 44, 0);
        let const_id = w[group + 3];
        let mut i = 5;
        while w[i] as u16 != 43 || w[i + 2] != const_id {
            i += (w[i] >> 16) as usize;
        }
        reject(&w, mode + 3, 2);
        reject(&w, mode + 4, 2);
        reject(&w, mode + 5, 2);
        for n in [0, 1, 2, 7, 31, 64, 65, u32::MAX] {
            w[mode + 3] = n;
            w[i + 3] = n;
            let m = compile(&w, "main", &[]);
            if (1..=64).contains(&n) && (op != Publish || n == 1) {
                assert_eq!(m.unwrap(), Module { op, local_x: n });
            } else {
                assert!(m.is_err());
            }
        }
    }
    let mut w = words(D);
    let mode = find(&w, 16, 0);
    let group = find(&w, 44, 0);
    let constant = w[group + 3];
    let mut i = 5;
    while w[i] as u16 != 43 || w[i + 2] != constant {
        i += (w[i] >> 16) as usize;
    }
    w[mode] = 6 << 16 | 331;
    w[mode + 2] = 38;
    w.copy_within(group + 3..group + 6, mode + 3);
    w[i] = 4 << 16 | 50;
    w[group] = 6 << 16 | 51;
    let first = find(&w, 71, 0);
    w.splice(first..first, [4 << 16 | 71, constant, 1, 29]);
    for n in [1, 7, 63, 64] {
        assert_eq!(
            compile(&w, "main", &[[29, n]]).unwrap(),
            Module {
                op: Direct,
                local_x: n
            }
        );
    }
    for spec in [
        &[[29, 0]][..],
        &[[29, 65]],
        &[[29, 7], [29, 7]],
        &[[29, 1], [29, 64]],
        &[[constant, 5]],
    ] {
        assert!(compile(&w, "main", spec).is_err());
    }
    reject(&w, mode + 3, w[find(&w, 61, 0) + 2]);
}

#[test]
fn descriptor_offsets_forward_pointer_types_and_invocation_index_are_checked() {
    for b in [P, D, I] {
        let w = words(b);
        reject(&w, find(&w, 14, 0) + 1, 0);
        reject(&w, find(&w, 14, 0) + 2, 3);
        reject(&w, find(&w, 17, 1) + 1, 11);
        reject(&w, find(&w, 39, 0) + 2, 9);
        reject(&w, find(&w, 39, 0) + 1, w[find(&w, 39, 1) + 1]);
        reject(&w, find(&w, 15, 0) + 5, 0);
        reject(&w, find(&w, 16, 0) + 1, w[3]);
        reject(&w, find(&w, 21, 0) + 2, 64);
        let mut at = 5;
        while at < w.len() {
            match w[at] as u16 {
                72 if w[at + 3] == 35 => reject(&w, at + 4, w[at + 4] + 4),
                72 if w[at + 3] == 24 || w[at + 3] == 25 => reject(&w, at + 3, w[at + 3] ^ 1),
                71 if w[at + 2] == 6 => reject(&w, at + 3, 8),
                61 if w[at] >> 16 == 6 => {
                    reject(&w, at + 4, 1);
                    reject(&w, at + 5, w[at + 5] ^ 12);
                }
                62 if w[at] >> 16 == 5 => {
                    reject(&w, at + 3, 0);
                    reject(&w, at + 4, 1);
                    // A second complete store must not be silently dropped.
                    let mut duplicate = w.clone();
                    duplicate.splice(at..at, w[at..at + 5].iter().copied());
                    assert!(compile(&duplicate, "main", &[]).is_err());
                }
                _ => (),
            }
            at += (w[at] >> 16) as usize;
        }
    }
    let publish = words(P);
    let last = find(&publish, 62, 1);
    reject(&publish, last + 2, publish[find(&publish, 62, 0) + 2]);
    reject(&publish, last + 1, publish[find(&publish, 62, 0) + 1]);
    let mut missing = publish;
    missing.drain(last..last + 5);
    assert!(compile(&missing, "main", &[]).is_err());
    for b in [D, I] {
        let w = words(b);
        let product = find(&w, 132, 0);
        let sum = find(&w, 128, 0);
        let store = find(&w, 62, 0);
        reject(&w, product, 5 << 16 | 128);
        reject(&w, sum + 4, w[product + 4]);
        reject(&w, store + 2, w[product + 2]);
        let index = w[find(&w, 61, 0) + 2];
        let mut at = 5;
        let mut accesses = 0;
        while at < w.len() {
            if w[at] as u16 == 65 && w[at] >> 16 == 6 {
                assert_eq!(w[at + 5], index);
                reject(&w, at + 5, w[find(&w, 43, 0) + 2]);
                reject(&w, at + 5, w[sum + 2]);
                accesses += 1;
            }
            at += (w[at] >> 16) as usize;
        }
        assert_eq!(accesses, 2);
    }
}

#[test]
fn commutation_id_renaming_and_copy_aliases_preserve_only_the_proved_value() {
    for (b, op) in [(D, Direct), (I, Indirect)] {
        let mut w = words(b);
        let product = find(&w, 132, 0);
        let sum = find(&w, 128, 0);
        let store = find(&w, 62, 0);
        let new = w[3] + 20;
        w[3] = new + 2;
        w.swap(product + 3, product + 4);
        w.swap(sum + 3, sum + 4);
        w[product + 2] = new;
        w[sum + 4] = new;
        let ty = w[sum + 1];
        let result = w[sum + 2];
        w[store + 2] = new + 1;
        w.splice(store..store, [4 << 16 | 83, ty, new + 1, result]);
        assert_eq!(compile(&w, "main", &[]), Ok(Module { op, local_x: 7 }));
        reject(&w, store + 3, new);
        reject(&w, store + 3, new + 1);
    }
}

#[test]
fn malformed_words_and_untrusted_bounds_are_finite() {
    for (b, op) in CASES {
        let mut w = words(b);
        for end in 0..w.len() {
            assert!(compile(&w[..end], "main", &[]).is_err());
        }
        for i in 0..w.len() {
            let old = w[i];
            for v in [0, u32::MAX] {
                w[i] = v;
                if let Ok(m) = compile(&w, "main", &[]) {
                    assert_eq!(m.op, op);
                    assert!((1..=64).contains(&m.local_x));
                }
            }
            w[i] = old;
        }
    }
}

fn with_dead_code(w: &[u32], instructions: &[u32]) -> Vec<u32> {
    let mut modified = w.to_vec();
    modified[3] += 1;
    let at = find(w, 253, 0);
    modified.splice(at..at, instructions.iter().copied());
    modified
}

#[test]
fn dead_physical_accesses_pointer_arithmetic_and_unknown_side_effects_fail_closed() {
    for (bytes, op) in CASES {
        let w = words(bytes);
        let mut i = find(&w, 248, 0);
        let mut physical_reads = 0;
        while i < w.len() {
            let n = (w[i] >> 16) as usize;
            if w[i] as u16 == 61 && n == 6 {
                let mut duplicate = w[i..i + n].to_vec();
                duplicate[2] = w[3];
                // The result is unused, and its address, type and alignment
                // are otherwise correct. The read still has to be counted.
                assert!(compile(&with_dead_code(&w, &duplicate), "main", &[]).is_err());
                physical_reads += 1;
            }
            i += n;
        }
        assert_eq!(
            physical_reads,
            match op {
                Publish => 0,
                Direct => 1,
                Indirect => 3,
            }
        );
        // Do not allow even dead pointer manipulations, copies, barriers
        // or atomics to slip past the symbolic memory-effect checker.
        let first = find(&w, 65, 0);
        let ty = w[first + 1];
        let ptr = w[first + 2];
        let index = w[first + 4];
        for dead in [
            vec![5 << 16 | 67, ty, w[3], ptr, index], // OpPtrAccessChain
            vec![5 << 16 | 70, ty, w[3], ptr, index], // OpInBoundsPtrAccessChain
            vec![4 << 16 | 120, ty, w[3], index],     // OpConvertUToPtr
            vec![4 << 16 | 124, ty, w[3], ptr],       // OpBitcast
            vec![3 << 16 | 63, ptr, ptr],             // OpCopyMemory
            vec![3 << 16 | 225, index, index],        // OpMemoryBarrier
            vec![6 << 16 | 227, ty, w[3], ptr, index, index], // OpAtomicLoad
        ] {
            assert!(compile(&with_dead_code(&w, &dead), "main", &[]).is_err());
        }
        if op == Publish {
            continue;
        }
        let mut dst = find(&w, 62, 0);
        if w[dst] >> 16 == 3 {
            dst = find(&w, 62, 1);
        }
        // A load from the write-only destination at the correct X index
        // must fail even if the original store remains the last live value.
        let uint = w[find(&w, 128, 0) + 1];
        let extra = [6 << 16 | 61, uint, w[3], w[dst + 1], 2, 4];
        assert!(compile(&with_dead_code(&w, &extra), "main", &[]).is_err());
        // A pure typed SSA alias has no additional physical effect.
        let alias = [4 << 16 | 83, uint, w[3], w[dst + 2]];
        assert_eq!(
            compile(&with_dead_code(&w, &alias), "main", &[])
                .unwrap()
                .op,
            op
        );
    }
}

#[test]
fn mutated_pointer_roots_or_dynamic_member_numbers_cannot_change_the_address_proof() {
    let d = words(D);
    let dst = find(&d, 65, 1);
    let src = find(&d, 65, 2);
    let data = find(&d, 65, 3);
    let store = find(&d, 65, 6);
    reject(&d, src + 4, d[dst + 4]); // source slot changed to destination
    reject(&d, data + 3, d[find(&d, 61, 1) + 2]); // same uint result, wrong root
    reject(&d, store + 3, d[find(&d, 61, 2) + 2]); // source used as writeback
    let i = words(I);
    let t0 = find(&i, 65, 2);
    let t1 = find(&i, 65, 3);
    reject(&i, t1 + 4, i[t0 + 4]);
    reject(&i, t1 + 4, i[find(&i, 61, 0) + 2]); // gl_GlobalInvocationID as table index
    reject(&i, t0 + 3, i[find(&i, 61, 0) + 2]); // integer treated as address
    // The selector is a constant ID, not an integer operand that may be
    // specialized after a member or address has already been selected.
    let mut variable = d;
    let uid = variable[dst + 4];
    let mut k = 5;
    while variable[k] as u16 != 43 || variable[k + 2] != uid {
        k += (variable[k] >> 16) as usize;
    }
    variable[k] = 4 << 16 | 50;
    let first = find(&variable, 71, 0);
    variable.splice(first..first, [4 << 16 | 71, uid, 1, 93]);
    for value in [0, 1, 4, u32::MAX] {
        assert!(compile(&variable, "main", &[[93, value]]).is_err());
    }
}
