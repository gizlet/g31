//! Real glslang SPIR-V with Vulkan memory operands. Every mutation below
//! starts from one valid producer or consumer, with IDs found structurally.
use g31_compiler::{
    address,
    visibility::{Module, compile},
};
const CASES: [(&[u8], bool, bool); 8] = [
    (
        include_bytes!("shaders/visibility-producer.spv"),
        true,
        true,
    ),
    (
        include_bytes!("shaders/visibility-consumer.spv"),
        false,
        true,
    ),
    (
        include_bytes!("shaders/visibility-producer-raw.spv"),
        true,
        true,
    ),
    (
        include_bytes!("shaders/visibility-consumer-raw.spv"),
        false,
        true,
    ),
    (
        include_bytes!("shaders/visibility-producer-family.spv"),
        true,
        false,
    ),
    (
        include_bytes!("shaders/visibility-consumer-family.spv"),
        false,
        false,
    ),
    (
        include_bytes!("shaders/visibility-producer-family-raw.spv"),
        true,
        false,
    ),
    (
        include_bytes!("shaders/visibility-consumer-family-raw.spv"),
        false,
        false,
    ),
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
fn ops(w: &[u32], code: u16) -> impl Iterator<Item = usize> + '_ {
    let mut at = 5;
    std::iter::from_fn(move || {
        while at < w.len() {
            let i = at;
            at += (w[i] >> 16) as usize;
            if w[i] as u16 == code {
                return Some(i);
            }
        }
        None
    })
}
fn op(w: &[u32], code: u16) -> usize {
    ops(w, code).next().unwrap()
}
fn constant(w: &[u32], id: u32) -> usize {
    ops(w, 43).find(|&at| w[at + 2] == id).unwrap() + 3
}
fn reject(w: &[u32], at: usize, value: u32) {
    let mut changed = w.to_vec();
    assert_ne!(changed[at], value);
    changed[at] = value;
    assert!(
        compile(&changed, "main", &[]).is_err(),
        "word {at}, replacement {value}"
    );
}

#[test]
fn both_scopes_reflect_the_same_typed_dataflow_with_and_without_optimization() {
    for (bytes, producer, device_scope) in CASES {
        let mut w = words(bytes);
        let m = Module {
            producer,
            device_scope,
            local_x: 7,
            set: 0,
            binding: 0,
        };
        assert_eq!(compile(&w, "main", &[]), Ok(m));
        assert!(address::compile(&w, "main", &[]).is_err());
        let atomic = op(&w, 234);
        assert_eq!(
            w[constant(&w, w[atomic + 4])],
            if device_scope { 1 } else { 5 }
        );
        assert_eq!(
            w[constant(&w, w[atomic + 5])],
            if producer { 0x2044 } else { 0x4042 }
        );
        let decoration = |code| ops(&w, 71).find(|&i| w[i + 2] == code).unwrap() + 3;
        let (set, binding) = (decoration(34), decoration(33));
        w[set] = 3;
        w[binding] = 17;
        let main = op(&w, 15);
        w[main + 3] = u32::from_le_bytes(*b"work");
        w.swap(main + 5, main + 6);
        assert!(compile(&w, "main", &[]).is_err());
        assert_eq!(
            compile(&w, "work", &[]),
            Ok(Module {
                set: 3,
                binding: 17,
                ..m
            })
        );
    }
}

// Insert a distinct integer constant for a memory operand. A glslang
// constant for Device is also often the field selector for flag, so
// changing its shared definition would test a different access chain.
fn operand(w: &[u32], slot: usize, value: u32) -> Vec<u32> {
    let mut out = w.to_vec();
    let at = op(w, 234) + slot;
    let ty = w[constant(w, w[at]) - 2];
    out[at] = out[3];
    out[3] += 1;
    let start = op(w, 54);
    out.splice(start..start, [4 << 16 | 43, ty, w[3], value]);
    out
}

#[test]
fn capability_scope_semantics_and_nonprivate_are_independent_requirements() {
    for (bytes, producer, device_scope) in CASES {
        let w = words(bytes);
        let mask = if producer { 0x2044 } else { 0x4042 };
        let scope = if device_scope { 1 } else { 5 };
        assert!(compile(&operand(&w, 4, scope), "main", &[]).is_ok());
        assert!(compile(&operand(&w, 5, mask), "main", &[]).is_ok());
        for other in [0, 1, 2, 3, 4, 5, 6, u32::MAX] {
            if other != scope {
                assert!(compile(&operand(&w, 4, other), "main", &[]).is_err());
            }
        }
        // Dropping UniformMemory, MakeAvailable/Visible or the ordering
        // bit, or silently acquiring an additional bit, is unsupported.
        for bit in 0..32 {
            let bad = operand(&w, 5, mask ^ (1 << bit));
            assert!(compile(&bad, "main", &[]).is_err(), "bit {bit}");
        }
        let atomic = op(&w, 234);
        for extra in [0, 0x42, 0x44, 0x48, 0x2042, 0x4044, 0x6048, u32::MAX] {
            assert!(compile(&operand(&w, 5, extra), "main", &[]).is_err());
        }
        for old in ops(&w, 17) {
            let mut missing = w.clone();
            missing.drain(old..old + 2);
            assert!(compile(&missing, "main", &[]).is_err());
        }
        reject(&w, op(&w, 14) + 2, 1); // GLSL450
        reject(&w, op(&w, 14) + 1, 5348); // PhysicalStorageBuffer64
        reject(&w, atomic, 7 << 16 | 235); // OpAtomicISub
        reject(&w, atomic + 5, w[atomic + 4]);
        reject(&w, atomic + 4, w[atomic + 5]);
        reject(&w, atomic + 6, w[op(&w, 61) + 2]); // global X in place of ticket/zero
        for (opcode, n) in [(61, 5), (62, 4)] {
            for at in ops(&w, opcode).filter(|&i| w[i] >> 16 == n) {
                assert_eq!(w[at + n as usize - 1], 32);
                for flags in [0, 1, 2, 8, 16, 33, 40, 48] {
                    reject(&w, at + n as usize - 1, flags);
                }
                let mut omit = w.clone();
                omit[at] -= 1 << 16;
                omit.remove(at + n as usize - 1);
                assert!(compile(&omit, "main", &[]).is_err());
            }
        }
    }
}

#[test]
fn exact_record_and_push_fields_are_required_even_with_the_right_memory_operands() {
    for (bytes, _, _) in CASES {
        let w = words(bytes);
        let stride = ops(&w, 71).find(|&i| w[i + 2] == 6).unwrap();
        reject(&w, stride + 3, 4);
        reject(&w, stride + 3, 32);
        for at in ops(&w, 72) {
            if w[at + 3] == 35 {
                reject(&w, at + 4, w[at + 4] + 4);
            }
        }
        for at in ops(&w, 71).filter(|&i| matches!(w[i + 2], 2 | 6 | 11 | 33 | 34)) {
            let mut missing = w.clone();
            missing.drain(at..at + ((w[at] >> 16) as usize));
            // The WorkgroupSize decoration is optional when the entry
            // already has a literal LocalSize. GlobalInvocationId is not.
            let optional = w[at + 2] == 11 && w[at + 3] == 25;
            assert_eq!(
                compile(&missing, "main", &[]).is_ok(),
                optional,
                "annotation {at}"
            );
        }
        let member = op(&w, 30);
        let signed = ops(&w, 21).find(|&i| w[i + 3] == 1).unwrap();
        reject(&w, member + 2, w[signed + 1]);
        let x = w[op(&w, 61) + 2];
        let const_zero = w[op(&w, 65) + 4];
        for at in ops(&w, 65).filter(|&i| w[i] >> 16 == 7) {
            reject(&w, at + 5, const_zero); // All invocations would race on record 0.
            reject(&w, at + 6, x);
            reject(&w, at + 4, x);
        }
        let flag = w[op(&w, 234) + 3];
        let mut writes = 0;
        for at in ops(&w, 62).filter(|&i| w[i] >> 16 == 4) {
            reject(&w, at + 1, flag);
            reject(&w, at + 2, x);
            writes += 1;
        }
        assert_ne!(writes, 0);
    }
}

#[test]
fn release_must_follow_payload_and_acquire_must_precede_data_even_if_ssa_is_valid() {
    let mut p = words(CASES[0].0);
    let store = op(&p, 62);
    let first: Vec<_> = p.drain(store..store + 4).collect();
    let end = op(&p, 253);
    p.splice(end..end, first);
    assert!(compile(&p, "main", &[]).is_err());

    let mut c = words(CASES[1].0);
    let load = ops(&c, 61).find(|&i| c[i] >> 16 == 5).unwrap();
    let chain = ops(&c, 65).find(|&i| c[i + 2] == c[load + 3]).unwrap();
    let data: Vec<_> = c.drain(chain..load + 5).collect();
    let atomic = op(&c, 234);
    c.splice(atomic..atomic, data);
    assert!(compile(&c, "main", &[]).is_err());

    for (bytes, producer, _) in CASES {
        let w = words(bytes);
        let at = op(&w, 234);
        let mut extra = w.clone();
        extra[3] += 1;
        let mut duplicate = w[at..at + 7].to_vec();
        duplicate[2] = w[3];
        extra.splice(at + 7..at + 7, duplicate);
        assert!(compile(&extra, "main", &[]).is_err());
        for st in ops(&w, 62).filter(|&i| w[i] >> 16 == 4) {
            let mut missing = w.clone();
            missing.drain(st..st + 4);
            assert!(compile(&missing, "main", &[]).is_err());
        }
        if !producer {
            let read = ops(&w, 61).find(|&i| w[i] >> 16 == 5).unwrap();
            let mut duplicate = w[read..read + 5].to_vec();
            duplicate[2] = w[3];
            let mut extra = w.clone();
            extra[3] += 1;
            extra.splice(read..read, duplicate);
            assert!(compile(&extra, "main", &[]).is_err());
            reject(&w, at + 6, w[at + 4]); // signed and nonzero
            assert!(compile(&operand(&w, 6, 1), "main", &[]).is_err());
        }
    }
}

#[test]
fn local_size_id_is_resolved_before_validation_and_authorizes_only_one_dimensional_work() {
    for (bytes, _, _) in CASES {
        let mut w = words(bytes);
        let mode = op(&w, 16);
        let group = op(&w, 44);
        let width = w[group + 3];
        let const_op = constant(&w, width) - 3;
        reject(&w, mode + 4, 2);
        reject(&w, mode + 5, 2);
        reject(&w, group + 3, w[group + 4]);
        w[mode] = 6 << 16 | 331;
        w[mode + 2] = 38;
        w.copy_within(group + 3..group + 6, mode + 3);
        w[const_op] = 4 << 16 | 50;
        w[group] = 6 << 16 | 51;
        let anno = op(&w, 71);
        w.splice(anno..anno, [4 << 16 | 71, width, 1, 99]);
        for x in [1, 2, 7, 31, 64] {
            assert_eq!(compile(&w, "main", &[[99, x]]).unwrap().local_x, x);
        }
        for specs in [&[[99, 0]][..], &[[99, 65]], &[[99, 7], [99, 7]], &[[98, 7]]] {
            assert!(compile(&w, "main", specs).is_err());
        }
    }
}

#[test]
fn truncation_or_single_word_extremes_do_not_cross_memory_models_or_unbound_the_grid() {
    for (bytes, producer, device_scope) in CASES {
        let mut w = words(bytes);
        for end in 0..w.len() {
            assert!(compile(&w[..end], "main", &[]).is_err());
        }
        for i in 0..w.len() {
            let good = w[i];
            for bad in [0, u32::MAX] {
                w[i] = bad;
                if let Ok(m) = compile(&w, "main", &[]) {
                    assert_eq!((m.producer, m.device_scope), (producer, device_scope));
                    assert!((1..=64).contains(&m.local_x));
                }
            }
            w[i] = good;
        }
    }
    for b in [
        include_bytes!("shaders/address-direct.spv").as_slice(),
        include_bytes!("shaders/indexed-vk.spv").as_slice(),
    ] {
        assert!(compile(&words(b), "main", &[]).is_err());
    }
}
