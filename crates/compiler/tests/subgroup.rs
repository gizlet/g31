//! The shaders write five words of each 32-byte row. Validate the physical
//! effect of every store, including the destination and actual SSA value.
use g31_compiler::{
    address,
    subgroup::{Module, compile},
    visibility,
};

const VMM: &[u8] = include_bytes!("shaders/subgroup-vmm.spv");
const FOUR: &[u8] = include_bytes!("shaders/subgroup-4.spv");
const RAW: &[u8] = include_bytes!("shaders/subgroup-7-raw.spv");
const BARRIER: &[u8] = include_bytes!("shaders/subgroup-barrier.spv");
const ID: &[u8] = include_bytes!("shaders/subgroup-id.spv");
const ID_RAW: &[u8] = include_bytes!("shaders/subgroup-id-raw.spv");
const LEGACY: &[u8] = include_bytes!("shaders/subgroup-id-legacy.spv");
const CASES: [(&[u8], u32); 10] = [
    (VMM, 8),
    (FOUR, 4),
    (RAW, 7),
    (BARRIER, 8),
    (ID, 4),
    (ID_RAW, 4),
    (LEGACY, 4),
    (include_bytes!("shaders/subgroup-7.spv"), 7),
    (include_bytes!("shaders/subgroup-8.spv"), 8),
    (include_bytes!("shaders/subgroup-16.spv"), 16),
];
fn words(data: &[u8]) -> Vec<u32> {
    data.as_chunks::<4>()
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
fn first(w: &[u32], op: u16) -> usize {
    ops(w, op).next().unwrap()
}
fn reject(w: &[u32], at: usize, bad: u32) {
    let mut altered = w.to_vec();
    assert_ne!(altered[at], bad);
    altered[at] = bad;
    assert!(
        compile(&altered, "main", &[]).is_err(),
        "word {at}, replacement {bad}"
    );
}
fn constant(w: &[u32], at: usize, value: u32) -> Vec<u32> {
    let mut altered = w.to_vec();
    let original = w[at];
    let ty = w[ops(w, 43).find(|&i| w[i + 2] == original).unwrap() + 1];
    altered[at] = w[3];
    altered[3] += 1;
    let f = first(w, 54);
    altered.splice(f..f, [4 << 16 | 43, ty, w[3], value]);
    altered
}

#[test]
fn raw_and_optimized_consume_exact_interfaces_without_linking_by_id_or_name() {
    for (source, local_x) in CASES {
        let mut w = words(source);
        let m = Module {
            set: 0,
            binding: 0,
            local_x,
        };
        assert_eq!(compile(&w, "main", &[]), Ok(m));
        assert!(visibility::compile(&w, "main", &[]).is_err());
        assert!(address::compile(&w, "main", &[]).is_err());
        let entry = first(&w, 15);
        let fields = ops(&w, 71).collect::<Vec<_>>();
        for i in fields {
            match w[i + 2] {
                33 => w[i + 3] = 12,
                34 => w[i + 3] = 2,
                _ => (),
            }
        }
        w[entry + 3] = u32::from_le_bytes(*b"test");
        w.swap(entry + 5, entry + 7);
        assert!(compile(&w, "main", &[]).is_err());
        assert_eq!(
            compile(&w, "test", &[]),
            Ok(Module {
                set: 2,
                binding: 12,
                ..m
            })
        );
        let elect = first(&w, 333);
        let select = first(&w, 169);
        let fresh = w[3] + 8;
        w[3] = fresh + 1;
        w[elect + 2] = fresh;
        w[select + 3] = fresh;
        assert_eq!(
            compile(&w, "test", &[]),
            Ok(Module {
                set: 2,
                binding: 12,
                ..m
            })
        );
    }
}

#[test]
fn specialization_updates_the_effective_width_for_both_workgroup_size_encodings() {
    for b in [ID, ID_RAW, LEGACY] {
        let w = words(b);
        let ids = ops(&w, 71)
            .filter(|&i| w[i + 2] == 1 && w[i + 3] == 5)
            .count();
        assert_eq!(ids, if b == ID_RAW { 2 } else { 1 });
        for n in 1..=64 {
            assert_eq!(compile(&w, "main", &[[5, n]]).unwrap().local_x, n);
        }
        for bad in [
            &[[5, 0]][..],
            &[[5, 65]],
            &[[5, u32::MAX]],
            &[[1, 7]],
            &[[5, 4], [5, 4]],
            &[[5, 1], [5, 4]],
        ] {
            assert!(compile(&w, "main", bad).is_err());
        }
        if b != LEGACY {
            let mode = first(&w, 331);
            let runtime = w[first(&w, 61) + 2];
            reject(&w, mode + 3, runtime);
            reject(&w, mode + 4, w[mode + 3]);
            reject(&w, mode + 5, 0);
        }
    }
    let w = words(FOUR);
    assert!(compile(&w, "main", &[[5, 7]]).is_err());
}

#[test]
fn capability_type_election_and_selector_are_proven_not_inferred_from_store_count() {
    for (source, _) in CASES {
        let w = words(source);
        for i in ops(&w, 17) {
            let mut missing = w.clone();
            missing.drain(i..i + 2);
            assert!(compile(&missing, "main", &[]).is_err());
            reject(&w, i + 1, 62); // vote does not implement BASIC
        }
        reject(&w, first(&w, 14) + 2, if source == VMM { 1 } else { 3 });
        let elect = first(&w, 333);
        let select = first(&w, 169);
        reject(&w, elect + 1, w[select + 1]);
        reject(&w, select + 1, w[elect + 1]);
        reject(&w, select + 3, w[select + 4]);
        reject(&w, select + 4, w[select + 5]);
        reject(&w, select + 5, w[select + 4]);
        for scope in [0, 1, 2, 4, 5, u32::MAX] {
            assert!(compile(&constant(&w, elect + 3, scope), "main", &[]).is_err());
        }
        let mut twice = w.clone();
        twice[3] += 1;
        twice.splice(
            elect..elect,
            [4 << 16 | 333, w[elect + 1], w[3], w[elect + 3]],
        );
        assert!(compile(&twice, "main", &[]).is_err());
        let mut swapped = w.clone();
        let builtins = ops(&w, 71)
            .filter(|&i| w[i + 2] == 11 && matches!(w[i + 3], 36 | 38 | 40 | 41))
            .collect::<Vec<_>>();
        assert_eq!(builtins.len(), 4);
        for &i in &builtins {
            reject(&w, i + 3, 37);
        }
        swapped.swap(builtins[0] + 3, builtins[1] + 3);
        assert!(compile(&swapped, "main", &[]).is_err());
    }
}

#[test]
fn every_row_store_must_use_the_same_global_x_its_proved_value_and_its_own_slot() {
    for (source, _) in CASES {
        let w = words(source);
        let stride = ops(&w, 71).find(|&i| w[i + 2] == 6).unwrap();
        for bad in [4, 20, 24, 36, u32::MAX] {
            reject(&w, stride + 3, bad);
        }
        for at in ops(&w, 72).filter(|&i| w[i + 3] == 35) {
            reject(&w, at + 4, w[at + 4] + 4);
        }
        let index = w[first(&w, 61) + 2];
        let zero = w[first(&w, 65) + 4];
        let fields = ops(&w, 65).filter(|&i| w[i] >> 16 == 7).collect::<Vec<_>>();
        assert_eq!(fields.len(), 5);
        for i in fields {
            reject(&w, i + 5, zero);
            reject(&w, i + 6, index);
            for padding in [5, 6, 7, 8, u32::MAX] {
                assert!(compile(&constant(&w, i + 6, padding), "main", &[]).is_err());
            }
            let mut dead = w.clone();
            dead[3] += 1;
            let at = first(&w, 253);
            let ty = w[first(&w, 169) + 1];
            dead.splice(at..at, [4 << 16 | 61, ty, w[3], w[i + 2]]);
            assert!(compile(&dead, "main", &[]).is_err());
        }
        let stores = ops(&w, 62).collect::<Vec<_>>();
        let row = &stores[stores.len() - 5..];
        for &i in row {
            let mut missing = w.clone();
            missing.drain(i..i + (w[i] >> 16) as usize);
            assert!(compile(&missing, "main", &[]).is_err());
            reject(&w, i + 2, index);
        }
        // Move the first store after the second. All SSA definitions are
        // still in scope, but the GPU kernel would issue a different order.
        let mut wrong = w.clone();
        let saved: Vec<_> = wrong
            .drain(row[0]..row[0] + (w[row[0]] >> 16) as usize)
            .collect();
        wrong.splice(row[1]..row[1], saved);
        assert!(compile(&wrong, "main", &[]).is_err());
    }
}

#[test]
fn subgroup_barriers_are_only_folded_in_the_proved_lane_private_store_sequence() {
    let w = words(BARRIER);
    let mem = first(&w, 225);
    let control = first(&w, 224);
    assert!(compile(&w, "main", &[]).is_ok());
    for at in [mem + 1, control + 1, control + 2] {
        for scope in [0, 1, 2, 4, 5, u32::MAX] {
            assert!(compile(&constant(&w, at, scope), "main", &[]).is_err());
        }
    }
    for at in [mem + 2, control + 3] {
        for mask in [
            0,
            0x40,
            0x42,
            0x44,
            0x2044,
            0x4042,
            0x6048,
            0x8048,
            u32::MAX,
        ] {
            assert!(compile(&constant(&w, at, mask), "main", &[]).is_err());
        }
    }
    for mask in [0x48, 0x108, 0x808, 0x948, 0xd48] {
        assert!(compile(&constant(&w, mem + 2, mask), "main", &[]).is_ok());
    }
    let mut wrong = w.clone();
    let barrier: Vec<_> = wrong.drain(mem..mem + 3).collect();
    let end = first(&wrong, 253);
    wrong.splice(end..end, barrier);
    assert!(compile(&wrong, "main", &[]).is_err());
}

#[test]
fn bounded_on_truncations_and_extreme_words() {
    for (source, _) in CASES {
        let mut w = words(source);
        for end in 0..w.len() {
            assert!(compile(&w[..end], "main", &[]).is_err());
        }
        for i in 0..w.len() {
            let old = w[i];
            for bad in [0, u32::MAX] {
                w[i] = bad;
                if let Ok(m) = compile(&w, "main", &[]) {
                    assert!((1..=64).contains(&m.local_x));
                }
            }
            w[i] = old;
        }
    }
}

#[test]
fn logical_vulkan_requires_nonprivate_ssbo_stores_and_rejects_stronger_barriers() {
    let w = words(VMM);
    let m = Module {
        set: 0,
        binding: 0,
        local_x: 8,
    };
    assert_eq!(compile(&w, "main", &[]), Ok(m));
    let memory = first(&w, 225);
    for wrong in [0, 1, 2, 4, 5, u32::MAX] {
        assert!(compile(&constant(&w, memory + 1, wrong), "main", &[]).is_err());
    }
    for bit in 0..32 {
        assert!(compile(&constant(&w, memory + 2, 0x48 ^ (1 << bit)), "main", &[]).is_err());
    }
    for at in ops(&w, 62) {
        assert_eq!((w[at] >> 16, w[at + 3]), (4, 0x20));
        for bad in [0, 1, 2, 0x21, 0x28, 0x30, 0x38, u32::MAX] {
            reject(&w, at + 3, bad);
        }
        let mut missing = w.clone();
        missing[at] -= 1 << 16;
        missing.remove(at + 3);
        assert!(compile(&missing, "main", &[]).is_err());
        let mut aligned = w.clone();
        aligned[at] += 1 << 16;
        aligned[at + 3] = 0x22;
        aligned.insert(at + 4, 4);
        assert_eq!(compile(&aligned, "main", &[]), Ok(m));
        reject(&aligned, at + 4, 8);
        let mut publish = aligned;
        publish[at + 3] = 0x28;
        publish[at + 4] = w[memory + 1];
        assert!(compile(&publish, "main", &[]).is_err());
    }
    let mut no_barrier = w.clone();
    no_barrier.drain(memory..memory + 3);
    assert_eq!(compile(&no_barrier, "main", &[]), Ok(m));
    let mut unsupported = w;
    unsupported.splice(5..5, [2 << 16 | 17, 5346]);
    assert!(compile(&unsupported, "main", &[]).is_err());
}
