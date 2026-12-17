//! Ordinary GPU execution is covered in the Linux and application suites.
//! Here an independent evaluator checks the complete observable word image.
use g31_compiler::spirv::scatter::{MAX_BYTES, Node, Program, compile};
const DRAW: &[u8] = include_bytes!("shaders/draw/indirect.comp.spv");

fn execute(program: &Program, storage: &mut [u32], push: &[u32]) {
    assert!(storage.len() * 4 >= program.required_bytes as usize);
    let mut words = Vec::new();
    for &node in &program.nodes {
        let at = |id: u32| words[id as usize];
        let v = match node {
            Node::Literal(v) => v,
            Node::Read(i) => storage[i as usize],
            Node::Push(i) => push[i as usize],
            Node::Equal(a, b) => u32::from(at(a) == at(b)),
            Node::Select(c, y, n) => match at(c) {
                1 => at(y),
                0 => at(n),
                _ => panic!("bad predicate"),
            },
        };
        words.push(v);
    }
    let mut touched = std::collections::BTreeSet::new();
    for &store in &program.stores {
        assert!(touched.insert(store.word));
        if let Some(guard) = store.guard {
            let active = words[guard as usize];
            assert!(active <= 1);
            if active == 0 {
                continue;
            }
        }
        storage[store.word as usize] = words[store.value as usize];
    }
}

#[test]
fn real_producer_reads_gpu_phase_preserves_padding_and_merges_exclusive_writes() {
    let program = compile(DRAW, "main", &[]).unwrap();
    assert_eq!(
        (
            program.set,
            program.binding,
            program.push_bytes,
            program.push_mask,
            program.required_bytes,
            program.size_id
        ),
        (0, 0, 8, 3, 292, false)
    );
    assert_eq!(program.stores.len(), 46);
    assert_eq!(
        program.stores.iter().filter(|s| s.guard.is_some()).count(),
        9
    );
    assert!(program.nodes.contains(&Node::Read(0)));
    for phase in [0, 1, 2, 0x8000_0000, u32::MAX] {
        for kind in [0, 1, 2, 3, u32::MAX] {
            for counted in [0, 1, 0x8000_0000] {
                let mut actual: [u32; 80] = std::array::from_fn(|i| 0xc36a9425 ^ i as u32);
                actual[0] = phase;
                let mut expected = actual;
                let p = phase != 0;
                expected[2] = if p { 2 } else { 0 };
                let n = if p || counted != 0 { 6 } else { 0 };
                let rows = [
                    (4, usize::from(p), 6, 1, if p { 41 } else { 17 }),
                    (11, usize::from(!p), if p { 6 } else { 0 }, 1, 153),
                    (18, 2, 6, if p { 3 } else { 0 }, 13),
                    (25, 4, 6, 1, if p { 198 } else { 0xfffffed7 }),
                    (32, 6, 3072, 1, if p { 147 } else { 0x01000003 }),
                    (44, 5, if p { 0 } else { 6 }, 1, 77),
                    (52, 3, n, 1, 65),
                    (59, 5, n, 1, 13),
                    (68, 3, 6, 1, 201),
                ];
                for (at, tile, vertices, instances, first) in rows {
                    expected[at] = vertices;
                    expected[at + 1] = instances;
                    if kind == 0 {
                        expected[at + 2] = [0, 11, 25, 37, 49, 61, 73][tile];
                        expected[at + 3] = first;
                    } else {
                        expected[at + 2] = [3, 14, 25, 37, 51, 67, 83][tile];
                        let offset = if kind == 2 && tile == 5 {
                            -98304
                        } else {
                            [-15, 11, 5, -5, 0, -32768, 23][tile]
                        };
                        expected[at + 3] = offset as u32;
                        expected[at + 4] = first;
                    }
                }
                execute(&program, &mut actual, &[kind, counted]);
                assert_eq!(
                    actual, expected,
                    "phase={phase} kind={kind} counted={counted}"
                );
            }
        }
    }
}

fn op(data: &mut Vec<u32>, opcode: u32, args: &[u32]) {
    data.push(((args.len() as u32 + 1) << 16) | opcode);
    data.extend_from_slice(args);
}
fn bytes(data: &[u32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn modify(data: &mut [u32], tag: u16, n: usize) -> &mut [u32] {
    let mut offset = 5;
    let mut found = 0;
    loop {
        let word = data[offset];
        let count = (word >> 16) as usize;
        if word as u16 == tag {
            if n == found {
                return &mut data[offset + 1..offset + count];
            }
            found += 1;
        }
        offset += count;
    }
}

/// The final output is either the specialization or the source word.
/// A nested branch conditionally updates a separate, disjoint word.
fn choice() -> Vec<u32> {
    let mut data = vec![0x07230203, 0x10300, 0, 512, 0];
    let mut add = |n, a: &[u32]| op(&mut data, n, a);
    add(17, &[1]);
    add(14, &[0, 1]);
    add(15, &[5, 14, 0x6e69616d, 0]);
    add(16, &[14, 17, 1, 1, 1]);
    add(71, &[5, 6, 4]);
    add(71, &[6, 2]);
    add(72, &[6, 0, 35, 0]);
    add(71, &[8, 33, 9]);
    add(71, &[8, 34, 3]);
    add(71, &[27, 1, 11]);
    add(19, &[1]);
    add(33, &[2, 1]);
    add(21, &[3, 32, 0]);
    add(20, &[4]);
    add(29, &[5, 3]);
    add(30, &[6, 5]);
    add(32, &[7, 12, 6]);
    add(59, &[7, 8, 12]);
    add(32, &[9, 12, 3]);
    for i in 0..4 {
        add(43, &[3, 10 + i, i]);
    }
    add(50, &[3, 27, 42]);
    add(54, &[1, 14, 0, 2]);
    add(248, &[15]);
    add(65, &[9, 16, 8, 10, 10]);
    add(61, &[3, 17, 16]);
    add(170, &[4, 18, 17, 11]);
    add(65, &[9, 19, 8, 10, 12]);
    add(65, &[9, 20, 8, 10, 13]);
    add(247, &[23, 0]);
    add(250, &[18, 21, 22]);
    add(248, &[21]);
    add(62, &[19, 27]);
    add(171, &[4, 24, 27, 10]);
    add(247, &[26, 0]);
    add(250, &[24, 25, 26]);
    add(248, &[25]);
    add(62, &[20, 11]);
    add(249, &[26]);
    add(248, &[26]);
    add(249, &[23]);
    add(248, &[22]);
    add(62, &[19, 17]);
    add(249, &[23]);
    add(248, &[23]);
    add(253, &[]);
    add(56, &[]);
    data
}
#[test]
fn unrelated_entry_replays_specializations_nested_guards_and_local_size_id() {
    let mut data = choice();
    for size_id in [false, true] {
        if size_id {
            let index = data.iter().position(|&op| op == 6 << 16 | 16).unwrap();
            data[index..index + 6].copy_from_slice(&[6 << 16 | 331, 14, 38, 11, 11, 11]);
        }
        for v in [0, 42, 0xf1234567] {
            let program = compile(&bytes(&data), "main", &[(11, v)]).unwrap();
            assert_eq!(
                (
                    program.set,
                    program.binding,
                    program.push_mask,
                    program.push_bytes,
                    program.required_bytes,
                    program.size_id
                ),
                (3, 9, 0, 0, 16, size_id)
            );
            for input in [0, 1, 42, u32::MAX] {
                let mut buffer = [input, 7, 8, 9];
                execute(&program, &mut buffer, &[]);
                assert_eq!(
                    buffer,
                    [
                        input,
                        7,
                        if input == 1 { v } else { input },
                        if input == 1 && v != 0 { 1 } else { 9 }
                    ]
                );
            }
        }
    }
    assert!(compile(&bytes(&data), "main", &[(11, 1), (11, 2)]).is_err());
    assert!(compile(&bytes(&data), "main", &[(17, 1)]).is_err());
}

#[test]
fn rejects_unsafe_aliases_unproven_access_types_and_impossible_control_flow() {
    for (opcode, ordinal, slot, new) in [
        (16, 0, 2, 2),             // local X
        (16, 0, 3, 2),             // local Y
        (16, 0, 4, 2),             // local Z
        (71, 0, 2, 8),             // storage stride
        (72, 0, 3, 4),             // storage array offset
        (65, 1, 4, 10),            // same storage word read and written
        (65, 1, 4, 17),            // arbitrary address from storage
        (65, 2, 4, 12),            // same output twice on one path
        (65, 2, 0, 7),             // wrong pointer type
        (61, 0, 0, 4),             // wrong pointee
        (250, 0, 0, 17),           // non-boolean condition
        (250, 0, 2, 21),           // repeated arm
        (250, 1, 2, 15),           // backedge
        (249, 0, 0, 23),           // skip inner merge
        (62, 2, 1, 24),            // value from sibling arm
        (62, 1, 1, 20),            // pointer as value
        (43, 3, 2, MAX_BYTES / 4), // offset exceeds supported span
        (43, 3, 2, u32::MAX),
    ] {
        let mut data = choice();
        modify(&mut data, opcode, ordinal)[slot] = new;
        assert!(
            compile(&bytes(&data), "main", &[]).is_err(),
            "opcode={opcode} index={ordinal} slot={slot}"
        );
    }
    let mut data = choice();
    modify(&mut data, 43, 3)[2] = MAX_BYTES / 4 - 1;
    assert_eq!(
        compile(&bytes(&data), "main", &[]).unwrap().required_bytes,
        MAX_BYTES
    );
    let before = data
        .windows(3)
        .position(|x| x == [3 << 16 | 62, 19, 27])
        .unwrap();
    data.splice(before..before, [4 << 16 | 61, 3, 37, 16]); // SSBO load in a conditional arm
    assert!(compile(&bytes(&data), "main", &[]).is_err());
}

#[test]
fn malformed_composites_phi_edges_and_dynamic_index_ranges_do_not_compile() {
    let src: Vec<_> = DRAW
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    for (opcode, n, slot, bad) in [
        (44, 0, 2, 21),   // signed constant in unsigned table
        (44, 2, 3, 37),   // unsigned constant in signed table
        (245, 0, 3, 278), // duplicate predecessor
        (245, 0, 2, 281), // value from wrong arm
        (245, 4, 0, 6),   // wrong Phi result type
        (169, 1, 3, 20),  // invalid value ID
        (169, 0, 2, 119), // integer condition
        (71, 5, 2, 28),   // wrong built-in
        (72, 2, 3, 0),    // overlapping push range
        (72, 2, 3, 64),
        (65, 3, 4, 37),  // unsafe storage destination
        (65, 5, 3, 119), // unbounded SSBO index into a local table
        (65, 5, 3, 45),  // literal table index at the end
        (59, 2, 0, 7),   // nonarray pointer
        (124, 0, 0, 38), // bitcast to bool
    ] {
        let mut words = src.clone();
        modify(&mut words, opcode, n)[slot] = bad;
        assert!(
            compile(&bytes(&words), "main", &[]).is_err(),
            "opcode={opcode} index={n} slot={slot}"
        );
    }
    assert!(compile(DRAW, "not_main", &[]).is_err());
    for end in [0, 4, 19, DRAW.len() - 1, DRAW.len() - 4] {
        assert!(compile(&DRAW[..end], "main", &[]).is_err());
    }
}
#[test]
fn merged_guard_does_not_write_the_skipped_arm_and_late_push_words_remain_sparse() {
    let mut data = choice();
    let k = data
        .windows(3)
        .position(|x| x == [3 << 16 | 62, 19, 17])
        .unwrap();
    data.splice(k..k, [3 << 16 | 62, 20, 12]);
    for step in [0, 9] {
        let code = compile(&bytes(&data), "main", &[(11, step)]).unwrap();
        for word in [0, 1] {
            let mut out = [word, 10, 11, 12];
            execute(&code, &mut out, &[]);
            assert_eq!(
                out[3],
                if word == 0 {
                    2
                } else if step == 0 {
                    12
                } else {
                    1
                }
            );
        }
    }
    let mut data: Vec<_> = DRAW
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    modify(&mut data, 72, 2)[3] = 60;
    let plan = compile(&bytes(&data), "main", &[]).unwrap();
    assert_eq!((plan.push_bytes, plan.push_mask), (64, 0x8001));
    let mut out = [0; 73];
    let mut push = [0; 16];
    push[15] = 1;
    execute(&plan, &mut out, &push);
    assert_eq!((out[52], out[59]), (6, 6));
}

#[test]
fn effect_node_and_structured_block_limits_are_checked_before_dispatch() {
    let good = |p: &[u32]| compile(&bytes(p), "main", &[]).is_ok();
    for count in [62, 63] {
        let mut p = choice();
        let at = p.iter().position(|&x| x == 5 << 16 | 54).unwrap();
        let mut constants = vec![];
        for i in 0..count {
            op(&mut constants, 43, &[3, 50 + i, 4 + i]);
        }
        p.splice(at..at, constants);
        p.truncate(p.len() - 2);
        for i in 0..count {
            op(&mut p, 65, &[9, 130 + i, 8, 10, 50 + i]);
            op(&mut p, 62, &[130 + i, 17]);
        }
        op(&mut p, 253, &[]);
        op(&mut p, 56, &[]);
        assert_eq!(good(&p), count == 62);
    }
    for count in [29, 30] {
        let mut p = choice();
        p.truncate(p.len() - 2);
        for i in 0..count {
            let id = 30 + i * 2;
            op(&mut p, 247, &[id + 1, 0]);
            op(&mut p, 250, &[18, id, id + 1]);
            op(&mut p, 248, &[id]);
            op(&mut p, 249, &[id + 1]);
            op(&mut p, 248, &[id + 1]);
        }
        op(&mut p, 253, &[]);
        op(&mut p, 56, &[]);
        assert_eq!(good(&p), count == 29);
    }
    let mut p = choice();
    p.truncate(p.len() - 2);
    let mut prev = 17;
    for i in 30..=286 {
        op(&mut p, 169, &[3, i, 18, prev, 10]);
        prev = i;
    }
    op(&mut p, 253, &[]);
    op(&mut p, 56, &[]);
    assert!(!good(&p));
}
