//! Actual glslang layouts plus mutations of the address and scope proof.
#[path = "../shaders/atomic/fixture.rs"]
mod fixture;
use fixture::{Op, module};
use g31_bifrost::atomic::{Operation, Program};
use g31_compiler::spirv::{atomic::compile, compile_spirv};

fn words(code: &[u8]) -> Vec<u32> {
    code.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}
fn pack(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn find(words: &[u32], op: u16, mut nth: usize) -> usize {
    let mut at = 5;
    while at < words.len() {
        if words[at] as u16 == op {
            if nth == 0 {
                return at;
            }
            nth -= 1;
        }
        at += (words[at] >> 16) as usize;
    }
    panic!("missing instruction {op}")
}
fn reject(w: &[u32]) {
    let raw = pack(w);
    assert!(compile(&raw, "main", &[]).is_err());
    assert!(compile_spirv(&raw, "main", &[]).is_err());
}

#[test]
fn all_counter_programs_preserve_the_selected_opcode_and_live_operands() {
    for signed in [false, true] {
        for ret in [false, true] {
            for (op, encoded) in [
                (Op::Add, Operation::Add),
                (
                    Op::Min,
                    if signed {
                        Operation::SignedMin
                    } else {
                        Operation::Min
                    },
                ),
                (
                    Op::Max,
                    if signed {
                        Operation::SignedMax
                    } else {
                        Operation::Max
                    },
                ),
                (Op::And, Operation::And),
                (Op::Or, Operation::Or),
                (Op::Xor, Operation::Xor),
                (Op::Exchange, Operation::Exchange),
                (Op::CompSwap, Operation::CompSwap),
            ] {
                let code = module(signed, ret, op);
                assert!(compile_spirv(&code, "main", &[]).is_err());
                let m = compile(&code, "main", &[]).unwrap();
                let cas = op == Op::CompSwap;
                assert_eq!(
                    (m.set, m.binding, m.local_size, m.push_bytes),
                    (0, 0, [7, 1, 1], if cas { 8 } else { 4 })
                );
                assert_eq!(m.kernel.returns_values(), ret);
                assert!(m.kernel.resolve(&[]).is_none());
                assert_eq!(m.kernel.resolve(&[1]).is_none(), cas);
                for (step, compare) in [
                    (0, 0),
                    (0x8000_0000, 0x7fff_ffff),
                    (0xfeff_ffff, 0x0100_0001),
                ] {
                    assert_eq!(
                        m.kernel.resolve(&[step, compare]),
                        Some(Program {
                            op: encoded,
                            step,
                            compare: if cas { compare } else { 0 },
                            return_values: ret
                        })
                    );
                }
            }
        }
    }
}

#[test]
fn counter_and_ticket_require_separate_exact_indices() {
    let w = words(&module(true, true, Op::CompSwap));
    let cas = find(&w, 230, 0);
    let counter = find(&w, 65, 1);
    let ticket = find(&w, 65, 4);
    let store = find(&w, 62, 0);
    let index = find(&w, 128, 0);
    let (zero, one, x) = (w[cas + 5], w[cas + 4], w[index + 4]);
    for (at, wrong) in [
        (cas + 4, zero),
        (cas + 5, one),
        (cas + 6, one),
        (cas + 7, one),
        (cas + 8, zero),
        (cas + 3, w[ticket + 2]),
        (counter + 4, one),
        (counter + 5, one),
        (counter + 5, x),
        (counter + 5, w[index + 2]),
        (ticket + 5, zero),
        (ticket + 5, one),
        (ticket + 5, x),
        (index + 3, zero),
        (store + 1, w[counter + 2]),
        (store + 2, w[cas + 7]),
    ] {
        let mut bad = w.clone();
        assert_ne!(bad[at], wrong);
        bad[at] = wrong;
        reject(&bad);
    }
    let mut bad = w.clone();
    bad[cas] = 9 << 16 | 231;
    reject(&bad);
    let mut alias = w.clone();
    alias.swap(index + 3, index + 4);
    assert!(compile(&pack(&alias), "main", &[]).is_ok());
    let mut twice = w.clone();
    let mut another = w[cas..cas + 9].to_vec();
    another[2] = w[3];
    twice[3] += 1;
    twice.splice(cas..cas, another);
    reject(&twice);
    let mut nonreadable = w.clone();
    let start = find(&w, 19, 0);
    nonreadable.splice(start..start, [3 << 16 | 71, w[counter + 3], 25]);
    reject(&nonreadable);
}

#[test]
fn operand_must_not_depend_on_an_invocation_or_use_a_ticket_as_arithmetic() {
    let original = module(false, true, Op::Add);
    let w = words(&original);
    let op = find(&w, 234, 0);
    let index = find(&w, 128, 0);
    for source in [w[index + 4], w[index + 2]] {
        let mut bad = w.clone();
        bad[op + 6] = source;
        reject(&bad);
    }
    let mut constant = w.clone();
    constant[op + 6] = w[op + 4];
    let m = compile(&pack(&constant), "main", &[]).unwrap();
    assert_eq!(m.kernel.resolve(&[]).unwrap().step, 1);
    let mut extra = w.clone();
    let id = w[3];
    extra[3] += 1;
    extra.splice(
        op + 7..op + 7,
        [5 << 16 | 128, w[op + 1], id, w[op + 2], w[op + 4]],
    );
    reject(&extra);
    for n in 0..w.len() {
        assert!(compile(&original[..n * 4], "main", &[]).is_err());
    }
}

#[test]
fn specializations_change_operands_but_never_select_memory_semantics_or_addresses() {
    for signed in [false, true] {
        let mut w = words(&module(signed, true, Op::CompSwap));
        let at = find(&w, 230, 0);
        let ty = w[at + 1];
        let value = w[3];
        w[3] += 1;
        w[at + 7] = value;
        let function = find(&w, 54, 0);
        w.splice(function..function, [4 << 16 | 50, ty, value, 0xffff_ffff]);
        let decoration = find(&w, 71, 0);
        w.splice(decoration..decoration, [4 << 16 | 71, value, 1, 11]);
        let bytes = pack(&w);
        let original = compile(&bytes, "main", &[]).unwrap();
        let special = compile(&bytes, "main", &[(11, 0x8000_0001)]).unwrap();
        for (m, expected) in [(&original, u32::MAX), (&special, 0x8000_0001)] {
            let mut accessed = vec![];
            let p = m
                .kernel
                .resolve_with(|i| {
                    accessed.push(i);
                    Some(0x0100_0001)
                })
                .unwrap();
            assert_eq!(accessed, [1]);
            assert_eq!(
                (p.step, p.compare, p.return_values),
                (expected, 0x0100_0001, true)
            );
        }
        assert!(compile(&bytes, "main", &[(11, 0), (11, 1)]).is_err());
        assert!(compile(&bytes, "main", &[(13, 0)]).is_err());
        let cas = find(&w, 230, 0);
        let counter = find(&w, 65, 1);
        for (index, v) in [(cas + 4, 1), (cas + 5, 0), (cas + 6, 0), (counter + 5, 0)] {
            let mut bad = w.clone();
            bad[index] = value;
            assert!(compile(&pack(&bad), "main", &[(11, v)]).is_err());
        }
    }
}

#[test]
fn signedness_of_min_and_max_is_selected_by_the_opcode() {
    for signed in [false, true] {
        let mut w = words(&module(signed, false, Op::Add));
        let at = find(&w, 234, 0);
        for (op, expected) in [
            (236, Operation::SignedMin),
            (237, Operation::Min),
            (238, Operation::SignedMax),
            (239, Operation::Max),
        ] {
            w[at] = 7 << 16 | op;
            let kernel = compile(&pack(&w), "main", &[]).unwrap().kernel;
            assert_eq!(kernel.resolve(&[u32::MAX]).unwrap().op, expected);
            assert!(!kernel.returns_values());
        }
    }
}
