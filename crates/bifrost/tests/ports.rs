//! Physical v7 dependency and constant limits of eight-tuple scheduling.
use g31_bifrost::isa::{
    Alu::*,
    GraphicsOp::{self, *},
    schedule::{Schedule, compact},
};
type Q = [u8; 16];
const END: GraphicsOp = Move { dst: 3, src: 0 };
fn product(dst: u8, x: u8) -> GraphicsOp {
    Arithmetic {
        dst,
        op: FMul(x, x),
    }
}

fn raw(ops: &[GraphicsOp]) -> Vec<Q> {
    let mut words = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        let next = Some(ops.get(i + 1).copied().unwrap_or(END));
        if op.is_extended() {
            let raw = op.encode_extended(next).unwrap();
            words.extend_from_slice(raw.as_chunks::<16>().0);
        } else {
            words.push(op.encode(next).unwrap());
        }
    }
    words
}
fn scheduled(ops: &[GraphicsOp], pairs: u32) -> (Vec<Q>, Schedule) {
    let mut words = raw(ops);
    let meta = compact(&mut words, pairs);
    words.truncate(words.len() - meta.saved_words());
    assert!(meta.valid(&words, pairs));
    (words, meta)
}
#[test]
fn all_immediate_only_values_use_t0_even_when_the_register_is_overwritten() {
    for reg in 0..16 {
        let mut src = vec![product(reg, reg); 8];
        src.push(END);
        let (words, s) = scheduled(&src, 0);
        assert_eq!(
            (s.groups, s.saved_writes, s.saved_tuples, s.saved_words()),
            (1, 7, 0, 2)
        );
        assert_eq!(words.len(), 7);
        let a = u128::from_le_bytes(words[0]);
        let b = u128::from_le_bytes(words[1]);
        assert_eq!(
            (a >> 16 & 63, a >> 22 & 63),
            (u128::from(reg), u128::from(reg))
        );
        // Tuple one has no ordinary read or write: IDLE=27 and two
        // immediate reads through passthrough selector 6.
        assert_eq!((b >> 35 & 15, b >> 16 & 4095, b >> 43 & 63), (11, 0, 54));
        assert_eq!(words[6], END.encode(Some(END)).unwrap());
        let mut stale = words.clone();
        // A different but otherwise legal source register. This tuple
        // would read a value outside the original live interval.
        stale[0][3] ^= 1 << 4;
        assert!(!s.valid(&stale, 0));
        if reg == 0 {
            // Re-enable a previously suppressed write. Even a matching
            // tampered aggregate count cannot replace its original marker.
            let mut fake = words.clone();
            fake[1][4] ^= 10 << 3;
            let mut bad = s.clone();
            bad.saved_writes -= 1;
            assert!(!bad.valid(&fake, 0));
        }
        assert!(!Schedule::default().valid(&words, 0));
        for len in 0..words.len() {
            assert!(!s.valid(&words[..len], 0));
        }
        for bit in [
            3,
            6,
            8,
            43,
            83,
            99,
            107,
            118,
            123,
            128 + 3,
            128 + 35,
            128 + 43,
            128 + 44,
            256,
            256 + 113,
            384 + 5,
            512 + 7,
            640 + 6,
            640 + 110,
            768 + 118,
        ] {
            let mut bad = words.clone();
            bad.as_flattened_mut()[bit / 8] ^= 1 << (bit % 8);
            assert!(!s.valid(&bad, 0), "bit {bit}");
        }
    }
}
#[test]
fn late_read_after_a_clause_is_live_and_message_sources_are_conservative() {
    let mut ops = vec![product(1, 1); 8];
    ops[0] = product(0, 2);
    ops[1] = product(1, 0);
    ops.extend([product(0, 2), END]);
    let (killed, s) = scheduled(&ops, 0);
    assert_eq!((s.saved_writes, s.groups), (7, 1));
    // A new use after the eight-tuple window invalidates the elision.
    let mut altered = killed.clone();
    altered[6] = product(0, 0).encode(Some(END)).unwrap();
    assert!(!s.valid(&altered, 0));
    ops[8] = product(0, 0);
    let (_, survives) = scheduled(&ops, 0);
    assert_eq!(survives.saved_writes, 6);
    // Even when the next step is a MOV of a different register, no
    // transfer across an unmodeled operation may rely on an old value.
    ops[8] = Move { dst: 3, src: 2 };
    assert_eq!(scheduled(&ops, 0).1.saved_writes, 6);
}
#[test]
fn embedded_halves_keep_all_bits_and_fau_pair_bounds() {
    let literal = |bits| ArithmeticLiteral {
        dst: 0,
        op: FMul(0, 1),
        src: 1,
        bits,
    };
    for x in [0u32, 0x8000_0000, 0x7fc0_ffff, 0x3d99_999a, 0xffff_ffff] {
        let y = x.rotate_right(7) ^ 0x949a_5def;
        let mut ops = vec![product(0, 0); 8];
        ops[0] = literal(x);
        ops[1] = literal(y);
        ops[2] = literal(x);
        ops[3] = ArithmeticPush {
            dst: 0,
            op: FMul(0, 2),
            src: 2,
            word: 63,
        };
        ops.push(END);
        let (words, s) = scheduled(&ops, 32);
        assert_eq!((s.groups, s.saved_writes, s.embedded), (1, 7, 3));
        assert!(!s.valid(&words, 31));
        assert!(!s.valid(&words, 33));
        let [a, b, _, _, g, h] = words.first_chunk::<6>().unwrap().map(u128::from_le_bytes);
        assert_eq!((a >> 46 & 7, b >> 46 & 7), (4, 5));
        let ec = (g >> 113) << 4 | (h >> 83) << 19 | (a >> 8 & 15);
        assert_eq!(ec, u128::from(x) | u128::from(y) << 32);
        assert_eq!(a >> 8 & 255, b >> 8 & 255);
        for bit in [8, 128 + 8, 512 + 113, 640 + 83, 640 + 127] {
            let mut bad = words.clone();
            bad.as_flattened_mut()[bit / 8] ^= 1 << (bit % 8);
            assert!(!s.valid(&bad, 32), "literal bit {bit}");
        }
        ops[2] = literal((!x).wrapping_add(1) ^ 0x0400);
        if ops[2] != ops[0] && ops[2] != ops[1] {
            assert_eq!(scheduled(&ops, 32).1, Schedule::default());
        }
    }
}
#[test]
fn round_accepts_current_t_table_requires_an_independent_producer() {
    let mut ops = vec![product(4, 4); 9];
    ops[0] = product(0, 3);
    ops[1] = Arithmetic {
        dst: 1,
        op: RoundEven(0),
    };
    ops[2] = Arithmetic {
        dst: 4,
        op: Fma(0, 1, 4),
    };
    ops.push(END);
    let (words, s) = scheduled(&ops, 0);
    assert_eq!(s.saved_tuples, 1);
    assert_eq!(u128::from_le_bytes(words[0]) >> 66 & 7, 3);
    let b = u128::from_le_bytes(words[1]);
    assert_eq!((b >> 43 & 7, b >> 46 & 7), (6, 7));
    ops[1] = Arithmetic {
        dst: 1,
        op: SinTable(0),
    };
    assert_eq!(scheduled(&ops, 0).1.saved_tuples, 0);
    ops[1] = Arithmetic {
        dst: 1,
        op: CosTable(3),
    };
    let (mut words, s) = scheduled(&ops, 0);
    assert_eq!(s.saved_tuples, 1);
    words[0][8] |= 3 << 2;
    assert!(!s.valid(&words, 0));
    ops[1] = Arithmetic {
        dst: 0,
        op: RoundEven(0),
    };
    assert_eq!(scheduled(&ops, 0).1.saved_tuples, 0);
}
#[test]
fn malformed_or_control_bearing_groups_never_compact() {
    let mut ops = vec![product(1, 1); 8];
    ops.push(END);
    let original = raw(&ops);
    for len in 0..=8 {
        let mut prefix = original[..len].to_vec();
        assert_eq!(compact(&mut prefix, 0), Schedule::default());
        assert_eq!(prefix, original[..len]);
    }
    for (i, mask) in [
        (0, 64),
        (1, 64),
        (13, 8),
        (14, 64),
        (15, 128),
        (128 + 14, 64),
    ] {
        let mut bad = original.clone();
        bad.as_flattened_mut()[i] ^= mask;
        let before = bad.clone();
        assert_eq!(compact(&mut bad, 0), Schedule::default());
        assert_eq!(bad, before);
    }
    ops[8] = AlphaTest;
    assert_eq!(scheduled(&ops, 0).1, Schedule::default());
}

#[test]
fn six_literals_use_one_format_12_word_without_changing_either_half() {
    use g31_bifrost::isa::schedule::compact_with_constants;
    for top in 0u32..16 {
        for other in 0u32..16 {
            let values = [
                0x8000_0000u32,
                0xff80_0000,
                0x0000_000b,
                (top << 28) | 0x0abc_3210,
                0xc001_330f,
                (other << 28) | 1,
            ];
            let mut ops = values
                .map(|bits| ArithmeticLiteral {
                    dst: 0,
                    op: FMul(0, 1),
                    src: 1,
                    bits,
                })
                .to_vec();
            ops.extend([product(0, 0), product(0, 0), END]);
            let mut words = raw(&ops);
            let count = words.len();
            let s = compact_with_constants(&mut words, 0, true);
            assert_eq!(
                (
                    s.groups,
                    s.saved_writes,
                    s.embedded,
                    s.payloads,
                    s.saved_words()
                ),
                (1, 7, 6, 1, 7)
            );
            words.truncate(count - s.saved_words());
            assert!(s.valid(&words, 0));
            assert_eq!(words[5][0] & 248, 0x18);
            let ec12 = u128::from_le_bytes(words[6]);
            assert_eq!(ec12 & 255, 0x79);
            let mut pairs = [(ec12 >> 8) as u64 & ((1 << 60) - 1), (ec12 >> 68) as u64];
            let high = (pairs[0] >> 56).wrapping_sub(pairs[1] >> 56) & 15;
            assert!(high == 0 || high >= 8);
            if (1..8).contains(&(top.wrapping_sub(other) & 15)) {
                pairs.swap(0, 1);
            }
            for (k, pair) in pairs.into_iter().enumerate() {
                assert_eq!(
                    pair,
                    (u64::from(values[2 * k + 2]) | u64::from(values[2 * k + 3]) << 32) >> 4
                );
            }
            for byte in 0..16 {
                let mut bad = words.clone();
                bad[6][byte] ^= 0x80;
                assert!(!s.valid(&bad, 0));
            }
            let mut hidden = words.clone();
            hidden[5][0] |= 64;
            assert!(!s.valid(&hidden, 0));
            assert!(!s.valid(&words[..6], 0));
            assert!(!s.valid(&words[..7], 0));
        }
    }
}
#[test]
fn constants_in_excess_of_capacity_and_disabled_modes_do_not_overflow_the_window() {
    use g31_bifrost::isa::schedule::compact_with_constants;
    for n in 0..=8 {
        let mut ops = vec![product(0, 0); 8];
        for (k, x) in ops[..n].iter_mut().enumerate() {
            *x = ArithmeticLiteral {
                dst: 0,
                op: FMul(0, 1),
                src: 1,
                bits: 0x3f80_0000 + k as u32,
            };
        }
        ops.push(END);
        for extended in [false, true] {
            let mut words = raw(&ops);
            let s = compact_with_constants(&mut words, 0, extended);
            let scheduled = n <= if extended { 6 } else { 2 };
            assert_eq!(s.groups, usize::from(scheduled));
            assert_eq!(s.payloads, usize::from(scheduled && n > 2));
            words.truncate(words.len() - s.saved_words());
            assert!(s.valid(&words, 0));
        }
    }
}

#[test]
fn in_range_push_rebinding_and_swapping_both_halves_are_detected() {
    for pair in 0..32 {
        let mut ops = vec![product(0, 0); 8];
        ops[0] = FmaPair {
            dst: 0,
            src: 0,
            pair,
        };
        ops.push(END);
        let (words, s) = scheduled(&ops, 32);
        assert_eq!(s.groups, 1);
        // The first FMA reads r0, pair.lo, pair.hi. Keep all register
        // identities and writer controls unchanged. The last mutation
        // preserves the unordered FAU mask but swaps multiplier and addend.
        let q = u128::from_le_bytes(words[0]);
        assert_eq!(
            (q >> 8 & 255, q >> 46 & 7, q >> 49 & 7),
            (0x80 + u128::from(pair), 4, 5)
        );
        for flip in [1 << 8, 1 << 46, 1 << 49, (1 << 46) | (1 << 49)] {
            let mut forged = words.clone();
            forged[0] = (q ^ flip).to_le_bytes();
            assert!(!s.valid(&forged, 32), "pair {pair}, flip {flip:#x}");
        }
    }
}

#[test]
fn push_identity_includes_which_source_reads_it_in_each_tuple() {
    for word in 0..64 {
        for i in 0..8 {
            let encode = |op, word| {
                let mut ops = vec![product(0, 0); 8];
                ops[i] = ArithmeticPush {
                    dst: 0,
                    op,
                    src: 1,
                    word,
                };
                ops.push(END);
                scheduled(&ops, 32)
            };
            let (words, s) = encode(FSub(0, 1), word);
            let (swapped, _) = encode(FSub(1, 0), word);
            let (wrong_half, _) = encode(FSub(0, 1), word ^ 1);
            let (wrong_pair, _) = encode(FSub(0, 1), word ^ 2);
            assert_eq!(s.groups, 1);
            for other in [swapped, wrong_half, wrong_pair] {
                assert_ne!(words, other);
                assert!(!s.valid(&other, 32), "tuple {i}, word {word}");
            }
        }
    }
}

#[test]
fn same_cycle_sum_binds_the_position_of_t_and_subtraction() {
    for producer in [
        product(3, 2),
        ArithmeticPush {
            dst: 3,
            op: FMul(2, 6),
            src: 6,
            word: 63,
        },
        ArithmeticLiteral {
            dst: 3,
            op: FMul(2, 6),
            src: 6,
            bits: 0x8000_0001,
        },
    ] {
        let encode = |op| {
            let mut ops = vec![producer, Arithmetic { dst: 5, op }];
            ops.extend([product(0, 0); 7]);
            ops.push(END);
            let (words, plan) = scheduled(&ops, 32);
            assert_eq!(plan.saved_tuples, 1);
            (words, plan)
        };
        let (words, plan) = encode(FSub(5, 3));
        // Every mutant is a valid instruction stream with its own
        // metadata. The low-register set and destinations never change.
        for op in [FSub(3, 5), FAdd(5, 3), FAdd(3, 5)] {
            let (changed, other) = encode(op);
            assert_ne!(words, changed);
            assert!(!plan.valid(&changed, 32), "{producer:?} {op:?}");
            assert!(!other.valid(&words, 32));
        }
    }
}

#[test]
fn same_cycle_round_binds_t_even_if_the_fma_reads_the_other_register() {
    let encode = |src| {
        let mut ops = vec![
            product(3, 2),
            Arithmetic {
                dst: 5,
                op: RoundEven(src),
            },
        ];
        ops.extend([product(0, 0); 7]);
        ops.push(END);
        scheduled(&ops, 0)
    };
    let (words, plan) = encode(3);
    let (changed, other) = encode(2);
    assert_eq!(plan.saved_tuples, 1);
    assert_eq!(other.saved_tuples, 1);
    assert_ne!(words, changed);
    assert!(!plan.valid(&changed, 0));
    assert!(!other.valid(&words, 0));
}
