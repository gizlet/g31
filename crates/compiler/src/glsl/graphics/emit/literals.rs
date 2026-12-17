//! A measured fold can leave private literals with no remaining consumers.
//! Reuse only those words after the entire stage is known. The public
//! uniforms and both push bank lengths remain unchanged.
use super::{Op, Push, reserve};

fn reads(op: Op) -> Option<u64> {
    use Op::*;
    match op {
        Push { word, .. } | ArithmeticPush { word, .. } if word < 64 => Some(1u64 << word),
        FmaPair { pair, .. } if pair < 32 => Some(3u64 << (2 * pair)),
        Forward(f) => Some(f.push_mask()),
        Literal { .. }
        | ArithmeticLiteral { .. }
        | ForwardLiteral { .. }
        | FmaLiterals { .. }
        | Interpolate
        | InterpolateFlat(_)
        | InterpolateClip(_)
        | Move { .. }
        | Arithmetic { .. }
        | NegativeProduct { .. }
        | AlphaTest
        | Blend
        | BlendTarget(_) => Some(0),
        // Future input forms have to describe their own reads first.
        _ => None,
    }
}

fn word(op: Op) -> Option<u32> {
    match op {
        Op::Literal { bits, .. }
        | Op::ArithmeticLiteral { bits, .. }
        | Op::ForwardLiteral { bits, .. } => Some(bits),
        _ => None,
    }
}

fn replace(op: Op, index: u8) -> Option<Op> {
    Some(match op {
        Op::Literal { dst, .. } => Op::Push { dst, word: index },
        Op::ArithmeticLiteral { dst, op, src, .. } => Op::ArithmeticPush {
            dst,
            op,
            src,
            word: index,
        },
        Op::ForwardLiteral { pair, .. } => Op::Forward(pair.with_product_word(index)?),
        _ => return None,
    })
}

pub(super) fn reuse(ops: &mut [Op], slots: &mut [Push]) -> usize {
    if slots.len() > 64 || !ops.iter().any(|op| op.is_extended()) {
        return 0;
    }
    let mut free = slots.iter().enumerate().fold(0u64, |m, (i, s)| {
        if matches!(s, Push::Literal(_)) {
            m | (1 << i)
        } else {
            m
        }
    });
    let mut n = ops.len();
    for &op in ops.iter() {
        let Some(mask) = reads(op) else { return 0 };
        free &= !mask;
        n += usize::from(op.is_extended());
    }
    if free == 0 || n > 4096 {
        return 0;
    }
    let Ok(mut words) = reserve(ops.len()) else {
        return 0;
    };
    words.extend(ops.iter().copied().filter_map(word));
    words.sort_unstable();
    let Ok(mut order) = reserve(words.len()) else {
        return 0;
    };
    for run in words.chunk_by(|a, b| a == b) {
        if run.len() >= 2 {
            order.push((std::cmp::Reverse(run.len()), run[0]));
        }
    }
    order.sort_unstable();
    let mut count = 0;
    for (_, bits) in order {
        if free == 0 {
            break;
        }
        let index = free.trailing_zeros() as u8;
        let prior = count;
        for op in ops.iter_mut() {
            if word(*op) == Some(bits)
                && let Some(new) = replace(*op, index)
            {
                *op = new;
                count += 1;
            }
        }
        if count > prior {
            slots[usize::from(index)] = Push::Literal(bits);
            free &= free - 1;
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use g31_bifrost::isa::Alu;

    fn forwarded(index: u8) -> Op {
        Op::ArithmeticPush {
            dst: 1,
            op: Alu::FMul(0, 2),
            src: 2,
            word: index,
        }
        .forward_to(Op::Arithmetic {
            dst: 4,
            op: Alu::FAdd(1, 3),
        })
        .unwrap()
    }

    #[test]
    fn protect_both_halves_forwarded_words_and_uniform_slots() {
        let mut slots = [Push::Literal(42); 64];
        slots[0] = Push::Uniform(0);
        slots[2] = Push::Block(3);
        let mut ops = [
            Op::Push { dst: 5, word: 1 },
            Op::ArithmeticPush {
                dst: 1,
                op: Alu::FSub(1, 4),
                src: 4,
                word: 3,
            },
            Op::FmaPair {
                dst: 4,
                src: 1,
                pair: 2,
            },
            forwarded(6),
            Op::FmaPair {
                dst: 4,
                src: 1,
                pair: 31,
            },
            Op::Literal {
                dst: 4,
                bits: 0x80000000,
            },
            Op::ArithmeticLiteral {
                dst: 5,
                op: Alu::FMul(0, 3),
                src: 3,
                bits: 0x80000000,
            },
        ];
        let before = slots;
        let original = ops;
        assert_eq!(reuse(&mut ops, &mut slots), 2);
        assert_eq!(&ops[..5], &original[..5]);
        assert_eq!(&slots[..7], &before[..7]);
        assert_eq!(slots[7], Push::Literal(0x8000_0000));
        assert_eq!(&slots[8..], &before[8..]);
        assert_eq!(ops[5], Op::Push { dst: 4, word: 7 });
        assert_eq!(
            ops[6],
            Op::ArithmeticPush {
                dst: 5,
                op: Alu::FMul(0, 3),
                src: 3,
                word: 7
            }
        );
        assert_eq!(reads(forwarded(63)), Some(1 << 63));
        assert_eq!(reads(original[4]), Some(3 << 62));
    }

    #[test]
    fn forward_from_either_product_operand_uses_the_selected_half_only() {
        for mul in [Alu::FMul(0, 2), Alu::FMul(2, 0)] {
            let after = Op::Arithmetic {
                dst: 4,
                op: Alu::FAdd(1, 3),
            };
            let op = Op::ArithmeticLiteral {
                dst: 1,
                op: mul,
                src: 2,
                bits: 0x7fc0_1234,
            }
            .forward_literal_to(after)
            .unwrap();
            for word in 0..64 {
                let mut slots = [Push::Uniform(0); 64];
                slots[usize::from(word)] = Push::Literal(61);
                let mut ops = [op; 2];
                assert_eq!(reuse(&mut ops, &mut slots), 2);
                let expected = Op::ArithmeticPush {
                    dst: 1,
                    op: mul,
                    src: 2,
                    word,
                }
                .forward_to(after)
                .unwrap();
                assert_eq!(ops, [expected; 2]);
                assert_eq!(reads(ops[0]), Some(1 << word));
                assert_eq!(slots[usize::from(word)], Push::Literal(0x7fc0_1234));
            }
        }
    }

    #[test]
    fn highest_frequency_wins_and_unhandled_slots_do_not_mutate_the_image() {
        let low = Op::Literal { dst: 2, bits: 1 };
        let high = Op::Literal { dst: 3, bits: 2 };
        let mut slots = [Push::Literal(0)];
        let mut ops = [low, low, high, high, high];
        assert_eq!(reuse(&mut ops, &mut slots), 3);
        assert_eq!(slots, [Push::Literal(2)]);
        assert_eq!(ops[..2], [low, low]);
        for extra in [
            Op::Push { dst: 0, word: 64 },
            Op::Sample2D,
            Op::FmaPair {
                dst: 2,
                src: 0,
                pair: 32,
            },
            Op::Push { dst: 0, word: 0 },
        ] {
            let mut ops = [low, low, extra];
            assert_eq!(reuse(&mut ops, &mut slots), 0);
            assert_eq!(ops, [low, low, extra]);
            assert_eq!(slots, [Push::Literal(2)]);
        }
    }
}
