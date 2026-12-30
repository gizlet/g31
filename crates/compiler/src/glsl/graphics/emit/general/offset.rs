//! A single range guard can remove repeated signed div/mod corrections when
//! independent coordinates all add the same converted uniform offset.
use super::{Expr, GENERAL_FRAG_COORD_X, GuardInput, Type, UniformGuard};
use g31_bifrost::isa::{Bitwise, FloatCmp};

// Leave headroom for the proven upper bounds of every other addend.
const LIMIT: u32 = 1 << 30;

fn guard(slot: u8, word: u16) -> UniformGuard {
    // Unsigned comparison rejects all negative *integer* offsets. The draw
    // uses the generic shader if the conversion cannot be evaluated exactly.
    UniformGuard {
        word,
        slot,
        input: GuardInput::Truncate {
            signed: true,
            bias_bits: 0,
        },
        cmp: FloatCmp::UGe as u8,
        rhs_bits: LIMIT,
        rhs_on_left: true,
    }
}

// All terms must be nonnegative, so bounding the sum also bounds each
// intermediate expression. Never assume the reflected Y helper row is valid.
fn upper_bound(nodes: &[Expr], id: usize, depth: u8, slot: &mut Option<u8>) -> Option<u32> {
    match nodes[id] {
        Expr::IAdd(a, b) | Expr::SAdd(a, b) if depth != 0 => {
            let left = upper_bound(nodes, a, depth - 1, slot)?;
            left.checked_add(upper_bound(nodes, b, depth - 1, slot)?)
        }
        Expr::Literal(Type::I32 | Type::U32, bits) => Some(bits),
        Expr::Bitwise(Bitwise::And, a, b) => match (nodes[a], nodes[b]) {
            (Expr::Literal(_, bits), _) | (_, Expr::Literal(_, bits)) => Some(bits),
            _ => None,
        },
        Expr::FloatToInt { input, signed } => match nodes[input] {
            Expr::Input(Type::F32, lane @ 4..=59) if signed && slot.is_none() => {
                *slot = Some(lane as u8);
                Some(LIMIT)
            }
            Expr::Input(Type::F32, GENERAL_FRAG_COORD_X) => Some(u16::MAX.into()),
            Expr::Floor(x) if matches!(nodes[x], Expr::Input(Type::F32, GENERAL_FRAG_COORD_X)) => {
                Some(u16::MAX.into())
            }
            _ => None,
        },
        _ => None,
    }
}

fn sign_slot(nodes: &[Expr], expr: Expr) -> Option<u8> {
    let Expr::FCompare(FloatCmp::SGt, zero, sum) = expr else {
        return None;
    };
    if !matches!(nodes[zero], Expr::Literal(Type::I32 | Type::U32, 0))
        || !matches!(nodes[sum], Expr::IAdd(..) | Expr::SAdd(..))
    {
        return None;
    }
    let mut slot = None;
    let upper = upper_bound(nodes, sum, 4, &mut slot)?;
    if upper > i32::MAX as u32 {
        return None;
    }
    slot
}

pub(super) fn detect(
    nodes: &[Expr],
    live: &[bool],
    word_of_slot: impl Fn(u8) -> Option<u16>,
) -> Option<UniformGuard> {
    let mut counts = [0u8; 60];
    for (&expr, &used) in nodes.iter().zip(live) {
        if used && let Some(slot) = sign_slot(nodes, expr) {
            let count = &mut counts[usize::from(slot)];
            *count = count.saturating_add(1);
            if *count == 4
                && let Some(word) = word_of_slot(slot)
            {
                return Some(guard(slot, word));
            }
        }
    }
    None
}

pub(super) fn fold(nodes: &mut [Expr], specs: &[(UniformGuard, bool)]) -> bool {
    let mut changed = false;
    for &(g, taken) in specs {
        if taken && g == guard(g.slot, g.word) {
            for i in 0..nodes.len() {
                if sign_slot(nodes, nodes[i]) == Some(g.slot) {
                    nodes[i] = Expr::Literal(Type::F32, 0);
                    changed = true;
                }
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guarded_nonnegative_sums_do_not_fold_overflow_or_another_uniform() {
        let mut nodes = [
            Expr::Input(Type::F32, 4),
            Expr::FloatToInt {
                input: 0,
                signed: true,
            },
            Expr::Literal(Type::U32, 0),
            Expr::Literal(Type::U32, LIMIT - 1),
            Expr::IAdd(1, 3),
            Expr::FCompare(FloatCmp::SGt, 2, 4),
            Expr::Literal(Type::U32, LIMIT),
            Expr::IAdd(1, 6),
            Expr::FCompare(FloatCmp::SGt, 2, 7),
            Expr::Input(Type::F32, 5),
            Expr::FloatToInt {
                input: 9,
                signed: true,
            },
            Expr::IAdd(1, 10),
            Expr::FCompare(FloatCmp::SGt, 2, 11),
        ];
        let guard = guard(4, 0);
        assert_eq!(guard.try_eval(-1.), Some(false));
        assert_eq!(guard.try_eval(LIMIT as f32), Some(true));
        assert_eq!(guard.try_eval((LIMIT as f32).next_up()), Some(false));
        assert_eq!(guard.try_eval(f32::NAN), None);
        assert!(!fold(&mut nodes, &[(guard, false)]));
        assert!(fold(&mut nodes, &[(guard, true)]));
        assert!(matches!(nodes[5], Expr::Literal(Type::F32, 0)));
        assert!(matches!(nodes[8], Expr::FCompare(..)));
        assert!(matches!(nodes[12], Expr::FCompare(..)));
    }
}
