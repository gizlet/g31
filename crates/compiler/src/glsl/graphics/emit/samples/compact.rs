//! Shorten a completed sample schedule without changing FAU placement,
//! arithmetic order, the texture messages or their scoreboard dependencies.
use super::{Alu, CARRY, Op};
use crate::graphics::SampleAlu;

#[cfg(test)]
mod tests;

// Staging ABI of Sample2DAt and BlendTarget. Treat interpolation scratch
// as clobbered even on chips that leave it intact across TEX.
const COLOR: u16 = 0xf;
const COORDS: [u16; 2] = [1 << 8, 1 << 9];
const SCRATCH: u16 = 0xf << 8;
fn bit(reg: u8) -> u16 {
    1 << reg
}

fn access(op: Op) -> Option<(u16, u16)> {
    let reg = |r: u8| 1u16.checked_shl(u32::from(r));
    Some(match op {
        Op::Push { dst, .. } => (0, reg(dst)?),
        Op::Move { dst, src } => (reg(src)?, reg(dst)?),
        Op::Arithmetic { dst, op: alu } | Op::ArithmeticPush { dst, op: alu, .. } => {
            let (Alu::FMul(a, b) | Alu::FAdd(a, b) | Alu::FSub(a, b)) = alu else {
                return None;
            };
            let mut reads = reg(a)? | reg(b)?;
            if let Op::ArithmeticPush { src, .. } = op {
                let fau = reg(src)?;
                if reads & fau == 0 {
                    return None;
                }
                reads &= !fau;
            }
            (reads, reg(dst)?)
        }
        Op::Sample2DAt(0 | 1) => (COORDS[0] | COORDS[1], COLOR | SCRATCH),
        Op::Interpolate | Op::InterpolateFlat(_) => (0, SCRATCH),
        Op::AlphaTest | Op::BlendTarget(0) => (COLOR, 0),
        _ => return None,
    })
}

// Every operation is checked before the first edit.
fn live(ops: &[Op]) -> u16 {
    ops.iter().rev().fold(0, |live, &op| {
        let (reads, writes) = access(op).unwrap();
        (live & !writes) | reads
    })
}

#[derive(Clone, Copy)]
struct Coord {
    at: usize,
    // Preserve operand order even for a commutative product.
    key: (u8, u8, bool),
    offset_src: u8,
}

fn coord(ops: &[Op], tex: usize, lane: u16) -> Option<Coord> {
    let sum = ops[..tex]
        .iter()
        .rposition(|&op| access(op).unwrap().1 & lane != 0)?;
    let at = sum.checked_sub(1)?;
    let Op::ArithmeticPush {
        dst: tmp,
        op: Alu::FMul(x, y),
        src,
        word,
    } = ops[at]
    else {
        return None;
    };
    let Op::ArithmeticPush {
        dst,
        op: Alu::FAdd(a, b),
        src: offset_src,
        ..
    } = ops[sum]
    else {
        return None;
    };
    if (x == src) == (y == src)
        || tmp == offset_src
        || !((a == tmp && b == offset_src) || (b == tmp && a == offset_src))
        || (dst != tmp && live(&ops[sum + 1..]) & bit(tmp) != 0)
    {
        return None;
    }
    Some(Coord {
        at,
        key: (if x == src { y } else { x }, word, x == src),
        offset_src,
    })
}

// Both users are immediately following offset adds. Keep the rounded
// product in a carry register untouched throughout the interval and dead
// after the second use. The last use of the source may itself free a slot.
fn share(ops: &mut Vec<Op>, a: Coord, b: Coord) -> bool {
    if a.key != b.key || a.at + 1 >= b.at {
        return false;
    }
    let mut free = CARRY & !live(&ops[b.at + 1..]) & !bit(a.offset_src) & !bit(b.offset_src);
    for (i, &op) in ops[a.at..b.at].iter().enumerate() {
        let (reads, writes) = access(op).unwrap();
        if writes & bit(a.key.0) != 0 {
            return false;
        }
        free &= !writes;
        if i != 0 {
            free &= !reads;
        }
    }
    if free == 0 {
        return false;
    }
    let chosen = free.trailing_zeros() as u8;
    let Op::ArithmeticPush { dst, .. } = &mut ops[a.at] else {
        unreachable!()
    };
    *dst = chosen;
    for i in [a.at, b.at] {
        let Op::ArithmeticPush {
            src,
            op: Alu::FAdd(x, y),
            ..
        } = &mut ops[i + 1]
        else {
            unreachable!()
        };
        if x == src {
            *y = chosen;
        } else {
            *x = chosen;
        }
    }
    ops.remove(b.at);
    true
}

fn reuse(ops: &mut Vec<Op>) {
    // At most four independent sample phases. Recompute the two indices
    // after each edit so swizzles and overlapping intervals stay valid.
    let mut tex = 0;
    while let Some(i) = ops[tex..]
        .iter()
        .position(|op| matches!(op, Op::Sample2DAt(_)))
    {
        let first = tex + i;
        tex = first + 1;
        for lane in COORDS {
            let Some(a) = coord(ops, first, lane) else {
                continue;
            };
            let Some(j) = ops[tex..]
                .iter()
                .position(|op| matches!(op, Op::Sample2DAt(_)))
            else {
                return;
            };
            for other in COORDS {
                if let Some(b) = coord(ops, tex + j, other)
                    && share(ops, a, b)
                {
                    break;
                }
            }
        }
    }
}

// Coalesce only terminal output copies whose source is dead afterwards.
// Neither the original temporary nor the output can be touched in between.
fn direct(ops: &mut Vec<Op>) {
    let Some(tex) = ops.iter().rposition(|op| matches!(op, Op::Sample2DAt(_))) else {
        return;
    };
    for i in (tex + 1..ops.len()).rev() {
        let Op::Move { dst, src } = ops[i] else {
            continue;
        };
        if COLOR & bit(dst) == 0 || dst == src || live(&ops[i + 1..]) & bit(src) != 0 {
            continue;
        }
        for j in (tex + 1..i).rev() {
            let (reads, writes) = access(ops[j]).unwrap();
            if writes & bit(src) != 0 {
                if let Op::Arithmetic { dst: out, .. } | Op::ArithmeticPush { dst: out, .. } =
                    &mut ops[j]
                {
                    *out = dst;
                    ops.remove(i);
                }
                break;
            }
            if (reads | writes) & (bit(src) | bit(dst)) != 0 {
                break;
            }
        }
    }
}

pub(in super::super) fn compact(ops: &mut Vec<Op>, options: SampleAlu, words: usize) -> usize {
    let [
        Op::Interpolate | Op::InterpolateFlat(0),
        body @ ..,
        Op::AlphaTest,
        Op::BlendTarget(0),
    ] = &ops[..]
    else {
        return 0;
    };
    // Never hide an invalid operand by eliminating its instruction.
    if body.iter().any(|&op| {
        access(op).is_none()
            || match op {
                Op::Push { word, .. } | Op::ArithmeticPush { word, .. } => {
                    usize::from(word) >= words.min(64)
                }
                Op::Interpolate | Op::InterpolateFlat(_) | Op::AlphaTest | Op::BlendTarget(_) => {
                    true
                }
                _ => false,
            }
    }) {
        return 0;
    }
    let old = ops.len();
    if options.reuse {
        reuse(ops)
    }
    if options.direct_export {
        direct(ops)
    }
    old - ops.len()
}
