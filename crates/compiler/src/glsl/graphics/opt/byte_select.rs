//! Share the predicate chain of a vector of byte-valued FP32 constants.
//! CSEL copies all 32 bits of the chosen arm. Extract the bytes only at the
//! end, then convert each back to its exact original FP32 value.
use super::{Builder, Expr, Type, compact_live, count_uses};
use g31_bifrost::isa::Bitwise;

fn byte(expr: Expr) -> Option<u8> {
    let Expr::Literal(Type::F32, bits) = expr else {
        return None;
    };
    let v = f32::from_bits(bits) as u8;
    (f32::from(v).to_bits() == bits).then_some(v)
}

struct Table {
    rows: Vec<(usize, u32)>,
    default: u32,
}

fn read(nodes: &[Expr], uses: &[u32], start: usize, width: usize) -> Option<Table> {
    let mut row = start;
    let mut rows = Vec::new();
    // Bound compile time for deep or partially matching ladders.
    for _ in 0..64 {
        let Expr::FSelect { cond, no: tail, .. } = nodes[row] else {
            return None;
        };
        let last = byte(nodes[tail]).is_some();
        let mut yes = [0; 4];
        let mut no = [0; 4];
        for lane in 0..width {
            let Expr::FSelect {
                cond: c,
                yes: y,
                no: n,
            } = nodes[row + lane]
            else {
                return None;
            };
            if c != cond || (row != start && uses[row + lane] != 1) {
                return None;
            }
            yes[lane] = byte(nodes[y])?;
            if last {
                no[lane] = byte(nodes[n])?;
            } else if n != tail + lane || tail + width > row {
                return None;
            }
        }
        rows.push((cond, u32::from_le_bytes(yes)));
        if last {
            // Short ladders rarely repay the shifts and conversions.
            return (rows.len() >= 6).then_some(Table {
                rows,
                default: u32::from_le_bytes(no),
            });
        }
        row = tail;
    }
    None
}

pub(super) fn pack(
    nodes: &[Expr],
    lines: &[usize],
    roots: &mut [usize],
    limit: usize,
) -> Option<(Vec<Expr>, Vec<usize>)> {
    let mut uses = None;
    let (start, width, table) = (0..nodes.len()).rev().find_map(|i| {
        let Expr::FSelect { cond, .. } = nodes[i] else {
            return None;
        };
        if i > 0 && matches!(nodes[i-1], Expr::FSelect {cond:c,..} if c == cond) {
            return None;
        }
        let width = nodes[i..]
            .iter()
            .take(4)
            .take_while(|e| matches!(e, Expr::FSelect {cond:c,..} if *c == cond))
            .count();
        if width < 2 || i < 5 * width {
            return None;
        }
        let uses = uses.get_or_insert_with(|| count_uses(nodes, roots));
        Some((i, width, read(nodes, uses, i, width)?))
    })?;
    let mut b = Builder::new(nodes.len(), limit)?;
    let mut map = vec![0; nodes.len()];
    for (i, &expr) in nodes.iter().enumerate() {
        let line = lines[i];
        if i == start {
            let mut packed = b.push(Expr::Literal(Type::U32, table.default), line)?;
            for &(cond, bits) in table.rows.iter().rev() {
                let yes = b.push(Expr::Literal(Type::U32, bits), line)?;
                packed = b.push(
                    Expr::FSelect {
                        cond: map[cond],
                        yes,
                        no: packed,
                    },
                    line,
                )?;
            }
            let mask = b.push(Expr::Literal(Type::U32, 255), line)?;
            for lane in 0..width {
                let value = if lane == 0 {
                    packed
                } else {
                    let shift = b.push(Expr::Literal(Type::U32, lane as u32 * 8), line)?;
                    b.push(Expr::Bitwise(Bitwise::Shr, packed, shift), line)?
                };
                let input = b.push(Expr::Bitwise(Bitwise::And, value, mask), line)?;
                map[i + lane] = b.push(
                    Expr::IntegerToFloat {
                        input,
                        signed: false,
                    },
                    line,
                )?;
            }
        } else if !(start..start + width).contains(&i) {
            map[i] = b.push(expr.remap(&map), line)?;
        }
    }
    let mut next: Vec<_> = roots.iter().map(|&r| map[r]).collect();
    let result = compact_live(&b.nodes, &b.lines, &mut next)?;
    if result.0.len() >= nodes.len() {
        return None;
    }
    roots.copy_from_slice(&next);
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evaluate(nodes: &[Expr], roots: &[usize], mask: u32) -> Vec<u32> {
        let mut values = Vec::<u32>::new();
        for &node in nodes {
            values.push(match node {
                Expr::Input(_, lane) => f32::from((mask & (1 << lane) != 0) as u8).to_bits(),
                Expr::Literal(_, bits) => bits,
                Expr::FSelect { cond, yes, no } => values[if values[cond] != 0 { yes } else { no }],
                Expr::Bitwise(Bitwise::And, a, b) => values[a] & values[b],
                Expr::Bitwise(Bitwise::Shr, a, b) => values[a] >> values[b],
                Expr::IntegerToFloat {
                    input,
                    signed: false,
                } => (values[input] as f32).to_bits(),
                _ => panic!("unexpected operation {node:?}"),
            });
        }
        roots.iter().map(|&r| values[r]).collect()
    }

    #[test]
    fn packed_lanes_are_bit_exact_for_every_branch_outcome() {
        for width in 2..=4 {
            let mut nodes: Vec<_> = (0..8).map(|i| Expr::Input(Type::F32, i)).collect();
            for i in 0..9 * width {
                nodes.push(Expr::Literal(
                    Type::F32,
                    (((i * 73) % 256) as f32).to_bits(),
                ));
            }
            let mut row = 8;
            for cond in 0..8 {
                let new = nodes.len();
                for lane in 0..width {
                    nodes.push(Expr::FSelect {
                        cond,
                        yes: 8 + (cond + 1) * width + lane,
                        no: row + lane,
                    });
                }
                row = new;
            }
            let roots: Vec<_> = (row..row + width).collect();
            let mut packed_roots = roots.clone();
            let lines = vec![1; nodes.len()];
            let (packed, _) = pack(&nodes, &lines, &mut packed_roots, 256).unwrap();
            for mask in 0..256 {
                assert_eq!(
                    evaluate(&nodes, &roots, mask),
                    evaluate(&packed, &packed_roots, mask)
                );
            }
            for value in [-0.0f32, -1.0, 3.25, 256.0, f32::INFINITY, f32::NAN] {
                nodes[8] = Expr::Literal(Type::F32, value.to_bits());
                let mut result = roots.clone();
                assert!(pack(&nodes, &lines, &mut result, 256).is_none());
                assert_eq!(result, roots);
            }
        }
    }
}
