//! A literal computed in advance still takes a word of the fragment push
//! bank. Prefer boundaries that make the most arithmetic exclusively dead.
//! Keep the original register lifetimes of all surviving nonliteral nodes.
use super::*;
use crate::Type;
mod fp;
#[cfg(test)]
mod tests;

fn evaluate(op: Expr, nodes: &[Expr], values: &[Option<u32>]) -> Option<u32> {
    use Expr::*;
    let one = 1f32.to_bits();
    let sign = 1 << 31;
    match op {
        Literal(Type::F32, bits) => Some(bits),
        IntegerToFloat { input, signed } => {
            // Graphics stores both integer classes as raw U32 words.
            // The explicit conversion selects the signed interpretation.
            let Literal(Type::I32 | Type::U32, word) = nodes[input] else {
                return None;
            };
            fp::integer(word, signed)
        }
        FAdd(x, y) => fp::fma(values[x]?, one, values[y]?),
        FSub(x, y) => fp::fma(values[x]?, one, values[y]? ^ sign),
        FMul(x, y) => fp::fma(values[x]?, values[y]?, sign),
        Fma(x, y, z) => fp::fma(values[x]?, values[y]?, values[z]?),
        RoundEven(x) => fp::even(values[x]?),
        // Uniforms, tables, reciprocals and all unmodeled operations stay live.
        _ => None,
    }
}

fn account(slots: &mut Vec<Push>, word: u32) -> bool {
    let literal = Push::Literal(word);
    if slots.contains(&literal) {
        return true;
    }
    if slots.len() >= 64 {
        return false;
    }
    slots.push(literal);
    true
}

// Evaluate in SSA order using the same conversion, rounding, range
// reduction and polynomial as the emitted shader. Only the actual table
// lookup is device-specific. No host transcendental is substituted.
pub(super) fn measured(
    nodes: &[Expr],
    map: Option<&[usize]>,
    table: &[[u32; 2]; 64],
) -> Option<Vec<Option<u32>>> {
    if !fp::supported() {
        return None;
    }
    let mut values: Vec<Option<u32>> = reserve(nodes.len()).ok()?;
    let mut lookup = false;
    for (i, &node) in nodes.iter().enumerate() {
        let op = map.map_or(node, |m| node.remap(m));
        if op.sources().any(|s| s >= i) {
            return None;
        }
        let word = match op {
            Expr::SinTable(input) | Expr::CosTable(input) => {
                values[input].and_then(|index| {
                    // Both halves of the biased phase range were probed.
                    if !(0x493f_ffc0..=0x4940_003f).contains(&index) {
                        return None;
                    }
                    let cosine = matches!(op, Expr::CosTable(_));
                    lookup = true;
                    Some(table[(index & 63) as usize][usize::from(cosine)])
                })
            }
            _ => evaluate(op, nodes, &values),
        };
        values.push(word);
    }
    lookup.then_some(values)
}

pub(super) fn plan(
    source: &[Expr],
    map: Option<&[usize]>,
    roots: &[usize],
    prefix: &[Push],
) -> Option<Vec<Option<u32>>> {
    if !fp::supported() {
        return None;
    }
    let n = source.len();
    let ordered = source
        .iter()
        .map(|&node| map.map_or(node, |m| node.remap(m)));
    let mut values = reserve(n).ok()?;
    for (i, node) in ordered.clone().enumerate() {
        if node.sources().any(|s| s >= i) {
            return None;
        }
        values.push(evaluate(node, source, &values));
    }

    // A common consumer (postdominator) owns all work whose uses converge
    // there. The synthetic exit n collects roots and dynamic consumers.
    let mut parent = reserve(n).ok()?;
    parent.resize(n, usize::MAX);
    for &i in roots {
        parent[map.map_or(i, |m| m[i])] = n;
    }
    for (i, node) in ordered.clone().enumerate().rev() {
        if parent[i] == usize::MAX {
            continue;
        }
        for s in node.sources() {
            let mut a = parent[s];
            let mut b = if values[i].is_some() { i } else { n };
            if a != usize::MAX {
                while a != b {
                    if a < b {
                        a = parent[a];
                    } else {
                        b = parent[b];
                    }
                }
            }
            parent[s] = b;
        }
    }
    let mut cost = reserve(n).ok()?;
    cost.resize(n, 0u16);
    let mut words = reserve(64).ok()?;
    words.extend_from_slice(prefix);
    let mut cuts = reserve(n).ok()?;
    cuts.resize(n, None);
    let mut choices = reserve(n).ok()?;
    for (i, node) in ordered.enumerate() {
        let p = parent[i];
        if p == usize::MAX {
            continue;
        }
        if let Expr::Literal(_, bits) = node {
            // A sole literal-to-float cast trades an input word for an
            // output word and removes the conversion even when full.
            if p < n
                && matches!(source[p], Expr::IntegerToFloat { .. })
                && let Some(word) = values[p]
            {
                account(&mut words, word).then_some(())?;
                cuts[p] = Some(word);
                continue;
            }
            account(&mut words, bits).then_some(())?;
        } else if let Some(word) = values[i] {
            cost[i] += 1;
            if p < n {
                cost[p] += cost[i];
            } else if cost[i] > 1 {
                choices.push((std::cmp::Reverse(cost[i]), i, word));
            }
        }
    }
    // Dynamic boundaries are disjoint. Ties use original SSA order.
    choices.sort_unstable();
    for (_, i, bits) in choices {
        if account(&mut words, bits) {
            cuts[i] = Some(bits);
        }
    }
    cuts.iter().any(Option::is_some).then_some(cuts)
}
