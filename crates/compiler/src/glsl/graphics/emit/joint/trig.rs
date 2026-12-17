//! Share the odd term of the existing binary32 sin/cos reduction.
//! Only the frontend's internal table operations can form this pattern.
use super::*;
use crate::Type::F32;

pub(super) fn aliases(
    nodes: &[Expr],
    map: &[usize],
    cuts: &[Option<u32>],
) -> Option<Vec<Option<usize>>> {
    use Expr::*;
    let read = |i: usize| nodes[i].remap(map);
    let mut first = reserve(nodes.len()).ok()?;
    let mut aliases = reserve(nodes.len()).ok()?;
    first.resize(nodes.len(), None);
    aliases.resize(nodes.len(), None);
    for i in 0..nodes.len() {
        if map[i] != i || cuts[i].is_some() {
            continue;
        }
        let Fma(odd, slope, base) = read(i) else {
            continue;
        };
        let Fma(_, a, b) = read(base) else { continue };
        if a != b {
            continue;
        }
        let (phase, cosine) = match (read(slope), read(a)) {
            (SinTable(x), CosTable(y)) if x == y => (x, true),
            (CosTable(x), SinTable(y)) if x == y => (x, false),
            _ => continue,
        };
        let FMul(poly, e) = read(odd) else { continue };
        let Fma(square, k, one) = read(poly) else {
            continue;
        };
        let sign = if cosine { -1f32 } else { 1f32 };
        if read(square) != FMul(e, e)
            || read(k) != Literal(F32, (-sign / 6.).to_bits())
            || read(one) != Literal(F32, sign.to_bits())
        {
            continue;
        }
        // math/trig.rs bounds |e| by pi/64. The coefficient remains
        // nonzero, so changing both coefficient signs exactly negates
        // the rounded FMA, then its product with e (including +/-0).
        match first[e] {
            None => first[e] = Some((odd, phase, cosine)),
            Some((prior, index, other)) if phase == index && other != cosine => {
                aliases[i] = Some(prior)
            }
            _ => (),
        }
    }
    aliases.iter().any(Option::is_some).then_some(aliases)
}
