//! Levels and layers of lookups as the words that the texture unit takes. They are a
//! part of the graph in front of the emitter, so that several lookups can share one.
use super::*;
use g31_bifrost::isa::Bitwise;
use lookups::Form;

/// Give every lookup of `shader` the words for its level and its layer.
pub(in crate::glsl::graphics) fn settle(shader: &mut Shader<'_>) {
    let mut wanted = Vec::new();
    for lookup in &mut shader.lookups {
        lookup.for_each_form(|node, form| wanted.push((*node, form)));
    }
    if wanted.is_empty() {
        return;
    }
    wanted.sort_unstable();
    wanted.dedup();

    // Each word comes right behind the number that it is made from.
    let (old, lines) = (
        std::mem::take(&mut shader.nodes),
        std::mem::take(&mut shader.lines),
    );
    let mut map = vec![0; old.len()];
    let mut found = Map::default();
    let mut next = wanted.into_iter().peekable();
    for (i, (node, line)) in old.iter().zip(lines).enumerate() {
        let mut push = |node| {
            shader.nodes.push(node);
            shader.lines.push(line);
            shader.nodes.len() - 1
        };
        map[i] = push(node.remap(&map));
        while let Some((_, form)) = next.next_if(|&(at, _)| at == i) {
            let word = match *node {
                Expr::Literal(_, bits) => push(Expr::Literal(Type::U32, constant(form, bits))),
                _ => word(form, map[i], &mut push),
            };
            found.insert((map[i], form), word);
        }
    }
    let mut roots = collect_roots(shader);
    for root in &mut roots {
        *root = map[*root];
    }
    write_roots(shader, &roots);
    for lookup in &mut shader.lookups {
        lookup.for_each_form(|node, form| *node = found[&(*node, form)]);
    }
}

/// Levels between -16 and 16 are enough for every texture, and have room in eight
/// bits before the point.
const HIGHEST: f32 = 16.0;
/// Steps of a level.
const STEPS: f32 = 256.0;

fn constant(form: Form, bits: u32) -> u32 {
    let number = f32::from_bits(bits);
    match form {
        Form::Level => {
            let steps = (number.clamp(-HIGHEST, HIGHEST) * STEPS).round();
            steps as i32 as u32 & 0xffff
        }
        Form::Texel => bits.wrapping_shl(8),
        Form::Layer => (number.max(0.0) + 0.5) as u32,
    }
}

fn word(form: Form, x: usize, push: &mut impl FnMut(Expr) -> usize) -> usize {
    let float = |v: f32| Expr::Literal(Type::F32, v.to_bits());
    match form {
        // Limits around zero cost nothing behind a product.
        Form::Level => {
            let scale = push(float(1.0 / HIGHEST));
            let part = push(Expr::FMul(x, scale));
            let lowest = push(float(-1.0));
            let part = push(Expr::FMax(part, lowest));
            let highest = push(float(1.0));
            let part = push(Expr::FMin(part, highest));
            let steps = push(float(HIGHEST * STEPS));
            let input = push(Expr::FMul(part, steps));
            let level = push(Expr::FloatToInt {
                input,
                signed: true,
            });
            let lower = push(Expr::Literal(Type::U32, 0xffff));
            push(Expr::Bitwise(Bitwise::And, level, lower))
        }
        Form::Texel => {
            let places = push(Expr::Literal(Type::U32, 8));
            push(Expr::Bitwise(Bitwise::Shl, x, places))
        }
        Form::Layer => {
            let half = push(float(0.5));
            let nearest = push(Expr::FAdd(x, half));
            let zero = push(float(0.0));
            let input = push(Expr::FMax(nearest, zero));
            push(Expr::FloatToInt {
                input,
                signed: false,
            })
        }
    }
}
