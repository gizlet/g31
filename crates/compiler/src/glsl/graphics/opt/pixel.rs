//! Optional specialization of integer fragment coordinates for bounded
//! draw-uniform translation. No assumption is made about the viewport or
//! the translated coordinate's sign.
use super::super::{
    buffer::{corrected_const_scales, exact_const_rcp_f32},
    emit::GuardInput,
    general::{GENERAL_FRAG_COORD_X, GENERAL_FRAG_COORD_Y},
};
use super::{Expr, Shader, Type, UniformGuard, collect_roots, count_uses};
use g31_bifrost::isa::FloatCmp;

const LIMIT: u32 = 1 << 16;

fn guard(slot: u8, word: u16) -> UniformGuard {
    UniformGuard {
        slot,
        word,
        input: GuardInput::Magnitude,
        cmp: FloatCmp::UGe as u8,
        rhs_bits: (LIMIT as f32).to_bits(),
        rhs_on_left: true,
    }
}

fn source(nodes: &[Expr], a: usize) -> Option<(u8, u64)> {
    // Hardware pixel indices are u16. Reflection and the sample center keep
    // both axes in [-65536,65536]. With the bounded offset, a rounded FP32
    // sum and floor remain within the exactly representable endpoints.
    let (coord, mul) = match nodes[a] {
        Expr::Bitwise(g31_bifrost::isa::Bitwise::Shl, x, shift) => match nodes[shift] {
            Expr::Literal(Type::U32 | Type::I32, k @ 1..=5) => (x, 1u32 << k),
            _ => return None,
        },
        Expr::IMul(x, y) => match (nodes[x], nodes[y]) {
            (Expr::Literal(Type::U32 | Type::I32, k), _) => (y, k),
            (_, Expr::Literal(Type::U32 | Type::I32, k)) => (x, k),
            _ => return None,
        },
        _ => (a, 1),
    };
    let Expr::FloatToInt {
        input,
        signed: true,
    } = nodes[coord]
    else {
        return None;
    };
    let input = if let Expr::Floor(x) = nodes[input] {
        x
    } else {
        input
    };
    let (x, y) = match nodes[input] {
        Expr::FSub(x, y) | Expr::FAdd(x, y) => (x, y),
        _ => return None,
    };
    for (coord, offset) in [(x, y), (y, x)] {
        if matches!(
            nodes[coord],
            Expr::Input(Type::F32, GENERAL_FRAG_COORD_X | GENERAL_FRAG_COORD_Y)
        ) && let Expr::Input(Type::F32, slot @ 4..=59) = nodes[offset]
        {
            return Some((
                slot as u8,
                u64::from((mul as i32).unsigned_abs()) * 2 * u64::from(LIMIT),
            ));
        }
    }
    None
}

struct Step {
    input: usize,
    converted: usize,
    mul: usize,
    scalar: usize,
}
fn step(nodes: &[Expr], id: usize) -> Option<Step> {
    let Expr::FloatToInt {
        input: mul,
        signed: true,
    } = nodes[id]
    else {
        return None;
    };
    let Expr::FMul(converted, scalar) = nodes[mul] else {
        return None;
    };
    let Expr::IntegerToFloat {
        input,
        signed: true,
    } = nodes[converted]
    else {
        return None;
    };
    Some(Step {
        input,
        converted,
        mul,
        scalar,
    })
}

struct Proof {
    slot: u8,
    first: Step,
    second: Step,
    correction: usize,
}

impl Proof {
    // Reuse two existing SSA slots only if neither has any other consumers,
    // including texture inputs, loop outputs and shader interface values.
    fn exclusive(&self, uses: &[u32]) -> bool {
        uses[self.second.mul] == 1 && uses[self.correction] == 1
    }
}

// Match the complete signed quotient emitted by corrected_const_divmod.
// Its positive correction scale also divides the original integer exactly
// if the guarded range proof succeeds. Negative values truncate symmetrically.
fn proof(nodes: &[Expr], id: usize) -> Option<Proof> {
    let Expr::IAdd(q0, q1) = nodes[id] else {
        return None;
    };
    let first = step(nodes, q0)?;
    let second = step(nodes, q1)?;
    let Expr::ISub(x, prod) = nodes[second.input] else {
        return None;
    };
    let Expr::IMul(q, d) = nodes[prod] else {
        return None;
    };
    if x != first.input || q != q0 || first.converted >= second.mul {
        return None;
    }
    let Expr::Literal(Type::U32 | Type::I32, d) = nodes[d] else {
        return None;
    };
    let (slot, max) = source(nodes, x)?;
    let [estimate, correction] = corrected_const_scales(d)?;
    if exact_const_rcp_f32(d, max)? != correction
        || nodes[first.scalar] != Expr::Literal(Type::F32, estimate.to_bits())
        || nodes[second.scalar] != Expr::Literal(Type::F32, correction.to_bits())
    {
        return None;
    }
    Some(Proof {
        slot,
        first,
        second,
        correction: q1,
    })
}

pub(in crate::glsl::graphics) fn detect(
    shader: &Shader<'_>,
    live: &[bool],
    word: impl Fn(u8) -> Option<u16>,
    guards: &mut Vec<UniformGuard>,
) {
    // A pair of independent offsets consumes at most two of the six
    // existing predicate bits. No numeric coordinate enters the cache key.
    let mut used = 0u64;
    let mut uses = None;
    for (id, &visible) in live.iter().enumerate() {
        if guards.len() >= 6 || used.count_ones() >= 2 {
            return;
        }
        if visible
            && let Some(p) = proof(&shader.nodes, id)
            && used & (1u64 << p.slot) == 0
            && let Some(word) = word(p.slot)
        {
            let counts =
                uses.get_or_insert_with(|| count_uses(&shader.nodes, &collect_roots(shader)));
            if !p.exclusive(counts) {
                continue;
            }
            guards.push(guard(p.slot, word));
            used |= 1u64 << p.slot;
        }
    }
}

pub(in crate::glsl::graphics) fn fold(
    shader: &mut Shader<'_>,
    specs: &[(UniformGuard, bool)],
) -> bool {
    let mut slots = 0u64;
    for &(g, yes) in specs {
        if yes && (4..=59).contains(&g.slot) && g == guard(g.slot, g.word) {
            slots |= 1u64 << g.slot;
        }
    }
    if slots == 0 {
        return false;
    }
    let uses = count_uses(&shader.nodes, &collect_roots(shader));
    let mut touched = false;
    for i in 0..shader.nodes.len() {
        if let Some(p) = proof(&shader.nodes, i)
            && slots & (1u64 << p.slot) != 0
            && p.exclusive(&uses)
        {
            // Floor is already an exactly representable integer in this
            // range. Other sources keep their explicit truncation or scale.
            let src = match shader.nodes[p.first.input] {
                Expr::FloatToInt {
                    input,
                    signed: true,
                } if matches!(shader.nodes[input], Expr::Floor(_)) => input,
                _ => p.first.converted,
            };
            shader.nodes[p.second.mul] = Expr::FMul(src, p.second.scalar);
            shader.nodes[i] = shader.nodes[p.correction];
            touched = true;
        }
    }
    touched
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphics::{Stage, compile_general_shader, link};
    use g31_bifrost::isa::Bitwise;

    fn coords(shader: &Shader<'_>, pixel: [f32; 2], offset: [f32; 2]) -> [i32; 2] {
        let mut values = vec![0u32; shader.nodes.len()];
        for (i, &e) in shader.nodes.iter().enumerate() {
            let f = |j: usize| f32::from_bits(values[j]);
            values[i] = match e {
                Expr::Input(Type::F32, GENERAL_FRAG_COORD_X) => pixel[0].to_bits(),
                Expr::Input(Type::F32, GENERAL_FRAG_COORD_Y) => pixel[1].to_bits(),
                Expr::Input(Type::F32, slot @ 4..=5) => offset[usize::from(slot - 4)].to_bits(),
                Expr::Literal(_, v) => v,
                Expr::FSub(x, y) => (f(x) - f(y)).to_bits(),
                Expr::FAdd(x, y) => (f(x) + f(y)).to_bits(),
                Expr::Floor(x) => f(x).floor().to_bits(),
                Expr::FMul(x, y) => (f(x) * f(y)).to_bits(),
                Expr::IntegerToFloat {
                    input,
                    signed: true,
                } => (values[input] as i32 as f32).to_bits(),
                Expr::FloatToInt {
                    input,
                    signed: true,
                } => f(input) as i32 as u32,
                Expr::IAdd(x, y) => values[x].wrapping_add(values[y]),
                Expr::ISub(x, y) => values[x].wrapping_sub(values[y]),
                Expr::IMul(x, y) => values[x].wrapping_mul(values[y]),
                Expr::Bitwise(Bitwise::Shl, x, y) => values[x] << values[y],
                _ => panic!("unexpected operand {e:?}"),
            };
        }
        let color = shader.outputs.entries[0].value.as_ref().unwrap();
        [color.idx[0], color.idx[1]].map(|id| match shader.nodes[id] {
            Expr::IntegerToFloat {
                input,
                signed: true,
            } => values[input] as i32,
            other => panic!("unexpected output {other:?}"),
        })
    }

    #[test]
    fn bound_guards_select_only_safe_pixel_divisions() {
        let vs = compile_general_shader(
            Stage::Vertex,
            "#version 300 es\nin vec2 p; void main(){gl_Position=vec4(p,0.,1.);}",
        )
        .unwrap();
        for precision in ["highp", "mediump", "lowp"] {
            let src = format!(
                "#version 300 es\nprecision {precision} int; precision {precision} float;
                uniform vec2 offset; out vec4 c;
                void main() {{ ivec2 p=ivec2(floor(gl_FragCoord.xy-offset));
                    c=vec4(float(p.x/37),float((p.y*8)/15),0.,1.); }}"
            );
            let mut fs = compile_general_shader(Stage::Fragment, &src).unwrap();
            let base = link(&vs, &fs).unwrap();
            let guards = base.uniform_guards();
            assert_eq!(guards.len(), 2);
            let limit = LIMIT as f32;
            for g in guards {
                assert_eq!(g, &guard(g.slot, g.word));
                for x in [-limit, limit, -0., 0., -0.5, f32::from_bits(1)] {
                    assert_eq!(g.try_eval(x), Some(true));
                }
                for x in [
                    limit.next_up(),
                    -limit.next_up(),
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::MAX,
                ] {
                    assert_eq!(g.try_eval(x), Some(false));
                }
            }
            fs.set_guard_outcomes(guards, 0);
            assert_eq!(link(&vs, &fs).unwrap().code(), base.code());
            fs.set_guard_outcomes(guards, 3);
            assert!(link(&vs, &fs).unwrap().fragment_tuples() < base.fragment_tuples());
            let mut specialized = super::super::optimize(&fs).unwrap();
            assert!(fold(&mut specialized, &fs.uniform_guard_specs));
            let optimized = super::super::optimize(&specialized).unwrap();
            for i in 0..=u16::MAX {
                let pixel = [f32::from(i) + 0.5, f32::from(i) - 0.5];
                for offset in [
                    [-limit, -limit],
                    [limit, limit],
                    [0.5, -0.5],
                    [16383.75, -2048.125],
                ] {
                    let x = (pixel[0] - offset[0]).floor() as i32;
                    let y = (pixel[1] - offset[1]).floor() as i32;
                    assert_eq!(coords(&optimized, pixel, offset), [x / 37, (y * 8) / 15]);
                }
            }
        }
    }

    #[test]
    fn do_not_change_shared_or_unproven_division_operands() {
        let vs = compile_general_shader(
            Stage::Vertex,
            "#version 300 es\nin vec2 p; void main(){gl_Position=vec4(p,0.,1.);}",
        )
        .unwrap();
        for expr in [
            "p / 7 + p % 7",
            "(p << 6) / 7",
            "(p * 63) / 11",
            "p / -7",
            "int(offset.x * offset.y) / 7",
        ] {
            let src = format!("#version 300 es\nprecision highp float; precision highp int; uniform vec2 offset; out vec4 c;
            void main(){{int p=int(gl_FragCoord.x-offset.x);c=vec4(float({expr}));}} ");
            let fs = compile_general_shader(Stage::Fragment, &src).unwrap();
            let mut optimized = super::super::optimize(&fs).unwrap();
            let before = optimized.nodes.clone();
            assert!(!fold(&mut optimized, &[(guard(4, 0), true)]), "{expr}");
            assert_eq!(optimized.nodes, before);
            assert!(
                link(&vs, &fs).unwrap().uniform_guards().is_empty(),
                "{expr}"
            );
        }
    }
}
