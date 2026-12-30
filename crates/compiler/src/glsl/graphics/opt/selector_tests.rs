//! Check the actual scalar lookup operands, including dynamic early returns.
use super::*;
use g31_bifrost::isa::FloatCmp;

/// The bits of both coordinates. The number of the side takes the place of
/// those that all numbers from 2^-63 to 1 start with.
fn project([x, y, z]: [f32; 3]) -> [u32; 2] {
    let [ax, ay, az] = [x, y, z].map(f32::abs);
    let (s, t, face) = if ax >= ay && ax >= az {
        if x >= 0. { (-z, -y, 0) } else { (z, -y, 1) }
    } else if ay >= az {
        if y >= 0. { (x, z, 2) } else { (x, -z, 3) }
    } else if z >= 0. {
        (x, -y, 4)
    } else {
        (-x, -y, 5)
    };
    let scale = 0.5 * ax.max(ay).max(az).max(1e-12).recip();
    let [s, t] = [s, t].map(|v| v.mul_add(scale, 0.5).to_bits());
    [s & (u32::MAX >> 3) | face << 29, t]
}

fn evaluate(shader: &Shader<'_>, key: i32, direction: [f32; 3]) -> [u32; 2] {
    let lookup = shader.lookups[0];
    let lookups::LookupKind::Any(access) = lookup.kind else {
        panic!()
    };
    assert!(access.cube && access.layer.is_none());
    let mut values = vec![0u32; shader.nodes.len()];
    for (i, &e) in shader.nodes.iter().enumerate() {
        let f = |id: usize| f32::from_bits(values[id]);
        let b = |value: bool| if value { 1.0f32.to_bits() } else { 0 };
        values[i] = match e {
            Expr::Input(_, 4) => key as u32,
            Expr::Input(_, s @ 5..=7) => direction[usize::from(s - 5)].to_bits(),
            Expr::Input(..) => 0,
            Expr::Literal(_, w) => w,
            Expr::ToSigned(x) | Expr::ToUnsigned(x) => values[x],
            Expr::FCompare(FloatCmp::UGe, a, b1) => b(values[a] >= values[b1]),
            Expr::FCompare(FloatCmp::IEq, a, b1) => b(values[a] == values[b1]),
            Expr::FCompare(FloatCmp::Ge, a, b1) => b(f(a) >= f(b1)),
            Expr::FCompare(FloatCmp::Gt, a, b1) => b(f(a) > f(b1)),
            Expr::FSelect { cond, yes, no } => values[if f(cond) > 0. { yes } else { no }],
            Expr::FMin(a, b) => f(a).min(f(b)).to_bits(),
            Expr::FMax(a, b) => f(a).max(f(b)).to_bits(),
            Expr::FAbs(a) => f(a).abs().to_bits(),
            Expr::Reciprocal(a) => f(a).recip().to_bits(),
            Expr::FAdd(a, b) => (f(a) + f(b)).to_bits(),
            Expr::FSub(a, b) => (f(a) - f(b)).to_bits(),
            Expr::FMul(a, b) => (f(a) * f(b)).to_bits(),
            Expr::Fma(a, b, c) => f(a).mul_add(f(b), f(c)).to_bits(),
            Expr::FNma(a, b, c) => (-f(a)).mul_add(f(b), f(c)).to_bits(),
            Expr::Bitwise(g31_bifrost::isa::Bitwise::And, a, b) => values[a] & values[b],
            Expr::Bitwise(g31_bifrost::isa::Bitwise::Or, a, b) => values[a] | values[b],
            _ => panic!("unexpected lookup source {e:?}"),
        };
    }
    lookup.uv.map(|i| values[i])
}

#[test]
fn projected_early_returns_preserve_all_faces_and_axis_ties() {
    for precision in ["highp", "mediump", "lowp"] {
        let src = format!(
            "#version 300 es\nprecision {precision} float; precision {precision} int;
            uniform int key; uniform vec3 v; uniform highp samplerCube tex; out vec4 color;
            vec3 pick() {{
                if(key == 0) {{return v.yxz;}}
                else if(key == 1) {{return v.zxy;}}
                else if(key == 2) {{return v.xzy;}}
                else if(key == 3) {{return v.yzx;}}
                return v;
            }}
            void main() {{color = texture(tex,pick());}}"
        );
        let shader = compile_general_shader(Stage::Fragment, &src).unwrap();
        let optimized = super::opt::optimize(&shader).unwrap();
        assert!(
            optimized
                .nodes
                .iter()
                .any(|e| matches!(e, Expr::FCompare(FloatCmp::UGe, ..)))
        );
        let points = [-1e8, -1., -0.5, -1e-13, -0., 0., 1e-13, 0.5, 1., 1e8];
        for key in [i32::MIN, -1, 0, 1, 2, 3, 4, i32::MAX] {
            for x in points {
                for y in points {
                    for z in points {
                        let dir = [x, y, z];
                        let want = project(match key {
                            0 => [y, x, z],
                            1 => [z, x, y],
                            2 => [x, z, y],
                            3 => [y, z, x],
                            _ => dir,
                        });
                        for variant in [&shader, &optimized] {
                            assert_eq!(
                                evaluate(variant, key, dir),
                                want,
                                "{precision} key {key} direction {dir:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn redundant_select_needs_distinct_integer_keys_and_a_matching_fallback() {
    let mut b = Builder::new(32, 64).unwrap();
    let x = b.push(Expr::Input(Type::U32, 4), 1).unwrap();
    let y = b.push(Expr::Input(Type::U32, 5), 1).unwrap();
    let a = b.push(Expr::Literal(Type::U32, 3), 1).unwrap();
    let d = b.push(Expr::Literal(Type::U32, u32::MAX), 1).unwrap();
    let p = b.push(Expr::FCompare(FloatCmp::IEq, x, a), 1).unwrap();
    let q = b.push(Expr::FCompare(FloatCmp::IEq, d, x), 1).unwrap();
    let unrelated = b.push(Expr::FCompare(FloatCmp::IEq, y, d), 1).unwrap();
    let mut select = |cond, yes, no| b.simplify(Expr::FSelect { cond, yes, no }, 1, &[]).unwrap();
    let inner = select(q, y, x);
    assert_eq!(select(p, x, inner), inner);
    let other = select(unrelated, y, x);
    assert_ne!(select(p, x, other), other);
    assert_ne!(select(q, x, inner), inner);
    assert_ne!(select(p, a, inner), inner);
}

#[test]
fn integer_key_range_requires_no_gaps_and_one_shared_operand() {
    use Expr::{FCompare, FMax, Input, Literal};
    use FloatCmp::{IEq, UGe};
    let mut b = Builder::new(128, 128).unwrap();
    let x = b.push(Input(Type::U32, 4), 1).unwrap();
    let y = b.push(Input(Type::U32, 5), 1).unwrap();
    let zero = b.push(Literal(Type::U32, 0), 1).unwrap();
    let one = b.push(Literal(Type::U32, 1), 1).unwrap();
    let two = b.push(Literal(Type::U32, 2), 1).unwrap();
    let big = b.push(Literal(Type::U32, u32::MAX), 1).unwrap();
    let a = b.push(FCompare(IEq, zero, x), 1).unwrap();
    let c = b.push(FCompare(IEq, one, x), 1).unwrap();
    let d = b.push(FCompare(IEq, x, two), 1).unwrap();
    let other = b.push(FCompare(IEq, y, one), 1).unwrap();
    let high = b.push(FCompare(IEq, x, big), 1).unwrap();
    let inner = b.push(FMax(d, c), 1).unwrap();
    let result = b.simplify(FMax(inner, a), 1, &[]).unwrap();
    assert_eq!(b.nodes[result], FCompare(UGe, two, x));
    for tail in [d, other, high] {
        let result = b.simplify(FMax(a, tail), 1, &[]).unwrap();
        assert!(matches!(b.nodes[result], FMax(..)));
    }
}

#[test]
fn range_select_with_matching_fallback_requires_all_inner_keys_in_range() {
    use Expr::{FCompare, FSelect, Input, Literal};
    use FloatCmp::{IEq, UGe};
    let mut b = Builder::new(64, 128).unwrap();
    let x = b.push(Input(Type::U32, 4), 1).unwrap();
    let y = b.push(Input(Type::U32, 5), 1).unwrap();
    let one = b.push(Literal(Type::U32, 1), 1).unwrap();
    let two = b.push(Literal(Type::U32, 2), 1).unwrap();
    let large = b.push(Literal(Type::U32, u32::MAX), 1).unwrap();
    let guard = b.push(FCompare(UGe, two, x), 1).unwrap();
    let p = b.push(FCompare(IEq, x, one), 1).unwrap();
    for (key, tag, fallback, ok) in [
        (x, two, x, true),
        (x, large, x, false),
        (y, two, x, false),
        (x, two, y, false),
    ] {
        let end = b.push(FCompare(IEq, tag, key), 1).unwrap();
        let last = b
            .push(
                FSelect {
                    cond: end,
                    yes: one,
                    no: x,
                },
                1,
            )
            .unwrap();
        let chain = b
            .push(
                FSelect {
                    cond: p,
                    yes: y,
                    no: last,
                },
                1,
            )
            .unwrap();
        let r = b
            .simplify(
                FSelect {
                    cond: guard,
                    yes: chain,
                    no: fallback,
                },
                1,
                &[],
            )
            .unwrap();
        assert_eq!(r == chain, ok);
    }
}

#[test]
fn literal_offsets_only_reassociate_around_existing_wrapping_sums() {
    use Expr::{IAdd, Input, Literal};
    let mut b = Builder::new(32, 64).unwrap();
    let x = b.push(Input(Type::U32, 4), 1).unwrap();
    let y = b.push(Input(Type::U32, 5), 1).unwrap();
    let n = b.push(Literal(Type::U32, u32::MAX), 1).unwrap();
    let shifted = b.push(IAdd(n, x), 1).unwrap();
    let unchanged = b.simplify(IAdd(shifted, y), 1, &[]).unwrap();
    assert_eq!(b.nodes[unchanged], IAdd(shifted, y));
    let pair = b.push(IAdd(y, x), 1).unwrap();
    let result = b.simplify(IAdd(shifted, y), 1, &[]).unwrap();
    assert_eq!(b.nodes[result], IAdd(pair, n));
    for a in [0, 1, i32::MAX as u32, i32::MIN as u32, u32::MAX] {
        for b in [0, 1, 7, 0x8000_0000, u32::MAX] {
            assert_eq!(
                a.wrapping_sub(1).wrapping_add(b),
                b.wrapping_add(a).wrapping_sub(1)
            );
        }
    }
}
