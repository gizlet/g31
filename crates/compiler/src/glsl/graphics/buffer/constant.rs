//! Evaluate the unoptimized and optimized shader DAGs at full integer precision.
use super::*;
use crate::graphics::{Shader, Stage, compile_general_shader};

fn check(
    shader: &Shader<'_>,
    d: u32,
    signed: bool,
    inputs: &[u32],
    expected: impl Fn(u32) -> [u32; 2],
) {
    let outputs = &shader.outputs.entries[0].value.as_ref().unwrap().idx;
    // The final FP32 color conversion could hide differences in low bits.
    let roots = [outputs[0], outputs[1]].map(|id| match shader.nodes[id] {
        Expr::IntegerToFloat { input, signed: s } if s == signed => input,
        other => panic!("unexpected output {other:?}"),
    });
    let mut values = vec![0u32; shader.nodes.len()];
    for &a in inputs {
        for (i, &expr) in shader.nodes.iter().enumerate() {
            let float = |j: usize| f32::from_bits(values[j]);
            values[i] = match expr {
                Expr::Literal(_, bits) => bits,
                Expr::Input(..) => a,
                Expr::ToSigned(x) | Expr::ToUnsigned(x) => values[x],
                Expr::Bitwise(g31_bifrost::isa::Bitwise::AShr, x, y) => {
                    ((values[x] as i32) >> values[y]) as u32
                }
                Expr::IAdd(x, y) => values[x].wrapping_add(values[y]),
                Expr::ISub(x, y) => values[x].wrapping_sub(values[y]),
                Expr::IMul(x, y) => values[x].wrapping_mul(values[y]),
                Expr::FCompare(g31_bifrost::isa::FloatCmp::SGt, x, y) => {
                    if (values[x] as i32) > (values[y] as i32) {
                        1f32.to_bits()
                    } else {
                        0
                    }
                }
                Expr::FSelect { cond, yes, no } => values[if float(cond) > 0. { yes } else { no }],
                Expr::FMul(x, y) => (float(x) * float(y)).to_bits(),
                Expr::IntegerToFloat { input, signed } => {
                    if signed {
                        (values[input] as i32 as f32).to_bits()
                    } else {
                        (values[input] as f32).to_bits()
                    }
                }
                Expr::FloatToInt { input, signed } => {
                    if signed {
                        float(input) as i32 as u32
                    } else {
                        float(input) as u32
                    }
                }
                other => panic!("unexpected operation {other:?} for divisor {d}"),
            };
        }
        assert_eq!(
            roots.map(|r| values[r]),
            expected(a),
            "a={a} d={d} signed={signed}"
        );
    }
}

#[test]
fn literal_division_and_remainder_cover_conversion_and_multiple_boundaries() {
    let mut inputs = vec![0, 1, 2, i32::MAX as u32, i32::MIN as u32, u32::MAX];
    for bit in 1..32 {
        let b = 1u32 << bit;
        for offset in [0, 1, 2, 63, 64, 127, 128, 129, 255, 256, 257] {
            inputs.extend([b.wrapping_sub(offset), b.wrapping_add(offset)]);
        }
    }
    let mut state = 1u32;
    for _ in 0..1024 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        inputs.push(state);
    }
    let base = inputs.len();
    for magnitude in [
        3u32, 5, 6, 7, 9, 15, 31, 40, 81, 255, 511, 1000, 4095, 65537, 999983, 2_097_151,
    ] {
        assert!(exact_const_rcp_f32(magnitude, u64::from(magnitude) + 4096).is_some());
        inputs.truncate(base);
        for limit in [u32::MAX, i32::MAX as u32, 1 << 24, 1 << 16, magnitude] {
            let multiple = limit / magnitude * magnitude;
            for x in [multiple.wrapping_sub(1), multiple, multiple.wrapping_add(1)] {
                inputs.extend([x, x.wrapping_neg()]);
            }
        }
        for (ty, d, literal) in [
            ("int", magnitude, magnitude.to_string()),
            ("int", magnitude.wrapping_neg(), format!("(-{magnitude})")),
            ("uint", magnitude, format!("{magnitude}u")),
        ] {
            for precision in ["highp", "mediump", "lowp"] {
                let src = format!("#version 300 es\nprecision {precision} float; precision {precision} int;
                    uniform {ty} x; out vec4 color;
                    void main() {{ color=vec4(float(x / {literal}),float(x % {literal}),0.0,1.0); }}");
                let shader = compile_general_shader(Stage::Fragment, &src).unwrap();
                let optimized = super::super::opt::optimize(&shader).unwrap();
                let expected = |a: u32| {
                    if ty == "int" {
                        let (x, y) = (a as i32, d as i32);
                        [(x / y) as u32, (x % y) as u32]
                    } else {
                        [a / d, a % d]
                    }
                };
                check(&shader, d, ty == "int", &inputs, expected);
                check(&optimized, d, ty == "int", &inputs, expected);
            }
        }
    }
}

#[test]
fn shifted_remainders_require_a_bounded_base_and_keep_truncation_sign() {
    use g31_bifrost::isa::FloatCmp;
    let inputs: Vec<_> = (-2048i32..=2048)
        .chain([i32::MIN, i32::MIN + 1, i32::MAX - 1, i32::MAX])
        .map(|v| v as u32)
        .collect();
    for precision in ["lowp", "mediump", "highp"] {
        for (d, k) in [
            (3i32, 1),
            (7, 6),
            (15, 3),
            (31, 17),
            (255, 127),
            (65537, 65536),
        ] {
            for (base, pushed, in_range) in [
                ("x/9 + x/19", format!("({k} + x/9) + x/19"), true),
                ("x >> 3", format!("a + {k}"), true),
                ("x", format!("x + {k}"), false),
            ] {
                let src = format!("#version 300 es\nprecision {precision} int; precision {precision} float; uniform int x; out vec4 c;
                    void main() {{ int a = {base}; c=vec4(float(a % {d}), float(({pushed}) % {d}),0.,1.); }}");
                let shader = compile_general_shader(Stage::Fragment, &src).unwrap();
                let opt = super::super::opt::optimize(&shader).unwrap();
                assert_eq!(
                    opt.nodes
                        .iter()
                        .filter(|e| matches!(e, Expr::FCompare(FloatCmp::SGt, ..)))
                        .count(),
                    if in_range { 2 } else { 0 },
                    "d={d}, k={k} base={base}"
                );
                let expected = |bits: u32| {
                    let x = bits as i32;
                    let b = match base {
                        "x >> 3" => x >> 3,
                        "x" => x,
                        _ => x / 9 + x / 19,
                    };
                    [(b % d) as u32, (b.wrapping_add(k) % d) as u32]
                };
                check(&shader, d as u32, true, &inputs, expected);
                check(&opt, d as u32, true, &inputs, expected);
            }
        }
    }
}

#[test]
fn do_not_rebuild_a_remainder_with_a_live_quotient_or_out_of_range_offset() {
    use g31_bifrost::isa::FloatCmp;
    for expr in [
        "(a + 2) % 7 + (a + 2) / 7",
        "(a + 7) % 7",
        "(a + 12) % 7",
        "(a + 2) % 9",
    ] {
        let src = format!("#version 300 es\nprecision highp int; precision highp float; uniform int x; out vec4 c;
            void main() {{ int a = x >> 3; c = vec4(float(a % 7), float({expr}), 0., 1.); }}");
        let shader = compile_general_shader(Stage::Fragment, &src).unwrap();
        let opt = super::super::opt::optimize(&shader).unwrap();
        assert!(
            !opt.nodes
                .iter()
                .any(|e| matches!(e, Expr::FCompare(FloatCmp::SGt, ..))),
            "{expr}"
        );
    }
}
