//! Execute encoded arithmetic using an independent instruction decoder.
use super::*;
const VS: &str = "#version 300 es
layout(location=0) in vec2 p;
out vec2 field;
void main(){field=p;gl_Position=vec4(p,0.0,1.0);}";

fn fragment(body: &str) -> String {
    format!(
        "#version 300 es\nprecision highp float;\nin vec2 field;\nuniform vec4 params;\nout vec4 result;\nvoid main(){{\n{body}\n}}"
    )
}

#[path = "loops/schedule.rs"]
mod schedule;

fn run(p: &Program, xy: [f32; 2], params: [f32; 4]) -> [f32; 4] {
    let push = p
        .push(Stage::Fragment, [8, 8], &params[..p.uniform_words()])
        .unwrap();
    model(
        &p.code()[p.fragment_entry()..],
        &push,
        [xy[0], xy[1], 0., 1.],
    )[0]
    .unwrap()
}

#[test]
fn periodic_tables_cover_all_indices_range_reduction_and_ties() {
    let p = pair(VS, &fragment("result=vec4(sin(field),cos(field));"));
    for phase in -256..=256 {
        for d in [-0.50001, -0.5, 0., 0.49999, 0.5] {
            let x = (phase as f64 + d) * std::f64::consts::PI / 32.;
            let y = x + 1_000_000.;
            let inputs = [x as f32, y as f32];
            let [a, b] = inputs.map(f64::from);
            let result = run(&p, inputs, [0.; 4]);
            for (have, want) in result.into_iter().zip([a.sin(), b.sin(), a.cos(), b.cos()]) {
                assert!(
                    (f64::from(have) - want).abs() < 1.0e-6,
                    "{inputs:?} {have} vs {want}"
                );
            }
        }
    }
    for x in [f32::MAX, 1.0e25, 1.0e-20, 0.] {
        let result = run(&p, [-x, x], [0.; 4]);
        assert!(result.iter().all(|v| v.abs() <= 1.000001));
    }
}

#[test]
fn bounded_loop_preserves_every_dynamic_accumulator_and_output_alias() {
    let body = "
        vec2 grad=vec2(0.0);
        float value=0.0;
        float a=0.8;
        for(int i=3;i<27;i++){
            float f=float(i);
            vec2 axis=vec2(cos(f),sin(f));
            float angle=dot(axis,field)*f+params.x;
            grad+=axis*(a*f*cos(angle));
            value+=a*sin(angle);
            a*=params.y;
        }
        vec3 n=normalize(vec3(grad,1.0));
        result=vec4(n.xy,pow(n.z,12.0),value);";
    for text in [body.to_owned(), body.replace("i++", "++i")] {
        let source = fragment(&text);
        let p = pair(VS, &source);
        let mut fs = compile_shader(Stage::Fragment, &source).unwrap();
        fs.enable_dual_alu();
        let dual = link(&compile_shader(Stage::Vertex, VS).unwrap(), &fs).unwrap();
        assert!(dual.code().len() < p.code().len());
        assert_eq!(p.fragment_entry(), dual.fragment_entry());
        assert_eq!(p.uniforms(), dual.uniforms());
        let mut vs = compile_shader(Stage::Vertex, VS).unwrap();
        let mut variant = |dual_alu, fau_pairs, const_fold| {
            let opt = g31_compiler::graphics::FragmentAlu {
                dual_alu,
                fau_pairs,
                const_fold,
                ..Default::default()
            };
            vs.set_fragment_alu(opt); // Ignored for vertex shaders.
            fs.set_fragment_alu(opt);
            let variant = link(&vs, &fs).unwrap();
            let split = p.fragment_entry();
            assert_eq!(
                &variant.code()[..variant.fragment_entry()],
                &p.code()[..split]
            );
            assert_eq!(variant.uniforms(), p.uniforms());
            variant
        };
        let pairs = variant(false, true, false);
        let both = variant(true, true, false);
        let folded = [
            variant(false, false, true),
            variant(true, false, true),
            variant(false, true, true),
            variant(true, true, true),
        ];
        // This is the test decoder's lookup model. The hardware path
        // obtains all 128 bit patterns from the render node itself.
        let table = std::array::from_fn(|i| {
            let angle = i as f64 * std::f64::consts::PI / 32.;
            [angle.sin() as f32, angle.cos() as f32].map(f32::to_bits)
        });
        fs.set_trig_table(Some(std::sync::Arc::new(table)));
        let measured = link(&vs, &fs).unwrap();
        let mut options = g31_compiler::graphics::FragmentAlu {
            dual_alu: true,
            const_fold: true,
            fau_pairs: true,
            uniform_alu: true,
            ..Default::default()
        };
        fs.set_fragment_alu(options);
        let forwarded = link(&vs, &fs).unwrap();
        options.trig_share = true;
        fs.set_fragment_alu(options);
        let shared = link(&vs, &fs).unwrap();
        options.reuse_literals = true;
        fs.set_fragment_alu(options);
        let compact = link(&vs, &fs).unwrap();
        assert!(compact.reused_literals() > 0);
        assert_eq!(
            compact.code().len() + 16 * compact.reused_literals(),
            shared.code().len()
        );
        assert_eq!(compact.fragment_tuples(), shared.fragment_tuples());
        assert_eq!(compact.fragment_entry(), shared.fragment_entry());
        assert_eq!(compact.fragment_push_pairs(), shared.fragment_push_pairs());
        assert_eq!(compact.uniforms(), shared.uniforms());
        assert_eq!(
            &compact.code()[..compact.fragment_entry()],
            &shared.code()[..shared.fragment_entry()]
        );
        assert!(shared.fragment_tuples() < forwarded.fragment_tuples());
        assert_eq!(shared.fragment_entry(), forwarded.fragment_entry());
        assert_eq!(shared.uniforms(), forwarded.uniforms());
        assert!(forwarded.fragment_tuples() < measured.fragment_tuples());
        assert!(forwarded.code().len() < measured.code().len());
        assert_eq!(forwarded.uniforms(), measured.uniforms());
        assert_eq!(forwarded.fragment_entry(), measured.fragment_entry());
        let baseline = &folded[3];
        assert!(measured.fragment_tuples() < baseline.fragment_tuples());
        assert!(measured.code().len() < baseline.code().len());
        assert_eq!(measured.uniforms(), baseline.uniforms());
        assert_eq!(measured.fragment_entry(), baseline.fragment_entry());
        let params = [1.25, 0.875, 12., -0.];
        assert_eq!(
            shared.push(Stage::Fragment, [8, 8], &params).unwrap(),
            forwarded.push(Stage::Fragment, [8, 8], &params).unwrap()
        );
        assert_eq!(
            measured.push(Stage::Fragment, [8, 8], &params).unwrap(),
            baseline.push(Stage::Fragment, [8, 8], &params).unwrap()
        );
        fs.set_trig_table(None);
        assert_eq!(
            forwarded.push(Stage::Fragment, [8, 8], &params).unwrap(),
            baseline.push(Stage::Fragment, [8, 8], &params).unwrap()
        );
        assert_eq!(link(&vs, &fs).unwrap().code(), baseline.code());
        assert!(pairs.code().len() < p.code().len());
        assert!(both.code().len() < dual.code().len());
        let code = &pairs.code()[pairs.fragment_entry()..];
        let words = code.as_chunks::<16>().0;
        let count = |op| {
            words
                .iter()
                .filter(|&&t| {
                    let q = u128::from_le_bytes(t);
                    let add = (((q >> 66) & 0x1ffff) | ((q & 7) << 17)) as u32;
                    add & !7 == op
                })
                .count()
        };
        // Each iteration still converts its induction variable. The sine
        // and cosine of each of two arguments share phase and table reads.
        assert_eq!(count(0x3cbc0), 24);
        // Check direct FAU reads in actual arithmetic, excluding MOV.i32.
        // At least one dynamic parameter and one constant must be encoded.
        let mut direct = [false; 2];
        let params = [0.125, 0.875, -0., -1.];
        let push = pairs.push(Stage::Fragment, [8, 8], &params).unwrap();
        assert_eq!(push, both.push(Stage::Fragment, [8, 8], &params).unwrap());
        assert_eq!(
            push.len(),
            p.push(Stage::Fragment, [8, 8], &params).unwrap().len()
        );
        assert_eq!(push[..4], params.map(f32::to_bits));
        for (old, new) in [&p, &dual, &pairs, &both].into_iter().zip(&folded) {
            assert!(new.code().len() < old.code().len());
            let words = new.push(Stage::Fragment, [8, 8], &params).unwrap();
            assert!(words.len() <= 64);
            assert_eq!(words[..4], params.map(f32::to_bits));
            let mut tables = [0; 2];
            for &word in new.code()[new.fragment_entry()..].as_chunks::<16>().0 {
                let raw = u128::from_le_bytes(word);
                let add = ((raw >> 66) & 0x1ffff) | ((raw & 7) << 17);
                assert_ne!(add & !7, 0x3cbc0);
                if add & !15 == 0x67a80 {
                    tables[((add >> 3) & 1) as usize] += 1;
                }
            }
            assert_eq!(tables, [48; 2]);
        }
        let mut paired = 0;
        for &bytes in words {
            let bits = u128::from_le_bytes(bytes);
            let op = ((bits >> 43) & 0x7f_ffff) as u32;
            let pair = ((bits >> 8) & 0xff) as usize;
            if op == 0x160 {
                assert!(pair >= 0x82);
                let offset = (pair - 0x80) * 2;
                let constants = [push[offset], push[offset + 1]].map(f32::from_bits);
                assert!([[1. / 6., -1.], [-1. / 6., 1.], [1. / 24., -0.5]].contains(&constants));
                paired += 1;
            }
            if pair >= 0x80 && (op < 512 || matches!(op & !63, 0x2c0000 | 0x2c0100 | 0x0400c0)) {
                assert!((0..3).any(|i| matches!((op >> (3 * i)) & 7, 4 | 5)));
                direct[usize::from(pair >= 0x82)] = true;
            }
        }
        assert_eq!(direct, [true, true]);
        // Two distinct phases per iteration, three paired FMAs per phase.
        assert_eq!(paired, 2 * 3 * 24);
        for op in [0x67a80, 0x67a88] {
            assert_eq!(count(op), 48);
        }
        for i in -15..=15 {
            let xy = [i as f32 / 16., (i * i) as f32 / 128.];
            let params = [i as f32 * 0.25, 0.875, 0., 0.];
            let mut grad = [0., 0.];
            let mut value = 0.;
            for k in 3..27 {
                let f = f64::from(k);
                let axis = [f.cos(), f.sin()];
                let phase = (axis[0] * f64::from(xy[0]) + axis[1] * f64::from(xy[1])) * f
                    + f64::from(params[0]);
                let a = 0.8 * 0.875f64.powi(k - 3);
                value += a * phase.sin();
                for j in 0..2 {
                    grad[j] += axis[j] * a * f * phase.cos();
                }
            }
            let z = 1. / grad[0].hypot(grad[1]).hypot(1.);
            let result = run(&p, xy, params);
            assert_eq!(
                compact.push(Stage::Fragment, [8, 8], &params).unwrap()[..4],
                params.map(f32::to_bits)
            );
            for variant in [
                &dual, &pairs, &both, &measured, &forwarded, &shared, &compact,
            ]
            .into_iter()
            .chain(&folded)
            {
                assert_eq!(
                    run(variant, xy, params).map(f32::to_bits),
                    result.map(f32::to_bits)
                );
            }
            for (have, want) in
                result
                    .into_iter()
                    .zip([grad[0] * z, grad[1] * z, z.powi(12), value])
            {
                assert!(
                    (f64::from(have) - want).abs() < 0.0001,
                    "{xy:?} {have} vs {want}"
                );
            }
        }
    }
    let swapped = body.replace("vec4(n.xy,pow(n.z,12.0),value)", "vec4(n.yx,n.xy)");
    let p = pair(VS, &fragment(&swapped));
    let [a, b, c, d] = run(&p, [0.75, -0.25], [0.125, 0.875, 0., 0.]);
    assert!(a.is_finite() && b.is_finite() && a != b);
    assert_eq!([a, b], [d, c]);
}

#[test]
fn integer_exponents_and_loop_scopes_retain_prior_values() {
    let p = pair(
        VS,
        &fragment(
            "
        float f=field.x;
        for(int j=2;j<5;++j){float temp=f; f=2.0*temp+float(j);}
        for(int j=0;j<2;j++){float temp=field.y; f-=temp;}
        result=vec4(f,pow(params.xyz,vec3(0.0,3.0,64.0)));",
        ),
    );
    assert_eq!(
        run(&p, [1., 2.], [0.5, 0.5, 0.5, 0.]),
        [22., 1., 0.125, 2.0f32.powi(-64)]
    );
}

#[test]
fn expansion_cannot_bypass_push_or_node_budgets() {
    let vs = compile_shader(Stage::Vertex, VS).unwrap();
    let src = fragment(
        "float f=params.z;
        for(int i=0;i<64;i++){f+=params.x*float(i);}
        result=vec4(f);",
    );
    let fs = compile_shader(Stage::Fragment, &src).unwrap();
    let err = link(&vs, &fs).err().unwrap();
    assert_eq!(err.reason, "push constant limit");
    let src = fragment(
        "float f=params.x;
        for(int i=0;i<64;i++){f+=cos(f)+sin(f)+sin(params.y);}
        result=vec4(f);",
    );
    let err = compile_shader(Stage::Fragment, &src).err().unwrap();
    assert_eq!(err.reason, "expression size limit");
}

#[test]
fn malformed_or_unbounded_loops_and_unsupported_exponents_are_not_lowered() {
    let valid = "for(int i=0;i<3;i++){float d=float(i); f+=d;}";
    for (from, to) in [
        ("i<3", "i<0"),
        ("i<3", "i<65"),
        ("i<3", "i<2147483648"),
        ("i<3", "i<=3"),
        ("i<3", "j<3"),
        ("i<3", "i<params.x"),
        ("i=0", "i=-1"),
        ("i=0", "i=03"),
        ("int i", "float i"),
        ("int i", "int f"),
        ("i++", "i--"),
        ("i++", "j++"),
        ("i++", "i+ +"),
        ("i++", "++i++"),
        ("f+=d;", "i+=d;"),
        ("f+=d;", "f+=i;"),
        ("f+=d;", "params.x=d;"),
        ("f+=d;", "result=vec4(d);"),
        ("f+=d;", "break;"),
        ("f+=d;", "continue;"),
        ("f+=d;", "for(int j=0;j<2;j++){f+=d;}"),
        ("f+=d;", "float i=2.0;"),
        ("f+=d;", "float f=d;"),
        ("f+=d;}", "f+=d;} f+=d;"),
        ("f+=d;}", "f+=d;} f+=float(i);"),
    ] {
        let stmt = valid.replace(from, to);
        let src = fragment(&format!("float f=0.0; {stmt} result=vec4(f);"));
        assert!(compile_shader(Stage::Fragment, &src).is_err(), "{stmt}");
    }
    for exponent in ["params.x", "-1.0", "3.5", "65.0", "vec2(1.0)"] {
        let src = fragment(&format!("result=vec4(pow(field.x,{exponent}));"));
        assert!(compile_shader(Stage::Fragment, &src).is_err(), "{exponent}");
    }
    let a = "for(int j=0;j<33;++j){f+=field.x;}";
    let src = fragment(&format!("float f=0.0; {a}{a} result=vec4(f);"));
    let err = compile_shader(Stage::Fragment, &src).err().unwrap();
    assert_eq!(err.reason, "loop iteration limit");
}

#[test]
fn flipped_product_keeps_the_addend_and_the_sign_of_a_zero_result() {
    use g31_bifrost::isa::{GraphicsOp::*, PREFETCH_PADDING};
    let ops = [
        Interpolate,
        NegativeProduct {
            dst: 0,
            inputs: [8, 9, 10],
        },
        Move { dst: 1, src: 8 },
        Move { dst: 2, src: 9 },
        Move { dst: 3, src: 11 },
        AlphaTest,
        Blend,
    ];
    let mut code = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        code.extend(op.encode(ops.get(i + 1).copied()).unwrap());
    }
    code.resize(code.len() + PREFETCH_PADDING, 0);
    for x in [0f32, -0., 1., -1., 1. + f32::EPSILON] {
        for y in [0f32, -0., 1., -1., 1. - f32::EPSILON] {
            for z in [0f32, -0., 1., -1.] {
                let out = model(&code, &[], [x, y, z, 1.])[0].unwrap();
                assert_eq!(out[0].to_bits(), (-x).mul_add(y, z).to_bits());
            }
        }
    }
}

#[test]
fn correction_sharing_preserves_signed_zero_boundaries_both_orders_and_push_updates() {
    let vs = compile_shader(Stage::Vertex, VS).unwrap();
    let table = std::sync::Arc::new(std::array::from_fn(|i| {
        let x = (i as f64) * std::f64::consts::PI / 32.;
        [x.sin() as f32, x.cos() as f32].map(f32::to_bits)
    }));
    for (a, b) in [("sin", "cos"), ("cos", "sin"), ("sin", "sin")] {
        let body = format!(
            "float total=0.0;
            for(int i=1;i<15;i++){{
                float x=field.x*cos(float(i))+params.x;
                total+={a}(x)*params.y+{b}(x);
            }}
            result=vec4(total,{a}(field.y),{b}(field.y),1.0);"
        );
        let source = fragment(&body);
        let mut fs = compile_shader(Stage::Fragment, &source).unwrap();
        let mut opt = g31_compiler::graphics::FragmentAlu {
            const_fold: true,
            dual_alu: true,
            fau_pairs: true,
            ..Default::default()
        };
        fs.set_trig_table(Some(table.clone()));
        fs.set_fragment_alu(opt);
        let old = link(&vs, &fs).unwrap();
        opt.trig_share = true;
        fs.set_fragment_alu(opt);
        let new = link(&vs, &fs).unwrap();
        if a == b {
            assert_eq!(new.code(), old.code());
        } else {
            assert!(new.fragment_tuples() < old.fragment_tuples());
        }
        for phase in [-65536., -1., -0., 0., 1., 65536.] {
            for k in -64..=64 {
                let x = (k as f32 + 0.5) * std::f32::consts::PI / 32.;
                let y = if k == 0 { phase } else { -x };
                let params = [phase, x, 1., 1.];
                assert_eq!(
                    run(&new, [x, y], params).map(f32::to_bits),
                    run(&old, [x, y], params).map(f32::to_bits)
                );
            }
        }
    }
}

#[test]
fn embedded_product_rounds_once_before_add_and_preserves_the_sign_of_zero() {
    use g31_bifrost::isa::{Alu, GraphicsOp::*, PREFETCH_PADDING};
    let run = |x: f32, y: f32, z: f32, rev: bool| {
        let mul = ArithmeticLiteral {
            dst: 10,
            op: if rev {
                Alu::FMul(7, 8)
            } else {
                Alu::FMul(8, 7)
            },
            src: 7,
            bits: y.to_bits(),
        };
        let add = Arithmetic {
            dst: 0,
            op: if rev {
                Alu::FAdd(9, 10)
            } else {
                Alu::FAdd(10, 9)
            },
        };
        let ops = [
            Interpolate,
            mul.forward_literal_to(add).unwrap(),
            Move { dst: 1, src: 8 },
            Move { dst: 2, src: 9 },
            Push { dst: 3, word: 0 },
            AlphaTest,
            Blend,
        ];
        let mut code = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            let next = ops.get(i + 1).copied();
            if op.is_extended() {
                code.extend(op.encode_extended(next).unwrap());
            } else {
                code.extend(op.encode(next).unwrap());
            }
        }
        code.resize(code.len() + PREFETCH_PADDING, 0);
        model(&code, &[1f32.to_bits()], [x, z, 0., 0.])[0].unwrap()[0].to_bits()
    };
    let (x, y) = (1. + f32::EPSILON, 1. - f32::EPSILON);
    assert_ne!(x.mul_add(y, -1.), x * y - 1.);
    for reverse in [false, true] {
        assert_eq!(run(x, y, -1., reverse), 0);
        assert_eq!(run(-1., 0., -0., reverse), 0x8000_0000);
        assert_eq!(run(-1., 0., 0., reverse), 0);
    }
}

#[test]
fn forwarded_product_is_rounded_before_the_add() {
    use g31_bifrost::isa::{Alu, GraphicsOp::*, PREFETCH_PADDING};
    let input = Arithmetic {
        dst: 10,
        op: Alu::FMul(8, 9),
    };
    let output = ArithmeticPush {
        dst: 0,
        op: Alu::FAdd(10, 5),
        src: 5,
        word: 0,
    };
    let pair = input.forward_to(output).unwrap();
    let ops = [
        Interpolate,
        pair,
        Push { dst: 1, word: 1 },
        Push { dst: 2, word: 1 },
        Push { dst: 3, word: 2 },
        AlphaTest,
        Blend,
    ];
    let mut code = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        code.extend_from_slice(&op.encode(ops.get(i + 1).copied()).unwrap());
    }
    code.resize(code.len() + PREFETCH_PADDING, 0);
    let x = 1. + f32::EPSILON;
    let y = 1. - f32::EPSILON;
    let expected = x * y - 1.;
    assert_ne!(x.mul_add(y, -1.), expected);
    let value = model(&code, &[-1f32, 0., 1.].map(f32::to_bits), [x, y, 0., 0.])[0].unwrap();
    assert_eq!(
        value.map(f32::to_bits),
        [expected, 0., 0., 1.].map(f32::to_bits)
    );
}
