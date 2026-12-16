//! Exercise the encoded clauses, including SSA values kept across local updates.
use super::*;

const VS: &str = "#version 300 es
layout(location=0) in vec3 vertex;
out vec2 point;
void main(){
    vec2 p=vertex.xz;
    point=p;
    p/=4.0;
    gl_Position=vec4(p,0.0,1.0);
}";

fn fs(body: &str) -> String {
    format!(
        "#version 300 es\nprecision highp float;\nin vec2 point;
uniform vec4 limits;
out vec4 color;
void main(){{\n{body}\n}}"
    )
}

fn draw(p: &Program, x: f32, y: f32, limits: [f32; 4]) -> [f32; 4] {
    let (vs, fs) = p.code().split_at(p.fragment_entry());
    let args = &limits[..p.uniform_words()];
    let out = model(
        vs,
        &p.push(Stage::Vertex, [32, 32], args).unwrap(),
        [x, 0., y, 1.],
    );
    let varying = out[1].unwrap();
    assert_eq!(varying[..2], [x, y]);
    assert_eq!(out[0].unwrap()[..2], [16. + 4. * x, 16. + 4. * y]);
    model(
        fs,
        &p.push(Stage::Fragment, [32, 32], args).unwrap(),
        varying,
    )[0]
    .unwrap()
}

#[test]
fn periodic_grid_and_radial_fade_match_independent_double_precision() {
    let p = pair(
        VS,
        &fs("
        vec2 cell=floor(point*0.5);
        float scale=mod(cell.x+cell.y,2.0);
        vec3 rgb=mix(vec3(0.7,0.3,0.6),vec3(0.2,0.6,0.8),scale);
        float d=length(point);
        rgb*=1.0-smoothstep(limits.x,limits.y,d);
        float k=clamp(length(vec3(point,1.0)-limits.yzw)/8.0,0.0,0.75);
        color=vec4(mix(rgb,vec3(1.0),k),1.0);
    "),
    );
    for ix in -24..=24 {
        for iy in -24..=24 {
            let x = f64::from(ix) * 0.25;
            let y = f64::from(iy) * 0.25;
            let actual = draw(&p, x as f32, y as f32, [1., 4., -2., 1.]);
            let odd = ((x * 0.5).floor() + (y * 0.5).floor()).rem_euclid(2.) != 0.;
            let color = if odd {
                [0.2, 0.6, 0.8]
            } else {
                [0.7, 0.3, 0.6]
            };
            let t = ((x.hypot(y) - 1.) / 3.).clamp(0., 1.);
            let fade = 1. - t * t * (3. - 2. * t);
            let k = ((x - 4.).hypot(y + 2.) / 8.).min(0.75);
            for (have, channel) in actual.into_iter().zip(color) {
                let want = channel * fade * (1. - k) + k;
                assert!(
                    (f64::from(have) - want).abs() < 2e-6,
                    "({x},{y}) {have} != {want}"
                );
            }
            assert_eq!(actual[3], 1.);
        }
    }
}

#[test]
fn vector_builtins_and_assignments_keep_earlier_values() {
    let p = pair(
        VS,
        &fs("
        vec2 v=point;
        vec2 old=v;
        v+=limits.xy;
        v-=vec2(2.0);
        v*=limits.z;
        v/=vec2(4.0,2.0);
        vec2 r=max(fract(v),min(v,0.5));
        v=normalize(old);
        color=vec4(r,dot(old,v),sqrt(limits.w)*inversesqrt(limits.w));
    "),
    );
    assert_eq!(
        draw(&p, 3., 4., [-2., -0.75, 1., 4.]),
        [0.75, 0.625, 5., 1.]
    );
    let p = pair(
        VS,
        &fs("
        vec2 s=smoothstep(0.0,1.0,point);
        vec2 t=clamp(point,vec2(0.25),vec2(0.75));
        color=vec4(mix(t,s,vec2(0.0,1.0)),mod(point,vec2(0.5,4.0)));
    "),
    );
    assert_eq!(draw(&p, -1.25, 0.5, [0.; 4]), [0.25, 0.5, 0.25, 0.5]);
}

#[test]
fn zero_length_and_negative_floor_are_not_truncation_or_nan() {
    let p = pair(
        VS,
        &fs("
        float before=length(point);
        float x=point.x;
        x/=/* keep tokens separate */ 2.0;
        x=x/2.0/2.0;
        color=vec4(sqrt(before),floor(x),fract(x),before);
    "),
    );
    assert_eq!(draw(&p, 0., 0., [0.; 4]), [0.; 4]);
    assert_eq!(draw(&p, -4., 0., [0.; 4]), [2., -1., 0.5, 4.]);
}

#[test]
fn scalar_length_avoids_squaring_large_or_small_values() {
    let p = pair(
        VS,
        &fs(
            "color=vec4(length(limits.x),length(limits.y),normalize(limits.z),normalize(limits.w));",
        ),
    );
    let values = [-1.0e30, 1.0e-30, -4., 8.];
    let p_args = p.push(Stage::Fragment, [32, 32], &values).unwrap();
    let result = model(&p.code()[p.fragment_entry()..], &p_args, [0.; 4])[0].unwrap();
    assert_eq!(result, [1.0e30, 1.0e-30, -1., 1.]);
}

#[test]
fn arithmetic_is_bounded_and_diagnostics_retain_source_lines() {
    let src = fs("vec2 v=point;\n/* comment\n */ v*=limits;\ncolor=limits;");
    let err = compile_shader(Stage::Fragment, &src).err().unwrap();
    assert_eq!(
        (err.line, err.reason),
        (9, "local assignment widths differ")
    );
    let src = fs(&format!(
        "vec2 v=point;{}color=vec4(v,0.0,1.0);",
        "v=smoothstep(0.0,1.0,v);".repeat(200)
    ));
    let err = compile_shader(Stage::Fragment, &src).err().unwrap();
    assert_eq!(err.reason, "expression size limit");
    let src = fs(&format!(
        "vec2 v={}point{};color=vec4(v,0.0,1.0);",
        "floor(".repeat(80),
        ")".repeat(80)
    ));
    let err = compile_shader(Stage::Fragment, &src).err().unwrap();
    assert_eq!(err.reason, "expression nesting limit");
    let src = fs("color=vec4(floor(point.x));").replace("color", "floor");
    assert!(compile_shader(Stage::Fragment, &src).is_err());
}

#[test]
fn math_rejects_invalid_widths_and_nonlocal_writes_before_emission() {
    for statement in [
        "float f=mod(point.x,3.0);",
        "float f=mod(point.x,0.0);",
        "float f=mod(point.x,limits.x);",
        "vec2 v=smoothstep(point,0.0,point);",
        "vec2 v=clamp(point,point,1.0);",
        "vec2 v=mix(point,1.0,point);",
        "vec2 v=mix(point,point,limits);",
        "vec2 v=max(1.0,point);",
        "float f=dot(point,limits);",
        "float f=sqrt(point.x,point.y);",
        "float f=floor();",
        "float f=fract(1);",
        "float f=1.0; f+=point;",
        "vec2 v=point; v=1.0;",
        "vec2 v=point; v*=limits;",
        "vec2 v=point; v * /**/ = 1.0;",
        "vec2 v=point; v.x/=2.0;",
        "float floor=1.0; float f=floor(point.x);",
        "limits *= limits;",
        "point /= 2.0;",
        "color *= limits;",
        "for(int k=0;k<2;k++){point*=2.0;}",
    ] {
        let src = fs(&format!("{statement} color=vec4(point,0.0,1.0);"));
        assert!(
            compile_shader(Stage::Fragment, &src).is_err(),
            "{statement}"
        );
    }
}

#[test]
fn shared_scalar_ir_rejects_integer_sources_and_forward_references() {
    use g31_compiler::{Error, Expr::*, Type::*, compile, compile_indexed};
    for op in [
        Reciprocal(0),
        ReciprocalSqrt(0),
        Floor(0),
        RoundEven(0),
        SinTable(0),
        CosTable(0),
        FMin(0, 0),
        FMax(0, 0),
    ] {
        for lower in [compile, compile_indexed] {
            for ty in [U32, I32] {
                assert!(matches!(
                    lower(&[Input(ty, 0), op], 1),
                    Err(Error::TypeMismatch { node: 1 })
                ));
            }
            assert!(matches!(
                lower(&[op], 0),
                Err(Error::InvalidReference {
                    node: 0,
                    reference: 0
                })
            ));
            lower(&[Input(F32, 0), op], 1).unwrap();
        }
    }
}
