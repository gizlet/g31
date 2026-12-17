use super::*;
use g31_compiler::graphics::{compile_sampled_fragment, compile_uv_vertex};

#[path = "samples/compact.rs"]
mod compact;

fn shader(body: &str) -> Result<Program, String> {
    with_options(body, Default::default())
}
fn with_options(body: &str, options: g31_compiler::graphics::SampleAlu) -> Result<Program, String> {
    let vert = "#version 300 es\nin vec2 position;in vec2 coords;out vec2 uv;void main(){uv=coords;gl_Position=vec4(position,0.,1.);}";
    let frag = format!(
        "#version 300 es\nprecision highp float;in vec2 uv;uniform sampler2D texA;uniform sampler2D texB;out vec4 color;{body}"
    );
    let vs = compile_uv_vertex(vert).unwrap();
    let mut fs = compile_sampled_fragment(&frag).map_err(|e| e.to_string())?;
    fs.set_sample_alu(options);
    link(&vs, &fs).map_err(|e| e.to_string())
}
#[test]
fn transformed_samples_run_in_source_order_and_keep_each_sampler_live() {
    let p = shader(
        "uniform vec4 scale; uniform vec4 offsetA; uniform vec4 offsetB;
        void main(){ vec2 u=uv*scale.xy;vec2 v=uv*scale.zw;
            vec4 c=texture(texA,u+offsetA.xy)+texture(texA,u+offsetA.zw)
                   +texture(texB,v+offsetB.xy)+texture(texB,v+offsetB.zw);
            color=vec4(c.rgb*0.25,1.0);}",
    )
    .unwrap();
    assert_eq!(p.uniform_words(), 12);
    assert_eq!(p.sampler(), Some("texA"));
    assert_eq!(p.second_sampler(), Some("texB"));
    assert_eq!(p.sampler_count(), 2);
    assert!(p.uses_uniform(Stage::Fragment, 4));
    assert!(!p.uses_uniform(Stage::Vertex, 4));
    let vals = [0.25, 0.5, 0.75, 1., 0., 1., 2., -1., 0., 0., 1., 0.125];
    let push = p.push(Stage::Fragment, [640, 480], &vals).unwrap();
    for y in 0..16 {
        for x in 0..16 {
            let u = x as f32 / 16.;
            let v = y as f32 / 16.;
            let coords = [
                [u * 0.25, v * 0.5 + 1.],
                [u * 0.25 + 2., v * 0.5 - 1.],
                [u * 0.75, v],
                [u * 0.75 + 1., v + 0.125],
            ];
            let mut n = 0;
            let (out, cov) = clauses::model_samples(
                &p.code()[p.fragment_entry()..],
                &push,
                [[u, v, f32::NAN, f32::NAN]],
                |_, _| {},
                |slot, s, t| {
                    assert_eq!(slot, n / 2);
                    assert_eq!([s, t], coords[n]);
                    n += 1;
                    [s, t, slot as f32, f32::NAN]
                },
            );
            assert_eq!(n, 4);
            assert_eq!(cov, Some(1.));
            assert_eq!(out[0], Some([u * 0.5 + 0.75, v * 0.75 + 0.03125, 0.5, 1.]));
        }
    }
}
#[test]
fn sampler_units_follow_declarations_and_inactive_names_do_not_reserve_slots() {
    for (first, second, expr, slots) in [
        (
            "texA",
            Some("texB"),
            "texture(texB,uv)+texture(texA,uv)",
            vec![1, 0],
        ),
        ("texB", None, "texture(texB,uv)", vec![0]),
        (
            "texA",
            None,
            "texture(texA,uv)-texture(texA,uv.yx)",
            vec![0, 0],
        ),
    ] {
        let p = shader(&format!("void main(){{color={expr};}}")).unwrap();
        assert_eq!((p.sampler(), p.second_sampler()), (Some(first), second));
        let mut seen = Vec::new();
        let push = p.push(Stage::Fragment, [64; 2], &[]).unwrap();
        let _ = clauses::model_samples(
            &p.code()[p.fragment_entry()..],
            &push,
            [[0.5, 0.75, 0., 1.]],
            |_, _| {},
            |slot, _, _| {
                seen.push(slot);
                [1.; 4]
            },
        );
        assert_eq!(seen, slots);
    }
}
#[test]
fn dependent_and_oversized_sample_programs_are_rejected() {
    for body in [
        "uniform sampler2D third;void main(){color=texture(third,uv);}",
        "void main(){vec4 prior=texture(texA,uv);color=texture(texB,prior.xy);}",
        "void main(){color=texture(texB,texture(texA,uv).xy);}",
        "void main(){color=texture(texA,uv)+texture(texA,uv)+texture(texA,uv)+texture(texB,uv)+texture(texB,uv);}",
        "void main(){color=texture(texA,uv.x);}",
        "void main(){color=texture(texA,vec3(uv,0.));}",
        "void main(){color=texture(undeclared,uv);}",
    ] {
        assert!(shader(body).is_err(), "{body}");
    }
}

#[test]
fn expanded_polygon_never_claims_one_descriptor_for_two_bound_samplers() {
    let p = shader("void main(){color=texture(texB,uv)+texture(texA,uv);}").unwrap();
    assert_eq!(p.sampler_count(), 2);
    assert!(p.polygon().is_none());
    let p = shader("void main(){color=texture(texB,uv)+texture(texB,uv.yx);}").unwrap();
    let raster = p.polygon().unwrap().raster();
    assert_eq!(raster.sampler(), Some("texB"));
    assert_eq!(raster.sampler_count(), 1);
    assert_eq!(
        &p.code()[p.fragment_entry()..],
        &raster.code()[raster.fragment_entry()..]
    );
}

#[test]
fn first_result_survives_swizzles_mutable_uv_and_cross_phase_uses() {
    let p = shader(
        "uniform vec2 stepUV;
        void main(){
            vec2 coord=uv.yx;
            vec4 value=texture(texB,coord);
            vec4 saved=value;
            coord+=stepUV;
            value=texture(texA,coord.yx);
            vec4 later=texture(texB,coord*2.0);
            coord-=stepUV;
            vec4 last=texture(texA,coord);
            color=vec4(last.y+saved.x,value.x*later.y,saved.x,value.x+last.x);
        }",
    )
    .unwrap();
    let push = p.push(Stage::Fragment, [64; 2], &[0.25, -0.5]).unwrap();
    let mut n = 0;
    let (out, cov) = clauses::model_samples(
        &p.code()[p.fragment_entry()..],
        &push,
        [[0.75, 0.125, f32::NAN, f32::NAN]],
        |_, _| {},
        |slot, s, t| {
            let expected = [
                (1, 0.125, 0.75),
                (0, 0.25, 0.375),
                (1, 0.75, 0.5),
                (0, 0.125, 0.75),
            ];
            assert_eq!((slot, s, t), expected[n]);
            n += 1;
            [s + n as f32, t - n as f32, f32::NAN, f32::NAN]
        },
    );
    assert_eq!(n, 4);
    assert_eq!(out[0], Some([-2.125, -5.625, 1.125, 6.375]));
    assert_eq!(cov, Some(6.375));
}

#[test]
fn dead_first_lookup_cannot_redirect_the_second_result_or_its_coordinates() {
    let p = shader(
        "uniform vec2 dead; uniform vec2 live;
        void main(){
            vec4 a=texture(texA,uv+dead);
            a=texture(texB,uv.yx+live);
            color=a.wzyx;
        }",
    )
    .unwrap();
    assert_eq!((p.sampler(), p.second_sampler()), (Some("texB"), None));
    assert_eq!(p.uniform_words(), 2);
    assert_eq!(p.uniforms()[0].name, "live");
    let push = p.push(Stage::Fragment, [16; 2], &[0.125, -0.25]).unwrap();
    let mut calls = 0;
    let (out, _) = clauses::model_samples(
        &p.code()[p.fragment_entry()..],
        &push,
        [[0.5, 0.75, 0., 0.]],
        |_, _| {},
        |slot, x, y| {
            calls += 1;
            assert_eq!((slot, x, y), (0, 0.875, 0.25));
            [x, y, 0.25, 1.]
        },
    );
    assert_eq!(calls, 1);
    assert_eq!(out[0], Some([1., 0.25, 0.25, 0.875]));
}

fn normalized_messages(p: &Program) -> Vec<u32> {
    p.code()[p.fragment_entry()..]
        .as_chunks::<16>()
        .0
        .iter()
        .filter_map(|&words| {
            let q = u128::from_le_bytes(words);
            match (q >> 118) & 31 {
                1 | 3 => Some((((q >> 66) & 0x1ffff) | ((q & 7) << 17)) as u32),
                _ => None,
            }
        })
        .collect()
}

#[test]
fn coordinate_aliases_keep_original_uv_and_shared_uniform_lanes() {
    let p = shader(
        "uniform vec2 factor;
        void main(){
            vec4 a=texture(texA,uv.yx);
            float k=factor.x;
            vec2 q=vec2(uv.x*k+k,uv.y*factor.y);
            vec4 b=texture(texB,q);
            vec4 c=texture(texB,vec2(uv.y,k*k));
            vec4 d=texture(texA,uv);
            color=vec4(a.x+b.y,c.x,d.y,a.y);
        }",
    )
    .unwrap();
    assert_eq!(
        normalized_messages(&p),
        [0x50304, 0x58008, 0x58448, 0x58448, 0x58008]
    );
    let push = p.push(Stage::Fragment, [640, 480], &[-1.25, 0.75]).unwrap();
    let mut calls = Vec::new();
    let out = clauses::model_samples(
        &p.code()[p.fragment_entry()..],
        &push,
        [[0.25, 0.625, f32::NAN, f32::NAN]],
        |_, _| {},
        |slot, x, y| {
            calls.push((slot, x, y));
            [x, y, 0., 1.]
        },
    );
    assert_eq!(
        calls,
        [
            (0, 0.625, 0.25),
            (1, -1.5625, 0.46875),
            (1, 0.625, 1.5625),
            (0, 0.25, 0.625)
        ]
    );
    assert_eq!(out.0[0], Some([1.09375, 0.625, 0.625, 0.25]));
}

#[test]
fn a_full_carry_bank_reloads_instead_of_losing_the_last_two_components() {
    // Phase two keeps four prior components while reserving four running
    // sums. The live set fills all eight slots before the third sample.
    let p = shader(
        "void main(){
        vec4 a=texture(texA,uv);
        vec4 b=texture(texB,uv.yx);
        vec4 c=texture(texA,uv*2.0);
        color=a+b+c;
    }",
    )
    .unwrap();
    assert_eq!(
        normalized_messages(&p),
        [0x50304, 0x58008, 0x50304, 0x58448, 0x50304, 0x58008]
    );
    let push = p.push(Stage::Fragment, [32, 32], &[]).unwrap();
    let mut calls = Vec::new();
    let out = clauses::model_samples(
        &p.code()[p.fragment_entry()..],
        &push,
        [[0.25, 0.625, f32::NAN, f32::NAN]],
        |_, _| {},
        |slot, x, y| {
            calls.push((slot, x, y));
            [x, y, calls.len() as f32, slot as f32]
        },
    );
    assert_eq!(calls, [(0, 0.25, 0.625), (1, 0.625, 0.25), (0, 0.5, 1.25)]);
    assert_eq!(out.0[0], Some([1.375, 2.125, 6., 1.]));
}
