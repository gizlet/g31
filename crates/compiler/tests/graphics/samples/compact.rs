use super::*;
use g31_compiler::graphics::SampleAlu;

fn evaluate(p: &Program, values: &[f32], uv: [f32; 4]) -> (Vec<(usize, u32, u32)>, [u32; 4], u32) {
    let push = p.push(Stage::Fragment, [320, 240], values).unwrap();
    let mut calls = Vec::new();
    let (out, cov) = clauses::model_samples(
        &p.code()[p.fragment_entry()..],
        &push,
        [uv],
        |_, _| {},
        |slot, x, y| {
            calls.push((slot, x.to_bits(), y.to_bits()));
            [x, y, x * y, calls.len() as f32 * 0.125]
        },
    );
    (
        calls,
        out[0].unwrap().map(f32::to_bits),
        cov.unwrap().to_bits(),
    )
}

#[test]
fn fp32_products_and_direct_exports_are_independent() {
    let body = "uniform vec4 scale; uniform vec4 a; uniform vec4 b;
    void main(){
        vec2 f=uv*scale.xy; vec2 g=uv*scale.zw;
        vec4 x=texture(texA,f+a.xy)+texture(texA,f+a.zw);
        vec4 y=x+texture(texB,g+b.xy)+texture(texB,g+b.zw);
        color=vec4(y.rgb*0.25,1.0);
    }";
    let reference = shader(body).unwrap();
    assert_eq!(reference.saved_sample_words(), 0);
    for (reuse, direct_export, saved) in [(true, false, 4), (false, true, 3), (true, true, 7)] {
        let p = with_options(
            body,
            SampleAlu {
                reuse,
                direct_export,
            },
        )
        .unwrap();
        assert_eq!(p.saved_sample_words(), saved);
        assert_eq!(reference.fragment_tuples(), p.fragment_tuples() + saved);
        assert_eq!(reference.code().len(), p.code().len() + 16 * saved);
        assert_eq!(
            &reference.code()[..reference.fragment_entry()],
            &p.code()[..p.fragment_entry()]
        );
        assert_eq!(p.uniforms(), reference.uniforms());
        assert_eq!(p.sampler(), reference.sampler());
        assert_eq!(p.second_sampler(), reference.second_sampler());
        let messages = |p: &Program| {
            p.code()[p.fragment_entry()..]
                .as_chunks::<16>()
                .0
                .iter()
                .copied()
                .filter(|m| (u128::from_le_bytes(*m) >> 118) & 31 != 0)
                .collect::<Vec<_>>()
        };
        assert_eq!(messages(&p), messages(&reference));
        for mut scale in [1.07, -0.33333, -0.0] {
            for i in 0..32 {
                let vals = [
                    scale, 0.75, -1.19, 0.802, 0.31, -0.33, 1.21, 0.77, -2., 0.22, 1.29, 0.431,
                ];
                let uv = [i as f32 / 31., 1. - i as f32 / 37., f32::NAN, f32::NAN];
                assert_eq!(
                    reference.push(Stage::Fragment, [320, 240], &vals).unwrap(),
                    p.push(Stage::Fragment, [320, 240], &vals).unwrap()
                );
                assert_eq!(evaluate(&reference, &vals, uv), evaluate(&p, &vals, uv));
                scale += 0.01;
            }
        }
    }
}

#[test]
fn sample_reuse_tracks_physical_lanes_uniform_words_and_one_sampler_polygons() {
    for (rhs, expected) in [
        ("uv.yx*k.yx", 2),
        ("uv.yx*k.xy", 0),
        ("uv*k.xx", 1),
        ("k.xy*uv", 0),
    ] {
        let body = format!(
            "uniform vec4 k;void main(){{
            vec4 a=texture(texB,uv*k.xy+k.zw);
            vec4 b=texture(texB,{rhs}+k.wz);
            color=vec4(a.x,b.y,a.z,b.w);
        }}"
        );
        let old = shader(&body).unwrap();
        let p = with_options(
            &body,
            SampleAlu {
                reuse: true,
                direct_export: false,
            },
        )
        .unwrap();
        assert_eq!(p.saved_sample_words(), expected, "{rhs}");
        let poly = p.polygon().unwrap().raster();
        assert_eq!(poly.saved_sample_words(), expected);
        for shader in [&p, poly] {
            let vals = [-0.3, 0.7, 0.23, 0.16];
            let uv = [0.71, 0.9, f32::NAN, f32::NAN];
            assert_eq!(evaluate(&old, &vals, uv), evaluate(shader, &vals, uv));
        }
    }
}

#[test]
fn one_lookup_and_full_carry_reload_keep_original_code() {
    let options = SampleAlu {
        reuse: true,
        direct_export: true,
    };
    for body in [
        "void main(){color=texture(texA,uv*0.5+0.3);}",
        "void main(){color=texture(texB,uv)+texture(texA,uv.yx)+texture(texB,uv);}",
    ] {
        let old = shader(body).unwrap();
        let p = with_options(body, options).unwrap();
        assert_eq!(old.code(), p.code());
        assert_eq!(p.saved_sample_words(), 0);
    }
}
