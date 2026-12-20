use g31_bifrost::raster::FragmentConfig;
use g31_bifrost::triangle::{FS, GEOMETRY_BYTES};
use g31_compiler::graphics::{Program, Stage, compile_general_shader, link};

fn tint(texture: &str, interpolation: &str) -> Program {
    let vertex = format!(
        "#version 310 es
        in vec4 p; in vec4 c; in vec2 xy;
        out vec4 color; {interpolation} out vec2 uv;
        void main() {{ gl_Position = p; color = c; uv = xy; }}"
    );
    let fragment = format!(
        "#version 310 es
        precision highp float; uniform sampler2D image; uniform float lod;
        in vec4 color; {interpolation} in vec2 uv; out vec4 result;
        void main() {{ result = color * ({texture}); }}"
    );
    let vs = compile_general_shader(Stage::Vertex, &vertex).unwrap();
    let fs = compile_general_shader(Stage::Fragment, &fragment).unwrap();
    link(&vs, &fs).unwrap()
}

#[test]
fn direct_smooth_coordinates_and_color_preload_independently_in_fp32() {
    let p = tint("texture(image, uv)", "smooth");
    assert_eq!(p.sampler_count(), 1);
    assert_eq!(p.general_streams(), 2);
    let cfg = p.fragment_config();
    assert_eq!(cfg.message_preload, FragmentConfig::ld_var(0, false, 4));
    assert_eq!(
        cfg.message_preload_2,
        FragmentConfig::var_tex(1, 0, false, true, false)
    );
    assert!(!cfg.fp16_blend);
    let mut bytes = [0; GEOMETRY_BYTES];
    cfg.apply(&mut bytes);
    assert_eq!(&bytes[FS + 60..FS + 64], &[1, 0x18, 0x12, 0x40]);
    // Four independent FP32 products, ATEST and BLEND. No texture clause.
    assert_eq!(p.fragment_tuples(), 6);
}

#[test]
fn transformed_shared_or_flat_coordinates_keep_explicit_sampling() {
    for access in [
        "texture(image, uv.yx)",
        "texture(image, uv + 0.25)",
        "texture(image, uv, lod)",
        "texture(image, uv) + uv.x",
    ] {
        let p = tint(access, "");
        assert_eq!(
            p.fragment_config().message_preload_2,
            FragmentConfig::ld_var(1, false, 2)
        );
        assert!(p.fragment_tuples() > 6);
    }
    let flat = tint("texture(image, uv)", "flat");
    assert_eq!(flat.fragment_config().message_preload_2, 0);
    assert_ne!(flat.flat_mask(), 0);
}

#[test]
fn only_exact_zero_bias_can_use_implicit_texture_preload() {
    let v = "#version 310 es\nin vec4 p; in vec4 c; in vec2 xy;
        out vec4 color; out vec2 uv;
        void main() { gl_Position = p; color = c; uv = xy; }";
    let f = "#version 310 es\nprecision highp float;
        uniform sampler2D image; uniform vec2 control;
        in vec4 color; in vec2 uv; out vec4 result;
        void main() { result = color * texture(image, uv, control.y) + control.x; }";
    let vs = compile_general_shader(Stage::Vertex, v).unwrap();
    let mut fs = compile_general_shader(Stage::Fragment, f).unwrap();
    let generic = link(&vs, &fs).unwrap();
    let [g] = generic.uniform_guards() else {
        panic!("expected one scalar bias guard");
    };
    assert_eq!(g.word, 1);
    for value in [
        0.0f32,
        -0.0,
        0.25,
        -1.0,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NAN,
    ] {
        let zero = value == 0.0;
        assert_eq!(g.try_eval(value), Some(zero));
        fs.set_guard_outcomes(&[*g], u8::from(zero));
        let p = link(&vs, &fs).unwrap();
        assert_eq!(p.sampler_count(), 1);
        assert!(p.uniform_guards().is_empty());
        assert_eq!(
            p.push(Stage::Fragment, [64, 64], &[0.25, value]).unwrap()[0],
            0.25f32.to_bits()
        );
        if zero {
            assert_eq!(
                p.fragment_config().message_preload_2,
                FragmentConfig::var_tex(1, 0, false, true, false)
            );
            assert!(p.fragment_tuples() < generic.fragment_tuples());
        } else {
            assert_eq!(p.code(), generic.code());
            assert_eq!(p.fragment_config(), generic.fragment_config());
        }
    }
    for alternate in [
        f.replace("texture(", "textureLod("),
        f.replace("control.y)", "control.y + 0.5)"),
    ] {
        let fs = compile_general_shader(Stage::Fragment, &alternate).unwrap();
        assert!(link(&vs, &fs).unwrap().uniform_guards().is_empty());
    }
}

#[test]
fn unit_scale_reuses_only_an_exact_positive_one_and_preserves_the_other_lanes() {
    let v = "#version 310 es\nin vec4 p; in vec2 xy; out vec2 uv;
        void main(){ gl_Position = p; uv = xy; }";
    let f = "#version 310 es\nprecision highp float;
        uniform sampler2D image; uniform vec4 controls;
        in vec2 uv; out vec4 result;
        void main(){ vec2 x = floor(uv * 8.0);
          vec2 lo = floor(x / controls.z);
          vec2 at = lo * controls.z + vec2(0.25, 0.375);
          result = texture(image, (at + controls.xy) * 0.125) * controls.w;
        }";
    let vs = compile_general_shader(Stage::Vertex, v).unwrap();
    let mut fs = compile_general_shader(Stage::Fragment, f).unwrap();
    let original = link(&vs, &fs).unwrap();
    let [g] = original.uniform_guards() else {
        panic!("expected one scale guard")
    };
    assert_eq!(g.word, 2);
    for scale in [
        1.0f32,
        1.0f32.next_up(),
        1.0f32.next_down(),
        -1.0,
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NAN,
    ] {
        let exact = scale == 1.0;
        assert_eq!(g.try_eval(scale), Some(exact));
        fs.set_guard_outcomes(&[*g], u8::from(exact));
        let linked = link(&vs, &fs).unwrap();
        assert!(linked.uniform_guards().is_empty());
        assert_eq!(linked.uniforms(), original.uniforms());
        assert_eq!(linked.sampler_count(), 1);
        let words = linked
            .push(Stage::Fragment, [64; 2], &[0.125, 0.75, scale, 0.875])
            .unwrap();
        for other in [0.125f32, 0.75, 0.875] {
            assert!(words.contains(&other.to_bits()));
        }
        if exact {
            assert!(linked.fragment_tuples() < original.fragment_tuples());
        } else {
            assert_eq!(linked.code(), original.code());
            assert_eq!(linked.fragment_config(), original.fragment_config());
        }
    }
    for alt in [
        f.replace("x / controls.z", "x * controls.z"),
        f.replace("lo * controls.z", "lo * controls.w"),
    ] {
        let fs = compile_general_shader(Stage::Fragment, &alt).unwrap();
        assert!(link(&vs, &fs).unwrap().uniform_guards().is_empty());
    }
}
