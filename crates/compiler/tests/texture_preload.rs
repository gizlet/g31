use g31_bifrost::raster::FragmentConfig;
use g31_bifrost::triangle::{FS, GEOMETRY_BYTES};
use g31_compiler::graphics::{
    Program, Shader, Stage, compile_general_shader, compile_sampled_fragment, compile_uv_vertex,
    link,
};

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

#[test]
fn four_sample_two_unit_waves_hoist_next_coords_before_wait() {
    let vs_src = "#version 300 es\n\
        in vec2 aPos; in vec2 aUv; uniform vec4 uPos; uniform vec4 uUv; out vec2 vUv;\n\
        void main() { vUv = aUv * uUv.zw + uUv.xy; gl_Position = vec4(aPos * uPos.xy + uPos.zw, 0.0, 1.0); }";
    let fs_src = "#version 300 es\nprecision highp float;\n\
        in vec2 vUv; uniform sampler2D uTexA; uniform sampler2D uTexB;\n\
        uniform vec4 uScale; uniform vec4 uOffA; uniform vec4 uOffB; out vec4 fragOut;\n\
        void main() {\n\
            vec2 ua = vUv * uScale.xy; vec2 ub = vUv * uScale.zw;\n\
            vec4 c = texture(uTexA, ua + uOffA.xy) + texture(uTexA, ua + uOffA.zw)\n\
                   + texture(uTexB, ub + uOffB.xy) + texture(uTexB, ub + uOffB.zw);\n\
            fragOut = vec4(c.rgb * 0.25, 1.0);\n\
        }";

    // General FP32 path (used by Vulkan SPIR-V): 6 clauses, narrow regs, LD_VAR
    // preload, serialized 1-per-wave across 2-tap-per-unit textures so only one
    // tile footprint occupies Mali-G31's 16 KB L1 texture cache at a time.
    let mut gvs = compile_general_shader(Stage::Vertex, vs_src).unwrap();
    let mut gfs = compile_general_shader(Stage::Fragment, fs_src).unwrap();
    gvs.enable_fast_opt();
    gfs.enable_fast_opt();
    let general_prog = link(&gvs, &gfs).unwrap();
    assert!(!general_prog.fragment_config().fs_wide_regs);
    assert_eq!(
        general_prog.fragment_config().message_preload,
        FragmentConfig::ld_var(0, false, 2)
    );
    // Clause-header count: 4 TEX + ATEST + BLEND = 6 clauses.
    let count_clauses = |p: &Program| -> usize {
        p.code()[p.fragment_entry()..p.fragment_end()]
            .as_chunks::<16>()
            .0
            .iter()
            .filter(|w| matches!(u128::from_le_bytes(**w) & 0xf8, 0x08 | 0x28 | 0x48))
            .count()
    };
    assert_eq!(count_clauses(&general_prog), 6);
    assert!(general_prog.fragment_tuples() <= 24);

    // Sampled FP16 path (used by GLES2/GLES3): 6 clauses, fp16_blend, UV2
    // hoisted into idle r6:r7 before TEX1 without adding any tuples.
    let mut svs = compile_uv_vertex(vs_src).unwrap();
    let mut sfs = compile_sampled_fragment(fs_src).unwrap();
    svs.enable_fast_opt();
    sfs.enable_fast_opt();
    let fp16 = link(&svs, &sfs).unwrap();
    assert!(fp16.fragment_config().fp16_blend);
    assert!(!fp16.fragment_config().fs_wide_regs);
    assert_eq!(count_clauses(&fp16), 6);
    assert!(fp16.fragment_tuples() <= 20);
}

#[test]
fn half_floats_take_no_tiny_weights_and_no_texels_beyond_their_range() {
    let vertex = "#version 300 es
        in vec4 place; out vec2 uv; void main() { uv = place.xy; gl_Position = place; }";
    let fragment = |color: &str| {
        format!(
            "#version 300 es
            precision highp float;
            in vec2 uv; uniform sampler2D a; uniform sampler2D b; out vec4 color;
            void main() {{ vec4 c = {color}; color = vec4(c.rgb, 1.0); }}"
        )
    };
    let halves = |mut vs: Shader, mut fs: Shader| {
        vs.enable_fast_opt();
        fs.enable_fast_opt();
        let program = link(&vs, &fs).unwrap();
        program.fragment_config().fp16_blend
    };
    for (weight, half) in [
        ("0.5", true),
        ("0.001", true),
        ("0.00006", false),
        ("5e-6", false),
    ] {
        let source = fragment(&format!("texture(a, uv) * {weight} + vec4(0.5)"));
        let vs = compile_general_shader(Stage::Vertex, vertex).unwrap();
        let fs = compile_general_shader(Stage::Fragment, &source).unwrap();
        assert_eq!(halves(vs, fs), half, "{weight}");
    }
    // The largest half float gives 65.504 with this weight.
    let two = "(texture(a, uv) + texture(b, uv))";
    for (weight, bias, half) in [
        ("0.5", "0.5", true),
        ("0.001", "0.5", true),
        ("0.001", "-64.0", true),
        ("0.001", "-65.0", false),
        ("0.00006", "0.5", false),
    ] {
        let source = fragment(&format!("{two} * {weight} + vec4({bias})"));
        let vs = compile_uv_vertex(vertex).unwrap();
        let fs = compile_sampled_fragment(&source).unwrap();
        assert_eq!(halves(vs, fs), half, "{weight} {bias}");
    }
}
