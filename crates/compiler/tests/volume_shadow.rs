use g31_compiler::graphics::{
    SamplerKind, Stage, compile_general_shader, link, link_spirv_general,
};

#[test]
fn mixed_sampler_program_keeps_dynamic_z_and_reference_live() {
    let vs = "#version 300 es\nin vec2 pos; out vec2 uv; void main(){uv=pos; gl_Position=vec4(pos,0.,1.);}";
    let fs = "#version 300 es\nprecision highp float;
        in vec2 uv; out vec4 color; uniform highp sampler3D volume;
        uniform highp sampler2DArray planes; uniform highp samplerCube environment;
        uniform highp sampler2DShadow shadow; uniform float z;
        void main() {
            vec4 a = texture(volume, vec3(uv, z*0.5));
            vec4 b = texture(planes, vec3(uv, z));
            vec4 c = texture(environment, vec3(uv, 1.0));
            float d = texture(shadow, vec3(uv, a.r));
            color = mix(b, c, d) + a;
        }";
    for fast in [false, true] {
        let mut v = compile_general_shader(Stage::Vertex, vs).unwrap();
        let mut f = compile_general_shader(Stage::Fragment, fs).unwrap();
        if fast {
            v.enable_fast_opt();
            f.enable_fast_opt();
        }
        let program = link(&v, &f).unwrap();
        assert_eq!(program.sampler_count(), 4);
        assert_eq!(
            [0, 1, 2, 3].map(|i| program.sampler_kind(i)),
            [
                SamplerKind::Tex3D,
                SamplerKind::Tex2DArray,
                SamplerKind::Cube,
                SamplerKind::Tex2DShadow
            ]
        );
    }
    for bad in [
        fs.replace("vec3(uv, z*0.5)", "uv"),
        fs.replace("vec3(uv, a.r)", "uv"),
    ] {
        assert!(compile_general_shader(Stage::Fragment, &bad).is_err());
    }
    let biased = fs.replace("vec3(uv, a.r)", "vec3(uv,a.r), 0.5");
    compile_general_shader(Stage::Fragment, &biased).unwrap();
}

// Small SPIR-V 1.0 modules with separate image and sampler bindings.
fn module(fragment: bool, shadow: bool) -> Vec<u32> {
    let mut words = vec![0x07230203, 0x00010000, 0, 32, 0];
    let mut op = |code: u32, args: &[u32]| {
        words.push((((args.len() + 1) as u32) << 16) | code);
        words.extend_from_slice(args);
    };
    op(17, &[1]);
    op(14, &[0, 1]);
    if fragment {
        op(15, &[4, 10, 0x6e69616d, 0, 7]);
        op(16, &[10, 7]);
        op(71, &[7, 30, 0]);
        for (var, binding) in [(16, 1), (17, 9)] {
            op(71, &[var, 34, 0]);
            op(71, &[var, 33, binding]);
        }
    } else {
        op(15, &[0, 10, 0x6e69616d, 0, 7, 9]);
        op(71, &[7, 11, 0]);
        op(71, &[9, 30, 0]);
    }
    op(19, &[1]);
    op(33, &[2, 1]);
    op(22, &[3, 32]);
    op(23, &[4, 3, 4]);
    op(32, &[6, 3, 4]);
    op(59, &[6, 7, 3]);
    if fragment {
        op(23, &[5, 3, if shadow { 2 } else { 3 }]);
        op(
            25,
            &[
                11,
                3,
                if shadow { 1 } else { 2 },
                u32::from(shadow),
                0,
                0,
                1,
                0,
            ],
        );
        op(26, &[12]);
        op(27, &[13, 11]);
        op(32, &[14, 0, 11]);
        op(32, &[15, 0, 12]);
        op(59, &[14, 16, 0]);
        op(59, &[15, 17, 0]);
        op(43, &[3, 18, 0.25f32.to_bits()]);
        if shadow {
            op(44, &[5, 19, 18, 18]);
        } else {
            op(44, &[5, 19, 18, 18, 18]);
        }
    } else {
        op(32, &[8, 1, 4]);
        op(59, &[8, 9, 1]);
    }
    op(54, &[1, 10, 0, 2]);
    op(248, &[20]);
    if fragment {
        op(61, &[11, 21, 16]);
        op(61, &[12, 22, 17]);
        op(86, &[13, 23, 21, 22]);
        if shadow {
            op(89, &[3, 24, 23, 19, 18]);
            op(80, &[4, 25, 24, 24, 24, 24]);
        } else {
            op(87, &[4, 25, 23, 19]);
        }
    } else {
        op(61, &[4, 25, 9]);
    }
    op(62, &[7, 25]);
    op(253, &[]);
    op(56, &[]);
    words
}

#[test]
fn spirv_3d_and_dref_implicit_lod_keep_separate_bindings() {
    let vs = module(false, false);
    for (shadow, expected) in [
        (false, SamplerKind::Tex3D),
        (true, SamplerKind::Tex2DShadow),
    ] {
        let fs = module(true, shadow);
        let p = link_spirv_general(&vs, "main", &fs, "main").unwrap();
        assert_eq!(p.samplers.len(), 1);
        assert_eq!(
            (p.samplers[0].img_binding, p.samplers[0].smp_binding),
            (1, 9)
        );
        assert_eq!(p.samplers[0].kind, expected);
        assert_eq!(p.program.sampler_kind(0), expected);
    }
}

#[test]
fn signed_shadow_kernel_matches_explicit_taps_and_rejects_overflow() {
    let vs =
        "#version 300 es\nin vec2 p; out vec2 uv; void main(){uv=p;gl_Position=vec4(p,0.0,1.0);}";
    let header = "#version 300 es\nprecision highp float; precision highp int; in vec2 uv;
        uniform highp sampler2DShadow s; uniform float reference; out vec4 color;
        void main(){float sum=0.0;";
    let footer = "color=vec4(sum/9.0);}";
    let sample = "sum += texture(s,vec3(uv+vec2(float(x),float(y))/32.0,reference));";
    let loops =
        format!("{header}for(int y=-1;y<=1;y++){{for(int x=-1;x<2;++x){{{sample}}}}}{footer}");
    let mut explicit = header.to_string();
    for y in -1..=1 {
        for x in -1..=1 {
            explicit.push_str(
                &sample
                    .replace("float(x)", &format!("float({x})"))
                    .replace("float(y)", &format!("float({y})")),
            );
        }
    }
    explicit.push_str(footer);
    let build = |src: &str| {
        let mut v = compile_general_shader(Stage::Vertex, vs).unwrap();
        let mut f = compile_general_shader(Stage::Fragment, src).unwrap();
        v.enable_fast_opt();
        f.enable_fast_opt();
        link(&v, &f).unwrap()
    };
    let compiled = build(&loops);
    assert_eq!(compiled.code(), build(&explicit).code());
    for bad in [
        "int x=-2147483649;x<2;++x",
        "int x=0;x<=2147483647;++x",
        "int x=2147483646;x<2147483647;x+=2",
        "int x=-2147483648;x<2147483647;++x",
    ] {
        let invalid = loops.replace("int x=-1;x<2;++x", bad);
        assert!(compile_general_shader(Stage::Fragment, &invalid).is_err());
    }
}

#[test]
fn transformed_uniform_conditions_select_only_the_live_texture_branch() {
    let vs = "#version 300 es\nin vec2 pos; out vec2 uv; void main(){uv=pos; gl_Position=vec4(pos,0.,1.);}";
    let fs = "#version 300 es\nprecision highp float;
        in vec2 uv; out vec4 color; uniform highp sampler3D volume;
        uniform highp sampler2DArray planes; uniform highp samplerCube environment;
        uniform highp sampler2DShadow shadow; uniform vec4 selector;
        void main() {
            int mode = int(selector.z + 0.5);
            if (mode == 0) color = texture(volume,vec3(uv,selector.w));
            else if (mode == 1) color = texture(planes,vec3(uv,selector.x));
            else if (mode == 2) color = texture(environment,vec3(uv,1.0));
            else color = vec4(texture(shadow,vec3(uv,selector.y)));
        }";
    let v = compile_general_shader(Stage::Vertex, vs).unwrap();
    let mut f = compile_general_shader(Stage::Fragment, fs).unwrap();
    let base = link(&v, &f).unwrap();
    let guards = base.uniform_guards();
    assert_eq!(guards.len(), 3);
    let u = base
        .uniforms()
        .iter()
        .find(|u| u.name == "selector")
        .unwrap();
    for guard in guards {
        assert_eq!(guard.word, u.word + 2);
        for unsafe_value in [
            f32::NAN,
            f32::INFINITY,
            f32::MAX,
            f32::from_bits(1),
            0.5f32.next_down(),
        ] {
            assert_eq!(guard.try_eval(unsafe_value), None);
        }
    }
    for (mode, kind) in [
        (-1.0, SamplerKind::Tex3D),
        (0.5, SamplerKind::Tex2DArray),
        (2.25, SamplerKind::Cube),
        (3.0, SamplerKind::Tex2DShadow),
    ] {
        let mask = guards.iter().enumerate().fold(0, |m, (i, g)| {
            m | (u8::from(g.try_eval(mode).unwrap()) << i)
        });
        f.set_guard_outcomes(guards, mask);
        let compiled = link(&v, &f).unwrap();
        assert_eq!(compiled.sampler_count(), 1);
        assert_eq!(compiled.sampler_kind(0), kind);
        assert!(compiled.fragment_tuples() < base.fragment_tuples());
    }
}

#[test]
fn independent_shadow_references_overlap_but_dependent_ones_wait() {
    let vs = compile_general_shader(Stage::Vertex,
        "#version 300 es\nin vec2 pos; out vec2 uv; void main(){uv=pos;gl_Position=vec4(pos,0.,1.);}").unwrap();
    for (reference, dependent) in [("refValue", false), ("a", true)] {
        let source = format!(
            "#version 300 es
            precision highp float; in vec2 uv; out vec4 color;
            uniform highp sampler2DShadow depth; uniform float refValue;
            void main() {{
                float a = texture(depth,vec3(uv,refValue));
                float b = texture(depth,vec3(uv+0.25,{reference}));
                float c = texture(depth,vec3(uv+0.5,refValue));
                float d = texture(depth,vec3(uv+0.75,refValue));
                color = vec4(a+b+c+d);
            }}"
        );
        let fs = compile_general_shader(Stage::Fragment, &source).unwrap();
        let program = link(&vs, &fs).unwrap();
        let mut active = 0u8;
        let mut issued = 0;
        let mut first_wait = None;
        for q in program.code()[program.fragment_entry()..program.fragment_end()]
            .as_chunks::<16>()
            .0
        {
            let word = u128::from_le_bytes(*q);
            if !matches!(word & 0xf8, 0x08 | 0x28 | 0x48) {
                continue;
            }
            if (word >> 118) & 31 == 3 {
                let slot = (word >> 115) & 7;
                assert!(slot < 6);
                assert_eq!(active & (1 << slot), 0);
                active |= 1 << slot;
                issued += 1;
            }
            let wait = (word >> 107) as u8;
            if wait & active != 0 {
                first_wait.get_or_insert(issued);
                active &= !wait;
            }
        }
        assert_eq!(issued, 4);
        assert_eq!(first_wait, Some(if dependent { 1 } else { 4 }));
        assert_eq!(active, 0);
    }
}
