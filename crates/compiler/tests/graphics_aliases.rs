//! Object-like aliases are resolved before choosing the vertex profile and
//! collecting block declarations. Names and diagnostics stay source-based.
use g31_compiler::graphics::{
    Stage, blocks::Declarations, compile_sampled_fragment, compile_shader, compile_uv_vertex, link,
};

#[test]
fn independent_stage_headers_match_hand_expanded_code_and_reflection() {
    for version in [
        "#version 300 es\nprecision highp float;\n",
        "#version 330 core\n",
    ] {
        let v = format!(
            "{version}\
            #define FIELD in\n\
            # define BRIDGE /* precision stays unchanged */ out\n\
            FIELD vec2 xy;FIELD/**/vec2 uv;uniform vec4 shift;BRIDGE vec2 st;\n\
            void main(){{st=uv*shift.zw+shift.xy;gl_Position=vec4(xy,0.0,1.0);}}"
        );
        let f = format!(
            "{version}\
            #define BRIDGE in // opposite definition to the vertex stage\n\
            #define READ texture\n\
            out vec4 result;\n\
            #define WRITE result\n\
            BRIDGE vec2 st;uniform sampler2D image;uniform vec4 tint;\n\
            void main(){{vec4 t=READ(image,st);WRITE=vec4(t.rgb*tint.rgb,t.a*tint.a);}}"
        );
        let vs = compile_uv_vertex(&v).unwrap();
        let fs = compile_sampled_fragment(&f).unwrap();
        let program = link(&vs, &fs).unwrap();
        let vv = format!(
            "{version}in vec2 xy;in vec2 uv;uniform vec4 shift;out vec2 st;\n\
           void main(){{st=uv*shift.zw+shift.xy;gl_Position=vec4(xy,0.0,1.0);}}"
        );
        let ff = format!(
            "{version}out vec4 result;in vec2 st;uniform sampler2D image;uniform vec4 tint;\n\
           void main(){{vec4 t=texture(image,st);result=vec4(t.rgb*tint.rgb,t.a*tint.a);}}"
        );
        let expected = link(
            &compile_uv_vertex(&vv).unwrap(),
            &compile_sampled_fragment(&ff).unwrap(),
        )
        .unwrap();
        assert_eq!(program.code(), expected.code());
        assert_eq!(program.uniforms(), expected.uniforms());
        assert_eq!(program.attribute(), "xy");
        assert_eq!(program.uv_attribute(), Some("uv"));
        assert_eq!(program.varying(), Some("st"));
        assert_eq!(program.sampler(), Some("image"));
        assert_eq!(program.target(), Some("result"));
        for stage in [Stage::Vertex, Stage::Fragment] {
            let words = [1., 0., 0.5, 1., 0.2, 0.3, 0.4, 0.5];
            assert_eq!(
                program.push(stage, [640, 480], &words),
                expected.push(stage, [640, 480], &words)
            );
        }
    }
}

#[test]
fn aliases_do_not_leak_between_stages_or_expand_directives_and_substrings() {
    let v = compile_shader(
        Stage::Vertex,
        "#version 330 core\nin vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}",
    )
    .unwrap();
    let text = "#version 330 core\r\n\
        // #define phase ignored\r\n\
        /* #define offset ignored\n */\r\n\
        out vec4 color;uniform float phase;uniform float offset;uniform float phase2;\r\n\
        void main(){float a=phase;\r\n\
        \t# define phase offset\r\n\
        #define phase offset /* duplicate identical alias */\r\n\
        #define another offset\r\n\
        color=vec4(a,phase,phase2,another);}";
    let parsed = compile_shader(Stage::Fragment, text).unwrap();
    let p = link(&v, &parsed).unwrap();
    assert_eq!(
        p.uniforms()
            .iter()
            .map(|u| u.name.as_str())
            .collect::<Vec<_>>(),
        ["phase", "offset", "phase2"]
    );
    // A use occurring before the definition cannot be repaired retroactively.
    let bad = text.replace("float a=phase;", "float a=another;");
    assert_eq!(compile_shader(Stage::Fragment, &bad).unwrap_err().line, 6);
    let bad = text.replace("phase offset", "phase undeclared");
    assert_eq!(compile_shader(Stage::Fragment, &bad).unwrap_err().line, 10);
}

#[test]
fn precision_guards_and_block_reflection_share_the_selected_definitions() {
    let prefix = "#version 300 es\n\
        #ifdef GL_FRAGMENT_PRECISION_HIGH\n\
        #define FP highp\n\
        #define DATA View\n\
        #else\n\
        #define FP mediump\n\
        #define DATA Wrong\n\
        #define pos shouldNotLeak\n\
        #endif\n\
        precision FP float;\n\
        layout(std140) uniform DATA {vec4 pos;} args;\n";
    let block = Declarations::parse(Stage::Fragment, prefix).unwrap();
    let plain = Declarations::parse(
        Stage::Fragment,
        "#version 300 es\nprecision highp float;layout(std140) uniform View {vec4 pos;} args;",
    )
    .unwrap();
    let vertex = Declarations::parse(Stage::Vertex, "#version 300 es\n").unwrap();
    let reflection = |f| g31_compiler::graphics::blocks::Interface::link(&vertex, f).unwrap();
    assert_eq!(reflection(&block), reflection(&plain));
    let code = format!("{prefix}out vec4 color;void main(){{color=args.pos;}}");
    let v = compile_shader(
        Stage::Vertex,
        "#version 300 es\nin vec2 xy;void main(){gl_Position=vec4(xy,0.0,1.0);}",
    )
    .unwrap();
    let f = compile_shader(Stage::Fragment, &code).unwrap();
    let p = link(&v, &f).unwrap();
    assert_eq!(p.blocks().blocks[0].name, "View");
    assert_eq!(p.blocks().words.len(), 4);
    let legacy =
        "#version 100\nprecision highp float;\n#define F gl_FragColor\nvoid main(){F=vec4(1.0);}";
    assert!(compile_shader(Stage::Fragment, legacy).is_ok());
}

#[test]
fn malformed_and_conflicting_directives_never_reach_codegen() {
    for (line, body) in [
        (2, "#define"),
        (2, "#define 123 X"),
        (2, "#define A ## B"),
        (2, "#define GL_ES renamed"),
        (2, "#define __LINE__ token"),
        (2, "#define defined x"),
        (2, "#undef"),
        (2, "#undef GL_ES"),
        (2, "#undef defined"),
        (2, "#undef A B"),
        (2, "#define F(a, a) a"),
        (2, "#define F(a b"),
        (2, "#include other"),
        (2, "#version 330 core"),
        (2, "uniform float x; #define X x"),
        (2, "#extension GL_EXT_nonexistent : require"),
        (2, "#error boom"),
        (2, "#if 1 / 0\n#endif"),
        (3, "#define A B\n#define A C"),
    ] {
        let source = format!("#version 330 core\n{body}\nout vec4 c;void main(){{c=vec4(1.);}}");
        assert_eq!(
            compile_shader(Stage::Fragment, &source).unwrap_err().line,
            line,
            "{body}"
        );
    }
    // Valid GLSL preprocessor constructs: empty, numeric, function-like, multi-token,
    // nested, self-referential (blue-paint), #undef, #if/#elif, gl_* macro, spliced comment.
    for body in [
        "#",
        "#define my__name 1.0\n#undef __FOO__",
        "#define X",
        "#define SCALE 1.0",
        "#define LOOK(a) a",
        "#define LOOK a b",
        "#define A A",
        "#define A B\n#define B C",
        "#define B C\n#define A B",
        "#define A B\n#define B A",
        "#define gl_VertexIndex gl_VertexID",
        "#undef UNDEFINED_NAME",
        "#if 0\n#error skipped\n#elif 1 + 1 == 2\n#define OK 1\n#endif",
        "#if 0 && (1 / 0)\n#endif",
        "// ignored \\\n#define BAD(",
    ] {
        let source = format!("#version 330 core\n{body}\nout vec4 c;void main(){{c=vec4(1.);}}");
        assert!(compile_shader(Stage::Fragment, &source).is_ok(), "{body}");
    }
}

#[test]
fn full_preprocessor_and_general_shader_features_compile() {
    use g31_compiler::graphics::compile_general_shader;
    let vs_src = "#version 310 es\n\
        #define gl_VertexIndex gl_VertexID\n\
        #define mul(x, y) ((x) * (y))\n\
        #define splat3(x) vec3(x)\n\
        layout(location = 0) in vec3 pos;\n\
        uniform mat4 mvp;\n\
        uniform uint u_flags;\n\
        out vec4 v_c0;\n\
        out vec3 v_c1;\n\
        out float v_fog;\n\
        out vec3 v_uv;\n\
        void main() {\n\
            vec4 outPos = mul(vec4(pos, 1.0), mvp);\n\
            gl_Position = outPos;\n\
            gl_Position.z = gl_Position.z * 2.0 - gl_Position.w;\n\
            v_c0 = vec4(splat3(float((u_flags >> 1u) & 3u)), 1.0);\n\
            v_c1 = splat3(0.5);\n\
            v_fog = 0.25;\n\
            v_uv = vec3(pos.xy, 1.0);\n\
        }\n";
    let fs_src = "#version 310 es\n\
        #extension GL_EXT_nonexistent_probe : warn\n\
        #extension GL_EXT_nonexistent_probe_dis : disable\n\
        precision highp float;\n\
        #\n\
        #define DISCARD discard\n\
        #define EMPTY\n\
        #define EMPTY_FN(a, b)\n\
        #define ZERO() 1.0\n\
        #define DBL(x) ((x) + (x))\n\
        #define APPLY DBL\n\
        #define OBJ_SP (x)\n\
        #define FN_NOSP(x) ((x) * 2.0)\n\
        #define SECOND(a, b) (b)\n\
        #define TOK_PART 0.5\n\
        #define SPLICE(a, b) \\\n\
            ((a) + \\\n\
             (b))\n\
        #if defined(GL_ES) && __VERSION__ == 310 && __LINE__ > 0 && defined(__FILE__)\n\
        #define VER_OK 1\n\
        #endif\n\
        #if (1 << 3) == 8 && (0xF0 & 0x3C) == 0x30 && (010 == 8) && !defined(MISSING)\n\
        #define EXPR_OK 1\n\
        #else\n\
        #error bad expr\n\
        #endif\n\
        float self_fn(float v) { return v + 1.0; }\n\
        #define self_fn(v) (self_fn((v) * 2.0) + 3.0)\n\
        uniform sampler2D tex;\n\
        uniform uint u_ref;\n\
        uniform uint u_mask;\n\
        in vec4 v_c0;\n\
        in vec3 v_c1;\n\
        in float v_fog;\n\
        in vec3 v_uv;\n\
        out vec4 fragColor;\n\
        void main() {\n\
            EMPTY_FN(1.0, 2.0)\n\
            float x = 2.0;\n\
            float FN_NOSP_V = OBJ_SP + FN_NOSP(3.0) + APPLY(4.0) + EMPTY ZERO();\n\
            float s = SECOND(vec3(1.0, 2.0, max(3.0, 4.0)), SPLICE(TOK_\\\nPART, self_fn(1.0)));\n\
            #define TMP 10.0\n\
            #undef TMP\n\
            float TMP = float(VER_OK + EXPR_OK);\n\
            vec4 t = texture(tex, v_uv.xy);\n\
            if ((u_ref & u_mask) == 0u && t.r < 0.0) { DISCARD; }\n\
            fragColor = vec4(v_c0.rgb + v_c1 + vec3(FN_NOSP_V + TMP + v_fog + s), t.a);\n\
        }\n";
    let vs = compile_general_shader(Stage::Vertex, vs_src).expect("vs");
    let fs = compile_general_shader(Stage::Fragment, fs_src).expect("fs");
    let prog = link(&vs, &fs).expect("link");
    assert_eq!(
        prog.uniforms()
            .iter()
            .filter(|u| u.name == "u_flags")
            .count(),
        1
    );
    assert_eq!(
        prog.uniforms().iter().filter(|u| u.name == "u_ref").count(),
        1
    );
    assert_eq!(
        prog.uniforms()
            .iter()
            .filter(|u| u.name == "u_mask")
            .count(),
        1
    );
}
