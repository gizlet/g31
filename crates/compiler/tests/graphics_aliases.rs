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
fn malformed_unsupported_and_recursive_directives_never_reach_codegen() {
    for (line, body) in [
        (2, "#define X"),
        (2, "#define"),
        (2, "#define 123 X"),
        (2, "#define SCALE 1.0"),
        (2, "#define LOOK(a) a"),
        (2, "#define LOOK a b"),
        (2, "#define A A"),
        (2, "#define A ## B"),
        (2, "#define GL_ES renamed"),
        (2, "#define __LINE__ token"),
        (2, "#define A __FILE__"),
        (2, "#define A GL_FRAGMENT_PRECISION_HIGH"),
        (2, "#define gl_Output x"),
        (2, "#define defined x"),
        (2, "#undef X"),
        (2, "#include other"),
        (2, "#if 0\n#endif"),
        (2, "#version 330 core"),
        (2, "uniform float x; #define X x"),
        (2, "// ignored \\\n#define X x"),
        (2, "#define A\nb"),
        (3, "#define A B\n#define B C"),
        (3, "#define B C\n#define A B"),
        (3, "#define A B\n#define A C"),
        (3, "#define A B\n#define B A"),
    ] {
        let source = format!("#version 330 core\n{body}\nout vec4 c;void main(){{c=vec4(1.);}}");
        assert_eq!(
            compile_shader(Stage::Fragment, &source).unwrap_err().line,
            line,
            "{body}"
        );
    }
}
