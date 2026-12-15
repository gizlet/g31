//! ESSL 3.20 §§4.4 and 4.4.2. Declaration support is shader-wide. The
//! active draw-buffer restriction belongs to GL draw-time validation.
use g31_bifrost::blend::Advanced;
use g31_compiler::graphics::{
    Stage, compile_sampled_fragment, compile_shader, link, link_with_broadcast,
    link_with_indexed_targets,
};

const VERTEX: &str = "#version 320 es
layout(location=0) in vec2 position;
void main(){gl_Position=vec4(position,0.0,1.0);}";
const BODY: &str = "layout(location=0) out vec4 color;
uniform vec4 src;
void main(){color=src;}";
const QUALIFIERS: [&str; 15] = [
    "multiply",
    "screen",
    "overlay",
    "darken",
    "lighten",
    "colordodge",
    "colorburn",
    "hardlight",
    "softlight",
    "difference",
    "exclusion",
    "hsl_hue",
    "hsl_saturation",
    "hsl_color",
    "hsl_luminosity",
];

fn fragment(declarations: &str) -> String {
    format!("#version 320 es\nprecision highp float;\n{declarations}\n{BODY}")
}

#[test]
fn each_qualifier_is_independent_of_generated_blend_calls_and_uniforms() {
    let v = compile_shader(Stage::Vertex, VERTEX).unwrap();
    let ordinary = fragment("");
    let base = link(&v, &compile_shader(Stage::Fragment, &ordinary).unwrap()).unwrap();
    for (qualifier, enabled) in QUALIFIERS.into_iter().zip(Advanced::ALL) {
        let src = fragment(&format!("layout(blend_support_{qualifier}) out;"));
        let f = compile_shader(Stage::Fragment, &src).unwrap();
        for p in [
            link(&v, &f).unwrap(),
            link_with_broadcast(&v, &f, 0, &[], 0xff).unwrap(),
            link_with_indexed_targets(&v, &f, 0, &[], 0x42).unwrap(),
        ] {
            assert_eq!(p.code(), base.code());
            assert_eq!(p.uniforms(), base.uniforms());
            assert_eq!(p.output_mask(), 1);
            assert_eq!(p.target(), Some("color"));
            for eq in Advanced::ALL {
                assert_eq!(p.supports_blend(eq), eq == enabled, "{qualifier} {eq:?}");
                assert!(!base.supports_blend(eq));
            }
        }
    }
}

#[test]
fn repeats_and_multiple_qualifiers_accumulate_including_the_sampled_profile() {
    let vertex = include_str!("shaders/sampled.vert").replace("300 es", "320 es");
    let v = compile_shader(Stage::Vertex, &vertex).unwrap();
    let fs = include_str!("shaders/sampled.frag")
        .replace("300 es", "320 es")
        .replace(
            "void main()",
            "layout(blend_support_screen) out;
        layout(blend_support_screen) layout(blend_support_hsl_hue) out;
        layout(blend_support_screen,blend_support_softlight) out;
        void main()",
        );
    let p = link(&v, &compile_sampled_fragment(&fs).unwrap()).unwrap();
    assert_eq!(p.sampler(), Some("source"));
    for mode in Advanced::ALL {
        assert_eq!(
            p.supports_blend(mode),
            matches!(
                mode,
                Advanced::Screen | Advanced::HslHue | Advanced::SoftLight
            )
        );
    }
    let v = compile_shader(Stage::Vertex, VERTEX).unwrap();
    let src = fragment(
        "layout(blend_support_multiply) out;
        layout(blend_support_all_equations) out;
        layout(blend_support_colorburn) out;",
    );
    let p = link(&v, &compile_shader(Stage::Fragment, &src).unwrap()).unwrap();
    assert!(Advanced::ALL.into_iter().all(|m| p.supports_blend(m)));
    let src = src.replace(
        "void main(){color=src;}",
        "layout(location=2) out vec4 other;void main(){color=src;other=src.abgr;}",
    );
    let p = link(&v, &compile_shader(Stage::Fragment, &src).unwrap()).unwrap();
    assert_eq!(p.output_mask(), 5);
    assert!(Advanced::ALL.into_iter().all(|m| p.supports_blend(m)));
}

#[test]
fn advanced_qualifiers_require_the_correct_stage_language_and_standalone_out() {
    let layout = "layout(blend_support_multiply) out;";
    let source = fragment(layout);
    for version in ["300 es", "310 es", "330 core"] {
        let bad = source.replace("320 es", version);
        assert_eq!(compile_shader(Stage::Fragment, &bad).unwrap_err().line, 3);
    }
    let vertex = VERTEX.replace("void main()", &format!("{layout}void main()"));
    assert_eq!(compile_shader(Stage::Vertex, &vertex).unwrap_err().line, 3);
    for decl in [
        "layout(blend_support_colordodge=1) out;",
        "layout(blend_support_hsl_luma) out;",
        "layout(blend_support_multiply) in;",
        "layout(blend_support_screen) uniform vec4 sampleValue;",
        "layout(blend_support_screen) out vec4 named;",
        "layout(blend_support_screen,location=1) out;",
        "layout(location=1,blend_support_screen) out vec4 named;",
        "layout(blend_support_screen) layout(location=2) out;",
        "layout(blend_support_screen,) out;",
        "layout(blend_support_screen) out",
    ] {
        let bad = fragment(decl);
        assert!(compile_shader(Stage::Fragment, &bad).is_err(), "{decl}");
    }
    for (i, _) in source.char_indices() {
        assert!(compile_shader(Stage::Fragment, &source[..i]).is_err());
    }
}
