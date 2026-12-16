//! Only exact type names are reserved, and only in the versions that
//! introduce or reserve them. Exercise declarations, not parser internals.
use super::{Stage, compile_sampled_fragment, compile_shader};
use g31_compiler::graphics::{blocks::Declarations, compile_compat_fragment};

fn plain(version: &str, name: &str) -> bool {
    let old = matches!(version, "100" | "110" | "120");
    let header = if version == "100" || version.ends_with("es") {
        "precision highp float;"
    } else {
        ""
    };
    let output = if old { "" } else { "out vec4 c;" };
    let target = if old { "gl_FragColor" } else { "c" };
    let src = format!(
        "#version {version}\n{header}uniform float {name};{output}void main(){{{target}=vec4({name});}}"
    );
    if matches!(version, "110" | "120" | "130" | "140") {
        compile_compat_fragment(&src).is_ok()
    } else {
        compile_shader(Stage::Fragment, &src).is_ok()
    }
}

#[test]
fn names_are_versioned_even_before_the_corresponding_type_is_available() {
    for (version, desktop, es) in [
        ("110", 110, 0),
        ("120", 120, 0),
        ("130", 130, 0),
        ("140", 140, 0),
        ("150 core", 150, 0),
        ("330 core", 330, 0),
        ("100", 0, 100),
        ("300 es", 0, 300),
        ("310 es", 0, 310),
        ("320 es", 0, 320),
    ] {
        for name in [
            "ivec2",
            "bvec4",
            "samplerCube",
            "sampler3D",
            "sampler2DRectShadow",
            "dvec3",
            "fvec2",
            "hvec4",
            "half",
            "double",
        ] {
            assert!(!plain(version, name), "{version} {name}");
        }
        for (name, reserved) in [
            ("uint", desktop >= 130 || es >= 300),
            ("uvec3", desktop >= 130 || es >= 300),
            ("mat3x2", desktop >= 120 || es >= 300),
            ("samplerBuffer", desktop >= 130 || es >= 300),
            ("usamplerBuffer", desktop >= 140 || es >= 300),
            ("isampler2DRect", desktop >= 140 || es >= 300),
            ("samplerCubeShadow", desktop >= 130 || es >= 300),
            ("isampler2DMSArray", desktop >= 150 || es >= 300),
            ("samplerCubeArray", es >= 310),
            ("image1DArrayShadow", desktop >= 130),
            ("image2D", desktop >= 130 || es >= 300),
            ("uimageCubeArray", es >= 310),
            ("image2DMS", es >= 310),
            ("atomic_uint", es >= 300),
            ("dmat3x4", es >= 310),
        ] {
            assert_eq!(plain(version, name), !reserved, "{version} {name}");
        }
        for name in [
            "ivec23",
            "samplerCube0",
            "mat5x2",
            "imageBufferScale",
            "texelFetchCount",
            "samplerShadow",
            "subpassInput",
        ] {
            assert!(plain(version, name), "{version} {name}");
        }
    }
}

#[test]
fn ordinary_integer_and_size_locals_share_the_same_rules_as_sampler_declarations() {
    for v in ["140", "330 core", "320 es"] {
        let header = format!("#version {v}\nprecision highp float;precision highp int;\n");
        for (sampler, kind) in [("isamplerBuffer", "ivec4"), ("usamplerBuffer", "uvec4")] {
            for name in [
                "ivec2",
                "uvec4",
                "bvec3",
                "samplerCube",
                "sampler3D",
                "double",
                "image2D",
                "tag",
                "bvec30",
            ] {
                let valid = matches!(name, "tag" | "bvec30");
                for decl in [
                    format!(
                        "uniform highp {sampler} {name};out vec4 c;void main(){{c=vec4(texelFetch({name},1));}}"
                    ),
                    format!(
                        "uniform highp {sampler} t;out vec4 c;void main(){{{kind} {name}=texelFetch(t,1);c=vec4({name});}}"
                    ),
                    format!(
                        "uniform highp {sampler} t;out vec4 c;void main(){{vec4 {name}=vec4(texelFetch(t,1));c={name};}}"
                    ),
                    format!(
                        "uniform highp {sampler} t;out vec4 c;void main(){{int {name}=textureSize(t);c=vec4(float({name}));}}"
                    ),
                ] {
                    let source = format!("{header}{decl}");
                    assert_eq!(compile_sampled_fragment(&source).is_ok(), valid, "{source}");
                }
            }
        }
    }
}

#[test]
fn block_and_flat_integer_declarations_reject_type_names() {
    for v in ["140", "330 core", "320 es"] {
        let header = format!("#version {v}\nprecision highp float;precision highp int;\n");
        for name in [
            "bvec4",
            "uvec2",
            "samplerCube",
            "sampler1DShadow",
            "iimageBuffer",
            "double",
            "word",
            "samplerCube1",
        ] {
            let valid = matches!(name, "word" | "samplerCube1");
            for declaration in [
                format!("layout(std140) uniform {name} {{int field;}};"),
                format!("layout(std140) uniform Q {{int {name};}};"),
                format!("struct {name} {{int field;}};"),
                format!("struct S {{int {name};}};"),
            ] {
                let src = format!("{header}{declaration}");
                assert_eq!(
                    Declarations::parse(Stage::Fragment, &src).is_ok(),
                    valid,
                    "{src}"
                );
            }
            let vs = format!(
                "{header}in vec2 pos;in int {name};flat out int coord;void main(){{gl_Position=vec4(pos,0.0,1.0);coord={name};}}"
            );
            assert_eq!(compile_shader(Stage::Vertex, &vs).is_ok(), valid, "{vs}");
        }
    }
}
