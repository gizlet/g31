//! A sampled expression and a live cutoff survive a scalar local alias.
use super::*;

const V: &str = "layout(location=0) in vec2 position;layout(location=1) in vec2 coords;out vec2 uv;void main(){uv=coords;gl_Position=vec4(position,0.0,1.0);}";
const F: &str = "in vec2 uv;uniform highp sampler2D source;layout(location=0) out vec4 color;uniform float cutoff;void main(){vec4 texel=texture(source,uv);if(texel.a<cutoff) discard;color=texel;}";
#[test]
fn sampled_alias_and_reversed_strict_comparison_compile_to_identical_code() {
    for header in [
        "#version 330 core\n",
        "#version 320 es\nprecision highp float;\n",
    ] {
        let v = format!("{header}{V}");
        let vertex = compile_uv_vertex(&v).unwrap();
        let shader = |condition: &str| {
            let text = format!(
                "{header}{}",
                F.replace("if(texel.a<cutoff) discard;", condition)
            );
            let fs = compile_sampled_fragment(&text).unwrap();
            link(&vertex, &fs).unwrap()
        };
        let a = shader("if(texel.a<cutoff) discard;");
        assert!(a.may_discard());
        let b = shader("if(cutoff>texel.w){discard;}");
        assert_eq!(a.code(), b.code());
        let c = shader("float alpha=texel.a; if (alpha < cutoff) { discard; }");
        assert_eq!(a.code(), c.code());
        assert!(!shader("").may_discard());
    }
}

#[test]
fn unsupported_conditions_and_shadowing_are_never_ignored() {
    let header = "#version 320 es\nprecision highp float;\n";
    for (from, to) in [
        ("<", "< ="),
        ("<", "==="),
        ("<", "!"),
        ("<cutoff", "<cutoff&&texel.r<cutoff"),
        ("<", "<<"),
        ("texel.a<", "texel.rg<"),
        ("cutoff)", "unknown)"),
        ("discard;", "discard;else discard;"),
        ("discard;", "{discard;discard;}"),
        ("discard;", "if(texel.b<cutoff)discard;"),
        ("discard;", "discard;else color=texel;"),
        ("if(texel.a<cutoff) ", "if() "),
        ("discard;", "return;"),
        ("vec4 texel", "vec2 texel"),
        ("vec4 texel", "vec4 source"),
        ("if(", "float cutoff=0.25;if("),
        ("if(", "float color=0.25;if("),
        ("if(", "float uv=0.25;if("),
        ("if(", "float texel=0.25;if("),
    ] {
        let text = format!("{header}{}", F.replace(from, to));
        assert_ne!(text, format!("{header}{F}"));
        assert!(compile_sampled_fragment(&text).is_err(), "{text}");
    }
    let vertex = format!(
        "{header}{}",
        V.replace("uv=coords;", "if(coords.x<0.5)discard;uv=coords;")
    );
    assert!(compile_uv_vertex(&vertex).is_err());
}

// Compare the decoded coverage of the actual probe expressions with its
// independently measured per-band masks. Fixed-function test failures are
// exercised by the software application, separately from these shader kills.
#[test]
fn packed_fragment_masks_match_the_sampled_software_reference() {
    let app = include_str!("../../../egl/tests/discard.c");
    let predicates: Vec<_> = app
        .split("FILTER(\"")
        .skip(1)
        .map(|s| s.split('"').next().unwrap())
        .collect();
    assert_eq!(predicates.len(), 8);
    let middle = 128f32 / 255.;
    let masks = [
        [0xdc, 0xdc, 0x98],
        [0xdc, 0x98, 0x98],
        [0x23, 0x67, 0x67],
        [0x23, 0x23, 0x67],
        [0xff, 0xbb, 0xff],
        [0x00, 0x44, 0x00],
        [0x00, 0x44, 0x00],
        [0x00, 0x44, 0x00],
    ];
    for header in [
        "#version 330 core\n",
        "#version 320 es\nprecision highp float;\n",
    ] {
        let vs = format!("{header}{V}");
        let vertex = compile_uv_vertex(&vs).unwrap();
        for (predicate, expected) in predicates.iter().zip(masks) {
            let source = format!(
                "{header}{}",
                F.replace("if(texel.a<cutoff) discard;", predicate)
            );
            let mut shader = compile_sampled_fragment(&source).unwrap();
            for staged in [false, true] {
                if staged {
                    shader.require_staged_discard();
                }
                let p = link(&vertex, &shader).unwrap();
                for (threshold, mask) in [middle.next_down(), middle, middle.next_up()]
                    .into_iter()
                    .zip(expected)
                {
                    let push = p.push(Stage::Fragment, [16; 2], &[threshold]).unwrap();
                    let mut actual = 0;
                    for (band, b) in [0u8, 127, 128, 129, 255, 127, 128, 129]
                        .into_iter()
                        .enumerate()
                    {
                        let alpha = f32::from(b) * (1.0 / 255.);
                        let rgba = [0.375, 0.25, 0.75, alpha];
                        let mut reads = 0;
                        let mut blends = 0;
                        let (output, coverage) = super::clauses::model_sample(
                            &p.code()[p.fragment_entry()..],
                            &push,
                            [[0.25, 0.625, 0., 1.]; 3],
                            |_, _| blends += 1,
                            |s, t| {
                                assert_eq!((s, t), (0.25, 0.625));
                                reads += 1;
                                rgba
                            },
                        );
                        assert_eq!(reads, 1);
                        let keep = mask & (1 << band) != 0;
                        assert_eq!(blends, i32::from(keep));
                        assert_eq!(output[0], keep.then_some(rgba));
                        assert_eq!(coverage, keep.then_some(alpha));
                        actual |= i32::from(output[0].is_some()) << band;
                    }
                    assert_eq!(actual, mask, "{predicate} at {threshold} staged={staged}");
                }
            }
        }
    }
}

#[test]
fn conditional_locals_cannot_use_control_or_reserved_names() {
    for header in [
        "#version 330 core\n",
        "#version 320 es\nprecision highp float;\n",
    ] {
        for name in [
            "continue",
            "inout",
            "if",
            "discard",
            "extern",
            "asm",
            "goto",
            "namespace",
            "class",
            "sizeof",
            "input",
            "output",
        ] {
            let text = format!(
                "{header}out vec4 c;void main(){{float {name}=0.5;if({name}<0.75)discard;c=vec4(1.0);}}"
            );
            assert!(compile_shader(Stage::Fragment, &text).is_err(), "{text}");
            let ok = text.replace(name, &format!("prefix_{name}"));
            if name != "if" && name != "discard" {
                compile_shader(Stage::Fragment, &ok).unwrap();
            }
        }
    }
}

#[test]
fn declaration_keywords_follow_the_language_version() {
    for (header, name, allowed) in [
        ("300 es", "precise", true),
        ("310 es", "precise", false),
        ("320 es", "precise", false),
        ("300 es", "packed", true),
        ("320 es", "row_major", true),
        ("330 core", "packed", false),
        ("330 core", "row_major", false),
        ("330 core", "sample", true),
        ("320 es", "sample", false),
    ] {
        let text = format!(
            "#version {header}\nprecision highp float;out vec4 c;void main(){{float {name}=0.5; if({name} < 0.75)discard;c=vec4(1.0);}}"
        );
        assert_eq!(
            compile_shader(Stage::Fragment, &text).is_ok(),
            allowed,
            "{text}"
        );
    }
}
