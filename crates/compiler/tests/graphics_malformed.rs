//! Deterministic parser and linker stress tests. No hardware or external
//! compiler is required. Every accepted mutation must have a bounded,
//! reproducible executable and every diagnostic must refer to the input.
use g31_compiler::{
    glsl::Diagnostic,
    graphics::{
        Program, Shader, Stage, compile_sampled_fragment, compile_shader, compile_uv_vertex, link,
    },
};

const XYZ: &str = include_str!("shaders/position3.vert");
const TINT: &str = include_str!("shaders/position3.frag");
const COLORED: &str = include_str!("shaders/colored.vert");
const SAMPLED: &str = include_str!("shaders/colored.frag");
const PRECISION: &str = "#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif";

fn parse(stage: Stage, source: &str) -> Result<Shader<'_>, Diagnostic> {
    let result = match stage {
        Stage::Vertex => compile_uv_vertex(source),
        Stage::Fragment => compile_sampled_fragment(source),
    };
    let plain = compile_shader(stage, source);
    for parsed in [&plain, &result] {
        if let Err(d) = parsed {
            let lines = source.bytes().filter(|&c| c == b'\n').count() + 1;
            assert!((1..=lines).contains(&d.line), "{d}: {source:?}");
        }
    }
    plain.or(result)
}

fn check(program: &Program) {
    let words = program.uniform_words();
    assert!(words <= 112);
    for uniform in program.uniforms() {
        assert!(usize::from(uniform.word) + usize::from(uniform.components) <= words);
    }
    let values = vec![0.25; words];
    for stage in [Stage::Vertex, Stage::Fragment] {
        let push = program.push(stage, [16, 32], &values).unwrap();
        assert!(push.len() <= 64 && push.len().is_multiple_of(2));
    }
    let (vs, fs) = program.code().split_at(program.fragment_entry());
    for stage in [vs, fs] {
        assert!(stage.len().is_multiple_of(16));
        assert!((128..=4096 * 16 + 112).contains(&stage.len()));
        assert_eq!(&stage[stage.len() - 112..], &[0; 112]);
    }
    for slot in program.attribute_locations().into_iter().flatten() {
        assert!(slot < 16);
    }
    if program.color_attribute().is_some() {
        assert_eq!(program.position_components(), 3);
        assert!(program.uv_attribute().is_some() && program.sampler().is_some());
        assert_eq!(program.interpolator_count(), 2);
    }
}

#[test]
fn every_truncated_interface_and_precision_branch_is_bounded() {
    let guarded = SAMPLED.replace("precision mediump float;", PRECISION);
    for (stage, source) in [
        (Stage::Vertex, XYZ),
        (Stage::Vertex, COLORED),
        (Stage::Fragment, SAMPLED),
        (Stage::Fragment, &guarded),
    ] {
        parse(stage, source).unwrap();
        for (i, _) in source.trim_end().char_indices() {
            assert!(parse(stage, &source[..i]).is_err(), "{stage:?} at {i}");
        }
    }
    // EOF may share a line with the closing directive.
    let suffix = format!("{guarded}#ifdef GL_FRAGMENT_PRECISION_HIGH\n#else\nignored\n#endif");
    parse(Stage::Fragment, &suffix).unwrap();
    for token in [
        "#unknown",
        "#else",
        "#endif",
        "#ifdef",
        "#ifdef GL_FRAGMENT_PRECISION_HIGH",
    ] {
        assert!(parse(Stage::Fragment, &format!("{guarded}{token}")).is_err());
    }
}

#[test]
fn exercise_expression_token_and_graph_budgets() {
    let expression = "texelColor*colDiffuse*fragColor";
    let nested = |n| {
        SAMPLED.replace(
            expression,
            &format!("{}{}{}", "(".repeat(n), expression, ")".repeat(n)),
        )
    };
    parse(Stage::Fragment, &nested(16)).unwrap();
    assert!(parse(Stage::Fragment, &nested(256)).is_err());
    for excessive in [
        format!("{}{}", " ".repeat(1024 * 1024), SAMPLED),
        format!("{}{}", ";".repeat(128 * 1024), SAMPLED),
        SAMPLED.replace("fragColor", &"a".repeat(1025)),
        SAMPLED.replace(
            expression,
            &format!("{}fragColor", "texelColor*".repeat(1050)),
        ),
        SAMPLED.replace(expression, &format!("{}texelColor", "- ".repeat(150))),
        SAMPLED.replace(expression, "texelColor.xyzwx"),
        SAMPLED.replace(expression, "vec4(texelColor.x,texelColor.xy)"),
        SAMPLED.replace("fragColor;", "fragColor; /*"),
    ] {
        assert!(parse(Stage::Fragment, &excessive).is_err());
    }
    let chain = XYZ.replace("mvp *", &"mvp * ".repeat(45));
    assert!(parse(Stage::Vertex, &chain).is_err());
    for location in ["16", "256", "4294967295", "4294967296", "01", "-1"] {
        let invalid = XYZ.replace("in vec3", &format!("layout(location={location}) in vec3"));
        assert!(parse(Stage::Vertex, &invalid).is_err());
    }
}

#[test]
fn bounded_mutations_of_real_vertex_and_fragment_pairs() {
    let guarded = SAMPLED.replace("precision mediump float;", PRECISION);
    let mut seed = 0x4752_4150_u32;
    let mut draw = |max: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % max
    };
    let replacements = [
        "",
        " ",
        "/*comment*/",
        "//",
        "/*",
        "*/",
        "\0",
        "λ",
        "{",
        "]",
        ";\n",
        "1.0",
        "vec2",
        "vec3",
        "vec4",
        "mat4",
        "sampler2D",
        "color",
        "fragColor",
        "texture2D",
        "uniform",
        ".xy",
        ".rgba",
        ".xyzwx",
        "=-",
        "*",
        "9999999999999",
        "#",
        "#endif",
        "\n#else\n",
        "\n#ifdef GL_FRAGMENT_PRECISION_HIGH\n",
        "highp ",
        "layout(location=15) ",
    ];
    for (vertex, fragment) in [(XYZ, TINT), (COLORED, SAMPLED), (COLORED, guarded.as_str())] {
        let mut linked = 0;
        let mut rejected = 0;
        for _ in 0..768 {
            let mutate_vs = draw(2) == 0;
            let mut source = if mutate_vs { vertex } else { fragment }.to_owned();
            let at = draw(source.len() + 1);
            let end = (at + draw(9)).min(source.len());
            source.replace_range(at..end, replacements[draw(replacements.len())]);
            let (v, f) = if mutate_vs {
                (source.as_str(), fragment)
            } else {
                (vertex, source.as_str())
            };
            let program = || {
                let vs = parse(Stage::Vertex, v)?;
                let fs = parse(Stage::Fragment, f)?;
                link(&vs, &fs)
            };
            match program() {
                Ok(p) => {
                    linked += 1;
                    check(&p);
                    assert_eq!(p.code(), program().unwrap().code());
                }
                Err(_) => rejected += 1,
            }
        }
        assert!(linked > 0 && rejected > linked);
    }
}
