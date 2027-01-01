//! Qualifiers in front of a type, in every order.
use super::*;

fn compiles(stage: Stage, code: &str) -> std::result::Result<(), String> {
    let shader = compile_general_shader(stage, code);
    shader.map(|_| ()).map_err(|e| e.to_string())
}

/// All orders of some words.
fn orders(words: &[&str]) -> Vec<Vec<String>> {
    if words.is_empty() {
        return vec![Vec::new()];
    }
    let mut all = Vec::new();
    for (i, word) in words.iter().enumerate() {
        let mut others = words.to_vec();
        others.remove(i);
        for mut order in orders(&others) {
            order.insert(0, word.to_string());
            all.push(order);
        }
    }
    all
}

#[test]
fn since_3_10_every_order_of_qualifiers_is_right() {
    let fragment = |declaration: &str, value: &str| {
        let code = format!(
            "#version 310 es
            precision mediump float; {declaration} layout(location = 0) out highp vec4 color;
            void main() {{ color = vec4({value}); }}"
        );
        compiles(Stage::Fragment, &code)
    };
    for (words, rest, value) in [
        (
            &["layout(location = 3)", "flat", "in", "highp"][..],
            "int x;",
            "x",
        ),
        (&["smooth", "centroid", "in", "lowp"], "vec2 x;", "x.xyxy"),
        (
            &["layout(location = 2)", "uniform", "highp"],
            "vec4 x;",
            "x",
        ),
        (
            &["layout(binding = 1)", "uniform", "lowp"],
            "sampler2D x;",
            "texture(x, vec2(0))",
        ),
        (&["const", "highp"], "float x = 1.0;", "x"),
        (
            &["layout(std140)", "layout(binding = 1)", "uniform"],
            "B { vec4 x; };",
            "x",
        ),
    ] {
        for order in orders(words) {
            let declaration = format!("{} {rest}", order.join(" "));
            assert_eq!(fragment(&declaration, value), Ok(()), "{declaration}");
        }
    }
    // Also in functions, and for their parameters.
    let body = |code: &str| {
        let code = format!("#version 310 es\nprecision mediump float; out vec4 color; {code}");
        compiles(Stage::Fragment, &code)
    };
    for order in orders(&["const", "in", "highp"]) {
        let words = order.join(" ");
        let code = format!(
            "float f({words} float a) {{ return a; }} void main() {{ color = vec4(f(1.0)); }}"
        );
        assert_eq!(body(&code), Ok(()), "{words}");
    }
    for words in ["const highp", "highp const"] {
        let code = format!("void main() {{ {words} float a = 1.0; color = vec4(a); }}");
        assert_eq!(body(&code), Ok(()), "{words}");
    }
    let vertex = |words: &[String]| {
        let words = words.join(" ");
        let code = format!(
            "#version 310 es
            {words} vec4 x; in vec4 p; void main() {{ x = p; gl_Position = p; }}"
        );
        compiles(Stage::Vertex, &code)
    };
    for order in orders(&["invariant", "smooth", "centroid", "out", "mediump"]) {
        assert_eq!(vertex(&order), Ok(()), "{order:?}");
    }
    for order in orders(&[
        "layout(std430, binding = 0)",
        "readonly",
        "restrict",
        "buffer",
    ]) {
        let words = order.join(" ");
        let code = format!(
            "#version 310 es
            layout(local_size_x = 1) in; {words} In {{ int x[]; }};
            layout(binding = 1) buffer Out {{ int y; }}; void main() {{ y = x[0]; }}"
        );
        assert_eq!(compiles(Stage::Compute, &code), Ok(()), "{words}");
    }
}

#[test]
fn before_3_10_there_is_one_order() {
    let refused = |version: &str, stage, code: &str| {
        let code = format!("#version {version}\nprecision mediump float; {code}");
        compiles(stage, &code).unwrap_err()
    };
    let main = "layout(location = 0) out vec4 color; void main() { color = vec4(x); }";
    for (words, ty) in [
        ("highp uniform", "float"),
        ("in highp flat", "float"),
        ("in smooth", "float"),
        ("smooth mediump in", "float"),
        ("highp const", "float x = 1.0; const float"),
    ] {
        let name = if ty.contains('=') { "y = 2.0" } else { "x" };
        let error = refused(
            "300 es",
            Stage::Fragment,
            &format!("{words} {ty} {name}; {main}"),
        );
        assert!(error.contains("wrong order"), "{words}: {error}");
    }
    let error = refused(
        "300 es",
        Stage::Vertex,
        "in vec4 p; smooth invariant out vec4 x; void main() { gl_Position = x = p; }",
    );
    assert!(error.contains("wrong order"), "{error}");
    // Functions that nothing calls count as well.
    let error = refused(
        "300 es",
        Stage::Fragment,
        "in float x; float f(in const float a) { return a; } out vec4 c; void main() { c = vec4(x); }",
    );
    assert!(error.contains("wrong order"), "{error}");
    for version in ["300 es", "310 es"] {
        let error = refused(
            version,
            Stage::Fragment,
            &format!("uniform highp lowp float x; {main}"),
        );
        assert!(error.contains("two qualifiers"), "{error}");
        let error = refused(
            version,
            Stage::Fragment,
            &format!("flat smooth in float x; {main}"),
        );
        assert!(error.contains("two qualifiers"), "{error}");
    }
}

#[test]
fn names_that_became_qualifiers_later_are_names() {
    let code = "#version 100
        precision mediump float; varying vec2 uv; uniform sampler2D buffer;
        vec4 layout(vec2 sample) { return texture2D(buffer, sample); }
        void main() { vec4 shared = layout(uv), smooth = shared; gl_FragColor = smooth; }";
    assert_eq!(compiles(Stage::Fragment, code), Ok(()));
    let code = "#version 300 es
        precision mediump float; uniform vec3 buffer; out vec4 color;
        float fma(float a, float b, float c) { return a * b + c; }
        void main() { color = vec4(fma(buffer.x, buffer.y, buffer.z)); }";
    assert_eq!(compiles(Stage::Fragment, code), Ok(()));
    for name in ["buffer", "shared", "smooth"] {
        let code = format!(
            "#version 310 es
            precision mediump float; uniform vec4 {name}; out vec4 color;
            void main() {{ color = {name}; }}"
        );
        assert!(compiles(Stage::Fragment, &code).is_err(), "{name}");
    }
}
