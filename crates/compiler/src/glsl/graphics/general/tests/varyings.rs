//! How much memory a vertex takes for what it hands to the pixels.
use super::*;
use g31_bifrost::triangle::{
    Numbers::{self, Floats, Halves, Words},
    Varying,
};

/// The vectors of a program whose fragment shader has the inputs `inputs`,
/// each one without `in`, and `body`.
fn stored(inputs: &[&str], body: &str) -> Vec<(Numbers, u8, u16)> {
    stored_beside(&[], inputs, body)
}

/// The same for a program that also captures some of them.
fn stored_beside(captured: &[&str], inputs: &[&str], body: &str) -> Vec<(Numbers, u8, u16)> {
    let mut vertex = String::from("#version 300 es\nin vec4 place;\n");
    let mut fragment = String::from(
        "#version 300 es\nprecision mediump float; uniform sampler2D tex; out vec4 color;\n",
    );
    let mut writes = String::new();
    for input in inputs {
        let words: Vec<_> = input.split(' ').collect();
        let [.., ty, name] = words[..] else {
            panic!("{input}")
        };
        let flat = if ty == "int" { "flat " } else { "" };
        fragment += &format!("{flat}in {input};\n");
        vertex += &format!("{flat}out {ty} {name};\n");
        writes += &match ty {
            "int" | "float" => format!("{name} = {ty}(place.x);\n"),
            "vec4" => format!("{name} = place;\n"),
            _ => format!("{name} = {ty}(place);\n"),
        };
    }
    vertex += &format!("void main() {{ {writes} gl_Position = place; }}");
    fragment += &format!("void main() {{ {body} }}");
    let vertex = compile_general_shader(Stage::Vertex, &vertex).unwrap();
    let fragment = compile_general_shader(Stage::Fragment, &fragment).unwrap();
    let program = match captured {
        [] => link(&vertex, &fragment),
        names => link_with_feedback(&vertex, Some(&fragment), 0, &[], 1, names, true),
    };
    let program = program.unwrap();
    let found = (0..program.interpolator_count()).map(|i| program.stored_varying(i));
    let found: Vec<Varying> = found.collect();
    let end = found
        .last()
        .map_or(0, |v| usize::from(v.offset) + v.bytes());
    assert_eq!(program.varying_bytes(), end);
    found
        .iter()
        .map(|v| (v.numbers, v.lanes, v.offset))
        .collect()
}

#[test]
fn the_medium_precision_takes_half_the_memory() {
    // That of the shader, one of its own, and none for the position in a texture.
    assert_eq!(
        stored(
            &["vec4 tint", "highp vec3 normal", "vec2 uv"],
            "color = texture(tex, uv) * tint + normal.xyzx;"
        ),
        [(Halves, 4, 0), (Floats, 3, 8), (Floats, 2, 20)]
    );
    // An odd number of halves leaves room before the next vector.
    assert_eq!(
        stored(&["vec3 tint", "highp vec4 all"], "color = all * tint.xyzx;"),
        [(Halves, 3, 0), (Floats, 4, 8)]
    );
    // Flat ones have the same bits in the pixels.
    assert_eq!(
        stored(&["int whole", "vec2 v"], "color = v.xyxy * float(whole);"),
        [(Words, 1, 0), (Halves, 2, 4)]
    );
}

#[test]
fn captures_leave_a_draw_the_same_numbers() {
    let inputs = ["vec4 tint", "vec3 normal"];
    let body = "color = tint + normal.xyzx;";
    assert_eq!(stored(&inputs, body), [(Halves, 4, 0), (Halves, 3, 8)]);
    let whole = [(Floats, 4, 0), (Floats, 3, 16)];
    for names in [&["tint"][..], &["normal"], &["gl_Position"]] {
        assert_eq!(stored_beside(names, &inputs, body), whole, "{names:?}");
    }
}

#[test]
fn a_position_in_a_texture_keeps_all_bits() {
    let body =
        |place: &str| format!("vec2 at = v; {place} color = texture(tex, at + 0.5 * a.x) * w;");
    for place in [
        "",
        "at *= 2.0;",
        // Through values that change in a loop, and through when it ends.
        "for (int i = 0; i < 9; i++) { at = at.yx * 0.7; if (at.x > 4.0) break; }",
        "for (float t = v.x; t < 9.0; t += 1.0) at.x += 0.25;",
        "if (v.x > 0.5) at = vec2(0.25);",
    ] {
        assert_eq!(
            stored(&["vec2 v", "vec2 a", "vec4 w"], &body(place)),
            [(Floats, 3, 0), (Halves, 4, 12)],
            "{place}"
        );
    }
}

#[test]
fn vectors_are_shared_where_that_saves_one() {
    // Two vectors either way.
    assert_eq!(
        stored(
            &["vec2 a", "highp vec2 b", "vec2 c", "highp vec2 d"],
            "color = a.xyxy + b.xyxy + c.xyxy + d.xyxy;"
        ),
        [(Halves, 4, 0), (Floats, 4, 8)]
    );
    // Here it would be one more.
    assert_eq!(
        stored(&["vec3 a", "highp float b"], "color = a.xyzx + b;"),
        [(Floats, 4, 0)]
    );
    // In this order they would take three.
    assert_eq!(
        stored(
            &["float a", "float b", "vec3 c", "vec3 d"],
            "color = c.xyzx + d.xyzx + a + b;"
        ),
        [(Halves, 4, 0), (Halves, 4, 8)]
    );
}

#[test]
fn lanes_that_no_pixel_reads_are_not_stored() {
    assert_eq!(
        stored(
            &["highp vec4 a", "highp vec4 b"],
            "color = a.xyxy + b.yyyy;"
        ),
        [(Floats, 4, 0)]
    );
    assert_eq!(
        stored(&["vec4 a", "vec4 b"], "color = a.zzzz;"),
        [(Halves, 3, 0)]
    );
    assert_eq!(stored(&["vec4 a"], "color = vec4(1.0);"), []);
}
