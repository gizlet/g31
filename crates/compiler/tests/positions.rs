//! The CPU follows the vertices of small draws.
use g31_compiler::graphics::{Program, Stage, compile_general_shader, link};

/// A program whose vertex shader has this in `main` and these declarations.
fn program(declared: &str, main: &str) -> Program {
    let source = format!(
        "#version 300 es\nprecision highp float; precision highp int;
        layout(location = 0) in vec2 p; {declared}\nvoid main() {{ {main} }}"
    );
    let mut vs = compile_general_shader(Stage::Vertex, &source).unwrap();
    let fs = "#version 300 es\nprecision highp float; out vec4 c; void main() { c = vec4(1.0); }";
    let mut fs = compile_general_shader(Stage::Fragment, fs).unwrap();
    vs.enable_fast_opt();
    fs.enable_fast_opt();
    link(&vs, &fs).unwrap()
}

/// The corners of a unit square in the first attribute, and the number of the vertex where
/// a program reads it.
fn bounds(program: &Program, uniforms: &[f32]) -> Option<[f32; 4]> {
    let attribute = |slot: u8, vertex: usize| {
        let of = &program.general_attributes()[usize::from(slot)];
        match of.name.as_str() {
            "p" => [(vertex & 1) as f32, (vertex >> 1) as f32, 0., 1.],
            _ => [vertex as f32, 0., 0., 1.],
        }
    };
    program.positions()?.bounds(uniforms, 4, attribute)
}

fn assert_near(found: Option<[f32; 4]>, expected: [f32; 4]) {
    let found = found.expect("the CPU can follow these");
    let near = |(a, b): (f32, f32)| (a - b).abs() < 1e-5;
    let same = found.into_iter().zip(expected).all(near);
    assert!(same, "{found:?} instead of {expected:?}");
}

#[test]
fn rectangles_from_uniforms_and_numbers() {
    let place = "gl_Position = vec4(q / vec2(320.0, 240.0) - 1.0, -0.5, 1.0);";
    let rect = [80., 120., 160., 60.];
    let expected = [-0.75, -0.5, -0.25, -0.25];
    for corner in [
        "p",
        "vec2(gl_VertexID & 1, gl_VertexID >> 1)",
        "vec2[4](vec2(0.0), vec2(1.0), vec2(0.0, 1.0), vec2(1.0, 0.0))[gl_VertexID]",
    ] {
        let main = format!("vec2 q = rect.xy + {corner} * rect.zw; {place}");
        let p = program("uniform vec4 rect;", &main);
        assert_near(bounds(&p, &rect), expected);
    }
    let corners = [80., 120., 240., 180., 240., 120., 80., 180.];
    let p = program(
        "uniform vec2 corners[4];",
        &format!("vec2 q = corners[gl_VertexID]; {place}"),
    );
    assert_near(bounds(&p, &corners), expected);
    let p = program(
        "layout(std140) uniform Rect { vec4 rect; };",
        &format!("vec2 q = rect.xy + p * rect.zw; {place}"),
    );
    assert_near(bounds(&p, &rect), expected);
}

#[test]
fn turned_and_far_away() {
    let p = program(
        "uniform mat4 view;",
        "gl_Position = view * vec4(p, 0.0, 1.0);",
    );
    // Columns: an eighth of a turn, half as large, and twice as far away.
    let s = 0.5f32.sqrt();
    let view = [s, s, 0., 0., -s, s, 0., 0., 0., 0., 1., 0., 0.5, 0., 0., 2.];
    let far = (2. * s).midpoint(0.);
    assert_near(bounds(&p, &view), [(0.5 - s) / 2., 0., (0.5 + s) / 2., far]);
    let p = program(
        "uniform float turn;",
        "gl_Position = vec4(p.x * cos(turn) - p.y * sin(turn), p.x * sin(turn) + p.y * cos(turn), 0.0, 1.0);",
    );
    assert_near(
        bounds(&p, &[std::f32::consts::FRAC_PI_2]),
        [-1., 0., 0., 1.],
    );
}

#[test]
fn what_the_cpu_cannot_follow() {
    // Behind the eye, or not a number.
    let p = program("uniform float w;", "gl_Position = vec4(p, 0.0, w);");
    assert!(bounds(&p, &[1.]).is_some());
    for w in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(bounds(&p, &[w]).is_none(), "{w}");
    }
    assert!(bounds(&p, &[]).is_none());
    // Texels, and the number of an instance.
    for (declared, main) in [
        (
            "uniform sampler2D t;",
            "gl_Position = vec4(p, 0.0, 1.0) + textureLod(t, p, 0.0);",
        ),
        (
            "",
            "gl_Position = vec4(p + float(gl_InstanceID), 0.0, 1.0);",
        ),
        (
            "uniform int n;",
            "vec2 q = p; for (int i = 0; i < n; i++) q *= 2.0; gl_Position = vec4(q, 0.0, 1.0);",
        ),
    ] {
        assert!(program(declared, main).positions().is_none(), "{main}");
    }
    // Other outputs can have anything.
    let p = program(
        "uniform sampler2D t; out vec4 v;",
        "v = texture(t, p); gl_Position = vec4(p, v.x, 1.0);",
    );
    assert_near(bounds(&p, &[]), [0., 0., 1., 1.]);
}
