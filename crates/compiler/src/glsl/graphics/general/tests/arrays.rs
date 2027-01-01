//! Arrays whose elements are arrays, and values with many components.
use super::*;

const HEAD: &str = "#version 310 es
precision highp float;
precision highp int;
struct Cell { float a[2]; vec2 b; };
struct Large { mat4 one; mat4 many[3]; float grid[2][2]; };
layout(std140) uniform Block { float table[2][3]; Cell cells[2][2]; } block;
uniform int one;
uniform float grid[3][4];
uniform mat2 turns[2][2];
uniform Large large;
out vec4 color;
";

fn env() -> Env {
    let mut env = Env::default();
    let count = |first: usize, n: usize| -> Vec<u32> {
        let numbers = first..first + n;
        numbers.map(|v| (v as f32).to_bits()).collect()
    };
    env.named.insert("one", vec![1]);
    // Elements of a table take four words each, those of a cell twelve.
    env.named.insert("Block", count(0, 72));
    env.named.insert("grid", count(100, 12));
    env.named.insert("turns", count(200, 16));
    env.named.insert("large.one", count(300, 16));
    env.named.insert("large.many", count(320, 48));
    env.named.insert("large.grid", count(370, 4));
    env
}

#[track_caller]
fn gives(code: &str, expected: [f32; 4]) {
    let code = match code.contains("main") {
        true => code.to_owned(),
        false => format!("void main() {{ {code} }}"),
    };
    let found = outputs(Stage::Fragment, &format!("{HEAD}{code}"), &[env()]);
    assert_eq!(found, [Some(expected.to_vec())], "{code}");
}

#[test]
fn arrays_can_have_arrays_as_elements() {
    // The lengths behind a name come first.
    for declaration in [
        "float a[2][3];",
        "float[3] a[2];",
        "float[2][3] a;",
        "float a[2][3] = float[2][3](float[3](0.0, 0.0, 0.0), float[3](0.0, 0.0, 0.0));",
        "float a[][] = float[][](float[](0.0, 0.0, 0.0), float[](0.0, 0.0, 0.0));",
        "float[3] row = float[](0.0, 0.0, 0.0); float a[][3] = float[][3](row, row);",
    ] {
        gives(
            &format!(
                "{declaration}
                a[1][2] = 5.0; a[0] = float[3](1.0, 2.0, 3.0);
                color = vec4(a[1][2], a[0][1], float(a.length() * 10 + a[one].length()), a[1][0]);"
            ),
            [5., 2., 23., 0.],
        );
    }
    // Subscripts that are known at run time only, on both sides.
    gives(
        "int two = one + one; ivec2 a[3][4];
        for (int i = 0; i < 3; i++) for (int k = 0; k < 4; k++) a[i][k] = ivec2(i, k);
        a[two][one] += ivec2(10, 20); a[two][one].y++; a[one][two + one].x = 7;
        color = vec4(a[two][one], a[one][3]);",
        [12., 22., 7., 3.],
    );
    gives(
        "mat2 a[2][1][2]; a[one][0][one][one].x = 4.0; mat2 b[2][1][2] = a; b[0] = b[1];
        color = vec4(b[0][0][1][1].x, a[0][0][1][1].x, a == b, a[1] == b[0]);",
        [4., 0., 0., 1.],
    );
}

#[test]
fn functions_take_and_return_arrays_of_arrays() {
    gives(
        "float sum(const float[2] a[3]);
        float[3][2] fill(float start) {
            float[3][2] a;
            for (int i = 0; i < 3; i++) for (int k = 0; k < 2; k++) a[i][k] = start + float(i * 2 + k);
            return a;
        }
        void turn(inout float a[3][2], out float last[2]) { last = a[2]; a[2] = a[0]; a[0] = last; }
        void main() {
            float a[3][2] = fill(1.0); float last[2];
            turn(a, last);
            color = vec4(sum(a), last[1], a[0][0], fill(10.0)[one][one]);
        }
        float sum(const float a[3][2]) {
            float s = 0.0;
            for (int i = 0; i < a.length(); i++) for (int k = 0; k < a[i].length(); k++) s += a[i][k];
            return s;
        }",
        [21., 6., 5., 13.],
    );
}

#[test]
fn uniforms_can_be_arrays_of_arrays() {
    gives(
        "int two = one + one;
        color = vec4(grid[1][2], grid[two][one], grid[one].length(), turns[one][0][one].y);",
        [106., 109., 4., 211.],
    );
    gives(
        "float a[3][4] = grid; float row[4] = grid[one + one]; mat2 pair[2] = turns[1];
        color = vec4(a[2][3], row[one], pair[one][1][0], grid.length());",
        [111., 109., 214., 3.],
    );
    gives(
        "int two = one + one;
        color = vec4(block.table[1][2], block.table[one][two], block.cells[1][0].b.x,
            block.cells[one][one].a[one]);",
        [20., 20., 56., 64.],
    );
    gives(
        "float table[2][3] = block.table; Cell cells[2] = block.cells[one];
        color = vec4(table[one][1], cells[0].a[1], cells[1].b.y, block.cells[0] == cells);",
        [16., 52., 69., 0.],
    );
}

#[test]
fn a_value_can_have_many_components() {
    gives(
        "Large pick(Large l, float by) { l.many[1][2].z += by; l.grid[one][0] = by; return l; }
        void main() {
            Large a = large, b;
            b = pick(a, 0.5);
            Large list[2]; list[one] = b;
            color = vec4(b.many[1][2].z, list[1].grid[1][0], list[one].many[2][3].w, a == b);
        }",
        [346.5, 0.5, 367., 0.],
    );
}

#[test]
fn only_newer_languages_have_arrays_of_arrays() {
    let shader = |version: &str, code: &str| {
        let source = format!(
            "#version {version}\nprecision highp float; uniform int one;
            out vec4 color; void main() {{ {code} color = vec4(1.0); }}"
        );
        compile_general_shader(Stage::Fragment, &source).map(|_| ())
    };
    assert!(shader("310 es", "float a[2][3];").is_ok());
    assert!(shader("300 es", "float a[2][3];").is_err());
    assert!(shader("300 es", "float[2] a[3];").is_err());
    assert!(shader("300 es", "float[2] a;").is_ok());
    for wrong in [
        "float a[2][];",
        "float a[][2];",
        "float a[2][2] = float[2][2](float[2](1.0, 1.0));",
        "float a[2][2] = float[2][3](float[3](1.0, 1.0, 1.0), float[3](1.0, 1.0, 1.0));",
        "float a[][] = float[][](float[](1.0), float[](1.0, 1.0));",
        "float a[2][2]; a[0] = 1.0;",
        "float a[2][2]; a = float[2](1.0, 1.0);",
        "float a[2][2]; a[0].x = 1.0;",
        "float a[2][2][2][2][2][2][2][2][2];",
    ] {
        assert!(shader("310 es", wrong).is_err(), "{wrong}");
    }
}

#[test]
fn programs_have_the_innermost_arrays_as_uniforms() {
    let vertex = "#version 310 es
        layout(location = 5) uniform vec2 at[2][3]; uniform vec4 unused[2][2]; uniform int one;
        layout(location = 40) uniform float single[1];
        void main() { gl_Position = vec4(at[one][2], single[0], 1.0); }";
    let fragment = "#version 310 es
        precision highp float;
        layout(location = 5) uniform highp vec2 at[2][3];
        layout(location = 20) uniform sampler2D maps[2][2];
        out vec4 color;
        void main() { color = texture(maps[1][0], at[1][1]); }";
    let mut vertex = compile_general_shader(Stage::Vertex, vertex).unwrap();
    let mut fragment = compile_general_shader(Stage::Fragment, fragment).unwrap();
    vertex.enable_fast_opt();
    fragment.enable_fast_opt();
    let program = link(&vertex, &fragment).unwrap();
    let known: Vec<_> = program
        .public_uniforms()
        .iter()
        .map(|u| (&u.name[..], u.array, u.array_len, u.location))
        .collect();
    assert_eq!(
        known,
        [
            ("at[0]", true, 3, Some(5)),
            ("at[1]", true, 3, Some(8)),
            ("one", false, 1, None),
            ("single", true, 1, Some(40)),
        ]
    );
    let words: Vec<_> = program.uniforms()[..2].iter().map(|u| u.word).collect();
    assert_eq!(words[1] - words[0], 6);
    for index in 0..2 {
        assert!(program.uses_uniform(Stage::Vertex, index));
        assert!(program.uses_uniform(Stage::Fragment, index));
    }
    let samplers: Vec<_> = (0..program.sampler_count())
        .map(|i| program.sampler_at(i).unwrap())
        .collect();
    assert_eq!(samplers, ["maps[1][0]", "maps[1][1]"]);
}
