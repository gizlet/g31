//! What transform feedback takes from a vertex shader.
use super::*;
use blocks::Scalar;

const FRAGMENT: &str = "#version 300 es\nvoid main() {}";

fn capture(vertex: &str, names: &[&str], interleaved: bool) -> Result<Program> {
    let vertex = format!("#version 310 es\n{vertex}");
    let vertex = compile_general_shader(Stage::Vertex, &vertex).unwrap();
    let fragment = compile_general_shader(Stage::Fragment, FRAGMENT).unwrap();
    emit::VERSIONS.take();
    link_with_feedback(&vertex, Some(&fragment), 0, &[], 1, names, interleaved)
}

#[test]
fn outputs_have_the_names_that_the_language_gives_them() {
    let vertex = "struct S { vec4 a; float b[3]; mat2 c; };
        out S s; out vec2 v[3]; flat out uvec3 u; out mat3x2 m;
        out Block { vec3 inside; float list[2]; } instance; out Bare { vec2 loose; };
        void main() {
            s.a = vec4(1.0); s.c = mat2(1.0); u = uvec3(1u); m = mat3x2(1.0); loose = vec2(1.0);
            for (int i = 0; i < 3; i++) { s.b[i] = 1.0; v[i] = vec2(1.0); }
            instance.inside = vec3(1.0); instance.list[0] = instance.list[1] = 1.0;
        }";
    use Scalar::{Float, Uint};
    // The scalar, rows, columns and elements.
    for (name, expected) in [
        ("s.a", (Float, 4, 1, 1)),
        ("s.b", (Float, 1, 1, 3)),
        ("s.b[2]", (Float, 1, 1, 1)),
        ("s.c", (Float, 2, 2, 1)),
        ("v", (Float, 2, 1, 3)),
        ("v[1]", (Float, 2, 1, 1)),
        ("u", (Uint, 3, 1, 1)),
        ("m", (Float, 2, 3, 1)),
        ("Block.inside", (Float, 3, 1, 1)),
        ("Block.list", (Float, 1, 1, 2)),
        ("loose", (Float, 2, 1, 1)),
        ("gl_Position", (Float, 4, 1, 1)),
    ] {
        let program = capture(vertex, &[name], true).unwrap();
        let feedback = program.feedback().unwrap();
        let [v] = feedback.varyings() else {
            panic!("{name}")
        };
        assert_eq!((v.scalar, v.components, v.columns, v.size), expected);
        let words = u32::from(v.components) * u32::from(v.columns) * u32::from(v.size);
        assert_eq!(feedback.strides(), [4 * words], "{name}");
    }
    for name in [
        "s",
        "s.d",
        "s.b[3]",
        "s.b[",
        "s.b[+1]",
        "v[3]",
        "u[0]",
        "x",
        "instance.inside",
        "Bare.loose",
        "gl_PointSize",
        "",
    ] {
        assert!(capture(vertex, &[name], true).is_err(), "{name}");
    }
    assert!(capture(vertex, &["v", "v"], true).is_err());
}

#[test]
fn buffers_get_what_the_vertices_compute() {
    let vertex =
        "in vec4 a; uniform float k; uniform vec4 far[70]; out vec2 v[2]; flat out ivec3 w;
        out float unused; void main() {
            v[0] = a.xy * k; v[1] = a.zw + far[69].xy; w = ivec3(a.xyz);
            gl_Position = a * 2.0; gl_PointSize = a.x; unused = 7.0;
        }";
    let names = ["v", "w", "gl_Position", "gl_PointSize"];
    let program = capture(vertex, &names, true).unwrap();
    let versions = emit::VERSIONS.take();
    let feedback = program.feedback().unwrap();
    assert_eq!(feedback.strides(), [48]);
    let place = |o: &emit::FeedbackOutput| (o.buffer, o.offset, o.components);
    let places: Vec<_> = feedback.outputs().iter().map(place).collect();
    assert_eq!(places, [(0, 0, 4), (0, 16, 4), (0, 32, 4)]);
    // Uniforms that no pixel depends on are there nevertheless.
    assert_eq!(program.uniforms().len(), 2);

    let version = versions.last().unwrap();
    let mut uniforms = vec![0; program.uniform_words()];
    let word = |name: &str| {
        let found = program.uniforms().iter().find(|u| u.name == name);
        usize::from(found.unwrap().word)
    };
    uniforms[word("k")] = 3f32.to_bits();
    uniforms[word("far") + 4 * 69] = 10f32.to_bits();
    uniforms[word("far") + 4 * 69 + 1] = 20f32.to_bits();
    let start = machine::Start {
        attributes: vec![[1.5, 2.0, -4.0, 8.0]],
        uniforms: uniforms.clone(),
        noise: 0x3f51_7cc1,
        ..Default::default()
    };
    let push = machine::constants(&version.slots, &uniforms);
    let stored = machine::run_both(&version.ops, false, &push, &start).stored;
    let int = |v: i32| f32::from_bits(v as u32);
    assert_eq!(stored.len(), 3);
    assert_eq!(stored[&0], [4.5, 6.0, 6.0, 28.0]);
    let words = |v: [f32; 4]| v.map(f32::to_bits);
    assert_eq!(words(stored[&1]), words([int(1), int(2), int(-4), 3.0]));
    assert_eq!(stored[&2], [4.0, -8.0, 16.0, 1.5]);

    // Each one in a buffer of its own, which has a limit.
    let apart = capture(vertex, &["w", "gl_PointSize"], false).unwrap();
    assert_eq!(apart.feedback().unwrap().strides(), [12, 4]);
    assert!(capture(vertex, &["v", "far"], false).is_err());
    let long = "out vec4 many[17]; void main() { many[0] = vec4(1.0); }";
    assert!(capture(long, &["many"], true).is_err());
}
