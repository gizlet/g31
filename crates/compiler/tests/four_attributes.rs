//! Exercise reordered smooth interfaces and four distinct physical loads.
use g31_compiler::graphics::{Stage, compile_shader, link};
#[path = "graphics/clauses.rs"]
mod clauses;

const VS: &str = include_str!("shaders/four.vert");
const FS: &str = include_str!("shaders/four.frag");

#[test]
fn independently_sourced_mesh_attributes_and_packed_smooth_outputs() {
    let vs = compile_shader(Stage::Vertex, VS).unwrap();
    let fs = compile_shader(Stage::Fragment, FS).unwrap();
    let program = link(&vs, &fs).unwrap();
    assert_eq!(program.interpolator_count(), 1);
    let attrs = program.four_attributes().unwrap();
    assert_eq!(
        attrs
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>(),
        ["point", "axis", "offsetScale", "pigment"]
    );
    let mut data = vec![0.; program.uniform_words()];
    let sky = [0.2, 0.3, 0.4, 1.];
    let (v, f) = program.code().split_at(program.fragment_entry());
    for angle in [-1.57, 0., 2.5, 5.8] {
        for uniform in program.uniforms() {
            let i = uniform.word as usize;
            match uniform.name.as_str() {
                "transform" => {
                    for j in 0..4 {
                        data[i + 5 * j] = 1.;
                    }
                }
                "phase" => data[i] = angle,
                "observer" => data[i + 3] = 0.4,
                "sky" => data[i..i + 4].copy_from_slice(&sky),
                x => panic!("unexpected uniform {x}"),
            }
        }
        let push = program.push(Stage::Vertex, [640, 480], &data).unwrap();
        let fpush = program.push(Stage::Fragment, [640, 480], &data).unwrap();
        for instance in 0..68 {
            let k = instance as f32 / 68.;
            let (s, c) = (angle + k).sin_cos();
            let [x, y, z] = [c * 0.25 + s * 0.5 + k, -0.25, c * 0.5 - s * 0.25];
            let light = ((c - 3. * s) / 14f32.sqrt()).max(0.);
            let power = 0.25 + 0.75 * light;
            let haze = (x * x + y * y + z * z).sqrt() * 0.4;
            let input = [
                [0.5, -0.5, 1., 1.],
                [1., 0., 0., 1.],
                [k, 0., 0., 0.5],
                [0.7, 0.6, 0.2, k],
            ];
            let (out, _) = clauses::model_exports(v, &push, input, |_, _| {});
            let measured = out[1].unwrap();
            let compare = |a: [f32; 4], b: [f32; 4], epsilon: f32| {
                assert!(
                    a.iter().zip(b).all(|(x, y)| (x - y).abs() < epsilon),
                    "{a:?} vs {b:?}"
                );
            };
            compare(
                out[0].unwrap(),
                [(x + 1.) * 320., (y + 1.) * 240., 0.5 * z + 0.5, 1.],
                0.001,
            );
            // The fragment shader names the scalar first, so it occupies
            // lane zero, independently of the vertex declaration order.
            compare(
                measured,
                [haze, power * 0.7, power * 0.6, power * 0.2],
                1e-5,
            );
            let color = clauses::model(f, &fpush, measured)[0].unwrap();
            let expected = std::array::from_fn(|i| {
                if i == 3 {
                    1.
                } else {
                    input[3][i] * power * (1. - haze) + haze * sky[i]
                }
            });
            compare(color, expected, 1e-5);
        }
    }
}
#[test]
fn overlapping_or_mismatched_four_input_interfaces_are_rejected() {
    let vertex = compile_shader(Stage::Vertex, VS).unwrap();
    for bad in [
        VS.replace("in vec3", "layout(location=4) in vec3"),
        VS.replace("vec3 axis", "vec2 axis"),
    ] {
        assert!(compile_shader(Stage::Vertex, &bad).is_err());
    }
    for bad in [
        FS.replace("haze", "fog"),
        FS.replace("in float", "flat in float"),
        FS.replace("in vec3 tint", "in vec2 tint"),
    ] {
        if let Ok(fs) = compile_shader(Stage::Fragment, &bad) {
            assert!(link(&vertex, &fs).is_err());
        }
    }
}
