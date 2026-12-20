use g31_compiler::graphics::{Program, Stage, compile_general_shader, link};

fn program(src: &str, fast: bool) -> Program {
    let mut vs = compile_general_shader(Stage::Vertex, src).unwrap();
    let mut fs = compile_general_shader(
        Stage::Fragment,
        "#version 300 es\nprecision highp float; out vec4 c; void main(){ c = vec4(1.0); }",
    )
    .unwrap();
    if fast {
        vs.enable_fast_opt();
        fs.enable_fast_opt();
    }
    link(&vs, &fs).unwrap()
}

const TRANSFORM: &str = "#version 300 es
in vec4 unused;
in vec4 p;
uniform vec4 adjust;
void main() {
    float h = uintBitsToFloat((floatBitsToUint(p.w) + 8u) & 4294967280u);
    vec2 q = (p.xy + adjust.xy) * adjust.zw + vec2(0.25, -0.125);
    gl_Position = vec4(h * q.x, q.y * h, sin(p.z), h);
}";

#[test]
fn common_factor_and_bitcast_words_bound_both_axis_directions() {
    for fast in [false, true] {
        let p = program(TRANSFORM, fast);
        assert!(p.linear_pos3d().is_none() && p.affine_pos2d().is_none());
        let proof = p
            .tile_position()
            .expect("common positive homogeneous factor");
        assert_eq!(proof.attr, 0);
        let uniform = [0.5, -1., -0.25, 0.5];
        let vertices = [
            [0., 0., -2., 0.125],
            [1., 2., 2., 1.000001],
            [2., 1., 0., 1024.],
        ];
        let [x0, y0, x1, y1] = proof.ndc_bounds(&uniform, vertices.into_iter()).unwrap();
        assert!((-0.376..=-0.375).contains(&x0) && (-0.626..=-0.625).contains(&y0));
        assert!((0.125..=0.126).contains(&x1) && (0.375..=0.376).contains(&y1));
        assert!(
            proof
                .ndc_bounds(&uniform[..3], vertices.into_iter())
                .is_none()
        );
        assert!(proof.ndc_bounds(&uniform, std::iter::empty()).is_none());
        assert!(
            proof
                .ndc_bounds(&uniform, std::iter::repeat_n(vertices[0], 385))
                .is_none()
        );
        for bad in [
            0.,
            -0.,
            -1.,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            1. / 32768.,
            f32::NAN,
            f32::INFINITY,
            f32::from_bits(0x7f80_0001),
            f32::MAX,
        ] {
            let mut invalid = vertices;
            invalid[1][3] = bad;
            assert!(
                proof.ndc_bounds(&uniform, invalid.into_iter()).is_none(),
                "w={bad:?}"
            );
        }
        for bad in [f32::from_bits(1), f32::NAN, f32::NEG_INFINITY, f32::MAX] {
            let mut invalid = uniform;
            invalid[1] = bad;
            assert!(proof.ndc_bounds(&invalid, vertices.into_iter()).is_none());
            let mut invalid = vertices;
            invalid[0][0] = bad;
            assert!(proof.ndc_bounds(&uniform, invalid.into_iter()).is_none());
        }
        let huge = [1e10, 0., 1e10, 1.];
        assert!(proof.ndc_bounds(&huge, vertices.into_iter()).is_none());
    }
}

#[test]
fn no_proof_for_mismatched_factor_multiple_slots_or_data_dependent_xy() {
    for src in [
        TRANSFORM.replace("q.y * h", "q.y * p.w"),
        TRANSFORM.replace("p.xy", "unused.xy"),
        TRANSFORM.replace("p.xy", "sin(p.xy)"),
    ] {
        assert!(program(&src, true).tile_position().is_none());
    }
}

#[test]
fn positive_source_with_invalid_bitcast_result_never_narrows() {
    let source = TRANSFORM.replace("8u) & 4294967280u", "1073741824u) & 4294967280u");
    let p = program(&source, true);
    let valid_input = [[1., 2., -2., 1.]; 3];
    // Adding this exponent bias to 1.0 produces the bit pattern for infinity.
    assert!(
        p.tile_position()
            .unwrap()
            .ndc_bounds(&[0., 1., 2., 3.], valid_input.into_iter())
            .is_none()
    );
}

#[test]
fn displaced_attribute_and_fused_or_split_rounding_stay_inside() {
    let p = program(&TRANSFORM.replace("sin(p.z)", "unused.z"), true);
    let proof = p.tile_position().unwrap();
    assert_eq!(proof.attr, 1);
    for scale in [-4096_f32, -0.125, 0.125, 4096.] {
        let adjust = [3.25, -2048., scale, -scale];
        for epsilon in [0., 1e-6, -1e-6, 0.0002, -0.0002] {
            let vertices = [
                [-3.25 + epsilon, 2048. - epsilon, 0., 0.000123],
                [-3.25, 2048. + epsilon, 0., 0.999999],
                [-3.25 - epsilon, 2048., 0., 127.0001],
            ];
            let bounds = proof.ndc_bounds(&adjust, vertices.into_iter()).unwrap();
            for v in vertices {
                let h = f32::from_bits((v[3].to_bits() + 8) & !15);
                for (axis, offset) in [0.25, -0.125].into_iter().enumerate() {
                    let sum = v[axis] + adjust[axis];
                    let factor = adjust[axis + 2];
                    for q in [sum.mul_add(factor, offset), sum * factor + offset] {
                        let projected = f64::from((h * q) * h.recip());
                        assert!((bounds[axis]..=bounds[axis + 2]).contains(&projected));
                    }
                }
            }
        }
    }
}

#[test]
fn affine_coverage_requires_depth_inside_both_clip_planes() {
    let p = program(
        "#version 300 es\nin vec2 p; uniform float depth;
        void main() { gl_Position = vec4(p, depth, 1.0); }",
        true,
    );
    let affine = p.affine_pos2d().unwrap();
    for z in [-1., 0., 1.] {
        assert!(affine.z_in_clip(&[z]));
    }
    for z in [(-1f32).next_down(), 1f32.next_up(), f32::INFINITY, f32::NAN] {
        assert!(!affine.z_in_clip(&[z]));
    }
    assert!(!affine.z_in_clip(&[]));
}

#[test]
fn cpu_position_proofs_decline_when_the_vs_clamps_the_reciprocal() {
    let vs = "#version 300 es\nin vec2 p; uniform float w;
        void main() { gl_Position = vec4(p * w, 0.0, w); }";
    let literal = vs.replace("uniform float w;", "const float w = 0.0000152587890625;");
    let constant = program(&literal, true);
    // With w = 2^-16 an unbounded divide gives the full square, but the VS
    // caps the reciprocal at 2^15 and reaches only half the extent per axis.
    assert!(constant.affine_pos2d().is_none());
    let dynamic = program(vs, true);
    let transform = dynamic.linear_pos3d().unwrap();
    let corner = [1., -1., 0.];
    assert_eq!(transform.eval_ndc(corner, &[1. / 32768.]), Some(corner));
    for w in [1. / 65536., f32::MAX, f32::INFINITY] {
        assert!(transform.eval_ndc(corner, &[w]).is_none(), "w={w}");
    }
}

#[test]
fn packed_uv_lane_is_not_a_position_z_component() {
    use g31_compiler::graphics::{compile_sampled_fragment, compile_uv_vertex};
    let vs = compile_uv_vertex(
        "#version 300 es\nin vec2 p; in vec2 uv; out vec2 coord;
        void main() { coord = uv; gl_Position = vec4(p, uv.x, 1.0); }",
    )
    .unwrap();
    let fs = compile_sampled_fragment(
        "#version 300 es\nprecision highp float; in vec2 coord;
        uniform sampler2D tex; out vec4 c; void main() { c = texture(tex, coord); }",
    )
    .unwrap();
    let p = link(&vs, &fs).unwrap();
    assert_eq!(p.position_components(), 2);
    assert!(p.uv_attribute().is_some());
    assert!(p.affine_pos2d().is_none() && p.linear_pos3d().is_none());
}
