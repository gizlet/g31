//! Hand-computed edge and point vectors for the decoded GPU program.
#[path = "../../bifrost/tests/polygon/decode.rs"]
mod decode;
use g31_compiler::polygon::{Layout, Params, compile};

type P = [f32; 4];
const TL: P = [-0.5, 0.5, 0., 1.];
const BL: P = [-0.5, -0.5, 0., 1.];
const BR: P = [0.5, -0.5, 0., 1.];
const TR: P = [0.5, 0.5, 0., 1.];
const DEAD: P = [0., 0., 2., 1.];

fn run(points: bool, triangle: [P; 3], params: Params) -> Vec<Vec<P>> {
    let layout = Layout {
        points,
        ..Default::default()
    };
    let kernel = compile(layout).unwrap();
    let result = decode::run(
        &kernel,
        triangle.as_flattened(),
        &params.uniforms().unwrap(),
    );
    result
        .as_chunks::<4>()
        .0
        .chunks_exact(layout.vertex_count() as usize)
        .map(<[_]>::to_vec)
        .collect()
}
#[test]
fn new_edge_connects_exit_to_entry_and_empty_slots_are_far_culled() {
    let tri = [[-2., 0., 0., 1.], [0., -0.5, 0., 1.], [0., 0.5, 0., 1.]];
    let lower = [-1., -0.25, 0., 1.];
    let upper = [-1., 0.25, 0., 1.];
    let lines = run(false, tri, Params::default());
    assert_eq!(lines.len(), 9);
    assert_eq!(lines[0], [lower, tri[1]]);
    assert_eq!(lines[1], [tri[1], tri[2]]);
    assert_eq!(lines[2], [tri[2], upper]);
    assert_eq!(lines[3], [upper, lower]);
    assert!(lines[4..].iter().all(|edge| edge == &[DEAD; 2]));
    let points = run(true, tri, Params::default());
    for (edge, point) in lines.iter().zip(points) {
        assert_eq!(point, [edge[0]])
    }
}
#[test]
fn all_six_canonical_planes_generate_their_complete_boundary_in_both_windings() {
    // Match the positions of the public 64x64 GL program. In particular
    // these expectations do not depend on llvmpipe generating a cut edge.
    for face in 0..6 {
        let sign = if face % 2 == 0 { -1. } else { 1. };
        let (a, b, c) = match face / 2 {
            0 => (
                [0., -0.734375, 0., 1.],
                [0., 0.765625, 0., 1.],
                [sign * 2., 0.015625, 0., 1.],
            ),
            1 => (
                [-0.734375, 0., 0., 1.],
                [0.765625, 0., 0., 1.],
                [0.015625, sign * 2., 0., 1.],
            ),
            _ => (
                [-0.734375, -0.734375, 0., 1.],
                [0.765625, -0.734375, 0., 1.],
                [0.015625, 0.765625, sign * 2., 1.],
            ),
        };
        for [a, b] in [[a, b], [b, a]] {
            let midpoint = |p: P| -> P { std::array::from_fn(|i| (p[i] + c[i]) * 0.5) };
            let (exit, entry) = (midpoint(b), midpoint(a));
            let edges = run(false, [a, b, c], Params::default());
            let points = run(true, [a, b, c], Params::default());
            assert_eq!(edges[0], [a, b]);
            assert_eq!(edges[1], [b, exit]);
            assert_eq!(edges[2], [entry, a]);
            for (i, edge) in edges.iter().enumerate().skip(3) {
                assert_eq!(
                    *edge,
                    if i == 3 + face {
                        [exit, entry]
                    } else {
                        [DEAD; 2]
                    }
                );
            }
            for (point, edge) in points.iter().zip(&edges) {
                assert_eq!(point, &[edge[0]]);
            }
        }
    }
}
#[test]
fn shared_diagonal_does_not_add_an_edge_or_a_point_after_clipping() {
    for points in [false, true] {
        let params = Params {
            edges: 5,
            ..Default::default()
        };
        let a = run(points, [BL, BR, TL], params);
        let b = run(points, [BR, TR, TL], Params { edges: 3, ..params });
        assert_eq!(a[1][0], DEAD);
        assert_eq!(b[2][0], DEAD);
        assert_eq!(a.iter().chain(&b).filter(|p| p[0] != DEAD).count(), 4);
        let off = |mut v: P| {
            v[0] -= 1.;
            v
        };
        let a = run(points, [off(BL), off(BR), off(TL)], params);
        let b = run(
            points,
            [off(BR), off(TR), off(TL)],
            Params { edges: 3, ..params },
        );
        let active = a
            .iter()
            .chain(&b)
            .filter(|p| p[0] != DEAD)
            .collect::<Vec<_>>();
        if points {
            assert_eq!(active.len(), 4, "{active:?}");
            assert!(!active.iter().any(|v| v[0] == [-1., 0., 0., 1.]));
        } else {
            // Each half of the cut runs along the left boundary; no
            // segment crosses the interior along the triangulation seam.
            assert_eq!(active.len(), 5, "{active:?}");
            assert!(
                active
                    .iter()
                    .all(|e| e[0][0] == e[1][0] || e[0][1] == e[1][1])
            );
        }
    }
}
#[test]
fn winding_is_tested_before_expansion_and_bias_uses_original_slope() {
    let mut params = Params {
        viewport: [64, 64],
        cull_back: true,
        ..Default::default()
    };
    let mut right = BR;
    right[2] = 0.5;
    let tri = [BL, right, TL];
    for points in [false, true] {
        let all = run(points, tri, params);
        assert_eq!(all[0][0], BL);
        assert!(
            run(points, [BL, TL, right], params)
                .iter()
                .all(|v| v[0] == DEAD)
        );
        assert!(
            run(
                points,
                tri,
                Params {
                    viewport: [0, 64],
                    ..params
                }
            )
            .iter()
            .all(|p| p[0] == DEAD)
        );
    }
    params.factor = 2.;
    params.units = 4.;
    let expect = 1. / 32. + 16. / 16777216.;
    let lines = run(false, tri, params);
    for (i, src) in tri.iter().enumerate() {
        assert_eq!(lines[i][0][2], src[2] + expect)
    }
    params.depth_range = [1., 0.];
    assert_eq!(run(true, tri, params)[1][0][2], expect - 0.5);
}

#[test]
fn flat_values_survive_clipped_provoking_corner_and_smooth_values_interpolate() {
    let l = Layout {
        varyings: 2,
        flat_mask: 2,
        point_size: true,
        clip_mask: 0x81,
        points: false,
    };
    let k = compile(l).unwrap();
    let mut data = Vec::new();
    for (v, x) in [BL, BR, TL].into_iter().zip([0., 1., 2.]) {
        data.extend(v);
        data.extend([x; 4]);
        data.extend([3. - x; 4]);
        data.extend([3. + 2. * x, 0., 0., 0.]);
        // Two coincident user planes. Only the first owns the cut.
        let d = if x == 0. { -1. } else { 1. };
        data.extend([d, d * 2., 0., 0.]);
    }
    for first in [false, true] {
        let p = Params {
            first_provoking: first,
            ..Default::default()
        };
        let output = decode::run(&k, &data, &p.uniforms().unwrap());
        let edges = output.as_chunks::<32>().0;
        let cut = edges[9];
        assert_eq!(cut[0..4], [-0.5, 0., 0., 1.]);
        assert_eq!(cut[16..20], [0., -0.5, 0., 1.]);
        assert_eq!((cut[4], cut[20]), (1., 0.5));
        assert_eq!((cut[12], cut[28]), (5., 4.));
        assert_eq!(cut[8..12], [if first { 3. } else { 1. }; 4]);
        assert_eq!(cut[24..28], cut[8..12]);
        assert_eq!(edges[10][..4], DEAD);
    }
}

#[test]
fn whole_triangle_and_independent_plane_rescaling_preserves_winding_and_all_edges() {
    let layout = Layout {
        clip_mask: 3,
        ..Default::default()
    };
    let k = compile(layout).unwrap();
    let p = Params {
        cull_back: true,
        ..Default::default()
    };
    let evaluate = |scale: f32, a: f32, d: f32| {
        let mut data = Vec::new();
        for (v, dist) in [
            ([-0.75, -0.75], [-a, d]),
            ([0.75, -0.75], [a, -d]),
            ([0., 0.75], [a, d]),
        ] {
            data.extend([
                scale * v[0],
                scale * v[1],
                0.,
                scale,
                dist[0],
                dist[1],
                0.,
                0.,
            ]);
        }
        let output = decode::run(&k, &data, &p.uniforms().unwrap());
        output
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| {
                if v[2] > v[3] {
                    None
                } else {
                    Some([v[0] / v[3], v[1] / v[3]])
                }
            })
            .collect::<Vec<_>>()
    };
    let expected = evaluate(1., 1., 1.);
    assert_eq!(expected.iter().flatten().count(), 8);
    for (scale, a, d) in [
        (1., 1e-25, 1e-25),
        (1., 2e38, 2e38),
        (1e-16, 1., 1.),
        (2e38, 1e-25, 2e38),
        (1., 1e-25, 0.2),
    ] {
        for (i, (actual, want)) in evaluate(scale, a, d).iter().zip(&expected).enumerate() {
            match (actual, want) {
                (Some(pos), Some(pt)) => {
                    assert!((pos[0] - pt[0]).abs() < 1e-5 && (pos[1] - pt[1]).abs() < 1e-5)
                }
                (None, None) => (),
                _ => panic!("scale {scale} plane {a} {d} vertex {i} {actual:?} vs {want:?}"),
            }
        }
    }
}

#[test]
fn zero_signed_area_is_back_facing_under_both_winding_conventions() {
    let vertices = [[-0.5, 0., 0., 1.], [0., 0., 0., 1.], [0.5, 0., 0., 1.]];
    for points in [true, false] {
        for front_ccw in [true, false] {
            for cull_front in [true, false] {
                let result = run(
                    points,
                    vertices,
                    Params {
                        front_ccw,
                        cull_back: !cull_front,
                        cull_front,
                        ..Default::default()
                    },
                );
                assert_eq!(
                    result.iter().filter(|e| e[0] != DEAD).count(),
                    if cull_front { 3 } else { 0 }
                );
            }
        }
    }
}
