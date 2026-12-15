//! Independent reference for the post-vertex boundary kernels. Repeatedly
//! clip an ordered f64 polygon, project it for face and depth comparisons,
//! then match the directed segments produced by the decoded GPU program.
#[path = "../../bifrost/tests/polygon/decode.rs"]
mod decode;
use g31_compiler::polygon::{Layout, Params, compile};

// A homogeneous position, two vec4 interpolants, a point-size slot, and
// eight user clip distances. The oracle carries *all* values through each
// clipping step. Flat values are substituted only after clipping.
type Vertex = [f64; 24];
type Triangle = [Vertex; 3];

fn clip(mut polygon: Vec<Vertex>, planes: usize) -> Vec<Vertex> {
    for plane in 0..planes {
        let Some(&last) = polygon.last() else {
            break;
        };
        let distance = |v: &Vertex| match plane {
            0 => v[3] - v[2],
            1 => v[3] + v[2],
            2 => v[3] - v[1],
            3 => v[3] + v[1],
            4 => v[3] - v[0],
            5 => v[3] + v[0],
            i => v[16 + i - 6],
        };
        let mut prev = last;
        let mut result = Vec::new();
        for vertex in polygon {
            let a = distance(&prev);
            let b = distance(&vertex);
            if a * b < 0. {
                let intersection = std::array::from_fn(|i| (b * prev[i] - a * vertex[i]) / (b - a));
                result.push(intersection);
            }
            if b >= 0. {
                result.push(vertex);
            }
            prev = vertex;
        }
        polygon = result;
    }
    polygon
}

fn reference(input: &Triangle, layout: Layout, p: Params) -> Vec<Vertex> {
    let mut ring = clip(input.to_vec(), 6 + layout.clip_mask.count_ones() as usize);
    if ring.len() < 3 {
        return vec![];
    }
    let [near, far] = p.depth_range.map(f64::from);
    let screen = |v: &Vertex| {
        assert!(v[3] > 0.);
        [
            (v[0] / v[3] + 1.) * f64::from(p.viewport[0]) / 2.,
            (v[1] / v[3] + 1.) * f64::from(p.viewport[1]) / 2.,
            (v[2] / v[3] + 1.) * (far - near) / 2. + near,
        ]
    };
    let origin = screen(&ring[0]);
    let delta = |v: &Vertex| {
        let q = screen(v);
        [q[0] - origin[0], q[1] - origin[1], q[2] - origin[2]]
    };
    // Use the largest fan triangle to reduce cancellation near cut corners.
    let (area, slope) = ring[1..]
        .windows(2)
        .map(|edge| {
            let [x, y, z] = delta(&edge[0]);
            let [u, v, w] = delta(&edge[1]);
            let det = x * v - y * u;
            let dx = (z * v - y * w) / det;
            let dy = (x * w - z * u) / det;
            (det, dx.abs().max(dy.abs()))
        })
        .max_by(|a, b| a.0.abs().total_cmp(&b.0.abs()))
        .unwrap();
    assert_ne!(area, 0.);
    let culled = if (area > 0.) == p.front_ccw {
        p.cull_front
    } else {
        p.cull_back
    };
    if culled {
        return vec![];
    }
    let offset = slope * f64::from(p.factor) + f64::from(p.units) / 8388608.;
    let provoking = &input[if p.first_provoking { 0 } else { 2 }];
    for vertex in &mut ring {
        vertex[2] = ((screen(vertex)[2] + offset).clamp(0., 1.) * 2. - 1.) * vertex[3];
        for i in 0..2 {
            if layout.flat_mask & (1 << i) != 0 {
                let at = 4 + i * 4;
                vertex[at..at + 4].copy_from_slice(&provoking[at..at + 4]);
            }
        }
    }
    ring
}

fn check(layout: Layout, params: Params, cases: &[Triangle]) -> usize {
    assert!(layout.point_size && layout.varyings == 2);
    let program = compile(layout).unwrap();
    let uniforms = params.uniforms().unwrap();
    let words = (layout.raw_stride() / 4) as usize;
    let packed: Vec<_> = cases
        .iter()
        .flatten()
        .flat_map(|v| v[..words].iter().map(|&x| x as f32))
        .collect();
    let output = decode::run(&program, &packed, &uniforms);
    let step = layout.vertex_count() as usize * 16;
    let group = step * layout.slots() as usize;
    assert_eq!(output.len(), cases.len() * group);
    let mut visible = 0;
    for (case, rows) in cases.iter().zip(output.chunks_exact(group)) {
        let ring = reference(case, layout, params);
        let mut edges: Vec<_> = (0..ring.len()).collect();
        let corners = case.map(|v| [v[0], v[1], v[2], v[3]]);
        for (lane, item) in rows.chunks_exact(step).enumerate() {
            if item[..4] == [0., 0., 2., 1.] {
                for v in item.as_chunks::<16>().0 {
                    assert_eq!(v[..4], [0., 0., 2., 1.]);
                    assert_eq!(v[4..12], [0.; 8]);
                    assert_eq!(v[12..], [1., 0., 0., 0.]);
                }
                continue;
            }
            assert!(item.iter().all(|n| n.is_finite()));
            let error = |i: usize| {
                let mut diff = 0f64;
                for (j, actual) in item.as_chunks::<16>().0.iter().enumerate() {
                    let expected = &ring[(i + j) % ring.len()];
                    for (v, want) in actual.iter().zip(expected) {
                        diff = diff.max((f64::from(*v) - want).abs());
                    }
                }
                diff
            };
            let Some((index, &edge)) = edges
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| error(**a).total_cmp(&error(**b)))
            else {
                panic!("extra edge {lane} for {layout:?} {params:?}, {corners:?} => {item:?}");
            };
            assert!(
                error(edge) < 0.0002,
                "edge {lane}, {layout:?} {params:?}, {corners:?}, error {}: {item:?} vs {:?} -> {:?}",
                error(edge),
                &ring[edge][..16],
                &ring[(edge + 1) % ring.len()][..16]
            );
            edges.swap_remove(index);
        }
        assert!(
            edges.is_empty(),
            "missing edges {edges:?} for {layout:?} {params:?}, {corners:?}"
        );
        visible += ring.len();
    }
    visible
}

fn triangle(points: [[f32; 4]; 3], mut user: impl FnMut(usize, usize) -> f32) -> Triangle {
    std::array::from_fn(|corner| {
        let mut v = [0f64; 24];
        v[..4].copy_from_slice(&points[corner].map(f64::from));
        let k = corner as f64;
        v[4..13].copy_from_slice(&[
            k,
            -k,
            1. - k,
            0.5 * k,
            1. + k,
            3. - k,
            -1. - k,
            1.,
            2. + 3. * k,
        ]);
        for i in 0..8 {
            v[16 + i] = f64::from(user(corner, i));
        }
        v
    })
}

#[test]
fn canonical_and_eight_user_planes_create_a_closed_twelve_sided_boundary() {
    let p = [[-4., -3., 0., 1.], [4., -3., 0., 1.], [0., 5., 0., 1.]];
    let input = triangle(p, |i, j| {
        let phi = std::f32::consts::PI * (0.125 + 0.25 * j as f32);
        0.98 - phi.cos() * p[i][0] - phi.sin() * p[i][1]
    });
    for points in [false, true] {
        let layout = Layout {
            varyings: 2,
            clip_mask: 255,
            point_size: true,
            flat_mask: 2,
            points,
        };
        let visible = check(layout, Params::default(), &[input]);
        assert_eq!(visible, 12);
    }
}

#[test]
fn random_homogeneous_cuts_match_directed_vertices_interpolation_and_depth() {
    let mut seed = 0x6a53_ed27u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 8388608. - 1.
    };
    let mut cases = Vec::new();
    for i in 0..36 {
        let mut p = std::array::from_fn(|_| {
            [
                1.9 * sample(),
                1.9 * sample(),
                1.3 * sample(),
                1. + sample() * 0.6,
            ]
        });
        if i % 3 == 0 {
            p[0][3] = 0.;
        }
        if i % 3 == 1 {
            p[1][3] = -0.35;
        }
        cases.push(triangle(p, |_, _| 0.54 + sample()));
    }
    for (clip_mask, flat_mask) in [(0, 1), (0x52, 2), (0xff, 0)] {
        for points in [false, true] {
            let layout = Layout {
                varyings: 2,
                clip_mask,
                point_size: true,
                flat_mask,
                points,
            };
            let base = Params {
                viewport: [173, 251],
                depth_range: [0.85, 0.125],
                factor: -0.875,
                units: 64.,
                first_provoking: points,
                ..Default::default()
            };
            let all = check(layout, base, &cases);
            let front = check(
                layout,
                Params {
                    front_ccw: false,
                    cull_back: true,
                    ..base
                },
                &cases,
            );
            let back = check(
                layout,
                Params {
                    front_ccw: false,
                    cull_front: true,
                    ..base
                },
                &cases,
            );
            assert!(front > 0 && back > 0);
            assert_eq!(front + back, all);
        }
    }
}
