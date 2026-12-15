//! GLES 3.2 §11.2.2. Execute the generated v7 tuples with an independent
//! decoder. Check a patch as an oriented mesh so triangle order and the
//! choice of legal diagonals do not enter the reference.
#[path = "../../bifrost/tests/polygon/decode.rs"]
mod decode;

use Domain::*;
use Spacing::*;
use g31_compiler::{
    glsl::tessellation::{Domain, Mode, Spacing},
    tessellation::{slots, topology},
};
use std::collections::BTreeSet;

type Levels = [f32; 6];
type Key = [u32; 3];
type Faces = Vec<Vec<Key>>;

fn coords(k: Key) -> [f32; 3] {
    k.map(f32::from_bits)
}

fn segments(level: f32, spacing: Spacing) -> usize {
    let n = level.ceil().clamp(1., 64.) as usize;
    match spacing {
        Equal => n,
        Even => n.next_multiple_of(2),
        Odd => (n | 1).min(63),
    }
}

fn outer(mode: Mode) -> usize {
    match mode.domain {
        Triangles => 3,
        Quads => 4,
        Isolines => 2,
    }
}

fn width(mode: Mode) -> usize {
    if mode.points {
        1
    } else if mode.domain == Isolines {
        2
    } else {
        3
    }
}

// Euler's formula on a disk gives F = B + 2*I - 2, independent of
// triangulation. Count inner vertices directly on the grid or rings.
fn counts(mode: Mode, l: Levels) -> (usize, usize) {
    if l[..outer(mode)].iter().any(|x| x.is_nan() || *x <= 0.) {
        return (0, 0);
    }
    let n = |i| segments(l[i], mode.spacing);
    if mode.domain == Isolines {
        let rows = segments(l[0], Equal);
        return (rows * (n(1) + 1), rows * n(1));
    }
    let boundary = (0..outer(mode)).map(n).sum::<usize>();
    let trivial = boundary == outer(mode) && n(4) == 1 && (mode.domain == Triangles || n(5) == 1);
    let promote = |i| n(i).max(if mode.spacing == Odd { 3 } else { 2 });
    let interior = if trivial {
        0
    } else if mode.domain == Quads {
        (promote(4) - 1) * (promote(5) - 1)
    } else {
        let mut remaining = promote(4);
        let mut total = 0;
        while remaining > 2 {
            remaining -= 2;
            total += 3 * remaining;
        }
        total + usize::from(remaining == 2)
    };
    (boundary + interior, boundary + 2 * interior - 2)
}

// Use different non-sequential IDs to catch an accidental load by
// physical workgroup and check every slot, including inactive padding.
fn generate(mode: Mode, limit: u32, levels: &[Levels]) -> Vec<Faces> {
    let kernel = topology(mode, limit).unwrap();
    let count = slots(mode, limit).unwrap();
    assert_eq!(kernel.input_stride(), 48);
    assert_eq!(kernel.output_stride(), 64);
    assert_eq!(kernel.local() * kernel.groups_per_record(), count);
    let id = |i: usize| (13579 + 37 * i) as f32;
    let mut packets = Vec::new();
    for (i, l) in levels.iter().enumerate() {
        packets.extend([2., -3., 0.25, 1.]);
        packets.extend(*l);
        packets.extend([id(i), 0.]);
    }
    let all = decode::run(&kernel, &packets, &[]);
    assert_eq!(all.len(), levels.len() * count as usize * 16);
    let w = width(mode);
    let mut patches = Vec::new();
    for (patch, data) in all.chunks_exact(16 * count as usize).enumerate() {
        let mut faces = Vec::new();
        for (i, s) in data.as_chunks::<16>().0.iter().enumerate() {
            assert_eq!(s[2..4], [id(patch), i as f32]);
            if s[1] == 0. {
                assert_eq!(s[0], 0.);
                continue;
            }
            assert_eq!(s[..2], [w as f32, 1.]);
            let mut face = Vec::new();
            for row in s[4..4 + 4 * w].as_chunks::<4>().0 {
                let &[u, v, t, d] = row;
                let p = [u, v, t];
                assert_eq!(d, 1.);
                assert!(
                    p.iter().all(|x| (0.0..=1.0).contains(x)),
                    "{mode:?} {:?} slot {i}: {p:?}",
                    levels[patch]
                );
                if mode.domain == Triangles {
                    assert!((u + v + t - 1.).abs() < 1e-6);
                } else {
                    assert_eq!(t, 0.)
                }
                face.push(p.map(f32::to_bits));
            }
            faces.push(face);
        }
        let (points, cells) = counts(mode, levels[patch]);
        assert_eq!(
            faces.len(),
            if mode.points { points } else { cells },
            "{mode:?} {:?}",
            levels[patch]
        );
        patches.push(faces);
    }
    patches
}

fn vertices(mesh: &Faces) -> BTreeSet<Key> {
    mesh.iter().flatten().copied().collect()
}

fn area2(a: Key, b: Key, c: Key) -> f64 {
    let [x, y, _] = coords(a).map(f64::from);
    let [u, v, _] = coords(b).map(f64::from);
    let [s, t, _] = coords(c).map(f64::from);
    (u - x) * (t - y) - (s - x) * (v - y)
}

// A shared side must cancel exactly against the opposite oriented edge.
// A one-ULP disagreement is observable even when total area is unchanged.
fn boundary(mode: Mode, l: Levels, mesh: &Faces) -> Vec<Vec<f32>> {
    let mut open = BTreeSet::new();
    let mut area = 0.;
    for (index, t) in mesh.iter().enumerate() {
        let size = area2(t[0], t[1], t[2]);
        assert!(
            if mode.clockwise { size < 0. } else { size > 0. },
            "{mode:?} {l:?} winding slot {index} area2 {size} {:?}",
            t.iter().copied().map(coords).collect::<Vec<_>>()
        );
        area += size.abs();
        for j in 0..3 {
            let (a, b) = (t[j], t[(j + 1) % 3]);
            if !open.remove(&(b, a)) {
                assert!(
                    open.insert((a, b)),
                    "duplicate directed edge at slot {index}"
                );
            }
        }
    }
    let target = if mode.domain == Triangles { 1. } else { 2. };
    assert!((area - target).abs() < 2e-6, "{mode:?} {l:?} area2 {area}");
    let mut sides = vec![Vec::new(); outer(mode)];
    for (a, b) in open {
        let (p, q) = (coords(a), coords(b));
        let side = (0..outer(mode))
            .find(|&s| {
                let axis = if mode.domain == Triangles { s } else { s % 2 };
                let fixed = if mode.domain == Quads && s >= 2 {
                    1.
                } else {
                    0.
                };
                p[axis] == fixed && q[axis] == fixed
            })
            .unwrap_or_else(|| panic!("{mode:?} {l:?} unmatched internal edge {p:?} to {q:?}"));
        let k = if side == 0 || side == 2 && mode.domain == Quads {
            1
        } else {
            0
        };
        let (x, y) = (a[k], b[k]);
        assert_ne!(x, y);
        sides[side].push((x.min(y), x.max(y)));
    }
    sides
        .into_iter()
        .enumerate()
        .map(|(i, mut links)| {
            links.sort_unstable();
            let mut seq = vec![0f32];
            for (lo, hi) in links {
                assert_eq!(
                    lo,
                    seq.last().unwrap().to_bits(),
                    "gap or overlap on edge {i}"
                );
                seq.push(f32::from_bits(hi));
            }
            verify_spacing(&seq, l[i], mode.spacing);
            seq
        })
        .collect()
}

fn verify_spacing(points: &[f32], level: f32, spacing: Spacing) {
    let n = segments(level, spacing);
    assert_eq!(points.len(), n + 1);
    assert_eq!((points[0], points[n]), (0., 1.));
    let mut lengths = Vec::new();
    for (i, p) in points.windows(2).enumerate() {
        let h = p[1] - p[0];
        assert!(h > 0.);
        lengths.push(h);
        assert_eq!(
            points[i],
            1. - points[n - i],
            "noncomplementary vertices {points:?}"
        );
    }
    // Fractional spacing admits different positions for the two shorter
    // segments. Only require symmetry, two length classes, and equality
    // at integral levels with the selected parity.
    let eps = 1e-6;
    if spacing == Equal || level >= n as f32 || n <= 2 {
        for h in lengths {
            assert!((h - 1. / n as f32).abs() < eps);
        }
    } else {
        lengths.sort_by(f32::total_cmp);
        assert!((lengths[0] - lengths[1]).abs() < eps);
        assert!((lengths[n - 1] - lengths[2]).abs() < eps);
    }
}

fn isolines(mode: Mode, l: Levels, mesh: &Faces) {
    let rows = segments(l[0], Equal);
    let mut lines = vec![Vec::new(); rows];
    for seg in mesh {
        let (a, b) = (coords(seg[0]), coords(seg[1]));
        assert_eq!(a[1], b[1]);
        let row = (a[1] * rows as f32).round() as usize;
        assert!((a[1] - row as f32 / rows as f32).abs() < 1e-6);
        lines[row].push((seg[0][0].min(seg[1][0]), seg[0][0].max(seg[1][0])));
    }
    let mut first = None;
    for mut line in lines {
        line.sort_unstable();
        let mut seq = vec![0f32];
        for (lo, hi) in line {
            assert_eq!(lo, seq.last().unwrap().to_bits());
            seq.push(f32::from_bits(hi));
        }
        verify_spacing(&seq, l[1], mode.spacing);
        assert_eq!(&seq, first.get_or_insert_with(|| seq.clone()));
    }
}

#[test]
fn patch_groups_cover_the_domain_in_both_windings_and_match_point_mode() {
    let levels = [
        [1.; 6],
        [2.; 6],
        [3.; 6],
        [4.; 6],
        [5.; 6],
        [8.; 6],
        [5., 3., 7., 2., 4., 2.],
        [2., 1., 3., 4., 1., 1.],
        [1., 1., 1., 1., -5., 3.],
        [2.25, 3.5, 4.125, 5.125, 6.625, 3.75],
        [6.5, 1., 2., 4., 2., 1.],
        [3., 2., 6., 1., 1., 7.],
    ];
    for domain in [Quads, Triangles, Isolines] {
        for spacing in [Equal, Even, Odd] {
            let mode = Mode {
                domain,
                spacing,
                clockwise: false,
                points: false,
            };
            let filled = generate(mode, 8, &levels);
            let points = generate(
                Mode {
                    points: true,
                    ..mode
                },
                8,
                &levels,
            );
            let cw = Mode {
                clockwise: true,
                ..mode
            };
            let reversed = generate(cw, 8, &levels);
            for (i, &l) in levels.iter().enumerate() {
                let mesh = &filled[i];
                assert_eq!(
                    vertices(mesh),
                    vertices(&points[i]),
                    "point-mode mismatch {mode:?} {l:?}"
                );
                assert_eq!(vertices(mesh), vertices(&reversed[i]));
                if domain == Isolines {
                    isolines(mode, l, mesh);
                } else {
                    let edges = boundary(mode, l, mesh);
                    assert_eq!(edges, boundary(cw, l, &reversed[i]));
                }
            }
        }
    }
}

// The ring at depth d intersects the perpendicular through the d-th
// equal subdivision of the outer edge. Its minimum barycentric component
// is 2*d/(3*n). Compare the entire vertex set on an integer lattice.
#[test]
fn triangle_point_sets_match_the_equilateral_ring_construction() {
    let mode = Mode {
        domain: Triangles,
        spacing: Equal,
        points: true,
        clockwise: false,
    };
    let levels: Vec<_> = (1..=11).map(|n| [n as f32; 6]).collect();
    for (i, patch) in generate(mode, 11, &levels).iter().enumerate() {
        let n = i + 1;
        let mut expected = BTreeSet::new();
        for d in 0..=n / 2 {
            for j in 0..=n - 2 * d {
                let mut p = [2 * d, 2 * d + 3 * j, 3 * n - 4 * d - 3 * j];
                for _ in 0..3 {
                    expected.insert(p);
                    p.rotate_left(1);
                }
            }
        }
        let observed: BTreeSet<_> = vertices(patch)
            .into_iter()
            .map(|k| {
                coords(k).map(|x| {
                    let v = x * (3 * n) as f32;
                    assert!(
                        (v - v.round()).abs() < 5e-5,
                        "unexpected barycentric point n={n} {:?}",
                        coords(k)
                    );
                    v.round() as usize
                })
            })
            .collect();
        assert_eq!(observed, expected, "n={n}");
    }
}

#[test]
fn quad_inner_axes_follow_khronos_cts_and_point_mode_matches_a_cartesian_grid() {
    // The pinned es31fTessellationTests.cpp, generateReferenceQuadTessCoords,
    // and GLES 3.2 llvmpipe feedback agree: inner[0] controls u.
    let mode = Mode {
        domain: Quads,
        spacing: Equal,
        points: true,
        clockwise: false,
    };
    let levels = [
        [1., 1., 1., 1., 4., 2.],
        [1., 1., 1., 1., 2., 4.],
        [1., 1., 1., 1., 7., 4.],
    ];
    for (mesh, l) in generate(mode, 7, &levels).iter().zip(levels) {
        let (m, n) = (l[4] as u32, l[5] as u32);
        let mut expected = BTreeSet::from([[0, 0], [m, 0], [m, n], [0, n]]);
        for i in 1..m {
            for j in 1..n {
                expected.insert([i, j]);
            }
        }
        let observed: BTreeSet<_> = vertices(mesh)
            .into_iter()
            .map(|p| {
                let [u, v, _] = coords(p);
                let x = (u * l[4]).round();
                let y = (v * l[5]).round();
                assert!((u - x / l[4]).abs() < 1e-6 && (v - y / l[5]).abs() < 1e-6);
                [x as u32, y as u32]
            })
            .collect();
        assert_eq!(observed, expected);
    }
}

#[test]
fn discard_checks_only_relevant_edges_and_survives_mixed_patch_batches() {
    let base = [3., 5., 2., 4., 4., 6.];
    for domain in [Triangles, Quads, Isolines] {
        let mode = Mode {
            domain,
            spacing: Equal,
            clockwise: false,
            points: false,
        };
        let mut levels = vec![base];
        for j in 0..outer(mode) {
            for bad in [0., -1., f32::NAN] {
                let mut discard = base;
                discard[j] = bad;
                levels.push(discard);
            }
        }
        let mut final_patch = base;
        final_patch[outer(mode)..4].fill(f32::NAN);
        match domain {
            Isolines => final_patch[4..].fill(-1.),
            Triangles => final_patch[5] = -99.,
            Quads => (),
        }
        levels.push(final_patch);
        let out = generate(mode, 7, &levels);
        assert_eq!(out.first(), out.last());
        assert!(out[1..out.len() - 1].iter().all(Vec::is_empty));
    }
}

#[test]
fn shared_edges_reverse_exactly_across_domains_at_fractional_thresholds() {
    for spacing in [Equal, Even, Odd] {
        let integer = if spacing == Odd { 3f32 } else { 2. };
        let thresholds = [
            integer.next_up(),
            integer + 0.125,
            integer + 0.5,
            integer + 1.,
            integer + 1.875,
            (integer + 2.).next_down(),
            integer + 2.,
        ];
        let mut shared = None;
        for domain in [Quads, Triangles] {
            let mode = Mode {
                domain,
                spacing,
                clockwise: domain == Triangles,
                points: false,
            };
            let mut levels = Vec::new();
            for value in thresholds {
                for edge in 0..outer(mode) {
                    let mut l = [4., 7., 1., 3., 5.75, 6.125];
                    l[edge] = value;
                    levels.push(l);
                }
            }
            let results = generate(mode, 8, &levels);
            let mut ratios = Vec::new();
            let mut signatures = Vec::new();
            for (step, batch) in results.chunks_exact(outer(mode)).enumerate() {
                let mut previous = None;
                for (j, mesh) in batch.iter().enumerate() {
                    let l = levels[step * outer(mode) + j];
                    let mut side = boundary(mode, l, mesh).swap_remove(j);
                    if j % 2 == 1 {
                        side.reverse();
                        for x in &mut side {
                            *x = 1. - *x;
                        }
                    }
                    assert_eq!(
                        &side,
                        previous.get_or_insert_with(|| side.clone()),
                        "different side subdivisions at {l:?}"
                    );
                }
                let seq = previous.unwrap();
                let spans = seq.windows(2).map(|p| p[1] - p[0]);
                let shortest = spans.clone().fold(1., f32::min);
                let longest = spans.fold(0., f32::max);
                ratios.push(shortest / longest);
                signatures.push(seq);
            }
            if spacing != Equal {
                assert!(ratios[0] < 1e-4 && ratios.last().unwrap() > &0.9999);
                assert!(ratios.windows(2).all(|x| x[0] <= x[1] + 1e-5), "{ratios:?}");
            }
            assert_eq!(
                &signatures,
                shared.get_or_insert_with(|| signatures.clone())
            );
        }
    }
}

#[test]
fn adjacent_floats_at_inner_promotions_and_truncated_outer_levels() {
    let challenges = [
        [1., 1., 1., 1., 1f32.next_up(), 1.],
        [1., 1., 1., 1f32.next_up(), 1., 1.],
        [1f32.next_up(), 1., 1., 1., 0., 1.],
        [2f32.next_up(), 2., 3., 3., 2f32.next_up(), 1.],
        [3f32.next_up(), 2., 3., 3., 3f32.next_up(), 1.],
        [7f32.next_up(), 4.5, 3., 2., 7f32.next_up(), 6.],
        [7.5, 7.75, 7.875, 8., 8., 8.],
        [f32::MIN_POSITIVE, 4., 2., 1., 2.5, 0.],
    ];
    for domain in [Triangles, Quads] {
        for spacing in [Even, Odd, Equal] {
            let mode = Mode {
                domain,
                spacing,
                clockwise: false,
                points: false,
            };
            let points = generate(
                Mode {
                    points: true,
                    ..mode
                },
                8,
                &challenges,
            );
            for (i, mesh) in generate(mode, 8, &challenges).iter().enumerate() {
                let l = challenges[i];
                boundary(mode, l, mesh);
                assert_eq!(vertices(mesh), vertices(&points[i]), "{mode:?} {l:?}");
            }
        }
    }
}

#[test]
fn full_size_patches_cover_maximum_and_irregular_domains() {
    for (domain, spacing, levels) in [
        (Triangles, Odd, [64., 63., 63., 1., 63., 0.]),
        (Quads, Even, [63.5, 1., 62.5, 5., 63.5, 64.]),
        (Isolines, Odd, [64., 64., 0., 0., 0., 0.]),
    ] {
        let mode = Mode {
            domain,
            spacing,
            points: false,
            clockwise: false,
        };
        let mesh = generate(mode, 64, &[levels]).pop().unwrap();
        if domain == Isolines {
            isolines(mode, levels, &mesh);
        } else {
            boundary(mode, levels, &mesh);
        }
    }
}

#[test]
fn thin_initial_ring_preserves_winding_on_the_w_zero_edge() {
    // Just above a parity threshold the first ring almost coincides
    // with the outer edge. Rounding its u and v independently used to
    // flip a sliver at slot 33 (even) or slot 62 (odd) in the uv plane.
    for (spacing, threshold) in [(Even, 12u32), (Odd, 21)] {
        let mode = Mode {
            domain: Triangles,
            spacing,
            clockwise: false,
            points: false,
        };
        let l = [1., 1., 1., 1., (threshold as f32).next_up(), 1.];
        let patch = generate(mode, threshold + 2, &[l]).pop().unwrap();
        boundary(mode, l, &patch);
    }
}
