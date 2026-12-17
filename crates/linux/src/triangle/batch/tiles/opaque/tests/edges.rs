//! Independent separating-axis oracle in 1/16-pixel units. Charge a tile
//! if its closed rectangle, expanded by a whole tile, touches the triangle.
//! Shared edges, degenerate primitives and neighboring helper quads count.
use super::*;

type Point = [i64; 2];
const TILE: i64 = 256;

fn intersects(points: [Point; 3], x: u32, y: u32) -> bool {
    let [lo_x, lo_y] = [x, y].map(|v| (i64::from(v) - 1) * TILE);
    let [hi_x, hi_y] = [lo_x, lo_y].map(|v| v + 3 * TILE);
    let axes = std::array::from_fn::<_, 3, _>(|i| {
        let [x, y] = points[i];
        let [u, v] = points[(i + 1) % 3];
        [y - v, u - x]
    });
    [[1, 0], [0, 1]].into_iter().chain(axes).all(|[dx, dy]| {
        let projections = points.map(|[x, y]| dx * x + dy * y);
        let min = (lo_x * dx).min(hi_x * dx) + (lo_y * dy).min(hi_y * dy);
        let max = (lo_x * dx).max(hi_x * dx) + (lo_y * dy).max(hi_y * dy);
        projections.iter().any(|&p| p >= min) && projections.iter().any(|&p| p <= max)
    })
}

fn count(points: [Point; 3], size: [u32; 2]) -> u64 {
    let [w, h] = size.map(|n| n.div_ceil(16));
    let mut n = 0;
    for y in 0..h {
        for x in 0..w {
            n += u64::from(intersects(points, x, y));
        }
    }
    n
}

#[test]
fn tiling_bound_covers_reversed_odd_degenerate_and_snapped_edges() {
    for size in [
        [1, 1],
        [1, 16384],
        [31, 17],
        [257, 257],
        [640, 480],
        [641, 479],
        [701, 513],
    ] {
        let [w, h] = size.map(|v| i64::from(v) * 16);
        let limit = tile_bound(size).unwrap();
        let mut seed = 0xa149_f000u32;
        let mut sample = |end: i64| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            i64::from(seed) % (end + 1)
        };
        for tri in [
            [[0, 0], [w, 0], [0, h]],
            [[0, h], [w, h], [w, 0]],
            [[0, 0], [0, h], [w, h]],
            [[w, h], [w, 0], [0, 0]],
            [[0, 0], [w, 0], [w / 2, h]],
            [[w / 2, 0], [w / 2, h], [w / 2, h / 2]],
            [[w / 2, h / 2]; 3],
            [[0, 0], [w, 1], [1, h]],
        ]
        .into_iter()
        .chain((0..18).map(|_| std::array::from_fn(|_| [sample(w), sample(h)])))
        {
            let touched = count(tri, size);
            assert!(touched <= limit, "{size:?} {tri:?}");
            let ndc =
                tri.map(|[x, y]| [2. * x as f32 / w as f32 - 1., 2. * y as f32 / h as f32 - 1.]);
            let tighter = clipped_tiles(size, &ndc, limit);
            assert!(
                touched <= tighter && tighter <= limit,
                "{size:?} {tri:?} {touched} {tighter}"
            );
            for reflected in [
                ndc.map(|[x, y]| [-x, y]),
                ndc.map(|[x, y]| [x, -y]),
                [ndc[2], ndc[0], ndc[1]],
            ] {
                assert_eq!(tighter, clipped_tiles(size, &reflected, limit));
            }
        }
    }
}
