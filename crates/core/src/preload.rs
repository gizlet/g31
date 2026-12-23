//! Preserve the destination of opaque blits only where old pixels can survive.
//! Work in half-open pixel rectangles. The job covers pairs of 16x16 tiles,
//! but a single complete tile can independently omit its destination read.
use g31_abi::vk as abi;

const TILE: u32 = 16;
const MAX_PATCHES: usize = g31_linux::MAX_PACKED_TRIANGLES / 2;
type Rect = [u32; 4];
type Tri = [[f32; 2]; 3];

/// Omitting a destination load needs exact coverage. Sharing a rectangle side
/// can give the correct total triangle area while leaving a hole. Both faces
/// must use three distinct corners and meet along the same diagonal.
pub(crate) fn two_tris_cover_unit_square(tris: [[[f32; 2]; 3]; 2]) -> bool {
    let mut masks = [0u8; 2];
    for (mask, tri) in masks.iter_mut().zip(tris) {
        for [x, y] in tri {
            if x.abs() != 1.0 || y.abs() != 1.0 {
                return false;
            }
            let corner = u8::from(x > 0.) | (u8::from(y > 0.) << 1);
            *mask |= 1 << corner;
        }
        if mask.count_ones() != 3 {
            return false;
        }
    }
    matches!(masks[0] & masks[1], 0b1001 | 0b0110)
}

/// Verify that two triangles exactly form the axis-aligned rectangle
/// `[x0, y0, x1, y1]` by using three distinct corners each and sharing one
/// diagonal. Any non-corner vertex or degenerate rectangle returns `None`.
fn two_tris_rect(tris: [Tri; 2]) -> Option<[f32; 4]> {
    let mut x0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y0 = f32::INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    for tri in tris {
        for [x, y] in tri {
            if !x.is_finite() || !y.is_finite() {
                return None;
            }
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
    }
    if !(x0 < x1 && y0 < y1) {
        return None;
    }
    let mut masks = [0u8; 2];
    for (mask, tri) in masks.iter_mut().zip(tris) {
        for [x, y] in tri {
            if (x != x0 && x != x1) || (y != y0 && y != y1) {
                return None;
            }
            let corner = u8::from(x == x1) | (u8::from(y == y1) << 1);
            *mask |= 1 << corner;
        }
        if mask.count_ones() != 3 {
            return None;
        }
    }
    matches!(masks[0] & masks[1], 0b1001 | 0b0110).then_some([x0, y0, x1, y1])
}

/// Verify that four triangles form a hole-free hub fan covering `[-1, 1]^2`:
/// all four share one interior hub vertex strictly inside `(-1, 1)^2` and
/// their outer edges cover the four boundary sides of `[-1, 1]^2` once each.
fn four_tri_fan_covers_unit_square(tris: [Tri; 4]) -> bool {
    let corner_id = |[x, y]: [f32; 2]| -> Option<u8> {
        if x.abs() == 1.0 && y.abs() == 1.0 {
            Some(u8::from(x > 0.) | (u8::from(y > 0.) << 1))
        } else {
            None
        }
    };
    let mut hub: Option<[f32; 2]> = None;
    let mut edges = 0u8;
    for tri in tris {
        let mut t_hub: Option<[f32; 2]> = None;
        let mut corners = [0u8; 2];
        let mut nc = 0usize;
        for v in tri {
            if !v[0].is_finite() || !v[1].is_finite() {
                return false;
            }
            if let Some(c) = corner_id(v) {
                if nc >= 2 {
                    return false;
                }
                corners[nc] = c;
                nc += 1;
            } else if v[0].abs() < 1.0 && v[1].abs() < 1.0 && t_hub.is_none() {
                t_hub = Some(v);
            } else {
                return false;
            }
        }
        let Some(h) = t_hub else {
            return false;
        };
        if nc != 2 {
            return false;
        }
        match hub {
            None => hub = Some(h),
            Some(prev) if prev == h => {}
            Some(_) => return false,
        }
        let (a, b) = (corners[0].min(corners[1]), corners[0].max(corners[1]));
        let bit = match (a, b) {
            (0, 1) => 1 << 0,
            (1, 3) => 1 << 1,
            (2, 3) => 1 << 2,
            (0, 2) => 1 << 3,
            _ => return false,
        };
        if edges & bit != 0 {
            return false;
        }
        edges |= bit;
    }
    edges == 0b1111
}

/// Prove hole-free coverage of `[-1, 1]^2` by a list of consecutive
/// axis-aligned quad pairs (`2 * M` triangles, e.g. a tessellated fullscreen
/// grid) or a 4-triangle fullscreen hub fan. Every pair must form an exact
/// rectangle with a shared diagonal and their union must cover every cell
/// overlapping `(-1, 1)^2`.
pub(crate) fn quad_grid_covers_unit_square(tris: &[Tri]) -> bool {
    const MAX_GRID_TRIS: usize = 1024;
    const MAX_AXIS: usize = 65;
    if !(2..=MAX_GRID_TRIS).contains(&tris.len()) || !tris.len().is_multiple_of(2) {
        return false;
    }
    if tris.len() == 2 {
        return two_tris_cover_unit_square([tris[0], tris[1]]);
    }
    if tris.len() == 4 && four_tri_fan_covers_unit_square([tris[0], tris[1], tris[2], tris[3]]) {
        return true;
    }
    let mut rects = [[0.0f32; 4]; MAX_GRID_TRIS / 2];
    let mut rect_count = 0usize;
    let mut xs = [0.0f32; MAX_AXIS];
    let mut nx = 0usize;
    let mut ys = [0.0f32; MAX_AXIS];
    let mut ny = 0usize;
    let push_unique = |arr: &mut [f32; MAX_AXIS], len: &mut usize, v: f32| -> bool {
        if arr[..*len].contains(&v) {
            return true;
        }
        if *len >= MAX_AXIS {
            return false;
        }
        arr[*len] = v;
        *len += 1;
        true
    };
    for pair in tris.as_chunks::<2>().0 {
        let Some(r) = two_tris_rect(*pair) else {
            return false;
        };
        if r[2] <= -1.0 || r[0] >= 1.0 || r[3] <= -1.0 || r[1] >= 1.0 {
            continue;
        }
        if !push_unique(&mut xs, &mut nx, r[0])
            || !push_unique(&mut xs, &mut nx, r[2])
            || !push_unique(&mut ys, &mut ny, r[1])
            || !push_unique(&mut ys, &mut ny, r[3])
        {
            return false;
        }
        rects[rect_count] = r;
        rect_count += 1;
    }
    if nx < 2 || ny < 2 {
        return false;
    }
    xs[..nx].sort_by(f32::total_cmp);
    ys[..ny].sort_by(f32::total_cmp);
    if xs[0] > -1.0 || xs[nx - 1] < 1.0 || ys[0] > -1.0 || ys[ny - 1] < 1.0 {
        return false;
    }
    let cols = nx - 1;
    let rows = ny - 1;
    let mut covered = [0u64; 64]; // up to 64 * 64 = 4096 cells
    for &[rx0, ry0, rx1, ry1] in &rects[..rect_count] {
        let Ok(ix0) = xs[..nx].binary_search_by(|v| v.total_cmp(&rx0)) else {
            return false;
        };
        let Ok(ix1) = xs[..nx].binary_search_by(|v| v.total_cmp(&rx1)) else {
            return false;
        };
        let Ok(iy0) = ys[..ny].binary_search_by(|v| v.total_cmp(&ry0)) else {
            return false;
        };
        let Ok(iy1) = ys[..ny].binary_search_by(|v| v.total_cmp(&ry1)) else {
            return false;
        };
        for iy in iy0..iy1 {
            for ix in ix0..ix1 {
                let bit = iy * cols + ix;
                covered[bit >> 6] |= 1u64 << (bit & 63);
            }
        }
    }
    for iy in 0..rows {
        if ys[iy + 1] <= -1.0 || ys[iy] >= 1.0 {
            continue;
        }
        for ix in 0..cols {
            if xs[ix + 1] <= -1.0 || xs[ix] >= 1.0 {
                continue;
            }
            let bit = iy * cols + ix;
            if (covered[bit >> 6] & (1u64 << (bit & 63))) == 0 {
                return false;
            }
        }
    }
    true
}

/// Inclusive tile indices for the fragment job. Unaligned ends round out to
/// tile pairs. None retains the default full-frame execution range.
pub(super) fn tile_bounds([w, h]: [u32; 2], [l, t, r, b]: [i32; 4]) -> Option<Rect> {
    let [l, r] = [l, r].map(|x| (x.max(0) as u32).min(w));
    let [t, b] = [t, b].map(|y| (y.max(0) as u32).min(h));
    if l >= r || t >= b {
        return None;
    }
    let last_x = (w - 1) / TILE;
    let last_y = (h - 1) / TILE;
    let bounds = [
        (l / TILE) & !1,
        (t / TILE) & !1,
        (((r - 1) / TILE) | 1).min(last_x),
        (((b - 1) / TILE) | 1).min(last_y),
    ];
    (bounds != [0, 0, last_x, last_y]).then_some(bounds)
}

fn interior([x, y, u, v]: [i32; 4]) -> Rect {
    let [x, y, u, v] = [x, y, u, v].map(|p| p.max(0) as u32);
    [
        x.min(u).next_multiple_of(TILE),
        y.min(v).next_multiple_of(TILE),
        x.max(u) / TILE * TILE,
        y.max(v) / TILE * TILE,
    ]
}

const INLINE_TRIS: usize = 8;

/// Stack-backed triangle list avoiding heap allocations for up to 4 perimeter
/// preload rectangles (8 triangles), covering every single-rect copy pass.
#[derive(Debug)]
pub(super) struct SmallTris {
    inline: [Tri; INLINE_TRIS],
    len: usize,
    spill: Vec<Tri>,
}

impl Default for SmallTris {
    fn default() -> Self {
        Self {
            inline: [[[0.0; 2]; 3]; INLINE_TRIS],
            len: 0,
            spill: Vec::new(),
        }
    }
}

impl SmallTris {
    fn from_single(tri: Tri) -> Self {
        let mut out = Self::default();
        out.inline[0] = tri;
        out.len = 1;
        out
    }

    fn with_expected(count: usize) -> Self {
        Self {
            inline: [[[0.0; 2]; 3]; INLINE_TRIS],
            len: 0,
            spill: if count > INLINE_TRIS {
                Vec::with_capacity(count)
            } else {
                Vec::new()
            },
        }
    }

    #[inline]
    fn push(&mut self, tri: Tri) {
        if !self.spill.is_empty() {
            self.spill.push(tri);
        } else if self.len < INLINE_TRIS {
            self.inline[self.len] = tri;
            self.len += 1;
        } else {
            self.spill.reserve(INLINE_TRIS + 4);
            self.spill.extend_from_slice(&self.inline);
            self.spill.push(tri);
            self.len = 0;
        }
    }

    #[inline]
    fn as_slice(&self) -> &[Tri] {
        if !self.spill.is_empty() {
            &self.spill
        } else {
            &self.inline[..self.len]
        }
    }
}

impl std::ops::Deref for SmallTris {
    type Target = [Tri];
    #[inline]
    fn deref(&self) -> &[Tri] {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a SmallTris {
    type Item = &'a Tri;
    type IntoIter = std::slice::Iter<'a, Tri>;
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<const N: usize> PartialEq<[Tri; N]> for SmallTris {
    fn eq(&self, other: &[Tri; N]) -> bool {
        self.as_slice() == other.as_slice()
    }
}

struct Patches {
    inline: [Rect; 4],
    inline_len: usize,
    spill: Vec<Rect>,
}

impl Patches {
    fn as_slice(&self) -> &[Rect] {
        if !self.spill.is_empty() {
            &self.spill
        } else {
            &self.inline[..self.inline_len]
        }
    }

    /// Subtract each opaque write from the *remaining* disjoint regions.
    /// Fast-paths a single write without heap allocation or large stack copies.
    fn gaps(area: Rect, mut writes: impl Iterator<Item = [i32; 4]>) -> Option<Self> {
        let first = writes.next()?;
        let second = writes.next();
        if second.is_none() {
            let [x, y, u, v] = interior(first);
            if x >= u || y >= v {
                return None;
            }
            let [l, t, r, b] = area;
            let (x, y, u, v) = (l.max(x), t.max(y), r.min(u), b.min(v));
            if x >= u || y >= v {
                return None;
            }
            let mut inline = [[0u32; 4]; 4];
            let mut n = 0usize;
            for rect in [[l, t, r, y], [l, v, r, b], [l, y, x, v], [u, y, r, v]] {
                if rect[0] < rect[2] && rect[1] < rect[3] {
                    inline[n] = rect;
                    n += 1;
                }
            }
            return (inline[..n] != [area]).then_some(Self {
                inline,
                inline_len: n,
                spill: Vec::new(),
            });
        }
        let mut kept = Vec::with_capacity(8);
        if area[0] < area[2] && area[1] < area[3] {
            kept.push(area);
        }
        let mut scratch = Vec::with_capacity(8);
        let push = |out: &mut Vec<Rect>, [l, t, r, b]: Rect| -> Option<()> {
            if l < r && t < b {
                if out.len() >= MAX_PATCHES {
                    return None;
                }
                out.push([l, t, r, b]);
            }
            Some(())
        };
        for write in std::iter::once(first).chain(second).chain(writes) {
            let [x, y, u, v] = interior(write);
            if x >= u || y >= v {
                continue;
            }
            scratch.clear();
            for &[l, t, r, b] in &kept {
                let (x, y, u, v) = (l.max(x), t.max(y), r.min(u), b.min(v));
                if x >= u || y >= v {
                    push(&mut scratch, [l, t, r, b])?;
                    continue;
                }
                push(&mut scratch, [l, t, r, y])?;
                push(&mut scratch, [l, v, r, b])?;
                push(&mut scratch, [l, y, x, v])?;
                push(&mut scratch, [u, y, r, v])?;
            }
            std::mem::swap(&mut kept, &mut scratch);
            if kept.is_empty() {
                break;
            }
        }
        (kept.as_slice() != [area]).then_some(Self {
            inline: [[0; 4]; 4],
            inline_len: 0,
            spill: kept,
        })
    }
}

#[derive(Default)]
pub(super) struct Geometry {
    pub(super) points: SmallTris,
    pub(super) uv: SmallTris,
}

impl Geometry {
    pub(super) fn new(
        [w, h]: [u32; 2],
        bounds: Option<Rect>,
        first: [i32; 4],
        extra: &[abi::BlitRect],
    ) -> Self {
        Self::for_writes(
            [w, h],
            bounds,
            std::iter::once(first).chain(extra.iter().map(|r| r.dst_rect)),
        )
    }
    pub(super) fn for_writes(
        [w, h]: [u32; 2],
        bounds: Option<Rect>,
        writes: impl Iterator<Item = [i32; 4]>,
    ) -> Self {
        let area = bounds.map_or([0, 0, w, h], |[l, t, r, b]| {
            [
                l * TILE,
                t * TILE,
                ((r + 1) * TILE).min(w),
                ((b + 1) * TILE).min(h),
            ]
        });
        let Some(gaps) = Patches::gaps(area, writes) else {
            return Self {
                points: SmallTris::from_single([[-1., -1.], [3., -1.], [-1., 3.]]),
                uv: SmallTris::from_single([[0., 0.], [2., 0.], [0., 2.]]),
            };
        };
        let rects = gaps.as_slice();
        let mut points = SmallTris::with_expected(rects.len() * 2);
        let mut uv = SmallTris::with_expected(rects.len() * 2);
        let inv_w = 1.0 / w as f32;
        let inv_h = 1.0 / h as f32;
        for &[l, t, r, b] in rects {
            let [x0, x1] = [l as f32 * inv_w, r as f32 * inv_w];
            let [y0, y1] = [t as f32 * inv_h, b as f32 * inv_h];
            // Keep the original 1:1 nearest mapping in framebuffer space.
            for tri in [
                [[x0, y0], [x1, y0], [x0, y1]],
                [[x1, y0], [x1, y1], [x0, y1]],
            ] {
                uv.push(tri);
                points.push(tri.map(|xy| xy.map(|p| p * 2.0 - 1.0)));
            }
        }
        Self { points, uv }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_tiles_can_skip_the_old_destination_but_partial_edges_cannot() {
        let size = [131, 97];
        let write = [32, 64, 96, 96];
        let bounds = tile_bounds(size, write);
        assert_eq!(bounds, Some([2, 4, 5, 5]));
        let empty = Geometry::new(size, bounds, write, &[]);
        assert!(empty.points.is_empty() && empty.uv.is_empty());
        let edge = [97, 63, 131, 97];
        let bounds = tile_bounds(size, edge);
        assert_eq!(bounds, Some([6, 2, 8, 6]));
        let g = Geometry::new(size, bounds, edge, &[]);
        assert_eq!(g.points.len(), 8); // four strips around the fully covered tile column
        assert!(g.points.spill.is_empty() && g.uv.spill.is_empty());
        for (points, uv) in g.points.iter().zip(&g.uv) {
            for (&xy, &st) in points.iter().zip(uv) {
                for i in 0..2 {
                    let px = (xy[i] + 1.) * 0.5 * size[i] as f32;
                    let texel = st[i] * size[i] as f32;
                    assert!((px - texel).abs() < 0.001 && (texel - texel.round()).abs() < 0.001);
                }
            }
        }
        assert_eq!(tile_bounds(size, [0, 0, 131, 97]), None);
    }

    #[test]
    fn overlapping_and_flipped_writes_partition_every_touched_tile_once() {
        let xs = [0, 1, 15, 16, 17, 32, 55, 63, 64, 79];
        let area = [0, 0, 79, 65];
        let fixed = [16, 0, 48, 32];
        for x in xs {
            for u in xs {
                for y in [0, 8, 16, 31, 32, 50, 64] {
                    for v in [0, 16, 32, 48, 64, 65] {
                        let writes = [fixed, [x, y, u, v], [48, 64, 16, 16]];
                        let gaps = Patches::gaps(area, writes.into_iter()).unwrap();
                        for tx in (0..area[2]).step_by(16) {
                            for ty in (0..area[3]).step_by(16) {
                                let overwritten = writes.iter().any(|&[a, b, c, d]| {
                                    a.min(c) <= tx as i32
                                        && a.max(c) >= tx as i32 + 16
                                        && b.min(d) <= ty as i32
                                        && b.max(d) >= ty as i32 + 16
                                });
                                let loads = gaps
                                    .as_slice()
                                    .iter()
                                    .filter(|&&[a, b, c, d]| {
                                        a <= tx
                                            && b <= ty
                                            && c >= (tx + 16).min(area[2])
                                            && d >= (ty + 16).min(area[3])
                                    })
                                    .count();
                                assert_eq!(loads, usize::from(!overwritten));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fragmentation_or_subtile_writes_retain_the_original_fullscreen_preload() {
        let stripes: Vec<_> = (0..=MAX_PATCHES as i32)
            .map(|i| abi::BlitRect {
                src_rect: [0, 0, 16, 32],
                dst_rect: [16 + i * 32, 0, 32 + i * 32, 32],
            })
            .collect();
        for rest in [&[][..], &stripes[..]] {
            let g = Geometry::new([2048, 32], None, [2, 2, 5, 8], rest);
            assert_eq!(g.points, [[[-1., -1.], [3., -1.], [-1., 3.]]]);
            assert_eq!(g.uv, [[[0., 0.], [2., 0.], [0., 2.]]]);
        }
    }

    #[test]
    fn quad_grid_coverage_accepts_full_grids_and_rejects_holes() {
        let build_grid = |nx: usize, ny: usize| -> Vec<Tri> {
            let mut out = Vec::with_capacity(nx * ny * 2);
            for iy in 0..ny {
                let y0 = -1.0 + 2.0 * (iy as f32 / ny as f32);
                let y1 = -1.0 + 2.0 * ((iy + 1) as f32 / ny as f32);
                for ix in 0..nx {
                    let x0 = -1.0 + 2.0 * (ix as f32 / nx as f32);
                    let x1 = -1.0 + 2.0 * ((ix + 1) as f32 / nx as f32);
                    out.push([[x0, y0], [x1, y0], [x1, y1]]);
                    out.push([[x0, y0], [x1, y1], [x0, y1]]);
                }
            }
            out
        };
        // Producer (16x9 = 288 tris) and Ring (24x12 = 576 tris) from fbo_feedback_atlas.
        assert!(quad_grid_covers_unit_square(&build_grid(16, 9)));
        let mut ring = build_grid(24, 12);
        assert!(quad_grid_covers_unit_square(&ring));
        // Dropping any single quad leaves a hole and must be rejected.
        ring.truncate(ring.len() - 2);
        assert!(!quad_grid_covers_unit_square(&ring));
        // A grid that stops short of +1.0 must be rejected.
        let mut short = build_grid(4, 4);
        for tri in &mut short {
            for p in tri {
                p[0] *= 0.99;
            }
        }
        assert!(!quad_grid_covers_unit_square(&short));
    }

    #[test]
    fn four_tri_fan_coverage_accepts_hub_fans_and_rejects_holes() {
        let fan = |h: [f32; 2]| -> [Tri; 4] {
            [
                [h, [-1.0, -1.0], [1.0, -1.0]],
                [h, [1.0, -1.0], [1.0, 1.0]],
                [h, [1.0, 1.0], [-1.0, 1.0]],
                [h, [-1.0, 1.0], [-1.0, -1.0]],
            ]
        };
        assert!(quad_grid_covers_unit_square(&fan([0.0, 0.0])));
        assert!(quad_grid_covers_unit_square(&fan([0.25, -0.5])));
        // Hub on boundary is rejected.
        assert!(!quad_grid_covers_unit_square(&fan([1.0, 0.0])));
        // Missing one edge (duplicate edge) is rejected.
        let mut dup = fan([0.0, 0.0]);
        dup[3] = dup[0];
        assert!(!quad_grid_covers_unit_square(&dup));
        // Mismatched hubs are rejected.
        let mut bad_hub = fan([0.0, 0.0]);
        bad_hub[2][0] = [0.1, 0.0];
        assert!(!quad_grid_covers_unit_square(&bad_hub));
    }
}
