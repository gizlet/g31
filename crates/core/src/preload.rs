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

#[derive(Default)]
struct Patches {
    rects: [Rect; MAX_PATCHES],
    count: usize,
}

impl Patches {
    fn push(&mut self, [l, t, r, b]: Rect) -> Option<()> {
        if l < r && t < b {
            *self.rects.get_mut(self.count)? = [l, t, r, b];
            self.count += 1;
        }
        Some(())
    }

    /// Subtract each opaque write from the *remaining* disjoint regions.
    /// This also handles overlapping writes from consecutive commands. Bound
    /// fragmentation to one packed triangle list, reverting to the original
    /// fullscreen preload on overflow or if no tile is fully replaced.
    fn gaps(area: Rect, writes: impl Iterator<Item = [i32; 4]>) -> Option<Self> {
        let mut kept = Self::default();
        kept.push(area)?;
        let mut scratch = Self::default();
        for write in writes {
            let [x, y, u, v] = interior(write);
            if x >= u || y >= v {
                continue;
            }
            scratch.count = 0;
            for &[l, t, r, b] in &kept.rects[..kept.count] {
                let (x, y, u, v) = (l.max(x), t.max(y), r.min(u), b.min(v));
                if x >= u || y >= v {
                    scratch.push([l, t, r, b])?;
                    continue;
                }
                scratch.push([l, t, r, y])?;
                scratch.push([l, v, r, b])?;
                scratch.push([l, y, x, v])?;
                scratch.push([u, y, r, v])?;
            }
            std::mem::swap(&mut kept, &mut scratch);
            if kept.count == 0 {
                break;
            }
        }
        (kept.rects[..kept.count] != [area]).then_some(kept)
    }
}

#[derive(Default)]
pub(super) struct Geometry {
    pub(super) points: Vec<Tri>,
    pub(super) uv: Vec<Tri>,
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
                points: vec![[[-1., -1.], [3., -1.], [-1., 3.]]],
                uv: vec![[[0., 0.], [2., 0.], [0., 2.]]],
            };
        };
        let mut points = Vec::with_capacity(gaps.count * 2);
        let mut uv = Vec::with_capacity(gaps.count * 2);
        for &[l, t, r, b] in &gaps.rects[..gaps.count] {
            let [x0, x1] = [l, r].map(|x| x as f32 / w as f32);
            let [y0, y1] = [t, b].map(|y| y as f32 / h as f32);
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
                                let loads = gaps.rects[..gaps.count]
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
}
