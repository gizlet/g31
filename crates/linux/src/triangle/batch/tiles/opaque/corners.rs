//! Discrete tile count for a triangle with three distinct viewport corners.
//! Original normalized vertices are exactly +/-1. The direct XY shader,
//! constant w=1 and tile-aligned full viewport preserve these endpoints.
use super::*;

/// The entire pass must satisfy the proof. The existing clipped total
/// accumulates independently, even when the corner estimate is lower.
pub(super) struct Corners {
    tiles: u64,
    boundary: u64,
    work: u64,
}

pub(super) fn count([width, height]: [u32; 2]) -> Option<u64> {
    if ![width, height]
        .into_iter()
        .all(|v| (48..=16384).contains(&v) && v.is_multiple_of(16))
    {
        return None;
    }
    let [w, h] = [width, height].map(|v| u64::from(v / 16));
    // Reflect to the half-plane x*H+y*W <= W*H. The lower-left point of
    // a tile expanded by one cell has coordinates (i-1,j-1). Count even
    // equality, so tile extent and the additional whole cell for helper
    // quads, sampling and snapping are both included.
    //
    // Reflection around the center pairs lattice points across the line.
    // In [0,W] x [0,H] exactly gcd(W,H)+1 are on it. Restrict first to
    // [0,W-1] x [0,H-1] by removing the two far endpoints. To translate
    // this range by (-1,-1), remove floor(H/W)+1 points of the last
    // column and floor(W/H)+1 from the last row. They cannot overlap for
    // W,H >= 3. Add W+H-1 points of the two new near edges.
    let (mut a, mut b) = (w, h);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let initial = (w * h + w + h + a) / 2 - 1;
    Some(initial + w + h - 1 - (h / w + 1) - (w / h + 1))
}

fn exact(points: &[[f32; 2]; 3]) -> bool {
    side(points).is_some()
}

// Missing lower corner means the upper rows carry more work.
pub(super) fn side(points: &[[f32; 2]; 3]) -> Option<usize> {
    let mut mask = 0u8;
    for &[x, y] in points {
        if x.abs() != 1. || y.abs() != 1. {
            return None;
        }
        let corner = u8::from(x > 0.) + 2 * u8::from(y > 0.);
        mask |= 1 << corner;
    }
    (mask.count_ones() == 3).then(|| usize::from(mask & 3 != 3))
}
impl Corners {
    pub(super) fn new(size: [u32; 2], clear: &Program, clears: usize) -> Option<Self> {
        let tiles = count(size)?;
        if !sampled::quad(clear)
            .iter()
            .all(|d| exact(&d.triangle.points))
        {
            return None;
        }
        let cost = fragment_cost(clear) + g31_bifrost::isa::PREFETCH_PADDING / 16;
        let pair = tiles * 2 * cost as u64;
        Some(Self {
            tiles,
            boundary: if clears == 1 { pair } else { 0 },
            work: pair * clears as u64,
        })
    }
    pub(super) fn add(&mut self, points: &[[[f32; 2]; 3]], word_cost: u64) -> bool {
        if !points.iter().all(exact) {
            return false;
        }
        self.work = self.work.saturating_add(
            self.tiles
                .saturating_mul(points.len() as u64)
                .saturating_mul(word_cost),
        );
        true
    }
    pub(super) fn totals(&self) -> (u64, u64) {
        (self.work, self.boundary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_reflections_and_permutations_require_three_exact_corners() {
        let corners = [[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]];
        for a in corners {
            for b in corners {
                for c in corners {
                    let tri = [a, b, c];
                    assert_eq!(exact(&tri), a != b && b != c && c != a);
                    for i in 0..3 {
                        for j in 0..2 {
                            let mut altered = tri;
                            for k in [
                                0.,
                                -0.,
                                1f32.next_down(),
                                -1f32.next_down(),
                                1f32.next_up(),
                                f32::NAN,
                                f32::INFINITY,
                            ] {
                                altered[i][j] = k;
                                assert!(!exact(&altered));
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn closed_tile_intersections_include_every_boundary_touch() {
        for w in 3..=48u32 {
            for h in 3..=48u32 {
                let mut covered = 0;
                for x in 0..w {
                    for y in 0..h {
                        // Either first row or first column intersects unconditionally.
                        let first = x.saturating_sub(1) * h + y.saturating_sub(1) * w;
                        covered += u64::from(first <= w * h);
                    }
                }
                assert_eq!(count([16 * w, 16 * h]), Some(covered));
            }
        }
        for invalid in [
            [0, 48],
            [16, 16],
            [32, 48],
            [639, 480],
            [640, 481],
            [16384, 16400],
            [u32::MAX, 640],
        ] {
            assert!(count(invalid).is_none());
        }
    }
}
