//! Clip only the set of destination pixel centers. The original affine
//! transform still determines the source coordinates of the surviving quad.
use g31_abi::blit::Request;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Region {
    /// Positive width and height, in destination storage coordinates.
    pub area: [i32; 4],
    /// Source UVs for (-1,-1), (1,-1), (-1,1), (1,1) in that order.
    pub uv: [[f32; 2]; 4],
}

struct Axis {
    start: i32,
    len: i32,
    uv: [f32; 2],
}

fn first(mut low: i128, mut high: i128, test: impl Fn(i128) -> bool) -> i128 {
    while low < high {
        let mid = low + (high - low) / 2;
        if test(mid) {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    low
}

impl Region {
    /// Fast path for a pre-validated, unscaled, bottom-up 1:1 sub-rect copy
    /// (`glCopyTexSubImage2D`) where `[src_x..src_x+w]` lies within `src` and
    /// `[dst_x..dst_x+w]` lies within `dst`. Avoids `i128` binary searches and
    /// software `__floattidf` conversions on the hot path.
    #[inline]
    pub fn unit_copy(src_xy: [i32; 2], dst_xy: [i32; 2], size: [i32; 2], src: [u32; 2]) -> Self {
        let inv_w = 1.0f64 / f64::from(src[0]);
        let inv_h = 1.0f64 / f64::from(src[1]);
        let l = (f64::from(src_xy[0]) * inv_w) as f32;
        let r = (f64::from(src_xy[0] + size[0]) * inv_w) as f32;
        let b = (f64::from(src_xy[1]) * inv_h) as f32;
        let t = (f64::from(src_xy[1] + size[1]) * inv_h) as f32;
        Self {
            area: [dst_xy[0], dst_xy[1], size[0], size[1]],
            uv: [[l, b], [r, b], [l, t], [r, t]],
        }
    }

    pub fn clip(
        req: Request,
        src: [u32; 2],
        dst: [u32; 2],
        source_top_down: bool,
        dest_top_down: bool,
        scissor: Option<[i32; 4]>,
    ) -> Option<Self> {
        let axis = |i: usize| -> Option<Axis> {
            let (a, b) = if req.dst[i] < req.dst[i + 2] {
                (i, i + 2)
            } else {
                (i + 2, i)
            };
            let (d0, d1) = (i128::from(req.dst[a]), i128::from(req.dst[b]));
            let (s0, s1) = (i128::from(req.src[a]), i128::from(req.src[b]));
            let extent = i128::from(dst[i]);
            let (mut lo, mut hi) = (d0.max(0), d1.min(extent));
            if let Some(rect) = scissor {
                let start = i128::from(rect[i]);
                lo = lo.max(start);
                hi = hi.min(start + i128::from(rect[i + 2]));
            }
            if lo >= hi || s0 == s1 || src[i] == 0 {
                return None;
            }
            // At the center of pixel p the exact source coordinate is
            // center(p) / denominator. Products can exceed 64 bits for
            // valid GLint endpoints. Both source-edge searches are monotone.
            let step = s1 - s0;
            let denominator = 2 * (d1 - d0);
            let span = i128::from(src[i]) * denominator;
            let center = |p| s0 * denominator + (2 * (p - d0) + 1) * step;
            if step > 0 {
                lo = first(lo, hi, |p| center(p) >= 0);
                hi = first(lo, hi, |p| center(p) >= span);
            } else {
                lo = first(lo, hi, |p| center(p) < span);
                hi = first(lo, hi, |p| center(p) < 0);
            }
            if lo >= hi {
                return None;
            }
            // For a single surviving pixel, extrapolating both edges by
            // billions of texels can erase its exact center in f32. No
            // other sample along this axis needs the extrapolated slope.
            let edges = if hi - lo == 1 && step.abs() * 2 > span {
                [center(lo); 2]
            } else {
                [center(lo) - step, center(hi) - step]
            };
            let mut uv = edges.map(|n| {
                let physical = if i == 1 && source_top_down {
                    span - n
                } else {
                    n
                };
                (physical as f64 / span as f64) as f32
            });
            let start = if i == 1 && dest_top_down {
                uv.reverse();
                extent - hi
            } else {
                lo
            };
            Some(Axis {
                start: i32::try_from(start).ok()?,
                len: i32::try_from(hi - lo).ok()?,
                uv,
            })
        };
        let x = axis(0)?;
        let y = axis(1)?;
        let [l, r] = x.uv;
        let [b, t] = y.uv;
        Some(Self {
            area: [x.start, y.start, x.len, y.len],
            uv: [[l, b], [r, b], [l, t], [r, t]],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(src: [i32; 4], dst: [i32; 4]) -> Request {
        Request {
            src,
            dst,
            mask: 0x4000,
            filter: 0x2600,
        }
    }

    #[test]
    fn unit_copy_matches_clip_across_sizes() {
        for src in [
            [16u32, 16],
            [257, 137],
            [640, 480],
            [1024, 1024],
            [1023, 769],
        ] {
            for (sx, sy, w, h) in [
                (0, 0, src[0] as i32, src[1] as i32),
                (0, 0, 1, 1),
                (
                    1,
                    3,
                    (src[0] - 1).min(60) as i32,
                    (src[1] - 3).min(35) as i32,
                ),
                (
                    (src[0] / 3) as i32,
                    (src[1] / 2) as i32,
                    (src[0] / 3).max(1) as i32,
                    (src[1] / 3).max(1) as i32,
                ),
            ] {
                let dx = 7;
                let dy = 13;
                let dst = [dx as u32 + w as u32 + 5, dy as u32 + h as u32 + 9];
                let req = request([sx, sy, sx + w, sy + h], [dx, dy, dx + w, dy + h]);
                let clipped = Region::clip(req, src, dst, false, false, None).unwrap();
                let fast = Region::unit_copy([sx, sy], [dx, dy], [w, h], src);
                assert_eq!(fast.area, clipped.area);
                for k in 0..4 {
                    for axis in 0..2 {
                        let diff = (fast.uv[k][axis] - clipped.uv[k][axis]).abs();
                        assert!(
                            diff <= 1e-6,
                            "src={src:?} k={k} axis={axis} fast={fast:?} clipped={clipped:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn scissor_preserves_original_scale_and_storage_orientation() {
        let req = request([1, 1, 7, 4], [0, 0, 12, 6]);
        for (src_top, dst_top, y, bottom, top) in [
            (false, false, 2, 0.5, 0.875),
            (true, false, 2, 0.5, 0.125),
            (false, true, 5, 0.875, 0.5),
            (true, true, 5, 0.125, 0.5),
        ] {
            let region =
                Region::clip(req, [8, 4], [12, 10], src_top, dst_top, Some([2, 2, 8, 3])).unwrap();
            assert_eq!(region.area, [2, y, 8, 3]);
            assert_eq!(
                region.uv,
                [[0.25, bottom], [0.75, bottom], [0.25, top], [0.75, top]]
            );
        }
    }

    #[test]
    fn source_bounds_clip_centers_in_either_direction() {
        let r = Region::clip(
            request([-2, 6, 6, -2], [8, 0, 0, 8]),
            [4; 2],
            [8; 2],
            false,
            false,
            None,
        )
        .unwrap();
        assert_eq!(r.area, [2, 2, 4, 4]);
        assert_eq!(r.uv, [[1., 1.], [0., 1.], [1., 0.], [0., 0.]]);
        // Centers map to source 0, 2 and 4. Keep the first two and do
        // not clamp the extrapolated edges at the framebuffer boundaries.
        for (src, x, u) in [
            ([-1, 0, 5, 1], 0, [-0.25, 0.75]),
            ([5, 0, -1, 1], 1, [0.75, -0.25]),
        ] {
            let r = Region::clip(
                request(src, [0, 0, 3, 1]),
                [4, 1],
                [3, 1],
                false,
                false,
                None,
            )
            .unwrap();
            assert_eq!(r.area, [x, 0, 2, 1]);
            assert_eq!([r.uv[0][0], r.uv[1][0]], u);
        }
    }

    #[test]
    fn glint_extremes_cannot_overflow_or_cancel_a_single_pixel() {
        let (lo, hi) = (i32::MIN, i32::MAX);
        let full = [lo, lo, hi, hi];
        let r = Region::clip(
            request(full, full),
            [16; 2],
            [16; 2],
            false,
            false,
            Some([2, 3, hi, hi]),
        )
        .unwrap();
        assert_eq!(r.area, [2, 3, 14, 13]);
        assert_eq!(r.uv, [[0.125, 0.1875], [1., 0.1875], [0.125, 1.], [1., 1.]]);
        let r = Region::clip(
            request([lo + 6, hi, hi, lo + 2], [8, 9, 9, 10]),
            [4; 2],
            [16, 20],
            true,
            true,
            None,
        )
        .unwrap();
        assert_eq!(r.area, [8, 10, 1, 1]);
        assert_eq!(r.uv, [[0.625, 0.875]; 4]);
        // A long destination interval can also leave only one valid center.
        let r = Region::clip(
            request([lo, 0, hi, 1], [lo, 0, hi, 1]),
            [1, 1],
            [16384, 1],
            false,
            false,
            None,
        )
        .unwrap();
        assert_eq!(r.area, [0, 0, 1, 1]);
        assert_eq!(r.uv, [[0., 0.], [1., 0.], [0., 1.], [1., 1.]]);
    }

    #[test]
    fn degenerate_rectangles_and_disjoint_intersections_are_empty() {
        let unit = [0, 0, 1, 1];
        for r in [[0, 0, 0, 1], [0, 0, 1, 0], [-1, -1, 0, 0], [1, 0, 2, 1]] {
            for req in [request(r, unit), request(unit, r)] {
                assert!(Region::clip(req, [1; 2], [1; 2], true, false, None).is_none());
            }
        }
        for scissor in [
            [0, 0, 1, 0],
            [0, 0, -1, 1],
            [i32::MIN, 0, i32::MAX, 1],
            [i32::MAX, 1, 1, 1],
        ] {
            assert!(
                Region::clip(
                    request(unit, unit),
                    [1; 2],
                    [1; 2],
                    false,
                    true,
                    Some(scissor)
                )
                .is_none()
            );
        }
        for (src, dst) in [([1, 0], [1, 1]), ([1, 1], [0, 1])] {
            assert!(Region::clip(request(unit, unit), src, dst, false, false, None).is_none());
        }
    }

    // Independent brute-force oracle. Small integer coordinates make all
    // half-pixel weights exact in f64, including points on a source edge.
    fn pixel(
        req: Request,
        src: [u32; 2],
        pixel: [i32; 2],
        scissor: Option<[i32; 4]>,
    ) -> Option<[f64; 2]> {
        let mut uv = [0.; 2];
        for i in 0..2 {
            let [a, b] = [req.dst[i], req.dst[i + 2]].map(f64::from);
            let [l, r] = [req.src[i], req.src[i + 2]].map(f64::from);
            let p = f64::from(pixel[i]) + 0.5;
            if l == r
                || !(a.min(b)..a.max(b)).contains(&p)
                || scissor.is_some_and(|s| !(s[i]..s[i] + s[i + 2]).contains(&pixel[i]))
            {
                return None;
            }
            let s = ((b - p) * l + (p - a) * r) / (b - a);
            let bound = f64::from(src[i]);
            if !(0.0..bound).contains(&s) {
                return None;
            }
            uv[i] = s / bound;
        }
        Some(uv)
    }

    #[test]
    fn randomized_pixels_match_unclipped_endpoint_interpolation() {
        let mut seed = 0x1257_85a1u32;
        let mut draw = |n: u32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((u64::from(seed) * u64::from(n)) >> 32) as i32
        };
        let mut hits = 0;
        for i in 0..4096 {
            let src = std::array::from_fn(|_| draw(15) as u32 + 1);
            let dst = std::array::from_fn(|_| draw(15) as u32 + 1);
            let req = request(
                std::array::from_fn(|_| draw(28) - 8),
                std::array::from_fn(|_| draw(28) - 8),
            );
            let scissor = (i % 3 == 0).then(|| [draw(18) - 6, draw(18) - 6, draw(16), draw(16)]);
            let src_top = i & 1 != 0;
            let dst_top = i & 2 != 0;
            let region = Region::clip(req, src, dst, src_top, dst_top, scissor);
            if let Some(r) = region {
                let [x, y, w, h] = r.area;
                assert!(
                    x >= 0
                        && y >= 0
                        && w > 0
                        && h > 0
                        && x + w <= dst[0] as i32
                        && y + h <= dst[1] as i32
                );
                assert_eq!(r.uv[3], [r.uv[1][0], r.uv[2][1]]);
                assert!(r.uv.iter().flatten().all(|v| (-0.5..=1.5).contains(v)));
            }
            let mut visible = false;
            for y in 0..dst[1] as i32 {
                for x in 0..dst[0] as i32 {
                    let want = pixel(req, src, [x, y], scissor);
                    let row = if dst_top { dst[1] as i32 - 1 - y } else { y };
                    let got = region.filter(|r| {
                        let [l, b, w, h] = r.area;
                        (l..l + w).contains(&x) && (b..b + h).contains(&row)
                    });
                    assert_eq!(
                        got.is_some(),
                        want.is_some(),
                        "{req:?} pixel={x},{y} scissor={scissor:?}"
                    );
                    if let (Some(r), Some([u, v])) = (got, want) {
                        visible = true;
                        hits += 1;
                        let [l, b, w, h] = r.area;
                        let lerp = |a: f32, b: f32, i: i32, n: i32| {
                            f64::from(a)
                                + (f64::from(b) - f64::from(a)) * (f64::from(i) + 0.5)
                                    / f64::from(n)
                        };
                        let actual = [
                            lerp(r.uv[0][0], r.uv[1][0], x - l, w),
                            lerp(r.uv[0][1], r.uv[2][1], row - b, h),
                        ];
                        let expected = [u, if src_top { 1. - v } else { v }];
                        for lane in 0..2 {
                            assert!((actual[lane] - expected[lane]).abs() < 1e-7);
                        }
                    }
                }
            }
            assert_eq!(visible, region.is_some());
        }
        assert!(hits > 3000);
    }
}
