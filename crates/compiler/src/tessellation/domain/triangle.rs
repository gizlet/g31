use super::*;

/// A corner of ring k is the intersection of two perpendiculars
/// through the k-th subdivisions of the initial, equally levelled edges.
/// Its two small barycentric coordinates are 2/3 of that distance.
fn coordinate<'a>(axis: S<'a>, edge: Edge<'a>, ring: S<'a>, j: S<'a>) -> Coord<'a> {
    let zero = j.lit(0.);
    let one = j.lit(1.);
    // Quantize the perpendicular distance too. Each projected endpoint
    // then lies on a common 2^-23 grid, so u + v remains exactly constant
    // along the w edge even for an almost collapsed fractional segment.
    let d = (edge.at(ring) * (2. / 3.) * SCALE + 0.5).floor() * (1. / SCALE);
    let length = edge.n - ring * 2.;
    let t = edge.at(j + ring);
    // Explicit corner values give the two incident edges identical bits.
    let far = one - d * 2.;
    let a = j
        .eq(zero)
        .pick(far, j.eq(length).pick(d, one - t - d * 0.5));
    let c = j.eq(zero).pick(d, j.eq(length).pick(far, t - d * 0.5));
    let center = [j.lit(1. / 3.); 3];
    length
        .eq(zero)
        .pick(center, choose(axis, [[d, a, c], [c, d, a], [a, c, d]]))
}

pub(super) fn generate<'a>(
    slot: S<'a>,
    mode: Mode,
    limit: u32,
    outer: [Edge<'a>; 3],
    inner: Edge<'a>,
) -> (Primitive<'a>, S<'a>) {
    let zero = slot.lit(0.);
    let one = slot.lit(1.);
    let simple = outer
        .into_iter()
        .fold(inner.n.eq(one), |p, e| p * e.n.eq(one));
    let inner = inner.promote(mode.spacing);
    let outer_count = outer.into_iter().fold(zero, |n, e| n + e.n);
    let first = if mode.points {
        outer_count
    } else {
        outer_count + (inner.n - 2.) * 3.
    };
    // Each concentric ring has two fewer segments per side. The last
    // odd ring is a single triangle. An even ring ends at the center.
    let mut start = first;
    let mut ring = zero;
    let mut j = slot;
    let max_rings = limit.div_ceil(2);
    for k in 1..=max_rings {
        let sides = inner.n - (2 * k) as f32;
        let active = if mode.points {
            zero.lt(sides + 1.)
        } else {
            zero.lt(sides)
        };
        let at = active * start.lt(slot + 1.);
        ring = at.pick(slot.lit(k as f32), ring);
        j = at.pick(slot - start, j);
        let size = if mode.points {
            (sides * 3.).max(one)
        } else {
            ((sides - 1.) * 6.).max(one)
        };
        start = start + active * size;
    }
    let sides = inner.n - ring * 2.;
    let on_outer = ring.eq(zero);
    let counts = outer.map(|e| {
        let n = on_outer.pick(e.n, sides);
        if mode.points {
            n
        } else {
            n + (sides - 2.).max(zero)
        }
    });
    let (axis, step, _) = side(j, counts);
    let e = on_outer.pick(choose(axis, outer), inner);
    let point = |i| coordinate(axis, e, ring, i);
    let result = if mode.points {
        [point(step); 3]
    } else {
        let strip = strip(
            step,
            on_outer.pick(e.n, sides),
            (sides - 2.).max(zero),
            point,
            |i| coordinate(axis, inner, ring + 1., i),
        );
        let last = [zero, one, slot.lit(2.)].map(|side| coordinate(side, inner, ring, zero));
        sides.eq(one).pick(last, strip)
    };
    let corners = [[zero, zero, one], [one, zero, zero], [zero, one, zero]];
    let base = if mode.points {
        [choose(slot, corners); 3]
    } else {
        corners
    };
    (
        simple.pick(base, result),
        simple.pick(slot.lit(if mode.points { 3. } else { 1. }), start),
    )
}
