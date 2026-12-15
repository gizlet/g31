use super::*;

pub(super) fn generate<'a>(
    slot: S<'a>,
    mode: Mode,
    outer: [Edge<'a>; 4],
    inner: [Edge<'a>; 2],
) -> (Primitive<'a>, S<'a>) {
    let zero = slot.lit(0.);
    let one = slot.lit(1.);
    let simple = outer
        .into_iter()
        .chain(inner)
        .fold(one, |v, e| v * e.n.eq(one));
    let [x, y] = inner.map(|e| e.promote(mode.spacing));
    let inset = [y, x, y, x];
    let across = [x, y, x, y];
    let counts = std::array::from_fn(|i| {
        if mode.points {
            outer[i].n
        } else {
            outer[i].n + inset[i].n - 2.
        }
    });
    let (edge, j, boundary) = side::<4>(slot, counts);
    let a = choose(edge, outer);
    let c = choose(edge, inset);
    let d = choose(edge, across).at(one);
    // Walk left, bottom, right and top in CCW order. The inner
    // contour can collapse to a point or a single segment.
    let project = |t: S<'a>, r: S<'a>| {
        choose(
            edge,
            [
                [r, one - t, zero],
                [t, r, zero],
                [one - r, t, zero],
                [one - t, one - r, zero],
            ],
        )
    };
    let edge_point = |i| project(a.at(i), zero);
    let index = (slot - boundary).max(zero);
    let (outline, interior, inside) = if mode.points {
        let columns = x.n - 1.;
        let row = index.div_floor(columns);
        let column = index - row * columns;
        let p = [x.at(column + 1.), y.at(row + 1.), zero];
        ([edge_point(j); 3], [p; 3], columns * (y.n - 1.))
    } else {
        let band = strip(j, a.n, c.n - 2., edge_point, |i| project(c.at(i + 1.), d));
        let cell = (index * 0.5).floor();
        let columns = x.n - 2.;
        let row = cell.div_floor(columns);
        let col = cell - row * columns;
        let left = x.at(col + 1.);
        let right = x.at(col + 2.);
        let bottom = y.at(row + 1.);
        let top = y.at(row + 2.);
        let p = [left, bottom, zero];
        let q = [right, top, zero];
        let tri =
            (index - cell * 2.).pick([p, q, [left, top, zero]], [p, [right, bottom, zero], q]);
        (band, tri, columns * (y.n - 2.) * 2.)
    };
    let result = slot.lt(boundary).pick(outline, interior);
    let corners = [
        [zero, zero, zero],
        [one, zero, zero],
        [one, one, zero],
        [zero, one, zero],
    ];
    let [p, q, r, s] = corners;
    let base = if mode.points {
        [choose(slot, corners); 3]
    } else {
        slot.pick([p, r, s], [p, q, r])
    };
    (
        simple.pick(base, result),
        simple.pick(
            slot.lit(if mode.points { 4. } else { 2. }),
            boundary + inside,
        ),
    )
}
