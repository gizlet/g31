//! Construct the subdivision on the GPU. All decisions involving a
//! control-shader result are SSA selections, including patch rejection.
use super::*;
use std::ops::{Add, Mul, Sub};
mod quad;
mod triangle;

#[derive(Clone, Copy)]
struct S<'a> {
    b: &'a Builder,
    v: Value,
}
const SCALE: f32 = 4194304.;
type Coord<'a> = [S<'a>; 3];
type Primitive<'a> = [Coord<'a>; 3];

trait Select<'a>: Copy {
    fn select(test: S<'a>, a: Self, b: Self) -> Self;
}
impl<'a> Select<'a> for S<'a> {
    fn select(t: S<'a>, a: Self, b: Self) -> Self {
        if a.v == b.v {
            return a;
        }
        t.with(t.b.gt(t.v, t.b.literal(0.), a.v, b.v))
    }
}
impl<'a, T: Select<'a>, const N: usize> Select<'a> for [T; N] {
    fn select(t: S<'a>, a: Self, b: Self) -> Self {
        std::array::from_fn(|i| T::select(t, a[i], b[i]))
    }
}
impl<'a> S<'a> {
    fn with(self, v: Value) -> Self {
        Self { b: self.b, v }
    }
    fn lit(self, x: f32) -> Self {
        self.with(self.b.literal(x))
    }
    fn floor(self) -> Self {
        self.with(self.b.floor(self.v))
    }
    fn ceil(self) -> Self {
        self.lit(0.) - (self.lit(0.) - self).floor()
    }
    fn min(self, y: Self) -> Self {
        self.with(self.b.min(self.v, y.v))
    }
    fn max(self, y: Self) -> Self {
        self.with(self.b.max(self.v, y.v))
    }
    fn lt(self, y: Self) -> Self {
        self.with(
            self.b
                .gt(y.v, self.v, self.b.literal(1.), self.b.literal(0.)),
        )
    }
    fn eq(self, y: Self) -> Self {
        self.with(
            self.b
                .eq(self.v, y.v, self.b.literal(1.), self.b.literal(0.)),
        )
    }
    fn pick<T: Select<'a>>(self, a: T, b: T) -> T {
        T::select(self, a, b)
    }
    fn div_floor(self, y: Self) -> Self {
        self.with(quotient(self.b, self.v, y.v))
    }
    fn inverse(self) -> Self {
        let guess = self.with(self.b.rcp(self.v));
        guess * (self.lit(2.) - self * guess)
    }
}
macro_rules! binary {
    ($op:ident,$f:ident) => {
        impl $op for S<'_> {
            type Output = Self;
            fn $f(self, rhs: Self) -> Self {
                self.with(self.b.$f(self.v, rhs.v))
            }
        }
        impl $op<f32> for S<'_> {
            type Output = Self;
            fn $f(self, rhs: f32) -> Self {
                self.$f(self.lit(rhs))
            }
        }
    };
}
binary!(Add, add);
binary!(Mul, mul);
binary!(Sub, sub);

/// A fractional edge has two symmetric short segments at its ends.
/// Evaluate only the near half, then reflect. Quantization to a binary
/// grid keeps both subtractions from 1 exact, including at reversed joins.
#[derive(Clone, Copy)]
struct Edge<'a> {
    n: S<'a>,
    f: S<'a>,
}
impl<'a> Select<'a> for Edge<'a> {
    fn select(t: S<'a>, a: Self, b: Self) -> Self {
        Self {
            n: t.pick(a.n, b.n),
            f: t.pick(a.f, b.f),
        }
    }
}
impl<'a> Edge<'a> {
    fn new(x: S<'a>, spacing: Spacing) -> Self {
        let (lo, hi) = match spacing {
            Spacing::Even => (2., 64.),
            Spacing::Odd => (1., 63.),
            Spacing::Equal => (1., 64.),
        };
        // A NaN outer level discards the entire patch. Map inner NaNs
        // to the low endpoint before conversion to a segment index.
        let f = x.lit(lo).lt(x).pick(x, x.lit(lo)).min(x.lit(hi));
        let n = match spacing {
            Spacing::Equal => f.ceil(),
            Spacing::Even => (f * 0.5).ceil() * 2.,
            Spacing::Odd => ((f - 1.) * 0.5).ceil() * 2. + 1.,
        };
        Self {
            n,
            f: if spacing == Spacing::Equal { n } else { f },
        }
    }
    fn promote(self, spacing: Spacing) -> Self {
        self.n
            .eq(self.n.lit(1.))
            .pick(Self::new(self.n.lit(1. + 1. / 1048576.), spacing), self)
    }
    fn at(self, index: S<'a>) -> S<'a> {
        let zero = self.n.lit(0.);
        let one = self.n.lit(1.);
        let d = index.min(self.n - index);
        let near = (d + (self.f - self.n) * 0.5) * self.f.inverse();
        let snapped = (near * SCALE + 0.5).floor() * (1. / SCALE);
        let near = zero.lt(d).pick(snapped.max(self.n.lit(1. / SCALE)), zero);
        let symmetric = (index * 2.).eq(self.n).pick(self.n.lit(0.5), near);
        (self.n * 0.5).lt(index).pick(one - symmetric, symmetric)
    }
}

/// Triangulate a strip between two consistently directed edges. Advance
/// exactly one endpoint each step, even with entirely different lengths.
fn strip<'a>(
    j: S<'a>,
    n: S<'a>,
    m: S<'a>,
    outer: impl Fn(S<'a>) -> Coord<'a>,
    inner: impl Fn(S<'a>) -> Coord<'a>,
) -> Primitive<'a> {
    let a = (j * n).div_floor(n + m);
    let next = ((j + 1.) * n).div_floor(n + m);
    let c = j - a;
    let left = outer(a);
    let right = inner(c);
    [left, a.lt(next).pick(outer(a + 1.), inner(c + 1.)), right]
}

/// Return the edge containing the given lane and its local index.
fn side<'a, const N: usize>(slot: S<'a>, sizes: [S<'a>; N]) -> (S<'a>, S<'a>, S<'a>) {
    let mut prefix = slot.lit(0.);
    let mut edge = prefix;
    let mut local = slot;
    for (i, n) in sizes.into_iter().enumerate() {
        let live = (prefix + n).lt(slot + 1.);
        prefix = prefix + n;
        if i + 1 < N {
            edge = live.pick(slot.lit((i + 1) as f32), edge);
            local = live.pick(slot - prefix, local);
        }
    }
    (edge, local, prefix)
}
fn choose<'a, T: Select<'a>, const N: usize>(edge: S<'a>, values: [T; N]) -> T {
    let mut v = values[0];
    for (i, &x) in values.iter().enumerate().skip(1) {
        v = edge.eq(edge.lit(i as f32)).pick(x, v)
    }
    v
}

fn isolines<'a>(
    slot: S<'a>,
    rows: Edge<'a>,
    line: Edge<'a>,
    points: bool,
) -> (Primitive<'a>, S<'a>) {
    let cols = line.n + f32::from(points);
    let y = slot.div_floor(cols);
    let x = slot - y * cols;
    let v = rows.at(y);
    let pos = |t| [line.at(t), v, x.lit(0.)];
    ([pos(x), pos(x + 1.), pos(x)], rows.n * cols)
}

pub(super) struct Output {
    pub slot: Value,
    pub valid: Value,
    pub coords: [[Value; 3]; 3],
}

pub(super) fn builder(mode: Mode, limit: u32, input: u32, stride: u32) -> Result<Builder, Error> {
    let n = slots(mode, limit)?;
    let lanes = n.min(64);
    Builder::new_grouped(input, stride, lanes, n / lanes)
}

pub(super) fn generate(b: &Builder, mode: Mode, limit: u32) -> Result<Output, Error> {
    let n = slots(mode, limit)?;
    let s = S { b, v: b.local_x() };
    let slot = if n <= 64 {
        s
    } else {
        let id = s.with(b.global_x());
        id - (id * (1. / n as f32)).floor() * n as f32
    };
    let mut live = s.lit(1.);
    let outer: [Edge<'_>; 4] = std::array::from_fn(|i| {
        let x = s.with(b.load(16 + 4 * i as u32));
        let count = match mode.domain {
            Domain::Isolines => 2,
            Domain::Quads => 4,
            Domain::Triangles => 3,
        };
        if i < count {
            live = live * s.lit(0.).lt(x);
        }
        let spacing = if i == 0 && mode.domain == Domain::Isolines {
            Spacing::Equal
        } else {
            mode.spacing
        };
        Edge::new(x, spacing)
    });
    let inner = |i| Edge::new(s.with(b.load(i)), mode.spacing);
    let (mut vertices, count) = match mode.domain {
        Domain::Isolines => isolines(slot, outer[0], outer[1], mode.points),
        Domain::Quads => quad::generate(slot, mode, outer, [inner(32), inner(36)]),
        Domain::Triangles => {
            triangle::generate(slot, mode, limit, [outer[0], outer[1], outer[2]], inner(32))
        }
    };
    if mode.clockwise && primitive_width(mode) == 3 {
        vertices.swap(1, 2);
    }
    let valid = live * slot.lt(count);
    Ok(Output {
        slot: slot.v,
        valid: valid.v,
        coords: vertices.map(|c| c.map(|s| s.v)),
    })
}
