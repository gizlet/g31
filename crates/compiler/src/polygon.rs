//! Native post-vertex polygon boundaries. One invocation per possible
//! directed edge. Triangle edges occupy lanes 0..3, then the six canonical
//! clip planes and the enabled user planes. No GPU data is read on the host.
use g31_bifrost::{
    Error,
    polygon::{Builder, Kernel, Value},
};

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, Default)]
pub struct Layout {
    pub varyings: u8,
    pub flat_mask: u8,
    pub clip_mask: u8,
    pub point_size: bool,
    pub points: bool,
}
impl Layout {
    pub fn raster_stride(self) -> u32 {
        16 * (1 + u32::from(self.varyings) + u32::from(self.point_size))
    }
    pub fn raw_stride(self) -> u32 {
        self.raster_stride() + 16 * self.clip_mask.count_ones().div_ceil(4)
    }
    pub fn slots(self) -> u32 {
        9 + self.clip_mask.count_ones()
    }
    pub fn vertex_count(self) -> u32 {
        if self.points { 1 } else { 2 }
    }
}

/// State of the source polygon, before conversion to independent lines or
/// points. Face orientation is in GL coordinates, independent of storage Y.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub front_ccw: bool,
    pub cull_front: bool,
    pub cull_back: bool,
    pub first_provoking: bool,
    pub viewport: [u32; 2],
    pub depth_range: [f32; 2],
    pub factor: f32,
    pub units: f32,
    /// Bit i identifies a boundary edge from corner i to corner (i+1)%3.
    pub edges: u8,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            front_ccw: true,
            cull_front: false,
            cull_back: false,
            first_provoking: false,
            viewport: [1; 2],
            depth_range: [0., 1.],
            factor: 0.,
            units: 0.,
            edges: 7,
        }
    }
}
impl Params {
    pub fn uniforms(&self) -> Result<[f32; 12], Error> {
        if self.edges > 7
            || self.viewport.iter().any(|&v| v > 65536)
            || self.depth_range.iter().any(|v| !(0.0..=1.0).contains(v))
        {
            return Err(Error::InvalidExtent);
        }
        let [near, far] = self.depth_range;
        let keep = |cull: bool| u8::from(!self.viewport.contains(&0) && !cull) as f32;
        let inverse = |v: u32| 1. / v.max(1) as f32;
        let edge = |i: u32| f32::from((self.edges >> i) & 1);
        // Apply glDepthRange and polygon offset exactly once. D24 uses
        // two depth units per offset unit and NDC spans twice window depth.
        let values = [
            keep(self.cull_front),
            keep(self.cull_back),
            u8::from(self.first_provoking) as f32,
            far - near,
            near + far - 1. + self.units * (4. / 16777216.),
            inverse(self.viewport[0]),
            inverse(self.viewport[1]),
            2. * self.factor * (far - near).abs(),
            edge(0),
            edge(1),
            edge(2),
            if self.front_ccw { 1. } else { -1. },
        ];
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidUniform);
        }
        Ok(values)
    }
}

type V = Value;
type Triple = [V; 3];

pub fn compile(layout: Layout) -> Result<Kernel, Error> {
    if layout.varyings > 2 || layout.flat_mask >> layout.varyings != 0 {
        return Err(Error::InvalidTarget);
    }
    let b = Builder::new(
        layout.raw_stride() * 3,
        layout.raster_stride() * layout.vertex_count(),
        layout.slots(),
    )?;
    generate(&b, layout);
    b.finish()
}

fn dot(b: &Builder, a: Triple, v: Triple) -> V {
    b.add(
        b.add(b.mul(a[0], v[0]), b.mul(a[1], v[1])),
        b.mul(a[2], v[2]),
    )
}
fn cross(b: &Builder, a: Triple, v: Triple) -> Triple {
    std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        b.sub(b.mul(a[j], v[k]), b.mul(a[k], v[j]))
    })
}
fn min3(b: &Builder, d: Triple) -> V {
    b.min(d[0], b.min(d[1], d[2]))
}
fn max3(b: &Builder, d: Triple) -> V {
    b.max(d[0], b.max(d[1], d[2]))
}
fn abs(b: &Builder, x: V) -> V {
    b.max(x, b.sub(b.literal(0.), x))
}
fn div(b: &Builder, a: V, d: V) -> V {
    let zero = b.literal(0.);
    let den = b.eq(d, zero, b.literal(1.), d);
    b.eq(d, zero, zero, b.mul(a, b.rcp(den)))
}
fn ratio(b: &Builder, a: V, d: V) -> V {
    let zero = b.literal(0.);
    let one = b.literal(1.);
    b.eq(
        a,
        zero,
        zero,
        b.eq(
            d,
            zero,
            one,
            b.min(one, b.max(zero, div(b, a, b.sub(a, d)))),
        ),
    )
}
fn mix(b: &Builder, a: Triple, d: Triple, t: V) -> Triple {
    let u = b.sub(b.literal(1.), t);
    std::array::from_fn(|i| b.add(b.mul(a[i], u), b.mul(d[i], t)))
}
/// Endpoints in barycentric coordinates. For a triangle edge use the
/// corresponding unit vectors. For a new edge on a cutting plane, connect
/// the exit from the positive half-space to the entry, in polygon order.
fn candidate(b: &Builder, lane: V, plane: Triple) -> (Triple, Triple, V) {
    let zero = b.literal(0.);
    let one = b.literal(1.);
    let base: Triple = std::array::from_fn(|i| b.eq(lane, b.literal(i as f32), one, zero));
    let mut a = base;
    let mut d = [base[2], base[0], base[1]];
    for i in 0..3 {
        let j = (i + 1) % 3;
        let t = ratio(b, plane[i], plane[j]);
        let forward = b.ge(plane[i], zero, b.gt(zero, plane[j], one, zero), zero);
        let reverse = b.ge(plane[j], zero, b.gt(zero, plane[i], one, zero), zero);
        for k in 0..3 {
            let weight = if k == i {
                b.sub(one, t)
            } else if k == j {
                t
            } else {
                zero
            };
            a[k] = b.gt(forward, zero, weight, a[k]);
            d[k] = b.gt(reverse, zero, weight, d[k]);
        }
    }
    let original = dot(b, base, [b.uniform(8), b.uniform(9), b.uniform(10)]);
    let crossing = b.gt(
        zero,
        min3(b, plane),
        b.gt(max3(b, plane), zero, one, zero),
        zero,
    );
    (a, d, b.max(original, crossing))
}

/// A homogeneous rescaling leaves geometry and linearly interpolated
/// attributes unchanged. Clamp the reciprocal operand to normal floats so
/// even a MAX or subnormal input never requires an infinite scale.
fn reciprocal_scale(b: &Builder, peak: V) -> V {
    let small = b.literal(f32::from_bits(3 << 23));
    let large = b.literal(f32::from_bits(251 << 23));
    b.rcp(b.min(large, b.max(small, peak)))
}
fn generate(b: &Builder, layout: Layout) {
    let zero = b.literal(0.);
    let one = b.literal(1.);
    let lane = b.local_x();
    let source = |field: u32| -> Triple {
        std::array::from_fn(|v| b.load(v as u32 * layout.raw_stride() + field))
    };
    let peak = [source(0), source(4), source(8), source(12)]
        .into_iter()
        .map(|triple| max3(b, triple.map(|v| abs(b, v))))
        .reduce(|a, d| b.max(a, d))
        .unwrap();
    let inv = reciprocal_scale(b, peak);
    // Avoid perturbing ordinary clip-space inputs and keep all three
    // vertices on exactly the same scale, including their W components.
    let scale = b.gt(
        peak,
        b.literal(1024.),
        inv,
        b.gt(b.literal(1. / 1024.), peak, inv, one),
    );
    let position = |field| source(field).map(|v| b.mul(v, scale));
    let [x, y, z, w] = [position(0), position(4), position(8), position(12)];
    let distances = |i: u32| -> Triple {
        if i < 6 {
            let xyz = [x, y, z][i as usize / 2];
            std::array::from_fn(|k| {
                if i.is_multiple_of(2) {
                    b.add(w[k], xyz[k])
                } else {
                    b.sub(w[k], xyz[k])
                }
            })
        } else {
            // Each user plane is an independent homogeneous inequality.
            // Normalize before subtractions, products or coincidence tests.
            let raw = source(layout.raster_stride() + 4 * (i - 6));
            let inv = reciprocal_scale(b, max3(b, raw.map(|v| abs(b, v))));
            raw.map(|v| b.mul(v, inv))
        }
    };
    // For an original edge no additional plane is selected. Giving all
    // three corners a positive distance ensures candidate keeps its bases.
    let mut plane = [one; 3];
    for slot in 3..layout.slots() {
        let distances = distances(slot - 3);
        plane = std::array::from_fn(|i| b.eq(lane, b.literal(slot as f32), distances[i], plane[i]));
    }
    let (start, stop, mut live) = candidate(b, lane, plane);
    let mut lo = zero;
    let mut hi = one;
    for slot in 3..layout.slots() {
        let other = distances(slot - 3);
        let id = b.literal(slot as f32);
        // A single half-space owns each cut. A later coincident plane
        // must not generate a second fragment on the same boundary.
        let a = dot(b, other, start);
        let d = dot(b, other, stop);
        let aligned = cross(b, plane, other);
        let same = b.eq(max3(b, aligned.map(|x| abs(b, x))), zero, one, zero);
        let crosses = b.gt(
            zero,
            min3(b, other),
            b.gt(max3(b, other), zero, same, zero),
            zero,
        );
        let duplicate = b.gt(lane, id, crosses, zero);
        live = b.gt(duplicate, zero, zero, live);
        let skip = b.eq(lane, id, one, crosses);
        let a = b.gt(skip, zero, one, a);
        let d = b.gt(skip, zero, one, d);
        live = b.ge(b.max(a, d), zero, live, zero);
        let t = ratio(b, a, d);
        lo = b.gt(zero, a, b.max(lo, t), lo);
        hi = b.gt(zero, d, b.min(hi, t), hi);
    }
    live = b.gt(hi, lo, live, zero);
    let a = mix(b, start, stop, lo);
    let d = mix(b, start, stop, hi);
    if layout.points {
        // Do not turn the intersection of a triangulation diagonal and
        // a clip plane into an extra point on a straight polygon edge.
        for i in 0..3 {
            let opposite = (i + 2) % 3;
            let interior = b.min(a[i], a[(i + 1) % 3]);
            let seam = b.eq(a[opposite], zero, b.gt(interior, zero, one, zero), zero);
            live = b.gt(
                b.uniform(8 + i as u8),
                zero,
                live,
                b.gt(seam, zero, zero, live),
            );
        }
    }
    // det(X,Y,W) keeps the original orientation even when a corner is
    // behind the eye. Surviving vertices have positive homogeneous W.
    let yw = cross(b, y, w);
    let area = dot(b, x, yw);
    // Apply CW before testing the sign. Both signs of zero are back-facing.
    let facing = b.gt(b.mul(area, b.uniform(11)), zero, b.uniform(0), b.uniform(1));
    live = b.gt(facing, zero, live, zero);
    let wa = dot(b, a, w);
    let wd = dot(b, d, w);
    live = b.gt(b.min(wa, wd), zero, live, zero);
    // dz/dx and dz/dy of the original polygon in NDC. Use its slope
    // for both endpoints, including those generated by clipping.
    let slope_x = abs(b, div(b, dot(b, z, yw), area));
    let slope_y = abs(b, div(b, dot(b, z, cross(b, w, x)), area));
    let slope = b.max(b.mul(slope_x, b.uniform(5)), b.mul(slope_y, b.uniform(6)));
    let bias = b.add(b.uniform(4), b.mul(b.uniform(7), slope));
    let minus = b.literal(-1.);
    let two = b.literal(2.);
    for i in 0..layout.vertex_count() {
        let (weights, rhw) = if i == 0 { (a, wa) } else { (d, wd) };
        let out = i * layout.raster_stride();
        let bounded = |v: V| b.min(rhw, b.max(b.sub(zero, rhw), v));
        let nx = bounded(dot(b, x, weights));
        let ny = bounded(dot(b, y, weights));
        let nz = b.add(b.mul(b.uniform(3), div(b, dot(b, z, weights), rhw)), bias);
        let nz = b.mul(b.max(minus, b.min(one, nz)), rhw);
        // Rejected segments have both endpoints outside the far plane.
        b.store4(
            out,
            [
                b.gt(live, zero, nx, zero),
                b.gt(live, zero, ny, zero),
                b.gt(live, zero, nz, two),
                b.gt(live, zero, rhw, one),
            ],
        );
        for stream in 0..layout.varyings {
            let base = 16 + u32::from(stream) * 16;
            let flat = layout.flat_mask & (1 << stream) != 0;
            let vector = std::array::from_fn(|j| {
                let field = source(base + j as u32 * 4);
                let lane = if flat {
                    b.gt(b.uniform(2), zero, field[0], field[2])
                } else {
                    dot(b, weights, field)
                };
                b.gt(live, zero, lane, zero)
            });
            b.store4(out + base, vector);
        }
        if layout.point_size {
            let at = layout.raster_stride() - 16;
            let point = dot(b, weights, source(at));
            b.store4(out + at, [b.gt(live, zero, point, one), zero, zero, zero]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_invalid_layout_and_per_draw_state_before_dispatch() {
        for layout in [
            Layout {
                varyings: 3,
                ..Layout::default()
            },
            Layout {
                varyings: 1,
                flat_mask: 2,
                ..Layout::default()
            },
        ] {
            assert!(matches!(compile(layout), Err(Error::InvalidTarget)));
        }
        let p = Params::default();
        for bad in [
            Params { edges: 8, ..p },
            Params {
                viewport: [1, 65537],
                ..p
            },
            Params {
                depth_range: [f32::NAN, 1.],
                ..p
            },
            Params {
                depth_range: [0., -0.01],
                ..p
            },
            Params {
                factor: f32::MAX,
                ..p
            },
            Params {
                units: f32::INFINITY,
                ..p
            },
        ] {
            assert!(bad.uniforms().is_err());
        }
        let empty = Params {
            viewport: [0, 128],
            ..p
        }
        .uniforms()
        .unwrap();
        assert_eq!(empty[..2], [0.; 2]);
    }
    #[test]
    fn bounded_geometry_layout_compiles_all_plane_and_output_counts() {
        for varyings in 0..=2 {
            for point_size in [false, true] {
                for points in [false, true] {
                    for clip_mask in [0, 1, 0x81, 0x49, 0x95, 0xab, 0xf3, 0xfe, 0xff] {
                        let layout = Layout {
                            varyings,
                            point_size,
                            points,
                            clip_mask,
                            flat_mask: 0,
                        };
                        let k = compile(layout).unwrap();
                        assert_eq!(k.uniform_words(), 12);
                        assert_eq!(k.local(), layout.slots());
                        assert_eq!(k.input_stride(), layout.raw_stride() * 3);
                        assert_eq!(
                            k.output_stride(),
                            layout.raster_stride() * layout.vertex_count()
                        );
                        assert_eq!(k.code().len() % 16, 0);
                    }
                }
            }
        }
    }
}
