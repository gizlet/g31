//! Passes that keep what their images have. The GPU has to read it back only where draws
//! leave something of it, and has nothing to do in tiles that none of them reaches.
use super::draws::PreparedDraw;
use super::{BlendMode, Primitive, Program, XyPair, preload, two_tris_cover_unit_square};
use g31_linux::{Buffer, RawAttrFmt, RawMesh};

#[derive(Clone, Copy)]
pub(super) enum Coverage {
    /// The existing two-triangle fullscreen replacement proof.
    Pair(XyPair),
    /// Conservative bounds for a compact mesh in normalized clip coordinates.
    Clip { slot: u8, bounds: [f32; 4] },
}

/// No runtime uniform values or evaluated shaders enter the mesh cache. A
/// derived position, an unknown scale, or perspective falls back to scissor.
fn direct_xy(program: &Program) -> Option<u8> {
    let pos = program.affine_pos2d()?;
    (pos.inv_w == 1.
        && pos.sx.eval(&[])? == 1.
        && pos.sy.eval(&[])? == 1.
        && pos.bx.eval(&[])? == 0.
        && pos.by.eval(&[])? == 0.)
        .then_some(pos.attr)
}

impl Coverage {
    pub(super) fn from_mesh(program: &Program, raw: &RawMesh) -> Option<Self> {
        let slot = direct_xy(program)?;
        let attr = raw
            .attrs
            .get(..usize::from(raw.n_attrs))?
            .get(usize::from(slot))?;
        if !matches!(
            attr.fmt,
            RawAttrFmt::F32_2 | RawAttrFmt::F32_3 | RawAttrFmt::F32_4
        ) || !raw.unique.is_empty()
            || raw.min_id != 0
        {
            return None;
        }
        let bytes = raw
            .bufs
            .get(usize::from(attr.buf_idx))?
            .as_slice()
            .get(attr.offset..)?;
        let bounds = vertex_bounds(bytes, attr.stride, raw.n_verts)?;
        Some(Self::Clip { slot, bounds })
    }
}

fn vertex_bounds(bytes: &[u8], stride: usize, count: usize) -> Option<[f32; 4]> {
    if count < 3 || stride < 8 {
        return None;
    }
    // Include the complete rebased vertex span. Unreferenced vertices can
    // only enlarge this rectangle. No extra BO access or index replay.
    let mut b = [1.0f32, 1., -1., -1.];
    for i in 0..count {
        let xy = bytes.get(i.checked_mul(stride)?..)?.first_chunk::<8>()?;
        for (lane, value) in xy.as_chunks::<4>().0.iter().enumerate() {
            let v = f32::from_le_bytes(*value);
            if !(-1.0..=1.0).contains(&v) {
                return None;
            }
            b[lane] = b[lane].min(v);
            b[lane + 2] = b[lane + 2].max(v);
        }
    }
    Some(b)
}

/// The pixels that a draw can change, as far as the CPU finds out. `quiet` says of a
/// buffer that no job writes to it.
pub(super) fn reach(
    size: [u32; 2],
    draw: &PreparedDraw<'_>,
    quiet: impl Fn(&Buffer) -> bool,
) -> Option<[i32; 4]> {
    let (place, primitive) = (draw.place, draw.primitive());
    let window = [place.viewport, place.scissor];
    let bounds = match primitive {
        Primitive::Triangles => draw.mesh.bounds(draw.shader, draw.uniforms, quiet),
        Primitive::Points | Primitive::Lines => None,
    };
    let Some(bounds) = bounds else {
        return draw_bounds(size, window, primitive, draw.shader, draw.coverage);
    };
    let full = [0, 0, size[0] as i32, size[1] as i32];
    let [viewport, mut rect] = window.map(|rect| rect.unwrap_or(full));
    for axis in 0..2 {
        let half = f64::from(viewport[axis + 2]) / 2.;
        let pixel = |v: f32| f64::from(viewport[axis]) + half * (1. + f64::from(v));
        // A pixel more for everything that is rounded. What is outside of the viewport
        // is cut off.
        let end = viewport[axis].saturating_add(viewport[axis + 2]);
        let min = (pixel(bounds[axis]).floor() as i32 - 1).max(viewport[axis]);
        let max = (pixel(bounds[axis + 2]).ceil() as i32 + 1).min(end);
        let end = rect[axis].saturating_add(rect[axis + 2]);
        let (min, max) = (min.max(rect[axis]), max.min(end));
        // A draw without any pixel takes one.
        rect[axis] = min.min(end - 1).max(rect[axis]);
        rect[axis + 2] = (max - min).max(1);
    }
    Some(rect)
}

/// Apply the current framebuffer dimensions each time the cached mesh is
/// drawn. Rasterization never leaves the convex hull of a triangle. Round
/// both ends out and pad by a whole pixel for viewport/subpixel quantization.
pub(super) fn draw_bounds(
    size: [u32; 2],
    [viewport, scissor]: [Option<[i32; 4]>; 2],
    primitive: Primitive,
    program: &Program,
    coverage: Option<&Coverage>,
) -> Option<[i32; 4]> {
    let Some(&Coverage::Clip { slot, bounds }) = coverage else {
        return scissor;
    };
    if primitive != Primitive::Triangles || viewport.is_some() || direct_xy(program) != Some(slot) {
        return scissor;
    }
    let mut rect = scissor.unwrap_or([0, 0, size[0] as i32, size[1] as i32]);
    for axis in 0..2 {
        let pixel = |v: f32| (f64::from(v) + 1.) * 0.5 * f64::from(size[axis]);
        let min = (pixel(bounds[axis]).floor() as i32 - 1).max(rect[axis]);
        let max = (pixel(bounds[axis + 2]).ceil() as i32 + 1)
            .min(rect[axis].saturating_add(rect[axis + 2]));
        if min >= max {
            return scissor;
        }
        rect[axis] = min;
        rect[axis + 2] = max - min;
    }
    Some(rect)
}

/// The tiles with these parts of the images, the first and the last one of each side. None for
/// all of them.
pub(super) fn tiles(
    size: [u32; 2],
    parts: impl Iterator<Item = Option<[i32; 4]>>,
) -> Option<[u32; 4]> {
    let mut bounds = [i32::MAX, i32::MAX, 0, 0];
    for part in parts {
        let [x, y, width, height] = part?;
        if x < 0 || y < 0 || width <= 0 || height <= 0 {
            return None;
        }
        bounds[0] = bounds[0].min(x);
        bounds[1] = bounds[1].min(y);
        bounds[2] = bounds[2].max(x.saturating_add(width));
        bounds[3] = bounds[3].max(y.saturating_add(height));
    }
    preload::tile_bounds(size, bounds)
}

/// Whether a draw gives every pixel of the first `count` colors a new value, as far as the
/// CPU finds out. Nobody has to read what they have then.
pub(super) fn replaces(draw: &PreparedDraw<'_>, size: [u32; 2], count: usize) -> bool {
    let (program, state) = (draw.shader, &draw.variant.raster);
    let slots = ((1u16 << count) - 1) as u8;
    let (blends, masks) = (&draw.variant.blends, &draw.variant.masks);
    if program.may_discard()
        || program.restores_depth()
        || program.writes_depth()
        || program.reads_tile()
        || program.output_mask() & slots != slots
        || state.primitive != Primitive::Triangles
        || state.depth.is_some()
        || state.stencil.is_some()
        || state.cull_front
        || state.cull_back
        || state.alpha_to_coverage
        || state.sample_mask & 15 != 15
        || blends[..count].iter().any(|b| *b != BlendMode::Replace)
        || masks[..count].iter().any(|mask| mask & 15 != 15)
    {
        return false;
    }
    let full = [0, 0, size[0] as i32, size[1] as i32];
    let inside = |s: [i32; 4]| s[0] > 0 || s[1] > 0 || s[2] < full[2] || s[3] < full[3];
    if draw.place.viewport.is_some_and(|v| v != full) || draw.place.scissor.is_some_and(inside) {
        return false;
    }
    let (Some(Coverage::Pair(pair)), Some(place)) = (draw.coverage, program.affine_pos2d()) else {
        return false;
    };
    let depth = place.z.eval(draw.uniforms);
    if !depth.is_some_and(|z| (z * place.inv_w).abs() <= 1.) {
        return false;
    }
    let mut points = [[[0.; 2]; 3]; 2];
    for (to, from) in points.iter_mut().flatten().zip(pair.iter().flatten()) {
        match place.eval(*from, draw.uniforms) {
            Some(point) => *to = point,
            None => return false,
        }
    }
    two_tris_cover_unit_square(points)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(expr: &str) -> Program {
        use g31_compiler::graphics::{Stage, compile_general_shader, link};
        let vs = format!(
            "#version 300 es\nlayout(location=0) in vec2 pos; uniform vec2 shift; void main() {{gl_Position = vec4({expr}, 0., 1.);}}"
        );
        let fs = "#version 300 es\nprecision highp float; out vec4 c; void main(){c = vec4(1.);}";
        link(
            &compile_general_shader(Stage::Vertex, &vs).unwrap(),
            &compile_general_shader(Stage::Fragment, fs).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn direct_positions_only_tighten_the_load_and_never_the_application_scissor() {
        use g31_linux::{RawAttrSpec, RawBuf};
        let attrs = [RawAttrSpec {
            fmt: RawAttrFmt::F32_2,
            buf_idx: 0,
            offset: 4,
            stride: 12,
        }; g31_linux::MAX_ATTRIBUTES];
        let raw = RawMesh {
            bufs: vec![RawBuf::Owned(
                [7f32, -0.5, 0., 7., 0., 0., 7., 0., 0.5, 7., -0.5, 0.5]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )],
            raw_indices: RawBuf::Owned(vec![]),
            n_verts: 4,
            n_attrs: 1,
            unique: vec![],
            min_id: 0,
            attrs,
            indices_len: 0,
            index_offset: 0,
            input_bytes: 0,
            compact: None,
        };
        let direct = program("pos");
        let coverage = Coverage::from_mesh(&direct, &raw);
        let scissor = Some([20, 15, 100, 70]);
        let bounds = |size, window, primitive, program| {
            draw_bounds(size, window, primitive, program, coverage.as_ref())
        };
        let (size, window, all) = ([128, 96], [None, scissor], Primitive::Triangles);
        let part = bounds(size, window, all, &direct);
        assert_eq!(part, Some([31, 47, 34, 26]));
        let part = bounds([64, 64], window, all, &direct);
        assert_eq!(part, Some([20, 31, 13, 18]));
        for primitive in [Primitive::Lines, Primitive::Points] {
            assert_eq!(bounds(size, window, primitive, &direct), scissor);
        }
        let others = [program("pos + shift"), program("pos * 0.5")];
        for other in &others {
            assert_ne!(other.id(), direct.id());
            assert!(Coverage::from_mesh(other, &raw).is_none());
            assert_eq!(bounds(size, window, all, other), scissor);
        }
        let elsewhere = [Some([5, 2, 128, 96]), scissor];
        assert_eq!(bounds(size, elsewhere, all, &direct), scissor);
    }

    #[test]
    fn unknown_or_clipped_vertices_retain_the_original_load_region() {
        assert!(vertex_bounds(&[0; 23], 8, 3).is_none());
        assert!(vertex_bounds(&[0; 24], usize::MAX, 3).is_none());
        assert!(vertex_bounds(&[0; 24], 4, 3).is_none());
        for bad in [f32::NAN, f32::INFINITY, -1.01, 1.01] {
            let mut bytes = [0; 24];
            bytes[20..].copy_from_slice(&bad.to_le_bytes());
            assert!(vertex_bounds(&bytes, 8, 3).is_none());
        }
    }

    #[test]
    fn fullscreen_replacement_needs_an_exact_shared_diagonal() {
        use super::super::two_tris_cover_unit_square as covers;
        let [a, b, c, d] = [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]];
        assert!(covers([[a, b, c], [c, d, a]]));
        assert!(covers([[b, a, d], [b, d, c]]));
        assert!(!covers([[a, b, c], [a, b, d]]));
        assert!(!covers([[a, b, c], [a, a, d]]));
        assert!(!covers([[a, b, c], [a, b, c]]));
        assert!(!covers([[a, b, c], [a, c, [-0.99992, 1.]]]));
        assert!(!covers([[a, b, c], [a, c, [f32::NAN, 1.]]]));
    }

    #[test]
    fn load_keeps_edge_tiles_and_every_gap_between_draws() {
        let size = [141, 101];
        let a = Some([33, 47, 2, 3]);
        let b = Some([138, 99, 3, 2]);
        assert_eq!(tiles(size, [a, b].into_iter()), Some([2, 2, 8, 6]));
        assert_eq!(tiles(size, [b, a].into_iter()), Some([2, 2, 8, 6]));
        assert_eq!(tiles(size, [a].into_iter()), Some([2, 2, 3, 3]));
        for other in [None, Some([0, 0, 141, 101]), Some([-1, 4, 40, 40])] {
            assert_eq!(tiles(size, [a, other].into_iter()), None);
        }
    }
}
