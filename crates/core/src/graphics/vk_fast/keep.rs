//! Restrict single-sample color LOAD writeback to complete tiles. A full
//! viewport is independent of the draw scissors. The preload must cover every
//! selected tile, including partial edges and gaps between draws.
use super::draws::PreparedDraw;
use super::{ColorLoad, ListSubmitOpts, Primitive, Program, RasterState, XyPair, preload};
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
    let state = draw.state;
    let mesh = draw
        .mesh
        .filter(|_| state.primitive == Primitive::Triangles);
    let Some(bounds) = mesh.and_then(|m| m.bounds(draw.shader, draw.uniforms, quiet)) else {
        return draw_bounds(size, state, draw.shader, draw.coverage);
    };
    let full = [0, 0, size[0] as i32, size[1] as i32];
    let viewport = state.viewport.unwrap_or(full);
    let mut rect = state.scissor.unwrap_or(full);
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
    state: &RasterState,
    program: &Program,
    coverage: Option<&Coverage>,
) -> Option<[i32; 4]> {
    let Some(&Coverage::Clip { slot, bounds }) = coverage else {
        return state.scissor;
    };
    if state.primitive != Primitive::Triangles
        || state.viewport.is_some()
        || state.flip_y
        || direct_xy(program) != Some(slot)
    {
        return state.scissor;
    }
    let mut rect = state
        .scissor
        .unwrap_or([0, 0, size[0] as i32, size[1] as i32]);
    for axis in 0..2 {
        let pixel = |v: f32| (f64::from(v) + 1.) * 0.5 * f64::from(size[axis]);
        let min = (pixel(bounds[axis]).floor() as i32 - 1).max(rect[axis]);
        let max = (pixel(bounds[axis + 2]).ceil() as i32 + 1)
            .min(rect[axis].saturating_add(rect[axis + 2]));
        if min >= max {
            return state.scissor;
        }
        rect[axis] = min;
        rect[axis + 2] = max - min;
    }
    Some(rect)
}

pub(super) fn eligible(load: ColorLoad<'_>, msaa: bool, depth: bool) -> bool {
    matches!(load, ColorLoad::Keep) && !msaa && !depth
}

pub(super) fn options(
    size: [u32; 2],
    scissors: impl Iterator<Item = Option<[i32; 4]>>,
) -> ListSubmitOpts {
    let mut bounds = [i32::MAX, i32::MAX, 0, 0];
    let mut opts = ListSubmitOpts {
        store_zs: false,
        allow_crc: false,
        tile_bounds: None,
    };
    for scissor in scissors {
        let Some([x, y, width, height]) = scissor else {
            return opts;
        };
        if x < 0 || y < 0 || width <= 0 || height <= 0 {
            return opts;
        }
        bounds[0] = bounds[0].min(x);
        bounds[1] = bounds[1].min(y);
        bounds[2] = bounds[2].max(x.saturating_add(width));
        bounds[3] = bounds[3].max(y.saturating_add(height));
    }
    opts.tile_bounds = preload::tile_bounds(size, bounds);
    opts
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
        let mut state = RasterState {
            scissor: Some([20, 15, 100, 70]),
            color_mask: 7,
            ..Default::default()
        };
        assert_eq!(
            draw_bounds([128, 96], &state, &direct, coverage.as_ref()),
            Some([31, 47, 34, 26])
        );
        assert_eq!(
            draw_bounds([64, 64], &state, &direct, coverage.as_ref()),
            Some([20, 31, 13, 18])
        );
        assert_eq!(state.scissor, Some([20, 15, 100, 70]));
        for primitive in [Primitive::Lines, Primitive::Points] {
            state.primitive = primitive;
            assert_eq!(
                draw_bounds([128, 96], &state, &direct, coverage.as_ref()),
                state.scissor
            );
        }
        state.primitive = Primitive::Triangles;
        for other in [program("pos + shift"), program("pos * 0.5")] {
            assert_ne!(other.id(), direct.id());
            assert!(Coverage::from_mesh(&other, &raw).is_none());
            assert_eq!(
                draw_bounds([128, 96], &state, &other, coverage.as_ref()),
                state.scissor
            );
        }
        state.viewport = Some([5, 2, 128, 96]);
        assert_eq!(
            draw_bounds([128, 96], &state, &direct, coverage.as_ref()),
            state.scissor
        );
        state.viewport = None;
        state.flip_y = true;
        assert_eq!(
            draw_bounds([128, 96], &state, &direct, coverage.as_ref()),
            state.scissor
        );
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
    fn clearing_or_restoring_another_plane_never_uses_partial_color_writeback() {
        assert!(eligible(ColorLoad::Keep, false, false));
        assert!(!eligible(ColorLoad::Keep, true, false));
        assert!(!eligible(ColorLoad::Keep, false, true));
        assert!(!eligible(ColorLoad::Clear([0; 4].into()), false, false));
        assert!(!eligible(
            ColorLoad::Clear([8, 9, 1, 2].into()),
            false,
            false
        ));
    }

    #[test]
    fn load_keeps_edge_tiles_and_every_gap_between_draws() {
        let size = [141, 101];
        let a = Some([33, 47, 2, 3]);
        let b = Some([138, 99, 3, 2]);
        let opts = options(size, [a, b].into_iter());
        assert!(!opts.allow_crc && !opts.store_zs);
        assert_eq!(opts.tile_bounds, Some([2, 2, 8, 6]));
        assert_eq!(
            options(size, [b, a].into_iter()).tile_bounds,
            opts.tile_bounds
        );
        assert_eq!(
            options(size, [a].into_iter()).tile_bounds,
            Some([2, 2, 3, 3])
        );
        for other in [None, Some([0, 0, 141, 101]), Some([-1, 4, 40, 40])] {
            assert_eq!(options(size, [a, other].into_iter()).tile_bounds, None);
        }
    }
}
