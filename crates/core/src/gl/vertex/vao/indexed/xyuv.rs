//! Exercise strict GL recording, then compare the compact snapshot against it.
use super::*;
use crate::gl::vertex::{capture, indexed::GeneralCapture, stream};
use g31_linux::GeneralMesh;

#[test]
fn static_xyuv_keeps_remapped_slots_fallback_vertices_and_clipped_tiles() {
    let (_ctx, error) = capture::open_program(
        0x30a0,
        [3, 7, 0],
        "#version 300 es\nin vec2 corner; in vec2 coordinate; out vec2 v; uniform vec4 delta;
            void main() { v = coordinate + delta.zw; gl_Position = vec4(corner, 0.0, 1.0); }",
        "#version 300 es\nprecision highp float; in vec2 v; uniform sampler2D tex; out vec4 c;
            void main() { c = texture(tex, v); }",
        true,
    );
    let mut rows = Vec::new();
    let mut ids = vec![u16::MAX];
    for y in 0..4u16 {
        for x in 0..4u16 {
            let (s, t) = (x as f32 / 3., y as f32 / 3.);
            rows.push([s * 0.25 - 0.75, t * 0.5 + 0.125, s, t]);
            if x < 3 && y < 3 {
                let a = 4 * y + x;
                ids.extend([a, a + 1, a + 4, a + 1, a + 5, a + 4]);
            }
        }
    }
    let mut names = [0; 2];
    // SAFETY: upload the entire VBO and EBO. All other pointers are offsets.
    unsafe {
        generate(2, names.as_mut_ptr());
        bind_buffer(ARRAY, names[0]);
        data(
            ARRAY,
            size_of_val(rows.as_slice()) as isize,
            rows.as_ptr().cast(),
            0x88e4,
        );
        bind_buffer(ELEMENT, names[1]);
        data(
            ELEMENT,
            size_of_val(ids.as_slice()) as isize,
            ids.as_ptr().cast(),
            0x88e4,
        );
        for (slot, offset) in [(7, 8usize), (3, 0)] {
            attribute(slot, 2, FLOAT, 0, 16, offset as *const c_void);
            enabled(slot);
        }
        for _ in 0..2 {
            elements(TRIANGLES, 54, 0x1403, 2usize as *const c_void);
        }
    }
    assert_eq!(error(), 0);
    let mesh = current(|c| {
        let p = &c.inputs.pending[0];
        assert!(p.general_mesh.is_none());
        assert!(GeneralMesh::supports_xyuv(&p.state.program));
        let loc = p.state.all_locations;
        assert_eq!(&loc[..2], &[3, 7]);
        assert!(c.inputs.vaos.static_xyuv(loc, 54));
        assert!(!c.inputs.vaos.static_xyuv(loc, 6));
        assert!(!c.inputs.vaos.static_xyuv([3; 8], 54));
        let a = c.inputs.vaos.active()?;
        let store = a.attrs[3].buffer.as_ref().unwrap();
        let mut guards = std::array::from_fn(|_| None);
        guards[0] = Some(lock_raw(store));
        let mut inputs = [None; 8];
        let mut enabled = [false; 8];
        for slot in 0..2 {
            inputs[slot] = Some((&a.attrs[usize::from(loc[slot])], store));
            enabled[slot] = true;
        }
        let (_, offset, len) = GeneralMesh::staged_layout(rows.len(), 54, 2).unwrap();
        try_build_raw_mesh(
            2,
            1,
            &enabled,
            &[[0.; 4]; 8],
            &inputs,
            &[0; 8],
            &mut guards,
            SourceVerts::Contiguous {
                base: 0,
                count: rows.len(),
            },
            &IndexSource::Indices(&ids[1..]),
            offset,
            len,
            false,
        )
    })
    .unwrap();
    assert_eq!(mesh.xyuv_bounds(), Some([[-0.75, 0.125], [-0.5, 0.625]]));
    // SAFETY: the compact capture owns its bytes before either store is replaced.
    unsafe {
        data(ARRAY, 0, null(), 0x88e8);
        data(ELEMENT, 0, null(), 0x88e8);
        delete(2, names.as_ptr());
    }
    assert_eq!(error(), 0);
    assert!(current(|c| {
        let (old, new) = c.inputs.pending.split_at_mut(1);
        let (old, new) = (&old[0], &mut new[0]);
        new.general_mesh = Some(GeneralCapture::new(mesh));
        new.vertices.clear();
        new.uv = None;
        assert_eq!(new.primitives(), old.primitives());
        for i in 0..new.primitives() {
            assert_eq!(new.fallback_points(i), (old.vertices[i], None));
            assert_eq!(new.fallback_uv(i), Some(old.uv.as_ref().unwrap()[i]));
            assert_eq!(new.fallback_position_w(i), None);
            assert_eq!(new.fallback_colors(i), None);
        }
        for flip_y in [false, true] {
            let layout = stream::Layout {
                multi: false,
                opaque: false,
                flip_y,
                attached: true,
                has_depth: false,
                has_stencil: false,
                operations: old.primitives(),
            };
            let rs = g31_linux::RasterState {
                flip_y,
                scissor: Some([9, 7, 240, 180]),
                ..Default::default()
            };
            let tiles = |packet: &Packet| {
                stream::pass_tile_bounds(
                    [257, 193],
                    &layout,
                    std::slice::from_ref(packet),
                    Some(&[rs]),
                )
            };
            assert!(tiles(old).is_some());
            assert_eq!(tiles(old), tiles(new));
        }
        Ok(true)
    }));
}
