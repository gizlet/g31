//! CPU-side draw snapshots through the linked GL program and VAO.
use super::super::dispatch::table;
use super::*;
use g31_compiler::graphics::Stage;
use std::ptr::null_mut;

const FLOAT: u32 = 0x1406;
const UBYTE: u32 = 0x1401;
const USHORT: u32 = 0x1403;
const VERTEX: &str = include_str!("../../../../compiler/tests/shaders/colored.vert");
const FRAGMENT: &str = include_str!("../../../../compiler/tests/shaders/colored.frag");

pub(super) struct Session(Handle);
impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: each test owns one current context and no hardware handle.
        unsafe {
            let gl = &*table();
            (gl.unbind)(self.0);
            (gl.destroy)(self.0);
        }
    }
}

pub(super) fn open(locations: [u32; 3]) -> (Session, extern "C" fn() -> u32) {
    open_program(0x30a0, locations, VERTEX, FRAGMENT, true)
}

pub(super) fn open_program(
    client: u32,
    locations: [u32; 3],
    vertex_src: &str,
    fragment: &str,
    sampled: bool,
) -> (Session, extern "C" fn() -> u32) {
    // SAFETY: use the resident core table's exact GL signatures. Bind an
    // ordinary complete 1x1 texture so the linked sampler is captured too.
    let (session, error) = unsafe {
        let gl = &*table();
        let ctx = (gl.create)(client, null_mut());
        assert!(!ctx.is_null() && (gl.bind)(ctx));
        let session = Session(ctx);
        let error = (gl.get_proc)(c"glGetError".as_ptr());
        let image = (gl.get_proc)(c"glTexImage2D".as_ptr());
        assert!(!error.is_null() && !image.is_null());
        let error: extern "C" fn() -> u32 = std::mem::transmute(error);
        let image: unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void) =
            std::mem::transmute(image);
        image(
            0x0de1,
            0,
            0x1908,
            1,
            1,
            0,
            0x1908,
            UBYTE,
            [255u8; 4].as_ptr().cast(),
        );
        assert_eq!(error(), 0);
        (session, error)
    };
    let ready = current(|c| {
        let p;
        {
            let mut t = lock(&c.objects);
            p = t.new_program()?;
            let vertex = vertex_src
                .replace("vertexPosition", "corner")
                .replace("vertexTexCoord", "coordinate")
                .replace("vertexColor", "tint");
            for (stage, src) in [
                (Stage::Vertex, vertex.as_str()),
                (Stage::Fragment, fragment),
            ] {
                let s = t.new_shader(stage)?;
                let shader = t.shader_mut(s)?;
                shader.source = Arc::from(src);
                shader.compile_profile(c.client, c.compatibility);
                assert!(shader.compiled(), "{}", shader.log);
                t.attach(p, s, c.client)?;
            }
            if !c.compatibility {
                let position = if sampled { "corner" } else { "position" };
                for (name, slot) in [position, "coordinate", "tint"].into_iter().zip(locations) {
                    t.bind_attribute(p, slot, name.as_bytes())?;
                }
            }
        }
        c.link(p)?;
        c.use_program(p)?;
        let state = c.record()?;
        assert_eq!(
            state.locations.map(u32::from),
            [locations[0], locations[1], locations[2], 0]
        );
        assert_eq!(state.texture.is_some(), sampled);
        Ok(true)
    });
    assert!(ready, "GL error {:#x}", error());
    (session, error)
}

#[test]
fn standalone_xyz_uses_the_linked_position_slot_without_uv_or_color() {
    let (_ctx, error) = open_program(
        0x30a0,
        [9, 0, 0],
        include_str!("../../../../compiler/tests/shaders/position3.vert"),
        include_str!("../../../../compiler/tests/shaders/position3.frag"),
        false,
    );
    let xyz = [[1f32, 4., 7.], [2., 5., 8.], [3., 6., 9.]];
    // SAFETY: the position stream remains live through the draw.
    unsafe {
        attribute(9, 3, FLOAT, 0, 0, xyz.as_ptr().cast());
        enabled(9);
        arrays(TRIANGLES, 0, 3);
    }
    assert_eq!(error(), 0);
    current(|c| {
        let packet = &c.inputs.pending[0];
        let state = packet.triangle_state(0, Default::default());
        assert_eq!(packet.vertices[0], [[1., 4.], [2., 5.], [3., 6.]]);
        assert_eq!(state.position_z, Some([7., 8., 9.]));
        assert!(state.position_w.is_none());
        assert!(state.uv.is_none() && state.colors.is_none());
        Ok(())
    });
}

#[test]
fn conventional_position_feeds_ftransform_with_fan_strip_and_quad_orders() {
    let (_ctx, error) = open_program(
        g31_abi::DESKTOP_COMPAT,
        [0; 3],
        include_str!("../../../../compiler/tests/shaders/compat.vert"),
        include_str!("../../../../compiler/tests/shaders/compat.frag"),
        false,
    );
    let mut points = [
        [0f32, 0., 1., 1.],
        [1., 0., 2., 2.],
        [1., 1., 3., 3.],
        [0., 1., 4., 4.],
    ];
    // SAFETY: all four client elements and all indices stay live until the
    // final synchronous capture. No client address is used by later checks.
    unsafe {
        let api = &*table();
        let ptr: extern "C" fn(i32, u32, i32, *const c_void) =
            std::mem::transmute((api.get_proc)(c"glVertexPointer".as_ptr()));
        let enable: extern "C" fn(u32) =
            std::mem::transmute((api.get_proc)(c"glEnableClientState".as_ptr()));
        ptr(4, FLOAT, 0, points.as_ptr().cast());
        enable(0x8074);
        let order = [3u8, 2, 1, 0];
        elements(7, 4, UBYTE, order.as_ptr().cast());
        arrays(5, 0, 4);
        arrays(6, 0, 4);
        assert_eq!(error(), 0);
    }
    points.fill([f32::NAN; 4]);
    current(|c| {
        let packets = &c.inputs.pending;
        assert_eq!(packets.len(), 3);
        for (packet, expected) in packets.iter().zip([
            [[4., 3., 1.], [3., 2., 1.]],
            [[1., 2., 3.], [3., 2., 4.]],
            [[1., 2., 3.], [1., 3., 4.]],
        ]) {
            assert_eq!(packet.position_w.as_ref().unwrap(), &expected);
            assert_eq!(packet.position_z.as_ref().unwrap(), &expected);
        }
        Ok(())
    });
}

#[test]
fn ftransform_preserves_homogeneous_w_and_expands_short_and_normalized_arrays() {
    let (_ctx, error) = open_program(
        g31_abi::DESKTOP_COMPAT,
        [0; 3],
        include_str!("../../../../compiler/tests/shaders/compat.vert"),
        include_str!("../../../../compiler/tests/shaders/compat.frag"),
        false,
    );
    let points = [[1f32, 2., 3., 0.5], [4., 5., 6., -2.], [7., 8., 9., 0.]];
    let signed = [[-128i8, 127, 0, 127], [0, 0, 127, -128], [1, 2, 3, 64]];
    // SAFETY: vertices and indices are readable for the full draw. Buffers
    // are destroyed after capture, before inspecting the three packets.
    unsafe {
        let mut name = 0;
        generate(1, &mut name);
        bind_buffer(ARRAY, name);
        data(
            ARRAY,
            size_of_val(&points) as isize,
            points.as_ptr().cast(),
            0x88e4,
        );
        attribute(0, 4, FLOAT, 0, 0, null());
        enabled(0);
        elements(TRIANGLES, 3, UBYTE, [1u8, 2, 0].as_ptr().cast());
        assert_eq!(error(), 0);
        subdata(ARRAY, 12, 4, f32::NAN.to_ne_bytes().as_ptr().cast());
        arrays(TRIANGLES, 0, 3);
        assert_eq!(error(), INVALID_OPERATION);
        // The same 16-byte stride now supplies XYZ only. The padding NaN
        // must be ignored and the fourth component filled with one.
        attribute(0, 3, FLOAT, 0, 16, null());
        arrays(TRIANGLES, 0, 3);
        assert_eq!(error(), 0);
        delete(1, &name);
        attribute(0, 4, 0x1400, 1, 0, signed.as_ptr().cast());
        arrays(TRIANGLES, 0, 3);
        assert_eq!(error(), 0);
    }
    current(|c| {
        assert_eq!(c.inputs.pending.len(), 3);
        let first = &c.inputs.pending[0];
        assert_eq!(first.state.program.active_attribute(), Some("gl_Vertex"));
        assert_eq!(first.vertices[0], [[4., 5.], [7., 8.], [1., 2.]]);
        let state = first.triangle_state(0, Default::default());
        assert_eq!(state.position_z, Some([6., 9., 3.]));
        assert_eq!(state.position_w, Some([-2., 0., 0.5]));
        let short = c.inputs.pending[1].triangle_state(0, Default::default());
        assert_eq!(short.position_z, Some([3., 6., 9.]));
        assert_eq!(short.position_w, Some([1.; 3]));
        let normal = c.inputs.pending[2].triangle_state(0, Default::default());
        assert_eq!(normal.position_w, Some([1., -1., 64. / 127.]));
        Ok(())
    });
}

#[test]
fn partial_submission_cannot_be_replayed_or_reported_as_an_idle_success() {
    let (_ctx, error) = open([0, 1, 3]);
    // SAFETY: disabled attributes only, no client pointers or device.
    unsafe { arrays(TRIANGLES, 0, 3) };
    assert_eq!(error(), 0);
    current(|c| {
        assert_eq!(c.inputs.operation_count(), 1);
        c.inputs.submitted(false);
        assert_eq!(c.inputs.operation_count(), 0);
        assert!(!c.inputs.load_dirty && c.inputs.pending.is_empty());
        Ok(())
    });
    assert!(pending());
    assert_eq!(clear_mask(0x4000, 0), INVALID_OPERATION);
    unsafe { arrays(TRIANGLES, 0, 3) };
    assert_eq!(error(), INVALID_OPERATION);
    assert!(pending());
}

#[test]
fn many_small_draws_are_bounded_by_memory_and_full_clear_releases_capacity() {
    let (_ctx, error) = open([0, 1, 3]);
    // SAFETY: all three inputs use default generic values.
    unsafe {
        arrays(TRIANGLES, 0, i32::MAX);
        assert_eq!(error(), OUT_OF_MEMORY);
        instanced_arrays(TRIANGLES, 0, 6, i32::MAX);
        assert_eq!(error(), OUT_OF_MEMORY);
        assert!(!pending());
        let accepted = (0..MAX_TRIANGLES)
            .find(|_| {
                arrays(TRIANGLES, 0, 3);
                error() == OUT_OF_MEMORY
            })
            .expect("the retained payload must be budgeted for each packet");
        assert!(accepted > 1024);
        current(|c| {
            assert_eq!(c.inputs.pending.len(), accepted);
            assert_eq!(c.inputs.operation_count(), accepted);
            Ok(())
        });
        assert_eq!(clear_mask(0x4000, 0x11223344), 0);
        current(|c| {
            assert_eq!(c.inputs.pending.capacity(), 0);
            assert_eq!(c.inputs.operation_count(), 0);
            assert_eq!(c.inputs.budget, budget::Usage::default());
            Ok(())
        });
        arrays(TRIANGLES, 0, 3);
        assert_eq!(error(), 0);
    }
}

#[test]
fn complete_quad_batches_stream_indices_and_reject_truncated_stores_atomically() {
    const MOBILE: usize = 2048;
    const DESKTOP: usize = 8192;
    let (_ctx, error) = open([0, 1, 3]);
    let mut indices = Vec::with_capacity(DESKTOP * 6);
    let mut positions = Vec::with_capacity(DESKTOP * 4);
    let mut uv = Vec::with_capacity(DESKTOP * 4);
    let mut colors = Vec::with_capacity(DESKTOP * 4);
    for q in 0..DESKTOP {
        let first = (q * 4) as u16;
        indices.extend([0, 1, 2, 0, 2, 3].map(|v| first + v));
        for [x, y] in [[0f32, 0.], [0., 1.], [1., 1.], [1., 0.]] {
            positions.push([q as f32 + x, y, q as f32]);
            uv.push([x, y]);
            colors.push([q as u8, 0, 0, 255]);
        }
    }
    let bytes = size_of_val(indices.as_slice()) as isize;
    let full = indices.len() as i32;
    // SAFETY: all client arrays and indices stay live through each call;
    // only the GL-managed stores are deliberately truncated.
    unsafe {
        let mut names = [0; 2];
        generate(2, names.as_mut_ptr());
        bind_buffer(ARRAY, names[0]);
        let len = size_of_val(positions.as_slice()) as isize;
        data(ARRAY, len, positions.as_ptr().cast(), 0x88e8);
        attribute(0, 3, FLOAT, 0, 0, null());
        bind_buffer(ARRAY, 0);
        attribute(1, 2, FLOAT, 0, 0, uv.as_ptr().cast());
        attribute(3, 4, UBYTE, 1, 0, colors.as_ptr().cast());
        for slot in [0, 1, 3] {
            enabled(slot)
        }
        bind_buffer(ELEMENT, names[1]);
        data(ELEMENT, bytes, indices.as_ptr().cast(), 0x88e4);
        elements(TRIANGLES, (MOBILE * 6) as i32, USHORT, null());
        assert_eq!(error(), 0);
        data(ELEMENT, bytes - 1, indices.as_ptr().cast(), 0x88e4);
        elements(TRIANGLES, full, USHORT, null());
        assert_eq!(error(), INVALID_OPERATION);
        bind_buffer(ELEMENT, 0);
        bind_buffer(ARRAY, names[0]);
        data(ARRAY, len - 1, positions.as_ptr().cast(), 0x88e8);
        elements(TRIANGLES, full, USHORT, indices.as_ptr().cast());
        assert_eq!(error(), INVALID_OPERATION);
        data(ARRAY, len, positions.as_ptr().cast(), 0x88e8);
        let last = (MOBILE - 1) * 2 + 1;
        current(|c| {
            assert_eq!(c.inputs.operation_count(), MOBILE * 2);
            assert_eq!(c.inputs.pending.len(), 1);
            let last = c.inputs.pending[0].triangle_state(last, Default::default());
            assert_eq!(last.position_z, Some([(MOBILE - 1) as f32; 3]));
            Ok(())
        });
        begin(0);
        for batch in 0..4u8 {
            colors[0][1] = batch;
            elements(TRIANGLES, full, USHORT, indices.as_ptr().cast());
            assert_eq!(error(), 0);
        }
        elements(TRIANGLES, 3, USHORT, indices.as_ptr().cast());
        assert_eq!(error(), OUT_OF_MEMORY);
        delete(2, names.as_ptr());
    }
    colors.fill([0; 4]);
    indices.fill(0);
    current(|c| {
        assert_eq!(c.inputs.operation_count(), 4 * DESKTOP * 2);
        assert_eq!(c.inputs.pending.len(), 4);
        for (i, packet) in c.inputs.pending.iter().enumerate() {
            let first = packet.triangle_state(0, Default::default());
            assert_eq!(first.colors.unwrap()[0][1], i as f32 / 255.);
            let last = packet.triangle_state(2 * DESKTOP - 1, Default::default());
            assert_eq!(last.position_z, Some([(DESKTOP - 1) as f32; 3]));
            assert_eq!(last.uv, Some([[0., 0.], [1., 1.], [1., 0.]]));
        }
        Ok(())
    });
}

#[test]
fn remapped_separate_buffers_keep_partial_updates_and_index_order() {
    let (pos, tex, rgba) = (12, 7, 1);
    let (_ctx, error) = open([pos, tex, rgba]);
    let mut xy = [[1f32, 2., 3.], [4., 5., 6.], [7., 8., 9.], [10., 11., 12.]];
    let uv = [[0f32, 1.], [1., 1.], [1., 0.], [0., 0.]];
    let colors = [
        [255u8, 0, 128, 64],
        [0, 0, 0, 255],
        [3, 4, 5, 6],
        [0, 255, 0, 0],
    ];
    let indices = [u16::MAX, 0, 1, 2, 0, 2, 3];
    // SAFETY: each upload names the exact source array length. Index offset
    // 2 excludes the sentinel, and all three streams have four vertices.
    unsafe {
        let mut names = [0; 4];
        generate(4, names.as_mut_ptr());
        for (slot, size, ty, normalized, bytes, src, name) in [
            (
                pos,
                3,
                FLOAT,
                0,
                size_of_val(&xy),
                xy.as_ptr().cast(),
                names[0],
            ),
            (
                tex,
                2,
                FLOAT,
                0,
                size_of_val(&uv),
                uv.as_ptr().cast(),
                names[1],
            ),
            (
                rgba,
                4,
                UBYTE,
                1,
                size_of_val(&colors),
                colors.as_ptr().cast(),
                names[2],
            ),
        ] {
            bind_buffer(ARRAY, name);
            data(ARRAY, bytes as isize, src, 0x88e8);
            attribute(slot, size, ty, normalized, 0, null());
            enabled(slot);
        }
        xy.fill([0.; 3]);
        bind_buffer(ELEMENT, names[3]);
        data(
            ELEMENT,
            size_of_val(&indices) as isize,
            indices.as_ptr().cast(),
            0x88e4,
        );
        let skip = 2usize as *const c_void;
        elements(TRIANGLES, 6, USHORT, skip);
        assert_eq!(error(), 0);
        bind_buffer(ARRAY, names[0]);
        subdata(ARRAY, 0, 12, [-1f32, -2., -3.].as_ptr().cast());
        bind_buffer(ARRAY, names[2]);
        subdata(ARRAY, 0, 4, [255u8; 4].as_ptr().cast());
        elements(TRIANGLES, 6, USHORT, skip);
        assert_eq!(error(), 0);
        elements(TRIANGLES, 6, USHORT, null());
        assert_eq!(error(), INVALID_OPERATION);
        bind_buffer(ARRAY, names[0]);
        subdata(ARRAY, 8, 4, f32::NAN.to_ne_bytes().as_ptr().cast());
        elements(TRIANGLES, 6, USHORT, skip);
        assert_eq!(error(), INVALID_OPERATION);
        subdata(ARRAY, 8, 4, 0f32.to_ne_bytes().as_ptr().cast());
        bind_buffer(ARRAY, names[2]);
        data(ARRAY, 15, null(), 0x88e8);
        elements(TRIANGLES, 6, USHORT, skip);
        assert_eq!(error(), INVALID_OPERATION);
        delete(4, names.as_ptr());
        assert_eq!(error(), 0);
    }
    current(|c| {
        assert_eq!(c.inputs.pending.len(), 2);
        let a = &c.inputs.pending[0];
        let b = &c.inputs.pending[1];
        assert_eq!(a.vertices[0], [[1., 2.], [4., 5.], [7., 8.]]);
        assert_eq!(b.vertices[1], [[-1., -2.], [7., 8.], [10., 11.]]);
        assert_eq!(
            a.position_z.as_ref().unwrap(),
            &[[3., 6., 9.], [3., 9., 12.]]
        );
        assert_eq!(
            b.position_z.as_ref().unwrap(),
            &[[-3., 6., 9.], [-3., 9., 12.]]
        );
        assert_eq!(a.uv, b.uv);
        assert_eq!(a.uv.as_ref().unwrap()[1], [uv[0], uv[2], uv[3]]);
        for packet in [a, b] {
            let color = packet.colors.as_ref().unwrap();
            assert_eq!(color[0][0], color[1][0]);
            assert_eq!(color[1][1], colors[2].map(|x| x as f32 / 255.));
            assert_eq!(color[1][2], [0., 1., 0., 0.]);
        }
        assert_eq!(
            a.colors.as_ref().unwrap()[0][0],
            colors[0].map(|x| x as f32 / 255.)
        );
        assert_eq!(b.colors.as_ref().unwrap()[0][0], [1.; 4]);
        let submitted = b.triangle_state(1, Default::default());
        assert_eq!(submitted.position_z, Some([-3., 9., 12.]));
        assert_eq!(submitted.uv, Some([uv[0], uv[2], uv[3]]));
        assert_eq!(submitted.colors.unwrap()[2], [0., 1., 0., 0.]);
        Ok(())
    });
}

#[test]
fn client_data_is_copied_before_return_and_missing_lanes_have_gl_defaults() {
    let (_ctx, error) = open([0, 1, 3]);
    {
        let mut positions = [[1f32, 2.], [3., 4.], [5., 6.]];
        let mut u = [0f32, 0.5, 1.];
        let mut rgb = [[255u8, 0, 0], [0, 255, 0], [0, 0, 255]];
        let mut indices = [2u16, 1, 0];
        // SAFETY: client arrays remain readable until the draws return.
        unsafe {
            attribute(0, 2, FLOAT, 0, 0, positions.as_ptr().cast());
            attribute(1, 1, FLOAT, 0, 0, u.as_ptr().cast());
            attribute(3, 3, UBYTE, 1, 0, rgb.as_ptr().cast());
            for slot in [0, 1, 3] {
                enabled(slot)
            }
            elements(TRIANGLES, 3, USHORT, indices.as_ptr().cast());
            assert_eq!(error(), 0);
            indices.fill(0);
            positions.fill([8., 9.]);
            u.fill(0.75);
            rgb.fill([0; 3]);
            disabled(3);
            arrays(TRIANGLES, 0, 3);
            assert_eq!(error(), 0);
            for bad in [0, 2, 4096, usize::MAX] {
                elements(TRIANGLES, 3, USHORT, bad as *const c_void);
                assert_eq!(error(), INVALID_OPERATION);
            }
            attribute(0, 3, FLOAT, 0, 0, 16usize as *const c_void);
            assert_eq!(error(), INVALID_OPERATION);
            attribute(0, 3, FLOAT, 0, 0, null());
            arrays(TRIANGLES, 0, 3);
            assert_eq!(error(), INVALID_OPERATION);
        }
    }
    current(|c| {
        assert_eq!(c.inputs.pending.len(), 2);
        let a = &c.inputs.pending[0];
        let b = &c.inputs.pending[1];
        assert_eq!(a.vertices[0], [[5., 6.], [3., 4.], [1., 2.]]);
        assert_eq!(a.position_z.as_ref().unwrap()[0], [0.; 3]);
        assert_eq!(a.uv.as_ref().unwrap()[0], [[1., 0.], [0.5, 0.], [0., 0.]]);
        assert_eq!(a.colors.as_ref().unwrap()[0][0], [0., 0., 1., 1.]);
        assert_eq!(b.vertices[0], [[8., 9.]; 3]);
        assert_eq!(b.uv.as_ref().unwrap()[0], [[0.75, 0.]; 3]);
        assert_eq!(b.colors.as_ref().unwrap()[0], [[0., 0., 0., 1.]; 3]);
        Ok(())
    });
}

#[test]
fn triangle_runs_preserve_draw_boundaries_and_refuse_partial_conversions() {
    let (_ctx, error) = open([0, 1, 3]);
    let mut sizes = [0; g31_linux::MAX_PACKED_DRAWS];
    let runs = |expected: usize, slots: &mut [usize]| {
        current(|c| {
            Ok(c.inputs
                .triangle_runs(expected, slots, false)
                .map(|r| r.to_vec()))
        })
    };
    begin(0xff008800);
    assert_eq!(runs(0, &mut sizes), None);
    // SAFETY: the disabled arrays resolve to context-local constants.
    unsafe {
        arrays(TRIANGLES, 0, 6);
        arrays(TRIANGLES, 0, 18);
        arrays(TRIANGLES, 0, 9);
    }
    assert_eq!(error(), 0);
    assert_eq!(runs(11, &mut sizes), Some(vec![2, 6, 3]));
    assert_eq!(runs(11, &mut sizes[..2]), None);
    assert_eq!(runs(10, &mut sizes), None);
    current(|c| {
        c.inputs.pending[1].occlusion = Some(query::Occlusion::default());
        Ok(())
    });
    assert_eq!(runs(11, &mut sizes), None);
    current(|c| {
        c.inputs.pending[1].occlusion = None;
        c.inputs.push_barrier()?;
        Ok(())
    });
    assert_eq!(runs(11, &mut sizes), None);
    begin(0);
    assert_eq!(error(), 0);
    // SAFETY: both instances use unmodified default inputs.
    unsafe {
        instanced_arrays(TRIANGLES, 0, 6, 2);
    }
    assert_eq!(runs(4, &mut sizes), None);
    begin(0);
    // SAFETY: no client memory is read for disabled arrays.
    unsafe {
        arrays(
            TRIANGLES,
            0,
            (g31_linux::MAX_PACKED_TRIANGLES as i32 + 1) * 3,
        );
    }
    assert_eq!(error(), 0);
    assert_eq!(runs(g31_linux::MAX_PACKED_TRIANGLES + 1, &mut sizes), None);
}

#[test]
fn textured_columns_are_opt_in_and_keep_the_same_pass_guards() {
    let (_ctx, error) = open([0, 1, 3]);
    begin(0xff008800);
    // SAFETY: disabled attributes use the bound context's constants.
    unsafe {
        arrays(TRIANGLES, 0, 96);
        arrays(TRIANGLES, 0, 96);
    }
    assert_eq!(error(), 0);
    current(|c| {
        let i = &mut c.inputs;
        let eligible = |i: &Inputs| i.prepare_arrays(64, false, false, true);
        assert!(eligible(i));
        assert!(!i.prepare_arrays(64, true, false, false));
        assert!(!i.prepare_arrays(64, false, false, false));
        assert!(i.prepare_arrays(64, true, true, false));
        assert!(!i.prepare_arrays(65, true, false, true));
        i.pending[1].occlusion = Some(query::Occlusion::default());
        assert!(!eligible(i));
        i.pending[1].occlusion = None;
        let source = i.pending[1].state.source.clone();
        i.pending[1].state.source = Arc::new(Source {
            program: source.program.clone(),
            locations: source.locations,
            all_locations: source.all_locations,
            texture: None,
            second_texture: None,
            extra_textures: Vec::new(),
            texel_extent: None,
        });
        assert!(!eligible(i));
        i.pending[1].state.source = source;
        i.push_barrier()?;
        assert!(!eligible(i));
        assert_eq!(i.operation_count(), 64);
        Ok(())
    });
    begin(0);
    // SAFETY: same disabled attributes. Small draws stay on the row path.
    unsafe { arrays(TRIANGLES, 0, 63 * 3) };
    assert_eq!(error(), 0);
    current(|c| {
        assert!(!c.inputs.prepare_arrays(63, false, false, true));
        assert!(c.inputs.prepare_arrays(63, true, true, false));
        Ok(())
    });
}

#[test]
fn four_bound_arrays_capture_a_full_indexed_instance_draw() {
    for indexed in [false, true] {
        full_instanced_draw(indexed);
    }
}

fn full_instanced_draw(indexed: bool) {
    // SAFETY: all functions and the context come from this process's resident table.
    let (_session, error, divisor) = unsafe {
        let gl = &*table();
        let ctx = (gl.create)(0x30a0, null_mut());
        assert!(!ctx.is_null() && (gl.bind)(ctx));
        (gl.configure)(640, 480, true);
        let error: extern "C" fn() -> u32 =
            std::mem::transmute((gl.get_proc)(c"glGetError".as_ptr()));
        let divisor: extern "C" fn(u32, u32) =
            std::mem::transmute((gl.get_proc)(c"glVertexAttribDivisor".as_ptr()));
        (Session(ctx), error, divisor)
    };
    let ready = current(|c| {
        let p;
        {
            let mut table = lock(&c.objects);
            p = table.new_program()?;
            for (stage, text) in [
                (
                    Stage::Vertex,
                    include_str!("../../../../compiler/tests/shaders/four.vert"),
                ),
                (
                    Stage::Fragment,
                    include_str!("../../../../compiler/tests/shaders/four.frag"),
                ),
            ] {
                let id = table.new_shader(stage)?;
                let shader = table.shader_mut(id)?;
                shader.source = Arc::from(text);
                shader.compile_profile(c.client, false);
                assert!(shader.compiled(), "{}", shader.log);
                table.attach(p, id, c.client)?;
            }
            // Leave the other two locations to automatic assignment.
            table.bind_attribute(p, 0, b"point")?;
            table.bind_attribute(p, 2, b"axis")?;
        }
        c.link(p)?;
        c.use_program(p)?;
        c.mesh_lists = true;
        c.indexed_lists = indexed;
        let captured = c.record()?;
        assert_eq!(captured.locations, [0, 2, 1, 3]);
        Ok(true)
    });
    assert!(ready, "GL error {:#x}", error());
    begin(0xff002233);
    let pos = [[1f32, 2., 3.], [4., 5., 6.], [7., 8., 9.]];
    let axes = [[1f32, 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let delta = std::array::from_fn::<_, 68, _>(|i| [i as f32, 0., 0., 1.]);
    let tints = std::array::from_fn::<_, 68, _>(|i| [1., 0., 0., i as f32 + 0.5]);
    let mut idx = [0u16; 3 * 352];
    for t in idx.as_chunks_mut::<3>().0 {
        t.copy_from_slice(&[2, 1, 0]);
    }
    // SAFETY: each source is readable through upload. Index offset zero
    // selects 1,056 resident u16 elements, not a client pointer.
    unsafe {
        let mut names = [0; 5];
        generate(5, names.as_mut_ptr());
        for (slot, width, src, count, name, rate) in [
            (
                0,
                3,
                pos.as_ptr().cast::<c_void>(),
                size_of_val(&pos),
                names[0],
                0,
            ),
            (2, 3, axes.as_ptr().cast(), size_of_val(&axes), names[1], 0),
            (
                1,
                4,
                delta.as_ptr().cast(),
                size_of_val(&delta),
                names[2],
                1,
            ),
            (
                3,
                4,
                tints.as_ptr().cast(),
                size_of_val(&tints),
                names[3],
                1,
            ),
        ] {
            bind_buffer(ARRAY, name);
            data(ARRAY, count as isize, src, 0x88e4);
            attribute(slot, width, FLOAT, 0, 0, null());
            enabled(slot);
            divisor(slot, rate);
        }
        bind_buffer(ELEMENT, names[4]);
        data(
            ELEMENT,
            size_of_val(&idx) as isize,
            idx.as_ptr().cast(),
            0x88e4,
        );
        assert_eq!(error(), 0);
        instanced_elements(TRIANGLES, 1056, USHORT, null(), 69);
        assert_eq!(error(), INVALID_OPERATION);
        instanced_elements(TRIANGLES, 1056, USHORT, null(), 68);
        assert_eq!(error(), 0);
        bind_buffer(ARRAY, names[2]);
        subdata(ARRAY, 0, 16, [99f32; 4].as_ptr().cast());
        assert_eq!(error(), 0);
    }
    current(|c| {
        assert_eq!(c.inputs.pending.len(), 1);
        let packet = &c.inputs.pending[0];
        assert_eq!(packet.primitives(), 23_936);
        assert_eq!(packet.indexed.is_some(), indexed);
        if let Some(capture) = &packet.indexed {
            assert!(
                packet.vertices.is_empty() && packet.position_z.is_none() && packet.extra.is_none()
            );
            assert_eq!(capture.mesh.vertices().len(), 3);
            assert_eq!(capture.mesh.indices(), idx);
            assert_eq!(capture.mesh.instances().len(), 68);
        } else {
            assert_eq!(packet.vertices.len(), 23_936);
        }
        assert_eq!(packet.per_instance, 352);
        let layout = stream::Layout {
            multi: false,
            opaque: false,
            flip_y: false,
            attached: true,
            has_depth: true,
            has_stencil: true,
            operations: c.inputs.operation_count(),
        };
        let images = [None];
        let rasters = stream::Rasters::new(&layout, &c.inputs.pending, 480, 0)?;
        assert!(
            layout
                .lists(
                    [640, 480],
                    2560,
                    [0; 4].into(),
                    &c.inputs.pending,
                    &images,
                    &rasters
                )?
                .is_some()
        );
        let mut counts = [0; g31_linux::MAX_PACKED_DRAWS];
        assert!(c.inputs.triangle_runs(23_936, &mut counts, false).is_none());
        assert_eq!(
            c.inputs.triangle_runs(23_936, &mut counts, true),
            Some(&[23_936][..])
        );
        assert!(c.inputs.triangle_runs(23_935, &mut counts, true).is_none());
        let extra = packet.fallback_extra()?.unwrap();
        assert_eq!(extra.len(), 23_936);
        for (i, &[normals, offsets, colors]) in extra.iter().enumerate() {
            let (xy, z) = packet.fallback_points(i);
            assert_eq!(xy, [[7., 8.], [4., 5.], [1., 2.]]);
            assert_eq!(
                z.or_else(|| packet.position_z.as_ref().map(|v| v[i])),
                Some([9., 6., 3.])
            );
            assert_eq!(
                normals,
                [[0., 0., 1., 1.], [0., 1., 0., 1.], [1., 0., 0., 1.]]
            );
            assert_eq!(offsets, [delta[i / 352]; 3]);
            assert_eq!(colors, [tints[i / 352]; 3]);
        }
        Ok(())
    });
}
mod legacy_texture;

#[test]
fn mixed_primitive_counts_match_the_packed_pass_budget() {
    let (_ctx, error) = open_program(
        0x30a0,
        [9, 0, 0],
        include_str!("../../../../compiler/tests/shaders/position3.vert"),
        include_str!("../../../../compiler/tests/shaders/position3.frag"),
        false,
    );
    let limit = g31_linux::MAX_MESH_PASS_TRIANGLES;
    for (mode, count, n) in [
        (0, 3, 3),
        (1, 7, 3),
        (2, 3, 3),
        (3, 4, 3),
        (4, 9, 3),
        (5, 5, 3),
        (6, 5, 3),
    ] {
        let before = current(|c| Ok(c.inputs.operation_count()));
        // SAFETY: disabled arrays use the current vertex attribute values.
        unsafe { arrays(mode, 0, count) };
        assert_eq!(error(), 0, "draw mode {mode}");
        current(|c| {
            let actual = c.inputs.operation_count() - before;
            assert_eq!(actual, n, "draw mode {mode}");
            assert!(!crosses_mesh_limit(limit - 3, actual, false, false));
            assert!(crosses_mesh_limit(limit - 2, actual, false, false));
            Ok(())
        });
    }
}

#[test]
fn packable_textured_program_still_requires_an_eligible_draw() {
    let (_ctx, error) = open([0, 1, 3]);
    current(|c| {
        let state = c.record()?;
        let program = &state.program;
        assert!(g31_linux::is_packable_program(program));
        assert!(g31_linux::is_packable_draw(program, &Default::default()));
        let raster = g31_linux::RasterState {
            programmable_point_size: true,
            ..Default::default()
        };
        assert!(!g31_linux::is_packable_draw(program, &raster));
        Ok(())
    });
    assert_eq!(error(), 0);
}

#[test]
fn mesh_prefix_detects_an_ordinary_only_draw_before_expansion() {
    let (_ctx, error) = open_program(
        0x30a0,
        [0, 0, 0],
        "#version 300 es\nlayout(location=0) in vec3 position;void main(){gl_Position=vec4(position,1.0);}",
        "#version 300 es\nprecision highp float;out vec4 color;void main(){color=vec4(0.,0.,1.,1.);}",
        false,
    );
    current(|c| {
        let program = c.record()?.program.clone();
        assert!(!g31_linux::is_packable_program(&program));
        assert!(!g31_linux::is_packable_draw(&program, &Default::default()));
        Ok(())
    });
    assert_eq!(error(), 0);
}
