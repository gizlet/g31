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

struct Session(Handle);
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

fn open(locations: [u32; 3]) -> (Session, extern "C" fn() -> u32) {
    // SAFETY: use the resident core table's exact GL signatures. Bind an
    // ordinary complete 1x1 texture so the linked sampler is captured too.
    let (session, error) = unsafe {
        let gl = &*table();
        let ctx = (gl.create)(0x30a0, null_mut());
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
            let vertex = VERTEX
                .replace("vertexPosition", "corner")
                .replace("vertexTexCoord", "coordinate")
                .replace("vertexColor", "tint");
            for (stage, src) in [
                (Stage::Vertex, vertex.as_str()),
                (Stage::Fragment, FRAGMENT),
            ] {
                let s = t.new_shader(stage)?;
                let shader = t.shader_mut(s)?;
                shader.source = Arc::from(src);
                shader.compile(c.client);
                assert!(shader.compiled(), "{}", shader.log);
                t.attach(p, s, c.client)?;
            }
            for (name, slot) in ["corner", "coordinate", "tint"].into_iter().zip(locations) {
                t.bind_attribute(p, slot, name.as_bytes())?;
            }
        }
        c.link(p)?;
        c.use_program(p)?;
        let state = c.record()?;
        assert_eq!(state.locations.map(u32::from), locations);
        assert!(state.texture.is_some());
        Ok(true)
    });
    assert!(ready, "GL error {:#x}", error());
    (session, error)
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
