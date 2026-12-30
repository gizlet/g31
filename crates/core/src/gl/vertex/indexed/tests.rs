//! CPU-only recording. The same VBO contains index, vertex and instance data.
use super::*;
use crate::gl::dispatch::table;
use g31_compiler::graphics::Stage;

macro_rules! gl {
    ($name:literal,$ty:ty) => {{
        // SAFETY: use the exact signature of this resident GL entry point.
        unsafe {
            let p = ((*table()).get_proc)($name.as_ptr());
            assert!(!p.is_null());
            std::mem::transmute::<*const c_void, $ty>(p)
        }
    }};
}

const INDEX_OFFSET: usize = 2;
const STRIDE: usize = 14 * 4;
const FIRST: usize = 16;
const INDICES: [u16; 8] = [u16::MAX, 6, 0, 4, 4, 3, 0, u16::MAX];
const N: usize = 5;
type ErrorFn = extern "C" fn() -> u32;

fn open() -> (capture::Session, ErrorFn, u32) {
    let (ctx, error) = capture::open([0, 1, 3]);
    // SAFETY: no render device is associated with this context.
    unsafe { ((*table()).configure)(640, 480, true) };
    let ready = current(|c| {
        let p;
        {
            let mut obj = lock(&c.objects);
            p = obj.new_program()?;
            for (stage, text) in [
                (
                    Stage::Vertex,
                    include_str!("../../../../../compiler/tests/shaders/four.vert"),
                ),
                (
                    Stage::Fragment,
                    include_str!("../../../../../compiler/tests/shaders/four.frag"),
                ),
            ] {
                let id = obj.new_shader(stage)?;
                let shader = obj.shader_mut(id)?;
                shader.source = Arc::from(text);
                shader.compile_profile(c.client, false);
                assert!(shader.compiled(), "{}", shader.log);
                obj.attach(p, id, c.client)?;
            }
            obj.bind_attribute(p, 0, b"point")?;
            obj.bind_attribute(p, 2, b"axis")?;
        }
        c.link(p)?;
        c.use_program(p)?;
        assert_eq!(c.record()?.locations, [0, 2, 1, 3]);
        c.indexed_lists = true;
        c.mesh_lists = true;
        Ok(true)
    });
    assert!(ready);
    let mut payload = INDICES
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    for id in 0..7 {
        for lane in 0..14 {
            let live = match lane {
                0..6 => matches!(id, 0 | 3 | 4 | 6),
                6..10 => id < 3,
                _ => id < 2,
            };
            let number = if live {
                (id * 100 + lane) as f32
            } else {
                f32::NAN
            };
            payload.extend(number.to_le_bytes());
        }
    }
    let divisor = gl!(c"glVertexAttribDivisor", extern "C" fn(u32, u32));
    let mut name = 0;
    // SAFETY: the upload is complete. All following pointers are byte
    // offsets into this buffer, including the shared element binding.
    unsafe {
        generate(1, &mut name);
        bind_buffer(ARRAY, name);
        bind_buffer(ELEMENT, name);
        data(
            ARRAY,
            payload.len() as isize,
            payload.as_ptr().cast(),
            0x88e4,
        );
        for (slot, width, start, step) in [(0, 3, 0, 0), (2, 3, 3, 0), (1, 4, 6, 2), (3, 4, 10, 3)]
        {
            attribute(
                slot,
                width,
                0x1406,
                0,
                STRIDE as i32,
                (FIRST + start * 4) as *const c_void,
            );
            enabled(slot);
            divisor(slot, step);
        }
    }
    gl!(c"glEnable", extern "C" fn(u32))(0xb71);
    assert_eq!(clear_mask(0x4500, 0xff040302), 0);
    assert_eq!(error(), 0);
    (ctx, error, name)
}

fn issue(mode: u32, n: i32) {
    // SAFETY: INDEX_OFFSET is relative to the bound element buffer.
    unsafe {
        instanced_elements(mode, 6, 0x1403, INDEX_OFFSET as *const c_void, n);
    }
}

#[test]
fn dense_rows_ignore_holes_and_keep_original_order_after_overwrite_and_delete() {
    let (_ctx, error, name) = open();
    current(|c| {
        c.indexed_lists = false;
        Ok(())
    });
    issue(TRIANGLES, N as i32);
    current(|c| {
        c.indexed_lists = true;
        Ok(())
    });
    issue(TRIANGLES, N as i32);
    assert_eq!(error(), 0);
    // SAFETY: orphaning then deleting the source cannot affect either packet.
    unsafe {
        data(ARRAY, 0, null(), 0x88e4);
        delete(1, &name);
    }
    assert_eq!(error(), 0);
    assert!(current(|c| {
        let packets = &c.inputs.pending;
        assert_eq!(packets.len(), 2);
        let (prior, new) = (&packets[0], &packets[1]);
        assert!(prior.indexed.is_none() && prior.extra.is_some());
        let frozen = new.indexed.as_ref().unwrap();
        let mesh = &frozen.mesh;
        assert!(new.vertices.is_empty() && new.position_z.is_none() && new.extra.is_none());
        assert_eq!(mesh.vertices().len(), 4);
        assert_eq!(mesh.instances().len(), N);
        assert_eq!(mesh.indices(), [3, 0, 2, 2, 1, 0]);
        assert_eq!(mesh.triangles(), 2 * N);
        assert_eq!(mesh.bytes(), (4 + N) * 32 + 6 * 2);
        assert_eq!(
            mesh.vertices()[3],
            [[600., 601., 602., 1.], [603., 604., 605., 1.]]
        );
        for (n, &[offset, color]) in mesh.instances().iter().enumerate() {
            assert_eq!(offset[0], ((n / 2) * 100 + 6) as f32);
            assert_eq!(color[3], ((n / 3) * 100 + 13) as f32);
        }
        let mut sizes = [0; 2];
        assert_eq!(
            c.inputs.triangle_runs(4 * N, &mut sizes, true),
            Some([2 * N, 2 * N].as_slice())
        );
        assert!(c.inputs.triangle_runs(4 * N, &mut sizes, false).is_none());
        let layout = stream::Layout {
            multi: false,
            opaque: false,
            flip_y: false,
            attached: true,
            has_depth: true,
            has_stencil: true,
            operations: 4 * N,
        };
        let images = [None, None];
        let rasters = stream::Rasters::new(&layout, packets, 480, 0)?;
        let prepared =
            layout.lists([640, 480], 2560, [2, 3, 4, 255], packets, &images, &rasters)?;
        assert!(prepared.is_some());
        assert!(frozen.fallback.get().is_none());
        // The ordered replay uses the original packet without another
        // attribute fetch or a second expansion on a later step.
        let extra = new.fallback_extra()?.unwrap();
        assert_eq!(extra, prior.extra.as_ref().unwrap());
        assert!(std::ptr::eq(extra, new.fallback_extra()?.unwrap()));
        let base = new.raster.resolve(480, false, true)?;
        for i in 0..new.primitives() {
            let (points, z) = new.fallback_points(i);
            assert_eq!(points, prior.vertices[i]);
            assert_eq!(z, Some(prior.position_z.as_ref().unwrap()[i]));
            let (s, external) = polygon::state_for(new, base, i, 0, [640, 480], true)?;
            assert!(!external);
            assert_eq!(
                (s.primitive_id, s.instance_id),
                ((i % 2) as u32, (i / 2) as u32)
            );
        }
        Ok(true)
    }));
}

#[test]
fn rejected_or_empty_draws_never_replace_prior_work() {
    let (_ctx, error, _) = open();
    issue(TRIANGLES, N as i32);
    assert_eq!(error(), 0);
    let before = current(|c| Ok(c.inputs.budget));
    issue(TRIANGLES, 0);
    assert_eq!(error(), 0);
    issue(1, 1);
    assert_eq!(error(), INVALID_OPERATION);
    let map = gl!(
        c"glMapBufferRange",
        extern "C" fn(u32, isize, isize, u32) -> Handle
    );
    let unmap = gl!(c"glUnmapBuffer", extern "C" fn(u32) -> u8);
    assert!(!map(ARRAY, 0, FIRST as isize, 1).is_null());
    issue(TRIANGLES, N as i32);
    assert_eq!(error(), INVALID_OPERATION);
    assert_eq!(unmap(ARRAY), 1);
    for bad in [1u16, 97] {
        // SAFETY: update the first active index. Slot 1 contains unused
        // NaNs and 97 points beyond the VBO.
        unsafe {
            subdata(
                ELEMENT,
                INDEX_OFFSET as isize,
                2,
                bad.to_le_bytes().as_ptr().cast(),
            );
        }
        issue(TRIANGLES, N as i32);
        assert_eq!(error(), INVALID_OPERATION);
    }
    current(|c| {
        assert_eq!(c.inputs.budget, before);
        assert_eq!(c.inputs.pending.len(), 1);
        assert_eq!(
            c.inputs.pending[0].indexed.as_ref().unwrap().mesh.indices()[0],
            3
        );
        Ok(())
    });
}

#[test]
fn active_sample_queries_and_constant_attributes_use_ordered_capture() {
    let (_ctx, error, _) = open();
    let mut id = 0;
    let generate = gl!(c"glGenQueries", unsafe extern "C" fn(i32, *mut u32));
    // SAFETY: one writable query name.
    unsafe {
        generate(1, &mut id);
    }
    gl!(c"glBeginQuery", extern "C" fn(u32, u32))(0x8c2f, id);
    issue(TRIANGLES, N as i32);
    gl!(c"glEndQuery", extern "C" fn(u32))(0x8c2f);
    assert_eq!(error(), 0);
    disabled(3);
    issue(TRIANGLES, N as i32);
    assert_eq!(error(), 0);
    current(|c| {
        let packets = &c.inputs.pending;
        assert_eq!(packets.len(), 2);
        assert!(packets[0].occlusion.is_some());
        assert!(packets[1].occlusion.is_none());
        for p in packets {
            assert!(p.indexed.is_none() && p.extra.is_some());
        }
        assert!(c.inputs.triangle_runs(N * 4, &mut [0; 2], true).is_none());
        Ok(())
    });
}

#[test]
fn inputs_incremental_flags_track_and_recompute_on_rollback() {
    let (_ctx, error, _) = open();
    issue(TRIANGLES, N as i32);
    assert_eq!(error(), 0);
    current(|c| {
        assert_eq!(c.inputs.pending.len(), 1);
        assert_eq!(c.inputs.pending_written_slots, 1);
        assert!(c.inputs.has_mesh);
        assert!(!c.inputs.has_occlusion);
        assert!(!c.inputs.has_logic_or_advanced_blend);
        c.inputs.pending.clear();
        c.inputs.recompute_pending_flags();
        assert_eq!(c.inputs.pending_written_slots, 0);
        assert!(!c.inputs.has_mesh);
        assert!(!c.inputs.has_occlusion);
        assert!(!c.inputs.has_logic_or_advanced_blend);
        Ok(())
    });
}

/// A pass with a draw that no encoder takes as a whole looks at each primitive
/// of the others.
#[test]
fn single_primitives_of_a_mesh_have_its_vertices() {
    use g31_linux::Primitive;
    let row = |vertex: u16, slot: usize| -> [f32; 4] {
        std::array::from_fn(|lane| f32::from(vertex) * 100.0 + (slot * 10 + lane) as f32)
    };
    for (primitive, indices) in [
        (Primitive::Points, &[3u16, 0, 6][..]),
        (Primitive::Lines, &[5, 1, 1, 0, 6, 2]),
        (Primitive::Triangles, &[5, 1, 1, 0, 6, 2]),
        (Primitive::Lines, &[]),
    ] {
        let vertices = 6 + usize::from(!indices.is_empty());
        let (_, _, _, at, bytes) = g31_linux::GeneralMesh::staged_layout_instanced(
            primitive,
            vertices,
            indices.len(),
            1,
            2,
            0,
        )
        .unwrap();
        let mut staged: Vec<u8> = (0..2 * vertices)
            .flat_map(|i| row(i as u16 / 2, i % 2))
            .flat_map(f32::to_le_bytes)
            .collect();
        staged.resize(bytes, 0);
        for (i, index) in indices.iter().enumerate() {
            staged[at + 2 * i..][..2].copy_from_slice(&index.to_le_bytes());
        }
        let mesh = g31_linux::GeneralMesh::new_instanced(
            primitive,
            vertices,
            1,
            2,
            0,
            indices.len(),
            staged,
            Default::default(),
            true,
        );
        let capture = GeneralCapture::new(Arc::new(mesh.unwrap()));
        let numbers: Vec<u16> = (0..vertices as u16).collect();
        let list = if indices.is_empty() {
            &numbers
        } else {
            indices
        };
        let corners = primitive.vertices();
        assert_eq!(capture.mesh.primitives(), list.len() / corners);
        for (i, primitive) in list.chunks(corners).enumerate() {
            // Those that it does not have must be harmless.
            let expected: [u16; 3] = std::array::from_fn(|k| primitive[k.min(corners - 1)]);
            let (xy, z) = capture.points(i, 4);
            assert_eq!(xy, expected.map(|v| [row(v, 0)[0], row(v, 0)[1]]));
            assert_eq!(z, Some(expected.map(|v| row(v, 0)[2])));
            assert_eq!(capture.w(i), expected.map(|v| row(v, 0)[3]));
            let extra = capture.extra().unwrap().unwrap();
            assert_eq!(extra[i][0], expected.map(|v| row(v, 1)));
        }
    }
}
