//! Record real compatibility lists, changing the live state between calls.
use super::*;
type Set = extern "C" fn(u32);
type End = extern "C" fn();
type Pair = extern "C" fn(u32, u32);
type Triple = extern "C" fn(f32, f32, f32);
type Four = extern "C" fn(f32, f32, f32, f32);
macro_rules! gl {
    ($name:literal,$ty:ty) => {{
        // SAFETY: use the resident function with its declared GL prototype.
        unsafe {
            let address = ((*table()).get_proc)($name.as_ptr());
            assert!(!address.is_null(), "{:?}", $name);
            std::mem::transmute::<*const c_void, $ty>(address)
        }
    }};
}
fn error() -> u32 {
    gl!(c"glGetError", extern "C" fn() -> u32)()
}
fn context() -> Session {
    // SAFETY: a private CPU-only compatibility context with no render file.
    let owner = unsafe {
        let api = &*table();
        let handle = (api.create)(g31_abi::DESKTOP_COMPAT, null_mut());
        assert!(!handle.is_null() && (api.bind)(handle));
        (api.configure)(64, 64, false);
        Session(handle)
    };
    gl!(c"glBindTexture", Pair)(0xde1, 1);
    let upload = gl!(
        c"glTexImage2D",
        unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void)
    );
    // SAFETY: a complete 1x1 RGBA8 image.
    unsafe {
        upload(
            0xde1,
            0,
            0x1908,
            1,
            1,
            0,
            0x1908,
            UBYTE,
            [255u8; 4].as_ptr().cast(),
        );
    }
    gl!(c"glEnable", Set)(0xde1);
    current(|c| {
        c.packed_triangles = true;
        Ok(())
    });
    assert_eq!(error(), 0);
    owner
}

fn quads(w: f32, q: f32, count: usize) {
    let vertex = gl!(c"glVertex4f", Four);
    let uv = gl!(c"glTexCoord4f", Four);
    gl!(c"glBegin", Set)(7);
    for (a, b) in [(0., 0.), (0., 1.), (1., 1.), (1., 0.)]
        .into_iter()
        .cycle()
        .take(count * 4)
    {
        uv(a, b, 0., q);
        vertex(a, b, 0.25 + a * 0.5, w);
    }
    gl!(c"glEnd", End)();
}
#[test]
fn nested_list_reuses_its_vertex_order_but_resolves_matrix_uv_color_and_texture_at_call() {
    let _ctx = context();
    let compile = gl!(c"glNewList", Pair);
    let end = gl!(c"glEndList", End);
    let call = gl!(c"glCallList", Set);
    let matrix = gl!(c"glMatrixMode", Set);
    let translate = gl!(c"glTranslatef", Triple);
    let color = gl!(c"glColor4f", Four);
    compile(1, 0x1300);
    quads(1., 1., 2);
    end();
    compile(2, 0x1300);
    call(1);
    end();
    assert_eq!(error(), 0);
    color(0.5, 0.25, 0.75, 1.);
    call(2);
    translate(2., 3., 4.);
    matrix(0x1702);
    translate(0.25, 0., 0.);
    matrix(0x1700);
    color(1., 0., 0., 1.);
    call(2);
    assert_eq!(error(), 0);
    gl!(c"glBindTexture", Pair)(0xde1, 2); // incomplete, so the texture stage is disabled
    call(2);
    assert_eq!(error(), 0);
    assert!(current(|c| {
        let packets = &c.inputs.pending;
        assert_eq!(packets.len(), 6);
        let (a, b) = (&packets[0], &packets[1]);
        assert!(Arc::ptr_eq(&a.state.program, &b.state.program));
        assert_eq!(a.vertices, b.vertices);
        assert_eq!(a.vertices.len(), 4);
        assert_eq!(a.state.values.len(), 16);
        assert_eq!(&a.state.values[12..], [0., 0., 0., 1.]);
        assert_eq!(&b.state.values[12..], [2., 3., 4., 1.]);
        assert_eq!(a.colors.as_ref().unwrap()[0][0], [0.5, 0.25, 0.75, 1.]);
        assert_eq!(b.colors.as_ref().unwrap()[1][1], [1., 0., 0., 1.]);
        for i in 0..4 {
            for j in 0..3 {
                let [x, y] = a.vertices[i][j];
                assert_eq!(a.position_z.as_ref().unwrap()[i][j], 0.25 + x * 0.5);
                assert_eq!(a.uv.as_ref().unwrap()[i][j], [x, y]);
                assert_eq!(b.uv.as_ref().unwrap()[i][j], [x + 0.25, y]);
            }
        }
        assert!(packets[..2].iter().all(|p| p.state.texture.is_some()));
        assert!(packets[2..].iter().all(|p| p.state.texture.is_none()));
        assert_eq!(c.inputs.operation_count(), 12);
        Ok(true)
    }));
}

#[test]
fn single_quad_uses_the_original_compatibility_path() {
    let _ctx = context();
    quads(1., 1., 1);
    assert_eq!(error(), 0);
    assert!(current(|c| Ok(
        c.inputs.pending.len() == 2 && c.inputs.pending.iter().all(|p| p.vertices.len() == 1)
    )));
}

#[test]
fn homogeneous_fallback_and_bad_projection_preserve_prior_work() {
    let _ctx = context();
    quads(2., 1., 2);
    assert_eq!(error(), 0);
    current(|c| {
        c.packed_triangles = false;
        Ok(())
    });
    quads(1., 1., 2);
    assert_eq!(error(), 0);
    let old = current(|c| {
        c.packed_triangles = true;
        Ok(c.inputs.budget)
    });
    quads(1., 0.5, 2);
    assert_eq!(error(), INVALID_OPERATION);
    current(|c| {
        assert_eq!(c.inputs.budget, old);
        assert_eq!(c.inputs.pending.len(), 8);
        assert!(
            c.inputs
                .pending
                .iter()
                .all(|p| p.vertices.len() == 1 && p.state.values.len() == 28)
        );
        Ok(())
    });
}
mod alpha;
