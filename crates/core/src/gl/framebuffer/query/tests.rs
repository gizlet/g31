use super::*;
use crate::gl::table;
use std::ptr::null_mut;

mod mip;

const GUARD: i32 = 0x5566_7788;
const ES: u32 = 0x30a0;
const CORE: u32 = 0x30a2;
const LEGACY: u32 = g31_abi::DESKTOP_COMPAT;

type AttachmentQuery = unsafe extern "C" fn(u32, u32, u32, *mut i32);
type BufferQuery = unsafe extern "C" fn(u32, u32, *mut i32);
type Image2D = unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void);
struct Gl {
    token: Handle,
    error: extern "C" fn() -> u32,
    attachment: AttachmentQuery,
    renderbuffer: BufferQuery,
    gen_texture: unsafe extern "C" fn(i32, *mut u32),
    bind_texture: extern "C" fn(u32, u32),
    image: Image2D,
}
impl Drop for Gl {
    fn drop(&mut self) {
        // SAFETY: this test owns the token, including across context switches.
        unsafe {
            ((*table()).unbind)(self.token);
            ((*table()).destroy)(self.token);
        }
    }
}

impl Gl {
    fn open(client: u32, share: Option<&Self>) -> Self {
        // SAFETY: all PFNs come from the current resident command table.
        // No render device or default surface is associated with the test.
        unsafe {
            let api = &*table();
            let token = (api.create)(client, share.map_or(null_mut(), |s| s.token));
            assert!(!token.is_null() && (api.bind)(token));
            macro_rules! get {
                ($name:literal, $ty:ty) => {{
                    let p = (api.get_proc)($name.as_ptr());
                    assert!(!p.is_null(), "missing {:?}", $name);
                    std::mem::transmute::<*const c_void, $ty>(p)
                }};
            }
            Self {
                token,
                error: get!(c"glGetError", extern "C" fn() -> u32),
                attachment: get!(c"glGetFramebufferAttachmentParameteriv", AttachmentQuery),
                renderbuffer: get!(c"glGetRenderbufferParameteriv", BufferQuery),
                gen_texture: get!(c"glGenTextures", unsafe extern "C" fn(i32, *mut u32)),
                bind_texture: get!(c"glBindTexture", extern "C" fn(u32, u32)),
                image: get!(c"glTexImage2D", Image2D),
            }
        }
    }

    #[track_caller]
    fn result(&self, query: impl FnOnce(*mut i32)) -> Result<u32> {
        assert_eq!((self.error)(), 0, "setup error");
        let mut out = [GUARD; 3];
        query(out.as_mut_ptr().wrapping_add(1));
        let error = (self.error)();
        assert_eq!([out[0], out[2]], [GUARD; 2]);
        if error == 0 {
            Ok(out[1] as u32)
        } else {
            assert_eq!(out[1], GUARD, "failed query overwrote destination");
            Err(error)
        }
    }
    fn rb(&self, key: u32) -> Result<u32> {
        // SAFETY: result supplies one live GLint.
        self.result(|p| unsafe { (self.renderbuffer)(RBO, key, p) })
    }
    fn fb(&self, target: u32, point: u32, key: u32) -> Result<u32> {
        // SAFETY: result supplies one live GLint.
        self.result(|p| unsafe { (self.attachment)(target, point, key, p) })
    }
    fn sizes(&self, point: u32) -> [u32; 6] {
        std::array::from_fn(|i| self.fb(FBO, point, RED_SIZE + i as u32).unwrap())
    }
}

fn names<const FRAME: bool, const N: usize>() -> [u32; N] {
    let mut out = [0; N];
    // SAFETY: N writable GLuint names.
    unsafe { generate::<FRAME>(N as i32, out.as_mut_ptr()) };
    out
}

#[test]
fn user_fbo_and_renderbuffer_queries_track_redefined_storage() {
    for client in [ES, CORE, LEGACY] {
        let gl = Gl::open(client, None);
        let [fb] = names::<true, 1>();
        let [rb] = names::<false, 1>();
        assert_eq!(gl.rb(RB_FORMAT), Err(INVALID_OPERATION));
        bind(FBO, fb);
        bind_renderbuffer(RBO, rb);
        attach_buffer(FBO, COLOR0, RBO, rb);
        assert_eq!(check(FBO), INCOMPLETE);
        assert_eq!(
            gl.rb(RB_FORMAT),
            Ok(if client == ES { RGBA4 } else { RGBA })
        );
        assert_eq!(gl.rb(RB_WIDTH), Ok(0));
        assert_eq!(gl.rb(RB_HEIGHT), Ok(0));
        assert_eq!(gl.fb(FBO, COLOR0, OBJECT_NAME), Ok(rb));
        assert_eq!(gl.fb(FBO, COLOR0, OBJECT_TYPE), Ok(RBO));
        assert_eq!(gl.fb(FBO, COLOR0, COMPONENT_TYPE), Ok(0));
        assert_eq!(gl.fb(FBO, COLOR0, ENCODING), Ok(LINEAR));
        assert_eq!(gl.sizes(COLOR0), [0; 6]);
        assert_eq!(gl.fb(FBO, COLOR0, TEXTURE_LEVEL), Err(INVALID_ENUM));
        for (format, sizes) in [
            (RGBA8, [8, 8, 8, 8, 0, 0]),
            (DEPTH24, [0, 0, 0, 0, 24, 0]),
            (D24S8, [0, 0, 0, 0, 24, 8]),
        ] {
            renderbuffer_storage(RBO, format, 23, 13);
            assert_eq!(gl.rb(RB_FORMAT), Ok(format));
            assert_eq!(gl.rb(RB_SAMPLES), Ok(0));
            assert_eq!(gl.rb(RB_WIDTH), Ok(23));
            assert_eq!(gl.rb(RB_HEIGHT), Ok(13));
            for (i, bits) in sizes.into_iter().enumerate() {
                assert_eq!(gl.rb(RB_RED + i as u32), Ok(bits));
            }
            assert_eq!(gl.sizes(COLOR0), sizes);
            assert_eq!(gl.fb(FBO, COLOR0, OBJECT_NAME), Ok(rb));
            assert_eq!(
                check(FBO),
                if format == RGBA8 {
                    COMPLETE
                } else {
                    INCOMPLETE
                }
            );
        }
    }
}

#[test]
fn depth_stencil_queries_are_by_identity_and_require_both_points() {
    let gl = Gl::open(ES, None);
    let [fb] = names::<true, 1>();
    let [first, second] = names::<false, 2>();
    bind(FBO, fb);
    for rb in [first, second] {
        bind_renderbuffer(RBO, rb);
        renderbuffer_storage(RBO, D24S8, 24, 24);
    }
    attach_buffer(FBO, DEPTH, RBO, first);
    assert_eq!(gl.fb(FBO, STENCIL, OBJECT_NAME), Ok(0));
    assert_eq!(
        gl.fb(FBO, DEPTH_STENCIL, OBJECT_NAME),
        Err(INVALID_OPERATION)
    );
    attach_buffer(FBO, STENCIL, RBO, second);
    assert_eq!(gl.fb(FBO, DEPTH, OBJECT_NAME), Ok(first));
    assert_eq!(gl.fb(FBO, STENCIL, OBJECT_NAME), Ok(second));
    assert_eq!(
        gl.fb(FBO, DEPTH_STENCIL, OBJECT_TYPE),
        Err(INVALID_OPERATION)
    );
    attach_buffer(FBO, DEPTH_STENCIL, RBO, first);
    for point in [DEPTH, STENCIL, DEPTH_STENCIL] {
        assert_eq!(gl.fb(FBO, point, OBJECT_NAME), Ok(first));
        assert_eq!(gl.fb(FBO, point, ENCODING), Ok(LINEAR));
        assert_eq!(gl.sizes(point), [0, 0, 0, 0, 24, 8]);
    }
    assert_eq!(gl.fb(FBO, DEPTH, COMPONENT_TYPE), Ok(UNORM));
    assert_eq!(gl.fb(FBO, STENCIL, COMPONENT_TYPE), Ok(UNORM));
    assert_eq!(
        gl.fb(FBO, DEPTH_STENCIL, COMPONENT_TYPE),
        Err(INVALID_OPERATION)
    );
    attach_buffer(FBO, DEPTH_STENCIL, RBO, 0);
    for point in [DEPTH, STENCIL, DEPTH_STENCIL] {
        assert_eq!(gl.fb(FBO, point, OBJECT_TYPE), Ok(0));
        assert_eq!(gl.fb(FBO, point, STENCIL_SIZE), Err(INVALID_OPERATION));
    }
}

#[test]
fn read_and_draw_targets_keep_separate_objects_across_shared_name_deletion() {
    let gl = Gl::open(CORE, None);
    let [draw, read] = names::<true, 2>();
    let [a, b] = names::<false, 2>();
    for (target, fb, rb) in [(DRAW, draw, a), (READ, read, b)] {
        bind(target, fb);
        bind_renderbuffer(RBO, rb);
        renderbuffer_storage(RBO, RGBA8, 8, 4);
        attach_buffer(target, COLOR0, RBO, rb);
    }
    {
        let _peer = Gl::open(CORE, Some(&gl));
        // SAFETY: one live name. The first context retains its attachment.
        unsafe { delete::<false>(1, &a) };
    }
    // SAFETY: original context still owns its handle.
    assert!(unsafe { ((*table()).bind)(gl.token) });
    assert_eq!(is_name::<false>(a), 0);
    assert_eq!(gl.fb(FBO, COLOR0, OBJECT_NAME), Ok(a));
    assert_eq!(gl.fb(DRAW, COLOR0, OBJECT_NAME), Ok(a));
    assert_eq!(gl.fb(READ, COLOR0, OBJECT_NAME), Ok(b));
    // SAFETY: b is bound in the current context and detaches on deletion.
    unsafe { delete::<false>(1, &b) };
    assert_eq!(gl.fb(READ, COLOR0, OBJECT_NAME), Ok(0));
    assert_eq!(gl.fb(DRAW, COLOR0, OBJECT_NAME), Ok(a));
    assert_eq!(gl.rb(RB_WIDTH), Err(INVALID_OPERATION));
    current(|c| {
        assert_eq!(c.frames.require_read(), Err(INVALID_OPERATION));
        c.frames.require_draw()
    });
    assert_eq!((gl.error)(), 0);
}

#[test]
fn texture_metadata_remains_available_without_claiming_renderability() {
    for client in [ES, CORE, LEGACY] {
        let gl = Gl::open(client, None);
        let [fb] = names::<true, 1>();
        bind(FBO, fb);
        let mut texture = 0;
        // SAFETY: one writable name.
        unsafe { (gl.gen_texture)(1, &mut texture) };
        (gl.bind_texture)(TEXTURE_2D, texture);
        attach_texture(FBO, COLOR0, TEXTURE_2D, texture, 0);
        assert_eq!(gl.fb(FBO, COLOR0, OBJECT_TYPE), Ok(TEXTURE));
        assert_eq!(gl.fb(FBO, COLOR0, OBJECT_NAME), Ok(texture));
        assert_eq!(gl.fb(FBO, COLOR0, COMPONENT_TYPE), Ok(0));
        for key in [TEXTURE_LEVEL, CUBE_FACE, TEXTURE_LAYER] {
            assert_eq!(gl.fb(FBO, COLOR0, key), Ok(0));
        }
        assert_eq!(
            gl.fb(FBO, COLOR0, LAYERED),
            if client == LEGACY {
                Err(INVALID_ENUM)
            } else {
                Ok(0)
            }
        );
        for (format, transfer, channels, encoding) in [
            (0x1903, 0x1903, 1, LINEAR),
            (0x8227, 0x8227, 2, LINEAR),
            (0x1907, 0x1907, 3, LINEAR),
            (RGBA, RGBA, 4, LINEAR),
            (0x8229, 0x1903, 1, LINEAR),
            (0x822b, 0x8227, 2, LINEAR),
            (RGB8, 0x1907, 3, LINEAR),
            (SRGB8, 0x1907, 3, SRGB),
            (SRGB8_ALPHA8, RGBA, 4, SRGB),
            (RGBA8, RGBA, 4, LINEAR),
        ] {
            // SAFETY: no PBO is bound. Null requests unspecified texels.
            unsafe {
                (gl.image)(
                    TEXTURE_2D,
                    0,
                    format as i32,
                    4,
                    3,
                    0,
                    transfer,
                    0x1401,
                    null(),
                )
            };
            assert_eq!(gl.fb(FBO, COLOR0, COMPONENT_TYPE), Ok(UNORM));
            assert_eq!(gl.fb(FBO, COLOR0, ENCODING), Ok(encoding));
            assert_eq!(
                gl.sizes(COLOR0),
                std::array::from_fn(|i| if i < channels { 8 } else { 0 })
            );
            assert_eq!(
                check(FBO),
                if matches!(
                    format,
                    RGBA8 | RGBA | 0x1907 | RGB8 | 0x8229 | 0x822b | SRGB8_ALPHA8
                ) {
                    COMPLETE
                } else {
                    INCOMPLETE
                }
            );
        }
    }
}

#[test]
fn color_readback_uses_only_the_selected_image_even_on_sparse_targets() {
    for client in [ES, CORE, LEGACY] {
        let gl = Gl::open(client, None);
        let [fb] = names::<true, 1>();
        bind(FBO, fb);
        let mut textures = [0; 8];
        // SAFETY: all eight output names are writable.
        unsafe { (gl.gen_texture)(8, textures.as_mut_ptr()) }
        let pixel = |i: u8| [i, 254 - i, 19 * i, 255];
        for (index, tex) in textures.into_iter().enumerate() {
            (gl.bind_texture)(TEXTURE_2D, tex);
            let bytes = pixel(index as u8);
            // SAFETY: exactly one four-byte texel and no pixel unpack buffer.
            unsafe {
                (gl.image)(
                    TEXTURE_2D,
                    0,
                    RGBA8 as i32,
                    1,
                    1,
                    0,
                    RGBA,
                    0x1401,
                    bytes.as_ptr().cast(),
                )
            }
            let point = COLOR0 + index as u32;
            attach_texture(FBO, point, TEXTURE_2D, tex, 0);
            assert_eq!(gl.fb(READ, point, OBJECT_NAME), Ok(tex));
            assert_eq!(gl.sizes(point), [8, 8, 8, 8, 0, 0]);
        }
        assert_eq!(check(FBO), COMPLETE);
        let read_pixel = || {
            let mut bytes = [83u8; 6];
            // SAFETY: one aligned row of RGBA8 plus two canaries.
            unsafe { read(0, 0, 1, 1, RGBA, 0x1401, bytes.as_mut_ptr().add(1).cast()) }
            assert_eq!((bytes[0], bytes[5]), (83, 83));
            <[u8; 4]>::try_from(&bytes[1..5]).unwrap()
        };
        for index in [7, 0, 5, 1, 3, 6, 2, 4] {
            routing::read(COLOR0 + u32::from(index));
            assert_eq!(read_pixel(), pixel(index));
            assert_eq!((gl.error)(), 0);
        }
        attach_texture(FBO, COLOR0 + 4, TEXTURE_2D, 0, 0);
        assert_eq!(read_pixel(), [83; 4]);
        assert_eq!(
            (gl.error)(),
            if client == ES {
                INVALID_OPERATION
            } else {
                INVALID_FRAMEBUFFER
            }
        );
        routing::read(COLOR7);
        assert_eq!(read_pixel(), pixel(7));
        assert_eq!((gl.error)(), 0);
    }
}

#[test]
fn programs_for_es_can_choose_names() {
    for client in [ES, CORE] {
        let gl = Gl::open(client, None);
        let error = if client == ES { 0 } else { INVALID_OPERATION };
        bind(FBO, 3);
        assert_eq!((gl.error)(), error);
        bind_renderbuffer(RBO, 2);
        assert_eq!((gl.error)(), error);
        // Those that the driver gives are others, and follow each other.
        let frames = names::<true, 3>();
        let buffers = names::<false, 3>();
        let first = if client == ES { [4, 3] } else { [1, 1] };
        for (list, first) in [frames, buffers].iter().zip(first) {
            assert_eq!(*list, [first, first + 1, first + 2]);
        }
    }
}

#[test]
fn errors_preserve_outputs_and_the_window_has_no_names() {
    let gl = Gl::open(ES, None);
    const BACK: u32 = 0x0405;
    assert_eq!(gl.fb(FBO, BACK, OBJECT_TYPE), Ok(0x8218));
    assert_eq!(gl.fb(FBO, BACK, OBJECT_NAME), Err(INVALID_ENUM));
    assert_eq!(gl.fb(FBO, BACK, RED_SIZE), Ok(8));
    assert_eq!(gl.fb(FBO, BACK, STENCIL_SIZE), Ok(0));
    assert_eq!(gl.fb(FBO, COLOR0, OBJECT_TYPE), Err(INVALID_OPERATION));
    // This one has no depth.
    assert_eq!(gl.fb(FBO, 0x1801, OBJECT_TYPE), Ok(0));
    assert_eq!(gl.fb(FBO, 0x1801, STENCIL_SIZE), Err(INVALID_OPERATION));
    assert_eq!(gl.fb(RBO, COLOR0, OBJECT_TYPE), Err(INVALID_ENUM));
    let [fb] = names::<true, 1>();
    let [rb] = names::<false, 1>();
    bind(FBO, fb);
    bind_renderbuffer(RBO, rb);
    assert_eq!(gl.rb(OBJECT_TYPE), Err(INVALID_ENUM));
    // SAFETY: result provides exactly one writable GLint.
    assert_eq!(
        gl.result(|p| unsafe { (gl.renderbuffer)(FBO, RB_WIDTH, p) }),
        Err(INVALID_ENUM)
    );
    assert_eq!(gl.fb(FBO, COLOR0, OBJECT_TYPE), Ok(0));
    assert_eq!(gl.fb(FBO, COLOR0, OBJECT_NAME), Ok(0));
    assert_eq!(gl.fb(FBO, COLOR0, RED_SIZE), Err(INVALID_OPERATION));
    assert_eq!(gl.fb(FBO, COLOR8, OBJECT_TYPE), Err(INVALID_OPERATION));
    assert_eq!(gl.fb(FBO, 0, OBJECT_TYPE), Err(INVALID_ENUM));
    assert_eq!(gl.fb(FBO, COLOR0, RB_WIDTH), Err(INVALID_ENUM));
    // SAFETY: rejected null destinations test the ABI guard.
    unsafe {
        (gl.attachment)(READ, COLOR0, OBJECT_NAME, null_mut());
        assert_eq!((gl.error)(), INVALID_VALUE);
        (gl.renderbuffer)(RBO, RB_FORMAT, null_mut());
        assert_eq!((gl.error)(), INVALID_VALUE);
    }
}

#[test]
fn a_cube_map_face_is_a_color_attachment() {
    const CUBE: u32 = 0x8513;
    const POSITIVE_X: u32 = 0x8515;
    for client in [ES, CORE, LEGACY] {
        let gl = Gl::open(client, None);
        let [fb] = names::<true, 1>();
        bind(FBO, fb);
        let mut textures = [0; 2];
        // SAFETY: two writable names.
        unsafe { (gl.gen_texture)(2, textures.as_mut_ptr()) };
        let [cube, flat] = textures;
        (gl.bind_texture)(TEXTURE_2D, flat);
        (gl.bind_texture)(CUBE, cube);
        for face in POSITIVE_X..POSITIVE_X + 6 {
            // SAFETY: no PBO is bound. Null requests unspecified texels.
            unsafe {
                (gl.image)(face, 0, RGBA8 as i32, 4, 4, 0, RGBA, 0x1401, null());
            }
            attach_texture(FBO, COLOR0, face, cube, 0);
            assert_eq!((gl.error)(), 0);
            assert_eq!(check(FBO), COMPLETE);
            assert_eq!(gl.fb(FBO, COLOR0, OBJECT_TYPE), Ok(TEXTURE));
            assert_eq!(gl.fb(FBO, COLOR0, OBJECT_NAME), Ok(cube));
            assert_eq!(gl.fb(FBO, COLOR0, CUBE_FACE), Ok(face));
        }
        // The target has to fit the texture.
        attach_texture(FBO, COLOR0, TEXTURE_2D, cube, 0);
        assert_eq!((gl.error)(), INVALID_OPERATION);
        attach_texture(FBO, COLOR0, POSITIVE_X, flat, 0);
        assert_eq!((gl.error)(), INVALID_OPERATION);
        assert_eq!(gl.fb(FBO, COLOR0, OBJECT_NAME), Ok(cube));
        // Deleting the cube map detaches its faces.
        // SAFETY: the PFN has the signature of glDeleteTextures. One readable name.
        unsafe {
            let delete = ((*table()).get_proc)(c"glDeleteTextures".as_ptr());
            std::mem::transmute::<*const c_void, unsafe extern "C" fn(i32, *const u32)>(delete)(
                1, &cube,
            );
        }
        assert_eq!(gl.fb(FBO, COLOR0, OBJECT_TYPE), Ok(0));
    }
}
