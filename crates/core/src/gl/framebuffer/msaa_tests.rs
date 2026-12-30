//! Exercise multisample entry points through the resident dispatch table.
//! A context has no associated DRM file, including when the host has a GPU.
use super::*;
use crate::gl::table;
use std::ptr::null_mut;

const ES: u32 = 0x30a0;
const CORE: u32 = 0x30a2;
const GUARD: i32 = 0x5a01_7a0e;
const RB_SAMPLES: u32 = 0x8cab;
const OBJECT_TYPE: u32 = 0x8cd0;
const OBJECT_NAME: u32 = 0x8cd1;
const MULTISAMPLE: u32 = 0x809d;
const ALPHA_COVERAGE: u32 = 0x809e;
const COVERAGE: u32 = 0x80a0;
const SAMPLE_BUFFERS: u32 = 0x80a8;
const SAMPLES: u32 = 0x80a9;
const COVERAGE_VALUE: u32 = 0x80aa;
const INVERT: u32 = 0x80ab;
const POSITION: u32 = 0x8e50;
const MASK: u32 = 0x8e51;
const MASK_VALUE: u32 = 0x8e52;
const NUM_COUNTS: u32 = 0x9380;

macro_rules! commands {
    ($($field:ident: $ty:ty = $name:literal;)+) => {
        struct Gl {
            token: Handle,
            $($field: $ty,)+
        }
        impl Gl {
            fn open(client: u32, share: Option<&Self>) -> Self {
                // SAFETY: the share token stays live through creation. Each
                // PFN below has the C signature of its named GL command.
                unsafe {
                    let api = &*table();
                    let token = (api.create)(client, share.map_or(null_mut(), |c| c.token));
                    assert!(!token.is_null() && (api.bind)(token));
                    Self {
                        token,
                        $($field: {
                            let address = (api.get_proc)($name.as_ptr());
                            assert!(!address.is_null(), "missing {:?}", $name);
                            std::mem::transmute::<*const c_void, $ty>(address)
                        },)+
                    }
                }
            }
        }
    }
}

type Generate = unsafe extern "C" fn(i32, *mut u32);
type Delete = unsafe extern "C" fn(i32, *const u32);
commands! {
    error: extern "C" fn() -> u32 = c"glGetError";
    gen_fb: Generate = c"glGenFramebuffers";
    gen_rb: Generate = c"glGenRenderbuffers";
    del_fb: Delete = c"glDeleteFramebuffers";
    del_rb: Delete = c"glDeleteRenderbuffers";
    bind_fb: extern "C" fn(u32, u32) = c"glBindFramebuffer";
    bind_rb: extern "C" fn(u32, u32) = c"glBindRenderbuffer";
    is_fb: extern "C" fn(u32) -> u8 = c"glIsFramebuffer";
    is_rb: extern "C" fn(u32) -> u8 = c"glIsRenderbuffer";
    storage: extern "C" fn(u32, u32, i32, i32) = c"glRenderbufferStorage";
    multi: extern "C" fn(u32, i32, u32, i32, i32) = c"glRenderbufferStorageMultisample";
    check: extern "C" fn(u32) -> u32 = c"glCheckFramebufferStatus";
    attach: extern "C" fn(u32, u32, u32, u32) = c"glFramebufferRenderbuffer";
    rb_query: unsafe extern "C" fn(u32, u32, *mut i32) = c"glGetRenderbufferParameteriv";
    fb_query: unsafe extern "C" fn(u32, u32, u32, *mut i32) = c"glGetFramebufferAttachmentParameteriv";
    formats: unsafe extern "C" fn(u32, u32, u32, i32, *mut i32) = c"glGetInternalformativ";
    position: unsafe extern "C" fn(u32, u32, *mut f32) = c"glGetMultisamplefv";
    query: unsafe extern "C" fn(u32, *mut i32) = c"glGetIntegerv";
    boolean: unsafe extern "C" fn(u32, *mut u8) = c"glGetBooleanv";
    wide: unsafe extern "C" fn(u32, *mut i64) = c"glGetInteger64v";
    enable_i: extern "C" fn(u32,u32) = c"glEnablei";
    indexed: unsafe extern "C" fn(u32, u32, *mut i32) = c"glGetIntegeri_v";
    float: unsafe extern "C" fn(u32, *mut f32) = c"glGetFloatv";
    mask: extern "C" fn(u32, u32) = c"glSampleMaski";
    coverage: extern "C" fn(f32, u8) = c"glSampleCoverage";
    enable: extern "C" fn(u32) = c"glEnable";
    disable: extern "C" fn(u32) = c"glDisable";
    enabled: extern "C" fn(u32) -> u8 = c"glIsEnabled";
    gen_tex: Generate = c"glGenTextures";
    del_tex: Delete = c"glDeleteTextures";
    bind_tex: extern "C" fn(u32, u32) = c"glBindTexture";
    tex_parameter: extern "C" fn(u32, u32, i32) = c"glTexParameteri";
    tex_storage: extern "C" fn(u32, i32, u32, i32, i32, u8) = c"glTexStorage2DMultisample";
    tex_image: extern "C" fn(u32, i32, u32, i32, i32, u8) = c"glTexImage2DMultisample";
    attach_tex: extern "C" fn(u32, u32, u32, u32, i32) = c"glFramebufferTexture2D";
    set_default: extern "C" fn(u32, u32, i32) = c"glFramebufferParameteri";
    get_default: unsafe extern "C" fn(u32, u32, *mut i32) = c"glGetFramebufferParameteriv";
}

impl Drop for Gl {
    fn drop(&mut self) {
        // SAFETY: unbind checks this exact token before releasing TLS.
        unsafe {
            ((*table()).unbind)(self.token);
            ((*table()).destroy)(self.token);
        }
    }
}

impl Gl {
    fn resume(&self) {
        // SAFETY: self retains the external reference.
        assert!(unsafe { ((*table()).bind)(self.token) });
    }

    #[track_caller]
    fn expect(&self, error: u32) {
        assert_eq!((self.error)(), error);
    }

    #[track_caller]
    fn scalar(&self, issue: impl FnOnce(*mut i32)) -> Result<u32> {
        self.expect(0);
        let mut dst = [GUARD; 3];
        issue(dst.as_mut_ptr().wrapping_add(1));
        let error = (self.error)();
        assert_eq!([dst[0], dst[2]], [GUARD; 2]);
        if error != 0 {
            assert_eq!(dst[1], GUARD);
            Err(error)
        } else {
            Ok(dst[1] as u32)
        }
    }
    fn integer(&self, key: u32) -> u32 {
        // SAFETY: each selected pname returns one GLint.
        self.scalar(|dst| unsafe { (self.query)(key, dst) })
            .unwrap()
    }
    fn word(&self, index: u32) -> Result<u32> {
        // SAFETY: GL_SAMPLE_MASK_VALUE is a single 32-bit bitfield.
        self.scalar(|dst| unsafe { (self.indexed)(MASK_VALUE, index, dst) })
    }
    fn rb(&self, key: u32) -> Result<u32> {
        // SAFETY: each selected pname returns one GLint.
        self.scalar(|dst| unsafe { (self.rb_query)(RBO, key, dst) })
    }
    fn attachment(&self, point: u32, key: u32) -> u32 {
        // SAFETY: each selected pname returns one GLint.
        self.scalar(|dst| unsafe { (self.fb_query)(FBO, point, key, dst) })
            .unwrap()
    }
    fn name(&self, generate: Generate) -> u32 {
        let mut id = 0;
        // SAFETY: exactly one writable GLuint.
        unsafe { generate(1, &mut id) };
        self.expect(0);
        assert_ne!(id, 0);
        id
    }
    fn target(&self, samples: i32) -> (u32, u32) {
        let frame = self.name(self.gen_fb);
        let color = self.name(self.gen_rb);
        (self.bind_fb)(FBO, frame);
        (self.bind_rb)(RBO, color);
        (self.multi)(RBO, samples, RGBA8, 16, 16);
        (self.attach)(FBO, COLOR0, RBO, color);
        assert_eq!((self.check)(FBO), COMPLETE);
        self.expect(0);
        (frame, color)
    }
}

#[test]
fn sparse_and_depth_only_fbos_validate_every_attachment_and_sample_count() {
    for client in [ES, CORE] {
        let gl = Gl::open(client, None);
        let (_, rgba) = gl.target(4);
        let aux = gl.name(gl.gen_rb);
        (gl.bind_rb)(RBO, aux);
        (gl.multi)(RBO, 0, RGBA8, 16, 16);
        (gl.attach)(FBO, COLOR7, RBO, aux);
        assert_eq!((gl.check)(FBO), INCOMPLETE_MULTISAMPLE);
        (gl.multi)(RBO, 4, RGBA8, 12, 16);
        assert_eq!((gl.check)(FBO), UNSUPPORTED);
        (gl.multi)(RBO, 4, RGBA8, 16, 16);
        assert_eq!((gl.check)(FBO), COMPLETE);
        // SAFETY: deleting the first renderbuffer only detaches COLOR0.
        unsafe { (gl.del_rb)(1, &rgba) }
        assert_eq!(gl.attachment(COLOR7, OBJECT_NAME), aux);
        assert_eq!(gl.attachment(COLOR0, OBJECT_NAME), 0);
        if client == CORE {
            assert_eq!((gl.check)(FBO), INCOMPLETE_DRAW_BUFFER);
            assert_eq!(vertex::clear_mask(0x4000, 0), INVALID_FRAMEBUFFER);
            routing::draw(COLOR7);
            assert_eq!((gl.check)(FBO), INCOMPLETE_READ_BUFFER);
        } else {
            assert_eq!((gl.check)(FBO), COMPLETE);
        }
        routing::read(COLOR7);
        assert_eq!((gl.check)(FBO), COMPLETE);
        assert_eq!(gl.integer(SAMPLES), 4);
        routing::read(0);
        // SAFETY: zero names disable all draws on this FBO.
        unsafe { routing::draw_many(0, null()) };
        (gl.attach)(FBO, COLOR7, RBO, 0);
        (gl.multi)(RBO, 4, D24S8, 16, 16);
        (gl.attach)(FBO, DEPTH_STENCIL, RBO, aux);
        assert_eq!((gl.check)(FBO), COMPLETE);
        assert_eq!(gl.integer(SAMPLES), 4);
        assert_eq!(vertex::clear_mask(0x4000, 1), 0);
        assert!(!vertex::pending());
        assert_eq!(vertex::clear_mask(0x500, 0), 0);
        assert!(vertex::pending());
        assert_eq!(current(|c| Ok(vertex::written_slots(c))), 0);
        gl.expect(0);
    }
}

#[test]
fn aliased_slots_cannot_turn_a_recorded_clear_into_permanent_self_contention() {
    for client in [ES, CORE] {
        let gl = Gl::open(client, None);
        let (_, rb) = gl.target(0);
        (gl.attach)(FBO, COLOR0 + 1, RBO, rb);
        let set = |modes: [u32; 2]| {
            // SAFETY: both selectors stay readable for the call.
            unsafe { routing::draw_many(2, modes.as_ptr()) }
        };
        set([COLOR0, COLOR0 + 1]);
        assert_eq!((gl.check)(FBO), UNSUPPORTED);
        assert_eq!(vertex::clear_mask(0x4000, 0), INVALID_FRAMEBUFFER);
        assert!(!vertex::pending());
        set([COLOR0, 0]);
        assert_eq!((gl.check)(FBO), COMPLETE);
        assert_eq!(vertex::clear_mask(0x4000, 1), 0);
        gl.expect(0);
        // Splitting the pass requires a render file. This intentionally
        // device-less context must retain the old route and all old writes.
        set([0, COLOR0 + 1]);
        gl.expect(INVALID_OPERATION);
        assert_eq!((gl.integer(0x8825), gl.integer(0x8826)), (COLOR0, 0));
        assert_eq!(current(|c| Ok(vertex::written_slots(c))), 1);
    }
}

#[test]
fn a_lost_context_cannot_be_downgraded_to_a_route_or_device_error() {
    let gl = Gl::open(CORE, None);
    gl.target(4);
    current(|c| {
        vertex::lose(c);
        Ok(())
    });
    routing::draw(COLOR7);
    gl.expect(0x507);
    assert_eq!(gl.integer(0x8825), COLOR0);
    assert!(!synchronize());
    gl.expect(0x507);
    assert_eq!(flush_result(g31_abi::NO_MEMORY), Err(OUT_OF_MEMORY));
    assert_eq!(flush_result(g31_abi::BUSY), Err(INVALID_OPERATION));
}

#[test]
fn requested_minimum_rounds_to_four_and_invalid_storage_is_transactional() {
    for client in [ES, CORE] {
        let gl = Gl::open(client, None);
        assert_eq!(gl.integer(0x8d57), 4);
        (gl.multi)(RBO, 4, RGBA8, 16, 16);
        gl.expect(INVALID_OPERATION);
        let rb = gl.name(gl.gen_rb);
        (gl.bind_rb)(RBO, rb);
        for format in [RGBA8, D24S8, DEPTH24] {
            for minimum in 0..=4 {
                (gl.multi)(RBO, minimum, format, 23, 13);
                assert_eq!(gl.rb(RB_SAMPLES), Ok(if minimum == 0 { 0 } else { 4 }));
                assert_eq!(gl.rb(0x8d44), Ok(format));
            }
            for (n, expected) in [
                (-1, INVALID_VALUE),
                (
                    5,
                    if client == ES {
                        INVALID_OPERATION
                    } else {
                        INVALID_VALUE
                    },
                ),
            ] {
                (gl.multi)(RBO, n, RGBA8, 2, 3);
                gl.expect(expected);
                assert_eq!(gl.rb(RB_SAMPLES), Ok(4));
                assert_eq!(gl.rb(0x8d42), Ok(23));
                assert_eq!(gl.rb(0x8d43), Ok(13));
                assert_eq!(gl.rb(0x8d44), Ok(format));
            }
            (gl.storage)(RBO, format, 16, 16);
            assert_eq!(gl.rb(RB_SAMPLES), Ok(0));
            (gl.multi)(RBO, 4, RGBA8, 16384, 16384);
            gl.expect(OUT_OF_MEMORY);
            assert_eq!(gl.rb(RB_SAMPLES), Ok(0));
            assert_eq!(gl.rb(0x8d42), Ok(16));
            assert_eq!(gl.rb(0x8d44), Ok(format));
        }
        (gl.multi)(FBO, 2, RGBA8, 16, 16);
        gl.expect(INVALID_ENUM);
        (gl.multi)(RBO, 4, RGBA8, -1, 16);
        gl.expect(INVALID_VALUE);
        assert_eq!(gl.rb(RB_SAMPLES), Ok(0));
    }
}

#[test]
fn shared_renderbuffers_reallocate_without_sharing_fbos_or_deleting_old_attachments() {
    for client in [ES, CORE] {
        let a = Gl::open(client, None);
        let (frame, color) = a.target(4);
        let zs = a.name(a.gen_rb);
        (a.bind_rb)(RBO, zs);
        (a.storage)(RBO, D24S8, 16, 16);
        (a.attach)(FBO, DEPTH_STENCIL, RBO, zs);
        assert_eq!((a.check)(FBO), INCOMPLETE_MULTISAMPLE);
        (a.multi)(RBO, 2, D24S8, 16, 16);
        assert_eq!((a.check)(FBO), COMPLETE);
        for point in [DEPTH, STENCIL, DEPTH_STENCIL] {
            assert_eq!(a.attachment(point, OBJECT_TYPE), RBO);
            assert_eq!(a.attachment(point, OBJECT_NAME), zs);
        }
        assert_eq!(a.attachment(DEPTH, 0x8216), 24);
        assert_eq!(a.attachment(STENCIL, 0x8217), 8);
        assert_eq!(a.attachment(COLOR0, 0x8215), 8);

        let b = Gl::open(client, Some(&a));
        assert_eq!((b.is_fb)(frame), 0);
        assert_ne!((b.is_rb)(color), 0);
        assert_eq!(b.integer(SAMPLES), 0);
        (b.bind_rb)(RBO, color);
        (b.multi)(RBO, 0, RGBA8, 16, 16);
        assert_eq!(b.rb(RB_SAMPLES), Ok(0));
        a.resume();
        (a.bind_fb)(FBO, frame);
        assert_eq!((a.check)(FBO), INCOMPLETE_MULTISAMPLE);
        b.resume();
        (b.multi)(RBO, 1, RGBA8, 16, 16);
        let other = b.name(b.gen_fb);
        (b.bind_fb)(FBO, other);
        (b.attach)(FBO, COLOR0, RBO, color);
        assert_eq!(b.integer(SAMPLES), 4);
        // SAFETY: these deletes each consume one live or reserved GL name.
        unsafe { (b.del_rb)(1, &color) };
        assert_eq!(b.integer(0x8ca7), 0);
        assert_eq!(b.rb(RB_SAMPLES), Err(INVALID_OPERATION));
        assert_eq!((b.check)(FBO), MISSING);
        assert_eq!(b.attachment(COLOR0, OBJECT_TYPE), 0);

        a.resume();
        assert_eq!((a.is_rb)(color), 0);
        assert_eq!(a.attachment(COLOR0, OBJECT_NAME), color);
        assert_eq!((a.check)(FBO), COMPLETE);
        assert_eq!(a.integer(SAMPLES), 4);
        // SAFETY: each name belongs to the matching namespace in a.
        unsafe { (a.del_rb)(1, &zs) };
        assert_eq!(a.attachment(DEPTH, OBJECT_TYPE), 0);
        assert_eq!(a.attachment(STENCIL, OBJECT_TYPE), 0);
        assert_eq!((a.check)(FBO), COMPLETE);
        unsafe { (a.del_fb)(1, &frame) };
        assert_eq!(a.integer(0x8ca6), 0);
        assert_eq!(a.integer(0x8caa), 0);
        assert_eq!(a.integer(SAMPLE_BUFFERS), 0);
    }
}

#[test]
fn positions_and_sample_counts_follow_draw_framebuffer_only() {
    for client in [CORE, ES] {
        let gl = Gl::open(client, None);
        let (single, _) = gl.target(0);
        let (multi, _) = gl.target(3);
        (gl.bind_fb)(READ, single);
        assert_eq!(gl.integer(SAMPLE_BUFFERS), 1);
        assert_eq!(gl.integer(SAMPLES), 4);
        // The user FBO uses lower-left row zero; the four hardware
        // positions are measured from the same corner in sixteenths.
        for (i, [x, y]) in [[6., 2.], [14., 6.], [2., 10.], [10., 14.]]
            .into_iter()
            .enumerate()
        {
            let mut out = [-2.; 4];
            // SAFETY: two floats of payload surrounded by sentinels.
            unsafe { (gl.position)(POSITION, i as u32, out.as_mut_ptr().wrapping_add(1)) };
            gl.expect(0);
            assert_eq!(out, [-2., x / 16., y / 16., -2.]);
        }
        for (key, index, expected) in [
            (POSITION, 4, INVALID_VALUE),
            (POSITION, u32::MAX, INVALID_VALUE),
            (SAMPLES, 0, INVALID_ENUM),
        ] {
            let mut out = [-3.; 4];
            // SAFETY: invalid queries still receive a valid output pair.
            unsafe { (gl.position)(key, index, out.as_mut_ptr().wrapping_add(1)) };
            gl.expect(expected);
            assert_eq!(out, [-3.; 4]);
        }
        (gl.bind_fb)(READ, multi);
        (gl.bind_fb)(DRAW, single);
        assert_eq!(gl.integer(SAMPLES), 0);
        assert_eq!(gl.integer(SAMPLE_BUFFERS), 0);
        assert_eq!(gl.integer(0x8caa), multi);
        assert_eq!(gl.integer(0x8ca6), single);
        let mut unchanged = [-1.; 2];
        let mut rgba = [0x5au8; 4];
        // SAFETY: the multisampled read target must reject a direct
        // read before any render file lookup or client memory write.
        unsafe {
            (gl.position)(POSITION, 0, unchanged.as_mut_ptr());
            gl.expect(INVALID_VALUE);
            let frames = &*((*table()).framebuffer)();
            (frames.read)(0, 0, 1, 1, 0x1908, 0x1401, rgba.as_mut_ptr().cast());
        }
        gl.expect(INVALID_OPERATION);
        assert_eq!(unchanged, [-1.; 2]);
        assert_eq!(rgba, [0x5a; 4]);
    }
}

// Copy the same per-draw state that the vertex packet retains. Apply it
// after later PFN updates, without constructing a device or a fake draw.
fn snapshot() -> samples::Coverage {
    current(|c| Ok(Some(c.raster.samples))).unwrap()
}
fn resolved(captured: samples::Coverage, count: u32) -> g31_linux::RasterState {
    let mut out = g31_linux::RasterState::default();
    captured.apply(&mut out, count);
    out
}

#[test]
fn mask_and_coverage_are_per_context_preserve_high_bits_and_freeze_at_capture() {
    for client in [ES, CORE] {
        let gl = Gl::open(client, None);
        let _ = gl.target(4);
        assert_eq!(gl.integer(0x8e59), 1);
        assert_eq!(gl.word(0), Ok(u32::MAX));
        assert_eq!(gl.integer(INVERT), 0);
        for flag in [MASK, COVERAGE, ALPHA_COVERAGE] {
            assert_eq!((gl.enabled)(flag), 0);
            (gl.enable)(flag);
            assert_eq!(gl.integer(flag), 1);
        }
        (gl.mask)(0, 0x8000_0005);
        for index in [1, u32::MAX] {
            (gl.mask)(index, 0);
            gl.expect(INVALID_VALUE);
            assert_eq!(gl.word(index), Err(INVALID_VALUE));
            assert_eq!(gl.word(0), Ok(0x8000_0005));
        }
        (gl.coverage)(0.5, 0);
        let first = snapshot();
        (gl.coverage)(0.5, 1);
        let inverted = snapshot();
        assert_eq!(gl.integer(INVERT), 1);
        for (input, expected) in [(-1., 0.), (0.375, 0.375), (2., 1.)] {
            (gl.coverage)(input, 0);
            let mut out = [-2.; 3];
            // SAFETY: the queried coverage value occupies one GLfloat.
            unsafe { (gl.float)(COVERAGE_VALUE, out.as_mut_ptr().wrapping_add(1)) };
            gl.expect(0);
            assert_eq!(out, [-2., expected, -2.]);
        }
        // Whole numbers are rounded, unless they are a color or a depth.
        assert_eq!(gl.integer(COVERAGE_VALUE), 1);
        (gl.mask)(0, 2);
        (gl.disable)(ALPHA_COVERAGE);
        let b = Gl::open(client, Some(&gl));
        assert_eq!(b.word(0), Ok(u32::MAX));
        assert_eq!(b.integer(MASK), 0);
        assert_eq!(b.integer(COVERAGE), 0);
        (b.mask)(0, 9);
        gl.resume();
        assert_eq!(gl.word(0), Ok(2));
        assert_eq!(resolved(snapshot(), 4).sample_mask, 2);
        let state = resolved(first, 4);
        assert!(state.alpha_to_coverage && state.multisample);
        assert_eq!(state.sample_mask, 1);
        assert_eq!(resolved(inverted, 4).sample_mask, 4);
        let single = resolved(first, 0);
        assert!(!single.alpha_to_coverage);
        assert_eq!(single.sample_mask, u16::MAX);
        if client == CORE {
            assert_eq!((gl.enabled)(MULTISAMPLE), 1);
            (gl.disable)(MULTISAMPLE);
            assert!(!resolved(snapshot(), 4).multisample);
            assert_eq!(gl.integer(MULTISAMPLE), 0);
        } else {
            (gl.disable)(MULTISAMPLE);
            gl.expect(INVALID_ENUM);
            assert!(resolved(snapshot(), 4).multisample);
        }
        gl.expect(0);
    }
}

#[test]
fn es_reports_only_four_for_supported_renderbuffer_formats_and_honors_capacity() {
    let gl = Gl::open(ES, None);
    for format in [RGBA8, D24S8, DEPTH24] {
        for (key, value) in [(NUM_COUNTS, 1), (SAMPLES, 4)] {
            for n in [0, 1, 3] {
                let mut out = [GUARD; 5];
                // SAFETY: reserve the complete requested range between
                // guards. There is exactly one result even for capacity 3.
                unsafe { (gl.formats)(RBO, format, key, n, out.as_mut_ptr().wrapping_add(1)) };
                gl.expect(0);
                assert_eq!(
                    out,
                    [
                        GUARD,
                        if n > 0 { value } else { GUARD },
                        GUARD,
                        GUARD,
                        GUARD
                    ]
                );
            }
        }
    }
    for (target, format, key, n, error) in [
        (FBO, RGBA8, SAMPLES, 1, INVALID_ENUM),
        (RBO, 0, SAMPLES, 1, INVALID_ENUM),
        (RBO, RGBA8, POSITION, 1, INVALID_ENUM),
        (RBO, RGBA8, SAMPLES, -1, INVALID_VALUE),
    ] {
        // SAFETY: all successful or failed requests have at most one slot.
        let answer = gl.scalar(|dst| unsafe { (gl.formats)(target, format, key, n, dst) });
        assert_eq!(answer, Err(error));
    }
}

#[test]
fn dither_defaults_on_and_disabling_it_leaves_the_sample_query_clean() {
    const DITHER: u32 = 0x0bd0;
    for client in [ES, CORE, g31_abi::DESKTOP_COMPAT] {
        let gl = Gl::open(client, None);
        gl.target(4);
        let check = |expected: u8| {
            assert_eq!((gl.enabled)(DITHER), expected);
            assert_eq!(gl.integer(DITHER), u32::from(expected));
            let mut bit = [9; 3];
            let mut wide = [-1; 3];
            let mut number = [-1.; 3];
            // SAFETY: DITHER returns one scalar of the named query type.
            unsafe {
                (gl.boolean)(DITHER, &mut bit[1]);
                (gl.wide)(DITHER, &mut wide[1]);
                (gl.float)(DITHER, &mut number[1]);
            }
            gl.expect(0);
            assert_eq!(bit, [9, expected, 9]);
            assert_eq!(wide, [-1, i64::from(expected), -1]);
            assert_eq!(number, [-1., f32::from(expected), -1.]);
        };
        check(1);
        (gl.disable)(DITHER);
        // Match the first two relevant entry points of occlusion.c.
        let mut samples = -1;
        // SAFETY: GL_SAMPLES writes one GLint.
        unsafe { (gl.query)(SAMPLES, &mut samples) };
        gl.expect(0);
        assert_eq!(samples, 4);
        check(0);
        (gl.enable_i)(DITHER, 0);
        gl.expect(INVALID_ENUM);
        check(0);
        let peer = Gl::open(client, Some(&gl));
        assert_eq!((peer.enabled)(DITHER), 1);
        gl.resume();
        check(0);
        (gl.enable)(DITHER);
        check(1);
    }
}

const SAMPLED: u32 = 0x9100;
const MISSING: u32 = 0x8cd7;

impl Gl {
    fn texture(&self) -> u32 {
        let id = self.name(self.gen_tex);
        (self.bind_tex)(SAMPLED, id);
        self.expect(0);
        id
    }
    fn default(&self, key: u32) -> Result<u32> {
        // SAFETY: as above.
        self.scalar(|dst| unsafe { (self.get_default)(FBO, key, dst) })
    }
}

#[test]
fn a_framebuffer_takes_a_texture_with_samples_like_a_renderbuffer() {
    for client in [ES, CORE] {
        let gl = Gl::open(client, None);
        let frame = gl.name(gl.gen_fb);
        (gl.bind_fb)(FBO, frame);
        let color = gl.texture();
        assert_eq!(gl.integer(0x9104), color);
        (gl.attach_tex)(FBO, COLOR0, SAMPLED, color, 0);
        assert_ne!((gl.check)(FBO), COMPLETE);
        (gl.tex_storage)(SAMPLED, 2, RGBA8, 23, 13, 1);
        gl.expect(0);
        assert_eq!((gl.check)(FBO), COMPLETE);
        assert_eq!(gl.integer(SAMPLES), 4);
        assert_eq!(gl.attachment(COLOR0, OBJECT_TYPE), 0x1702);
        assert_eq!(gl.attachment(COLOR0, OBJECT_NAME), color);
        // Storage of this kind is there for good.
        (gl.tex_storage)(SAMPLED, 2, RGBA8, 23, 13, 1);
        gl.expect(INVALID_OPERATION);
        (gl.tex_image)(SAMPLED, 2, RGBA8, 23, 13, 1);
        gl.expect(INVALID_OPERATION);

        // Depth of another size, and of the same one.
        let depth = gl.texture();
        (gl.tex_image)(SAMPLED, 4, D24S8, 8, 8, 0);
        (gl.attach_tex)(FBO, DEPTH_STENCIL, SAMPLED, depth, 0);
        assert_ne!((gl.check)(FBO), COMPLETE);
        (gl.tex_image)(SAMPLED, 4, D24S8, 23, 13, 0);
        assert_eq!((gl.check)(FBO), COMPLETE);
        let rb = gl.name(gl.gen_rb);
        (gl.bind_rb)(RBO, rb);
        (gl.multi)(RBO, 0, D24S8, 23, 13);
        (gl.attach)(FBO, DEPTH_STENCIL, RBO, rb);
        assert_eq!((gl.check)(FBO), INCOMPLETE_MULTISAMPLE);
        (gl.multi)(RBO, 4, D24S8, 23, 13);
        assert_eq!((gl.check)(FBO), COMPLETE);

        for (kind, level, code) in [
            (SAMPLED, 1, INVALID_VALUE),
            (TEXTURE_2D, 0, INVALID_OPERATION),
        ] {
            (gl.attach_tex)(FBO, COLOR0, kind, color, level);
            gl.expect(code);
        }
        (gl.bind_tex)(TEXTURE_2D, color);
        gl.expect(INVALID_OPERATION);
        assert_eq!(gl.attachment(COLOR0, OBJECT_NAME), color);
        // SAFETY: one name.
        unsafe { (gl.del_tex)(1, &color) };
        assert_eq!(gl.attachment(COLOR0, OBJECT_TYPE), 0);
        gl.expect(0);
    }
}

#[test]
fn a_texture_with_samples_has_neither_filters_nor_more_than_four_samples() {
    let gl = Gl::open(ES, None);
    (gl.tex_storage)(SAMPLED, 4, RGBA8, 4, 4, 1);
    gl.expect(INVALID_OPERATION); // there is no texture
    gl.texture();
    for (target, samples, format, width, code) in [
        (TEXTURE_2D, 4, RGBA8, 4, INVALID_ENUM),
        (SAMPLED, 4, 0x1908, 4, INVALID_ENUM),
        (SAMPLED, 0, RGBA8, 4, INVALID_VALUE),
        (SAMPLED, 4, RGBA8, 0, INVALID_VALUE),
        (SAMPLED, 5, RGBA8, 4, INVALID_OPERATION),
        (SAMPLED, 1, texture::RG16F, 4, 0),
    ] {
        (gl.tex_storage)(target, samples, format, width, 4, 1);
        gl.expect(code);
    }
    for (key, value, code) in [
        (0x2801, 0x2600, INVALID_ENUM),
        (0x813c, 1, INVALID_OPERATION),
        (0x813c, 0, 0),
        (0x8e42, 0x1905, 0),
    ] {
        (gl.tex_parameter)(SAMPLED, key, value);
        gl.expect(code);
    }
}

#[test]
fn a_framebuffer_without_images_has_a_size_and_samples_of_its_own() {
    const WIDTH: u32 = 0x9310;
    const HEIGHT: u32 = 0x9311;
    const COUNT: u32 = 0x9313;
    for client in [ES, CORE] {
        let gl = Gl::open(client, None);
        (gl.set_default)(FBO, WIDTH, 8);
        gl.expect(INVALID_OPERATION);
        assert_eq!(gl.default(WIDTH), Err(INVALID_OPERATION));
        let frame = gl.name(gl.gen_fb);
        (gl.bind_fb)(FBO, frame);
        assert_eq!((gl.check)(FBO), MISSING);
        (gl.set_default)(FBO, WIDTH, 300);
        assert_eq!((gl.check)(FBO), MISSING);
        (gl.set_default)(FBO, HEIGHT, 200);
        assert_eq!((gl.check)(FBO), COMPLETE);
        let extent = || {
            let mut extent = None;
            current(|c| {
                extent = c.frames.frame(FBO)?.extent();
                Ok(())
            });
            extent.unwrap()
        };
        assert_eq!((extent(), gl.integer(SAMPLES)), (([300, 200], 0), 0));
        (gl.set_default)(FBO, COUNT, 2);
        assert_eq!((extent(), gl.integer(SAMPLES)), (([300, 200], 4), 4));
        for (key, value, code) in [
            (WIDTH, -1, INVALID_VALUE),
            (WIDTH, 16385, INVALID_VALUE),
            (COUNT, 5, INVALID_VALUE),
            (0x9315, 1, INVALID_ENUM),
        ] {
            (gl.set_default)(FBO, key, value);
            gl.expect(code);
        }
        let all = [WIDTH, HEIGHT, 0x9312, COUNT, 0x9314].map(|key| gl.default(key).unwrap());
        assert_eq!(all, [300, 200, 0, 2, 0]);
        // An image has its own size.
        let rb = gl.name(gl.gen_rb);
        (gl.bind_rb)(RBO, rb);
        (gl.storage)(RBO, RGBA8, 16, 8);
        (gl.attach)(FBO, COLOR0, RBO, rb);
        assert_eq!((extent(), gl.integer(SAMPLES)), (([16, 8], 0), 0));
        gl.expect(0);
    }
}
