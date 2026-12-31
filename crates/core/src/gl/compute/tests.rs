//! Resolve every GL command through the resident client ABI. These contexts
//! deliberately have no render file, even when a device exists on the host.
use crate::gl::dispatch::table;
use g31_abi::{GlApi, Handle};
use std::{
    ffi::{CStr, c_char, c_void},
    ptr::{null, null_mut},
};

const ES: u32 = 0x30a0;
const COMPUTE: u32 = 0x91b9;
const LOCAL: u32 = 0x8267;
const SSBO: u32 = 0x90d2;
const INDIRECT: u32 = 0x90ee;
const INVALID_ENUM: u32 = 0x500;
const INVALID_VALUE: u32 = 0x501;
const INVALID_OPERATION: u32 = 0x502;
const INDEXED: &str = include_str!("../../../../compiler/tests/shaders/indexed-es.comp");
const FMA: &str = include_str!("../../../../compiler/tests/shaders/indexed-fma-es.comp");
const SEVEN: &str = include_str!("../../../../compiler/tests/shaders/indexed-local-es.comp");

fn api() -> &'static GlApi {
    // SAFETY: table returns the process-lifetime core dispatch table.
    unsafe { &*table() }
}
struct Context(Handle);
impl Context {
    fn open(client: u32, shared: Option<&Self>) -> Self {
        // SAFETY: shared contexts, when provided, remain live through create.
        let key = unsafe { (api().create)(client, shared.map_or(null_mut(), |c| c.0)) };
        assert!(!key.is_null());
        let ctx = Self(key);
        ctx.bind();
        ctx
    }
    fn bind(&self) {
        // SAFETY: the caller owns a live handle on this thread.
        assert!(unsafe { (api().bind)(self.0) });
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: release the test's reference once, after dropping any TLS binding.
        unsafe {
            (api().unbind)(self.0);
            (api().destroy)(self.0);
        }
    }
}

macro_rules! commands {
    ($($field:ident: $ty:ty = $name:literal;)+) => {
        struct Gl {
            $($field: $ty,)+
        }
        impl Gl {
            fn load() -> Self {
                // SAFETY: each resident entry uses the specified C ABI and signature.
                unsafe {
                    Self {
                        $($field: {
                            let ptr = (api().get_proc)($name.as_ptr());
                            assert!(!ptr.is_null(), "missing {:?}", $name);
                            std::mem::transmute::<*const c_void, $ty>(ptr)
                        },)+
                    }
                }
            }
        }
    };
}
commands! {
    error: extern "C" fn() -> u32 = c"glGetError";
    integer: unsafe extern "C" fn(u32, *mut i32) = c"glGetIntegerv";
    indexed: unsafe extern "C" fn(u32, u32, *mut i32) = c"glGetIntegeri_v";
    shader: extern "C" fn(u32) -> u32 = c"glCreateShader";
    source: unsafe extern "C" fn(u32, i32, *const *const c_char, *const i32) = c"glShaderSource";
    compile: extern "C" fn(u32) = c"glCompileShader";
    shader_iv: unsafe extern "C" fn(u32, u32, *mut i32) = c"glGetShaderiv";
    delete_shader: extern "C" fn(u32) = c"glDeleteShader";
    is_shader: extern "C" fn(u32) -> u8 = c"glIsShader";
    program: extern "C" fn() -> u32 = c"glCreateProgram";
    attach: extern "C" fn(u32, u32) = c"glAttachShader";
    detach: extern "C" fn(u32, u32) = c"glDetachShader";
    link: extern "C" fn(u32) = c"glLinkProgram";
    validate: extern "C" fn(u32) = c"glValidateProgram";
    use_program: extern "C" fn(u32) = c"glUseProgram";
    program_iv: unsafe extern "C" fn(u32, u32, *mut i32) = c"glGetProgramiv";
    delete_program: extern "C" fn(u32) = c"glDeleteProgram";
    is_program: extern "C" fn(u32) -> u8 = c"glIsProgram";
    attribute: unsafe extern "C" fn(u32, *const c_char) -> i32 = c"glGetAttribLocation";
    location: unsafe extern "C" fn(u32, *const c_char) -> i32 = c"glGetUniformLocation";
    active: unsafe extern "C" fn(u32, u32, i32, *mut i32, *mut i32, *mut u32, *mut c_char) = c"glGetActiveUniform";
    ui: extern "C" fn(i32, u32) = c"glUniform1ui";
    uiv: unsafe extern "C" fn(i32, i32, *const u32) = c"glUniform1uiv";
    i: extern "C" fn(i32, i32) = c"glUniform1i";
    iv:unsafe extern "C" fn(i32,i32,*const i32)=c"glUniform1iv";
    get_i:unsafe extern "C" fn(u32,i32,*mut i32)=c"glGetUniformiv";
    f: extern "C" fn(i32, f32) = c"glUniform1f";
    fv: unsafe extern "C" fn(i32, i32, *const f32) = c"glUniform1fv";
    vec2: extern "C" fn(i32, f32, f32) = c"glUniform2f";
    vec4: unsafe extern "C" fn(i32, i32, *const f32) = c"glUniform4fv";
    get_ui: unsafe extern "C" fn(u32, i32, *mut u32) = c"glGetUniformuiv";
    get_f: unsafe extern "C" fn(u32, i32, *mut c_void) = c"glGetUniformfv";
    direct: extern "C" fn(u32, u32, u32) = c"glDispatchCompute";
    indirect: extern "C" fn(isize) = c"glDispatchComputeIndirect";
    draw: unsafe extern "C" fn(u32, i32, i32) = c"glDrawArrays";
    generate: unsafe extern "C" fn(i32, *mut u32) = c"glGenBuffers";
    delete: unsafe extern "C" fn(i32, *const u32) = c"glDeleteBuffers";
    bind: extern "C" fn(u32, u32) = c"glBindBuffer";
    base: extern "C" fn(u32, u32, u32) = c"glBindBufferBase";
    data: unsafe extern "C" fn(u32, isize, *const c_void, u32) = c"glBufferData";
    map: extern "C" fn(u32, isize, isize, u32) -> Handle = c"glMapBufferRange";
    unmap: extern "C" fn(u32) -> u8 = c"glUnmapBuffer";
}

impl Gl {
    #[track_caller]
    fn expect(&self, error: u32) {
        assert_eq!((self.error)(), error);
    }
    fn parameter(&self, program: u32, name: u32) -> i32 {
        let mut out = [-1; 3];
        // SAFETY: even the longest query fits in this buffer.
        unsafe { (self.program_iv)(program, name, out.as_mut_ptr()) };
        out[0]
    }
    fn shader_parameter(&self, shader: u32, name: u32) -> i32 {
        let mut out = -1;
        // SAFETY: each shader query has one scalar output.
        unsafe { (self.shader_iv)(shader, name, &mut out) };
        out
    }
    fn local(&self, program: u32, expected: Option<i32>) {
        let mut out = [-7; 5];
        // SAFETY: three writable GLint elements between two guards.
        unsafe { (self.program_iv)(program, LOCAL, out.as_mut_ptr().add(1)) };
        if let Some(x) = expected {
            self.expect(0);
            assert_eq!(out, [-7, x, 1, 1, -7]);
        } else {
            self.expect(INVALID_OPERATION);
            assert_eq!(out, [-7; 5]);
        }
    }
    fn recompile(&self, shader: u32, source: &str) {
        let p = source.as_ptr().cast();
        // SAFETY: the UTF-8 slice is supplied with an explicit byte length.
        unsafe { (self.source)(shader, 1, &p, &(source.len() as i32)) };
        (self.compile)(shader);
    }
    fn stage(&self, kind: u32, source: &str) -> u32 {
        let s = (self.shader)(kind);
        assert_ne!(s, 0);
        self.recompile(s, source);
        self.expect(0);
        assert_eq!(self.shader_parameter(s, 0x8b4f), kind as i32);
        assert_eq!(self.shader_parameter(s, 0x8b81), 1);
        s
    }
    fn install(&self, source: &str) -> (u32, u32) {
        let s = self.stage(COMPUTE, source);
        let p = (self.program)();
        assert_ne!(p, 0);
        (self.attach)(p, s);
        (self.link)(p);
        assert_eq!(self.parameter(p, 0x8b82), 1);
        (self.use_program)(p);
        (self.validate)(p);
        assert_eq!(self.parameter(p, 0x8b83), 1);
        self.expect(0);
        (p, s)
    }
    fn uniforms(&self, p: u32, ty: u32, expected: &[(&CStr, i32)]) {
        assert_eq!(self.parameter(p, 0x8b86), expected.len() as i32);
        assert_eq!(self.parameter(p, 0x8b89), 0);
        let mut seen = Vec::new();
        for i in 0..expected.len() {
            let (mut len, mut size, mut kind) = (-1, -1, 0);
            let mut name = [0xffu8; 32];
            // SAFETY: scalar outputs and the declared name buffer are writable.
            unsafe {
                (self.active)(
                    p,
                    i as u32,
                    name.len() as i32,
                    &mut len,
                    &mut size,
                    &mut kind,
                    name.as_mut_ptr().cast(),
                );
            }
            self.expect(0);
            assert_eq!((size, kind), (1, ty));
            let name = CStr::from_bytes_until_nul(&name).unwrap();
            assert_eq!(name.to_bytes().len(), len as usize);
            // SAFETY: CStr supplies a NUL-terminated name for both lookups.
            unsafe {
                let location = (self.location)(p, name.as_ptr());
                assert!(expected.contains(&(name, location)));
                assert_eq!((self.attribute)(p, name.as_ptr()), -1);
                assert!(!seen.contains(&location));
                seen.push(location);
            }
        }
        // SAFETY: this is a NUL-terminated static name.
        assert_eq!(unsafe { (self.location)(p, c"absent".as_ptr()) }, -1);
        self.expect(0);
    }
    fn int(&self, p: u32, at: i32) -> i32 {
        let mut out = [0x5555_5555; 3];
        // SAFETY: one writable scalar between two guards.
        unsafe { (self.get_i)(p, at, out.as_mut_ptr().add(1)) }
        self.expect(0);
        assert_eq!([out[0], out[2]], [0x5555_5555; 2]);
        out[1]
    }

    fn uint(&self, p: u32, location: i32) -> u32 {
        let mut out = [0x5555_5555; 3];
        // SAFETY: one unsigned scalar between two guards.
        unsafe { (self.get_ui)(p, location, out.as_mut_ptr().add(1)) };
        self.expect(0);
        assert_eq!([out[0], out[2]], [0x5555_5555; 2]);
        out[1]
    }
    fn buffer(&self, target: u32, words: &[u32]) -> u32 {
        let mut name = 0;
        // SAFETY: one writable name and a slice borrowed during BufferData.
        unsafe {
            (self.generate)(1, &mut name);
            (self.bind)(target, name);
            (self.data)(
                target,
                size_of_val(words) as isize,
                words.as_ptr().cast(),
                0x88e8,
            );
        }
        self.expect(0);
        assert_ne!(name, 0);
        name
    }
}

#[test]
fn uint_locations_are_sparse_and_preserve_all_bits() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    let (p, _) = gl.install(INDEXED);
    gl.local(p, Some(32));
    gl.uniforms(p, 0x1405, &[(c"factor", 1), (c"bias", 4)]);
    assert_eq!(gl.parameter(p, 0x8b87), 7);
    assert_eq!(gl.uint(p, 1), 0);
    (gl.ui)(1, 0xfedc_ba98);
    let mut values = [u32::MAX, 1];
    // SAFETY: one value is consumed before the source is overwritten.
    unsafe { (gl.uiv)(4, 1, values.as_ptr()) };
    values.fill(0);
    (gl.ui)(-1, 7);
    // SAFETY: no input is read for a zero count or ignored location.
    unsafe {
        (gl.uiv)(-1, 1, null());
        (gl.uiv)(1, 0, null());
    }
    gl.expect(0);
    // A shader can have a uniform there that it does not use.
    for location in [-2, 0, 2, 3, 5, i32::MAX] {
        (gl.ui)(location, 0);
        let known = (0..1024).contains(&location);
        gl.expect(if known { 0 } else { INVALID_OPERATION });
        let mut out = 0xcafe;
        // SAFETY: even an unexpected successful query would fit.
        unsafe { (gl.get_ui)(p, location, &mut out) };
        gl.expect(INVALID_OPERATION);
        assert_eq!(out, 0xcafe);
    }
    for (count, error) in [(-1, INVALID_VALUE), (2, INVALID_OPERATION)] {
        // SAFETY: the backing slice has space for both values.
        unsafe { (gl.uiv)(1, count, values.as_ptr()) };
        gl.expect(error);
    }
    (gl.i)(1, -1);
    gl.expect(INVALID_OPERATION);
    (gl.f)(4, 2.0);
    gl.expect(INVALID_OPERATION);
    assert_eq!(gl.uint(p, 1), 0xfedc_ba98);
    assert_eq!(gl.uint(p, 4), u32::MAX);
}

#[test]
fn float_uniforms_preserve_signed_zero_and_survive_program_switches() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    let (p, _) = gl.install(FMA);
    gl.local(p, Some(64));
    gl.uniforms(p, 0x1406, &[(c"bias", 0), (c"x", 2), (c"y", 3)]);
    (gl.f)(0, -0.0);
    (gl.f)(2, 1.25);
    let mut src = -23.75;
    // SAFETY: one live f32, consumed before the call returns.
    unsafe { (gl.fv)(3, 1, &src) };
    src = 0.;
    gl.expect(0);
    (gl.f)(1, src);
    gl.expect(INVALID_OPERATION);
    (gl.ui)(2, 0);
    gl.expect(INVALID_OPERATION);
    (gl.vec2)(3, 4., 5.);
    gl.expect(INVALID_OPERATION);
    let (q, _) = gl.install(SEVEN);
    gl.local(q, Some(7));
    gl.uniforms(q, 0x1405, &[]);
    (gl.f)(0, 2.);
    gl.expect(INVALID_OPERATION);
    for (location, expected) in [(0, -0.0f32), (2, 1.25), (3, -23.75)] {
        let mut out = [42f32; 3];
        // SAFETY: each noncurrent program uniform occupies one f32.
        unsafe { (gl.get_f)(p, location, out.as_mut_ptr().add(1).cast()) };
        gl.expect(0);
        assert_eq!(
            out.map(f32::to_bits),
            [42., expected, 42.].map(f32::to_bits)
        );
    }
}

#[test]
fn direct_counts_are_checked_before_zero_and_never_emulated_on_host() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    (gl.direct)(0, 1, 1);
    gl.expect(INVALID_OPERATION);
    gl.install(INDEXED);
    for (name, expected) in [(0x91be, [65535; 3]), (0x91bf, [128, 128, 64])] {
        let mut out = -1;
        for index in 0..=3 {
            // SAFETY: one indexed integer is writable for every call.
            unsafe { (gl.indexed)(name, index, &mut out) };
            if index == 3 {
                gl.expect(INVALID_VALUE);
                assert_eq!(out, expected[2]);
            } else {
                gl.expect(0);
                assert_eq!(out, expected[index as usize]);
            }
        }
    }
    // Threads of a workgroup, bytes that they share, uniforms, buffers, blocks
    // of uniforms and textures.
    for (limit, expected) in [
        (0x90eb, 128),
        (0x8262, 32768),
        (0x8263, 4096),
        (0x90db, 16),
        (0x91bb, 12),
        (0x91bc, 16),
    ] {
        let mut out = 0;
        // SAFETY: each of them is a single GLint.
        unsafe { (gl.integer)(limit, &mut out) };
        gl.expect(0);
        assert_eq!(out, expected);
    }
    for [x, y, z] in [[0, 1, 1], [65535, 0, 1], [0, 2, 1], [1, 1, 0], [0; 3]] {
        (gl.direct)(x, y, z);
        gl.expect(0);
    }
    for [x, y, z] in [
        [65536, 0, 1],
        [0, 65536, 1],
        [0, 1, 65536],
        [u32::MAX, 1, 1],
    ] {
        (gl.direct)(x, y, z);
        gl.expect(INVALID_VALUE);
    }
    let initial = [0xa5a5_5a5a; 32];
    let buffer = gl.buffer(SSBO, &initial);
    (gl.base)(SSBO, 2, buffer);
    (gl.ui)(1, 3);
    (gl.ui)(4, 9);
    gl.expect(0);
    (gl.direct)(1, 1, 1);
    gl.expect(INVALID_OPERATION);
    let bytes = size_of_val(&initial);
    let map = (gl.map)(SSBO, 0, bytes as isize, 1);
    assert!(!map.is_null());
    // SAFETY: read only the requested range before unmapping.
    assert_eq!(unsafe { map.cast::<[u32; 32]>().read_unaligned() }, initial);
    assert_eq!((gl.unmap)(SSBO), 1);
    assert_eq!((api().finish_compute)(), 0);
    gl.expect(0);
}

#[test]
fn indirect_needs_a_complete_unmapped_command_at_the_requested_byte_offset() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    gl.install(INDEXED);
    (gl.indirect)(0);
    gl.expect(INVALID_OPERATION);
    let out = gl.buffer(SSBO, &[7; 32]);
    (gl.base)(SSBO, 2, out);
    let commands = [u32::MAX, 0, 1, 1, 1, 1, 1, 65536, 0, 1];
    let args = gl.buffer(INDIRECT, &commands);
    for (offset, error) in [
        (4, 0),
        (16, INVALID_OPERATION),
        (28, INVALID_VALUE),
        (32, INVALID_OPERATION),
        (-4, INVALID_VALUE),
        (2, INVALID_VALUE),
        (isize::MAX - 3, INVALID_OPERATION),
    ] {
        (gl.indirect)(offset);
        gl.expect(error);
    }
    assert!(!(gl.map)(INDIRECT, 4, 12, 1).is_null());
    (gl.indirect)(4);
    gl.expect(INVALID_OPERATION);
    assert_eq!((gl.unmap)(INDIRECT), 1);
    (gl.indirect)(4);
    gl.expect(0);
    // SAFETY: args is a live buffer name for the duration of deletion.
    unsafe { (gl.delete)(1, &args) };
    gl.expect(0);
    (gl.indirect)(4);
    gl.expect(INVALID_OPERATION);
}

#[test]
fn failed_relink_keeps_installed_binary_until_a_successful_replacement() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    let (p, s) = gl.install(INDEXED);
    (gl.ui)(1, 0xf123_4567);
    gl.recompile(s, "#version 310 es\nvoid main() {");
    assert_eq!(gl.shader_parameter(s, 0x8b81), 0);
    assert!(gl.shader_parameter(s, 0x8b84) > 1);
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 0);
    assert!(gl.parameter(p, 0x8b84) > 1);
    gl.expect(0);
    gl.local(p, None);
    (gl.use_program)(p);
    gl.expect(INVALID_OPERATION);
    (gl.ui)(1, 3);
    (gl.direct)(1, 0, 1);
    gl.expect(0);
    let mut current = -1;
    // SAFETY: GL_CURRENT_PROGRAM is one GLint.
    unsafe { (gl.integer)(0x8b8d, &mut current) };
    assert_eq!(current, p as i32);
    gl.recompile(s, INDEXED);
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 1);
    assert_eq!(gl.uint(p, 1), 0);
    gl.recompile(s, SEVEN);
    (gl.link)(p);
    gl.local(p, Some(7));
    (gl.ui)(1, 9);
    gl.expect(INVALID_OPERATION);
    (gl.direct)(0, 1, 1);
    gl.expect(0);
}

#[test]
fn shared_deletion_waits_for_the_last_installed_executable() {
    let first = Context::open(ES, None);
    let gl = Gl::load();
    let (p, s) = gl.install(INDEXED);
    let second = Context::open(ES, Some(&first));
    (gl.use_program)(p);
    (gl.ui)(4, u32::MAX);
    (gl.delete_shader)(s);
    (gl.delete_program)(p);
    assert_eq!(gl.shader_parameter(s, 0x8b80), 1);
    assert_eq!(gl.parameter(p, 0x8b80), 1);
    (gl.use_program)(0);
    (gl.direct)(0, 1, 1);
    gl.expect(INVALID_OPERATION);
    first.bind();
    assert_eq!(gl.uint(p, 4), u32::MAX);
    (gl.direct)(0, 1, 1);
    gl.expect(0);
    gl.install(SEVEN);
    second.bind();
    assert_eq!((gl.is_program)(p), 0);
    assert_eq!((gl.is_shader)(s), 0);
    gl.expect(0);
}

#[test]
fn mixed_stages_fail_link_and_graphics_cannot_dispatch_compute() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    let (p, s) = gl.install(SEVEN);
    // SAFETY: no client arrays are enabled. A compute-only binding cannot draw.
    unsafe { (gl.draw)(4, 0, 3) };
    gl.expect(INVALID_OPERATION);
    assert!(!(api().pending)());
    let vertex = gl.stage(
        0x8b31,
        include_str!("../../../../compiler/tests/shaders/position3.vert"),
    );
    let fragment = gl.stage(
        0x8b30,
        include_str!("../../../../compiler/tests/shaders/position3.frag"),
    );
    (gl.attach)(p, vertex);
    (gl.attach)(p, fragment);
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b85), 3);
    assert_eq!(gl.parameter(p, 0x8b82), 0);
    assert!(gl.parameter(p, 0x8b84) > 1);
    (gl.direct)(0, 1, 1);
    gl.expect(0);
    (gl.detach)(p, s);
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 1);
    gl.expect(0);
    gl.local(p, None);
    (gl.direct)(0, 1, 1);
    gl.expect(INVALID_OPERATION);
}

#[test]
fn desktop_context_rejects_es_compute() {
    let _ctx = Context::open(0x30a2, None);
    let gl = Gl::load();
    assert_eq!((gl.shader)(COMPUTE), 0);
    gl.expect(INVALID_ENUM);
    (gl.direct)(0, 1, 1);
    gl.expect(INVALID_OPERATION);
}

#[test]
fn image_and_numeric_uniforms_keep_distinct_locations_and_relink_lifetimes() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    let source = "#version 320 es
        layout(local_size_y=2)in;
        layout(binding=6,location=7,rgba8) writeonly uniform highp image2D dst;
        layout(location=37)uniform float gain;
        uniform float unused;
        void main(){imageStore(dst,ivec2(gl_GlobalInvocationID.xy),vec4(gain));}";
    let (p, shader) = gl.install(source);
    assert_eq!(gl.parameter(p, 0x8b86), 2);
    let mut local = [-1; 5];
    // SAFETY: fixed NUL-terminated names and three writable workgroup slots.
    unsafe {
        assert_eq!((gl.location)(p, c"dst".as_ptr()), 7);
        assert_eq!((gl.location)(p, c"gain".as_ptr()), 37);
        assert_eq!((gl.location)(p, c"unused".as_ptr()), -1);
        (gl.program_iv)(p, LOCAL, local.as_mut_ptr().add(1));
    }
    assert_eq!(local, [-1, 1, 2, 1, -1]);
    assert_eq!(gl.uint(p, 7), 6);
    for set in [0, 1, 2] {
        match set {
            0 => (gl.ui)(7, 1),
            1 => (gl.i)(7, 1),
            _ => (gl.f)(7, 0.25),
        }
        gl.expect(INVALID_OPERATION);
        assert_eq!(gl.uint(p, 7), 6);
    }
    (gl.f)(37, 0.25);
    gl.expect(0);
    let mut values = [-1f32; 3];
    // SAFETY: gain is a scalar float with a writable destination.
    unsafe { (gl.get_f)(p, 37, values.as_mut_ptr().add(1).cast()) };
    assert_eq!(values, [-1., 0.25, -1.]);
    // Missing image access is discarded. A zero axis suppresses all stores.
    for grid in [[4, 2, 1], [0, 65535, 1], [1, 2, 0]] {
        (gl.direct)(grid[0], grid[1], grid[2]);
        gl.expect(0);
    }
    (gl.direct)(0, 65536, 1);
    gl.expect(INVALID_VALUE);
    gl.recompile(shader, &source.replace("binding=6", "binding=8"));
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 0);
    (gl.f)(37, 0.5);
    (gl.direct)(2, 3, 1);
    gl.expect(0);
    gl.recompile(shader, &source.replace("binding=6", "binding=0"));
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 1);
    assert_eq!(gl.uint(p, 7), 0);
    gl.expect(0);
}
#[test]
fn two_image_locations_survive_sparse_numeric_relinks_and_unbound_dispatches() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    let src = "#version 310 es
        layout(local_size_x=4,local_size_y=2)in;
        layout(location=0,rgba8,binding=2) writeonly uniform highp image2D dst;
        layout(location=37) uniform float gain;
        layout(location=61,rgba8,binding=7) readonly uniform highp image2D src;
        void main(){
            ivec2 p=ivec2(gl_GlobalInvocationID.xy);
            vec4 v=imageLoad(src,p);
            imageStore(dst,p,v*gain);
        }";
    let (p, s) = gl.install(src);
    let location = |name: &CStr| {
        // SAFETY: NUL-terminated name and a live program.
        unsafe { (gl.location)(p, name.as_ptr()) }
    };
    assert_eq!(
        [location(c"src"), location(c"dst"), location(c"gain")],
        [61, 0, 37]
    );
    assert_eq!(gl.parameter(p, 0x8b86), 3);
    (gl.f)(37, 0.25);
    gl.expect(0);
    for (at, value) in [(0, 2), (61, 7)] {
        assert_eq!(gl.uint(p, at), value);
        (gl.i)(at, 1);
        gl.expect(INVALID_OPERATION);
        assert_eq!(gl.uint(p, at), value);
    }
    for grid in [[1, 1, 1], [0, 3, 1], [1, 0, 1], [1, 1, 0]] {
        (gl.direct)(grid[0], grid[1], grid[2]);
        gl.expect(0);
    }
    let dead = src.replace("v*gain", "vec4(gain)");
    for code in [src, dead.as_str()] {
        gl.recompile(s, &code.replace("binding=7", "binding=8"));
        (gl.link)(p);
        assert_eq!(gl.parameter(p, 0x8b82), 0);
        // The current executable still has its old image locations.
        (gl.i)(61, 3);
        gl.expect(INVALID_OPERATION);
        (gl.f)(37, 0.5);
        (gl.direct)(1, 1, 1);
        gl.expect(0);
    }
    gl.recompile(s, &dead);
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 1);
    assert_eq!(
        [location(c"src"), location(c"dst"), location(c"gain")],
        [-1, 0, 37]
    );
    assert_eq!(gl.parameter(p, 0x8b86), 2);
    assert_eq!(gl.uint(p, 0), 2);
    gl.recompile(s, &src.replace(",binding=7", "").replace(",binding=2", ""));
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 1);
    assert_eq!([gl.uint(p, 0), gl.uint(p, 61)], [0, 0]);
    gl.expect(0);
}

// A device receives only the command window even when its contents look
// like an illegal dispatch to the separate CPU-only ABI fixture.
#[test]
fn indirect_image_validates_the_window_without_interpreting_command_words() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    for source in [
        "#version 310 es
          layout(local_size_x=3,local_size_y=5)in;
          layout(binding=2,rgba8) writeonly uniform highp image2D dst;
          void main(){imageStore(dst,ivec2(gl_GlobalInvocationID.xy),vec4(1.0));}",
        "#version 320 es
          layout(local_size_x=3,local_size_y=5)in;
          layout(binding=7,rgba8) readonly uniform highp image2D src;
          layout(binding=2,rgba8) writeonly uniform highp image2D dst;
          layout(location=53) uniform float gain;
          void main(){ivec2 p=ivec2(gl_GlobalInvocationID.xy);
            imageStore(dst,p,vec4(imageLoad(src,p).bgr*gain,1.0));}",
    ] {
        gl.install(source);
        let issue = |offset| {
            super::current(|c| {
                let program = c.compute_program()?;
                Ok(Some(program.dispatch(c, super::Dispatch::Indirect(offset))))
            })
            .unwrap()
        };
        assert_eq!(issue(0), Err(INVALID_OPERATION));
        let data = [
            3,
            1,
            1,
            0,
            65535,
            1,
            65535,
            0,
            1,
            65535,
            65535,
            0,
            u32::MAX,
            2,
            1,
        ];
        let name = gl.buffer(INDIRECT, &data);
        // No destination. The GPU branch must discard even the last
        // command without copying or examining any of its three words.
        for offset in [0, 12, 24, 36, 48] {
            assert_eq!(issue(offset), Ok(()));
        }
        for (offset, error) in [
            (-4, INVALID_VALUE),
            (1, INVALID_VALUE),
            (52, INVALID_OPERATION),
            (isize::MAX - 3, INVALID_OPERATION),
        ] {
            assert_eq!(issue(offset), Err(error));
        }
        // The headless entry point can only use unmodified CPU inputs.
        for offset in [0, 12, 24, 36] {
            (gl.indirect)(offset);
            gl.expect(0);
        }
        (gl.indirect)(48);
        gl.expect(INVALID_VALUE);
        let ptr = (gl.map)(INDIRECT, 0, size_of_val(&data) as isize, 1);
        assert!(!ptr.is_null());
        assert_eq!(issue(0), Err(INVALID_OPERATION));
        // SAFETY: all fifteen input words are mapped for reading.
        assert_eq!(unsafe { ptr.cast::<[u32; 15]>().read_unaligned() }, data);
        assert_eq!((gl.unmap)(INDIRECT), 1);
        assert_eq!(issue(48), Ok(()));
        // SAFETY: a single live GL buffer name.
        unsafe { (gl.delete)(1, &name) };
        assert_eq!(issue(0), Err(INVALID_OPERATION));
        assert_eq!((api().finish_compute)(), 0);
        gl.expect(0);
    }
}
#[test]
fn atomic_relink_keeps_old_effects_and_validates_direct_and_indirect_domains() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    let source = "#version 320 es
        layout(local_size_x=7) in;
        layout(std430,binding=2) buffer Output {highp uint value[];} dst;
        layout(location=61) uniform uint step;
        uniform uint dead;
        void main(){dst.value[1u+gl_GlobalInvocationID.x]=atomicAdd(dst.value[0],step);}";
    let (p, s) = gl.install(source);
    gl.local(p, Some(7));
    gl.uniforms(p, 0x1405, &[(c"step", 61)]);
    (gl.ui)(61, u32::MAX);
    assert_eq!(gl.uint(p, 61), u32::MAX);
    (gl.f)(61, 1.);
    gl.expect(INVALID_OPERATION);
    for grid in [[0, 2, 1], [4, 65535, 0], [65535, 0, 1]] {
        (gl.direct)(grid[0], grid[1], grid[2]);
        gl.expect(0);
    }
    (gl.direct)(1, 0, 2);
    gl.expect(0);
    (gl.direct)(1, 2, 1);
    gl.expect(INVALID_OPERATION);
    let args = gl.buffer(INDIRECT, &[0, 2, 1, 4, 65535, 0, 4, 1, 1, 0, 65536, 1]);
    for (offset, expected) in [
        (0, 0),
        (12, 0),
        (24, INVALID_OPERATION),
        (36, INVALID_VALUE),
        (40, INVALID_OPERATION),
        (-1, INVALID_VALUE),
    ] {
        (gl.indirect)(offset);
        gl.expect(expected);
    }
    gl.recompile(s, &source.replace("binding=2", "binding=16"));
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 0);
    (gl.ui)(61, 0x8000_1234);
    (gl.indirect)(0);
    gl.expect(0);
    gl.recompile(
        s,
        &source
            .replace("dst.value[1u+gl_GlobalInvocationID.x]=", "")
            .replace("0],step", "0],0u"),
    );
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 1);
    assert_eq!(gl.parameter(p, 0x8b86), 0);
    (gl.ui)(61, 13);
    gl.expect(0);
    (gl.direct)(1, 1, 1);
    gl.expect(INVALID_OPERATION);
    // SAFETY: the client retains this name through deletion.
    unsafe { (gl.delete)(1, &args) }
    gl.expect(0);
    (gl.indirect)(0);
    gl.expect(INVALID_OPERATION);
}
#[test]
fn word_image_binding_and_stream_relink_independently() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    let source = "#version 320 es
        layout(local_size_x=7)in;
        layout(location=61,binding=7,r32ui)uniform highp uimage2D img;
        layout(std430,binding=2)buffer Stream{uint value[];} dst;
        layout(location=20)uniform uint step;
        void main(){dst.value[gl_GlobalInvocationID.x]=imageAtomicAdd(img,ivec2(2,1),step);}";
    let (p, s) = gl.install(source);
    gl.local(p, Some(7));
    assert_eq!(gl.parameter(p, 0x8b86), 2);
    assert_eq!(gl.uint(p, 61), 7);
    (gl.ui)(20, 0x8100_0002);
    assert_eq!(gl.uint(p, 20), 0x8100_0002);
    for setter in [0, 1, 2] {
        match setter {
            0 => (gl.ui)(61, 3),
            1 => (gl.i)(61, 3),
            _ => (gl.f)(61, 3.),
        };
        gl.expect(INVALID_OPERATION);
        assert_eq!(gl.uint(p, 61), 7);
    }
    let args = gl.buffer(INDIRECT, &[0, 2, 1, 65535, 65535, 0, 1, 1, 1]);
    for (at, error) in [
        (0, 0),
        (12, 0),
        (24, INVALID_OPERATION),
        (28, INVALID_OPERATION),
        (-4, INVALID_VALUE),
        (5, INVALID_VALUE),
    ] {
        (gl.indirect)(at);
        gl.expect(error);
    }
    (gl.direct)(0, 65535, 1);
    gl.expect(0);
    (gl.direct)(1, 1, 1);
    gl.expect(INVALID_OPERATION);
    for (from, to) in [
        ("binding=7", "binding=8"),
        ("binding=2", "binding=8"),
        ("320 es", "310 es"),
    ] {
        gl.recompile(s, &source.replace(from, to));
        (gl.link)(p);
        assert_eq!(gl.parameter(p, 0x8b82), 0);
        (gl.ui)(20, 7);
        (gl.indirect)(12);
        gl.expect(0);
    }
    let discard = source
        .replace(
            "layout(std430,binding=2)buffer Stream{uint value[];} dst;",
            "",
        )
        .replace("dst.value[gl_GlobalInvocationID.x]=", "")
        .replace("binding=7", "binding=1");
    gl.recompile(s, &discard);
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 1);
    assert_eq!(gl.uint(p, 61), 1);
    assert_eq!(gl.uint(p, 20), 0);
    let is_empty = super::current(|c| match c.compute_program()? {
        super::Installed::Special(program) => Ok(program.storage().is_none()),
        super::Installed::Linked(_) => Ok(false),
    });
    assert!(is_empty);
    (gl.indirect)(0);
    gl.expect(0);
    // SAFETY: one live command buffer.
    unsafe { (gl.delete)(1, &args) }
    (gl.indirect)(0);
    gl.expect(INVALID_OPERATION);
    assert_eq!((api().finish_compute)(), 0);
    gl.expect(0);
}
#[test]
fn signed_scalar_uniforms_roundtrip_every_bit_and_reject_other_setter_types() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    let src = "#version 310 es
        layout(local_size_x=7)in;
        layout(std430,binding=2) buffer Output{int value[];} dst;
        layout(location=61)uniform highp int step;
        void main(){dst.value[int(gl_GlobalInvocationID.x)+1]=atomicMax(dst.value[0],step);}";
    let (p, s) = gl.install(src);
    gl.uniforms(p, 0x1404, &[(c"step", 61)]);
    assert_eq!(gl.int(p, 61), 0);
    for n in [i32::MIN, i32::MAX, -1, 0, 1, -16_777_217, 16_777_217] {
        (gl.i)(61, n);
        gl.expect(0);
        assert_eq!(gl.int(p, 61), n);
        let input = [0x5555_5555, !n, 0];
        // SAFETY: one GLint beginning at the second slot.
        unsafe { (gl.iv)(61, 1, input.as_ptr().add(1)) }
        assert_eq!(gl.int(p, 61), !n);
        for setter in [0, 1, 2] {
            match setter {
                0 => (gl.ui)(61, 1),
                1 => (gl.f)(61, 3.),
                // SAFETY: two valid words, rejected for a nonarray uniform.
                _ => unsafe { (gl.iv)(61, 2, input.as_ptr()) },
            }
            gl.expect(INVALID_OPERATION);
            assert_eq!(gl.int(p, 61), !n);
        }
    }
    // SAFETY: all commands below must handle a null pointer without loading it.
    unsafe {
        (gl.iv)(61, 0, null());
        gl.expect(0);
        (gl.iv)(-1, 1, null());
        gl.expect(0);
        (gl.iv)(61, 1, null());
        gl.expect(INVALID_VALUE);
        (gl.iv)(61, -1, null());
        gl.expect(INVALID_VALUE);
    }
    gl.recompile(s, &src.replace("int step", "uint step"));
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 0);
    (gl.i)(61, i32::MIN);
    gl.expect(0);
    (gl.direct)(0, 2, 1);
    gl.expect(0);
    gl.recompile(s, src);
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 1);
    assert_eq!(gl.int(p, 61), 0);
    gl.recompile(
        s,
        &src.replace("int value", "uint value")
            .replace("int step", "uint step"),
    );
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 1);
    (gl.i)(61, -7);
    gl.expect(INVALID_OPERATION);
    assert_eq!(gl.uint(p, 61), 0);
}
#[test]
fn signed_image_units_are_immutable_and_indirect_counts_remain_unsigned() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    let source="#version 320 es
        layout(local_size_x=7)in;
        layout(r32i,location=2,binding=3)uniform highp iimage2D image;
        layout(std430,binding=3)buffer S{int value[];} dst;
        layout(location=1)uniform highp int change;
        void main(){dst.value[gl_GlobalInvocationID.x]=imageAtomicCompSwap(image,ivec2(2,1),-7,change);}";
    let (p, s) = gl.install(source);
    (gl.i)(1, -16_777_217);
    assert_eq!(gl.int(p, 1), -16_777_217);
    assert_eq!(gl.int(p, 2), 3);
    (gl.i)(2, 4);
    gl.expect(INVALID_OPERATION);
    assert_eq!(gl.int(p, 2), 3);
    let args = gl.buffer(INDIRECT, &[0, 1, 1, u32::MAX, 1, 1, 1, 1, 1]);
    for (off, expected) in [
        (0, 0),
        (12, INVALID_VALUE),
        (24, INVALID_OPERATION),
        (28, INVALID_OPERATION),
    ] {
        (gl.indirect)(off);
        gl.expect(expected);
    }
    gl.recompile(s, &source.replace("r32i,", "r32ui,"));
    assert_eq!(gl.shader_parameter(s, 0x8b81), 0);
    (gl.link)(p);
    assert_eq!(gl.parameter(p, 0x8b82), 0);
    (gl.i)(1, -1);
    gl.expect(0);
    // SAFETY: args is a single live name.
    unsafe {
        (gl.delete)(1, &args);
    }
    gl.expect(0);
}

#[test]
fn vector_compute_links_2d_geometry_and_snapshots_uniform_words() {
    let _ctx = Context::open(ES, None);
    let gl = Gl::load();
    let (p, _) = gl.install(
        "#version 310 es
        layout(local_size_x=4,local_size_y=3) in;
        layout(std430,binding=2) buffer Output { vec4 p[]; };
        uniform vec4 v;
        void main() {p[gl_GlobalInvocationID.y*12u+gl_GlobalInvocationID.x]=v;}",
    );
    gl.uniforms(p, 0x8b52, &[(c"v", 0)]);
    let mut size = [0; 3];
    let mut out = [0.; 4];
    let values = [0.25, -2., 3.0, 1.5];
    // SAFETY: all arrays have the full queried or supplied width.
    unsafe {
        (gl.program_iv)(p, LOCAL, size.as_mut_ptr());
        (gl.vec4)(0, 1, values.as_ptr());
        (gl.get_f)(p, 0, out.as_mut_ptr().cast());
    }
    gl.expect(0);
    assert_eq!(size, [4, 3, 1]);
    assert_eq!(values, out);
    (gl.f)(0, 1.0);
    gl.expect(INVALID_OPERATION);
    (gl.direct)(0, 2, 1);
    gl.expect(0);
    (gl.direct)(3, 2, 1);
    gl.expect(INVALID_OPERATION); // A headless context cannot execute.
    let (p, _) = gl.install(
        "#version 310 es
        precision highp image2D;
        layout(local_size_x=4,local_size_y=3) in;
        layout(std430,binding=2) readonly buffer Input { vec4 p[]; };
        layout(rgba8,binding=3) writeonly uniform image2D dst;
        shared vec4 line[12];
        void main(){
            uint index=4u*gl_LocalInvocationID.y+gl_LocalInvocationID.x;
            line[index]=p[gl_GlobalInvocationID.y*12u+gl_GlobalInvocationID.x];
            barrier();
            imageStore(dst,ivec2(gl_GlobalInvocationID.xy),line[(index+1u)%12u]);
        }",
    );
    let mut unit = -1;
    // SAFETY: a linked image unit is one signed integer.
    unsafe {
        (gl.get_i)(p, (gl.location)(p, c"dst".as_ptr()), &mut unit);
    }
    gl.expect(0);
    assert_eq!(unit, 3);
}
