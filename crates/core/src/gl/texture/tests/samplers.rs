//! Application-visible state comes through the same GL command table as
//! the vendors. Inspect the immutable captures without submitting to a GPU.
use super::*;
use parameter::{
    BORDER, BORDER_COLOR, COMPARE_FUNC, COMPARE_MODE, LOD_BIAS, MAX_LOD, MIN_LOD, MIRRORED_ONCE,
    SRGB_DECODE, WRAP_R,
};

const ES: u32 = 0x30a0;
const CORE: u32 = 0x30a2;
const SAMPLER_BINDING: u32 = 0x8919;

fn context(client: u32, share: Option<&Session>) -> Session {
    // SAFETY: parent Session owns its handle until after creation.
    unsafe {
        let api = &*table();
        let ctx = (api.create)(client, share.map_or(null_mut(), |s| s.0));
        assert!(!ctx.is_null() && (api.bind)(ctx));
        Session(ctx)
    }
}

macro_rules! entries {
    ($($field:ident: $ty:ty = $name:literal;)+) => {
        struct Gl { $($field: $ty,)+ }
        impl Gl {
            fn load() -> Self {
                // SAFETY: the core returns resident functions matching
                // these signatures for the corresponding GL names.
                unsafe {
                    Self {
                        $($field: {
                            let p = ((*table()).get_proc)($name.as_ptr());
                            assert!(!p.is_null(), "missing {:?}", $name);
                            std::mem::transmute::<*const c_void, $ty>(p)
                        },)+
                    }
                }
            }
        }
    };
}
type Generate = unsafe extern "C" fn(i32, *mut u32);
type Set = unsafe extern "C" fn(u32, u32, *const c_void);
type Get = unsafe extern "C" fn(u32, u32, *mut c_void);
entries! {
    error: extern "C" fn() -> u32 = c"glGetError";
    integer: unsafe extern "C" fn(u32, *mut i32) = c"glGetIntegerv";
    generate: Generate = c"glGenSamplers";
    delete: unsafe extern "C" fn(i32, *const u32) = c"glDeleteSamplers";
    is_sampler: extern "C" fn(u32) -> u8 = c"glIsSampler";
    bind: extern "C" fn(u32, u32) = c"glBindSampler";
    set_i: extern "C" fn(u32, u32, i32) = c"glSamplerParameteri";
    set_f: extern "C" fn(u32, u32, f32) = c"glSamplerParameterf";
    set_iv: Set = c"glSamplerParameteriv";
    set_fv: Set = c"glSamplerParameterfv";
    set_raw_i: Set = c"glSamplerParameterIiv";
    set_raw_u: Set = c"glSamplerParameterIuiv";
    get_i: Get = c"glGetSamplerParameteriv";
    get_f: Get = c"glGetSamplerParameterfv";
    get_raw_i: Get = c"glGetSamplerParameterIiv";
    get_raw_u: Get = c"glGetSamplerParameterIuiv";
    active: extern "C" fn(u32) = c"glActiveTexture";
    textures: Generate = c"glGenTextures";
    texture: extern "C" fn(u32, u32) = c"glBindTexture";
    tex_i: extern "C" fn(u32, u32, i32) = c"glTexParameteri";
    tex_f: extern "C" fn(u32, u32, f32) = c"glTexParameterf";
    tex_query: Get = c"glGetTexParameteriv";
    image: unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void) = c"glTexImage2D";
    generate_mipmap: extern "C" fn(u32) = c"glGenerateMipmap";
    location: unsafe extern "C" fn(u32, *const std::ffi::c_char) -> i32 = c"glGetUniformLocation";
    uniform: extern "C" fn(i32, i32) = c"glUniform1i";
}

impl Gl {
    #[track_caller]
    fn expect(&self, error: u32) {
        assert_eq!((self.error)(), error);
    }
    fn names<const N: usize>(&self) -> [u32; N] {
        let mut names = [0; N];
        // SAFETY: N writable names.
        unsafe { (self.generate)(N as i32, names.as_mut_ptr()) };
        self.expect(0);
        for (i, name) in names.iter().enumerate() {
            assert_ne!(*name, 0);
            assert!(!names[..i].contains(name));
        }
        names
    }
    fn remove(&self, names: &[u32]) {
        // SAFETY: the slice outlives the deletion call.
        unsafe { (self.delete)(names.len() as i32, names.as_ptr()) }
    }
    fn query(&self, key: u32) -> i32 {
        let mut value = -1;
        // SAFETY: all context selectors below have exactly one output.
        unsafe { (self.integer)(key, &mut value) };
        value
    }
    fn value(&self, get: Get, object: u32, key: u32) -> i32 {
        assert_ne!(key, BORDER_COLOR);
        let mut out = [31i32; 3];
        // SAFETY: one writable 32-bit value between two guards.
        unsafe { get(object, key, out.as_mut_ptr().add(1).cast()) };
        assert_eq!([out[0], out[2]], [31; 2]);
        out[1]
    }
    fn upload(&self) -> u32 {
        let mut name = 0;
        let pixels = [0x47u8; 16];
        // SAFETY: one name and two tight RGBA8 rows. No PBO is bound.
        unsafe {
            (self.textures)(1, &mut name);
            (self.texture)(TARGET, name);
            (self.image)(
                TARGET,
                0,
                RGBA8 as i32,
                2,
                2,
                0,
                RGBA,
                U8,
                pixels.as_ptr().cast(),
            );
        }
        (self.tex_i)(TARGET, MIN_FILTER, LINEAR);
        self.expect(0);
        name
    }
}

#[test]
fn names_bind_per_unit_and_deletion_unbinds_only_the_selected_objects() {
    let _session = Session::open();
    let gl = Gl::load();
    let [first, second] = gl.names();
    assert_eq!((gl.is_sampler)(0), 0);
    assert_eq!((gl.is_sampler)(first), 1);
    assert_eq!((gl.is_sampler)(second), 1);
    let count = u32::try_from(gl.query(0x8b4d)).unwrap();
    assert_eq!(count as usize, UNITS);
    (gl.active)(UNIT0 + 1);
    (gl.bind)(0, first);
    (gl.bind)(count - 1, first);
    (gl.bind)(1, second);
    assert_eq!(gl.query(0x84e0), (UNIT0 + 1) as i32);
    assert_eq!(gl.query(SAMPLER_BINDING), second as i32);
    gl.expect(0);
    (gl.bind)(count, second);
    gl.expect(INVALID_VALUE);
    (gl.bind)(1, u32::MAX);
    gl.expect(INVALID_OPERATION);
    assert_eq!(gl.query(SAMPLER_BINDING), second as i32);
    for unit in [0, count - 1] {
        (gl.active)(UNIT0 + unit);
        assert_eq!(gl.query(SAMPLER_BINDING), first as i32);
    }
    gl.remove(&[0, u32::MAX, first, first]);
    assert_eq!((gl.is_sampler)(first), 0);
    for unit in [0, count - 1] {
        (gl.active)(UNIT0 + unit);
        assert_eq!(gl.query(SAMPLER_BINDING), 0);
    }
    (gl.active)(UNIT0 + 1);
    assert_eq!(gl.query(SAMPLER_BINDING), second as i32);
    (gl.bind)(1, 0);
    assert_eq!(gl.query(SAMPLER_BINDING), 0);
    assert_eq!((gl.is_sampler)(second), 1);
    gl.expect(0);
    // SAFETY: zero and negative counts never consume a pointer.
    unsafe {
        (gl.generate)(0, null_mut());
        (gl.delete)(0, null());
        gl.expect(0);
        (gl.generate)(-1, null_mut());
        gl.expect(INVALID_VALUE);
        (gl.delete)(-1, null());
        gl.expect(INVALID_VALUE);
    }
}

#[test]
fn invalid_names_and_bias_have_profile_specific_errors() {
    for (client, bad_name) in [(ES, INVALID_OPERATION), (CORE, INVALID_VALUE)] {
        let _session = context(client, None);
        let gl = Gl::load();
        let [s] = gl.names();
        assert_eq!(gl.query(0x84fd), 16);
        gl.expect(0);
        (gl.set_f)(s, LOD_BIAS, -1.25);
        if client == CORE {
            gl.expect(0);
            assert_eq!(gl.value(gl.get_f, s, LOD_BIAS), (-1.25f32).to_bits() as i32);
            gl.expect(0);
        } else {
            gl.expect(INVALID_ENUM);
            assert_eq!(gl.value(gl.get_f, s, LOD_BIAS), 31);
            gl.expect(INVALID_ENUM);
        }
        (gl.tex_f)(TARGET, LOD_BIAS, 3.0);
        gl.expect(if client == CORE { 0 } else { INVALID_ENUM });
        gl.remove(&[s]);
        for name in [0, s] {
            (gl.set_i)(name, MIN_FILTER, NEAREST);
            gl.expect(bad_name);
            assert_eq!(gl.value(gl.get_i, name, MIN_FILTER), 31);
            gl.expect(bad_name);
        }
        (gl.bind)(0, s);
        gl.expect(INVALID_OPERATION);
    }
}

#[test]
fn legacy_context_rejects_sampler_commands_without_touching_outputs() {
    let _session = context(g31_abi::DESKTOP_COMPAT, None);
    let gl = Gl::load();
    let mut untouched = 77;
    // SAFETY: one live GLuint. Unsupported calls cannot publish a name.
    unsafe { (gl.generate)(1, &mut untouched) };
    gl.expect(INVALID_OPERATION);
    assert_eq!(untouched, 77);
    (gl.bind)(0, 0);
    gl.expect(INVALID_OPERATION);
    (gl.set_i)(1, MAG_FILTER, LINEAR);
    gl.expect(INVALID_OPERATION);
    assert_eq!(gl.value(gl.get_i, 1, MIN_FILTER), 31);
    gl.expect(INVALID_OPERATION);
    assert_eq!((gl.is_sampler)(1), 0);
    gl.expect(INVALID_OPERATION);
    gl.remove(&[1]);
    gl.expect(INVALID_OPERATION);
    assert_eq!(gl.query(SAMPLER_BINDING), -1);
    gl.expect(INVALID_ENUM);
}

#[test]
fn query_defaults_and_invalid_updates_are_transactional() {
    let _session = Session::open();
    let gl = Gl::load();
    let [s] = gl.names();
    for (p, default) in [
        (MIN_FILTER, 0x2702),
        (MAG_FILTER, LINEAR),
        (WRAP_S, REPEAT),
        (WRAP_T, REPEAT),
        (WRAP_R, REPEAT),
        (MIN_LOD, -1000),
        (MAX_LOD, 1000),
        (COMPARE_MODE, 0),
        (COMPARE_FUNC, 0x203),
    ] {
        assert_eq!(gl.value(gl.get_i, s, p), default);
    }
    gl.expect(0);
    for (p, bad) in [
        (MIN_FILTER, 0),
        (MAG_FILTER, 0x2700),
        (WRAP_R, LINEAR),
        (COMPARE_MODE, 1),
        (COMPARE_FUNC, -1),
        (MAX_LEVEL, 1),
        (BORDER_COLOR, 1),
    ] {
        (gl.set_i)(s, p, bad);
        gl.expect(INVALID_ENUM);
    }
    assert_eq!(gl.value(gl.get_i, s, MAG_FILTER), LINEAR);
    assert_eq!(gl.value(gl.get_i, s, MAX_LEVEL), 31);
    gl.expect(INVALID_ENUM);
    (gl.set_f)(s, MIN_LOD, -3.75);
    assert_eq!(gl.value(gl.get_i, s, MIN_LOD), -4);
    for (name, mode, first) in [
        (WRAP_T, MIRRORED_ONCE, REPEAT),
        (SRGB_DECODE, 0x8a4a, 0x8a49),
    ] {
        assert_eq!(gl.value(gl.get_i, s, name), first);
        (gl.set_i)(s, name, mode);
        assert_eq!(gl.value(gl.get_i, s, name), mode);
        (gl.set_i)(s, name, 0x8a4b);
        gl.expect(INVALID_ENUM);
    }
    gl.expect(0);
}

#[test]
fn limits_without_an_end_go_to_the_hardware_as_finite_ones() {
    let mut state = sampler::Sampling::default();
    for (min, max, expected) in [
        (f32::NEG_INFINITY, f32::INFINITY, [-1000., 1000.]),
        (f32::NAN, 2.5, [0., 2.5]),
        (3., 1., [1., 3.]),
    ] {
        state.set(Client::Es, MIN_LOD, Value::Float(min)).unwrap();
        state.set(Client::Es, MAX_LOD, Value::Float(max)).unwrap();
        let params = state.params().unwrap();
        assert_eq!([params.min_lod, params.max_lod], expected);
        params.validate().unwrap();
    }
}

#[test]
fn border_queries_copy_four_components_and_preserve_raw_integer_bits() {
    let _session = Session::open();
    let gl = Gl::load();
    let [s] = gl.names();
    let color = |get: Get| {
        let mut values = [0xa5a5_a5a5u32; 6];
        // SAFETY: four 32-bit outputs surrounded by canaries.
        unsafe { get(s, BORDER_COLOR, values.as_mut_ptr().add(1).cast()) };
        gl.expect(0);
        assert_eq!([values[0], values[5]], [0xa5a5_a5a5; 2]);
        [values[1], values[2], values[3], values[4]]
    };
    assert_eq!(color(gl.get_f), [0; 4]);
    // SAFETY: every color vector contains four live 32-bit elements.
    unsafe {
        let mut rgba = [0.25f32, 0.75, 0.5, 1.];
        let expected = rgba.map(f32::to_bits);
        (gl.set_fv)(s, BORDER_COLOR, rgba.as_ptr().cast());
        rgba.fill(f32::INFINITY);
        assert_eq!(color(gl.get_f), expected);
        // Depths are often compared with what is as far away as possible.
        (gl.set_fv)(s, BORDER_COLOR, rgba.as_ptr().cast());
        gl.expect(0);
        assert_eq!(color(gl.get_f), rgba.map(f32::to_bits));
        let normalized = [i32::MAX, 0, -i32::MAX, i32::MAX];
        (gl.set_iv)(s, BORDER_COLOR, normalized.as_ptr().cast());
        assert_eq!(color(gl.get_f), [1f32, 0., -1., 1.].map(f32::to_bits));
        let signed = [i32::MIN, -17, 33, i32::MAX];
        (gl.set_raw_i)(s, BORDER_COLOR, signed.as_ptr().cast());
        assert_eq!(color(gl.get_raw_i), signed.map(|x| x as u32));
        let raw = [u32::MAX, 0x8000_0001, 0x1234_5678, 9];
        (gl.set_raw_u)(s, BORDER_COLOR, raw.as_ptr().cast());
        assert_eq!(color(gl.get_raw_u), raw);
    }
}

#[test]
fn shared_border_is_expanded_for_each_logical_base_format() {
    let _ctx = Session::open();
    let gl = Gl::load();
    let [s] = gl.names();
    let color = [0.25f32, 0.5, 0.75, 0.125];
    (gl.bind)(0, s);
    (gl.set_i)(s, WRAP_S, BORDER);
    // SAFETY: all color vectors hold exactly four elements.
    unsafe { (gl.set_fv)(s, BORDER_COLOR, color.as_ptr().cast()) }
    for (internal, format, want) in [
        (ALPHA, ALPHA, [0., 0., 0., 0.125]),
        (LUMINANCE, LUMINANCE, [0.25, 0.25, 0.25, 1.]),
        (LUMINANCE_ALPHA, LUMINANCE_ALPHA, [0.25, 0.25, 0.25, 0.125]),
        (R8, RED, [0.25, 0., 0., 1.]),
        (RG8, RG, [0.25, 0.5, 0., 1.]),
        (RGB8, RGB, [0.25, 0.5, 0.75, 1.]),
        (SRGB8, RGB, [0.25, 0.5, 0.75, 1.]),
        (RGBA8, RGBA, color),
    ] {
        let mut queried = [0f32; 4];
        // SAFETY: a null upload defines storage without input pixels.
        unsafe {
            (gl.image)(TARGET, 0, internal as i32, 1, 1, 0, format, U8, null());
            (gl.get_f)(s, BORDER_COLOR, queried.as_mut_ptr().cast());
        }
        assert_eq!(checked_capture().params.border, Border::Float(want));
        assert_eq!(queried, color);
        gl.expect(0);
    }
}
#[test]
fn incomplete_mip_sampler_is_black_until_the_missing_levels_exist() {
    let _session = Session::open();
    let gl = Gl::load();
    gl.upload();
    let [s] = gl.names();
    let fallback = checked_capture();
    assert_eq!(rgba(&fallback), [0x47; 16]);
    (gl.bind)(0, s);
    let black = checked_capture();
    assert_eq!(black.level.size, [1; 2]);
    assert_eq!(rgba(&black), [0, 0, 0, 255]);
    assert!(black.chain.is_none());
    (gl.set_i)(s, MIN_FILTER, NEAREST);
    let point = checked_capture();
    assert_eq!(point.sampler.min, Filter::Nearest);
    assert!(Arc::ptr_eq(&point.level, &fallback.level));
    (gl.set_i)(s, MIN_FILTER, 0x2703);
    assert!(Arc::ptr_eq(&checked_capture().level, &black.level));
    (gl.generate_mipmap)(TARGET);
    let mip = checked_capture();
    assert_eq!(mip.sampler.mip, Some(Filter::Linear));
    assert_eq!(mip.chain.as_ref().unwrap().levels.len(), 2);
    assert!(Arc::ptr_eq(&mip.level, &fallback.level));
    gl.remove(&[s]);
    assert!(checked_capture().chain.is_none());
    assert_eq!(rgba(&black), [0, 0, 0, 255]);
    gl.expect(0);
}

#[test]
fn deleting_a_shared_name_keeps_other_context_bindings_until_last_unbind() {
    let owner = Session::open();
    let gl = Gl::load();
    let texture = gl.upload();
    let [s] = gl.names();
    (gl.bind)(0, s);
    (gl.set_i)(s, MIN_FILTER, NEAREST);
    let original = checked_capture();
    let weak = current(|c| Ok(c.textures.samplers[0].as_ref().map(Arc::downgrade))).unwrap();
    let peer = context(ES, Some(&owner));
    assert_eq!((gl.is_sampler)(s), 1);
    assert_eq!(gl.query(SAMPLER_BINDING), 0);
    (gl.texture)(TARGET, texture);
    (gl.bind)(0, s);
    (gl.bind)(3, s);
    (gl.set_i)(s, WRAP_S, MIRRORED);
    gl.expect(0);
    // SAFETY: both live test sessions are used on this thread.
    unsafe { assert!(((*table()).bind)(owner.0)) };
    assert_eq!(checked_capture().sampler.wrap[0], Wrap::Mirrored);
    gl.remove(&[s]);
    assert_eq!(gl.query(SAMPLER_BINDING), 0);
    assert_eq!(checked_capture().sampler.min, Filter::Linear);
    // SAFETY: peer still has an external owner.
    unsafe { assert!(((*table()).bind)(peer.0)) };
    assert_eq!((gl.is_sampler)(s), 0);
    assert_eq!(gl.query(SAMPLER_BINDING), s as i32);
    let retained = checked_capture();
    assert_eq!(retained.sampler.min, Filter::Nearest);
    assert_eq!(retained.sampler.wrap[0], Wrap::Mirrored);
    assert_eq!(original.sampler.wrap[0], Wrap::Repeat);
    (gl.bind)(0, 0);
    assert!(weak.upgrade().is_some());
    (gl.bind)(3, 0);
    assert!(weak.upgrade().is_none());
    assert_eq!(retained.sampler.min, Filter::Nearest);
    assert!(Arc::ptr_eq(&retained.level, &original.level));
    gl.expect(0);
}

#[test]
fn recorded_draws_choose_the_uniform_unit_and_keep_the_original_sampler() {
    use g31_compiler::graphics::Stage;
    let _session = Session::open();
    let gl = Gl::load();
    let program = current(|c| {
        let p;
        {
            let mut objects = lock(&c.objects);
            p = objects.new_program()?;
            for (stage, source) in [
                (
                    Stage::Vertex,
                    include_str!("../../../../../compiler/tests/shaders/sampled.vert"),
                ),
                (
                    Stage::Fragment,
                    include_str!("../../../../../compiler/tests/shaders/sampled.frag"),
                ),
            ] {
                let id = objects.new_shader(stage)?;
                let shader = objects.shader_mut(id)?;
                shader.source = source.into();
                shader.compile(c.client);
                assert!(shader.compiled(), "{}", shader.log);
                objects.attach(p, id, c.client)?;
                objects.delete_shader(id)?;
            }
        }
        c.link(p)?;
        c.use_program(p)?;
        Ok(p)
    });
    assert_ne!(program, 0);
    // SAFETY: the program is live and the uniform name is NUL-terminated.
    let location = unsafe { (gl.location)(program, c"source".as_ptr()) };
    assert!(location >= 0);
    let capture = |unit| {
        (gl.uniform)(location, unit);
        let packet = current(|c| Ok(Some(c.record()?))).unwrap();
        gl.expect(0);
        packet
    };
    let image = gl.upload();
    let [point, smooth] = gl.names();
    (gl.set_i)(point, MIN_FILTER, NEAREST);
    (gl.set_i)(point, MAG_FILTER, NEAREST);
    (gl.set_i)(point, WRAP_S, CLAMP);
    (gl.set_i)(smooth, MIN_FILTER, LINEAR);
    (gl.set_i)(smooth, WRAP_T, BORDER);
    (gl.set_f)(smooth, MIN_LOD, -0.25);
    (gl.set_f)(smooth, MAX_LOD, 2.75);
    let border = [0.25f32, 0.5, 0.75, 1.];
    // SAFETY: four floats are borrowed for the parameter update.
    unsafe { (gl.set_fv)(smooth, BORDER_COLOR, border.as_ptr().cast()) };
    (gl.bind)(0, point);
    (gl.active)(UNIT0 + 3);
    (gl.texture)(TARGET, image);
    (gl.bind)(3, smooth);
    (gl.tex_i)(TARGET, WRAP_S, MIRRORED);
    assert_eq!(gl.value(gl.tex_query, TARGET, WRAP_S), MIRRORED);
    assert_eq!(gl.value(gl.tex_query, TARGET, WRAP_T), REPEAT);
    gl.expect(0);
    // The active editing unit stays at three while the program switches.
    let a = capture(0);
    let b = capture(3);
    (gl.set_i)(point, MAG_FILTER, LINEAR);
    (gl.set_i)(smooth, WRAP_T, REPEAT);
    (gl.set_f)(smooth, MIN_LOD, 0.25);
    let c = capture(3);
    gl.remove(&[point, smooth]);
    let d = capture(0);
    let [a, b, c, d] = [&a, &b, &c, &d].map(|r| r.texture.as_ref().unwrap());
    for other in [b, c, d] {
        assert!(Arc::ptr_eq(&a.level, &other.level));
    }
    assert_eq!(
        (a.sampler.min, a.sampler.mag),
        (Filter::Nearest, Filter::Nearest)
    );
    assert_eq!(a.sampler.wrap, [Wrap::Clamp, Wrap::Repeat]);
    assert_eq!(b.sampler.min, Filter::Linear);
    assert_eq!(b.sampler.wrap, [Wrap::Repeat, Wrap::Border]);
    assert_eq!(b.params.border, Border::Float(border));
    assert_eq!((b.params.min_lod, b.params.max_lod), (-0.25, 2.75));
    assert_eq!(c.params.min_lod, 0.25);
    assert_eq!(c.sampler.wrap, [Wrap::Repeat; 2]);
    assert_eq!(d.sampler.wrap, [Wrap::Mirrored, Wrap::Repeat]);
    assert_eq!(d.params, SamplerParams::default());
}
#[test]
fn two_samplers_freeze_distinct_units_or_the_same_texture_at_each_draw() {
    use g31_compiler::graphics::Stage;
    let _scope = context(ES, None);
    let gl = Gl::load();
    let program = current(|c| {
        let p;
        {
            let mut objects = lock(&c.objects);
            p = objects.new_program()?;
            for (stage, source) in [
                (
                    Stage::Vertex,
                    include_str!("../../../../../compiler/tests/shaders/sampled.vert"),
                ),
                (
                    Stage::Fragment,
                    "#version 300 es\nprecision highp float;in vec2 uv;
                    uniform sampler2D a; uniform sampler2D b;uniform vec2 delta; out vec4 result;
                    void main(){result=texture(a,uv)+texture(b,uv+delta);}",
                ),
            ] {
                let id = objects.new_shader(stage)?;
                let shader = objects.shader_mut(id)?;
                shader.source = source.into();
                shader.compile(c.client);
                assert!(shader.compiled(), "{}", shader.log);
                objects.attach(p, id, c.client)?;
                objects.delete_shader(id)?;
            }
        }
        c.link(p)?;
        c.use_program(p)?;
        Ok(p)
    });
    assert_ne!(program, 0);
    // SAFETY: names are NUL-terminated and the program remains live.
    let [delta, a, b] =
        [c"delta", c"a", c"b"].map(|name| unsafe { (gl.location)(program, name.as_ptr()) });
    assert_eq!([delta, a, b], [0, 1, 2]);
    // SAFETY: the resident GL entry has the specified signature.
    let query: unsafe extern "C" fn(u32, i32, *mut i32) = unsafe {
        let f = ((*table()).get_proc)(c"glGetUniformiv".as_ptr());
        assert!(!f.is_null());
        std::mem::transmute(f)
    };
    let state = |location| {
        let mut words = [888, -2, 999];
        // SAFETY: the sampler writes one integer between sentinels.
        unsafe { query(program, location, &mut words[1]) };
        gl.expect(0);
        assert_eq!([words[0], words[2]], [888, 999]);
        words[1]
    };
    let record = || current(|c| Ok(Some(c.record()?))).unwrap();
    let first = gl.upload();
    let same = record();
    assert!(Arc::ptr_eq(
        &same.texture.as_ref().unwrap().level,
        &same.second_texture.as_ref().unwrap().level
    ));
    assert_eq!([state(a), state(b)], [0, 0]);
    (gl.active)(UNIT0 + 3);
    let second = gl.upload();
    assert_ne!(first, second);
    (gl.uniform)(b, 3);
    let distinct = record();
    let [left, right] = [
        &distinct.texture.as_ref().unwrap().level,
        &distinct.second_texture.as_ref().unwrap().level,
    ];
    assert!(!Arc::ptr_eq(left, right));
    assert_eq!([state(a), state(b)], [0, 3]);
    (gl.uniform)(a, 3);
    (gl.uniform)(b, 0);
    let reversed = record();
    assert!(Arc::ptr_eq(
        right,
        &reversed.texture.as_ref().unwrap().level
    ));
    assert!(Arc::ptr_eq(
        left,
        &reversed.second_texture.as_ref().unwrap().level
    ));
    (gl.texture)(TARGET, first);
    let redirected = record();
    assert!(Arc::ptr_eq(
        left,
        &redirected.texture.as_ref().unwrap().level
    ));
    assert!(!Arc::ptr_eq(
        right,
        &redirected.texture.as_ref().unwrap().level
    ));
    (gl.uniform)(b, UNITS as i32);
    assert!(!current(|c| c.record().map(|_| true)));
    gl.expect(INVALID_OPERATION);
    (gl.uniform)(b, 0);
    (gl.uniform)(b + 1, 3);
    gl.expect(INVALID_OPERATION);
    assert_eq!([state(a), state(b)], [3, 0]);
}
