//! PASS-03 exercises both front ends against the shaders and geometry in
//! the packaged EGL application. No render file is associated. Check the
//! recorded inputs, hardware raster words and failed submission boundary.
use super::*;
use crate::gl::table;
use g31_compiler::graphics::Stage;
use g31_linux::{BlendMode, Compare, RasterState};
use std::ffi::{CString, c_char};
use std::ptr::null_mut;

const APP: &str = include_str!("../../../../egl/tests/msaa.c");
const FBO: u32 = 0x8d40;
const RBO: u32 = 0x8d41;
const MS: usize = 0;
const OUT: usize = 3;
const TEXTURE: u32 = 0x0de1;
const RGBA8: u32 = 0x8058;
const SAMPLE_MASK: u32 = 0x8e51;
const SIDE: i32 = 16;

// Accept the two literal arrays and version choice used by link_program.
// Reject an unexpected C source form rather than testing stand-in shaders.
fn shaders(es: bool, sampled: bool) -> [[CString; 2]; 2] {
    let literal = |s: &str| {
        let decoded = s
            .trim()
            .strip_prefix('"')
            .unwrap()
            .strip_suffix('"')
            .unwrap()
            .replace(r"\n", "\n");
        assert!(!decoded.contains(['"', '\\']));
        decoded
    };
    let parts = APP.split_once("const char *parts[] = {").unwrap().1;
    let (versions, choice) = parts.trim().split_once(',').unwrap();
    assert!(choice.trim().starts_with("texture ? sampled[i] : solid[i]"));
    let (gles, core) = versions
        .strip_prefix("es ? ")
        .unwrap()
        .split_once(" : ")
        .unwrap();
    let version = literal(if es { gles } else { core });
    let key = if sampled {
        "const char *sampled[] = {"
    } else {
        "const char *solid[] = {"
    };
    let array = APP.split_once(key).unwrap().1.split_once("};").unwrap().0;
    let (vs, fs) = array.split_once("\",").unwrap();
    [format!("{vs}\""), fs.to_string()].map(|src| {
        let body: String = src.trim().lines().map(literal).collect();
        [
            CString::new(version.as_str()).unwrap(),
            CString::new(body).unwrap(),
        ]
    })
}
fn color(name: &str) -> [u8; 4] {
    let key = format!(" {name} = {{{{");
    APP.split_once(&key)
        .unwrap()
        .1
        .split_once("}}")
        .unwrap()
        .0
        .split(',')
        .map(|b| b.trim().parse::<u8>().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}
fn vertices() -> [f32; 24] {
    APP.split_once("const GLfloat vertices[][4] = {")
        .unwrap()
        .1
        .split_once("};")
        .unwrap()
        .0
        .split(['{', '}', ','])
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| v.parse().unwrap())
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

macro_rules! gl {
    ($name:literal, $ty:ty) => {{
        // SAFETY: each call site gives the C prototype for this exact name.
        unsafe {
            let addr = ((*table()).get_proc)($name.as_ptr());
            assert!(!addr.is_null(), "missing {:?}", $name);
            std::mem::transmute::<*const c_void, $ty>(addr)
        }
    }};
}

#[path = "application/feedback.rs"]
mod feedback;
#[path = "application/indirect.rs"]
mod indirect_draw;
#[path = "application/mrt.rs"]
mod mrt;
#[path = "application/uniforms.rs"]
mod uniforms;

fn api() -> &'static g31_abi::GlApi {
    // SAFETY: the resident dispatch table has static storage.
    unsafe { &*table() }
}
#[track_caller]
fn expect(code: u32) {
    assert_eq!(gl!(c"glGetError", extern "C" fn() -> u32)(), code)
}

fn link_program(stages: [[CString; 2]; 2]) -> u32 {
    link_with_bindings(stages, |_| {})
}
fn link_with_bindings(
    stages: impl IntoIterator<Item = [CString; 2]>,
    before_link: impl FnOnce(u32),
) -> u32 {
    link_typed([0x8b31, 0x8b30].into_iter().zip(stages), before_link)
}
fn link_typed(
    stages: impl IntoIterator<Item = (u32, [CString; 2])>,
    before_link: impl FnOnce(u32),
) -> u32 {
    let program = gl!(c"glCreateProgram", extern "C" fn() -> u32)();
    assert_ne!(program, 0);
    for (stage, strings) in stages {
        let id = gl!(c"glCreateShader", extern "C" fn(u32) -> u32)(stage);
        assert_ne!(id, 0);
        let pointers = strings.each_ref().map(|s| s.as_ptr());
        let source = gl!(
            c"glShaderSource",
            unsafe extern "C" fn(u32, i32, *const *const c_char, *const i32)
        );
        let query = gl!(c"glGetShaderiv", unsafe extern "C" fn(u32, u32, *mut i32));
        // SAFETY: two NUL-terminated strings stay live through the call.
        unsafe { source(id, 2, pointers.as_ptr(), null()) };
        gl!(c"glCompileShader", extern "C" fn(u32))(id);
        let mut ok = 0;
        // SAFETY: GL_COMPILE_STATUS writes one GLint.
        unsafe { query(id, 0x8b81, &mut ok) };
        assert_eq!(ok, 1, "compile {strings:?}");
        gl!(c"glAttachShader", extern "C" fn(u32, u32))(program, id);
        gl!(c"glDeleteShader", extern "C" fn(u32))(id);
    }
    before_link(program);
    gl!(c"glLinkProgram", extern "C" fn(u32))(program);
    let status = gl!(c"glGetProgramiv", unsafe extern "C" fn(u32, u32, *mut i32));
    let mut ok = 0;
    // SAFETY: GL_LINK_STATUS writes one GLint.
    unsafe { status(program, 0x8b82, &mut ok) };
    assert_eq!(ok, 1);
    expect(0);
    program
}
fn link(es: bool, sampled: bool) -> (u32, i32) {
    let program = link_program(shaders(es, sampled));
    let location = gl!(
        c"glGetUniformLocation",
        unsafe extern "C" fn(u32, *const c_char) -> i32
    );
    // SAFETY: both uniform names are terminated strings.
    let slot = unsafe { location(program, if sampled { c"source" } else { c"tint" }.as_ptr()) };
    assert!(slot >= 0);
    expect(0);
    (program, slot)
}

type Generate = unsafe extern "C" fn(i32, *mut u32);
fn names<const N: usize>(generate: Generate) -> [u32; N] {
    let mut ids = [0; N];
    // SAFETY: N writable GLuints.
    unsafe { generate(N as i32, ids.as_mut_ptr()) };
    assert!(ids.iter().all(|&id| id != 0));
    ids
}
type Bind = extern "C" fn(u32, u32);
type Rectangle = extern "C" fn(i32, i32, i32, i32);
fn geometry() {
    let [vao] = names(gl!(c"glGenVertexArrays", Generate));
    let [vbo] = names(gl!(c"glGenBuffers", Generate));
    gl!(c"glBindVertexArray", extern "C" fn(u32))(vao);
    gl!(c"glBindBuffer", Bind)(ARRAY, vbo);
    let data = gl!(
        c"glBufferData",
        unsafe extern "C" fn(u32, isize, *const c_void, u32)
    );
    let pointer = gl!(
        c"glVertexAttribPointer",
        unsafe extern "C" fn(u32, i32, u32, u8, i32, *const c_void)
    );
    let v = vertices();
    // SAFETY: upload the complete six-vertex array. Both pointers are VBO offsets.
    unsafe {
        data(ARRAY, size_of_val(&v) as isize, v.as_ptr().cast(), 0x88e4);
        pointer(0, 2, 0x1406, 0, 16, null());
        pointer(1, 2, 0x1406, 0, 16, 8usize as *const c_void);
    }
    let enable = gl!(c"glEnableVertexAttribArray", extern "C" fn(u32));
    enable(0);
    enable(1);
    gl!(c"glViewport", Rectangle)(0, 0, SIDE, SIDE);
    expect(0);
}

fn targets() -> ([u32; 4], [u32; 2]) {
    let fb = names(gl!(c"glGenFramebuffers", Generate));
    let [rgba, zs, out] = names(gl!(c"glGenRenderbuffers", Generate));
    let tex = names(gl!(c"glGenTextures", Generate));
    let bind = gl!(c"glBindFramebuffer", Bind);
    let rb = gl!(c"glBindRenderbuffer", Bind);
    let attach = gl!(
        c"glFramebufferRenderbuffer",
        extern "C" fn(u32, u32, u32, u32)
    );
    let status = gl!(c"glCheckFramebufferStatus", extern "C" fn(u32) -> u32);
    bind(FBO, fb[MS]);
    for (id, format, point) in [(rgba, RGBA8, 0x8ce0), (zs, 0x88f0, 0x821a)] {
        rb(RBO, id);
        gl!(
            c"glRenderbufferStorageMultisample",
            extern "C" fn(u32, i32, u32, i32, i32)
        )(RBO, 4, format, SIDE, SIDE);
        attach(FBO, point, RBO, id);
    }
    assert_eq!(status(FBO), 0x8cd5);
    assert_eq!(current(|c| c.frames.samples()), 4);
    let pixels = [color("guard"); 256];
    let image = gl!(
        c"glTexImage2D",
        unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void)
    );
    for (index, name) in tex.into_iter().enumerate() {
        bind(FBO, fb[index + 1]);
        gl!(c"glBindTexture", Bind)(TEXTURE, name);
        // SAFETY: pixels contains all 16 rows with tightly packed RGBA bytes.
        unsafe {
            image(
                TEXTURE,
                0,
                RGBA8 as i32,
                SIDE,
                SIDE,
                0,
                0x1908,
                0x1401,
                pixels.as_ptr().cast(),
            )
        };
        let parameter = gl!(c"glTexParameteri", extern "C" fn(u32, u32, i32));
        for (p, v) in [
            (0x2801, 0x2600),
            (0x2800, 0x2600),
            (0x2802, 0x812f),
            (0x2803, 0x812f),
        ] {
            parameter(TEXTURE, p, v);
        }
        gl!(
            c"glFramebufferTexture2D",
            extern "C" fn(u32, u32, u32, u32, i32)
        )(FBO, 0x8ce0, TEXTURE, name, 0);
        assert_eq!(status(FBO), 0x8cd5);
    }
    gl!(c"glBindTexture", Bind)(TEXTURE, 0);
    bind(FBO, fb[OUT]);
    rb(RBO, out);
    gl!(c"glRenderbufferStorage", extern "C" fn(u32, u32, i32, i32))(RBO, RGBA8, SIDE, SIDE);
    attach(FBO, 0x8ce0, RBO, out);
    assert_eq!(status(FBO), 0x8cd5);
    expect(0);
    (fb, tex)
}

struct Scene {
    token: Handle,
    sampled: u32,
    tint: i32,
    fb: [u32; 4],
    tex: [u32; 2],
}
impl Scene {
    fn open(es: bool) -> Self {
        // SAFETY: unshared device-less context retained until Drop.
        let token = unsafe {
            let ctx = (api().create)(if es { 0x30a0 } else { 0x30a2 }, null_mut());
            assert!(!ctx.is_null() && (api().bind)(ctx));
            ctx
        };
        let (solid, tint) = link(es, false);
        let (sampled, unit) = link(es, true);
        let select = gl!(c"glUseProgram", extern "C" fn(u32));
        select(sampled);
        gl!(c"glUniform1i", extern "C" fn(i32, i32))(unit, 0);
        select(solid);
        geometry();
        let (fb, tex) = targets();
        Self {
            token,
            sampled,
            tint,
            fb,
            tex,
        }
    }
    fn paint(&self, name: &str, count: i32) {
        let [r, g, b, a] = color(name).map(|x| f32::from(x) / 255.);
        gl!(c"glUniform4f", extern "C" fn(i32, f32, f32, f32, f32))(self.tint, r, g, b, a);
        draw(count);
    }
}
impl Drop for Scene {
    fn drop(&mut self) {
        // SAFETY: release only our own context after unbinding TLS.
        unsafe {
            (api().unbind)(self.token);
            (api().destroy)(self.token)
        }
    }
}
fn draw(count: i32) {
    let arrays = gl!(c"glDrawArrays", unsafe extern "C" fn(u32, i32, i32));
    // SAFETY: our VAO contains six interleaved VBO entries.
    unsafe { arrays(TRIANGLES, 0, count) };
    expect(0);
}
type Cap = extern "C" fn(u32);
const VIEW: [i32; 4] = [0, 0, SIDE, SIDE];
fn patch(scene: &Scene, first: bool) {
    let viewport = gl!(c"glViewport", Rectangle);
    viewport(3, 3, 2, 2);
    gl!(c"glEnable", Cap)(SAMPLE_MASK);
    let mask = gl!(c"glSampleMaski", Bind);
    mask(0, 5);
    if first {
        scene.paint("poison", 6);
    }
    scene.paint(if first { "masked" } else { "stripe" }, 6);
    mask(0, u32::MAX);
    gl!(c"glDisable", Cap)(SAMPLE_MASK);
    viewport(0, 0, SIDE, SIDE);
    expect(0);
}

fn clear(es: bool, name: &str, depth: f32, stencil: i32) {
    if es {
        gl!(c"glClearDepthf", extern "C" fn(f32))(depth);
    } else {
        gl!(c"glClearDepth", extern "C" fn(f64))(depth.into());
    }
    gl!(c"glClearStencil", extern "C" fn(i32))(stencil);
    // EGL owns glClearColor and forwards glClear to exactly this ABI slot.
    assert_eq!(
        (api().clear_mask)(0x4500, u32::from_le_bytes(color(name))),
        0
    );
    expect(0);
}

// Use the linked programs and sealed packets, before any DRM allocation.
// The RSD patcher reads the v7 pattern in the tiler context. Provide only
// this field, and check the newly written coverage and viewport words.
fn recorded(colors: &[&str], samples: u32) -> Vec<RasterState> {
    assert!((api().pending)());
    let result = current(|c| {
        assert!(c.frames.device.is_none());
        assert_eq!(c.frames.samples()?, samples);
        let ds = c.frames.aspects() == (true, true);
        assert_eq!(ds, samples == 4);
        assert_eq!(colors.len(), c.inputs.pending.len());
        let mut out = Vec::new();
        for (p, name) in c.inputs.pending.iter().zip(colors) {
            let sampled = name.is_empty();
            let program = &p.state.program;
            assert_eq!(program.attribute(), "position");
            assert_eq!(program.sampler(), sampled.then_some("source"));
            assert_eq!(p.state.texture.is_some(), sampled);
            assert_eq!(program.uv_attribute(), sampled.then_some("coords"));
            assert_eq!(p.state.locations[0], 0);
            if sampled {
                assert_eq!(p.state.locations[1], 1);
            } else {
                assert_eq!(p.state.values, color(name).map(|v| f32::from(v) / 255.));
            }
            for stage in [Stage::Vertex, Stage::Fragment] {
                let pushed = program
                    .push(stage, [SIDE as u32; 2], &p.state.values)
                    .unwrap();
                assert_eq!(pushed.len() % 2, 0);
                if matches!(stage, Stage::Fragment) && !sampled {
                    for value in &p.state.values {
                        assert!(pushed.contains(&value.to_bits()));
                    }
                }
            }
            let mut state = p.raster.resolve(SIDE as u32, false, ds)?;
            p.raster.samples.apply(&mut state, samples);
            let source = vertices();
            assert_eq!(p.vertices.len(), if *name == "diagonal" { 1 } else { 2 });
            for (i, points) in p.vertices.iter().enumerate() {
                let lane = |j: usize| {
                    std::array::from_fn(|k| {
                        let at = 12 * i + 4 * k + j;
                        [source[at], source[at + 1]]
                    })
                };
                assert_eq!(*points, lane(0));
                let state = p.triangle_state(i, state);
                assert_eq!(state.uv, sampled.then(|| lane(2)));
                let mut job = [0u8; _];
                if samples == 4 {
                    job[1096..1100]
                        .copy_from_slice(&(g31_linux::Samples::Four.pattern() << 13).to_le_bytes());
                }
                state.apply(&mut job, [SIDE as u32; 2], ds).unwrap();
                let word = |at: usize| u32::from_le_bytes(job[at..at + 4].try_into().unwrap());
                let expected = if samples == 4 && state.multisample {
                    0x10000 | u32::from(state.sample_mask)
                } else {
                    0xffff
                };
                assert_eq!(word(544) & 0x7ffff, expected);
                assert_eq!(word(548) & (1 << 17) != 0, state.alpha_to_coverage);
                let [x, y, w, h] = state.viewport.unwrap();
                assert_eq!(word(728), (x | y << 16) as u32);
                assert_eq!(word(732), ((x + w - 1) | ((y + h - 1) << 16)) as u32);
                if ds {
                    assert_eq!((word(548) & (1 << 16)) != 0, state.stencil.is_some());
                    assert_eq!(
                        (word(544) & (1 << 27)) != 0,
                        state.depth.is_some_and(|z| z.write)
                    );
                }
                if let Some(uv) = state.uv {
                    for (k, [x, y]) in uv.into_iter().enumerate() {
                        assert_eq!(word(968 + 16 * k), x.to_bits());
                        assert_eq!(word(972 + 16 * k), y.to_bits());
                    }
                }
                out.push(state);
            }
        }
        Ok(out)
    });
    expect(0);
    assert!(!result.is_empty());
    result
}

#[test]
fn diagonal_and_overlapping_masks_keep_the_scissored_zs_clear() {
    for es in [false, true] {
        let scene = Scene::open(es);
        let bind = gl!(c"glBindFramebuffer", Bind);
        bind(FBO, scene.fb[MS]);
        clear(es, "background", 1., 0);
        gl!(c"glEnable", Cap)(0x0c11);
        gl!(c"glScissor", Rectangle)(2, 2, 10, 11);
        clear(es, "local", 0.25, 3);
        gl!(c"glDisable", Cap)(0x0c11);
        scene.paint("diagonal", 3);
        patch(&scene, true);
        current(|c| {
            let i = &c.inputs;
            assert_eq!(i.clear.map(u32::to_le_bytes), Some(color("background")));
            assert!(i.load_dirty && i.reset_zs);
            assert_eq!((i.depth, i.stencil), (1., 0));
            let &[(at, ref state, mask, rgba)] = i.clears.as_slice() else {
                panic!("expected one partial clear")
            };
            assert_eq!(at, 0);
            let rect = state.rect_clear(16, false, true, mask, rgba)?;
            assert_eq!(rect.scissor, Some([2, 2, 10, 11]));
            assert_eq!(rect.color, color("local"));
            assert_eq!(rect.color_mask, 15);
            assert_eq!(rect.depth, Some(0.25));
            assert_eq!(rect.stencil, Some((3, 255)));
            Ok(())
        });
        expect(0);
        let names = ["diagonal", "poison", "masked"];
        let before = recorded(&names, 4);
        assert_eq!(before[0].viewport, Some(VIEW));
        assert_eq!(before[0].sample_mask, 15);
        for state in &before[1..] {
            assert_eq!(state.viewport, Some([3, 3, 2, 2]));
            assert_eq!(state.sample_mask, 5);
            assert!(state.depth.is_none() && state.stencil.is_none());
        }
        // Switching targets would have flushed this batch on a real device.
        bind(0x8ca9, scene.fb[1]);
        expect(INVALID_OPERATION);
        assert_eq!(before, recorded(&names, 4));
    }
}

#[test]
fn second_pass_tests_depth_and_stencil_then_changes_sample_coverage() {
    for es in [false, true] {
        let scene = Scene::open(es);
        gl!(c"glBindFramebuffer", Bind)(FBO, scene.fb[MS]);
        let enable = gl!(c"glEnable", Cap);
        let disable = gl!(c"glDisable", Cap);
        enable(0x0b71);
        gl!(c"glDepthFunc", Cap)(0x201);
        enable(0x0b90);
        let stencil = gl!(c"glStencilFunc", extern "C" fn(u32, i32, u32));
        stencil(0x202, 0, 0xff);
        scene.paint("outside", 6);
        stencil(0x202, 3, 0xff);
        scene.paint("poison", 6);
        disable(0x0b71);
        let viewport = gl!(c"glViewport", Rectangle);
        viewport(0, 6, SIDE, 2);
        scene.paint("stripe", 6);
        viewport(0, 0, SIDE, SIDE);
        disable(0x0b90);
        patch(&scene, false);
        // Extend the sample with alpha-to-coverage and a coverage mask
        // intersection. Later state changes must not change earlier draws.
        enable(0x809e);
        enable(0x80a0);
        enable(SAMPLE_MASK);
        gl!(c"glSampleMaski", Bind)(0, 5);
        gl!(c"glSampleCoverage", extern "C" fn(f32, u8))(0.5, 0);
        scene.paint("masked", 6);
        for cap in [0x809e, 0x80a0, SAMPLE_MASK] {
            disable(cap);
        }
        let draws = recorded(&["outside", "poison", "stripe", "stripe", "masked"], 4);
        for (i, state) in draws.iter().enumerate() {
            assert_eq!(
                state.depth.map(|d| d.compare),
                (i < 4).then_some(Compare::Less)
            );
            if i < 6 {
                let test = state.stencil.unwrap();
                assert_eq!(test.compare, Compare::Equal);
                assert_eq!(test.reference, if i < 2 { 0 } else { 3 });
                assert_eq!(test.compare_mask, 255);
            } else {
                assert!(state.stencil.is_none());
            }
            assert_eq!(state.alpha_to_coverage, i >= 8);
        }
        assert_eq!(draws[4].viewport, Some([0, 6, 16, 2]));
        assert_eq!(draws[6].sample_mask, 5);
        assert_eq!(draws[8].sample_mask, 1);
    }
}

#[test]
fn sampled_quad_and_rejected_resolve_retain_the_pending_draws() {
    for es in [false, true] {
        let scene = Scene::open(es);
        // Bind separate complete READ and DRAW before any queued work.
        gl!(c"glBindFramebuffer", Bind)(0x8ca8, scene.fb[MS]);
        assert_eq!(
            (api().clear_mask)(0x4000, u32::from_le_bytes(color("canvas"))),
            0
        );
        gl!(c"glUseProgram", Cap)(scene.sampled);
        gl!(c"glEnable", Cap)(0x0be2);
        gl!(c"glBlendFuncSeparate", extern "C" fn(u32, u32, u32, u32))(0x302, 0x303, 1, 0x303);
        for name in scene.tex {
            gl!(c"glBindTexture", Bind)(TEXTURE, name);
            draw(6);
        }
        gl!(c"glDisable", Cap)(0x0be2);
        gl!(c"glBindTexture", Bind)(TEXTURE, 0);
        let before = recorded(&["", ""], 0);
        assert!(before.iter().all(|s| s.blend == BlendMode::SrcOver));
        let blit = gl!(
            c"glBlitFramebuffer",
            extern "C" fn(i32, i32, i32, i32, i32, i32, i32, i32, u32, u32)
        );
        blit(0, 0, SIDE, SIDE, 0, 0, SIDE, SIDE, 0x4000, 0x2600);
        expect(INVALID_OPERATION);
        assert_eq!(recorded(&["", ""], 0), before);
    }
}
