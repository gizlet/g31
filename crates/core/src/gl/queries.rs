//! What the glGet functions return for fixed-function state and for limits.
//! Other state is answered by the module that owns it.
use super::{
    dispatch::{current, within},
    objects::{Binding, Client, INVALID_OPERATION, INVALID_VALUE, Result, blocks},
};
use g31_compiler::graphics::{COUNTER_BUFFERS, COUNTER_BYTES, MAX_COUNTERS};
use std::{ffi::c_void, ptr::null};

const INVALID_ENUM: u32 = 0x500;
const DONT_CARE: u32 = 0x1100;
const FASTEST: u32 = 0x1101;
const NICEST: u32 = 0x1102;
const MAX_SIZE: u32 = 16384;

/// Components of a uniform in the default block, of each stage.
const UNIFORM_COMPONENTS: u32 = 4096;
const BLOCK_COMPONENTS: u32 = 4096;
/// Four-component vectors that the stages can exchange.
const VARYING_VECTORS: u32 = g31_compiler::graphics::MAX_VARYINGS as u32;
const TEXTURE_UNITS: u32 = g31_compiler::graphics::MAX_SAMPLERS as u32;

/// The components of a state variable.
pub(super) struct Answer {
    values: [f64; 8],
    count: usize,
    /// Colors and depths. As integers they fill the range of 32 bits.
    normalized: bool,
}

impl Answer {
    pub(super) fn numbers<T: Into<f64>, const N: usize>(numbers: [T; N]) -> Self {
        let mut values = [0.; 8];
        for (dst, src) in values.iter_mut().zip(numbers) {
            *dst = src.into();
        }
        Self {
            values,
            count: N,
            normalized: false,
        }
    }

    pub(super) fn normalized<const N: usize>(values: [f32; N]) -> Self {
        Self {
            normalized: true,
            ..Self::numbers(values)
        }
    }

    pub(super) fn floats(&self) -> impl Iterator<Item = f64> {
        self.values.into_iter().take(self.count)
    }

    /// The numbers are rounded, and may need more than 32 bits.
    pub(super) fn integers(&self) -> impl Iterator<Item = i64> {
        let scale = if self.normalized {
            f64::from(i32::MAX)
        } else {
            1.
        };
        self.floats().map(move |v| (v * scale).round() as i64)
    }
}

/// How the implementation should decide where a program does not care, and what the
/// program knows about its draws. None of it changes anything here.
#[derive(Clone, Copy)]
pub(super) struct Hints {
    modes: [u32; 5],
    /// The corners of a box around all vertices of a draw.
    bounds: [f32; 8],
    threads: u32,
}

impl Default for Hints {
    fn default() -> Self {
        Self {
            modes: [DONT_CARE; 5],
            bounds: [-1., -1., -1., 1., 1., 1., 1., 1.],
            threads: u32::MAX,
        }
    }
}

impl Hints {
    fn slot(client: Client, target: u32) -> Result<usize> {
        Ok(match target {
            0x8192 => 0,
            0x8b8b => 1,
            0x0c52 if client == Client::Desktop => 2,
            0x0c53 if client == Client::Desktop => 3,
            0x84ef if client == Client::Desktop => 4,
            _ => return Err(INVALID_ENUM),
        })
    }
}

/// Returns None for names that another module knows, or no one.
pub(super) fn answer(c: &Binding, name: u32) -> Result<Option<Answer>> {
    let answer = c.raster.answer(name).or_else(|| limit(c, name));
    let answer = match answer {
        Some(answer) => Some(answer),
        None => match name {
            0x0c22 => Some(Answer::normalized(c.clear_color)),
            0x80aa => Some(Answer::numbers([c.raster.samples.value])),
            0x91b0 => Some(Answer::numbers([c.hints.threads])),
            0x821e => Some(Answer::numbers([c.flags])),
            // What is kept of a lost context, and how a program hears of it.
            0x8256 => Some(Answer::numbers([if c.reports_resets {
                0x8252u32
            } else {
                0x8261
            }])),
            0x90f3 => Some(Answer::numbers([c.flags >> 2 & 1])),
            0x92be if c.client == Client::Es => Some(Answer::numbers(c.hints.bounds)),
            0x0d52..=0x0d57 => Some(Answer::numbers([c.frames.bits(name - 0x0d52)?])),
            _ => c
                .debug
                .integer(name)
                .map(|n| Answer::numbers([n]))
                .or_else(|| {
                    let slot = Hints::slot(c.client, name).ok()?;
                    Some(Answer::numbers([c.hints.modes[slot]]))
                }),
        },
    };
    if answer.is_some() && c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    Ok(answer)
}

fn limit(c: &Binding, name: u32) -> Option<Answer> {
    let one = |v: u32| Some(Answer::numbers([v]));
    let desktop = c.client == Client::Desktop;
    match name {
        // Dimensions of a viewport, and bits below a pixel in its coordinates.
        0x0d3a => Some(Answer::numbers([MAX_SIZE; 2])),
        0x0d50 => one(4),
        0x80e8 | 0x80e9 => one(u16::MAX.into()),
        0x851c => one(MAX_SIZE),
        0x88ff => one(super::texture::MAX_LAYERS as u32),
        0x8872 | 0x8b4c => one(TEXTURE_UNITS),
        0x8904 | 0x8e5e => Some(Answer::numbers([-8])),
        0x8905 | 0x8e5f => one(7),
        0x8b49 | 0x8b4a | 0x8263 => one(UNIFORM_COMPONENTS),
        0x8dfb | 0x8dfd => one(UNIFORM_COMPONENTS / 4),
        0x8a31 | 0x8a33 | 0x8266 => {
            one(UNIFORM_COMPONENTS + blocks::PER_STAGE as u32 * BLOCK_COMPONENTS)
        }
        0x8b4b | 0x9122 | 0x9125 => one(4 * VARYING_VECTORS),
        0x8dfc => one(VARYING_VECTORS),
        0x8d6b => one(u32::MAX),
        // Programs and shaders have no binary formats.
        0x87fe | 0x8df9 => one(0),
        0x87ff | 0x8df8 => Some(Answer::numbers([0; 0])),
        0x8dfa => one(1),
        // None of the old targets, and no arrays of images with samples.
        0x9105 | 0x8068 | 0x84f6 | 0x8c1c => one(0),
        0x910e..=0x9110 => one(4),
        // Nanoseconds, which the wait does not count.
        0x9111 => Some(Answer::numbers([i32::MAX])),
        // What is left of a context that is no longer current still gets done.
        0x82fb => one(0x82fc),
        0x9315 | 0x9316 => one(MAX_SIZE),
        0x9318 => one(4),
        _ if desktop => match name {
            0x0c32 => one(1),
            // Stereo, byte orders, one-dimensional and rectangular textures,
            // flags of the context, quads and the clamping of colors.
            0x0c33 | 0x0cf0 | 0x0cf1 | 0x0d00 | 0x0d01 | 0x806b | 0x806c | 0x8e4c => one(0),
            0x0d32 => one(8),
            0x84f8 => one(MAX_SIZE),
            0x891c => one(0x891d),
            0x9126 => one(if c.compatibility { 2 } else { 1 }),
            _ => None,
        },
        // Only compute shaders have atomic counters: buffers and counters of a
        // vertex and of a fragment shader, those of a program, and binding points.
        0x92cc | 0x92d0 | 0x92d2 | 0x92d6 => one(0),
        0x92d1 | 0x92dc => one(COUNTER_BUFFERS as u32),
        0x92d7 => one(MAX_COUNTERS),
        0x92d8 => one(COUNTER_BYTES),
        0x826e => one(1024),
        0x82d9 => one(2047),
        0x82da => one(super::MAX_ATTRIBS as u32),
        0x82e5 => one(2048),
        _ => None,
    }
}

extern "C" fn clear_color(r: f32, g: f32, b: f32, a: f32) {
    within(|c| {
        c.clear_color = [r, g, b, a];
        Ok(())
    })
}

extern "C" fn hint(target: u32, mode: u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let slot = Hints::slot(c.client, target)?;
        if !matches!(mode, DONT_CARE | FASTEST | NICEST) {
            return Err(INVALID_ENUM);
        }
        c.hints.modes[slot] = mode;
        Ok(())
    })
}

#[rustfmt::skip]
extern "C" fn bounds(x0: f32, y0: f32, z0: f32, w0: f32, x1: f32, y1: f32, z1: f32, w1: f32) {
    current(|c| {
        if c.client != Client::Es {
            return Err(INVALID_OPERATION);
        }
        c.hints.bounds = [x0, y0, z0, w0, x1, y1, z1, w1];
        Ok(())
    })
}

extern "C" fn compiler_threads(count: u32) {
    current(|c| {
        c.hints.threads = count;
        Ok(())
    })
}

/// All precisions are 32 bits wide.
unsafe extern "C" fn precision(stage: u32, kind: u32, range: *mut i32, bits: *mut i32) {
    current(|_| {
        if !matches!(stage, 0x8b30 | 0x8b31) {
            return Err(INVALID_ENUM);
        }
        let (limits, precision) = match kind {
            0x8df0..=0x8df2 => ([127, 127], 23),
            0x8df3..=0x8df5 => ([31, 30], 0),
            _ => return Err(INVALID_ENUM),
        };
        // SAFETY: the application gives room for two integers and for one.
        unsafe {
            if !range.is_null() {
                range.cast::<[i32; 2]>().write_unaligned(limits);
            }
            if !bits.is_null() {
                bits.write_unaligned(precision);
            }
        }
        Ok(())
    })
}

extern "C" fn release_compiler() {
    current(|_| Ok(()))
}

unsafe extern "C" fn shader_binary(
    count: i32,
    _: *const u32,
    _: u32,
    _: *const c_void,
    length: i32,
) {
    current(|_| {
        if count < 0 || length < 0 {
            return Err(INVALID_VALUE);
        }
        Err::<(), _>(INVALID_ENUM)
    })
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glClearColor" => clear_color as _,
        b"glHint" => hint as _,
        b"glMaxShaderCompilerThreads" => compiler_threads as _,
        b"glPrimitiveBoundingBox" => bounds as _,
        b"glGetShaderPrecisionFormat" => precision as _,
        b"glReleaseShaderCompiler" => release_compiler as _,
        b"glShaderBinary" => shader_binary as _,
        _ => null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gl::dispatch::table;
    use std::ffi::CStr;

    fn api() -> &'static g31_abi::GlApi {
        // SAFETY: the core's table is a static.
        unsafe { &*table() }
    }
    fn proc(name: &CStr) -> *const c_void {
        // SAFETY: the name is NUL-terminated.
        let f = unsafe { (api().get_proc)(name.as_ptr()) };
        assert!(!f.is_null(), "{name:?}");
        f
    }
    /// The type is that of the GL function.
    macro_rules! gl {
        ($name:literal, $ty:ty) => {
            // SAFETY: each use names the type of the function.
            unsafe { std::mem::transmute::<*const c_void, $ty>(proc($name)) }
        };
    }
    type Get<T> = unsafe extern "C" fn(u32, *mut T);
    const UNSET: i32 = 0x5a5a_5a5a;

    fn error() -> u32 {
        gl!(c"glGetError", extern "C" fn() -> u32)()
    }
    fn integers(name: u32) -> Vec<i32> {
        let mut out = [UNSET; 64];
        let get = gl!(c"glGetIntegerv", Get<i32>);
        // SAFETY: no state variable here has more components.
        unsafe { get(name, out.as_mut_ptr()) };
        assert_eq!(error(), 0, "{name:#x}");
        out.into_iter().take_while(|&v| v != UNSET).collect()
    }
    fn floats(name: u32) -> Vec<f32> {
        let mut out = [f32::NAN; 64];
        let get = gl!(c"glGetFloatv", Get<f32>);
        // SAFETY: no state variable here has more components.
        unsafe { get(name, out.as_mut_ptr()) };
        assert_eq!(error(), 0, "{name:#x}");
        out.into_iter().take_while(|v| !v.is_nan()).collect()
    }
    fn booleans(name: u32) -> Vec<u8> {
        let mut out = [9; 64];
        let get = gl!(c"glGetBooleanv", Get<u8>);
        // SAFETY: no state variable here has more components.
        unsafe { get(name, out.as_mut_ptr()) };
        assert_eq!(error(), 0, "{name:#x}");
        out.into_iter().take_while(|&v| v != 9).collect()
    }
    fn longs(name: u32) -> Vec<i64> {
        let mut out = [i64::MIN; 64];
        let get = gl!(c"glGetInteger64v", Get<i64>);
        // SAFETY: no state variable here has more components.
        unsafe { get(name, out.as_mut_ptr()) };
        assert_eq!(error(), 0, "{name:#x}");
        out.into_iter().take_while(|&v| v != i64::MIN).collect()
    }

    fn with_context(client: u32, test: impl FnOnce()) {
        // SAFETY: this thread owns the context from here to its end.
        unsafe {
            let context = (api().create)(client, std::ptr::null_mut());
            assert!((api().bind)(context));
            (api().configure)(40, 30, true);
            test();
            assert!((api().unbind)(context));
            (api().destroy)(context);
        }
    }

    #[test]
    fn state_reads_back_the_way_it_was_set() {
        with_context(0x30a0, || {
            type Two = extern "C" fn(u32, u32);
            type Rect = extern "C" fn(i32, i32, i32, i32);
            type Floats = extern "C" fn(f32, f32, f32, f32);
            type Func = extern "C" fn(u32, u32, i32, u32);
            assert_eq!(integers(0x0ba2), [0, 0, 40, 30]);
            assert_eq!(integers(0x0c10), [0, 0, 40, 30]);
            assert_eq!(floats(0x0b70), [0., 1.]);
            assert_eq!(integers(0x0b74), [0x201]);
            assert_eq!(booleans(0x0b72), [1]);
            gl!(c"glViewport", Rect)(1, -2, 30, 40);
            gl!(c"glScissor", Rect)(5, 6, 7, 8);
            assert_eq!(integers(0x0ba2), [1, -2, 30, 40]);
            assert_eq!(floats(0x0c10), [5., 6., 7., 8.]);
            assert_eq!(longs(0x0c10), [5, 6, 7, 8]);

            // Colors and depths fill the range of an integer.
            gl!(c"glClearColor", Floats)(0.5, 0., 1., 2.5);
            assert_eq!(floats(0x0c22), [0.5, 0., 1., 2.5]);
            assert_eq!(booleans(0x0c22), [1, 0, 1, 1]);
            assert_eq!(integers(0x0c22), [1 << 30, 0, i32::MAX, i32::MAX]);
            gl!(c"glClearDepthf", extern "C" fn(f32))(0.25);
            assert_eq!(floats(0x0b73), [0.25]);
            assert_eq!(longs(0x0b73), [1 << 29]);
            gl!(c"glDepthRangef", extern "C" fn(f32, f32))(0.75, 0.25);
            assert_eq!(floats(0x0b70), [0.75, 0.25]);

            let enable = gl!(c"glEnable", extern "C" fn(u32));
            let disable = gl!(c"glDisable", extern "C" fn(u32));
            for (cap, set) in [(0x0b71, true), (0x0b90, false), (0x0c11, true)] {
                (if set { enable } else { disable })(cap);
                assert_eq!(booleans(cap), [set.into()]);
            }
            gl!(c"glDepthFunc", extern "C" fn(u32))(0x206);
            gl!(c"glStencilFuncSeparate", Func)(0x404, 0x202, 3, 0x0f);
            gl!(c"glStencilFuncSeparate", Func)(0x405, 0x205, 4, 0xf0);
            gl!(c"glStencilOpSeparate", extern "C" fn(u32, u32, u32, u32))(
                0x405, 0, 0x1e01, 0x8508,
            );
            gl!(c"glStencilMaskSeparate", Two)(0x404, 0x3c);
            gl!(c"glClearStencil", extern "C" fn(i32))(77);
            let state: Vec<_> = [
                0x0b74, 0x0b91, 0x0b92, 0x0b93, 0x0b94, 0x0b97, 0x0b98, 0x8800, 0x8801, 0x8802,
                0x8803, 0x8ca3, 0x8ca4, 0x8ca5,
            ]
            .into_iter()
            .flat_map(integers)
            .collect();
            assert_eq!(
                state,
                [
                    0x206, 77, 0x202, 0x0f, 0x1e00, 3, 0x3c, 0x205, 0, 0x1e01, 0x8508, 4, 0xf0,
                    0xff
                ]
            );

            let hint = gl!(c"glHint", Two);
            hint(0x8192, FASTEST);
            assert_eq!(integers(0x8192), [FASTEST as i32]);
            hint(0x8192, 1);
            assert_eq!(error(), INVALID_ENUM);
            hint(0x0c52, FASTEST);
            assert_eq!(error(), INVALID_ENUM);
            assert_eq!(
                (0x0d52..=0x0d57).flat_map(integers).collect::<Vec<_>>(),
                [8, 8, 8, 8, 24, 8]
            );
        });
    }

    #[test]
    fn the_limits_reach_the_minimum_of_the_specification() {
        // Table 21.40 and those behind it in ES 3.1.
        with_context(0x30a0, || {
            for (name, least) in [
                (0x0d33, 2048),
                (0x8073, 256),
                (0x851c, 2048),
                (0x84e8, 2048),
                (0x8824, 4),
                (0x8cdf, 4),
                (0x8d6b, (1 << 24) - 1),
                (0x8869, 16),
                (0x8872, 16),
                (0x8b4c, 16),
                (0x8dfc, 15),
                (0x8b4b, 60),
                (0x9122, 64),
                (0x9125, 60),
                (0x8b4a, 1024),
                (0x8dfb, 256),
                (0x8a2b, 12),
                (0x8b49, 896),
                (0x8dfd, 224),
                (0x8a2d, 12),
                (0x8905, 7),
                (0x8a2f, 24),
                (0x8a30, 16384),
                (0x8a2e, 24),
                (0x8b4d, 48),
                (0x8a31, 12 * 4096 + 1024),
                (0x8a33, 12 * 4096 + 896),
                (0x826e, 1024),
                (0x82d9, 2047),
                (0x82da, 16),
                (0x82e5, 2048),
                (0x9315, 2048),
                (0x9318, 4),
                (0x8d57, 4),
            ] {
                let found = integers(name);
                assert!(found[0] >= least, "{name:#x}: {found:?}");
            }
            assert_eq!(integers(0x8904), [-8]);
            assert_eq!(integers(0x0d3a), [16384, 16384]);
            assert_eq!(longs(0x8d6b), [i64::from(u32::MAX)]);
            // No formats, and nothing written for them.
            assert_eq!((integers(0x87fe), integers(0x87ff)), (vec![0], vec![]));
            assert_eq!((integers(0x8df9), integers(0x8df8)), (vec![0], vec![]));
        });
        for (client, profile) in [(0x30a2, 1), (g31_abi::DESKTOP_COMPAT, 2)] {
            with_context(client, || {
                assert_eq!(integers(0x9126), [profile]);
                assert_eq!(integers(0x821e), [0]);
                assert_eq!(integers(0x0d32), [8]);
                assert_eq!(integers(0x0c53), [DONT_CARE as i32]);
            });
        }
    }

    #[test]
    fn numbers_of_every_precision_have_32_bits() {
        with_context(0x30a0, || {
            type Precision = unsafe extern "C" fn(u32, u32, *mut i32, *mut i32);
            let precision = gl!(c"glGetShaderPrecisionFormat", Precision);
            let ask = |stage, kind| {
                let (mut range, mut bits) = ([0; 2], -1);
                // SAFETY: both outputs have the size that the function writes.
                unsafe { precision(stage, kind, range.as_mut_ptr(), &mut bits) };
                (range, bits, error())
            };
            assert_eq!(ask(0x8b30, 0x8df1), ([127, 127], 23, 0));
            assert_eq!(ask(0x8b31, 0x8df5), ([31, 30], 0, 0));
            assert_eq!(ask(0x8b31, 0x8df6), ([0, 0], -1, INVALID_ENUM));
            assert_eq!(ask(0x91b9, 0x8df1), ([0, 0], -1, INVALID_ENUM));
        });
    }
}
