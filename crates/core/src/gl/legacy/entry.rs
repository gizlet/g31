//! GL ABI adapters. All client data is consumed here. The only references
//! retained during list compilation are owned bytes or OpenGL names.
use super::*;
use std::{ffi::c_void, ptr::null};

fn immediate<T: Default>(f: impl FnOnce(&mut Binding) -> Result<T>) -> T {
    current(|c| {
        if !c.compatibility || c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        f(c)
    })
}

extern "C" fn new_list(id: u32, mode: u32) {
    immediate(|c| c.legacy.start_list(&c.objects, id, mode));
}
extern "C" fn end_list() {
    immediate(|c| c.legacy.finish_list(&c.objects));
}
extern "C" fn gen_lists(n: i32) -> u32 {
    immediate(|c| lock(&c.objects).lists.generate(n))
}
extern "C" fn delete_lists(id: u32, n: i32) {
    immediate(|c| lock(&c.objects).lists.delete(id, n));
}
extern "C" fn is_list(id: u32) -> u8 {
    immediate(|c| Ok(lock(&c.objects).lists.names.contains_key(&id) as u8))
}
extern "C" fn call_list(id: u32) {
    replay::call(id, crate::gl::framebuffer::direct_copy);
}
extern "C" fn edge_flag(v: u8) {
    emit(Op::Edge(v != 0))
}
unsafe extern "C" fn edge_flag_v(v: *const u8) {
    if v.is_null() {
        emit(Op::Invalid(INVALID_VALUE));
        return;
    }
    // SAFETY: glEdgeFlagv takes one readable boolean and copies it now.
    edge_flag(unsafe { v.read() })
}
extern "C" fn list_base(base: u32) {
    emit(Op::Base(base));
}

pub(super) unsafe fn offsets(n: i32, format: u32, src: *const c_void) -> Result<Arc<[u32]>> {
    let n = usize::try_from(n).map_err(|_| INVALID_VALUE)?;
    let width = match format {
        0x1400 | 0x1401 => 1,
        0x1402 | 0x1403 | 0x1407 => 2,
        0x1408 => 3,
        0x1404..=0x1406 | 0x1409 => 4,
        _ => return Err(INVALID_ENUM),
    };
    if n == 0 {
        return Ok(Arc::from([]));
    }
    if src.is_null() {
        return Err(INVALID_VALUE);
    }
    if n >= REPLAY_BUDGET {
        return Err(OUT_OF_MEMORY);
    }
    let mut result = Vec::new();
    result.try_reserve_exact(n).map_err(|_| OUT_OF_MEMORY)?;
    // SAFETY: n and widths bound the length; GL requires the corresponding
    // client array to be readable. Decode unaligned values byte-wise.
    let data = unsafe { std::slice::from_raw_parts(src.cast::<u8>(), width * n) };
    for element in data.chunks_exact(width) {
        let offset = match format {
            0x1400 => element[0] as i8 as u32,
            0x1401 => element[0] as u32,
            0x1402 => i16::from_ne_bytes(element.try_into().unwrap()) as u32,
            0x1403 => u16::from_ne_bytes(element.try_into().unwrap()) as u32,
            0x1404 | 0x1405 => u32::from_ne_bytes(element.try_into().unwrap()),
            0x1406 => {
                // OpenGL 3.0 §5.4 rounds toward negative infinity. Reduce
                // before the cast to avoid saturating a large signed offset.
                let v = f32::from_ne_bytes(element.try_into().unwrap());
                if !v.is_finite() {
                    return Err(INVALID_VALUE);
                }
                f64::from(v).floor().rem_euclid(4294967296.0) as u32
            }
            _ => element.iter().fold(0u32, |v, b| (v << 8) | u32::from(*b)),
        };
        result.push(offset);
    }
    Ok(result.into())
}
unsafe extern "C" fn call_lists(n: i32, format: u32, src: *const c_void) {
    // SAFETY: forward the original input pointer to the synchronous decoder.
    unsafe { replay::calls(n, format, src, crate::gl::framebuffer::direct_copy) }
}

extern "C" fn begin(mode: u32) {
    emit(Op::Begin(mode));
}
extern "C" fn end() {
    emit(Op::End);
}
fn matrix(op: matrix::Op) {
    emit(Op::Matrix(Arc::new(op)));
}
extern "C" fn matrix_mode(mode: u32) {
    matrix(matrix::Op::Select(mode));
}
extern "C" fn identity() {
    matrix(matrix::Op::Load(matrix::IDENTITY));
}
extern "C" fn push() {
    matrix(matrix::Op::Push);
}
extern "C" fn pop() {
    matrix(matrix::Op::Pop);
}
extern "C" fn ortho(l: f64, r: f64, b: f64, t: f64, n: f64, f: f64) {
    matrix(matrix::Op::Ortho([l, r, b, t, n, f]));
}
extern "C" fn frustum(l: f64, r: f64, b: f64, t: f64, n: f64, f: f64) {
    matrix(matrix::Op::Frustum([l, r, b, t, n, f]));
}

unsafe fn matrix_input<T: Copy + Into<f64>>(ptr: *const T, multiply: bool, transpose: bool) {
    if ptr.is_null() {
        emit(Op::Invalid(INVALID_VALUE));
        return;
    }
    // SAFETY: each matrix command consumes exactly sixteen caller scalars.
    let values = unsafe { ptr.cast::<[T; 16]>().read_unaligned() }.map(Into::into);
    let m = if transpose {
        std::array::from_fn(|i| values[4 * (i % 4) + i / 4])
    } else {
        values
    };
    matrix(if multiply {
        matrix::Op::Multiply(m)
    } else {
        matrix::Op::Load(m)
    });
}

fn query(name: u32, double: bool, mut write: impl FnMut(usize, f64)) {
    current(|c| {
        if c.legacy.in_begin() || (double && c.client == Client::Es) {
            return Err(INVALID_OPERATION);
        }
        if !c.compatibility && matches!(name, 0x0ba6..=0x0ba8 | 0x0b00 | 0x0b02 | 0x0b03) {
            return Err(INVALID_OPERATION);
        }
        if super::super::dispatch::values(c, name, |i, v| write(i, v.into()))? {
            return Ok(());
        }
        if let Some(answer) = super::super::queries::answer(c, name)? {
            answer.floats().enumerate().for_each(|(i, v)| write(i, v));
            return Ok(());
        }
        let state = &c.legacy;
        match name {
            alpha::REFERENCE if c.compatibility => write(0, f64::from(state.alpha.reference)),
            0x8005 => {
                for (i, v) in c.raster.blend_color.into_iter().enumerate() {
                    write(i, f64::from(v))
                }
            }
            0xc23 => {
                for (i, v) in c.raster.components(0)?.into_iter().enumerate() {
                    write(i, f64::from(v))
                }
            }
            0x80aa => write(0, f64::from(c.raster.samples.value)),
            0x0ba6..=0x0ba8 => {
                for (i, &v) in state.matrices.matrix(name)?.iter().enumerate() {
                    write(i, v);
                }
            }
            0x0b00 | 0x0b02 | 0x0b03 => {
                let attr: &[f32] = match name {
                    0x0b00 => &state.current.color,
                    0x0b02 => &state.current.normal,
                    _ => state.coordinate(state.matrices.unit),
                };
                for (i, &v) in attr.iter().enumerate() {
                    write(i, f64::from(v));
                }
            }
            _ => write(0, f64::from(super::super::dispatch::integer(c, name)?)),
        }
        Ok(())
    });
}

macro_rules! matrices {
    ($scalar:ty, $load:ident,$mult:ident,$load_t:ident,$mult_t:ident,$translate:ident,$scale:ident,$rotate:ident,$get:ident) => {
        unsafe extern "C" fn $load(p: *const $scalar) {
            unsafe { matrix_input(p, false, false) }
        }
        unsafe extern "C" fn $mult(p: *const $scalar) {
            unsafe { matrix_input(p, true, false) }
        }
        unsafe extern "C" fn $load_t(p: *const $scalar) {
            unsafe { matrix_input(p, false, true) }
        }
        unsafe extern "C" fn $mult_t(p: *const $scalar) {
            unsafe { matrix_input(p, true, true) }
        }
        extern "C" fn $translate(x: $scalar, y: $scalar, z: $scalar) {
            matrix(matrix::Op::Translation(x.into(), y.into(), z.into()));
        }
        extern "C" fn $scale(x: $scalar, y: $scalar, z: $scalar) {
            matrix(matrix::Op::Scale(x.into(), y.into(), z.into()));
        }
        extern "C" fn $rotate(a: $scalar, x: $scalar, y: $scalar, z: $scalar) {
            matrix(matrix::Op::Rotation(a.into(), x.into(), y.into(), z.into()));
        }
        unsafe extern "C" fn $get(name: u32, out: *mut $scalar) {
            if out.is_null() {
                immediate::<()>(|_| Err(INVALID_VALUE));
                return;
            }
            // SAFETY: caller provides one, three, four or sixteen writable
            // scalars according to pname. Query never retains the pointer.
            query(
                name,
                size_of::<$scalar>() == size_of::<f64>(),
                |i, value| unsafe { out.add(i).write_unaligned(value as $scalar) },
            );
        }
    };
}
matrices!(
    f32,
    load_f,
    mult_f,
    load_tf,
    mult_tf,
    translate_f,
    scale_f,
    rotate_f,
    get_f
);
matrices!(
    f64,
    load_d,
    mult_d,
    load_td,
    mult_td,
    translate_d,
    scale_d,
    rotate_d,
    get_d
);

// Scalar and vector forms share one value conversion and opcode.
macro_rules! attrib {
    ($f:ident,$v:ident,$t:ty,[$($arg:ident),+],$op:expr) => {
        extern "C" fn $f($($arg:$t),+) {emit($op);}
        unsafe extern "C" fn $v(ptr:*const $t) {
            if ptr.is_null(){emit(Op::Invalid(INVALID_VALUE));return;}
            // SAFETY: the vector entry's fixed arity determines byte count.
            let [$($arg),+]=unsafe{ptr.cast::<[$t;_]>().read_unaligned()};
            $f($($arg),+)
        }
    }
}
macro_rules! coords {
    ($t:ty,$v2:ident,$p2:ident,$v3:ident,$p3:ident,$v4:ident,$p4:ident,
     $t1:ident,$q1:ident,$t2:ident,$q2:ident,$t3:ident,$q3:ident,$t4:ident,$q4:ident) => {
        attrib!(
            $v2,
            $p2,
            $t,
            [x, y],
            Op::Vertex([x as f32, y as f32, 0., 1.])
        );
        attrib!(
            $v3,
            $p3,
            $t,
            [x, y, z],
            Op::Vertex([x as f32, y as f32, z as f32, 1.])
        );
        attrib!(
            $v4,
            $p4,
            $t,
            [x, y, z, w],
            Op::Vertex([x as f32, y as f32, z as f32, w as f32])
        );
        attrib!(
            $t1,
            $q1,
            $t,
            [s],
            Op::Texcoord(UNIT0, [s as f32, 0., 0., 1.])
        );
        attrib!(
            $t2,
            $q2,
            $t,
            [s, t],
            Op::Texcoord(UNIT0, [s as f32, t as f32, 0., 1.])
        );
        attrib!(
            $t3,
            $q3,
            $t,
            [s, t, r],
            Op::Texcoord(UNIT0, [s as f32, t as f32, r as f32, 1.])
        );
        attrib!(
            $t4,
            $q4,
            $t,
            [s, t, r, q],
            Op::Texcoord(UNIT0, [s as f32, t as f32, r as f32, q as f32])
        );
    };
}
coords!(
    f32, v2f, v2fv, v3f, v3fv, v4f, v4fv, t1f, t1fv, t2f, t2fv, t3f, t3fv, t4f, t4fv
);
coords!(
    f64, v2d, v2dv, v3d, v3dv, v4d, v4dv, t1d, t1dv, t2d, t2dv, t3d, t3dv, t4d, t4dv
);
coords!(
    i32, v2i, v2iv, v3i, v3iv, v4i, v4iv, t1i, t1iv, t2i, t2iv, t3i, t3iv, t4i, t4iv
);
coords!(
    i16, v2s, v2sv, v3s, v3sv, v4s, v4sv, t1s, t1sv, t2s, t2sv, t3s, t3sv, t4s, t4sv
);

trait Channel {
    fn channel(self) -> f32;
}
macro_rules! normalize {
    ($($t:ty),+) => {$(impl Channel for $t {fn channel(self)->f32 {
        (self as f32 / <$t>::MAX as f32).max(-1.)
    }})+}
}
normalize!(u8, i8, u16, i16, u32, i32);
impl Channel for f32 {
    fn channel(self) -> f32 {
        self
    }
}
impl Channel for f64 {
    fn channel(self) -> f32 {
        self as f32
    }
}
macro_rules! colors {
    ($t:ty,$rgb:ident,$rgbv:ident,$rgba:ident,$rgbav:ident) => {
        attrib!(
            $rgb,
            $rgbv,
            $t,
            [r, g, b],
            Op::Color([r.channel(), g.channel(), b.channel(), 1.])
        );
        attrib!(
            $rgba,
            $rgbav,
            $t,
            [r, g, b, a],
            Op::Color([r.channel(), g.channel(), b.channel(), a.channel()])
        );
    };
}
colors!(f32, c3f, c3fv, c4f, c4fv);
colors!(f64, c3d, c3dv, c4d, c4dv);
colors!(u8, c3ub, c3ubv, c4ub, c4ubv);
colors!(i8, c3b, c3bv, c4b, c4bv);
colors!(u16, c3us, c3usv, c4us, c4usv);
colors!(i16, c3s, c3sv, c4s, c4sv);
colors!(u32, c3ui, c3uiv, c4ui, c4uiv);
colors!(i32, c3i, c3iv, c4i, c4iv);
macro_rules! normal {
    ($t:ty,$n:ident,$nv:ident) => {
        attrib!(
            $n,
            $nv,
            $t,
            [x, y, z],
            Op::Normal([x.channel(), y.channel(), z.channel()])
        );
    };
}
normal!(i8, n3b, n3bv);
normal!(i16, n3s, n3sv);
normal!(i32, n3i, n3iv);
normal!(f32, n3f, n3fv);
normal!(f64, n3d, n3dv);

// glTexCoord updates unit zero regardless of the active server unit.
// glMultiTexCoord names its destination explicitly and is legal in glBegin.
macro_rules! multi {
    ($f:ident,$v:ident,$t:ty,[$($arg:ident),+],$values:expr) => {
        extern "C" fn $f(target:u32,$($arg:$t),+) {emit(Op::Texcoord(target,$values));}
        unsafe extern "C" fn $v(target:u32,ptr:*const $t) {
            if ptr.is_null(){emit(Op::Invalid(INVALID_VALUE));return;}
            // SAFETY: the vector form takes exactly the indicated arity.
            let [$($arg),+]=unsafe{ptr.cast::<[$t;_]>().read_unaligned()};
            $f(target,$($arg),+)
        }
    }
}
multi!(m1f, m1fv, f32, [s], [s as f32, 0., 0., 1.]);
multi!(m2f, m2fv, f32, [s, t], [s as f32, t as f32, 0., 1.]);
multi!(
    m3f,
    m3fv,
    f32,
    [s, t, r],
    [s as f32, t as f32, r as f32, 1.]
);
multi!(
    m4f,
    m4fv,
    f32,
    [s, t, r, q],
    [s as f32, t as f32, r as f32, q as f32]
);
multi!(m1d, m1dv, f64, [s], [s as f32, 0., 0., 1.]);
multi!(m2d, m2dv, f64, [s, t], [s as f32, t as f32, 0., 1.]);
multi!(
    m3d,
    m3dv,
    f64,
    [s, t, r],
    [s as f32, t as f32, r as f32, 1.]
);
multi!(
    m4d,
    m4dv,
    f64,
    [s, t, r, q],
    [s as f32, t as f32, r as f32, q as f32]
);
multi!(m1i, m1iv, i32, [s], [s as f32, 0., 0., 1.]);
multi!(m2i, m2iv, i32, [s, t], [s as f32, t as f32, 0., 1.]);
multi!(
    m3i,
    m3iv,
    i32,
    [s, t, r],
    [s as f32, t as f32, r as f32, 1.]
);
multi!(
    m4i,
    m4iv,
    i32,
    [s, t, r, q],
    [s as f32, t as f32, r as f32, q as f32]
);
multi!(m1s, m1sv, i16, [s], [s as f32, 0., 0., 1.]);
multi!(m2s, m2sv, i16, [s, t], [s as f32, t as f32, 0., 1.]);
multi!(
    m3s,
    m3sv,
    i16,
    [s, t, r],
    [s as f32, t as f32, r as f32, 1.]
);
multi!(
    m4s,
    m4sv,
    i16,
    [s, t, r, q],
    [s as f32, t as f32, r as f32, q as f32]
);

pub(crate) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glAlphaFunc" => alpha::alpha_func as _,
        b"glPushAttrib" => attrib::push as _,
        b"glPopAttrib" => attrib::pop as _,
        b"glMultiTexCoord1f" | b"glMultiTexCoord1fARB" => m1f as _,
        b"glMultiTexCoord1fv" | b"glMultiTexCoord1fvARB" => m1fv as _,
        b"glMultiTexCoord2f" | b"glMultiTexCoord2fARB" => m2f as _,
        b"glMultiTexCoord2fv" | b"glMultiTexCoord2fvARB" => m2fv as _,
        b"glMultiTexCoord3f" | b"glMultiTexCoord3fARB" => m3f as _,
        b"glMultiTexCoord3fv" | b"glMultiTexCoord3fvARB" => m3fv as _,
        b"glMultiTexCoord4f" | b"glMultiTexCoord4fARB" => m4f as _,
        b"glMultiTexCoord4fv" | b"glMultiTexCoord4fvARB" => m4fv as _,
        b"glMultiTexCoord1d" | b"glMultiTexCoord1dARB" => m1d as _,
        b"glMultiTexCoord1dv" | b"glMultiTexCoord1dvARB" => m1dv as _,
        b"glMultiTexCoord2d" | b"glMultiTexCoord2dARB" => m2d as _,
        b"glMultiTexCoord2dv" | b"glMultiTexCoord2dvARB" => m2dv as _,
        b"glMultiTexCoord3d" | b"glMultiTexCoord3dARB" => m3d as _,
        b"glMultiTexCoord3dv" | b"glMultiTexCoord3dvARB" => m3dv as _,
        b"glMultiTexCoord4d" | b"glMultiTexCoord4dARB" => m4d as _,
        b"glMultiTexCoord4dv" | b"glMultiTexCoord4dvARB" => m4dv as _,
        b"glMultiTexCoord1i" | b"glMultiTexCoord1iARB" => m1i as _,
        b"glMultiTexCoord1iv" | b"glMultiTexCoord1ivARB" => m1iv as _,
        b"glMultiTexCoord2i" | b"glMultiTexCoord2iARB" => m2i as _,
        b"glMultiTexCoord2iv" | b"glMultiTexCoord2ivARB" => m2iv as _,
        b"glMultiTexCoord3i" | b"glMultiTexCoord3iARB" => m3i as _,
        b"glMultiTexCoord3iv" | b"glMultiTexCoord3ivARB" => m3iv as _,
        b"glMultiTexCoord4i" | b"glMultiTexCoord4iARB" => m4i as _,
        b"glMultiTexCoord4iv" | b"glMultiTexCoord4ivARB" => m4iv as _,
        b"glMultiTexCoord1s" | b"glMultiTexCoord1sARB" => m1s as _,
        b"glMultiTexCoord1sv" | b"glMultiTexCoord1svARB" => m1sv as _,
        b"glMultiTexCoord2s" | b"glMultiTexCoord2sARB" => m2s as _,
        b"glMultiTexCoord2sv" | b"glMultiTexCoord2svARB" => m2sv as _,
        b"glMultiTexCoord3s" | b"glMultiTexCoord3sARB" => m3s as _,
        b"glMultiTexCoord3sv" | b"glMultiTexCoord3svARB" => m3sv as _,
        b"glMultiTexCoord4s" | b"glMultiTexCoord4sARB" => m4s as _,
        b"glMultiTexCoord4sv" | b"glMultiTexCoord4svARB" => m4sv as _,
        b"glGenLists" => gen_lists as _,
        b"glIsList" => is_list as _,
        b"glDeleteLists" => delete_lists as _,
        b"glNewList" => new_list as _,
        b"glEndList" => end_list as _,
        b"glCallList" => call_list as _,
        b"glCallLists" => call_lists as _,
        b"glListBase" => list_base as _,
        b"glBegin" => begin as _,
        b"glEnd" => end as _,
        b"glMatrixMode" => matrix_mode as _,
        b"glLoadIdentity" => identity as _,
        b"glPushMatrix" => push as _,
        b"glPopMatrix" => pop as _,
        b"glOrtho" => ortho as _,
        b"glFrustum" => frustum as _,
        b"glGetFloatv" => get_f as _,
        b"glGetDoublev" => get_d as _,
        b"glVertex2f" => v2f as _,
        b"glVertex2fv" => v2fv as _,
        b"glVertex2d" => v2d as _,
        b"glVertex2dv" => v2dv as _,
        b"glVertex2i" => v2i as _,
        b"glVertex2iv" => v2iv as _,
        b"glVertex2s" => v2s as _,
        b"glVertex2sv" => v2sv as _,
        b"glVertex3f" => v3f as _,
        b"glVertex3fv" => v3fv as _,
        b"glVertex3d" => v3d as _,
        b"glVertex3dv" => v3dv as _,
        b"glVertex3i" => v3i as _,
        b"glVertex3iv" => v3iv as _,
        b"glVertex3s" => v3s as _,
        b"glVertex3sv" => v3sv as _,
        b"glVertex4f" => v4f as _,
        b"glVertex4fv" => v4fv as _,
        b"glVertex4d" => v4d as _,
        b"glVertex4dv" => v4dv as _,
        b"glVertex4i" => v4i as _,
        b"glVertex4iv" => v4iv as _,
        b"glVertex4s" => v4s as _,
        b"glVertex4sv" => v4sv as _,
        b"glTexCoord1f" => t1f as _,
        b"glTexCoord1fv" => t1fv as _,
        b"glTexCoord1d" => t1d as _,
        b"glTexCoord1dv" => t1dv as _,
        b"glTexCoord1i" => t1i as _,
        b"glTexCoord1iv" => t1iv as _,
        b"glTexCoord1s" => t1s as _,
        b"glTexCoord1sv" => t1sv as _,
        b"glTexCoord2f" => t2f as _,
        b"glTexCoord2fv" => t2fv as _,
        b"glTexCoord2d" => t2d as _,
        b"glTexCoord2dv" => t2dv as _,
        b"glTexCoord2i" => t2i as _,
        b"glTexCoord2iv" => t2iv as _,
        b"glTexCoord2s" => t2s as _,
        b"glTexCoord2sv" => t2sv as _,
        b"glTexCoord3f" => t3f as _,
        b"glTexCoord3fv" => t3fv as _,
        b"glTexCoord3d" => t3d as _,
        b"glTexCoord3dv" => t3dv as _,
        b"glTexCoord3i" => t3i as _,
        b"glTexCoord3iv" => t3iv as _,
        b"glTexCoord3s" => t3s as _,
        b"glTexCoord3sv" => t3sv as _,
        b"glTexCoord4f" => t4f as _,
        b"glTexCoord4fv" => t4fv as _,
        b"glTexCoord4d" => t4d as _,
        b"glTexCoord4dv" => t4dv as _,
        b"glTexCoord4i" => t4i as _,
        b"glTexCoord4iv" => t4iv as _,
        b"glTexCoord4s" => t4s as _,
        b"glTexCoord4sv" => t4sv as _,
        b"glColor3f" => c3f as _,
        b"glColor3fv" => c3fv as _,
        b"glColor3d" => c3d as _,
        b"glColor3dv" => c3dv as _,
        b"glColor3ub" => c3ub as _,
        b"glColor3ubv" => c3ubv as _,
        b"glColor3b" => c3b as _,
        b"glColor3bv" => c3bv as _,
        b"glColor3us" => c3us as _,
        b"glColor3usv" => c3usv as _,
        b"glColor3s" => c3s as _,
        b"glColor3sv" => c3sv as _,
        b"glColor3ui" => c3ui as _,
        b"glColor3uiv" => c3uiv as _,
        b"glColor3i" => c3i as _,
        b"glColor3iv" => c3iv as _,
        b"glColor4f" => c4f as _,
        b"glColor4fv" => c4fv as _,
        b"glColor4d" => c4d as _,
        b"glColor4dv" => c4dv as _,
        b"glColor4ub" => c4ub as _,
        b"glColor4ubv" => c4ubv as _,
        b"glColor4b" => c4b as _,
        b"glColor4bv" => c4bv as _,
        b"glColor4us" => c4us as _,
        b"glColor4usv" => c4usv as _,
        b"glColor4s" => c4s as _,
        b"glColor4sv" => c4sv as _,
        b"glColor4ui" => c4ui as _,
        b"glColor4uiv" => c4uiv as _,
        b"glColor4i" => c4i as _,
        b"glColor4iv" => c4iv as _,
        b"glNormal3b" => n3b as _,
        b"glNormal3bv" => n3bv as _,
        b"glNormal3s" => n3s as _,
        b"glNormal3sv" => n3sv as _,
        b"glNormal3i" => n3i as _,
        b"glNormal3iv" => n3iv as _,
        b"glEdgeFlag" => edge_flag as _,
        b"glEdgeFlagv" => edge_flag_v as _,
        b"glNormal3f" => n3f as _,
        b"glNormal3fv" => n3fv as _,
        b"glNormal3d" => n3d as _,
        b"glNormal3dv" => n3dv as _,
        b"glLoadMatrixf" => load_f as _,
        b"glMultMatrixf" => mult_f as _,
        b"glLoadTransposeMatrixf" => load_tf as _,
        b"glMultTransposeMatrixf" => mult_tf as _,
        b"glTranslatef" => translate_f as _,
        b"glScalef" => scale_f as _,
        b"glRotatef" => rotate_f as _,
        b"glLoadMatrixd" => load_d as _,
        b"glMultMatrixd" => mult_d as _,
        b"glLoadTransposeMatrixd" => load_td as _,
        b"glMultTransposeMatrixd" => mult_td as _,
        b"glTranslated" => translate_d as _,
        b"glScaled" => scale_d as _,
        b"glRotated" => rotate_d as _,
        _ => null(),
    }
}
