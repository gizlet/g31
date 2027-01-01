//! Texture and sampler parameter queries have the same conversion rules.
//! Base and maximum image level remain properties of texture storage.
//! Sampler parameter vector arguments are copied during the API call.
use super::super::framebuffer::query;
use super::*;

pub(super) const WRAP_R: u32 = 0x8072;
pub(super) const MIN_LOD: u32 = 0x813a;
pub(super) const MAX_LOD: u32 = 0x813b;
pub(super) const LOD_BIAS: u32 = 0x8501;
pub(super) const COMPARE_MODE: u32 = 0x884c;
pub(super) const COMPARE_FUNC: u32 = 0x884d;
pub(super) const BORDER_COLOR: u32 = 0x1004;
pub(super) const BORDER: i32 = 0x812d;
pub(super) const SWIZZLE_R: u32 = 0x8e42;
pub(super) const SWIZZLE_G: u32 = 0x8e43;
pub(super) const SWIZZLE_B: u32 = 0x8e44;
pub(super) const SWIZZLE_A: u32 = 0x8e45;
pub(super) const SWIZZLE_RGBA: u32 = 0x8e46;
pub(super) const MAX_ANISOTROPY: u32 = 0x84fe;
/// Which part of a texture with depth and stencil a lookup finds.
pub(super) const DEPTH_STENCIL_MODE: u32 = 0x90ea;
const STENCIL_INDEX: i32 = 0x1901;

fn gl_to_swizzle(v: i32) -> Result<u8> {
    Ok(match v {
        0x1903 => 0, // GL_RED
        0x1904 => 1, // GL_GREEN
        0x1905 => 2, // GL_BLUE
        0x1906 => 3, // GL_ALPHA
        0 => 4,      // GL_ZERO
        1 => 5,      // GL_ONE
        _ => return Err(INVALID_ENUM),
    })
}

fn swizzle_to_gl(c: u8) -> i32 {
    match c {
        0 => 0x1903,
        1 => 0x1904,
        2 => 0x1905,
        3 => 0x1906,
        4 => 0,
        _ => 1,
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::gl) enum Color {
    Float([f32; 4]),
    Integer([i32; 4]),
    Unsigned([u32; 4]),
}
impl Color {
    #[inline]
    pub(super) fn same_key(self, other: Self) -> bool {
        match (self, other) {
            (Self::Float(a), Self::Float(b)) => a.map(f32::to_bits) == b.map(f32::to_bits),
            (Self::Integer(a), Self::Integer(b)) => a == b,
            (Self::Unsigned(a), Self::Unsigned(b)) => a == b,
            _ => false,
        }
    }
    pub(super) fn normalized(self) -> [f32; 4] {
        match self {
            Self::Float(v) => v,
            Self::Integer(v) => v.map(|x| x as f32),
            Self::Unsigned(v) => v.map(|x| x as f32),
        }
    }
    fn signed(self) -> [i32; 4] {
        match self {
            Self::Integer(v) => v,
            Self::Unsigned(v) => v.map(|x| x as i32),
            Self::Float(v) => v.map(|x| x.round() as i32),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::gl) enum Value {
    Integer(i32),
    Float(f32),
    Border(Color),
    Swizzle([i32; 4]),
}
impl Value {
    pub(super) fn integer(self) -> Result<i32> {
        match self {
            Self::Integer(v) => Ok(v),
            Self::Float(v) if v.is_finite() => Ok(v.round() as i32),
            Self::Float(_) => Err(INVALID_VALUE),
            Self::Border(_) | Self::Swizzle(_) => Err(INVALID_ENUM),
        }
    }
    pub(super) fn float(self) -> Result<f32> {
        match self {
            Self::Float(v) if v.is_finite() => Ok(v),
            Self::Float(_) => Err(INVALID_VALUE),
            Self::Integer(v) => Ok(v as f32),
            Self::Border(_) | Self::Swizzle(_) => Err(INVALID_ENUM),
        }
    }
    pub(super) fn color(self) -> Result<Color> {
        match self {
            Self::Border(Color::Float(v)) if !v.iter().all(|x| x.is_finite()) => Err(INVALID_VALUE),
            Self::Border(v) => Ok(v),
            _ => Err(INVALID_ENUM),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Params {
    pub sampling: sampler::Sampling,
    pub base_level: i32,
    pub max_level: i32,
    pub swizzle: [u8; 4],
    /// Lookups find the stencil if there is one, and not the depth.
    pub stencil: bool,
}
impl Default for Params {
    fn default() -> Self {
        Self {
            sampling: Default::default(),
            base_level: 0,
            max_level: 1000,
            swizzle: [0, 1, 2, 3],
            stencil: false,
        }
    }
}
impl Params {
    pub fn set(&mut self, client: Client, p: u32, value: Value) -> Result<bool> {
        let prev = *self;
        let res = if matches!(p, BASE_LEVEL | MAX_LEVEL) {
            let v = value.integer()?;
            if v < 0 {
                return Err(INVALID_VALUE);
            }
            if p == BASE_LEVEL {
                self.base_level = v;
            } else {
                self.max_level = v;
            }
            Ok(())
        } else if matches!(p, SWIZZLE_R | SWIZZLE_G | SWIZZLE_B | SWIZZLE_A) {
            let s = gl_to_swizzle(value.integer()?)?;
            self.swizzle[(p - SWIZZLE_R) as usize] = s;
            Ok(())
        } else if p == SWIZZLE_RGBA {
            let Value::Swizzle(raw) = value else {
                return Err(INVALID_ENUM);
            };
            let mut next = [0u8; 4];
            for (dst, v) in next.iter_mut().zip(raw) {
                *dst = gl_to_swizzle(v)?;
            }
            self.swizzle = next;
            Ok(())
        } else if p == DEPTH_STENCIL_MODE && client == Client::Es {
            self.stencil = match value.integer()? {
                STENCIL_INDEX => true,
                v if v == DEPTH_COMPONENT as i32 => false,
                _ => return Err(INVALID_ENUM),
            };
            Ok(())
        } else {
            self.sampling.set(client, p, value)
        };
        res.map(|()| {
            self.base_level != prev.base_level
                || self.max_level != prev.max_level
                || self.swizzle != prev.swizzle
                || self.stencil != prev.stencil
                || !self.sampling.same_key(&prev.sampling)
        })
    }
}
fn sampler_object(c: &Binding, name: u32) -> Result<Arc<sampler::Object>> {
    sampler::checked(c)?;
    // GL 3.3 sections 3.8.2 and 6.1.5 differ from ES 3.2 sections
    // 8.2 and 8.3 for bad names in parameter calls. Bind is separate.
    lock(&c.objects)
        .textures
        .samplers
        .resolve(name)
        .map_err(|_| match c.client {
            Client::Es => INVALID_OPERATION,
            Client::Desktop => INVALID_VALUE,
        })
}
fn apply<const OBJECT: bool>(c: &mut Binding, name: u32, p: u32, value: Value) -> Result<()> {
    if OBJECT {
        let object = sampler_object(c, name)?;
        let mut state = lock(&object.state);
        let prev = *state;
        let res = state.set(c.client, p, value);
        if res.is_ok() && !state.same_key(&prev) {
            super::bump_mutation_epoch();
        }
        return res;
    }
    if !has_parameters(name) {
        return Err(INVALID_ENUM);
    }
    if c.compatibility {
        super::super::legacy::parameter(c, name, p, value)
    } else {
        parameter(c, name, p, value)
    }
}
fn query<const OBJECT: bool>(c: &Binding, name: u32, p: u32) -> Result<Value> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    if OBJECT {
        let object = sampler_object(c, name)?;
        return lock(&object.state).get(c.client, p);
    }
    let texture = lock(c.textures.sampling_target(name)?);
    Ok(match p {
        BASE_LEVEL => Value::Integer(texture.params.base_level),
        MAX_LEVEL => Value::Integer(texture.params.max_level),
        SWIZZLE_R | SWIZZLE_G | SWIZZLE_B | SWIZZLE_A => Value::Integer(swizzle_to_gl(
            texture.params.swizzle[(p - SWIZZLE_R) as usize],
        )),
        SWIZZLE_RGBA => Value::Swizzle(texture.params.swizzle.map(swizzle_to_gl)),
        DEPTH_STENCIL_MODE if c.client == Client::Es => Value::Integer(if texture.params.stencil {
            STENCIL_INDEX
        } else {
            DEPTH_COMPONENT as i32
        }),
        0x912f => Value::Integer(i32::from(texture.immutable)),
        0x82df => Value::Integer(texture.immutable_levels() as i32),
        0x90c7 if c.client == Client::Es => Value::Integer(0x90c8),
        _ => return texture.params.sampling.get(c.client, p),
    })
}

extern "C" fn set_i<const OBJECT: bool>(name: u32, p: u32, v: i32) {
    current(|c| apply::<OBJECT>(c, name, p, Value::Integer(v)))
}
extern "C" fn set_f<const OBJECT: bool>(name: u32, p: u32, v: f32) {
    current(|c| apply::<OBJECT>(c, name, p, Value::Float(v)))
}
const FLOAT: u8 = 0;
const INT: u8 = 1;
const RAW_INT: u8 = 2;
const RAW_UINT: u8 = 3;

unsafe extern "C" fn set_v<const OBJECT: bool, const FORMAT: u8>(
    name: u32,
    p: u32,
    ptr: *const c_void,
) {
    current(|c| {
        // Reject missing objects and unknown selectors before touching input.
        query::<OBJECT>(c, name, p)?;
        if ptr.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: all GL parameter components here are 32-bit. A border
        // color supplies four values and all other selectors supply one.
        let value = unsafe {
            if p == SWIZZLE_RGBA {
                if OBJECT {
                    return Err(INVALID_ENUM);
                }
                Value::Swizzle(match FORMAT {
                    FLOAT => ptr
                        .cast::<[f32; 4]>()
                        .read_unaligned()
                        .map(|x| x.round() as i32),
                    RAW_UINT => ptr.cast::<[u32; 4]>().read_unaligned().map(|x| x as i32),
                    _ => ptr.cast::<[i32; 4]>().read_unaligned(),
                })
            } else if p == BORDER_COLOR {
                Value::Border(match FORMAT {
                    FLOAT => Color::Float(ptr.cast::<[f32; 4]>().read_unaligned()),
                    INT => Color::Float(
                        ptr.cast::<[i32; 4]>()
                            .read_unaligned()
                            .map(|x| (x as f32 / i32::MAX as f32).max(-1.)),
                    ),
                    RAW_UINT => Color::Unsigned(ptr.cast::<[u32; 4]>().read_unaligned()),
                    _ => Color::Integer(ptr.cast::<[i32; 4]>().read_unaligned()),
                })
            } else if FORMAT == FLOAT {
                Value::Float(ptr.cast::<f32>().read_unaligned())
            } else if FORMAT == RAW_UINT {
                let v = ptr.cast::<u32>().read_unaligned();
                if matches!(p, MIN_LOD | MAX_LOD | LOD_BIAS) {
                    Value::Float(v as f32)
                } else {
                    Value::Integer(i32::try_from(v).map_err(|_| {
                        if matches!(p, BASE_LEVEL | MAX_LEVEL) {
                            INVALID_VALUE
                        } else {
                            INVALID_ENUM
                        }
                    })?)
                }
            } else {
                Value::Integer(ptr.cast::<i32>().read_unaligned())
            }
        };
        apply::<OBJECT>(c, name, p, value)
    })
}

unsafe extern "C" fn get_v<const OBJECT: bool, const FORMAT: u8>(
    name: u32,
    p: u32,
    out: *mut c_void,
) {
    current(|c| {
        let value = query::<OBJECT>(c, name, p)?;
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: the query is fully validated. Only border colors have
        // four output components. Raw integer colors keep their original bits.
        unsafe {
            match value {
                Value::Swizzle(raw) => match FORMAT {
                    FLOAT => out
                        .cast::<[f32; 4]>()
                        .write_unaligned(raw.map(|x| x as f32)),
                    _ => out.cast::<[i32; 4]>().write_unaligned(raw),
                },
                Value::Border(color) => match FORMAT {
                    FLOAT => out.cast::<[f32; 4]>().write_unaligned(color.normalized()),
                    INT => out
                        .cast::<[i32; 4]>()
                        .write_unaligned(color.normalized().map(|x| {
                            (f64::from(x.clamp(-1., 1.)) * f64::from(i32::MAX)).round() as i32
                        })),
                    _ => out.cast::<[i32; 4]>().write_unaligned(color.signed()),
                },
                _ if FORMAT == FLOAT => out.cast::<f32>().write_unaligned(value.float()?),
                _ => out.cast::<i32>().write_unaligned(value.integer()?),
            }
        }
        Ok(())
    })
}

unsafe extern "C" fn get_level<const FLOAT_OUT: bool>(
    target: u32,
    level: i32,
    p: u32,
    out: *mut c_void,
) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }

        let store = |value: i32| {
            // SAFETY: each supported pname writes exactly one scalar.
            unsafe {
                if FLOAT_OUT {
                    out.cast::<f32>().write_unaligned(value as f32);
                } else {
                    out.cast::<i32>().write_unaligned(value);
                }
            }
            Ok(())
        };
        if target == buffer::TARGET {
            if out.is_null() {
                return Err(INVALID_VALUE);
            }
            return store(buffer::level(c, level, p)?);
        }
        let tex = lock(match target {
            TEXTURE_3D => c.textures.sampling_target(target)?,
            _ => c.textures.active(target)?,
        });
        if !(0..=14).contains(&level) || out.is_null() {
            return Err(INVALID_VALUE);
        }
        // All layers and slices of a level have the same size and format.
        let first = match target {
            TEXTURE_2D_ARRAY | TEXTURE_3D => tex.images.as_ref().and_then(|images| images.first()),
            _ => None,
        };
        let first = first.map(lock);
        let image = first.as_deref().unwrap_or(&tex).at(level as usize);
        let internal = image.map_or(0, |v| v.internal);
        let block = image.and_then(|v| v.block());
        // Bits of red, green, blue, alpha, depth or stencil.
        let bits = |component: u32| match internal {
            _ if component < 4 && block.is_some() => block.map_or(0, |s| s.bits(component)),
            // Luminance replicates into RGB at sample time. It does not
            // define independent red, green or blue components.
            ALPHA | LUMINANCE_ALPHA => i32::from(component == 3) * 8,
            _ => query::bits(internal).map_or(0, |bits| bits[component as usize] as i32),
        };
        let kind = |component: u32| match block {
            _ if bits(component) == 0 => 0,
            Some(spec) if spec.signed() => 0x8f9c,
            Some(_) => 0x8c17,
            None => query::component_type(internal) as i32,
        };
        let value = match p {
            0x1000 | 0x1001 => image.map_or(0, |v| v.size[(p - 0x1000) as usize] as i32),
            0x8071 => match target {
                TEXTURE_2D_ARRAY | TEXTURE_3D => tex.depth(level as usize) as i32,
                _ => image.is_some().into(),
            },
            0x1003 => image.map_or(RGBA, |v| v.internal) as i32,
            // Samples, and whether they are in the same places everywhere.
            0x9106 => i32::from(target == samples::TARGET && image.is_some()) * 4,
            0x9107 => 1,
            0x805c..=0x805f => bits(p - 0x805c),
            0x884a => bits(4),
            0x88f1 => bits(5),
            0x8c10..=0x8c13 => kind(p - 0x8c10),
            0x8c16 => kind(4),
            0x86a1 => i32::from(block.is_some()),
            0x86a0 if c.client == Client::Desktop => {
                let Some(Source::Blocks(data)) = image.map(|l| &l.source) else {
                    return Err(INVALID_OPERATION);
                };
                data.bytes.len() as i32
            }
            // The buffer of a texture that has none, and where its texels start and end.
            0x8c2d | 0x919d | 0x919e if c.client == Client::Es => 0,
            // The bits of an exponent that all colors have.
            0x8c3f => image.map_or(0, |v| i32::from(v.internal == RGB9_E5) * 5),
            _ => return Err(INVALID_ENUM),
        };
        store(value)
    })
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glSamplerParameteri" => set_i::<true> as _,
        b"glSamplerParameterf" => set_f::<true> as _,
        b"glSamplerParameterfv" => set_v::<true, FLOAT> as _,
        b"glSamplerParameteriv" => set_v::<true, INT> as _,
        b"glSamplerParameterIiv" => set_v::<true, RAW_INT> as _,
        b"glSamplerParameterIuiv" => set_v::<true, RAW_UINT> as _,
        b"glGetSamplerParameterfv" => get_v::<true, FLOAT> as _,
        b"glGetSamplerParameteriv" => get_v::<true, INT> as _,
        b"glGetSamplerParameterIiv" => get_v::<true, RAW_INT> as _,
        b"glGetSamplerParameterIuiv" => get_v::<true, RAW_UINT> as _,
        b"glTexParameteri" => set_i::<false> as _,
        b"glTexParameterf" => set_f::<false> as _,
        b"glTexParameterfv" => set_v::<false, FLOAT> as _,
        b"glTexParameteriv" => set_v::<false, INT> as _,
        b"glTexParameterIiv" => set_v::<false, RAW_INT> as _,
        b"glTexParameterIuiv" => set_v::<false, RAW_UINT> as _,
        b"glGetTexParameterfv" => get_v::<false, FLOAT> as _,
        b"glGetTexParameteriv" => get_v::<false, INT> as _,
        b"glGetTexParameterIiv" => get_v::<false, RAW_INT> as _,
        b"glGetTexParameterIuiv" => get_v::<false, RAW_UINT> as _,
        b"glGetTexLevelParameteriv" => get_level::<false> as _,
        b"glGetTexLevelParameterfv" => get_level::<true> as _,
        _ => null(),
    }
}
