//! A name is shared by the GL share group, its binding by no other context.
//! Recordings copy the parameter values, so they never follow later edits.
use super::parameter::{
    BORDER, BORDER_COLOR, COMPARE_FUNC, COMPARE_MODE, Color, LOD_BIAS, MAX_ANISOTROPY, MAX_LOD,
    MIN_LOD, MIRRORED_ONCE, SRGB_DECODE, Value, WRAP_R,
};
use super::*;

const DECODE: i32 = 0x8a49;
const SKIP_DECODE: i32 = 0x8a4a;

#[derive(Clone, Copy, Debug)]
pub(super) struct Sampling {
    pub min: i32,
    mag: i32,
    wrap: [i32; 3],
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    compare: i32,
    function: i32,
    border: Color,
    max_anisotropy: f32,
    /// Lookups find the numbers of an sRGB format as they are.
    encoded: bool,
}
impl Default for Sampling {
    fn default() -> Self {
        Self {
            min: 0x2702,
            mag: LINEAR,
            wrap: [REPEAT; 3],
            min_lod: -1000.,
            max_lod: 1000.,
            bias: 0.,
            compare: 0,
            function: 0x0203,
            border: Color::Float([0.; 4]),
            max_anisotropy: 1.0,
            encoded: false,
        }
    }
}
impl Sampling {
    #[inline]
    pub(super) fn same_key(&self, other: &Self) -> bool {
        self.min == other.min
            && self.mag == other.mag
            && self.wrap == other.wrap
            && self.min_lod.to_bits() == other.min_lod.to_bits()
            && self.max_lod.to_bits() == other.max_lod.to_bits()
            && self.bias.to_bits() == other.bias.to_bits()
            && self.compare == other.compare
            && self.function == other.function
            && self.border.same_key(other.border)
            && self.max_anisotropy.to_bits() == other.max_anisotropy.to_bits()
            && self.encoded == other.encoded
    }
    /// Whether these filters go together with a format. Those that make a
    /// texel of several ones have no use for integers.
    pub(super) fn fits(&self, internal: u32) -> bool {
        self.mag == NEAREST && matches!(self.min, NEAREST | 0x2700)
            || Integers::of(internal).is_none()
    }
    pub fn set(&mut self, client: Client, p: u32, value: Value) -> Result<()> {
        let checked = |valid: fn(i32) -> bool| {
            let v = value.integer()?;
            if valid(v) { Ok(v) } else { Err(INVALID_ENUM) }
        };
        match p {
            MIN_FILTER => self.min = checked(|v| matches!(v, NEAREST | LINEAR | 0x2700..=0x2703))?,
            MAG_FILTER => self.mag = checked(|v| matches!(v, NEAREST | LINEAR))?,
            WRAP_S | WRAP_T | WRAP_R => {
                let i = match p {
                    WRAP_S => 0,
                    WRAP_T => 1,
                    _ => 2,
                };
                self.wrap[i] =
                    checked(|v| matches!(v, REPEAT | CLAMP | MIRRORED | BORDER | MIRRORED_ONCE))?;
            }
            MIN_LOD => self.min_lod = value.float()?,
            MAX_LOD => self.max_lod = value.float()?,
            LOD_BIAS if client == Client::Desktop => self.bias = value.float()?,
            COMPARE_MODE => self.compare = checked(|v| matches!(v, 0 | 0x884e))?,
            COMPARE_FUNC => self.function = checked(|v| matches!(v, 0x0200..=0x0207))?,
            SRGB_DECODE => self.encoded = checked(|v| matches!(v, DECODE | SKIP_DECODE))? != DECODE,
            BORDER_COLOR => self.border = value.color()?,
            MAX_ANISOTROPY => {
                let v = value.float()?;
                if v < 1.0 {
                    return Err(INVALID_VALUE);
                }
                self.max_anisotropy = v.min(16.0);
            }
            _ => return Err(INVALID_ENUM),
        }
        Ok(())
    }
    pub fn get(self, client: Client, p: u32) -> Result<Value> {
        Ok(Value::Integer(match p {
            MIN_FILTER => self.min,
            MAG_FILTER => self.mag,
            WRAP_S => self.wrap[0],
            WRAP_T => self.wrap[1],
            WRAP_R => self.wrap[2],
            COMPARE_MODE => self.compare,
            COMPARE_FUNC => self.function,
            SRGB_DECODE if self.encoded => SKIP_DECODE,
            SRGB_DECODE => DECODE,
            MIN_LOD => return Ok(Value::Float(self.min_lod)),
            MAX_LOD => return Ok(Value::Float(self.max_lod)),
            LOD_BIAS if client == Client::Desktop => return Ok(Value::Float(self.bias)),
            BORDER_COLOR => return Ok(Value::Border(self.border)),
            MAX_ANISOTROPY => return Ok(Value::Float(self.max_anisotropy)),
            _ => return Err(INVALID_ENUM),
        }))
    }
    fn wrap_axis(v: i32) -> Wrap {
        match v {
            CLAMP => Wrap::Clamp,
            MIRRORED => Wrap::Mirrored,
            BORDER => Wrap::Border,
            MIRRORED_ONCE => Wrap::MirroredOnce,
            _ => Wrap::Repeat,
        }
    }
    pub(super) fn wrap_r(self) -> Wrap {
        Self::wrap_axis(self.wrap[2])
    }
    /// Keep immutable storage selection independent of the sampler comparison.
    /// The specification does not say what a shader finds that compares while
    /// the sampler does not. It gets what the function says.
    pub(super) fn shadow(mut self) -> Result<(Self, g31_linux::Compare)> {
        let func = super::super::raster::compare(self.function as u32)?;
        self.compare = 0;
        Ok((self, func))
    }
    pub fn sampler(self, mip: bool) -> Sampler {
        Sampler {
            min: if matches!(self.min, NEAREST | 0x2700 | 0x2702) {
                Filter::Nearest
            } else {
                Filter::Linear
            },
            mag: if self.mag == LINEAR {
                Filter::Linear
            } else {
                Filter::Nearest
            },
            wrap: [Self::wrap_axis(self.wrap[0]), Self::wrap_axis(self.wrap[1])],
            mip: mip.then_some(if self.min >= 0x2702 {
                Filter::Linear
            } else {
                Filter::Nearest
            }),
        }
    }
    pub fn params(self) -> Result<SamplerParams> {
        // A lookup that does not compare finds the depth itself, whatever the
        // sampler says. Limits in the wrong order change places, as in Mesa. No
        // texture has levels that are as far away as these.
        let finite = |v: f32| {
            if v.is_nan() {
                0.
            } else {
                v.clamp(-1000., 1000.)
            }
        };
        let [min_lod, max_lod] = [self.min_lod, self.max_lod].map(finite);
        Ok(SamplerParams {
            min_lod: min_lod.min(max_lod),
            max_lod: max_lod.max(min_lod),
            bias: finite(self.bias),
            border: match self.border {
                Color::Float(v) => Border::Float(v),
                Color::Integer(v) => Border::Integer(v.map(|v| v as u32)),
                Color::Unsigned(v) => Border::Integer(v),
            },
            encoded: self.encoded,
            swizzle: [0, 1, 2, 3],
            max_anisotropy: self.max_anisotropy.clamp(1.0, 16.0).round() as u8,
            ..SamplerParams::default()
        })
    }
}

pub(super) struct Object {
    pub name: u32,
    pub state: Mutex<Sampling>,
}
#[derive(Default)]
pub(super) struct Names {
    next: u32,
    objects: HashMap<u32, Arc<Object>>,
}
impl Names {
    fn reserve(&mut self, n: usize) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.objects.len().saturating_add(n) > 65536 {
            return Err(OUT_OF_MEMORY);
        }
        let last = self.next.checked_add(n as u32).ok_or(OUT_OF_MEMORY)?;
        self.objects.try_reserve(n).map_err(|_| OUT_OF_MEMORY)?;
        let first = self.next + 1;
        for name in first..=last {
            self.objects.insert(
                name,
                Arc::new(Object {
                    name,
                    state: Mutex::default(),
                }),
            );
        }
        self.next = last;
        Ok(first)
    }
    pub fn resolve(&self, name: u32) -> Result<Arc<Object>> {
        self.objects.get(&name).cloned().ok_or(INVALID_OPERATION)
    }
}
pub(super) fn checked(c: &Binding) -> Result<()> {
    if c.compatibility || c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    Ok(())
}
unsafe extern "C" fn generate(n: i32, out: *mut u32) {
    current(|c| {
        checked(c)?;
        if n < 0 || (n > 0 && out.is_null()) {
            return Err(INVALID_VALUE);
        }
        let first = lock(&c.objects).textures.samplers.reserve(n as usize)?;
        // SAFETY: the caller supplies n writable GLuints. Publish names
        // only after the complete batch was reserved.
        for i in 0..n as usize {
            unsafe { out.add(i).write_unaligned(first + i as u32) };
        }
        Ok(())
    })
}
unsafe extern "C" fn delete(n: i32, names: *const u32) {
    current(|c| {
        checked(c)?;
        if n < 0 || (n > 0 && names.is_null()) {
            return Err(INVALID_VALUE);
        }
        let mut objects = lock(&c.objects);
        let mut deleted_any = false;
        for i in 0..n as usize {
            // SAFETY: names points to n caller-owned GLuints.
            let id = unsafe { names.add(i).read_unaligned() };
            let Some(object) = objects.textures.samplers.objects.remove(&id) else {
                continue;
            };
            deleted_any = true;
            for slot in c.textures.samplers.iter_mut() {
                if slot.as_ref().is_some_and(|s| Arc::ptr_eq(s, &object)) {
                    *slot = None;
                }
            }
        }
        if deleted_any {
            super::bump_mutation_epoch();
        }
        Ok(())
    })
}
extern "C" fn is_sampler(name: u32) -> u8 {
    current(|c| {
        checked(c)?;
        Ok(u8::from(
            lock(&c.objects)
                .textures
                .samplers
                .objects
                .contains_key(&name),
        ))
    })
}
extern "C" fn bind(unit: u32, name: u32) {
    current(|c| {
        checked(c)?;
        let dest = c
            .textures
            .samplers
            .get_mut(unit as usize)
            .ok_or(INVALID_VALUE)?;
        *dest = if name == 0 {
            None
        } else {
            Some(lock(&c.objects).textures.samplers.resolve(name)?)
        };
        Ok(())
    })
}
pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glGenSamplers" => generate as _,
        b"glDeleteSamplers" => delete as _,
        b"glIsSampler" => is_sampler as _,
        b"glBindSampler" => bind as _,
        _ => parameter::lookup(name),
    }
}
