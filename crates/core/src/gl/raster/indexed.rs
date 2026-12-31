//! Blend and component masks are indexed by fragment location. Attachment
//! remapping is framebuffer state and never moves the per-location state.
use super::*;
// Tokens in GLES 3.2 tables 15.3 and 15.4 are deliberately sparse.
const ADVANCED: [(u32, Advanced); 15] = [
    (0x9294, Advanced::Multiply),
    (0x9295, Advanced::Screen),
    (0x9296, Advanced::Overlay),
    (0x9297, Advanced::Darken),
    (0x9298, Advanced::Lighten),
    (0x9299, Advanced::ColorDodge),
    (0x929a, Advanced::ColorBurn),
    (0x929b, Advanced::HardLight),
    (0x929c, Advanced::SoftLight),
    (0x929e, Advanced::Difference),
    (0x92a0, Advanced::Exclusion),
    (0x92ad, Advanced::HslHue),
    (0x92ae, Advanced::HslSaturation),
    (0x92af, Advanced::HslColor),
    (0x92b0, Advanced::HslLuminosity),
];
const FACTORS: [(u32, Factor); 19] = {
    use Factor::*;
    [
        (0, Zero),
        (1, One),
        (0x300, SrcColor),
        (0x301, OneMinusSrcColor),
        (0x302, SrcAlpha),
        (0x303, OneMinusSrcAlpha),
        (0x304, DstAlpha),
        (0x305, OneMinusDstAlpha),
        (0x306, DstColor),
        (0x307, OneMinusDstColor),
        (0x308, SrcAlphaSaturate),
        (0x8001, ConstantColor),
        (0x8002, OneMinusConstantColor),
        (0x8003, ConstantAlpha),
        (0x8004, OneMinusConstantAlpha),
        (0x88f9, Src1Color),
        (0x88fa, OneMinusSrc1Color),
        (0x8589, Src1Alpha),
        (0x88fb, OneMinusSrc1Alpha),
    ]
};
const EQUATIONS: [(u32, Equation); 5] = {
    use Equation::*;
    [
        (0x8006, Add),
        (0x800a, Subtract),
        (0x800b, ReverseSubtract),
        (0x8007, Min),
        (0x8008, Max),
    ]
};
fn factor_from_gl(key: u32) -> Result<Factor> {
    use Factor::*;
    Ok(match key {
        0 => Zero,
        1 => One,
        0x300 => SrcColor,
        0x301 => OneMinusSrcColor,
        0x302 => SrcAlpha,
        0x303 => OneMinusSrcAlpha,
        0x304 => DstAlpha,
        0x305 => OneMinusDstAlpha,
        0x306 => DstColor,
        0x307 => OneMinusDstColor,
        0x308 => SrcAlphaSaturate,
        0x8001 => ConstantColor,
        0x8002 => OneMinusConstantColor,
        0x8003 => ConstantAlpha,
        0x8004 => OneMinusConstantAlpha,
        0x88f9 => Src1Color,
        0x88fa => OneMinusSrc1Color,
        0x8589 => Src1Alpha,
        0x88fb => OneMinusSrc1Alpha,
        _ => return Err(INVALID_ENUM),
    })
}
fn equation_from_gl(key: u32) -> Result<Equation> {
    use Equation::*;
    Ok(match key {
        0x8006 => Add,
        0x800a => Subtract,
        0x800b => ReverseSubtract,
        0x8007 => Min,
        0x8008 => Max,
        _ => return Err(INVALID_ENUM),
    })
}
fn value<T: Copy>(table: &[(u32, T)], key: u32) -> Result<T> {
    table
        .iter()
        .find_map(|&(k, v)| (key == k).then_some(v))
        .ok_or(INVALID_ENUM)
}
fn key<T: Copy + Eq>(table: &[(u32, T)], value: T) -> Result<u32> {
    table
        .iter()
        .find_map(|&(k, v)| (value == v).then_some(k))
        .ok_or(INVALID_ENUM)
}
impl State {
    fn slot(&self, i: u32) -> Result<Color> {
        if i >= 8 {
            return Err(INVALID_VALUE);
        }
        Ok(self.color_at(i as usize))
    }
    pub(in crate::gl) fn components(&self, i: u32) -> Result<[u8; 4]> {
        let mask = self.slot(i)?.mask;
        Ok(std::array::from_fn(|bit| (mask >> bit) & 1))
    }
    pub(in crate::gl) fn blend_param(&self, key: u32, i: u32) -> Result<i32> {
        let slot = self.slot(i)?;
        if matches!(key, 0x8009 | 0x883d)
            && let Some(mode) = slot.advanced
        {
            return Ok(self::key(&ADVANCED, mode)? as i32);
        }
        Ok(match key {
            BLEND => u32::from(slot.blend),
            0x80c9 => self::key(&FACTORS, slot.rgb.src)?,
            0x80c8 => self::key(&FACTORS, slot.rgb.dst)?,
            0x80cb => self::key(&FACTORS, slot.alpha.src)?,
            0x80ca => self::key(&FACTORS, slot.alpha.dst)?,
            0x8009 => self::key(&EQUATIONS, slot.rgb.equation)?,
            0x883d => self::key(&EQUATIONS, slot.alpha.equation)?,
            _ => return Err(INVALID_ENUM),
        } as i32)
    }
}
/// By-value blend and color commands are valid both in immediate mode
/// and in a compatibility display list. The latter can be replayed in a
/// different context with its own current framebuffer and color slots.
#[derive(Clone, Copy)]
pub(in crate::gl) enum ColorUpdate {
    Enable(u32, bool),
    Mask(u8),
    Logic(u32),
    Constant([f32; 4]),
    Factors([u32; 4]),
    Equation(u32, u32),
    Advanced(Advanced),
}
impl ColorUpdate {
    pub(super) fn issue(self, c: &mut Binding, index: Option<u32>) -> Result<()> {
        if c.legacy.in_begin()
            || (index.is_some()
                && c.client != Client::Es
                && matches!(self, Self::Factors(..) | Self::Equation(..)))
        {
            return Err(INVALID_OPERATION);
        }
        if c.compatibility {
            super::super::legacy::color_state(c, index, self)
        } else {
            self.apply(c, index)
        }
    }
    pub(in crate::gl) fn apply(self, c: &mut Binding, index: Option<u32>) -> Result<()> {
        if let Some(i) = index {
            if i >= 8 {
                return Err(INVALID_VALUE);
            }
            c.raster.split_color_slots();
        }
        let uniform_all = index.is_none() && c.raster.uniform_color_slots;
        fn apply_slots(
            r: &mut State,
            index: Option<u32>,
            uniform_all: bool,
            mut f: impl FnMut(&mut Color),
        ) {
            if let Some(i) = index {
                if i == 0 {
                    f(&mut r.color0);
                } else {
                    f(&mut r.colors_rest.as_deref_mut().unwrap()[(i - 1) as usize]);
                }
            } else if uniform_all {
                f(&mut r.color0);
            } else {
                r.for_each_color_mut(f);
            }
        }
        match self {
            Self::Enable(BLEND, value) => {
                if uniform_all && c.raster.color0.blend == value {
                    return Ok(());
                }
                apply_slots(&mut c.raster, index, uniform_all, |slot| slot.blend = value);
                c.raster.blend_dirty = true;
            }
            Self::Mask(value) => {
                if uniform_all && c.raster.color0.mask == value {
                    return Ok(());
                }
                apply_slots(&mut c.raster, index, uniform_all, |slot| slot.mask = value);
                // A shader leaves out channels of half floats.
                c.raster.blend_dirty |= c.raster.targets.half_floats != 0;
            }
            Self::Enable(DITHER, on) if index.is_none() => c.raster.dither = on,
            Self::Enable(LOGIC, on) if index.is_none() && c.client == Client::Desktop => {
                if c.raster.logic_enabled == on {
                    return Ok(());
                }
                c.raster.logic_enabled = on;
                c.raster.blend_dirty = true;
            }
            Self::Logic(code) if c.client == Client::Desktop => {
                let op = *LogicOp::ALL
                    .get(code.wrapping_sub(0x1500) as usize)
                    .ok_or(INVALID_ENUM)?;
                if c.raster.logic == op {
                    return Ok(());
                }
                c.raster.logic = op;
                c.raster.blend_dirty = true;
            }
            Self::Constant(rgba) => {
                let color = rgba.map(|v| if v.is_nan() { 0. } else { v });
                if c.raster.blend_color.map(f32::to_bits) == color.map(f32::to_bits) {
                    return Ok(());
                }
                c.raster.blend_color = color;
                c.raster.blend_dirty = true;
            }
            Self::Factors([s, d, a, b]) => {
                let factor = |f| {
                    let v = factor_from_gl(f)?;
                    if v.uses_src1() && c.compatibility {
                        return Err(INVALID_ENUM);
                    }
                    Ok(v)
                };
                let args = [factor(s)?, factor(d)?, factor(a)?, factor(b)?];
                if uniform_all {
                    let cur = c.raster.color0;
                    if [cur.rgb.src, cur.rgb.dst, cur.alpha.src, cur.alpha.dst] == args {
                        return Ok(());
                    }
                }
                apply_slots(&mut c.raster, index, uniform_all, |slot| {
                    [slot.rgb.src, slot.rgb.dst, slot.alpha.src, slot.alpha.dst] = args;
                });
                c.raster.blend_dirty = true;
            }
            Self::Advanced(mode) if c.client == Client::Es => {
                apply_slots(&mut c.raster, index, uniform_all, |slot| {
                    slot.advanced = Some(mode);
                });
                c.raster.blend_dirty = true;
            }
            Self::Equation(rgb, alpha) => {
                let pair = [equation_from_gl(rgb)?, equation_from_gl(alpha)?];
                if uniform_all {
                    let cur = c.raster.color0;
                    if cur.advanced.is_none() && [cur.rgb.equation, cur.alpha.equation] == pair {
                        return Ok(());
                    }
                }
                apply_slots(&mut c.raster, index, uniform_all, |slot| {
                    slot.advanced = None;
                    [slot.rgb.equation, slot.alpha.equation] = pair;
                });
                c.raster.blend_dirty = true;
            }
            _ => return Err(INVALID_ENUM),
        }
        Ok(())
    }
}
extern "C" fn enable_i<const ON: bool>(cap: u32, i: u32) {
    current(|c| ColorUpdate::Enable(cap, ON).issue(c, Some(i)))
}
extern "C" fn enabled(cap: u32, i: u32) -> u8 {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if cap != BLEND {
            return Err(INVALID_ENUM);
        }
        Ok(c.raster.slot(i)?.blend.into())
    })
}
#[inline]
fn components(index: Option<u32>, v: [u8; 4]) {
    let mask = u8::from(v[0] != 0)
        | (u8::from(v[1] != 0) << 1)
        | (u8::from(v[2] != 0) << 2)
        | (u8::from(v[3] != 0) << 3);
    current(|c| ColorUpdate::Mask(mask).issue(c, index))
}
extern "C" fn mask(r: u8, g: u8, b: u8, a: u8) {
    components(None, [r, g, b, a])
}
extern "C" fn mask_i(i: u32, r: u8, g: u8, b: u8, a: u8) {
    components(Some(i), [r, g, b, a])
}
fn set(index: Option<u32>, v: [u32; 4]) {
    current(|c| ColorUpdate::Factors(v).issue(c, index))
}
extern "C" fn func(s: u32, d: u32) {
    set(None, [s, d, s, d])
}
extern "C" fn separate(s: u32, d: u32, a: u32, b: u32) {
    set(None, [s, d, a, b])
}
extern "C" fn func_i(i: u32, s: u32, d: u32) {
    set(Some(i), [s, d, s, d])
}
extern "C" fn separate_i(i: u32, s: u32, d: u32, a: u32, b: u32) {
    set(Some(i), [s, d, a, b])
}
fn check(index: Option<u32>, rgb: u32, alpha: u32) {
    current(|c| ColorUpdate::Equation(rgb, alpha).issue(c, index))
}
fn single(index: Option<u32>, mode: u32) {
    // BlendEquationSeparate and its indexed form accept basic equations
    // only, even when the two arguments happen to be identical.
    if let Ok(advanced) = value(&ADVANCED, mode) {
        current(|c| {
            if c.client != Client::Es {
                return Err(INVALID_ENUM);
            }
            ColorUpdate::Advanced(advanced).issue(c, index)
        })
    } else {
        check(index, mode, mode)
    }
}
extern "C" fn equation(mode: u32) {
    single(None, mode)
}
extern "C" fn equations(rgb: u32, a: u32) {
    check(None, rgb, a)
}
extern "C" fn equation_i(i: u32, mode: u32) {
    single(Some(i), mode)
}
extern "C" fn equations_i(i: u32, rgb: u32, a: u32) {
    check(Some(i), rgb, a)
}
extern "C" fn logic(op: u32) {
    current(|c| ColorUpdate::Logic(op).issue(c, None))
}
extern "C" fn color(r: f32, g: f32, b: f32, a: f32) {
    current(|c| ColorUpdate::Constant([r, g, b, a]).issue(c, None))
}
pub(super) fn lookup(n: &[u8]) -> *const c_void {
    match n {
        b"glLogicOp" => logic as _,
        b"glBlendColor" | b"glBlendColorEXT" => color as _,
        b"glEnablei" | b"glEnableiOES" | b"glEnableiEXT" => enable_i::<true> as _,
        b"glDisablei" | b"glDisableiOES" | b"glDisableiEXT" => enable_i::<false> as _,
        b"glIsEnabledi" | b"glIsEnablediOES" | b"glIsEnablediEXT" => enabled as _,
        b"glColorMask" => mask as _,
        b"glColorMaski" | b"glColorMaskiOES" | b"glColorMaskiEXT" => mask_i as _,
        b"glBlendFunc" => func as _,
        b"glBlendFunci" | b"glBlendFunciOES" | b"glBlendFunciEXT" => func_i as _,
        b"glBlendFuncSeparate" => separate as _,
        b"glBlendFuncSeparatei" | b"glBlendFuncSeparateiOES" | b"glBlendFuncSeparateiEXT" => {
            separate_i as _
        }
        b"glBlendEquation" => equation as _,
        b"glBlendEquationi" | b"glBlendEquationiOES" | b"glBlendEquationiEXT" => equation_i as _,
        b"glBlendEquationSeparate" => equations as _,
        b"glBlendEquationSeparatei"
        | b"glBlendEquationSeparateiOES"
        | b"glBlendEquationSeparateiEXT" => equations_i as _,
        _ => null(),
    }
}
