//! Blend and component masks are indexed by fragment location. Attachment
//! remapping is framebuffer state and never moves the per-location state.
use super::*;
const ADD: u32 = 0x8006;
impl State {
    fn slot(&self, i: u32) -> Result<Color> {
        self.colors.get(i as usize).copied().ok_or(INVALID_VALUE)
    }
    pub(in crate::gl) fn components(&self, i: u32) -> Result<[u8; 4]> {
        let mask = self.slot(i)?.mask;
        Ok(std::array::from_fn(|bit| (mask >> bit) & 1))
    }
    pub(in crate::gl) fn blend_param(&self, key: u32, i: u32) -> Result<i32> {
        let slot = self.slot(i)?;
        let [src, dst, a, b] = match slot.mode {
            BlendMode::Replace => [1, 0, 1, 0],
            BlendMode::SrcAlpha => [SRC_ALPHA, INV_ALPHA, SRC_ALPHA, INV_ALPHA],
            BlendMode::SrcOver => [SRC_ALPHA, INV_ALPHA, 1, INV_ALPHA],
            BlendMode::Premultiplied => [1, INV_ALPHA, 1, INV_ALPHA],
            BlendMode::Additive => [1, 1, 1, 1],
            BlendMode::AdditiveAlpha => [SRC_ALPHA, 1, SRC_ALPHA, 1],
        };
        Ok(match key {
            BLEND => u32::from(slot.blend),
            0x80c9 => src,
            0x80c8 => dst,
            0x80cb => a,
            0x80ca => b,
            0x8009 | 0x883d => ADD,
            _ => return Err(INVALID_ENUM),
        } as i32)
    }
}
fn update(index: Option<u32>, es_only: bool, apply: impl Fn(&mut Color) -> Result<()>) {
    current(|c| {
        if c.legacy.in_begin() || es_only && c.client != Client::Es {
            return Err(INVALID_OPERATION);
        }
        if let Some(i) = index {
            apply(c.raster.colors.get_mut(i as usize).ok_or(INVALID_VALUE)?)
        } else {
            for slot in &mut c.raster.colors {
                apply(slot)?
            }
            Ok(())
        }
    })
}
extern "C" fn enable_i<const ON: bool>(cap: u32, i: u32) {
    update(Some(i), false, |s| {
        if cap != BLEND {
            return Err(INVALID_ENUM);
        }
        s.blend = ON;
        Ok(())
    })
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
fn components(index: Option<u32>, v: [u8; 4]) {
    let mask = v
        .iter()
        .enumerate()
        .fold(0, |m, (i, &v)| m | (u8::from(v != 0) << i));
    update(index, false, |s| {
        s.mask = mask;
        Ok(())
    })
}
extern "C" fn mask(r: u8, g: u8, b: u8, a: u8) {
    components(None, [r, g, b, a])
}
extern "C" fn mask_i(i: u32, r: u8, g: u8, b: u8, a: u8) {
    components(Some(i), [r, g, b, a])
}
fn set(index: Option<u32>, v: [u32; 4]) {
    update(index, index.is_some(), |s| {
        s.mode = factors(v)?;
        Ok(())
    })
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
    update(index, index.is_some(), |_| {
        if rgb == ADD && alpha == ADD {
            Ok(())
        } else {
            Err(INVALID_ENUM)
        }
    })
}
extern "C" fn equation(mode: u32) {
    check(None, mode, mode)
}
extern "C" fn equations(rgb: u32, a: u32) {
    check(None, rgb, a)
}
extern "C" fn equation_i(i: u32, mode: u32) {
    check(Some(i), mode, mode)
}
extern "C" fn equations_i(i: u32, rgb: u32, a: u32) {
    check(Some(i), rgb, a)
}
pub(super) fn lookup(n: &[u8]) -> *const c_void {
    match n {
        b"glEnablei" => enable_i::<true> as _,
        b"glDisablei" => enable_i::<false> as _,
        b"glIsEnabledi" => enabled as _,
        b"glColorMask" => mask as _,
        b"glColorMaski" => mask_i as _,
        b"glBlendFunc" => func as _,
        b"glBlendFunci" => func_i as _,
        b"glBlendFuncSeparate" => separate as _,
        b"glBlendFuncSeparatei" => separate_i as _,
        b"glBlendEquation" => equation as _,
        b"glBlendEquationi" => equation_i as _,
        b"glBlendEquationSeparate" => equations as _,
        b"glBlendEquationSeparatei" => equations_i as _,
        _ => null(),
    }
}
