//! GL coverage is captured per draw. Clears, restores and resolves use
//! their own masks, independent of the client's current sample state.
use super::*;
use g31_linux::RasterState;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::gl) struct Coverage {
    enabled: bool,
    alpha: bool,
    alpha_to_one: bool,
    coverage: bool,
    pub value: f32,
    invert: bool,
    masked: bool,
    pub mask: u32,
}

impl Default for Coverage {
    fn default() -> Self {
        Self {
            enabled: true,
            alpha: false,
            alpha_to_one: false,
            coverage: false,
            value: 1.,
            invert: false,
            masked: false,
            mask: u32::MAX,
        }
    }
}
impl Coverage {
    pub(in crate::gl) fn is_full(&self) -> bool {
        !self.alpha && !self.coverage && !self.masked
    }
    pub(in crate::gl) fn restore_enable(&mut self, saved: Self) {
        self.enabled = saved.enabled;
        self.alpha = saved.alpha;
        self.alpha_to_one = saved.alpha_to_one;
        self.coverage = saved.coverage;
    }
    pub(in crate::gl) fn flag(&mut self, client: Client, cap: u32) -> Result<&mut bool> {
        match cap {
            0x809d if client == Client::Desktop => Ok(&mut self.enabled),
            0x809f if client == Client::Desktop => Ok(&mut self.alpha_to_one),
            0x809e => Ok(&mut self.alpha),
            0x80a0 => Ok(&mut self.coverage),
            0x8e51 => Ok(&mut self.masked),
            _ => Err(INVALID_ENUM),
        }
    }
    pub(in crate::gl) fn integer(mut self, client: Client, key: u32) -> Result<i32> {
        Ok(match key {
            0x80aa => self.value.round() as i32,
            0x80ab => self.invert.into(),
            0x8e59 => 1,
            _ => (*self.flag(client, key)?).into(),
        })
    }
    pub(in crate::gl) fn apply(self, out: &mut RasterState, samples: u32) {
        if samples == 0 {
            return;
        }
        out.multisample = self.enabled;
        if !self.enabled {
            return;
        }
        let mut mask = if self.masked {
            self.mask as u16
        } else {
            u16::MAX
        };
        if self.coverage {
            // Nested masks satisfy monotonic coverage. The opposite corners
            // of the 4x pattern are covered first at half coverage.
            let bits = [0u16, 1, 9, 11, 15][(self.value * 4.).round() as usize];
            mask &= if self.invert { !bits } else { bits };
        }
        out.sample_mask = mask & 15;
        out.alpha_to_coverage = self.alpha;
        out.alpha_to_one = self.alpha_to_one;
    }
}

pub(super) extern "C" fn mask(index: u32, bits: u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if index != 0 {
            return Err(INVALID_VALUE);
        }
        c.raster.samples.mask = bits;
        Ok(())
    })
}
pub(super) extern "C" fn coverage(value: f32, invert: u8) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if value.is_nan() {
            return Err(INVALID_VALUE);
        }
        c.raster.samples.value = value.clamp(0., 1.);
        c.raster.samples.invert = invert != 0;
        Ok(())
    })
}
pub(super) unsafe extern "C" fn location(name: u32, index: u32, out: *mut f32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if name != 0x8e50 {
            return Err(INVALID_ENUM);
        }
        if out.is_null() || index >= c.frames.samples()? {
            return Err(INVALID_VALUE);
        }
        let point = g31_linux::Samples::Four
            .position(index)
            .ok_or(INVALID_VALUE)?;
        // SAFETY: SAMPLE_POSITION writes exactly two GLfloat values.
        unsafe { out.cast::<[f32; 2]>().write_unaligned(point) };
        Ok(())
    })
}
pub(super) unsafe extern "C" fn formats(
    target: u32,
    internal: u32,
    key: u32,
    n: i32,
    out: *mut i32,
) {
    current(|c| {
        if c.client != Client::Es || c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let known = is_color_renderbuffer(internal)
            || matches!(internal, D24S8 | DEPTH24 | DEPTH16 | STENCIL8);
        if !matches!(target, RBO | texture::MULTISAMPLED) || !known {
            return Err(INVALID_ENUM);
        }
        // Passes with samples have no floats or integers.
        let raw = target_format_for_gl(internal).raw().is_some();
        if n < 0 || (n > 0 && out.is_null()) {
            return Err(INVALID_VALUE);
        }
        let v = match key {
            0x9380 => i32::from(!raw),
            0x80a9 => 4,
            _ => return Err(INVALID_ENUM),
        };
        // SAFETY: the only nonzero supported sample count is four.
        if n > 0 && !(raw && key == 0x80a9) {
            unsafe { out.write_unaligned(v) };
        }
        Ok(())
    })
}
