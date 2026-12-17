//! GL_ARB_compatibility alpha state. Public values are separate from
//! the test selected when the draw is recorded.
use super::*;
use g31_compiler::graphics::AlphaTest;

pub(in crate::gl) const TEST: u32 = 0x0bc0;
pub(in crate::gl) const REFERENCE: u32 = 0x0bc2;
#[derive(Clone, Copy)]
pub(in crate::gl) struct State {
    pub enabled: bool,
    pub func: u32,
    pub reference: f32,
}
impl Default for State {
    fn default() -> Self {
        Self {
            enabled: false,
            func: 0x0207,
            reference: 0.,
        }
    }
}
impl State {
    pub fn select(self) -> Option<AlphaTest> {
        use AlphaTest::*;
        if !self.enabled || self.func == 0x207 {
            return None;
        }
        let r = self.reference;
        if r.is_nan() {
            return (self.func != 0x205).then_some(Never);
        }
        // Comparing clamp(alpha,0,1) with a value strictly between the
        // endpoints needs no clamp. At either endpoint use the equivalent
        // comparison on the raw source, preserving its NaN and signed zero.
        Some(match self.func {
            0x200 => Never,
            0x201 if r == 0. => Never,
            0x201 => Less,
            0x202 if r == 0. => LessEqual,
            0x202 if r == 1. => GreaterEqual,
            0x202 => Equal,
            0x203 if r == 1. => Ordered,
            0x203 => LessEqual,
            0x204 if r == 1. => Never,
            0x204 => Greater,
            0x205 if r == 0. => NotAtMost,
            0x205 if r == 1. => NotAtLeast,
            0x205 => NotEqual,
            0x206 if r == 0. => Ordered,
            0x206 => GreaterEqual,
            _ => unreachable!(),
        })
    }
    pub(super) fn set(&mut self, func: u32, reference: f32) -> Result<()> {
        if !(0x200..=0x207).contains(&func) {
            return Err(INVALID_ENUM);
        }
        self.func = func;
        self.reference = reference.clamp(0., 1.);
        Ok(())
    }
}

pub(in crate::gl) fn capability(c: &mut Binding, update: Option<bool>) -> Result<bool> {
    if let Some(enable) = update {
        issue(
            c,
            Op::EnableAlpha(enable),
            super::super::legacy_draw::submit,
        )?;
    }
    Ok(c.legacy.alpha.enabled)
}
pub(super) extern "C" fn alpha_func(func: u32, reference: f32) {
    emit(Op::AlphaFunc(func, reference))
}
