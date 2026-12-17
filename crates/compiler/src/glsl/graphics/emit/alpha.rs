//! Compatibility alpha test for normalized color targets. The comparison
//! runs on highp color zero after shading and before ATEST and blending.
use super::{Builtin, Emitter, Op, Push, Result, Slots, error};
use g31_bifrost::isa::DiscardComparison as C;

/// An active test consumes one private f32 word immediately after the
/// ordinary uniforms and before the linked block data. The reference
/// is supplied when recording the draw, not when compiling a list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaTest {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Ordered,
    // Endpoint not-equal on a clamped alpha also passes unordered values.
    NotAtMost,
    NotAtLeast,
}

impl Emitter<'_> {
    pub(super) fn alpha_test(&mut self, test: AlphaTest, colors: Slots) -> Result<()> {
        // The first live broadcast of gl_FragColor carries the same r3
        // as slot zero, even if that slot's draw buffer is GL_NONE.
        let broadcast = self.shader.outputs.builtin == Some(Builtin::Color);
        if (colors.primary[0].is_none() && !broadcast) || colors.secondary.is_some() {
            return Err(error(
                1,
                "alpha test needs a primary color at location zero",
            ));
        }
        let index = self
            .instructions
            .iter()
            .position(|op| *op == Op::AlphaTest)
            .ok_or(error(1, "missing alpha test export"))?;
        if self.slots.len() >= 64 {
            return Err(error(1, "alpha test push limit"));
        }
        let start = self.instructions.len();
        let word = self.slots.len() as u8;
        self.slots.push(Push::AlphaReference);
        // The source color occupies r0..3. ATEST and BLEND do not
        // consume r15. Preserve the alpha used by both.
        const A: u8 = 3;
        const R: u8 = 15;
        use AlphaTest::*;
        if !matches!(test, Never | Ordered) {
            self.emit(Op::Push { dst: R, word })?;
        }
        // An ordered comparison's opposite is false on NaN too.
        if matches!(
            test,
            Never | Ordered | Less | LessEqual | Greater | GreaterEqual
        ) {
            self.emit(Op::Discard(C::NotEqual, A, A))?;
        }
        let reject = match test {
            Never => Some((C::Equal, A, A)),
            Ordered => None,
            Less => Some((C::LessEqual, R, A)),
            LessEqual => Some((C::Less, R, A)),
            Equal => Some((C::NotEqual, A, R)),
            NotAtLeast => Some((C::LessEqual, R, A)),
            Greater | NotAtMost => Some((C::LessEqual, A, R)),
            GreaterEqual => Some((C::Less, A, R)),
            NotEqual => Some((C::Equal, A, R)),
        };
        if let Some((op, x, y)) = reject {
            self.emit(Op::Discard(op, x, y))?;
        }
        let count = self.instructions.len() - start;
        self.instructions[index..].rotate_right(count);
        Ok(())
    }
}
