//! Immutable parameters for v7 tile blend programs. These represent logical
//! RGBA channels. A BGRA writeback swaps channels only after tile blending.
use crate::{Error, MAX_COLORS, end};

/// GLES 3.2 advanced equations in specification order. Inputs and the
/// result use premultiplied alpha, with the same overlap model for all modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Advanced {
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    HslHue,
    HslSaturation,
    HslColor,
    HslLuminosity,
}
impl Advanced {
    pub const ALL: [Self; 15] = [
        Self::Multiply,
        Self::Screen,
        Self::Overlay,
        Self::Darken,
        Self::Lighten,
        Self::ColorDodge,
        Self::ColorBurn,
        Self::HardLight,
        Self::SoftLight,
        Self::Difference,
        Self::Exclusion,
        Self::HslHue,
        Self::HslSaturation,
        Self::HslColor,
        Self::HslLuminosity,
    ];
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LogicOp {
    Clear,
    And,
    AndReverse,
    Copy,
    AndInverted,
    Noop,
    Xor,
    Or,
    Nor,
    Equiv,
    Invert,
    OrReverse,
    CopyInverted,
    OrInverted,
    Nand,
    Set,
}
impl LogicOp {
    pub const ALL: [Self; 16] = [
        Self::Clear,
        Self::And,
        Self::AndReverse,
        Self::Copy,
        Self::AndInverted,
        Self::Noop,
        Self::Xor,
        Self::Or,
        Self::Nor,
        Self::Equiv,
        Self::Invert,
        Self::OrReverse,
        Self::CopyInverted,
        Self::OrInverted,
        Self::Nand,
        Self::Set,
    ];
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Factor {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    DstColor,
    OneMinusDstColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    ConstantColor,
    OneMinusConstantColor,
    ConstantAlpha,
    OneMinusConstantAlpha,
    SrcAlphaSaturate,
    Src1Color,
    OneMinusSrc1Color,
    Src1Alpha,
    OneMinusSrc1Alpha,
}
impl Factor {
    pub fn uses_src1(self) -> bool {
        matches!(
            self,
            Self::Src1Color | Self::OneMinusSrc1Color | Self::Src1Alpha | Self::OneMinusSrc1Alpha
        )
    }
    pub fn uses_constant(self) -> bool {
        matches!(
            self,
            Self::ConstantColor
                | Self::OneMinusConstantColor
                | Self::ConstantAlpha
                | Self::OneMinusConstantAlpha
        )
    }
    pub fn reads_dst_alpha(self) -> bool {
        matches!(
            self,
            Self::DstAlpha | Self::OneMinusDstAlpha | Self::SrcAlphaSaturate
        )
    }
    pub fn for_opaque_target(self, is_alpha: bool) -> Self {
        match self {
            Self::DstAlpha => Self::One,
            Self::OneMinusDstAlpha => Self::Zero,
            Self::SrcAlphaSaturate => {
                if is_alpha {
                    Self::One
                } else {
                    Self::Zero
                }
            }
            other => other,
        }
    }
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Equation {
    #[default]
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Channel {
    pub src: Factor,
    pub dst: Factor,
    pub equation: Equation,
}
impl Default for Channel {
    fn default() -> Self {
        Self::REPLACE
    }
}
impl Channel {
    pub const REPLACE: Self = Self {
        src: Factor::One,
        dst: Factor::Zero,
        equation: Equation::Add,
    };
    pub fn uses_src1(self) -> bool {
        !matches!(self.equation, Equation::Min | Equation::Max)
            && (self.src.uses_src1() || self.dst.uses_src1())
    }
    pub fn uses_constant(self) -> bool {
        !matches!(self.equation, Equation::Min | Equation::Max)
            && (self.src.uses_constant() || self.dst.uses_constant())
    }
    pub fn reads_dst_alpha(self) -> bool {
        !matches!(self.equation, Equation::Min | Equation::Max)
            && (self.src.reads_dst_alpha() || self.dst.reads_dst_alpha())
    }
    pub fn for_opaque_target(self, is_alpha: bool) -> Self {
        Self {
            src: self.src.for_opaque_target(is_alpha),
            dst: self.dst.for_opaque_target(is_alpha),
            equation: self.equation,
        }
    }
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Arithmetic {
    pub rgb: Channel,
    pub alpha: Channel,
    /// Finite f32 components, kept as bits for stable shader keys. They are
    /// normalized unless the target has half floats.
    pub constant: [u32; 4],
}
impl Arithmetic {
    pub const REPLACE: Self = Self {
        rgb: Channel::REPLACE,
        alpha: Channel::REPLACE,
        constant: [0; 4],
    };
    pub fn uses_src1(self) -> bool {
        self.rgb.uses_src1() || self.alpha.uses_src1()
    }
    pub fn reads_dst_alpha(self) -> bool {
        self.rgb.reads_dst_alpha() || self.alpha.reads_dst_alpha()
    }
    pub fn for_opaque_target(self) -> Self {
        Self {
            rgb: self.rgb.for_opaque_target(false),
            alpha: self.alpha.for_opaque_target(true),
            constant: self.constant,
        }
    }
    pub fn uses_constant(self) -> bool {
        self.rgb.uses_constant() || self.alpha.uses_constant()
    }
    pub fn validate(self, half_floats: bool) -> Result<(), Error> {
        let valid = |&word: &u32| {
            let v = f32::from_bits(word);
            v.is_finite() && (half_floats || (0.0..=1.0).contains(&v))
        };
        if !self.constant.iter().all(valid) {
            return Err(Error::InvalidUniform);
        }
        Ok(())
    }
}

/// Absolute GPU addresses in the fragment program's PC segment. The
/// descriptor only has room for their low words. Zero denotes termination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlendLink {
    pub pc: u64,
    pub return_pc: u64,
}
pub type Links = [Option<BlendLink>; MAX_COLORS];
impl BlendLink {
    pub(crate) fn validate(self, fs: u64) -> Result<(), Error> {
        end(fs, 16, 16)?;
        end(self.pc, 16, 16)?;
        if self.pc >> 32 != fs >> 32 || self.pc == fs {
            return Err(Error::InvalidAddress);
        }
        if self.return_pc != 0 {
            end(self.return_pc, 8, 8)?;
            if self.return_pc >> 32 != fs >> 32
                || self.return_pc <= fs
                || self.return_pc == self.pc
                || self.return_pc as u32 == 0
            {
                return Err(Error::InvalidAddress);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod opaque_target_tests {
    use super::*;
    use crate::raster::BlendMode;

    #[test]
    fn opaque_target_folds_dst_alpha_blend_factors_to_fixed_function() {
        assert!(!Factor::SrcAlpha.reads_dst_alpha());
        assert!(Factor::DstAlpha.reads_dst_alpha());
        assert!(Factor::OneMinusDstAlpha.reads_dst_alpha());
        assert!(Factor::SrcAlphaSaturate.reads_dst_alpha());

        assert_eq!(Factor::DstAlpha.for_opaque_target(false), Factor::One);
        assert_eq!(
            Factor::OneMinusDstAlpha.for_opaque_target(false),
            Factor::Zero
        );
        assert_eq!(
            Factor::SrcAlphaSaturate.for_opaque_target(false),
            Factor::Zero
        );
        assert_eq!(
            Factor::SrcAlphaSaturate.for_opaque_target(true),
            Factor::One
        );

        let arith = Arithmetic {
            rgb: Channel {
                equation: Equation::Add,
                src: Factor::DstAlpha,
                dst: Factor::OneMinusDstAlpha,
            },
            alpha: Channel {
                equation: Equation::Add,
                src: Factor::One,
                dst: Factor::Zero,
            },
            constant: [0; 4],
        };
        assert!(arith.reads_dst_alpha());
        assert_eq!(
            BlendMode::Arithmetic(arith).for_opaque_target(),
            BlendMode::Replace
        );

        let src_over_dst_a = Arithmetic {
            rgb: Channel {
                equation: Equation::Add,
                src: Factor::SrcAlpha,
                dst: Factor::OneMinusSrcAlpha,
            },
            alpha: Channel {
                equation: Equation::Add,
                src: Factor::DstAlpha,
                dst: Factor::OneMinusDstAlpha,
            },
            constant: [0; 4],
        };
        assert_eq!(
            BlendMode::Arithmetic(src_over_dst_a).for_opaque_target(),
            BlendMode::SrcAlphaOpaque
        );
    }
}
