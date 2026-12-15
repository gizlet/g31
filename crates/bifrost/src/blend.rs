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
        Self {
            src: Factor::One,
            dst: Factor::Zero,
            equation: Equation::Add,
        }
    }
}
impl Channel {
    pub fn uses_src1(self) -> bool {
        !matches!(self.equation, Equation::Min | Equation::Max)
            && (self.src.uses_src1() || self.dst.uses_src1())
    }
}
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Arithmetic {
    pub rgb: Channel,
    pub alpha: Channel,
    /// Normalized, finite f32 components, kept as bits for stable shader keys.
    pub constant: [u32; 4],
}
impl Arithmetic {
    pub fn uses_src1(self) -> bool {
        self.rgb.uses_src1() || self.alpha.uses_src1()
    }
    pub fn validate(self) -> Result<(), Error> {
        if self
            .constant
            .iter()
            .any(|&word| !(0.0..=1.0).contains(&f32::from_bits(word)))
        {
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
