//! V7 raster state for one point, line or triangle. Vertex transforms
//! and scissor use window coordinates. Render target format conversion is
//! deliberately separate from the tile-buffer blend.
use crate::blend::{Advanced, Arithmetic, BlendLink, Channel, Factor, Links, LogicOp};
mod forward;
mod primitive;
use crate::{
    Error, MAX_COLORS, double, end,
    texel::Class,
    texture::Format as Pixel,
    triangle::{
        FS, FS_PUSH, GEOMETRY_BYTES, MRT_TLS, SampleMode, TLS, VS, VS_PUSH, bind_vertex_inputs,
        sample_pattern,
    },
    word,
};
pub use forward::ForwardPixels;
pub use primitive::Window;
// In addition to primitive-level trivial reject, partially crossing
// triangles require per-fragment near/far discard. Fix both depth ranges.
pub(crate) const CLIP_DEPTH: u32 = (3 << 28) | (3 << 19);

// v7 Renderer Properties. A2C alone is a fixed-function operation.
// A shader DISCARD additionally requires Shader modifies coverage.
pub(crate) const FIXED_FRAGMENT: u32 = (2 << 8) | (2 << 12);
// On v7 the Shader contains barrier property also keeps uncovered
// lanes of a fragment quad alive for implicit texture derivatives.
const QUAD_HELPERS: u32 = 1 << 11;
const COVERAGE: u32 = 1 << 16;
const FORCE_LATE: u32 = (3 << 21) | (3 << 23);
const WEAK_EARLY: u32 = (2 << 21) | (2 << 23);
const DEPTH_WRITE_FRAGMENT: u32 = (3 << 8) | (2 << 12) | FORCE_LATE;
const RESTORE_FRAGMENT: u32 = (3 << 8) | (2 << 12) | FORCE_LATE | (1 << 28);

pub(crate) fn late_fragment(b: &mut [u8; GEOMETRY_BYTES], discard: bool) {
    let at = FS + 16;
    let properties = u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    // Disable forward kills and delay both pixel kill and Z/S updates.
    // Either order of the shader and A2C setup preserves the shader flag.
    word(
        b,
        at,
        (properties & !(0x3f << 19)) | FORCE_LATE | u32::from(discard) << 16,
    );
}

/// Whether the state of a draw needs the color from its shader, for one of the first
/// `targets` or to find out what it covers.
pub fn needs_color(b: &[u8; GEOMETRY_BYTES], targets: usize) -> bool {
    let read = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    let coverage_from_alpha = read(FS + 36) >> 17 & 1 != 0;
    coverage_from_alpha
        || (0..targets).map(|i| BLENDS + 16 * i).any(|at| {
            let by_shader = read(at + 8) & 3 == 0;
            by_shader || read(at + 4) >> 28 != 0
        })
}

/// Take the fragment shader out of a draw that only tests and stores depths and stencils.
/// As long as there is one, the GPU starts threads for it, even if it does nothing.
pub fn leave_out_shader(b: &mut [u8; GEOMETRY_BYTES], targets: usize) {
    b[FS..FS + 16].fill(0);
    // Early tests. The draw hides nothing that an earlier one is still coloring.
    word(b, FS + 16, COVERAGE | (3 << 19));
    let samples = u32::from_le_bytes(b[FS + 32..FS + 36].try_into().unwrap());
    // The test of alpha has no meaning.
    word(b, FS + 32, samples | (3 << 22));
    b[FS + 48..FS + 64].fill(0);
    // Without a shader, an equation that replaces the color lets the draw take the place of
    // earlier ones, whatever its channels are. Their colors would be lost.
    for blend in b[BLENDS..][..16 * targets].as_chunks_mut::<16>().0 {
        blend.fill(0);
        blend[8] = BLEND_OFF;
    }
}

/// Bifrost v7 fragment RSD message preload, clause-0 scoreboard waits, and FP16 blend format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FragmentConfig {
    /// Raw 16-bit `Message Preload 1` word at `FS + 60..62` (0 = disabled).
    pub message_preload: u16,
    /// Second FP32 preload at `FS + 62..64`, delivered in `r4..r7`.
    pub message_preload_2: u16,
    /// Set `FS + 16` bit 30 (`Shader wait dependency 6`) when clause 0 runs `ATEST`/`BLEND`.
    pub wait_6: bool,
    /// Set `FS + 16` bit 31 (`Shader wait dependency 7`) when clause 0 runs `BLEND`.
    pub wait_7: bool,
    /// Clear `Internal Conversion.Register Format` (`F32 -> F16`) in fixed-function Blend 0.
    pub fp16_blend: bool,
    /// Set `FS + 48` bit 11 (`Fragment position` preload into `r59` packed `(x: u16, y: u16)`).
    pub preload_frag_pos: bool,
    /// Set `FS + 48` bit 10 (`Primitive flags` preload into `r58`, zero for front faces).
    pub preload_facing: bool,
    /// Set `FS + 48` bit 13 (`Sample mask/ID` preload into `r61`, whose lower half has the
    /// samples that the primitive covers).
    pub preload_coverage: bool,
    /// Optional `FS_PUSH` word index holding `(y_scale, y_bias)` for `gl_FragCoord.y`.
    pub frag_coord_y_slot: Option<u8>,
    /// Use Bifrost v7 64-register-per-thread mode (`0 << 12`) for the vertex stage.
    pub vs_wide_regs: bool,
    /// Use Bifrost v7 64-register-per-thread mode (`0 << 12`) for the fragment stage.
    pub fs_wide_regs: bool,
    /// Per-invocation TL byte extent computed from the fragment binary.
    /// Linux rounds and allocates this separately from the renderer state.
    pub tls_per_thread: u32,
    /// Fragment shader writes `gl_FragDepth` via `ZS_EMIT` (depth source = Shader, force late).
    pub writes_depth: bool,
    /// Fragment shader reads the tilebuffer via `LD_TILE` (`GL_EXT_shader_framebuffer_fetch`).
    pub reads_tile: bool,
}

impl FragmentConfig {
    pub const fn ld_var(varying_index: u8, fp16: bool, num_components: u8) -> u16 {
        1 | ((varying_index as u16 & 0x1f) << 4)
            | (if fp16 { 1 << 9 } else { 0 })
            | (((num_components.saturating_sub(1) as u16) & 3) << 11)
    }

    pub const fn var_tex(
        varying_index: u8,
        texture_index: u8,
        fp16: bool,
        skip: bool,
        zero_lod: bool,
    ) -> u16 {
        2 | ((varying_index as u16 & 0x7) << 4)
            | ((texture_index as u16 & 0x3) << 7)
            | (if fp16 { 1 << 9 } else { 0 })
            | (if skip { 1 << 14 } else { 0 })
            | (if zero_lod { 1 << 15 } else { 0 })
    }

    pub const fn is_default(self) -> bool {
        self.message_preload == 0
            && self.message_preload_2 == 0
            && !self.wait_6
            && !self.wait_7
            && !self.fp16_blend
            && !self.preload_frag_pos
            && !self.preload_facing
            && !self.preload_coverage
            && self.frag_coord_y_slot.is_none()
            && !self.vs_wide_regs
            && !self.fs_wide_regs
            && self.tls_per_thread == 0
            && !self.writes_depth
            && !self.reads_tile
    }

    /// Apply fragment RSD configuration after `apply_linked` and `forward_pixels.apply_shader`.
    pub fn apply(self, b: &mut [u8; GEOMETRY_BYTES]) {
        if self.message_preload != 0 {
            b[FS + 60..FS + 62].copy_from_slice(&self.message_preload.to_le_bytes());
        }
        if self.message_preload_2 != 0 {
            b[FS + 62..FS + 64].copy_from_slice(&self.message_preload_2.to_le_bytes());
        }
        let preload = u32::from(self.preload_facing) << 10
            | u32::from(self.preload_frag_pos) << 11
            | u32::from(self.preload_coverage) << 13;
        if preload != 0 {
            let p = u32::from_le_bytes(b[FS + 48..FS + 52].try_into().unwrap());
            word(b, FS + 48, p | preload);
        }
        let waits = (u32::from(self.wait_6) << 30) | (u32::from(self.wait_7) << 31);
        if waits != 0 || self.fs_wide_regs || self.writes_depth || self.reads_tile {
            let mut p = u32::from_le_bytes(b[FS + 16..FS + 20].try_into().unwrap()) | waits;
            if self.writes_depth {
                p = (p & !((3 << 8) | (0x3f << 19))) | (3 << 8) | FORCE_LATE;
            }
            if self.reads_tile {
                p &= !((1 << 19) | (1 << 20));
            }
            if self.fs_wide_regs {
                p &= !(3 << 12);
            }
            word(b, FS + 16, p);
        }
        if self.reads_tile {
            let ms = u32::from_le_bytes(b[FS + 32..FS + 36].try_into().unwrap());
            word(b, FS + 32, ms & !(3 << 22));
            let internal0 = u32::from_le_bytes(b[BLENDS + 8..BLENDS + 12].try_into().unwrap());
            let mode = internal0 & 3;
            if mode == 1 || mode == 2 {
                let b0 = u32::from_le_bytes(b[BLENDS..BLENDS + 4].try_into().unwrap());
                word(b, BLENDS, b0 | 1);
                if mode == 1 {
                    word(b, BLENDS + 8, (internal0 & !3) | 2);
                }
            }
        }
        if self.vs_wide_regs {
            let p = u32::from_le_bytes(b[VS + 16..VS + 20].try_into().unwrap());
            word(b, VS + 16, p & !(3 << 12));
        }
        if self.fp16_blend {
            let internal0 = u32::from_le_bytes(b[BLENDS + 8..BLENDS + 12].try_into().unwrap());
            let mode = internal0 & 3;
            if mode == 1 || mode == 2 {
                let internal1 = u32::from_le_bytes(b[BLENDS + 12..BLENDS + 16].try_into().unwrap());
                word(b, BLENDS + 12, internal1 & !(7 << 24));
            }
        }
    }

    /// Patch `gl_FragCoord.y` `(scale, bias)` push words in `FS_PUSH` for target height and `flip_y`.
    pub fn apply_window(self, b: &mut [u8; GEOMETRY_BYTES], height: u32, flip_y: bool) {
        if let Some(slot) = self.frag_coord_y_slot
            && usize::from(slot) + 1 < 64
        {
            let (scale, bias) = if flip_y {
                (-1.0f32, height as f32 - 0.5)
            } else {
                (1.0f32, 0.5)
            };
            let base = FS_PUSH + usize::from(slot) * 4;
            word(b, base, scale.to_bits());
            word(b, base + 4, bias.to_bits());
        }
    }

    /// Patch `gl_FragCoord.y` `(scale, bias)` words inside a staged `FS_PUSH` slice.
    pub fn patch_fs_push(self, fs_push: &mut [u32], height: u32, flip_y: bool) {
        if let Some(slot) = self.frag_coord_y_slot
            && usize::from(slot) + 1 < fs_push.len()
        {
            let (scale, bias) = if flip_y {
                (-1.0f32, height as f32 - 0.5)
            } else {
                (1.0f32, 0.5)
            };
            fs_push[usize::from(slot)] = scale.to_bits();
            fs_push[usize::from(slot) + 1] = bias.to_bits();
        }
    }
}

pub const MAX_POINT_SIZE: f32 = 4094.;
pub const MAX_LINE_WIDTH: f32 = 4095.;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Primitive {
    Points = 1,
    Lines = 2,
    #[default]
    Triangles = 8,
}
impl Primitive {
    pub const fn vertices(self) -> usize {
        match self {
            Self::Points => 1,
            Self::Lines => 2,
            Self::Triangles => 3,
        }
    }
    /// How many of them a list of vertices has.
    pub const fn count(self, vertices: usize) -> usize {
        match self {
            Self::Points => vertices,
            Self::Lines => vertices / 2,
            Self::Triangles => vertices / 3,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct DepthBias {
    pub factor: f32,
    pub units: f32,
    /// The largest offset, or the smallest one if it is negative. Zero if there is no limit.
    pub clamp: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BlendMode {
    #[default]
    Replace,
    /// GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA on both RGB and A.
    SrcAlpha,
    /// RGB uses source alpha, A uses one. Destination is scaled by 1-As.
    SrcOver,
    /// GL_ONE, GL_ONE_MINUS_SRC_ALPHA.
    Premultiplied,
    /// GL_ONE, GL_ONE.
    Additive,
    /// GL_SRC_ALPHA, GL_ONE.
    AdditiveAlpha,
    /// RGB uses GL_SRC_ALPHA, GL_ONE; A uses GL_ONE, GL_ONE.
    AdditiveOver,
    /// RGB uses GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA; A uses GL_ONE, GL_ZERO.
    SrcAlphaOpaque,
    /// RGB uses GL_ONE, GL_ONE; A uses GL_ONE, GL_ZERO.
    AdditiveOpaque,
    /// RGB uses GL_ONE, GL_ZERO; A uses GL_ONE, GL_ONE.
    ReplaceAdditiveAlpha,
    /// General Bifrost v7 fixed-function `A + B*C` 12-bit channel encodings `(rgb, alpha)`.
    Fixed(u16, u16),
    /// Fixed-function `A + B*C` equation with a scalar 16-bit UNORM blend
    /// constant in Bifrost v7 `Blend` Word 0 bits `16..31` (RGBA8 tilebuffer:
    /// `(c * 65280.0).round() as u16`).
    FixedConst(u16, u16, u16),
    Logic(LogicOp),
    Arithmetic(Arithmetic),
    Advanced(Advanced),
}

impl BlendMode {
    /// Encode a single blend channel into Bifrost v7's 12-bit `A + B*C` field
    /// when it uses only standard src/dst/alpha/zero/one factors (no blend constant).
    /// Layout: `A[1:0]`, `neg_a[3]`, `B[5:4]`, `neg_b[7]`, `C[10:8]`, `invert_c[11]`.
    pub fn fixed_channel(ch: crate::blend::Channel) -> Option<u16> {
        use crate::blend::{Equation::*, Factor::*};
        // A: 1=0, 2=S, 3=D. B: 0=S-D, 2=S, 3=D. C: 1=0, 2=S, 3=D, 5=As, 6=Ad.
        const fn pack(a: u16, neg_a: bool, b: u16, neg_b: bool, c: u16, inv_c: bool) -> u16 {
            a | ((neg_a as u16) << 3)
                | (b << 4)
                | ((neg_b as u16) << 7)
                | (c << 8)
                | ((inv_c as u16) << 11)
        }
        const A_ZERO: u16 = 1;
        const A_SRC: u16 = 2;
        const A_DST: u16 = 3;
        const B_SUB: u16 = 0; // S - D
        const B_SRC: u16 = 2;
        const B_DST: u16 = 3;
        const C_ZERO: u16 = 1;
        const C_SRC: u16 = 2;
        const C_DST: u16 = 3;
        const C_SA: u16 = 5;
        const C_DA: u16 = 6;
        const C_CONST: u16 = 7;
        let norm = |f: crate::blend::Factor| match f {
            ConstantAlpha => ConstantColor,
            OneMinusConstantAlpha => OneMinusConstantColor,
            other => other,
        };
        let bits = match (ch.equation, norm(ch.src), norm(ch.dst)) {
            (Add | Subtract | ReverseSubtract, Zero, Zero) => {
                pack(A_ZERO, false, B_SRC, false, C_ZERO, false)
            }
            (Add | Subtract, One, Zero) => 0x122,
            (Add | ReverseSubtract, Zero, One) => pack(A_DST, false, B_SRC, false, C_ZERO, false),
            (Add, One, One) => 0x932,
            (Subtract, One, One) => pack(A_SRC, false, B_DST, true, C_ZERO, true), // S - D
            (ReverseSubtract, One, One) => pack(A_DST, false, B_SRC, true, C_ZERO, true), // D - S
            (Add | Subtract, SrcAlpha, Zero) => pack(A_ZERO, false, B_SRC, false, C_SA, false),
            (Add | Subtract, OneMinusSrcAlpha, Zero) => {
                pack(A_ZERO, false, B_SRC, false, C_SA, true)
            }
            (Add | Subtract, DstAlpha, Zero) => pack(A_ZERO, false, B_SRC, false, C_DA, false),
            (Add | Subtract, OneMinusDstAlpha, Zero) => {
                pack(A_ZERO, false, B_SRC, false, C_DA, true)
            }
            (Add | Subtract, DstColor, Zero) | (Add | ReverseSubtract, Zero, SrcColor) => {
                pack(A_ZERO, false, B_SRC, false, C_DST, false) // S * D
            }
            (Add | Subtract, OneMinusDstColor, Zero) => {
                pack(A_ZERO, false, B_SRC, false, C_DST, true) // S * (1 - D)
            }
            (Add | Subtract, SrcColor, Zero) => pack(A_ZERO, false, B_SRC, false, C_SRC, false),
            (Add | Subtract, OneMinusSrcColor, Zero) => {
                pack(A_ZERO, false, B_SRC, false, C_SRC, true)
            }
            (Add | ReverseSubtract, Zero, SrcAlpha) => {
                pack(A_ZERO, false, B_DST, false, C_SA, false)
            }
            (Add | ReverseSubtract, Zero, OneMinusSrcAlpha) => {
                pack(A_ZERO, false, B_DST, false, C_SA, true)
            }
            (Add | ReverseSubtract, Zero, DstAlpha) => {
                pack(A_ZERO, false, B_DST, false, C_DA, false)
            }
            (Add | ReverseSubtract, Zero, OneMinusDstAlpha) => {
                pack(A_ZERO, false, B_DST, false, C_DA, true)
            }
            (Add | ReverseSubtract, Zero, OneMinusSrcColor) => {
                pack(A_ZERO, false, B_DST, false, C_SRC, true)
            }
            (Add | ReverseSubtract, Zero, DstColor) => {
                pack(A_ZERO, false, B_DST, false, C_DST, false)
            }
            (Add | ReverseSubtract, Zero, OneMinusDstColor) => {
                pack(A_ZERO, false, B_DST, false, C_DST, true)
            }
            (Add, SrcAlpha, One) => 0x523,
            (Add, OneMinusSrcAlpha, One) => pack(A_DST, false, B_SRC, false, C_SA, true),
            (Add, DstAlpha, One) => pack(A_DST, false, B_SRC, false, C_DA, false),
            (Add, OneMinusDstAlpha, One) => pack(A_DST, false, B_SRC, false, C_DA, true),
            (Add, OneMinusDstColor, One) | (Add, One, OneMinusSrcColor) => {
                pack(A_DST, false, B_SRC, false, C_DST, true) // D + S*(1-D)
            }
            (Add, DstColor, One) => pack(A_DST, false, B_SRC, false, C_DST, false),
            (Add, One, SrcAlpha) => pack(A_SRC, false, B_DST, false, C_SA, false),
            (Add, One, OneMinusSrcAlpha) => 0xd32,
            (Add, One, DstAlpha) => pack(A_SRC, false, B_DST, false, C_DA, false),
            (Add, One, OneMinusDstAlpha) => pack(A_SRC, false, B_DST, false, C_DA, true),
            (Add, One, SrcColor) => pack(A_SRC, false, B_DST, false, C_SRC, false),
            (Add, SrcAlpha, OneMinusSrcAlpha) => 0x503, // D + (S-D)*As
            (Add, OneMinusSrcAlpha, SrcAlpha) => pack(A_SRC, false, B_SUB, true, C_SA, false), // S - (S-D)*As
            (Add, DstAlpha, OneMinusDstAlpha) => pack(A_DST, false, B_SUB, false, C_DA, false), // D + (S-D)*Ad
            (Add, OneMinusDstAlpha, DstAlpha) => pack(A_SRC, false, B_SUB, true, C_DA, false), // S - (S-D)*Ad
            (Subtract, SrcAlpha, One) => pack(A_DST, true, B_SRC, false, C_SA, false), // -D + S*As
            (ReverseSubtract, SrcAlpha, One) => pack(A_DST, false, B_SRC, true, C_SA, false), // D - S*As
            (Subtract, One, SrcAlpha) => pack(A_SRC, false, B_DST, true, C_SA, false), // S - D*As
            (ReverseSubtract, One, SrcAlpha) => pack(A_SRC, true, B_DST, false, C_SA, false), // -S + D*As
            (Add | Subtract, ConstantColor, Zero) => {
                pack(A_ZERO, false, B_SRC, false, C_CONST, false)
            }
            (Add | Subtract, OneMinusConstantColor, Zero) => {
                pack(A_ZERO, false, B_SRC, false, C_CONST, true)
            }
            (Add | ReverseSubtract, Zero, ConstantColor) => {
                pack(A_ZERO, false, B_DST, false, C_CONST, false)
            }
            (Add | ReverseSubtract, Zero, OneMinusConstantColor) => {
                pack(A_ZERO, false, B_DST, false, C_CONST, true)
            }
            (Add, ConstantColor, One) => pack(A_DST, false, B_SRC, false, C_CONST, false),
            (Add, OneMinusConstantColor, One) => pack(A_DST, false, B_SRC, false, C_CONST, true),
            (Add, One, ConstantColor) => pack(A_SRC, false, B_DST, false, C_CONST, false),
            (Add, One, OneMinusConstantColor) => pack(A_SRC, false, B_DST, false, C_CONST, true),
            (Add, ConstantColor, OneMinusConstantColor) => {
                pack(A_DST, false, B_SUB, false, C_CONST, false)
            }
            (Add, OneMinusConstantColor, ConstantColor) => {
                pack(A_SRC, false, B_SUB, true, C_CONST, false)
            }
            (Subtract, ConstantColor, One) => pack(A_DST, true, B_SRC, false, C_CONST, false),
            (ReverseSubtract, ConstantColor, One) => {
                pack(A_DST, false, B_SRC, true, C_CONST, false)
            }
            (Subtract, One, ConstantColor) => pack(A_SRC, false, B_DST, true, C_CONST, false),
            (ReverseSubtract, One, ConstantColor) => {
                pack(A_SRC, true, B_DST, false, C_CONST, false)
            }
            (Subtract, OneMinusConstantColor, One) => {
                pack(A_DST, true, B_SRC, false, C_CONST, true)
            }
            (ReverseSubtract, OneMinusConstantColor, One) => {
                pack(A_DST, false, B_SRC, true, C_CONST, true)
            }
            (Subtract, One, OneMinusConstantColor) => {
                pack(A_SRC, false, B_DST, true, C_CONST, true)
            }
            (ReverseSubtract, One, OneMinusConstantColor) => {
                pack(A_SRC, true, B_DST, false, C_CONST, true)
            }
            _ => return None,
        };
        Some(bits)
    }

    /// Resolve a separate RGB/alpha blend equation to a canonical fixed-function
    /// `BlendMode` when expressible in Bifrost v7's `A + B*C` unit without a
    /// blend constant.
    pub fn from_channels(rgb: crate::blend::Channel, alpha: crate::blend::Channel) -> Option<Self> {
        let uses_const = |ch: crate::blend::Channel| {
            use crate::blend::Factor::*;
            matches!(
                ch.src,
                ConstantColor | OneMinusConstantColor | ConstantAlpha | OneMinusConstantAlpha
            ) || matches!(
                ch.dst,
                ConstantColor | OneMinusConstantColor | ConstantAlpha | OneMinusConstantAlpha
            )
        };
        if uses_const(rgb) || uses_const(alpha) {
            return None;
        }
        Self::pack_fixed(rgb, alpha, None)
    }

    /// Resolve a separate RGB/alpha blend equation (including scalar
    /// `ConstantColor`/`ConstantAlpha`) to a fixed-function `BlendMode`.
    /// Folds exact `0.0`/`1.0` constant lanes and packs a single homogeneous
    /// scalar constant into Bifrost v7's 16-bit hardware `Blend Constant`.
    pub fn from_channels_const(
        mut rgb: crate::blend::Channel,
        mut alpha: crate::blend::Channel,
        constant_bits: [u32; 4],
    ) -> Option<Self> {
        use crate::blend::Factor::*;
        let c = constant_bits.map(f32::from_bits);
        let mut scalar: Option<f32> = None;
        let mut record = |v: f32| -> Option<()> {
            if !v.is_finite() {
                return None;
            }
            let vc = v.clamp(0.0, 1.0);
            match scalar {
                Some(prev) if prev.to_bits() != vc.to_bits() => None,
                Some(_) => Some(()),
                None => {
                    scalar = Some(vc);
                    Some(())
                }
            }
        };
        let mut fold = |f: &mut crate::blend::Factor, is_alpha: bool| -> Option<()> {
            match *f {
                ConstantColor | OneMinusConstantColor if !is_alpha => {
                    if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
                        return None;
                    }
                    let c0 = c[0].clamp(0.0, 1.0);
                    let c1 = c[1].clamp(0.0, 1.0);
                    let c2 = c[2].clamp(0.0, 1.0);
                    if c0.to_bits() != c1.to_bits() || c1.to_bits() != c2.to_bits() {
                        return None;
                    }
                    let inv = *f == OneMinusConstantColor;
                    if c0 == 0.0 {
                        *f = if inv { One } else { Zero };
                    } else if c0 == 1.0 {
                        *f = if inv { Zero } else { One };
                    } else {
                        record(c0)?;
                    }
                }
                ConstantColor | OneMinusConstantColor | ConstantAlpha | OneMinusConstantAlpha => {
                    if !c[3].is_finite() {
                        return None;
                    }
                    let ca = c[3].clamp(0.0, 1.0);
                    let inv = matches!(*f, OneMinusConstantColor | OneMinusConstantAlpha);
                    if ca == 0.0 {
                        *f = if inv { One } else { Zero };
                    } else if ca == 1.0 {
                        *f = if inv { Zero } else { One };
                    } else {
                        record(ca)?;
                    }
                }
                _ => {}
            }
            Some(())
        };
        fold(&mut rgb.src, false)?;
        fold(&mut rgb.dst, false)?;
        fold(&mut alpha.src, true)?;
        fold(&mut alpha.dst, true)?;
        let const_u16 = scalar.map(|v| (v * 65280.0).round() as u16);
        Self::pack_fixed(rgb, alpha, const_u16)
    }

    fn pack_fixed(
        rgb: crate::blend::Channel,
        alpha: crate::blend::Channel,
        const_u16: Option<u16>,
    ) -> Option<Self> {
        let r = Self::fixed_channel(rgb)?;
        let a = Self::fixed_channel(alpha)?;
        let uses_c = ((r >> 8) & 7) == 7 || ((a >> 8) & 7) == 7;
        if uses_c {
            return Some(Self::FixedConst(r, a, const_u16?));
        }
        Some(match (r, a) {
            (0x122, 0x122) => Self::Replace,
            (0x503, 0x503) => Self::SrcAlpha,
            (0x503, 0xd32) => Self::SrcOver,
            (0xd32, 0xd32) => Self::Premultiplied,
            (0x932, 0x932) => Self::Additive,
            (0x523, 0x523) => Self::AdditiveAlpha,
            (0x523, 0x932) => Self::AdditiveOver,
            (0x503, 0x122) => Self::SrcAlphaOpaque,
            (0x932, 0x122) => Self::AdditiveOpaque,
            (0x122, 0x932) => Self::ReplaceAdditiveAlpha,
            _ => Self::Fixed(r, a),
        })
    }

    pub fn uses_src1(self) -> bool {
        matches!(self,Self::Arithmetic(a) if a.uses_src1())
    }
    /// True if a `BlendMode` samples destination alpha (fixed-function C = 6 or
    /// arithmetic `DstAlpha`/`OneMinusDstAlpha`/`SrcAlphaSaturate`), which
    /// requires implicit alpha = 1.0 on opaque XRGB/XBGR surfaces.
    pub fn reads_dst_alpha(self) -> bool {
        match self {
            Self::Fixed(r, a) | Self::FixedConst(r, a, _) => {
                ((r >> 8) & 7) == 6 || ((a >> 8) & 7) == 6
            }
            Self::Arithmetic(a) => a.reads_dst_alpha(),
            _ => false,
        }
    }
    /// Fold destination-alpha blend factors assuming an opaque target where
    /// destination alpha is identically `1.0` (`DstAlpha -> 1`,
    /// `OneMinusDstAlpha -> 0`, `SrcAlphaSaturate -> 0/1`).
    pub fn for_opaque_target(self) -> Self {
        let fold_fixed = |w: u16| -> u16 {
            if ((w >> 8) & 7) == 6 {
                // Replace C_DA (6) with C_ZERO (1) and toggle invert_c (bit 11):
                // Ad=1 -> 1-0=1, 1-Ad=0 -> 0.
                ((w & !0x0700) | 0x0100) ^ 0x0800
            } else {
                w
            }
        };
        match self {
            Self::Fixed(r, a) => Self::Fixed(fold_fixed(r), fold_fixed(a)),
            Self::FixedConst(r, a, c) => Self::FixedConst(fold_fixed(r), fold_fixed(a), c),
            Self::Arithmetic(a) if a.reads_dst_alpha() => {
                let folded = a.for_opaque_target();
                Self::from_channels_const(folded.rgb, folded.alpha, folded.constant)
                    .unwrap_or(Self::Arithmetic(folded))
            }
            other => other,
        }
    }
    /// What the blend unit has to have as its constant.
    pub fn unit_constant(self) -> Option<u16> {
        match self {
            Self::FixedConst(.., constant) => Some(constant),
            _ => None,
        }
    }
    fn equation(self, mask: u8) -> u32 {
        // A + B*C. The low 12 bits apply to RGB and the next 12 to A.
        // D + (S-D)*As and S + D*(1-As) differ for nonpremultiplied RGB.
        let (rgb, alpha) = match self {
            Self::Replace => (0x122, 0x122),
            Self::SrcAlpha => (0x503, 0x503),
            Self::SrcOver => (0x503, 0xd32),
            Self::Premultiplied => (0xd32, 0xd32),
            Self::Additive => (0x932, 0x932),
            Self::AdditiveAlpha => (0x523, 0x523),
            Self::AdditiveOver => (0x523, 0x932),
            Self::SrcAlphaOpaque => (0x503, 0x122),
            Self::AdditiveOpaque => (0x932, 0x122),
            Self::ReplaceAdditiveAlpha => (0x122, 0x932),
            Self::Fixed(rgb, alpha) | Self::FixedConst(rgb, alpha, _) => {
                (u32::from(rgb & 0x0fff), u32::from(alpha & 0x0fff))
            }
            Self::Logic(_) | Self::Arithmetic(_) | Self::Advanced(_) => return 0,
        };
        rgb | alpha << 12 | u32::from(mask) << 28
    }
}

/// Render-target memory conversion format for Bifrost v7 fixed-function blend descriptors.
/// Values match `v7.xml` `Pixel Format` indices and `Blend.sRGB` (bit 10).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TargetFormat {
    #[default]
    Rgba8,
    R8,
    Rg8,
    Srgb8Alpha8,
    Rg16Float,
    Rgba16Float,
    Rgb565,
    /// Red in the lowest ten bits, alpha in the two highest.
    Rgb10A2,
    /// Blue in the lowest five bits, alpha in the highest one.
    Bgr5A1,
    Raw(RawFormat),
}

/// Formats besides half floats that a tile holds as they are in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RawFormat {
    R8Uint,
    R8Sint,
    Rg8Uint,
    Rg8Sint,
    Rgba8Uint,
    Rgba8Sint,
    Rgb10A2Uint,
    R16Uint,
    R16Sint,
    R16Float,
    Rg16Uint,
    Rg16Sint,
    Rgba16Uint,
    Rgba16Sint,
    R11fG11fB10f,
    R32Uint,
    R32Sint,
    R32Float,
    Rg32Uint,
    Rg32Sint,
    Rg32Float,
    Rgba32Uint,
    Rgba32Sint,
    Rgba32Float,
    R8Snorm,
    Rg8Snorm,
    Rgba8Snorm,
    /// With memory for an alpha that nobody reads.
    Rgbx16Float,
    R16Unorm,
    Rg16Unorm,
    Rgba16Unorm,
    R16Snorm,
    Rg16Snorm,
    Rgba16Snorm,
}

/// The numbers that a target can have.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Range {
    All,
    /// From 0 to 1.
    Unsigned,
    /// From −1 to 1.
    Signed,
}

/// What a target holds that the blend unit can store, but neither blend nor
/// leave as it is in some channels. That takes a shader, for which
/// `ColorState::for_raw` makes the state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawColors {
    /// How many channels the target has at most.
    pub channels: u8,
    pub class: Class,
    /// Colors get these limits before they blend.
    pub range: Range,
}
impl RawColors {
    /// The channels that a draw with a color mask writes. Those that the tile
    /// does not have count as written if any other one is.
    pub const fn written(self, mask: u8) -> u8 {
        let own = (1 << self.channels) - 1;
        match mask & own {
            0 => 0,
            _ => mask & 15 | 15 & !own,
        }
    }
}

impl RawFormat {
    pub const ALL: [Self; 34] = [
        Self::R8Uint,
        Self::R8Sint,
        Self::Rg8Uint,
        Self::Rg8Sint,
        Self::Rgba8Uint,
        Self::Rgba8Sint,
        Self::Rgb10A2Uint,
        Self::R16Uint,
        Self::R16Sint,
        Self::R16Float,
        Self::Rg16Uint,
        Self::Rg16Sint,
        Self::Rgba16Uint,
        Self::Rgba16Sint,
        Self::R11fG11fB10f,
        Self::R32Uint,
        Self::R32Sint,
        Self::R32Float,
        Self::Rg32Uint,
        Self::Rg32Sint,
        Self::Rg32Float,
        Self::Rgba32Uint,
        Self::Rgba32Sint,
        Self::Rgba32Float,
        Self::R8Snorm,
        Self::Rg8Snorm,
        Self::Rgba8Snorm,
        Self::Rgbx16Float,
        Self::R16Unorm,
        Self::Rg16Unorm,
        Self::Rgba16Unorm,
        Self::R16Snorm,
        Self::Rg16Snorm,
        Self::Rgba16Snorm,
    ];

    /// The number of its channels, and how a texture has them.
    const fn layout(self) -> (u8, Pixel) {
        use crate::texel::Format as Texel;
        match self {
            Self::R8Uint => (1, Pixel::Texel(Texel::R8Uint)),
            Self::R8Sint => (1, Pixel::Texel(Texel::R8Sint)),
            Self::Rg8Uint => (2, Pixel::Texel(Texel::Rg8Uint)),
            Self::Rg8Sint => (2, Pixel::Texel(Texel::Rg8Sint)),
            Self::Rgba8Uint => (4, Pixel::Texel(Texel::Rgba8Uint)),
            Self::Rgba8Sint => (4, Pixel::Texel(Texel::Rgba8Sint)),
            Self::Rgb10A2Uint => (4, Pixel::Rgb10A2Uint),
            Self::R16Uint => (1, Pixel::Texel(Texel::R16Uint)),
            Self::R16Sint => (1, Pixel::Texel(Texel::R16Sint)),
            Self::R16Float => (1, Pixel::R16Float),
            Self::Rg16Uint => (2, Pixel::Texel(Texel::Rg16Uint)),
            Self::Rg16Sint => (2, Pixel::Texel(Texel::Rg16Sint)),
            Self::Rgba16Uint => (4, Pixel::Texel(Texel::Rgba16Uint)),
            Self::Rgba16Sint => (4, Pixel::Texel(Texel::Rgba16Sint)),
            Self::R11fG11fB10f => (3, Pixel::R11fG11fB10f),
            Self::R32Uint => (1, Pixel::Texel(Texel::R32Uint)),
            Self::R32Sint => (1, Pixel::Texel(Texel::R32Sint)),
            Self::R32Float => (1, Pixel::R32Float),
            Self::Rg32Uint => (2, Pixel::Texel(Texel::Rg32Uint)),
            Self::Rg32Sint => (2, Pixel::Texel(Texel::Rg32Sint)),
            Self::Rg32Float => (2, Pixel::Rg32Float),
            Self::Rgba32Uint => (4, Pixel::Texel(Texel::Rgba32Uint)),
            Self::Rgba32Sint => (4, Pixel::Texel(Texel::Rgba32Sint)),
            Self::Rgba32Float => (4, Pixel::Rgba32Float),
            Self::R8Snorm => (1, Pixel::R8Snorm),
            Self::Rg8Snorm => (2, Pixel::Rg8Snorm),
            Self::Rgba8Snorm => (4, Pixel::Rgba8Snorm),
            Self::Rgbx16Float => (3, Pixel::Rgbx16Float),
            Self::R16Unorm => (1, Pixel::R16Unorm),
            Self::Rg16Unorm => (2, Pixel::Rg16Unorm),
            Self::Rgba16Unorm => (4, Pixel::Rgba16Unorm),
            Self::R16Snorm => (1, Pixel::R16Snorm),
            Self::Rg16Snorm => (2, Pixel::Rg16Snorm),
            Self::Rgba16Snorm => (4, Pixel::Rgba16Snorm),
        }
    }
    pub const fn channels(self) -> u8 {
        self.layout().0
    }
    /// How a texture reads the same bytes.
    pub const fn texture(self) -> Pixel {
        self.layout().1
    }
    pub const fn class(self) -> Class {
        match self.texture() {
            Pixel::Texel(format) => format.class(),
            Pixel::Rgb10A2Uint => Class::Uint,
            _ => Class::Float,
        }
    }
    pub const fn range(self) -> Range {
        match self {
            Self::R16Unorm | Self::Rg16Unorm | Self::Rgba16Unorm => Range::Unsigned,
            Self::R8Snorm | Self::Rg8Snorm | Self::Rgba8Snorm => Range::Signed,
            Self::R16Snorm | Self::Rg16Snorm | Self::Rgba16Snorm => Range::Signed,
            _ => Range::All,
        }
    }
    pub const fn bytes(self) -> u32 {
        self.texture().block_bytes()
    }
    /// The bits of each channel, for a clear.
    pub(crate) const fn widths(self) -> [u8; 4] {
        match self {
            Self::Rgb10A2Uint => [10, 10, 10, 2],
            Self::R11fG11fB10f => [11, 11, 10, 0],
            Self::Rgbx16Float => [16; 4],
            _ => [(8 * self.bytes() / self.channels() as u32) as u8; 4],
        }
    }
}

impl TargetFormat {
    /// The numbers of the formats that are no `RawFormat`.
    const OTHERS: [Self; 9] = [
        Self::Rgba8,
        Self::R8,
        Self::Rg8,
        Self::Srgb8Alpha8,
        Self::Rg16Float,
        Self::Rgba16Float,
        Self::Rgb565,
        Self::Rgb10A2,
        Self::Bgr5A1,
    ];
    pub fn all() -> impl Iterator<Item = Self> {
        (0..Self::OTHERS.len() + RawFormat::ALL.len()).map(|n| Self::from_u8(n as u8))
    }
    pub const fn from_u8(v: u8) -> Self {
        let others = Self::OTHERS.len();
        let n = v as usize;
        if n < others {
            Self::OTHERS[n]
        } else if n - others < RawFormat::ALL.len() {
            Self::Raw(RawFormat::ALL[n - others])
        } else {
            Self::Rgba8
        }
    }
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Rgba8 => 0,
            Self::R8 => 1,
            Self::Rg8 => 2,
            Self::Srgb8Alpha8 => 3,
            Self::Rg16Float => 4,
            Self::Rgba16Float => 5,
            Self::Rgb565 => 6,
            Self::Rgb10A2 => 7,
            Self::Bgr5A1 => 8,
            Self::Raw(format) => 9 + format as u8,
        }
    }
    /// Whether it has more bits of a number than half floats.
    pub const fn has_wide_floats(self) -> bool {
        use RawFormat::*;
        matches!(
            self,
            Self::Raw(
                R32Float
                    | Rg32Float
                    | Rgba32Float
                    | R16Unorm
                    | Rg16Unorm
                    | Rgba16Unorm
                    | R16Snorm
                    | Rg16Snorm
                    | Rgba16Snorm
            )
        )
    }
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::R8 => 1,
            Self::Rg8 | Self::Rgb565 | Self::Bgr5A1 => 2,
            Self::Rgba16Float => 8,
            Self::Rgba8 | Self::Srgb8Alpha8 | Self::Rg16Float | Self::Rgb10A2 => 4,
            Self::Raw(format) => format.bytes(),
        }
    }
    /// What the tile holds if the blend unit can only store it.
    pub const fn raw(self) -> Option<RawColors> {
        let (channels, class, range) = match self {
            Self::Rg16Float => (2, Class::Float, Range::All),
            Self::Rgba16Float => (4, Class::Float, Range::All),
            Self::Raw(raw) => (raw.channels(), raw.class(), raw.range()),
            _ => return None,
        };
        Some(RawColors {
            channels,
            class,
            range,
        })
    }
    /// How a texture reads the same texels, and whether it decodes sRGB.
    pub const fn texture(self) -> (Pixel, bool) {
        let format = match self {
            Self::Rgba8 | Self::Srgb8Alpha8 => Pixel::Rgba8,
            Self::R8 => Pixel::R8Unorm,
            Self::Rg8 => Pixel::Rg8Unorm,
            Self::Rgb565 => Pixel::Rgb565,
            Self::Rgb10A2 => Pixel::Rgb10A2Unorm,
            Self::Bgr5A1 => Pixel::Bgr5A1,
            Self::Rg16Float => Pixel::Rg16Float,
            Self::Rgba16Float => Pixel::Rgba16Float,
            Self::Raw(format) => format.texture(),
        };
        (format, matches!(self, Self::Srgb8Alpha8))
    }
    /// What the registers hold that become a color.
    pub const fn class(self) -> Class {
        match self.raw() {
            Some(raw) => raw.class,
            None => Class::Float,
        }
    }
    /// The format in the tile and the one in memory, for a frame.
    pub const fn tile(self) -> (u32, u32) {
        match self {
            Self::Rgba8 | Self::Srgb8Alpha8 => (1, 19),
            Self::R8 => (1, 16),
            Self::Rg8 => (1, 17),
            Self::Rgb565 => (5, 21),
            Self::Rgb10A2 => (2, 24),
            Self::Bgr5A1 => (6, 28),
            Self::Rg16Float | Self::Rgba16Float | Self::Raw(_) => match self.bytes_per_pixel() {
                1 => (32, 0),
                2 => (33, 1),
                4 => (34, 3),
                8 => (35, 5),
                _ => (36, 7),
            },
        }
    }
    const fn blend_mem_format_and_srgb(self) -> (u32, u32) {
        match self {
            // R8, RG8, RGBA8 and SRGB8_ALPHA8 all use the R8G8B8A8 internal
            // tile-buffer layout (`RGBA8 TB` = 237); FBD Color Format converts
            // on writeback (`R8`=16, `R8G8`=17, `R8G8B8A8`=19).
            Self::Rgba8 | Self::R8 | Self::Rg8 => (237 << 12, 0),
            // Bifrost v7 (`pan_format.c` `BFMT_SRGB`): set both `Blend.sRGB` (word 0
            // bit 10) and `Internal Conversion.Memory Format` sRGB bit (word 3 bit 20)
            // so linear fragment outputs encode to sRGB into the tile buffer.
            Self::Srgb8Alpha8 => ((237 << 12) | (1 << 20), 1 << 10),
            // Bifrost v7 (`pan_format.c` `MALI_BLEND_PU_R5G6B5A0`): undithered
            // `R5G6B5_PU` (227) with `RGB1` swizzle (16) into `R5G6B5A0` TIB.
            Self::Rgb565 => ((227 << 12) | RGB1, 0),
            Self::Rgb10A2 => (238 << 12, 0),
            Self::Bgr5A1 => (225 << 12, 0),
            Self::Rg16Float => (207 << 12, 0),
            Self::Rgba16Float => (223 << 12, 0),
            // Without the order of the channels, like the ones above.
            Self::Raw(format) => (format.texture().number() << 12, 0),
        }
    }
    /// How four registers of 32 bits hold a color (`Register File Format`).
    const fn registers(self) -> u32 {
        let format = match self.class() {
            Class::Float => 1,
            Class::Sint => 2,
            Class::Uint => 3,
        };
        format << 24
    }
    /// How a blend shader reads and writes the tile, with four numbers of 32
    /// bits in registers.
    pub(crate) const fn tile_conversion(self) -> u32 {
        // Like the blend unit, a shader has to name all four components.
        self.blend_mem_format_and_srgb().0 & !0xff | self.registers()
    }
}

/// One per-attachment equation and the low four logical RGBA write bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColorState {
    pub blend: BlendMode,
    pub mask: u8,
}
impl Default for ColorState {
    fn default() -> Self {
        Self {
            blend: BlendMode::Replace,
            mask: 15,
        }
    }
}

const BLENDS: usize = FS + 64;
/// The mode of a target that a draw leaves alone.
const BLEND_OFF: u8 = 3;
/// `RGB Component Order` of a format without alpha.
const RGB1: u32 = 16;
const OFF: [u32; 4] = [0, 0, 3, 0];
const _: () =
    assert!(BLENDS + 16 * MAX_COLORS == 704 && MRT_TLS.is_multiple_of(64) && MRT_TLS + 32 <= 960);

impl ColorState {
    /// The state for a raw target. Everything but a draw that replaces all
    /// channels takes a shader. Integers never blend.
    pub fn for_raw(target: RawColors, blend: Option<Arithmetic>, mask: u8) -> Self {
        let blend = blend.filter(|_| target.class == Class::Float);
        let mut a = blend.unwrap_or(Arithmetic::REPLACE);
        if target.channels < 4 {
            a.alpha = Channel::REPLACE;
            // The alpha of the target is one. The factor of
            // `GL_SRC_ALPHA_SATURATE` is not always zero then, because the
            // alpha of the source can be negative.
            for factor in [&mut a.rgb.src, &mut a.rgb.dst] {
                *factor = match *factor {
                    Factor::DstAlpha => Factor::One,
                    Factor::OneMinusDstAlpha => Factor::Zero,
                    other => other,
                };
            }
        }
        a.constant = if a.uses_constant() {
            let [least, most] = match target.range {
                Range::All => [f32::MIN, f32::MAX],
                Range::Unsigned => [0., 1.],
                Range::Signed => [-1., 1.],
            };
            let limited = |bits| f32::from_bits(bits).clamp(least, most);
            a.constant.map(|bits| limited(bits).to_bits())
        } else {
            Default::default()
        };
        let mask = target.written(mask);
        let blend = if a == Arithmetic::REPLACE && matches!(mask, 0 | 15) {
            BlendMode::Replace
        } else {
            BlendMode::Arithmetic(a)
        };
        Self { blend, mask }
    }
    pub fn needs_shader(self) -> bool {
        self.mask != 0
            && matches!(
                self.blend,
                BlendMode::Logic(_) | BlendMode::Arithmetic(_) | BlendMode::Advanced(_)
            )
    }
    pub fn descriptor(self, target: u8, alpha_to_one: bool) -> Result<[u32; 4], Error> {
        self.linked(target, alpha_to_one, 0, None)
    }
    /// The descriptor for the first target.
    pub fn target_descriptor(self, format: TargetFormat) -> Result<[u32; 4], Error> {
        self.linked_target_format(0, false, 0, None, format)
    }
    /// The descriptor of an ordinary opaque draw to target 0, for a shader that
    /// returns its color in half floats.
    pub(crate) fn preload(fmt: TargetFormat) -> Result<[u32; 4], Error> {
        const REGISTER_F32: u32 = 1 << 24;
        let mut words = Self::default().linked_target_format(0, false, 0, None, fmt)?;
        words[3] &= !REGISTER_F32;
        Ok(words)
    }
    fn linked(
        self,
        target: u8,
        alpha_to_one: bool,
        fs: u64,
        link: Option<BlendLink>,
    ) -> Result<[u32; 4], Error> {
        self.linked_format(target, alpha_to_one, fs, link, false)
    }
    fn linked_format(
        self,
        target: u8,
        alpha_to_one: bool,
        fs: u64,
        link: Option<BlendLink>,
        rg16f: bool,
    ) -> Result<[u32; 4], Error> {
        let fmt = if rg16f {
            TargetFormat::Rg16Float
        } else {
            TargetFormat::Rgba8
        };
        self.linked_target_format(target, alpha_to_one, fs, link, fmt)
    }
    fn linked_target_format(
        self,
        target: u8,
        alpha_to_one: bool,
        fs: u64,
        link: Option<BlendLink>,
        fmt: TargetFormat,
    ) -> Result<[u32; 4], Error> {
        if self.needs_shader() != link.is_some() {
            return Err(Error::InvalidAddress);
        }
        if usize::from(target) >= MAX_COLORS || self.mask > 15 {
            return Err(Error::InvalidTarget);
        }
        if self.mask == 0 {
            return Ok(OFF);
        }
        if let Some(call) = link {
            call.validate(fs)?;
            if target != 0 && matches!(self.blend, BlendMode::Advanced(_)) {
                return Err(Error::InvalidTarget);
            }
            if let BlendMode::Arithmetic(eq) = self.blend {
                eq.validate(fmt.raw().is_some())?
            }
            // Shader mode shares the low bits of the return address (zero).
            // The shader performs both channel masking and quantization.
            return Ok([
                1 | (1 << 9) | (1 << 11) | (u32::from(alpha_to_one) << 8),
                0,
                call.return_pc as u32,
                call.pc as u32,
            ]);
        }
        // The tile color is always logical RGBA. Plane order is applied
        // only by the corresponding JS0 writeback descriptor.
        let mask = fmt.raw().map_or(self.mask, |raw| raw.written(self.mask));
        let load = self.blend != BlendMode::Replace || mask != 15;
        let (mut mem_fmt, srgb_bit) = fmt.blend_mem_format_and_srgb();
        if load && mem_fmt & 0xff == RGB1 {
            // Only an opaque draw may name this component order. The blend
            // unit drops the draw otherwise. Mesa uses RGBA here as well.
            mem_fmt &= !0xff;
        }
        let const_bits = u32::from(self.blend.unit_constant().unwrap_or(0)) << 16;
        Ok([
            const_bits
                | srgb_bit
                | (1 << 9)
                | (1 << 11)
                | (u32::from(alpha_to_one) << 8)
                | u32::from(load),
            self.blend.equation(mask),
            (u32::from(target) << 16) | (3 << 3) | if load { 2 } else { 1 },
            mem_fmt | fmt.registers(),
        ])
    }
}

fn fragment(b: &[u8; GEOMETRY_BYTES]) -> u64 {
    u64::from_le_bytes(b[FS..FS + 8].try_into().unwrap())
}
fn blends_with_formats(
    colors: &[Option<ColorState>],
    alpha_one: bool,
    fs: u64,
    links: &Links,
    formats: &[TargetFormat; MAX_COLORS],
) -> Result<[[u32; 4]; MAX_COLORS], Error> {
    if !(1..=MAX_COLORS).contains(&colors.len()) {
        return Err(Error::InvalidTarget);
    }
    let mut words = [OFF; MAX_COLORS];
    for (i, link) in links.iter().copied().enumerate() {
        match colors.get(i).copied().flatten() {
            Some(c) => {
                words[i] = c.linked_target_format(i as u8, alpha_one, fs, link, formats[i])?
            }
            None if link.is_some() => return Err(Error::InvalidTarget),
            None => (),
        }
    }
    // Whatever becomes of target 0, the blend unit takes the constant for all
    // targets from its descriptor.
    let drawn = colors.iter().flatten().filter(|c| c.mask != 0);
    let mut constants = drawn.filter_map(|c| c.blend.unit_constant());
    if let Some(constant) = constants.next() {
        if constants.any(|other| other != constant) {
            return Err(Error::InvalidUniform);
        }
        words[0][0] = words[0][0] & 0xffff | u32::from(constant) << 16;
    }
    Ok(words)
}
fn formats_from_rg16f_mask(rg16f_mask: u8) -> [TargetFormat; MAX_COLORS] {
    std::array::from_fn(|i| {
        if rg16f_mask & (1 << i) != 0 {
            TargetFormat::Rg16Float
        } else {
            TargetFormat::Rgba8
        }
    })
}

// A linked draw uses the separate push banks. Do not repurpose a fixed
// shader's live color pointer or accept an already patched stale record.
fn linked_base(
    b: &[u8; GEOMETRY_BYTES],
    tls: usize,
    scratch: Option<(crate::Scratch, u64)>,
) -> Result<u64, Error> {
    let field = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
    let base = field(120)
        .checked_sub(VS as u64)
        .ok_or(Error::InvalidAddress)?;
    end(base, GEOMETRY_BYTES as u64, 64)?;
    let pairs = |rsd: usize| (field(rsd + 48) >> 15) & 0x7f;
    if !(3..=32).contains(&pairs(VS)) || pairs(FS) > 32 {
        return Err(Error::InvalidUniform);
    }
    let fs_push = if pairs(FS) == 0 {
        0
    } else {
        base + FS_PUSH as u64
    };
    if field(376) != base + FS as u64
        || field(112) != base + VS_PUSH as u64
        || field(368) != fs_push
        || field(176) != base + tls as u64
        || field(432) != field(176)
    {
        return Err(Error::InvalidAddress);
    }
    let expected = if let Some((scratch, base)) = scratch {
        scratch.encode(base, 0)?
    } else {
        let mut empty = [0u8; 32];
        word(&mut empty, 4, 31);
        empty
    };
    if b[tls..tls + 32] != expected {
        return Err(Error::InvalidScratch);
    }
    Ok(base)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Compare {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthTest {
    pub compare: Compare,
    pub write: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum StencilOp {
    Keep,
    Replace,
    Zero,
    Invert,
    IncrementWrap,
    DecrementWrap,
    IncrementClamp,
    DecrementClamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StencilTest {
    pub compare: Compare,
    pub reference: u8,
    pub compare_mask: u8,
    pub write_mask: u8,
    pub fail: StencilOp,
    pub depth_fail: StencilOp,
    pub pass: StencilOp,
}

impl StencilTest {
    fn descriptor(self) -> u32 {
        u32::from(self.reference)
            | u32::from(self.compare_mask) << 8
            | (self.compare as u32) << 16
            | (self.fail as u32) << 19
            | (self.depth_fail as u32) << 22
            | (self.pass as u32) << 25
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterState {
    pub primitive: Primitive,
    /// Index of the source primitive in the application draw, before
    /// clipping or expansion into independent edge and point jobs.
    pub primitive_id: u32,
    /// Zero-based GL ordinal from the original direct draw. Never add
    /// a Vulkan base instance to this value.
    pub instance_id: u32,
    /// Raw signed attribute from this primitive's provoking vertex.
    /// Only a linked flat GL integer input consumes this value.
    pub flat_integer: Option<u32>,
    /// Frozen count for a size-only GL buffer sampler. No physical texel view.
    pub texel_extent: Option<u32>,
    /// Fixed point size or line width in pixels.
    pub primitive_size: f32,
    /// Select the VS size array for points. The VS may also write an
    /// unused size on other draws, which still need the backing storage.
    pub programmable_point_size: bool,
    /// GL-space point sprite origin before the framebuffer Y transform.
    pub point_coord_lower_left: bool,
    pub first_provoking: bool,
    /// Lines are rectangles, as Vulkan has them, and as all with several samples are. The
    /// others follow the diamonds of GL.
    pub rectangular_lines: bool,
    pub depth_bias: Option<DepthBias>,
    /// Window-space [x,y,width,height], with increasing y in storage order.
    pub viewport: Option<[i32; 4]>,
    /// Negate the viewport Y scale for top-origin presentation surfaces.
    /// Rectangle inputs and the viewport center remain in storage space.
    pub flip_y: bool,
    /// Winding after accounting for the orientation of the framebuffer.
    pub front_ccw: bool,
    pub cull_front: bool,
    pub cull_back: bool,
    pub scissor: Option<[i32; 4]>,
    pub depth_range: [f32; 2],
    pub blend: BlendMode,
    pub color_mask: u8,
    /// Per-draw coverage, independent of the color and stencil write masks.
    pub sample_mask: u16,
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
    pub multisample: bool,
    pub depth: Option<DepthTest>,
    pub stencil: Option<StencilTest>,
    /// Optional separate back-face stencil state; when `None`, mirrors `stencil`.
    pub stencil_back: Option<StencilTest>,
    /// Object-space Z of each vertex. Absent for the packed vec2 path.
    pub position_z: Option<[f32; 3]>,
    /// Homogeneous object-space W. An XYZ input expands with W = 1.
    pub position_w: Option<[f32; 3]>,
    /// For vec2 positions, UV occupies the zw lanes of the position fetch.
    /// With position_z set, it has a separate attribute index.
    pub uv: Option<[[f32; 2]; 3]>,
    /// Per-vertex RGBA, supplied in attribute slot two after XYZ and UV.
    pub colors: Option<[[f32; 4]; 3]>,
    /// Where the GPU counts the samples that pass, or zero. Only passes that
    /// draw everything as a whole look at it.
    pub counter: u64,
}
impl Default for RasterState {
    fn default() -> Self {
        Self {
            primitive: Primitive::Triangles,
            primitive_id: 0,
            instance_id: 0,
            flat_integer: None,
            texel_extent: None,
            primitive_size: 1.,
            programmable_point_size: false,
            point_coord_lower_left: false,
            first_provoking: false,
            rectangular_lines: false,
            depth_bias: None,
            viewport: None,
            flip_y: false,
            front_ccw: false,
            cull_front: false,
            cull_back: false,
            scissor: None,
            depth_range: [0., 1.],
            blend: BlendMode::Replace,
            color_mask: 15,
            sample_mask: u16::MAX,
            alpha_to_coverage: false,
            alpha_to_one: false,
            multisample: true,
            depth: None,
            stencil: None,
            stencil_back: None,
            position_z: None,
            position_w: None,
            uv: None,
            colors: None,
            counter: 0,
        }
    }
}

impl RasterState {
    /// Patch a fresh linked draw. Each entry corresponds to the same
    /// physical slot of MrtPass, including holes and disabled outputs.
    pub fn apply_mrt(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        size: [u32; 2],
        has_zs: bool,
        colors: &[Option<ColorState>],
    ) -> Result<(), Error> {
        self.apply_mrt_linked(b, size, has_zs, colors, &[None; 8])
    }
    pub fn apply_mrt_linked(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        size: [u32; 2],
        has_zs: bool,
        colors: &[Option<ColorState>],
        links: &Links,
    ) -> Result<(), Error> {
        self.apply_mrt_linked_formats(b, size, has_zs, colors, links, 0)
    }
    pub fn apply_mrt_linked_formats(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        size: [u32; 2],
        has_zs: bool,
        colors: &[Option<ColorState>],
        links: &Links,
        rg16f_mask: u8,
    ) -> Result<(), Error> {
        self.apply_mrt_linked_target_formats(
            b,
            size,
            has_zs,
            colors,
            links,
            &formats_from_rg16f_mask(rg16f_mask),
        )
    }
    pub fn apply_mrt_linked_target_formats(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        size: [u32; 2],
        has_zs: bool,
        colors: &[Option<ColorState>],
        links: &Links,
        formats: &[TargetFormat; MAX_COLORS],
    ) -> Result<(), Error> {
        let base = linked_base(b, TLS, None)?;
        let descriptors = blends_with_formats(
            colors,
            self.alpha_to_one && self.multisample && sample_pattern(b) == 2,
            fragment(b),
            links,
            formats,
        )?;
        self.apply_common(b, size, has_zs, links.iter().any(Option::is_some))?;
        // The two 64-byte aligned RSDs stay at offsets 448 and 512.
        // Their shared no-scratch TLS descriptor originally occupied RT4/5.
        b.copy_within(TLS..TLS + 32, MRT_TLS);
        double(b, 176, base + MRT_TLS as u64);
        double(b, 432, base + MRT_TLS as u64);
        for (i, value) in descriptors.as_flattened().iter().enumerate() {
            word(b, BLENDS + 4 * i, *value);
        }
        Ok(())
    }

    /// Validate before either JM submission. Chained draws use the first
    /// tiler context, so use this RSD's MSAA bit after validate_samples.
    pub fn validate_mrt(
        self,
        b: &[u8; GEOMETRY_BYTES],
        colors: &[Option<ColorState>],
    ) -> Result<(), Error> {
        self.validate_mrt_linked(b, colors, &[None; 8])
    }
    /// Validate the same external VS push relocation as
    /// `validate_primitive_with_push` before checking linked MRT state.
    pub fn validate_mrt_linked_with_push(
        self,
        b: &[u8; GEOMETRY_BYTES],
        colors: &[Option<ColorState>],
        links: &Links,
        vs_push: u64,
    ) -> Result<(), Error> {
        self.validate_mrt_linked_with_push_formats(b, colors, links, vs_push, 0)
    }
    pub fn validate_mrt_linked_with_push_formats(
        self,
        b: &[u8; GEOMETRY_BYTES],
        colors: &[Option<ColorState>],
        links: &Links,
        vs_push: u64,
        rg16f_mask: u8,
    ) -> Result<(), Error> {
        self.validate_mrt_linked_formats(
            &primitive::original_push(b, vs_push)?,
            colors,
            links,
            rg16f_mask,
        )
    }
    pub fn validate_mrt_linked(
        self,
        b: &[u8; GEOMETRY_BYTES],
        colors: &[Option<ColorState>],
        links: &Links,
    ) -> Result<(), Error> {
        self.validate_mrt_linked_formats(b, colors, links, 0)
    }
    pub fn validate_mrt_linked_formats(
        self,
        b: &[u8; GEOMETRY_BYTES],
        colors: &[Option<ColorState>],
        links: &Links,
        rg16f_mask: u8,
    ) -> Result<(), Error> {
        self.validate_mrt_storage(b, colors, links, rg16f_mask, None, None)
    }
    /// Validate both the optional external VS push and the exact fragment
    /// scratch descriptor against independently planned resources.
    pub fn validate_mrt_storage(
        self,
        b: &[u8; GEOMETRY_BYTES],
        colors: &[Option<ColorState>],
        links: &Links,
        rg16f_mask: u8,
        vs_push: Option<u64>,
        scratch: Option<(crate::Scratch, u64)>,
    ) -> Result<(), Error> {
        self.validate_mrt_storage_formats(
            b,
            colors,
            links,
            &formats_from_rg16f_mask(rg16f_mask),
            vs_push,
            scratch,
        )
    }
    pub fn validate_mrt_storage_formats(
        self,
        b: &[u8; GEOMETRY_BYTES],
        colors: &[Option<ColorState>],
        links: &Links,
        formats: &[TargetFormat; MAX_COLORS],
        vs_push: Option<u64>,
        scratch: Option<(crate::Scratch, u64)>,
    ) -> Result<(), Error> {
        let original;
        let b = if let Some(push) = vs_push {
            original = primitive::original_push(b, push)?;
            &original
        } else {
            b
        };
        linked_base(b, MRT_TLS, scratch)?;
        let descriptors = blends_with_formats(
            colors,
            self.alpha_to_one && self.multisample && b[546] & 1 != 0,
            fragment(b),
            links,
            formats,
        )?;
        for (i, expected) in descriptors.as_flattened().iter().enumerate() {
            let at = BLENDS + 4 * i;
            if b[at..at + 4] != expected.to_le_bytes() {
                return Err(Error::InvalidTarget);
            }
        }
        Ok(())
    }
    fn coverage(self, four: bool) -> (u32, bool) {
        if four && self.multisample {
            (
                (1 << 16) | u32::from(self.sample_mask),
                self.alpha_to_coverage,
            )
        } else {
            (0xffff, false)
        }
    }

    /// Verify a draw's RSD even when the chain owns only one tiler context.
    pub fn validate_samples(self, b: &[u8; GEOMETRY_BYTES], mode: SampleMode) -> Result<(), Error> {
        let get = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let (mask, alpha) = self.coverage(mode != SampleMode::Single);
        // MRT routes may disable slot zero. validate_mrt checks alpha
        // on every descriptor in that layout instead.
        let single = get(176).checked_sub(get(120)) == Some((TLS - VS) as u32);
        let alpha_one = self.alpha_to_one && self.multisample && mode != SampleMode::Single;
        let shader = (0..if single { 1 } else { MAX_COLORS }).any(|i| {
            let addr = BLENDS + 16 * i;
            get(addr) & (1 << 9) != 0 && get(addr + 8) & 3 == 0
        });
        let per_sample = shader && self.multisample && mode != SampleMode::Single;
        // The two write masks, stencil enable and both face descriptors
        // belong to the frozen draw, independently of forward pixel kill.
        let writes = self.stencil.map_or(0, |s| {
            let back = self.stencil_back.unwrap_or(s);
            (1 << 16) | u32::from(s.write_mask) | (u32::from(back.write_mask) << 8)
        });
        let stencil_f = self.stencil.map_or(0, StencilTest::descriptor);
        let stencil_b = self
            .stencil
            .map_or(0, |s| self.stencil_back.unwrap_or(s).descriptor());
        if get(544) & 0x7ffff != mask | (u32::from(per_sample) << 18)
            || get(560) & (1 << 13) != u32::from(per_sample) << 13
            || get(548) & 0x7ffff != writes | (u32::from(alpha) << 17)
            || get(552) != stencil_f
            || get(556) != stencil_b
            || alpha && (get(528) & (0x3f << 19)) != (0xf << 21)
            || single && get(BLENDS) & (1 << 8) != u32::from(alpha_one) << 8
        {
            return Err(Error::InvalidSamples);
        }
        Ok(())
    }
    /// Check the complete renderer word against immutable draw inputs.
    /// Depth restore emits Z/S from the shader and cannot be an application
    /// coverage-changing draw. Color restore uses ordinary fixed depth.
    pub fn validate_fragment_properties(
        &self,
        b: &[u8; GEOMETRY_BYTES],
        mode: SampleMode,
        discard: bool,
        depth_restore: bool,
    ) -> Result<(), Error> {
        self.validate_properties(
            b,
            mode,
            discard,
            depth_restore,
            false,
            FragmentConfig::default(),
        )
    }

    fn validate_properties(
        &self,
        b: &[u8; GEOMETRY_BYTES],
        mode: SampleMode,
        discard: bool,
        depth_restore: bool,
        helpers: bool,
        cfg: FragmentConfig,
    ) -> Result<(), Error> {
        let (_, alpha) = self.coverage(mode != SampleMode::Single);
        let expected = match (depth_restore, cfg.writes_depth, discard, alpha) {
            (true, _, false, false) => RESTORE_FRAGMENT,
            (true, _, _, _) => return Err(Error::InvalidJob),
            (false, true, true, _) => DEPTH_WRITE_FRAGMENT | COVERAGE,
            (false, true, false, _) => DEPTH_WRITE_FRAGMENT,
            (false, false, true, _) => FIXED_FRAGMENT | COVERAGE | FORCE_LATE,
            (false, false, false, true) => FIXED_FRAGMENT | FORCE_LATE,
            (false, false, false, false) => FIXED_FRAGMENT,
        };
        let mut expected = expected
            | (u32::from(self.point_origin_max_y()) << 27)
            | if helpers { QUAD_HELPERS } else { 0 }
            | (u32::from(cfg.wait_6) << 30)
            | (u32::from(cfg.wait_7) << 31);
        if cfg.fs_wide_regs {
            expected &= !(3 << 12);
        }
        if b[FS + 16..FS + 20] != expected.to_le_bytes() {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }

    /// Validate captured lanes before a streamed pass submits its first job.
    /// Z selects the independent RGBA32F fetch. The packed XYUV stream
    /// cannot also carry a homogeneous coordinate.
    pub fn validate_vertex_inputs(&self) -> Result<(), Error> {
        if self.uv.iter().flatten().flatten().any(|x| !x.is_finite())
            || self.position_z.iter().flatten().any(|x| !x.is_finite())
            || self.position_w.iter().flatten().any(|x| !x.is_finite())
            || self
                .colors
                .iter()
                .flatten()
                .flatten()
                .any(|x| !x.is_finite())
        {
            return Err(Error::InvalidTarget);
        }
        self.validate_vertex_lanes()
    }

    /// The part of `validate_vertex_inputs` that does not look at the values.
    pub fn validate_vertex_lanes(&self) -> Result<(), Error> {
        if self.position_w.is_some() && self.position_z.is_none()
            || self.colors.is_some() && (self.position_z.is_none() || self.uv.is_none())
        {
            return Err(Error::InvalidTarget);
        }
        Ok(())
    }

    /// A depth/stencil restore must export shader values after the
    /// fragment invocation, regardless of fixed-function early test state.
    pub fn depth_restore() -> Self {
        Self {
            color_mask: 0,
            depth: Some(DepthTest {
                compare: Compare::Always,
                write: true,
            }),
            stencil: Some(StencilTest {
                compare: Compare::Always,
                reference: 0,
                compare_mask: 255,
                write_mask: 255,
                fail: StencilOp::Replace,
                depth_fail: StencilOp::Replace,
                pass: StencilOp::Replace,
            }),
            ..Self::default()
        }
    }

    /// Depth-only restore state used when a pass keeps depth without reading
    /// stencil or writing depth/stencil. Leaves the stencil plane untouched.
    pub fn depth_only_restore() -> Self {
        Self {
            color_mask: 0,
            depth: Some(DepthTest {
                compare: Compare::Always,
                write: true,
            }),
            stencil: None,
            ..Self::default()
        }
    }

    /// Set these bits of the stencil wherever the shader leaves a fragment.
    pub fn stencil_restore(bits: u8) -> Self {
        Self {
            color_mask: 0,
            stencil: Some(StencilTest {
                compare: Compare::Always,
                reference: 255,
                compare_mask: 255,
                write_mask: bits,
                fail: StencilOp::Keep,
                depth_fail: StencilOp::Keep,
                pass: StencilOp::Replace,
            }),
            ..Self::default()
        }
    }

    pub fn apply_depth_restore(b: &mut [u8; GEOMETRY_BYTES]) {
        // Select depth and stencil emitted by the shader. Z/S updates
        // and pixel kill are both forced late, with no forward pixel kill.
        word(b, FS + 16, RESTORE_FRAGMENT);
    }
    /// Check fixed-function raster state without allocating geometry.
    /// Streamed submissions can check all draws before publishing a prefix.
    /// Attribute validity is checked separately by validate_vertex_inputs.
    pub fn validate_raster(&self, size: [u32; 2], has_zs: bool) -> Result<(), Error> {
        self.check_primitive()?;
        if size.iter().any(|x| !(1..=65536).contains(x))
            || self.depth_range.iter().any(|x| !(0.0..=1.0).contains(x))
            || self
                .viewport
                .is_some_and(|v| v[2..].iter().any(|n| !(0..=65536).contains(n)))
            || self.scissor.is_some_and(|r| r[2] < 0 || r[3] < 0)
        {
            return Err(Error::InvalidExtent);
        }
        if self.color_mask > 15 || (!has_zs && (self.depth.is_some() || self.stencil.is_some())) {
            return Err(Error::InvalidTarget);
        }
        Ok(())
    }

    /// Patch a fresh linked draw before job chaining. The framebuffer
    /// carries depth and stencil together when either test is enabled.
    pub fn apply(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        size: [u32; 2],
        has_zs: bool,
    ) -> Result<(), Error> {
        self.apply_linked(b, size, has_zs, &[None; 8])
    }
    fn single_target_format(
        self,
        b: &[u8; GEOMETRY_BYTES],
        four: bool,
        links: &Links,
        fmt: TargetFormat,
    ) -> Result<[u32; 4], Error> {
        if links[1..].iter().any(Option::is_some) {
            return Err(Error::InvalidTarget);
        }
        let color = ColorState {
            blend: self.blend,
            mask: self.color_mask,
        };
        let alpha_one = self.alpha_to_one && four && self.multisample;
        // Keep the pre-existing disabled single-target descriptor including
        // the conversion format. This path also serves internal Z/S passes.
        if self.color_mask == 0 && links[0].is_none() {
            let (mem_fmt, srgb_bit) = fmt.blend_mem_format_and_srgb();
            return Ok([
                srgb_bit | (1 << 9) | (1 << 11) | 1 | (u32::from(alpha_one) << 8),
                self.blend.equation(0),
                (3 << 3) | 3,
                mem_fmt | (1 << 24),
            ]);
        }
        color.linked_target_format(0, alpha_one, fragment(b), links[0], fmt)
    }
    pub fn apply_linked(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        size: [u32; 2],
        has_zs: bool,
        links: &Links,
    ) -> Result<(), Error> {
        self.apply_linked_target_format(b, size, has_zs, links, TargetFormat::Rgba8)
    }
    pub fn apply_linked_target_format(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        size: [u32; 2],
        has_zs: bool,
        links: &Links,
        fmt: TargetFormat,
    ) -> Result<(), Error> {
        let descriptor = self.single_target_format(b, sample_pattern(b) == 2, links, fmt)?;
        self.apply_common_opt(b, size, has_zs, links[0].is_some(), false)?;
        for (i, v) in descriptor.into_iter().enumerate() {
            word(b, BLENDS + 4 * i, v)
        }
        Ok(())
    }

    /// Variant of `apply_linked` for pre-validated packed draws that skips
    /// repeating `validate_raster` and `validate_vertex_inputs`.
    pub fn apply_linked_trusted(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        size: [u32; 2],
        has_zs: bool,
        links: &Links,
    ) -> Result<(), Error> {
        self.apply_linked_trusted_target_format(b, size, has_zs, links, TargetFormat::Rgba8)
    }

    pub fn apply_linked_trusted_target_format(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        size: [u32; 2],
        has_zs: bool,
        links: &Links,
        fmt: TargetFormat,
    ) -> Result<(), Error> {
        let descriptor = self.single_target_format(b, sample_pattern(b) == 2, links, fmt)?;
        self.apply_common_opt(b, size, has_zs, links[0].is_some(), true)?;
        for (i, v) in descriptor.into_iter().enumerate() {
            word(b, BLENDS + 4 * i, v)
        }
        Ok(())
    }

    /// Repoint a cloned single-target draw record to its own FS RSD at
    /// `dst_gpu + FS` and update only the fragment depth/stencil/blend/FPK words
    /// when cloning across depth, stencil, blend, color_mask, or FPK state changes.
    /// `fmt` is the format of the target this pass renders to.
    #[allow(clippy::too_many_arguments)]
    pub fn reapply_cloned_fs(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        dst_gpu: u64,
        discard: bool,
        fpk: ForwardPixels,
        helpers: bool,
        cfg: FragmentConfig,
        fmt: TargetFormat,
    ) -> Result<(), Error> {
        double(b, 376, dst_gpu + FS as u64);
        let desc = self.single_target_format(b, false, &[None; 8], fmt)?;
        for (i, v) in desc.into_iter().enumerate() {
            word(b, BLENDS + 4 * i, v);
        }
        let test = self.depth.unwrap_or(DepthTest {
            compare: Compare::Always,
            write: false,
        });
        word(
            b,
            FS + 32,
            CLIP_DEPTH | 0xffff | ((test.compare as u32) << 24) | (u32::from(test.write) << 27),
        );
        let mut stencil = 0u32;
        if let Some(s) = self.stencil {
            let back = self.stencil_back.unwrap_or(s);
            stencil |= u32::from(s.write_mask) | (u32::from(back.write_mask) << 8) | (1 << 16);
            word(b, FS + 40, s.descriptor());
            word(b, FS + 44, back.descriptor());
        } else {
            word(b, FS + 40, 0);
            word(b, FS + 44, 0);
        }
        word(b, FS + 36, stencil);
        let base_props = if discard {
            FIXED_FRAGMENT | COVERAGE | FORCE_LATE
        } else {
            FIXED_FRAGMENT
        };
        word(b, FS + 16, base_props);
        fpk.apply_shader_target_format(&self, b, helpers, fmt)?;
        if fpk != ForwardPixels::Disabled {
            let p = u32::from_le_bytes(b[FS + 16..FS + 20].try_into().unwrap());
            let patched = match fpk {
                ForwardPixels::Clear
                    if self.stencil.is_none()
                        && self.color_mask == 15
                        && self.scissor.is_none() =>
                {
                    (p & !(0x3f << 19)) | (1 << 19) | (1 << 20) | (2 << 21) | (2 << 23)
                }
                ForwardPixels::Replace | ForwardPixels::BeKilled
                    if self.depth.is_none() && self.stencil.is_none() =>
                {
                    (p & !(0xf << 21)) | (2 << 21) | (2 << 23)
                }
                _ => p,
            };
            if patched != p {
                word(b, FS + 16, patched);
            }
            if matches!(self.blend, BlendMode::Replace | BlendMode::SrcAlpha)
                && !self.alpha_to_coverage
            {
                let ms = u32::from_le_bytes(b[FS + 32..FS + 36].try_into().unwrap());
                word(b, FS + 32, ms | (3 << 22));
            }
        }
        cfg.apply(b);
        Ok(())
    }
    pub fn validate_linked(self, b: &[u8; GEOMETRY_BYTES], links: &Links) -> Result<(), Error> {
        self.validate_linked_with_config(b, links, FragmentConfig::default())
    }
    pub fn validate_linked_with_config(
        self,
        b: &[u8; GEOMETRY_BYTES],
        links: &Links,
        cfg: FragmentConfig,
    ) -> Result<(), Error> {
        self.validate_linked_with_config_target_format(b, links, cfg, TargetFormat::Rgba8)
    }
    pub fn validate_linked_with_config_target_format(
        self,
        b: &[u8; GEOMETRY_BYTES],
        links: &Links,
        cfg: FragmentConfig,
        fmt: TargetFormat,
    ) -> Result<(), Error> {
        let mut expected = self.single_target_format(b, b[546] & 1 != 0, links, fmt)?;
        if cfg.reads_tile && matches!(expected[2] & 3, 1 | 2) {
            expected[0] |= 1;
            if (expected[2] & 3) == 1 {
                expected[2] = (expected[2] & !3) | 2;
            }
        }
        if cfg.fp16_blend && matches!(expected[2] & 3, 1 | 2) {
            expected[3] &= !(7 << 24);
        }
        for (i, v) in expected.into_iter().enumerate() {
            let addr = BLENDS + 4 * i;
            if b[addr..addr + 4] != v.to_le_bytes() {
                return Err(Error::InvalidTarget);
            }
        }
        Ok(())
    }
    fn apply_common(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        size: [u32; 2],
        has_zs: bool,
        shader: bool,
    ) -> Result<(), Error> {
        self.apply_common_opt(b, size, has_zs, shader, false)
    }

    fn apply_common_opt(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        size: [u32; 2],
        has_zs: bool,
        shader: bool,
        trusted: bool,
    ) -> Result<(), Error> {
        if !trusted {
            self.validate_raster(size, has_zs)?;
            self.validate_vertex_inputs()?;
        }
        let four = match sample_pattern(b) {
            0 => false,
            2 => true,
            _ => return Err(Error::InvalidSamples),
        };
        if let Some(z) = self.position_z {
            bind_vertex_inputs(
                b,
                z,
                self.position_w.unwrap_or([1.; 3]),
                self.uv,
                self.colors,
            )?;
        } else if let Some(uv) = self.uv {
            for (i, [u, v]) in uv.into_iter().enumerate() {
                word(b, 968 + 16 * i, u.to_bits());
                word(b, 972 + 16 * i, v.to_bits());
            }
        }
        let test = self.depth.unwrap_or(DepthTest {
            compare: Compare::Always,
            write: false,
        });
        let (mut coverage, alpha) = self.coverage(four);
        // A tile read must see the invoking sample's ID, and only when
        // the application actually enabled multisampling.
        if shader && four && self.multisample {
            coverage |= 1 << 18;
            let preload = u32::from_le_bytes(b[560..564].try_into().unwrap());
            word(b, 560, preload | (1 << 13));
        }
        word(
            b,
            544,
            CLIP_DEPTH | coverage | (test.compare as u32) << 24 | u32::from(test.write) << 27,
        );
        let mut stencil = u32::from(alpha) << 17;
        if let Some(s) = self.stencil {
            let back = self.stencil_back.unwrap_or(s);
            stencil |= u32::from(s.write_mask) | (u32::from(back.write_mask) << 8) | (1 << 16);
            word(b, 552, s.descriptor());
            word(b, 556, back.descriptor());
        }
        word(b, 548, stencil);
        if alpha {
            // The shader's alpha determines final coverage. Defer both
            // kill and Z/S writes and disallow forward pixel kill.
            late_fragment(b, false);
        }
        self.patch_primitive(b, size, four && self.multisample)
    }
}

#[cfg(test)]
mod trusted_tests {
    use super::*;
    use crate::triangle::{Addresses, HEAP_BYTES, SampleMode, Stages, Triangle};

    #[test]
    fn all_targets_take_the_constant_of_the_first_one() {
        const FS: u64 = 0x0400_0000;
        let formats = [TargetFormat::Rgba8; MAX_COLORS];
        let state = |blend, mask| Some(ColorState { blend, mask });
        let by = |constant| BlendMode::FixedConst(0x722, 0x122, constant);
        let words = |colors: &[Option<ColorState>], links: &Links| {
            blends_with_formats(colors, false, FS, links, &formats)
        };
        let constant = |words: [[u32; 4]; MAX_COLORS]| words[0][0] >> 16;

        // It is there even if the first target is not blended or not drawn to.
        let none = Links::default();
        for first in [
            state(BlendMode::Replace, 15),
            state(BlendMode::Replace, 0),
            None,
        ] {
            let found = words(&[first, state(by(0x3fc0), 15)], &none).unwrap();
            assert_eq!(constant(found), 0x3fc0);
            let own = words(&[first, state(BlendMode::SrcAlpha, 15)], &none).unwrap();
            assert_eq!(found[0][0] & 0xffff, own[0][0]);
            assert_eq!(found[0][1..], own[0][1..]);
        }
        let by_shader = state(
            BlendMode::Arithmetic(crate::blend::Arithmetic::default()),
            15,
        );
        let mut links = none;
        links[0] = Some(BlendLink {
            pc: FS + 0x1000,
            return_pc: 0,
        });
        let found = words(&[by_shader, state(by(0x3fc0), 15)], &links).unwrap();
        assert_eq!(constant(found), 0x3fc0);

        // There is only one.
        let both = [state(by(0x3fc0), 15), state(by(0x7f80), 15)];
        assert_eq!(words(&both, &none), Err(Error::InvalidUniform));
        let hidden = [state(by(0x3fc0), 0), state(by(0x7f80), 15)];
        assert_eq!(constant(words(&hidden, &none).unwrap()), 0x7f80);
    }

    #[test]
    fn apply_linked_trusted_matches_apply_linked_bit_for_bit() {
        let tri = Triangle {
            size: [128, 96],
            stride: 512,
            points: [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]],
            color: [10, 20, 30, 255],
            clear: Default::default(),
        };
        let addrs = Addresses {
            geometry: 0x0200_0000,
            fragment: 0x0300_0000,
            code: 0x0400_0000,
            heap: 0x0500_0000,
            target: 0x0600_0000,
        };
        let code = [0u8; 256];
        let vpush = [1u32, 2, 3, 4, 5, 6];
        let fpush = [7u32, 8];
        let mut a = [0u8; GEOMETRY_BYTES];
        let mut b = [0u8; GEOMETRY_BYTES];
        for dst in [&mut a, &mut b] {
            tri.encode_linked_geometry_into(
                dst,
                addrs,
                0x209,
                Stages {
                    code: &code,
                    fragment_entry: 128,
                    vertex_push: &vpush,
                    fragment_push: &fpush,
                    varying: true,
                },
                SampleMode::Single,
                HEAP_BYTES,
                true,
            )
            .unwrap();
        }
        let state = RasterState {
            scissor: Some([8, 8, 64, 48]),
            blend: BlendMode::SrcAlpha,
            depth: Some(DepthTest {
                compare: Compare::LessEqual,
                write: true,
            }),
            ..Default::default()
        };
        state
            .apply_linked(&mut a, [128, 96], true, &[None; 8])
            .unwrap();
        state
            .apply_linked_trusted(&mut b, [128, 96], true, &[None; 8])
            .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn reapply_cloned_fs_with_stencil_matches_apply_linked_bit_for_bit() {
        let tri = Triangle {
            size: [128, 96],
            stride: 512,
            points: [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]],
            color: [10, 20, 30, 255],
            clear: Default::default(),
        };
        let addrs = Addresses {
            geometry: 0x0200_0000,
            fragment: 0x0300_0000,
            code: 0x0400_0000,
            heap: 0x0500_0000,
            target: 0x0600_0000,
        };
        let code = [0u8; 256];
        let vpush = [1u32, 2, 3, 4, 5, 6];
        let fpush = [7u32, 8];
        let st_a = StencilTest {
            compare: Compare::Equal,
            reference: 1,
            compare_mask: 0xff,
            write_mask: 0x0f,
            fail: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::Replace,
        };
        let st_b = StencilTest {
            compare: Compare::Always,
            reference: 2,
            compare_mask: 0x7f,
            write_mask: 0xff,
            fail: StencilOp::Zero,
            depth_fail: StencilOp::IncrementWrap,
            pass: StencilOp::Invert,
        };
        let states = [
            RasterState {
                blend: BlendMode::Replace,
                depth: Some(DepthTest {
                    compare: Compare::LessEqual,
                    write: true,
                }),
                stencil: None,
                ..Default::default()
            },
            RasterState {
                blend: BlendMode::SrcAlpha,
                depth: Some(DepthTest {
                    compare: Compare::Less,
                    write: false,
                }),
                stencil: Some(st_a),
                ..Default::default()
            },
            RasterState {
                blend: BlendMode::Replace,
                color_mask: 0b0111,
                depth: None,
                stencil: Some(st_b),
                ..Default::default()
            },
        ];
        let formats = [
            TargetFormat::Rgba8,
            TargetFormat::R8,
            TargetFormat::Rg8,
            TargetFormat::Srgb8Alpha8,
            TargetFormat::Rg16Float,
            TargetFormat::Rgba16Float,
            TargetFormat::Rgb565,
        ];
        for fmt in formats {
            for (src, dst) in states
                .iter()
                .flat_map(|a| states.iter().map(move |b| (*a, *b)))
            {
                let mut ref_buf = [0u8; GEOMETRY_BYTES];
                let mut cloned = [0u8; GEOMETRY_BYTES];
                for buf in [&mut ref_buf, &mut cloned] {
                    tri.encode_linked_geometry_into(
                        buf,
                        addrs,
                        0x209,
                        Stages {
                            code: &code,
                            fragment_entry: 128,
                            vertex_push: &vpush,
                            fragment_push: &fpush,
                            varying: true,
                        },
                        SampleMode::Single,
                        HEAP_BYTES,
                        true,
                    )
                    .unwrap();
                }
                let src_fpk = ForwardPixels::for_state(&src, false);
                src.apply_linked_trusted_target_format(
                    &mut cloned,
                    [128, 96],
                    true,
                    &[None; 8],
                    fmt,
                )
                .unwrap();
                src_fpk
                    .apply_shader_target_format(&src, &mut cloned, false, fmt)
                    .unwrap();

                let dst_fpk = ForwardPixels::for_state(&dst, false);
                dst.apply_linked_trusted_target_format(
                    &mut ref_buf,
                    [128, 96],
                    true,
                    &[None; 8],
                    fmt,
                )
                .unwrap();
                dst_fpk
                    .apply_shader_target_format(&dst, &mut ref_buf, false, fmt)
                    .unwrap();
                if dst_fpk != ForwardPixels::Disabled {
                    let p = u32::from_le_bytes(ref_buf[FS + 16..FS + 20].try_into().unwrap());
                    let patched = match dst_fpk {
                        ForwardPixels::Replace | ForwardPixels::BeKilled
                            if dst.depth.is_none() && dst.stencil.is_none() =>
                        {
                            (p & !(0xf << 21)) | (2 << 21) | (2 << 23)
                        }
                        _ => p,
                    };
                    if patched != p {
                        word(&mut ref_buf, FS + 16, patched);
                    }
                    if matches!(dst.blend, BlendMode::Replace | BlendMode::SrcAlpha) {
                        let ms = u32::from_le_bytes(ref_buf[FS + 32..FS + 36].try_into().unwrap());
                        word(&mut ref_buf, FS + 32, ms | (3 << 22));
                    }
                }

                dst.reapply_cloned_fs(
                    &mut cloned,
                    addrs.geometry,
                    false,
                    dst_fpk,
                    false,
                    FragmentConfig::default(),
                    fmt,
                )
                .unwrap();
                assert_eq!(cloned, ref_buf, "{fmt:?}");
                dst.validate_samples(&cloned, SampleMode::Single).unwrap();
            }
        }
    }

    #[test]
    fn only_an_opaque_draw_names_the_order_without_alpha() {
        let words = |blend, mask| {
            ColorState { blend, mask }
                .linked_target_format(0, false, 0, None, TargetFormat::Rgb565)
                .unwrap()
        };
        let memory = 227 << 12 | 1 << 24;
        assert_eq!(words(BlendMode::Replace, 15)[3], memory | RGB1);
        for (blend, mask) in [
            (BlendMode::SrcOver, 15),
            (BlendMode::Additive, 15),
            (BlendMode::SrcAlpha, 7),
            (BlendMode::Replace, 7),
        ] {
            assert_eq!(words(blend, mask)[3], memory, "{blend:?} {mask}");
        }
    }

    #[test]
    fn patch_vs_push_matches_apply_linked_window_words() {
        let tri = Triangle {
            size: [1024, 768],
            stride: 4096,
            points: [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]],
            color: [10, 20, 30, 255],
            clear: Default::default(),
        };
        let addrs = Addresses {
            geometry: 0x0200_0000,
            fragment: 0x0300_0000,
            code: 0x0400_0000,
            heap: 0x0500_0000,
            target: 0x0600_0000,
        };
        let code = [0u8; 256];
        let base_vpush = [
            512.0f32.to_bits(),
            512.0f32.to_bits(),
            384.0f32.to_bits(),
            384.0f32.to_bits(),
            0.5f32.to_bits(),
            0.5f32.to_bits(),
            0xdead_beef,
            0xcafe_babe,
        ];
        let fpush = [7u32, 8];
        let cases = [
            RasterState {
                flip_y: false,
                ..Default::default()
            },
            RasterState {
                flip_y: true,
                ..Default::default()
            },
            RasterState {
                flip_y: true,
                viewport: Some([120, 60, 640, 480]),
                depth_range: [0.25, 0.75],
                ..Default::default()
            },
            RasterState {
                flip_y: false,
                viewport: Some([0, 0, 512, 384]),
                scissor: Some([600, 0, 100, 100]),
                depth_range: [0.1, 0.9],
                ..Default::default()
            },
            RasterState {
                primitive: Primitive::Points,
                flip_y: true,
                scissor: Some([2000, 2000, 10, 10]),
                ..Default::default()
            },
        ];
        for state in cases {
            let mut geom = [0u8; GEOMETRY_BYTES];
            tri.encode_linked_geometry_into(
                &mut geom,
                addrs,
                0x209,
                Stages {
                    code: &code,
                    fragment_entry: 128,
                    vertex_push: &base_vpush,
                    fragment_push: &fpush,
                    varying: true,
                },
                SampleMode::Single,
                HEAP_BYTES,
                true,
            )
            .unwrap();
            state
                .apply_linked(&mut geom, tri.size, true, &[None; 8])
                .unwrap();

            let mut patched = base_vpush;
            state.patch_vs_push(&mut patched, tri.size);
            for slot in 0..base_vpush.len() {
                let got = u32::from_le_bytes(
                    geom[VS_PUSH + slot * 4..VS_PUSH + (slot + 1) * 4]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(patched[slot], got, "slot {slot} for state {state:?}");
            }
        }
    }
}
