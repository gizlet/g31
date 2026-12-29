//! v7 RENDERER_PROPERTIES bits 19 and 20 describe two independent
//! permissions. Bits 21 to 24 say when the depth and stencil test may stop a
//! fragment and when its values are stored.
use super::*;
use crate::occlusion::{DRAW, MASK, POINTER};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardPixels {
    Disabled,
    /// Pure unconditional replace without depth/stencil test. Both incoming
    /// and outgoing pixels can be elided by hardware.
    Replace,
    /// Opaque depth-tested draw (full RGBA replace, no stencil). On Bifrost v7
    /// hardware early-Z gates FPK so both kill and be-killed are safe.
    OpaqueDepth,
    /// Pure fragment shader with fixed-function blend, stencil or a partial
    /// color mask: cannot kill earlier pixels, but can be killed by a later
    /// opaque or clear draw.
    BeKilled,
    /// Pure fragment shader that may discard. It can be killed like the one
    /// above. Its test runs first unless the draw stores depth or stencil.
    Discard,
    /// A full color clear can overwrite earlier pure pixels. Its own
    /// fixed-function depth/stencil writes must always take place.
    Clear,
}
impl ForwardPixels {
    /// The caller must separately establish the shader's purity, exact
    /// target routing, absence of queries and provenance of clear records.
    pub fn for_state(s: &RasterState, clear: bool) -> Self {
        // Without any color the descriptor has a form of its own.
        if s.primitive != Primitive::Triangles
            || !(1..=15).contains(&s.color_mask)
            || s.sample_mask != u16::MAX
            || s.alpha_to_one
            || s.alpha_to_coverage
            || s.programmable_point_size
            || s.depth_bias.is_some()
        {
            return Self::Disabled;
        }
        if !clear {
            let color = ColorState {
                blend: s.blend,
                mask: s.color_mask,
            };
            return if color.needs_shader() {
                Self::Disabled
            } else if color != ColorState::default() || s.stencil.is_some() {
                Self::BeKilled
            } else if s.depth.is_some() {
                Self::OpaqueDepth
            } else {
                Self::Replace
            };
        }
        if s.color_mask != 15
            || s.blend != BlendMode::Replace
            || s.scissor.is_some()
            || s.viewport.is_some()
            || s.cull_front
            || s.cull_back
            || s.depth.is_some_and(|z| {
                z.compare != Compare::Always || !z.write || s.depth_range[0] != s.depth_range[1]
            })
            || s.stencil.is_some_and(|t| {
                t.compare != Compare::Always
                    || t.compare_mask != 255
                    || t.write_mask != 255
                    || t.pass != StencilOp::Replace
                    || t.fail != StencilOp::Keep
                    || t.depth_fail != StencilOp::Keep
                    || s.stencil_back.is_some_and(|back| back != t)
            })
        {
            return Self::Disabled;
        }
        Self::Clear
    }
    /// Like `for_state`, for a draw whose shader may discard.
    pub fn for_discard(s: &RasterState) -> Self {
        match Self::for_state(s, false) {
            Self::Disabled => Self::Disabled,
            _ => Self::Discard,
        }
    }
    /// The renderer properties that belong to this policy.
    fn properties(self, s: &RasterState) -> u32 {
        FIXED_FRAGMENT
            | match self {
                Self::Disabled => 0,
                Self::Replace | Self::OpaqueDepth => 3 << 19,
                Self::BeKilled => 1 << 20,
                Self::Clear => 1 << 19,
                // What it stores has to wait for the shader. An early test
                // would then wait for every earlier fragment of its pixel.
                // On a G31 that cost terrain with cut-outs a third of its
                // speed, so the test comes late as well.
                Self::Discard => {
                    COVERAGE
                        | (1 << 20)
                        | if s.stencil.is_some() || s.depth.is_some_and(|z| z.write) {
                            FORCE_LATE
                        } else if s.depth.is_some() {
                            0
                        } else {
                            // Every fragment passes, in any order.
                            WEAK_EARLY
                        }
                }
            }
    }
    // Verify every field used to authorize this optimization, including
    // fixed Z/S state, disabled counters, coverage and destination reads.
    fn check(
        self,
        s: &RasterState,
        b: &[u8; GEOMETRY_BYTES],
        fp16_blend: bool,
        fmt: TargetFormat,
    ) -> Result<(), Error> {
        let get = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let mut expected_blend = match self {
            Self::BeKilled | Self::Discard => ColorState {
                blend: s.blend,
                mask: s.color_mask,
            }
            .linked_target_format(0, false, 0, None, fmt)?,
            _ => ColorState::default().linked_target_format(0, false, 0, None, fmt)?,
        };
        if fp16_blend && matches!(expected_blend[2] & 3, 1 | 2) {
            expected_blend[3] &= !(7 << 24);
        }
        let test = s.depth.unwrap_or(DepthTest {
            compare: Compare::Always,
            write: false,
        });
        let depth =
            CLIP_DEPTH | 0xffff | ((test.compare as u32) << 24) | (u32::from(test.write) << 27);
        // The back face has its own write mask and descriptor, and follows
        // the front face when the draw does not separate them.
        let mask = s.stencil.map_or(0, |front| {
            let back = s.stencil_back.unwrap_or(front);
            (1 << 16) | u32::from(front.write_mask) | (u32::from(back.write_mask) << 8)
        });
        let stencil_f = s.stencil.map_or(0, StencilTest::descriptor);
        let stencil_b = s
            .stencil
            .map_or(0, |front| s.stencil_back.unwrap_or(front).descriptor());
        let policy = match self {
            Self::Discard => Self::for_discard(s),
            _ => Self::for_state(s, self == Self::Clear),
        };
        if self != policy
            || sample_pattern(b) != 0
            || get(DRAW) & MASK != 0
            || b[POINTER..POINTER + 8] != [0; 8]
            || get(FS + 32) != depth
            || get(FS + 36) != mask
            || get(FS + 40) != stencil_f
            || get(FS + 44) != stencil_b
            || get(FS + 48) & (1 << 13) != 0
            || expected_blend
                .iter()
                .enumerate()
                .any(|(i, &expected)| get(BLENDS + 4 * i) != expected)
        {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }
    pub fn apply(self, s: &RasterState, b: &mut [u8; GEOMETRY_BYTES]) -> Result<(), Error> {
        self.apply_target_format(s, b, TargetFormat::Rgba8)
    }
    pub fn apply_target_format(
        self,
        s: &RasterState,
        b: &mut [u8; GEOMETRY_BYTES],
        fmt: TargetFormat,
    ) -> Result<(), Error> {
        if self == Self::Disabled {
            return Ok(());
        }
        self.check(s, b, false, fmt)?;
        let before = match self {
            Self::Discard => FIXED_FRAGMENT | COVERAGE | FORCE_LATE,
            _ => FIXED_FRAGMENT,
        };
        if b[FS + 16..FS + 20] != before.to_le_bytes() {
            return Err(Error::InvalidJob);
        }
        word(b, FS + 16, self.properties(s));
        Ok(())
    }
    /// Apply the shader's derivative requirement after all coverage and
    /// depth decisions, even for passes with no forward kill permissions.
    pub fn apply_shader(
        self,
        s: &RasterState,
        b: &mut [u8; GEOMETRY_BYTES],
        helpers: bool,
    ) -> Result<(), Error> {
        self.apply_shader_target_format(s, b, helpers, TargetFormat::Rgba8)
    }
    pub fn apply_shader_target_format(
        self,
        s: &RasterState,
        b: &mut [u8; GEOMETRY_BYTES],
        helpers: bool,
        fmt: TargetFormat,
    ) -> Result<(), Error> {
        self.apply_target_format(s, b, fmt)?;
        if helpers {
            let p = u32::from_le_bytes(b[FS + 16..FS + 20].try_into().unwrap());
            word(b, FS + 16, p | QUAD_HELPERS);
        }
        Ok(())
    }
    /// Recompute the complete word from the frozen policy. Generic
    /// validation continues to require both permissions to be clear.
    pub fn validate(
        self,
        s: &RasterState,
        b: &[u8; GEOMETRY_BYTES],
        mode: SampleMode,
        discard: bool,
        restore: bool,
    ) -> Result<(), Error> {
        self.validate_shader(s, b, mode, discard, restore, false)
    }

    /// Require the exact helper mode of the linked program as well as
    /// the independently selected forward permissions.
    pub fn validate_shader(
        self,
        s: &RasterState,
        b: &[u8; GEOMETRY_BYTES],
        mode: SampleMode,
        discard: bool,
        restore: bool,
        helpers: bool,
    ) -> Result<(), Error> {
        self.validate_shader_with_config(
            s,
            b,
            mode,
            discard,
            restore,
            helpers,
            FragmentConfig::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn validate_shader_with_config(
        self,
        s: &RasterState,
        b: &[u8; GEOMETRY_BYTES],
        mode: SampleMode,
        discard: bool,
        restore: bool,
        helpers: bool,
        cfg: FragmentConfig,
    ) -> Result<(), Error> {
        self.validate_shader_with_config_target_format(
            s,
            b,
            mode,
            discard,
            restore,
            helpers,
            cfg,
            TargetFormat::Rgba8,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn validate_shader_with_config_target_format(
        self,
        s: &RasterState,
        b: &[u8; GEOMETRY_BYTES],
        mode: SampleMode,
        discard: bool,
        restore: bool,
        helpers: bool,
        cfg: FragmentConfig,
        fmt: TargetFormat,
    ) -> Result<(), Error> {
        if self == Self::Disabled {
            return s.validate_properties(b, mode, discard, restore, helpers, cfg);
        }
        let mut expected = self.properties(s)
            | if helpers { QUAD_HELPERS } else { 0 }
            | (u32::from(cfg.wait_6) << 30)
            | (u32::from(cfg.wait_7) << 31);
        if cfg.fs_wide_regs {
            expected &= !(3 << 12);
        }
        if mode != SampleMode::Single
            || discard != (self == Self::Discard)
            || restore
            || b[FS + 16..FS + 20] != expected.to_le_bytes()
        {
            return Err(Error::InvalidJob);
        }
        self.check(s, b, cfg.fp16_blend, fmt)
    }
}
