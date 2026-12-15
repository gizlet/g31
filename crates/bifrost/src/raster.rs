//! V7 raster state for one opaque or blended triangle. Vertex transforms
//! and scissor use window coordinates. Render target format conversion is
//! deliberately separate from the tile-buffer blend.
use crate::{
    Error,
    triangle::{GEOMETRY_BYTES, SampleMode, VS_PUSH, bind_vertex_inputs, sample_pattern},
    word,
};
// In addition to primitive-level trivial reject, partially crossing
// triangles require per-fragment near/far discard. Fix both depth ranges.
pub(crate) const CLIP_DEPTH: u32 = (3 << 28) | (3 << 19);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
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
}

impl BlendMode {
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
        };
        rgb | alpha << 12 | u32::from(mask) << 28
    }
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
    pub multisample: bool,
    pub depth: Option<DepthTest>,
    pub stencil: Option<StencilTest>,
    /// Object-space Z of each vertex. Absent for the packed vec2 path.
    pub position_z: Option<[f32; 3]>,
    /// Homogeneous object-space W. An XYZ input expands with W = 1.
    pub position_w: Option<[f32; 3]>,
    /// For vec2 positions, UV occupies the zw lanes of the position fetch.
    /// With position_z set, it has a separate attribute index.
    pub uv: Option<[[f32; 2]; 3]>,
    /// Per-vertex RGBA, supplied in attribute slot two after XYZ and UV.
    pub colors: Option<[[f32; 4]; 3]>,
}
impl Default for RasterState {
    fn default() -> Self {
        Self {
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
            multisample: true,
            depth: None,
            stencil: None,
            position_z: None,
            position_w: None,
            uv: None,
            colors: None,
        }
    }
}

impl RasterState {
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
        if get(544) & 0x7ffff != mask
            || get(548) & (3 << 17) != u32::from(alpha) << 17
            || alpha && (get(528) & (0x3f << 19)) != (0xf << 21)
        {
            return Err(Error::InvalidSamples);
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
            || self.position_w.is_some() && self.position_z.is_none()
            || self
                .colors
                .iter()
                .flatten()
                .flatten()
                .any(|x| !x.is_finite())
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

    pub fn apply_depth_restore(b: &mut [u8; GEOMETRY_BYTES]) {
        // Select depth and stencil emitted by the shader. Z/S updates
        // and pixel kill are both forced late, with no forward pixel kill.
        word(
            b,
            528,
            (3 << 8) | (2 << 12) | (3 << 21) | (3 << 23) | (1 << 28),
        );
    }
    /// Patch a fresh linked draw before job chaining. The framebuffer
    /// carries depth and stencil together when either test is enabled.
    pub fn apply(
        self,
        b: &mut [u8; GEOMETRY_BYTES],
        size: [u32; 2],
        has_zs: bool,
    ) -> Result<(), Error> {
        if size.iter().any(|x| !(1..=65536).contains(x))
            || self.depth_range.iter().any(|x| !(0.0..=1.0).contains(x))
        {
            return Err(Error::InvalidExtent);
        }
        if self.color_mask > 15 || (!has_zs && (self.depth.is_some() || self.stencil.is_some())) {
            return Err(Error::InvalidTarget);
        }
        self.validate_vertex_inputs()?;
        let four = match sample_pattern(b) {
            0 => false,
            2 => true,
            _ => return Err(Error::InvalidSamples),
        };
        let full = [0, 0, size[0] as i32, size[1] as i32];
        let vp = self.viewport.unwrap_or(full);
        let sc = self.scissor.unwrap_or(full);
        if vp[2..].iter().any(|n| !(0..=65536).contains(n)) || sc[2..].iter().any(|n| *n < 0) {
            return Err(Error::InvalidExtent);
        }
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
        let mut lo = 0u32;
        let mut hi = 0u32;
        let mut culled = false;
        for i in 0..2 {
            let min = vp[i].max(sc[i]).max(0);
            let max = vp[i]
                .saturating_add(vp[i + 2])
                .min(sc[i].saturating_add(sc[i + 2]))
                .min(full[i + 2]);
            if min >= max {
                culled = true;
            } else {
                lo |= (min as u32) << (i * 16);
                hi |= ((max - 1) as u32) << (i * 16);
            }
            let scale = vp[i + 2] as f32 * 0.5;
            let signed_scale = if i == 1 && self.flip_y { -scale } else { scale };
            word(b, VS_PUSH + i * 8, signed_scale.to_bits());
            word(b, VS_PUSH + i * 8 + 4, (vp[i] as f32 + scale).to_bits());
        }
        // Tiler DRAW flags, including the descriptor's existing draw mode.
        // An empty scissor must suppress both faces, even when GL culling
        // is disabled. Never encode a wrapped zero-width scissor.
        b[320] = (b[320] & !0xe0)
            | (u8::from(self.front_ccw) << 5)
            | (u8::from(self.cull_front || culled) << 6)
            | (u8::from(self.cull_back || culled) << 7);
        if culled {
            lo = 0;
            hi = 0;
        }
        word(b, 728, lo);
        word(b, 732, hi);
        let [near, far] = self.depth_range;
        word(b, VS_PUSH + 16, ((far - near) * 0.5).to_bits());
        word(b, VS_PUSH + 20, ((near + far) * 0.5).to_bits());
        word(b, 720, near.min(far).to_bits());
        word(b, 724, near.max(far).to_bits());

        let test = self.depth.unwrap_or(DepthTest {
            compare: Compare::Always,
            write: false,
        });
        let (coverage, alpha) = self.coverage(four);
        word(
            b,
            544,
            CLIP_DEPTH | coverage | (test.compare as u32) << 24 | u32::from(test.write) << 27,
        );
        let mut stencil = u32::from(alpha) << 17;
        if let Some(s) = self.stencil {
            stencil |= (u32::from(s.write_mask) * 0x101) | (1 << 16);
            word(b, 552, s.descriptor());
            word(b, 556, s.descriptor());
        }
        word(b, 548, stencil);
        if alpha {
            // The shader's alpha determines final coverage. Defer both
            // kill and Z/S writes and disallow forward pixel kill.
            let properties = u32::from_le_bytes(b[528..532].try_into().unwrap());
            word(b, 528, (properties & !(0x3f << 19)) | (0xf << 21));
        }
        let load = self.blend != BlendMode::Replace || self.color_mask != 15;
        let mode = if self.color_mask == 0 {
            3
        } else if load {
            2
        } else {
            1
        };
        word(b, 576, (1 << 9) | (1 << 11) | u32::from(load));
        word(b, 580, self.blend.equation(self.color_mask));
        word(b, 584, (3 << 3) | mode);
        Ok(())
    }
}
