//! State is captured at draw time. Only the final target extent and orientation
//! are needed to convert GL's lower-left rectangles to storage coordinates.
use super::{
    dispatch::{current, within},
    objects::*,
    queries::Answer,
};
use g31_linux::{
    Advanced, Arithmetic, BlendMode, Channel, ColorState, Compare, DepthTest, Equation, Factor,
    LogicOp, Range, RasterState, RawColors, StencilOp, StencilTest, TargetFormat, TexelClass,
};
use std::{ffi::c_void, ptr::null};

const INVALID_ENUM: u32 = 0x500;
const BLEND: u32 = 0x0be2;
const SCISSOR: u32 = 0x0c11;
const DEPTH: u32 = 0x0b71;
const STENCIL: u32 = 0x0b90;
pub(super) const DITHER: u32 = 0x0bd0;
const COHERENT: u32 = 0x9285;
const CULL: u32 = 0x0b44;
const FRONT: u32 = 0x0404;
const BACK: u32 = 0x0405;
const BOTH: u32 = 0x0408;
const CW: u32 = 0x0900;
const CCW: u32 = 0x0901;
const LOGIC: u32 = 0xbf2;

mod indexed;
pub(super) mod primitive;
pub(super) use indexed::ColorUpdate;
#[derive(Clone, Copy, PartialEq)]
struct Color {
    blend: bool,
    advanced: Option<Advanced>,
    rgb: Channel,
    alpha: Channel,
    mask: u8,
}
/// What the targets of a draw hold, one bit for each. Slots without a target
/// are like the first one that has a target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Targets {
    /// Colors without alpha. Blending reads one in its place.
    pub opaque: u8,
    /// Floats and integers. The blend unit can only store them, so a shader
    /// blends them or leaves some of their channels as they are.
    pub raw: u8,
    /// Integers, which do not blend.
    pub integers: u8,
    /// No blue either.
    pub narrow: u8,
    /// Floats of 32 bits, for which a program has to keep all bits of its
    /// colors.
    pub wide: u8,
    /// Numbers from −1 to 1.
    pub signed: u8,
    /// Numbers from 0 to 1 that the blend unit does not know.
    pub unsigned: u8,
}
impl Targets {
    /// Whether all are alike.
    fn uniform(self) -> bool {
        let floats = [self.wide, self.signed, self.unsigned];
        let all = [self.opaque, self.raw, self.integers, self.narrow];
        let mut bits = all.iter().chain(&floats);
        bits.all(|bits| matches!(bits, 0 | &u8::MAX))
    }
    /// Add the target with this number.
    pub fn insert(&mut self, i: usize, format: TargetFormat, opaque: bool) {
        self.opaque |= u8::from(opaque) << i;
        if let Some(raw) = format.raw() {
            self.raw |= 1 << i;
            self.integers |= u8::from(raw.class != TexelClass::Float) << i;
            self.narrow |= u8::from(raw.channels < 3) << i;
            self.wide |= u8::from(format.has_wide_floats()) << i;
            self.signed |= u8::from(raw.range == Range::Signed) << i;
            self.unsigned |= u8::from(raw.range == Range::Unsigned) << i;
        }
    }
    /// The same for the slots of a draw.
    pub fn routed(self, route: impl Fn(u8) -> u8) -> Self {
        Self {
            opaque: route(self.opaque),
            raw: route(self.raw),
            integers: route(self.integers),
            narrow: route(self.narrow),
            wide: route(self.wide),
            signed: route(self.signed),
            unsigned: route(self.unsigned),
        }
    }
    /// What a blend shader has to know about a target. A single channel is as
    /// good as two here.
    fn raw_colors(self, i: usize) -> Option<RawColors> {
        let has = |bits: u8| bits >> i & 1 != 0;
        has(self.raw).then(|| RawColors {
            channels: match (has(self.narrow), has(self.opaque)) {
                (true, _) => 2,
                (_, true) => 3,
                _ => 4,
            },
            class: if has(self.integers) {
                TexelClass::Uint
            } else {
                TexelClass::Float
            },
            range: match (has(self.signed), has(self.unsigned)) {
                (true, _) => Range::Signed,
                (_, true) => Range::Unsigned,
                _ => Range::All,
            },
        })
    }
}
impl Color {
    fn resolve(self, logic: Option<LogicOp>, constant: [u32; 4]) -> BlendMode {
        if let Some(op) = logic {
            return if op == LogicOp::Copy {
                BlendMode::Replace
            } else {
                BlendMode::Logic(op)
            };
        }
        if !self.blend {
            return BlendMode::Replace;
        }
        if let Some(mode) = self.advanced {
            return BlendMode::Advanced(mode);
        }
        // Map any channel pair representable in Bifrost v7's native A+B*C
        // fixed-function blender (including scalar ConstantColor/ConstantAlpha);
        // keep all others in full-precision blend shaders.
        if let Some(mode) = BlendMode::from_channels_const(self.rgb, self.alpha, constant) {
            return mode;
        }
        BlendMode::Arithmetic(self.arithmetic(constant))
    }
    fn for_opaque_target(self) -> Self {
        Self {
            rgb: self.rgb.for_opaque_target(false),
            alpha: self.alpha.for_opaque_target(true),
            ..self
        }
    }
    fn arithmetic(self, constant: [u32; 4]) -> Arithmetic {
        Arithmetic {
            rgb: self.rgb,
            alpha: self.alpha,
            constant,
        }
    }
    /// The same for a raw target.
    fn resolve_raw(
        self,
        logic: Option<LogicOp>,
        constant: [f32; 4],
        target: RawColors,
    ) -> BlendMode {
        // Logic operations do nothing to floats and turn blending off.
        let blend = self.blend && logic.is_none() && target.class == TexelClass::Float;
        if let Some(mode) = self.advanced.filter(|_| blend) {
            return BlendMode::Advanced(mode);
        }
        let blend = blend.then(|| self.arithmetic(constant.map(f32::to_bits)));
        ColorState::for_raw(target, blend, self.mask).blend
    }
}
#[derive(Clone, PartialEq)]
pub(super) struct State {
    shape: primitive::Shape,
    pub samples: super::framebuffer::samples::Coverage,
    viewport: Option<[i32; 4]>,
    clip: Option<[i32; 4]>,
    // Current normalized color attachments preserve all eight tile bits
    // per channel. Retain the GL enable without changing quantization.
    dither: bool,
    /// A hint for the blend equations that need what the target has. They always see all
    /// draws in front of theirs.
    coherent: bool,
    cull: bool,
    face: u32,
    winding: u32,
    scissor: bool,
    blend_mask: u8,
    uniform_color_slots: bool,
    single_slot_routed: bool,
    uniform_blend: bool,
    blend_dirty: bool,
    fp32_blend: bool,
    dual_src_blend: bool,
    advanced_blend_any: bool,
    slot0_mode: BlendMode,
    color0: Color,
    colors_rest: Option<Box<[Color; 7]>>,
    targets: Targets,
    /// Only targets with floats take it as it is.
    pub blend_color: [f32; 4],
    logic: LogicOp,
    logic_enabled: bool,
    depth: bool,
    depth_test: DepthTest,
    range: [f32; 2],
    clear_depth: f32,
    stencil: bool,
    stencil_test: StencilTest,
    stencil_back: StencilTest,
    clear_stencil: u8,
}
/// The state of a draw. Several draws share it.
pub(super) struct Captured {
    state: State,
    /// Only passes with several targets and expanded draws need all of them.
    blends: std::sync::OnceLock<Box<[BlendMode; 8]>>,
}
impl Captured {
    pub fn all_blends(&self) -> &[BlendMode; 8] {
        self.blends.get_or_init(|| Box::new(self.state.blends()))
    }
}
impl std::ops::Deref for Captured {
    type Target = State;
    #[inline]
    fn deref(&self) -> &State {
        &self.state
    }
}
impl State {
    /// Different for most states that a program switches between.
    pub(super) fn hash(&self) -> usize {
        let flags = [
            self.cull,
            self.scissor,
            self.depth,
            self.depth_test.write,
            self.stencil,
        ];
        let flags = flags.iter().fold(0, |bits, &v| bits << 1 | usize::from(v));
        let clip = self.clip.unwrap_or_default().map(|v| v as usize);
        let viewport = self.viewport.unwrap_or_default().map(|v| v as usize);
        let words = [
            flags,
            usize::from(self.blend_mask) << 4 | usize::from(self.color0.mask),
            self.color0.rgb.src as usize,
            self.color0.rgb.dst as usize,
            self.depth_test.compare as usize,
            clip[0] ^ clip[2] << 8,
            clip[1] ^ clip[3] << 8,
            viewport[2] ^ viewport[0] << 8,
        ];
        let mixed = words
            .iter()
            .fold(0usize, |h, &w| (h ^ w).wrapping_mul(0x9e37_79b1));
        mixed ^ mixed >> 15
    }
    pub(super) fn captured(self) -> std::sync::Arc<Captured> {
        std::sync::Arc::new(Captured {
            state: self,
            blends: Default::default(),
        })
    }
}
impl Default for State {
    fn default() -> Self {
        Self {
            shape: Default::default(),
            samples: Default::default(),
            viewport: None,
            clip: None,
            dither: true,
            coherent: true,
            cull: false,
            face: BACK,
            winding: CCW,
            scissor: false,
            blend_mask: 0,
            uniform_color_slots: true,
            single_slot_routed: false,
            uniform_blend: true,
            blend_dirty: false,
            fp32_blend: false,
            dual_src_blend: false,
            advanced_blend_any: false,
            slot0_mode: BlendMode::Replace,
            color0: Color {
                advanced: None,
                blend: false,
                rgb: Channel::default(),
                alpha: Channel::default(),
                mask: 15,
            },
            colors_rest: None,
            targets: Targets::default(),
            blend_color: [0.; 4],
            logic: LogicOp::Copy,
            logic_enabled: false,
            depth: false,
            depth_test: DepthTest {
                compare: Compare::Less,
                write: true,
            },
            range: [0., 1.],
            clear_depth: 1.,
            stencil: false,
            stencil_test: StencilTest {
                compare: Compare::Always,
                reference: 0,
                compare_mask: 255,
                write_mask: 255,
                fail: StencilOp::Keep,
                depth_fail: StencilOp::Keep,
                pass: StencilOp::Keep,
            },
            stencil_back: StencilTest {
                compare: Compare::Always,
                reference: 0,
                compare_mask: 255,
                write_mask: 255,
                fail: StencilOp::Keep,
                depth_fail: StencilOp::Keep,
                pass: StencilOp::Keep,
            },
            clear_stencil: 0,
        }
    }
}
pub(super) fn compare(x: u32) -> Result<Compare> {
    let values = [
        Compare::Never,
        Compare::Less,
        Compare::Equal,
        Compare::LessEqual,
        Compare::Greater,
        Compare::NotEqual,
        Compare::GreaterEqual,
        Compare::Always,
    ];
    values
        .get(x.wrapping_sub(0x200) as usize)
        .copied()
        .ok_or(INVALID_ENUM)
}
const STENCIL_OPS: [(u32, StencilOp); 8] = [
    (0x1e00, StencilOp::Keep),
    (0x1e01, StencilOp::Replace),
    (0, StencilOp::Zero),
    (0x150a, StencilOp::Invert),
    (0x8507, StencilOp::IncrementWrap),
    (0x8508, StencilOp::DecrementWrap),
    (0x1e02, StencilOp::IncrementClamp),
    (0x1e03, StencilOp::DecrementClamp),
];
fn stencil_op(x: u32) -> Result<StencilOp> {
    let op = STENCIL_OPS.iter().find(|(key, _)| *key == x);
    op.map(|&(_, op)| op).ok_or(INVALID_ENUM)
}
impl State {
    #[inline]
    fn color_at(&self, i: usize) -> Color {
        if i == 0 {
            return self.color0;
        }
        if self.uniform_color_slots {
            let mut c = self.color0;
            if self.single_slot_routed {
                c.mask = 0;
            }
            return c;
        }
        self.colors_rest.as_deref().unwrap()[i - 1]
    }
    /// The channels of a target that a draw writes. The ones that it does not
    /// have count as written if anything is.
    #[inline]
    fn mask_at(&self, i: usize) -> u8 {
        let mask = self.color_at(i).mask;
        self.targets
            .raw_colors(i)
            .map_or(mask, |raw| raw.written(mask))
    }
    /// Whether all targets get the same.
    #[inline]
    fn uniform(&self) -> bool {
        self.uniform_color_slots && self.targets.uniform()
    }
    /// Take into account what the targets hold.
    #[inline]
    pub(super) fn draw_into(&mut self, targets: Targets) {
        if self.targets != targets {
            self.targets = targets;
            self.blend_dirty = true;
        }
    }
    #[inline]
    fn for_each_color_mut(&mut self, mut f: impl FnMut(&mut Color)) {
        f(&mut self.color0);
        if let Some(rest) = self.colors_rest.as_deref_mut() {
            for slot in rest.iter_mut() {
                f(slot);
            }
        }
    }
    pub(super) fn restore_enable(&mut self, saved: Self) {
        self.shape.restore_enable(saved.shape);
        self.samples.restore_enable(saved.samples);
        self.dither = saved.dither;
        self.cull = saved.cull;
        self.scissor = saved.scissor;
        self.logic_enabled = saved.logic_enabled;
        self.depth = saved.depth;
        self.stencil = saved.stencil;
        self.split_color_slots();
        if saved.uniform_color_slots {
            let b = saved.color0.blend;
            self.for_each_color_mut(|slot| slot.blend = b);
        } else {
            self.color0.blend = saved.color0.blend;
            let dst_rest = self.colors_rest.as_deref_mut().unwrap();
            let src_rest = saved.colors_rest.as_deref().unwrap();
            for (slot, old) in dst_rest.iter_mut().zip(src_rest.iter()) {
                slot.blend = old.blend;
            }
        }
        self.blend_dirty = true;
    }
    #[inline]
    pub(super) fn split_color_slots(&mut self) {
        if self.uniform_color_slots {
            let mut rest_val = self.color0;
            if self.single_slot_routed {
                rest_val.mask = 0;
                self.single_slot_routed = false;
            }
            self.colors_rest = Some(Box::new([rest_val; 7]));
            self.uniform_color_slots = false;
        }
    }
    #[inline]
    pub(super) fn ensure_blend_cache(&mut self) {
        if self.blend_dirty {
            self.refresh_blend_cache();
        }
    }
    fn refresh_blend_cache(&mut self) {
        self.blend_dirty = false;
        let first_mode = self.blend_mode(0);
        self.slot0_mode = first_mode;
        if self.uniform() {
            let c = self.color0;
            self.blend_mask = if c.blend { 0xff } else { 0 };
            self.uniform_blend = true;
            self.fp32_blend = self.logic_enabled
                || self.targets.wide != 0
                || matches!(
                    first_mode,
                    BlendMode::Logic(_) | BlendMode::Arithmetic(_) | BlendMode::Advanced(_)
                );
            self.dual_src_blend =
                !self.logic_enabled && c.blend && (c.rgb.uses_src1() || c.alpha.uses_src1());
            self.advanced_blend_any = c.blend && c.advanced.is_some();
            return;
        }
        let mut uniform = true;
        let mut any_fp32 = false;
        let mut any_dual = false;
        let mut any_adv = false;
        let mut mask = 0u8;
        for i in 0..8 {
            let c = self.color_at(i);
            if c.blend {
                mask |= 1u8 << i;
            }
            let mode = if i == 0 {
                first_mode
            } else {
                let m = self.blend_mode(i);
                if m != first_mode {
                    uniform = false;
                }
                m
            };
            if matches!(
                mode,
                BlendMode::Logic(_) | BlendMode::Arithmetic(_) | BlendMode::Advanced(_)
            ) {
                any_fp32 = true;
            }
            if !self.logic_enabled && c.blend && (c.rgb.uses_src1() || c.alpha.uses_src1()) {
                any_dual = true;
            }
            if c.blend && c.advanced.is_some() {
                any_adv = true;
            }
        }
        self.blend_mask = mask;
        self.uniform_blend = uniform;
        self.fp32_blend = self.logic_enabled || self.targets.wide != 0 || any_fp32;
        self.dual_src_blend = any_dual;
        self.advanced_blend_any = any_adv;
    }
    pub(super) fn with_clear(mut self, depth: Option<f32>, stencil: Option<i32>) -> Self {
        if let Some(d) = depth {
            self.clear_depth = d.clamp(0., 1.);
        }
        if let Some(s) = stencil {
            self.clear_stencil = s as u8;
        }
        self
    }
    /// Fused single-copy capture for triangle draws without point-size output
    /// (`for_primitive(TRIANGLES, false) + with_secondary + routed(slots)`).
    #[inline]
    pub(super) fn capture_triangles(&self, has_secondary: bool, slots: u8) -> Self {
        let mut s = self.clone();
        s.shape.set_triangles();
        s.ensure_blend_cache();
        if !has_secondary && s.dual_src_blend {
            s.split_color_slots();
            s.for_each_color_mut(|slot| {
                for channel in [&mut slot.rgb, &mut slot.alpha] {
                    for factor in [&mut channel.src, &mut channel.dst] {
                        use Factor::*;
                        *factor = match *factor {
                            Src1Alpha | Src1Color => Zero,
                            OneMinusSrc1Alpha | OneMinusSrc1Color => One,
                            other => other,
                        }
                    }
                }
            });
            s.refresh_blend_cache();
        }
        if s.uniform_color_slots {
            if slots == 1 {
                s.single_slot_routed = true;
                return s;
            }
            s.split_color_slots();
        }
        if slots & 1 == 0 {
            s.color0.mask = 0;
        }
        if let Some(rest) = s.colors_rest.as_deref_mut() {
            for (i, slot) in rest.iter_mut().enumerate() {
                if slots & (1 << (i + 1)) == 0 {
                    slot.mask = 0;
                }
            }
        }
        s
    }
    pub(super) fn routed(mut self, slots: u8) -> Self {
        self.ensure_blend_cache();
        if self.uniform_color_slots {
            if slots == 1 {
                self.single_slot_routed = true;
                return self;
            }
            self.split_color_slots();
        }
        if slots & 1 == 0 {
            self.color0.mask = 0;
        }
        if let Some(rest) = self.colors_rest.as_deref_mut() {
            for (i, slot) in rest.iter_mut().enumerate() {
                if slots & (1 << (i + 1)) == 0 {
                    slot.mask = 0;
                }
            }
        }
        self
    }
    #[inline]
    pub(super) fn masks(&self) -> [u8; 8] {
        if self.targets.raw & self.targets.opaque != 0 {
            return std::array::from_fn(|i| self.mask_at(i));
        }
        if self.single_slot_routed {
            return [self.color0.mask, 0, 0, 0, 0, 0, 0, 0];
        }
        if self.uniform_color_slots {
            return [self.color0.mask; 8];
        }
        let rest = self.colors_rest.as_deref().unwrap();
        [
            self.color0.mask,
            rest[0].mask,
            rest[1].mask,
            rest[2].mask,
            rest[3].mask,
            rest[4].mask,
            rest[5].mask,
            rest[6].mask,
        ]
    }
    #[inline]
    pub(super) fn written(&self) -> u8 {
        if self.single_slot_routed {
            return u8::from(self.mask_at(0) != 0);
        }
        self.masks()
            .iter()
            .enumerate()
            .fold(0, |bits, (i, &m)| bits | (u8::from(m != 0) << i))
    }
    fn blend_mode(&self, i: usize) -> BlendMode {
        let logic = self.logic_enabled.then_some(self.logic);
        if let Some(target) = self.targets.raw_colors(i) {
            let color = self.color_at(i);
            return color.resolve_raw(logic, self.blend_color, target);
        }
        let constant = self.blend_color.map(|v| v.clamp(0., 1.).to_bits());
        let color = |i: usize| match self.targets.opaque >> i & 1 {
            0 => self.color_at(i),
            _ => self.color_at(i).for_opaque_target(),
        };
        let mode = |i| color(i).resolve(logic, constant);
        let own = mode(i);
        // The blend unit has one constant for all targets.
        let by_unit = |i: &usize| self.targets.raw_colors(*i).is_none();
        if let Some(needed) = own.unit_constant()
            && let Some(first) = (0..i).filter(by_unit).find_map(|i| mode(i).unit_constant())
            && first != needed
        {
            return BlendMode::Arithmetic(color(i).arithmetic(constant));
        }
        own
    }
    #[inline]
    pub(super) fn slot0_blend(&self) -> BlendMode {
        if !self.blend_dirty {
            self.slot0_mode
        } else {
            self.blend_mode(0)
        }
    }
    #[inline]
    pub(super) fn blends(&self) -> [BlendMode; 8] {
        if !self.blend_dirty && self.uniform_blend {
            return [self.slot0_mode; 8];
        }
        if self.uniform() {
            return [self.blend_mode(0); 8];
        }
        std::array::from_fn(|i| self.blend_mode(i))
    }
    #[inline]
    pub(super) fn any_advanced_blend(&self) -> bool {
        if !self.blend_dirty {
            return self.advanced_blend_any;
        }
        if self.uniform_color_slots {
            return self.color0.blend && self.color0.advanced.is_some();
        }
        (0..8).any(|i| {
            let c = self.color_at(i);
            c.blend && c.advanced.is_some()
        })
    }
    #[inline]
    pub(super) fn needs_fp32_blend(&self) -> bool {
        if !self.blend_dirty {
            return self.fp32_blend;
        }
        if self.logic_enabled || self.targets.wide != 0 {
            return true;
        }
        let slots = if self.uniform() { 1 } else { 8 };
        (0..slots).any(|i| {
            matches!(
                self.blend_mode(i),
                BlendMode::Logic(_) | BlendMode::Arithmetic(_) | BlendMode::Advanced(_)
            )
        })
    }
    /// Validate routing against draw selectors before masking out missing
    /// images or unwritten channels. GLES 3.2 15.1.5.3 permits only slot 0.
    pub(super) fn advanced_blend(&self, selected: u8) -> Result<Option<Advanced>> {
        if !self.any_advanced_blend() {
            return Ok(None);
        }
        if self.uniform_color_slots {
            let c = self.color0;
            if c.blend
                && selected != 0
                && let Some(mode) = c.advanced
            {
                if selected != 1 {
                    return Err(INVALID_OPERATION);
                }
                return Ok(Some(mode));
            }
            return Ok(None);
        }
        let mut m = if self.blend_dirty {
            let mut bits = 0u8;
            for i in 0..8 {
                if self.color_at(i).blend {
                    bits |= 1u8 << i;
                }
            }
            bits
        } else {
            self.blend_mask
        } & selected;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if let Some(mode) = self.color_at(i).advanced {
                if selected != 1 {
                    return Err(INVALID_OPERATION);
                }
                return Ok(Some(mode));
            }
        }
        Ok(None)
    }
    #[inline]
    pub(super) fn dual_blend(&self) -> bool {
        if !self.blend_dirty {
            return self.dual_src_blend;
        }
        if self.logic_enabled {
            return false;
        }
        let uses = |c: Color| c.blend && (c.rgb.uses_src1() || c.alpha.uses_src1());
        if self.uniform_color_slots {
            uses(self.color0)
        } else {
            (0..8).any(|i| uses(self.color_at(i)))
        }
    }
    /// A shader without a secondary export leaves its value undefined.
    /// Choose zero so such draws never read uninitialised GPU registers.
    pub(super) fn with_secondary(mut self, has_secondary: bool) -> Self {
        self.ensure_blend_cache();
        if !has_secondary && self.dual_src_blend {
            self.split_color_slots();
            self.for_each_color_mut(|slot| {
                for channel in [&mut slot.rgb, &mut slot.alpha] {
                    for factor in [&mut channel.src, &mut channel.dst] {
                        use Factor::*;
                        *factor = match *factor {
                            Src1Alpha | Src1Color => Zero,
                            OneMinusSrc1Alpha | OneMinusSrc1Color => One,
                            other => other,
                        }
                    }
                }
            });
            self.refresh_blend_cache();
        }
        self
    }
    pub(super) fn scissor_box(&self) -> Option<[i32; 4]> {
        self.clip.filter(|_| self.scissor)
    }
    pub(super) fn integer(&self, name: u32) -> Result<i32> {
        Ok(match name {
            DITHER => self.dither.into(),
            CULL => self.cull.into(),
            LOGIC => self.logic_enabled.into(),
            0xbf0 => 0x1500 + self.logic as i32,
            0x0b45 => self.face as i32,
            0x0b46 => self.winding as i32,
            _ => return Err(INVALID_ENUM),
        })
    }
    /// State that a program can read back and that nothing else returns.
    pub(super) fn answer(&self, name: u32) -> Option<Answer> {
        let one = |v: u32| Some(Answer::numbers([v]));
        let rect = |r: Option<[i32; 4]>| Some(Answer::numbers(r.unwrap_or_default()));
        let compare = |c: Compare| one(0x200 + c as u32);
        let op = |op: StencilOp| {
            let key = STENCIL_OPS.iter().find(|(_, v)| *v == op);
            one(key.map_or(0, |(key, _)| *key))
        };
        let (front, back) = (&self.stencil_test, &self.stencil_back);
        match name {
            0x0b70 => Some(Answer::normalized(self.range)),
            DEPTH => one(self.depth.into()),
            0x0b72 => one(self.depth_test.write.into()),
            0x0b73 => Some(Answer::normalized([self.clear_depth])),
            0x0b74 => compare(self.depth_test.compare),
            STENCIL => one(self.stencil.into()),
            0x0b91 => one(self.clear_stencil.into()),
            0x0b92 => compare(front.compare),
            0x0b93 => one(front.compare_mask.into()),
            0x0b94 => op(front.fail),
            0x0b95 => op(front.depth_fail),
            0x0b96 => op(front.pass),
            0x0b97 => one(front.reference.into()),
            0x0b98 => one(front.write_mask.into()),
            0x8800 => compare(back.compare),
            0x8801 => op(back.fail),
            0x8802 => op(back.depth_fail),
            0x8803 => op(back.pass),
            0x8ca3 => one(back.reference.into()),
            0x8ca4 => one(back.compare_mask.into()),
            0x8ca5 => one(back.write_mask.into()),
            0x0ba2 => rect(self.viewport),
            0x0c10 => rect(self.clip),
            SCISSOR => one(self.scissor.into()),
            COHERENT => one(self.coherent.into()),
            _ => None,
        }
    }
    fn flag(&mut self, cap: u32) -> Result<&mut bool> {
        match cap {
            CULL => Ok(&mut self.cull),
            SCISSOR => Ok(&mut self.scissor),
            DEPTH => Ok(&mut self.depth),
            STENCIL => Ok(&mut self.stencil),
            _ => Err(INVALID_ENUM),
        }
    }
    #[inline]
    pub(super) fn resolve(&self, height: u32, flip_y: bool, ds: bool) -> Result<RasterState> {
        let convert = |mut r: [i32; 4]| {
            if flip_y {
                r[1] = (i64::from(height) - i64::from(r[1]) - i64::from(r[3]))
                    .clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            }
            r
        };
        let mut native = RasterState {
            viewport: self.viewport.map(convert),
            // The tiler sees top-origin storage. A GL render-to-texture
            // target stores row zero at the bottom, reversing its winding.
            front_ccw: (self.winding == CCW) == flip_y,
            cull_front: self.cull && matches!(self.face, FRONT | BOTH),
            cull_back: self.cull && matches!(self.face, BACK | BOTH),
            scissor: if self.scissor {
                self.clip.map(convert)
            } else {
                None
            },
            blend: self.slot0_blend(),
            color_mask: self.mask_at(0),
            depth_range: self.range,
            depth: (ds && self.depth).then_some(self.depth_test),
            stencil: (ds && self.stencil).then_some(self.stencil_test),
            stencil_back: (ds && self.stencil && self.stencil_back != self.stencil_test)
                .then_some(self.stencil_back),
            uv: None,
            position_z: None,
            position_w: None,
            colors: None,
            flip_y,
            ..RasterState::default()
        };
        self.shape.apply(&mut native);
        Ok(native)
    }
    pub(super) fn for_blit(area: [i32; 4], full: bool) -> Self {
        Self {
            viewport: Some(area),
            clip: (!full).then_some(area),
            scissor: !full,
            ..Self::default()
        }
    }
    /// Pre-routed single-RT (`slots == 1`) blit state, avoiding a separate
    /// `routed(1)` pass and `blends()` reconstruction in `enqueue_blit_quad`.
    #[inline]
    pub(super) fn for_blit_single(area: [i32; 4], full: bool) -> Self {
        let mut s = Self::for_blit(area, full);
        s.single_slot_routed = true;
        s
    }
    pub(super) fn covers_full_target_geometry(&self, size: [u32; 2], slots: u8) -> bool {
        let full = [0, 0, size[0] as i32, size[1] as i32];
        let vp_ok = self.viewport.is_none_or(|v| v == full);
        // An enabled scissor must be known. Evaluate its far edges in i64,
        // since a saturated required width can admit a rectangle ending at -1.
        let sc_ok = !self.scissor || (self.clip.is_some() && self.covers_full_scissor(size));
        vp_ok
            && sc_ok
            && !self.depth
            && !self.stencil
            && !self.logic_enabled
            && !self.expands()
            && self.passes() == 1
            && self.samples.is_full()
            && slots != 0
            && if self.single_slot_routed {
                slots == 1 && self.mask_at(0) == 15 && self.slot0_blend() == BlendMode::Replace
            } else if self.uniform() {
                self.mask_at(0) == 15 && self.slot0_blend() == BlendMode::Replace
            } else {
                (0..8).all(|i| {
                    slots & (1 << i) == 0
                        || self.mask_at(i) == 15 && self.blend_mode(i) == BlendMode::Replace
                })
            }
    }
    pub(super) fn keeps_ndc_tri(&self, signed_area: f32) -> bool {
        if !self.cull {
            return true;
        }
        if self.face == BOTH || signed_area == 0.0 {
            return false;
        }
        let is_front = (signed_area > 0.0) == (self.winding == CCW);
        (self.face == BACK && is_front) || (self.face == FRONT && !is_front)
    }
    pub(super) fn covers_full_scissor(&self, size: [u32; 2]) -> bool {
        !self.scissor
            || self.clip.is_none_or(|r| {
                r[0] <= 0
                    && r[1] <= 0
                    && i64::from(r[0]) + i64::from(r[2]) >= i64::from(size[0])
                    && i64::from(r[1]) + i64::from(r[3]) >= i64::from(size[1])
            })
    }
    pub(super) fn full_color_mask(&self, slots: u8) -> bool {
        if slots == 0 {
            return false;
        }
        if self.single_slot_routed {
            return slots == 1 && self.mask_at(0) == 15;
        }
        if self.uniform() {
            return self.mask_at(0) == 15;
        }
        (0..8).all(|i| slots & (1 << i) == 0 || self.mask_at(i) == 15)
    }
    pub(super) fn depth_write(&self) -> bool {
        self.depth_test.write
    }
    pub(super) fn stencil_write_mask(&self) -> u8 {
        self.stencil_test.write_mask
    }
    pub(super) fn full_clear(&self, slots: u8) -> bool {
        if self.scissor_box().is_some() {
            return false;
        }
        slots == 0 || self.full_color_mask(slots)
    }
    pub(super) fn initialize(&mut self, w: u32, h: u32) {
        if w > 0 && h > 0 {
            let rect = [0, 0, w as i32, h as i32];
            self.viewport.get_or_insert(rect);
            self.clip.get_or_insert(rect);
        }
    }
    pub(super) fn ds_clear(&self) -> (f32, u8) {
        (self.clear_depth, self.clear_stencil)
    }
    pub(super) fn uses_zs(&self) -> bool {
        self.depth || self.stencil
    }
    pub(super) fn uses_stencil(&self) -> bool {
        self.stencil
    }
    pub(super) fn writes_zs(&self) -> bool {
        (self.depth && self.depth_test.write) || self.stencil
    }
    pub(super) fn rect_clear(
        &self,
        height: u32,
        flip: bool,
        zs: bool,
        mask: u32,
        color: g31_linux::ClearColor,
    ) -> Result<g31_linux::RectClear> {
        let scissor = self.resolve(height, flip, zs)?.scissor;
        Ok(g31_linux::RectClear {
            color,
            color_mask: if mask & 0x4000 != 0 {
                self.mask_at(0)
            } else {
                0
            },
            raw: self.targets.raw,
            scissor,
            depth: (zs && mask & 0x100 != 0 && self.depth_test.write).then_some(self.clear_depth),
            stencil: (zs && mask & 0x400 != 0 && self.stencil_test.write_mask != 0)
                .then_some((self.clear_stencil, self.stencil_test.write_mask)),
        })
    }
    pub(super) fn valid_zs_clear(&self, mask: u32) -> bool {
        !self.scissor
            && (mask & 0x100 == 0 || self.depth_test.write)
            && (mask & 0x400 == 0 || self.stencil_test.write_mask == 0xff)
    }
}
fn capability(c: &mut Binding, cap: u32, update: Option<bool>) -> Result<bool> {
    if !c.compatibility && !c.legacy.in_begin() {
        match cap {
            SCISSOR => {
                if let Some(v) = update {
                    c.raster.scissor = v;
                }
                return Ok(c.raster.scissor);
            }
            DEPTH => {
                if let Some(v) = update {
                    c.raster.depth = v;
                }
                return Ok(c.raster.depth);
            }
            STENCIL => {
                if let Some(v) = update {
                    c.raster.stencil = v;
                }
                return Ok(c.raster.stencil);
            }
            CULL => {
                if let Some(v) = update {
                    c.raster.cull = v;
                }
                return Ok(c.raster.cull);
            }
            BLEND => {
                if let Some(v) = update
                    && (!c.raster.uniform_color_slots || c.raster.color0.blend != v)
                {
                    if c.raster.uniform_color_slots {
                        c.raster.color0.blend = v;
                    } else {
                        c.raster.for_each_color_mut(|slot| slot.blend = v);
                    }
                    c.raster.blend_dirty = true;
                }
                return Ok(c.raster.color0.blend);
            }
            _ => {}
        }
    }
    if cap == super::legacy::alpha::TEST && c.compatibility {
        if update.is_none() && c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        return super::legacy::alpha::capability(c, update);
    }
    if c.compatibility && update.is_none() && matches!(cap, 0x8074..=0x8076 | 0x8078 | 0x8079) {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        return Ok(super::vertex::integer(c, cap)? != 0);
    }
    if cap == 0x0de1 && c.compatibility {
        if update.is_none() && c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if let Some(enabled) = update {
            super::legacy::texture_2d(c, enabled)?;
        }
        return Ok(c.legacy.texture_2d_enabled());
    }
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    if let Some(enabled) = primitive::flag(c, cap, update)? {
        return Ok(enabled);
    }
    if cap == super::legacy::RASTERIZER_DISCARD && c.compatibility {
        if let Some(on) = update {
            super::legacy::discard(c, on)?
        }
        return Ok(c.inputs.discard());
    }
    if matches!(cap, super::legacy::RASTERIZER_DISCARD | 0x8f9d | 0x8d69) {
        return c.inputs.feedback_flag(c.client, cap, update);
    }
    if matches!(cap, super::debug::OUTPUT | super::debug::SYNCHRONOUS) {
        let flag = c.debug.flag(cap);
        *flag = update.unwrap_or(*flag);
        return Ok(*flag);
    }
    if cap == COHERENT && c.client == Client::Es {
        c.raster.coherent = update.unwrap_or(c.raster.coherent);
        return Ok(c.raster.coherent);
    }
    if cap == DITHER {
        if let Some(v) = update {
            ColorUpdate::Enable(DITHER, v).issue(c, None)?;
        }
        return Ok(c.raster.dither);
    }
    if cap == LOGIC && c.client == Client::Desktop {
        if let Some(v) = update {
            ColorUpdate::Enable(LOGIC, v).issue(c, None)?
        }
        return Ok(c.raster.logic_enabled);
    }
    if cap == BLEND {
        if let Some(v) = update {
            ColorUpdate::Enable(BLEND, v).issue(c, None)?;
        }
        return Ok(c.raster.color0.blend);
    }
    if c.compatibility
        && c.legacy.compiling()
        && let Some(on) = update
    {
        set_flag(c, cap, None)?;
        super::legacy::enable_raster(c, cap, on)?;
        return Ok(on);
    }
    set_flag(c, cap, update)
}
pub(super) fn set_flag(c: &mut Binding, cap: u32, update: Option<bool>) -> Result<bool> {
    if (0x3000..0x3008).contains(&cap) {
        if c.client != Client::Desktop {
            return Err(INVALID_ENUM);
        }
        let mask = 1u8 << (cap - 0x3000);
        match update {
            Some(true) => c.clip_mask |= mask,
            Some(false) => c.clip_mask &= !mask,
            None => {}
        }
        return Ok(c.clip_mask & mask != 0);
    }
    let flag = if matches!(cap, 0x809d..=0x80a0 | 0x8e51) {
        c.raster.samples.flag(c.client, cap)?
    } else {
        c.raster.flag(cap)?
    };
    if let Some(v) = update {
        *flag = v
    }
    Ok(*flag)
}
extern "C" fn enable(cap: u32) {
    current(|c| capability(c, cap, Some(true)).map(|_| ()))
}
extern "C" fn cull_face(mode: u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if !matches!(mode, FRONT | BACK | BOTH) {
            return Err(INVALID_ENUM);
        }
        c.raster.face = mode;
        Ok(())
    })
}
extern "C" fn front_face(mode: u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if !matches!(mode, CW | CCW) {
            return Err(INVALID_ENUM);
        }
        c.raster.winding = mode;
        Ok(())
    })
}
extern "C" fn disable(cap: u32) {
    current(|c| capability(c, cap, Some(false)).map(|_| ()))
}
extern "C" fn is_enabled(cap: u32) -> u8 {
    current(|c| capability(c, cap, None).map(u8::from))
}
extern "C" fn viewport(x: i32, y: i32, w: i32, h: i32) {
    current(|c| {
        if w < 0 || h < 0 {
            return Err(INVALID_VALUE);
        }
        c.raster.viewport = Some([x, y, w.min(16384), h.min(16384)]);
        Ok(())
    })
}
extern "C" fn scissor(x: i32, y: i32, w: i32, h: i32) {
    current(|c| {
        if w < 0 || h < 0 {
            return Err(INVALID_VALUE);
        }
        c.raster.clip = Some([x, y, w, h]);
        Ok(())
    })
}
extern "C" fn depth_func(f: u32) {
    current(|c| {
        c.raster.depth_test.compare = compare(f)?;
        Ok(())
    })
}
extern "C" fn depth_mask(on: u8) {
    current(|c| {
        c.raster.depth_test.write = on != 0;
        Ok(())
    })
}
extern "C" fn depth_range(a: f64, b: f64) {
    depth_range_f(a as f32, b as f32)
}
extern "C" fn depth_range_f(a: f32, b: f32) {
    current(|c| {
        c.raster.range = [a.clamp(0., 1.), b.clamp(0., 1.)];
        Ok(())
    })
}
extern "C" fn clear_depth(v: f64) {
    clear_depth_f(v as f32)
}
extern "C" fn clear_depth_f(v: f32) {
    within(|c| {
        c.raster.clear_depth = v.clamp(0., 1.);
        Ok(())
    })
}
extern "C" fn clear_stencil(v: i32) {
    within(|c| {
        c.raster.clear_stencil = v as u8;
        Ok(())
    })
}
fn set_stencil_func(c: &mut Binding, face: u32, f: u32, reference: i32, mask: u32) -> Result<()> {
    if !matches!(face, FRONT | BACK | BOTH) {
        return Err(INVALID_ENUM);
    }
    let cmp = compare(f)?;
    let r = reference.clamp(0, 255) as u8;
    let m = mask as u8;
    if matches!(face, FRONT | BOTH) {
        let v = &mut c.raster.stencil_test;
        v.compare = cmp;
        v.reference = r;
        v.compare_mask = m;
    }
    if matches!(face, BACK | BOTH) {
        let v = &mut c.raster.stencil_back;
        v.compare = cmp;
        v.reference = r;
        v.compare_mask = m;
    }
    Ok(())
}
extern "C" fn stencil_func(f: u32, reference: i32, mask: u32) {
    current(|c| set_stencil_func(c, BOTH, f, reference, mask))
}
extern "C" fn stencil_func_separate(face: u32, f: u32, reference: i32, mask: u32) {
    current(|c| set_stencil_func(c, face, f, reference, mask))
}
fn set_stencil_mask(c: &mut Binding, face: u32, mask: u32) -> Result<()> {
    if !matches!(face, FRONT | BACK | BOTH) {
        return Err(INVALID_ENUM);
    }
    let m = mask as u8;
    if matches!(face, FRONT | BOTH) {
        c.raster.stencil_test.write_mask = m;
    }
    if matches!(face, BACK | BOTH) {
        c.raster.stencil_back.write_mask = m;
    }
    Ok(())
}
extern "C" fn stencil_mask(mask: u32) {
    current(|c| set_stencil_mask(c, BOTH, mask))
}
extern "C" fn stencil_mask_separate(face: u32, mask: u32) {
    current(|c| set_stencil_mask(c, face, mask))
}
fn set_stencil_ops(c: &mut Binding, face: u32, fail: u32, zfail: u32, pass: u32) -> Result<()> {
    if !matches!(face, FRONT | BACK | BOTH) {
        return Err(INVALID_ENUM);
    }
    let ops = [stencil_op(fail)?, stencil_op(zfail)?, stencil_op(pass)?];
    if matches!(face, FRONT | BOTH) {
        let v = &mut c.raster.stencil_test;
        [v.fail, v.depth_fail, v.pass] = ops;
    }
    if matches!(face, BACK | BOTH) {
        let v = &mut c.raster.stencil_back;
        [v.fail, v.depth_fail, v.pass] = ops;
    }
    Ok(())
}
extern "C" fn stencil_ops(fail: u32, zfail: u32, pass: u32) {
    current(|c| set_stencil_ops(c, BOTH, fail, zfail, pass))
}
extern "C" fn stencil_op_separate(face: u32, fail: u32, zfail: u32, pass: u32) {
    current(|c| set_stencil_ops(c, face, fail, zfail, pass))
}
pub(super) fn lookup(n: &[u8]) -> *const c_void {
    match n {
        b"glEnable" => enable as _,
        b"glDisable" => disable as _,
        b"glIsEnabled" => is_enabled as _,
        b"glCullFace" => cull_face as _,
        b"glFrontFace" => front_face as _,
        b"glScissor" => scissor as _,
        b"glViewport" => viewport as _,
        b"glDepthFunc" => depth_func as _,
        b"glDepthMask" => depth_mask as _,
        b"glDepthRange" => depth_range as _,
        b"glDepthRangef" => depth_range_f as _,
        b"glClearDepth" => clear_depth as _,
        b"glClearDepthf" => clear_depth_f as _,
        b"glClearStencil" => clear_stencil as _,
        b"glStencilFunc" => stencil_func as _,
        b"glStencilFuncSeparate" => stencil_func_separate as _,
        b"glStencilMask" => stencil_mask as _,
        b"glStencilMaskSeparate" => stencil_mask_separate as _,
        b"glStencilOp" => stencil_ops as _,
        b"glStencilOpSeparate" => stencil_op_separate as _,
        _ => {
            let pf = primitive::lookup(n);
            if !pf.is_null() {
                pf
            } else {
                indexed::lookup(n)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_target_coverage_rejects_scissors_ending_before_the_viewport() {
        let covers = |clip| {
            State {
                scissor: true,
                clip,
                ..Default::default()
            }
            .covers_full_target_geometry([64, 32], 1)
        };
        assert!(covers(Some([-4, -8, 68, 40])));
        assert!(!covers(None));
        assert!(!covers(Some([-4, -8, 67, 40])));
        assert!(!covers(Some([i32::MIN, 0, i32::MAX, 32])));
        assert!(!covers(Some([0, i32::MIN, 64, i32::MAX])));
    }

    fn blending(src: Factor, dst: Factor) -> Color {
        let channel = Channel {
            src,
            dst,
            equation: Equation::Add,
        };
        Color {
            blend: true,
            rgb: channel,
            alpha: channel,
            ..State::default().color0
        }
    }

    #[test]
    fn targets_with_other_constants_are_blended_by_shaders() {
        let mut gl = State {
            blend_color: [0.5, 0.5, 0.5, 0.25],
            ..State::default()
        };
        gl.split_color_slots();
        let rest = gl.colors_rest.as_deref_mut().unwrap();
        rest[0] = blending(Factor::ConstantAlpha, Factor::One);
        rest[1] = blending(Factor::OneMinusConstantAlpha, Factor::Zero);
        rest[2] = blending(Factor::ConstantColor, Factor::Zero);
        rest[2].alpha = Channel::default();
        gl.blend_dirty = true;
        let modes = gl.blends();
        assert_eq!(modes[0], BlendMode::Replace);
        let first = modes[1].unit_constant();
        assert!(first.is_some());
        assert_eq!(modes[2].unit_constant(), first);
        assert!(matches!(modes[3], BlendMode::Arithmetic(_)), "{modes:?}");
        assert!(gl.needs_fp32_blend());
        gl.ensure_blend_cache();
        assert_eq!(gl.blends(), modes);
        assert!(gl.needs_fp32_blend());

        // A shader blends half floats, so their constant is none for the unit.
        gl.draw_into(Targets {
            raw: 0b110,
            opaque: 0b010,
            narrow: 0b010,
            ..Targets::default()
        });
        let modes = gl.blends();
        for mode in &modes[1..3] {
            assert!(matches!(mode, BlendMode::Arithmetic(_)), "{mode:?}");
        }
        assert!(modes[3].unit_constant().is_some_and(|c| Some(c) != first));
    }

    #[test]
    fn targets_without_alpha_read_one() {
        let mut gl = State {
            color0: blending(Factor::DstAlpha, Factor::OneMinusDstAlpha),
            blend_dirty: true,
            ..State::default()
        };
        let reading = gl.blends()[0];
        assert!(reading.reads_dst_alpha());
        assert!(gl.uniform());
        gl.draw_into(Targets {
            opaque: 0b110,
            ..Targets::default()
        });
        assert!(!gl.uniform());
        let modes = gl.blends();
        assert_eq!(
            modes[..4],
            [reading, BlendMode::Replace, BlendMode::Replace, reading]
        );
        gl.draw_into(Targets {
            opaque: u8::MAX,
            ..Targets::default()
        });
        gl.ensure_blend_cache();
        assert!(gl.uniform());
        assert_eq!(gl.blends(), [BlendMode::Replace; 8]);

        // Nor does a shader read it.
        gl.blend_color = [0.5, 0.5, 0.5, 0.25];
        gl.color0 = blending(Factor::ConstantAlpha, Factor::Zero);
        gl.split_color_slots();
        let mut other = blending(Factor::ConstantColor, Factor::DstAlpha);
        other.alpha = Channel::default();
        gl.colors_rest.as_deref_mut().unwrap()[0] = other;
        gl.blend_dirty = true;
        let mode = gl.blends()[1];
        assert!(matches!(mode, BlendMode::Arithmetic(_)), "{mode:?}");
        assert!(!mode.reads_dst_alpha());
    }

    #[test]
    fn culling_resolves_per_draw_for_window_and_texture_targets() {
        let mut gl = State::default();
        let a = gl.resolve(60, true, false).unwrap();
        assert!(a.front_ccw && !a.cull_back && !a.cull_front);
        gl.cull = true;
        let window = gl.resolve(60, true, false).unwrap();
        let texture = gl.resolve(60, false, false).unwrap();
        assert!(window.cull_back && !window.cull_front && window.front_ccw);
        assert!(texture.cull_back && !texture.cull_front && !texture.front_ccw);
        gl.winding = CW;
        gl.face = BOTH;
        let suppressed = gl.resolve(60, true, false).unwrap();
        assert!(suppressed.cull_front && suppressed.cull_back && !suppressed.front_ccw);
        assert!(window.front_ccw);
    }
    #[test]
    fn transform_rects_and_disable_absent_attachments() {
        let mut state = State {
            viewport: Some([4, 11, 20, 30]),
            clip: Some([-1, -2, 10, 4]),
            scissor: true,
            depth: true,
            stencil: true,
            color0: Color {
                advanced: None,
                blend: true,
                rgb: Channel {
                    src: Factor::SrcAlpha,
                    dst: Factor::OneMinusSrcAlpha,
                    ..Default::default()
                },
                alpha: Channel {
                    src: Factor::One,
                    dst: Factor::OneMinusSrcAlpha,
                    ..Default::default()
                },
                mask: 15,
            },
            ..State::default()
        };
        state.refresh_blend_cache();
        let native = state.resolve(64, true, false).unwrap();
        assert_eq!(native.viewport, Some([4, 23, 20, 30]));
        assert_eq!(native.scissor, Some([-1, 62, 10, 4]));
        assert!(native.flip_y && native.depth.is_none() && native.stencil.is_none());
        assert_eq!(native.blend, BlendMode::SrcOver);
        let fbo = state.resolve(64, false, true).unwrap();
        assert_eq!(fbo.viewport, state.viewport);
        assert_eq!(fbo.scissor, state.clip);
        assert_eq!(fbo.depth.unwrap().compare, Compare::Less);
        assert_eq!(fbo.stencil.unwrap().fail, StencilOp::Keep);
    }

    #[test]
    fn capture_triangles_matches_chained_primitive_secondary_and_routed() {
        let mut base = State::default();
        base.color0.blend = true;
        base.color0.rgb = Channel {
            src: Factor::Src1Color,
            dst: Factor::OneMinusSrc1Alpha,
            ..Default::default()
        };
        base.color0.alpha = Channel {
            src: Factor::SrcAlpha,
            dst: Factor::OneMinusSrcAlpha,
            ..Default::default()
        };
        base.split_color_slots();
        base.colors_rest.as_mut().unwrap()[0].mask = 0x7;
        base.refresh_blend_cache();
        for has_secondary in [false, true] {
            for slots in [1u8, 0b11, 0b101] {
                let chained = base
                    .for_primitive(Client::Es, 0x0004, false)
                    .unwrap()
                    .with_secondary(has_secondary)
                    .routed(slots);
                let fused = base.capture_triangles(has_secondary, slots);
                assert_eq!(fused.slot0_blend(), chained.slot0_blend());
                assert_eq!(fused.blends(), chained.blends());
                assert_eq!(fused.masks(), chained.masks());
                assert_eq!(
                    fused.resolve(64, false, false).unwrap(),
                    chained.resolve(64, false, false).unwrap()
                );
            }
        }
    }

    #[test]
    fn single_slot_routed_stays_unboxed_and_matches_split_queries() {
        let mut base = State::default();
        base.color0.mask = 0b1111;
        let single = base.capture_triangles(false, 1);
        assert!(single.single_slot_routed);
        assert!(single.colors_rest.is_none());
        assert_eq!(single.masks(), [15, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(single.written(), 1);
        assert!(single.full_color_mask(1));
        assert!(!single.full_color_mask(0b11));
        assert!(single.full_clear(1));
        assert!(!single.full_clear(0b11));
        assert!(single.covers_full_target_geometry([64, 64], 1));
        assert!(!single.covers_full_target_geometry([64, 64], 0b11));

        let blit = State::for_blit_single([0, 0, 64, 64], true);
        assert!(blit.single_slot_routed && blit.colors_rest.is_none());
        assert_eq!(blit.masks(), [15, 0, 0, 0, 0, 0, 0, 0]);

        let mut split = single.clone();
        split.split_color_slots();
        assert!(!split.single_slot_routed && split.colors_rest.is_some());
        assert_eq!(split.masks(), single.masks());
        assert_eq!(split.written(), single.written());
        assert_eq!(split.blends(), single.blends());
    }

    #[test]
    fn separate_stencil_front_and_back_resolve_independently() {
        let mut s = State {
            stencil: true,
            ..State::default()
        };
        assert_eq!(s.resolve(64, false, true).unwrap().stencil_back, None);
        s.stencil_test.compare = Compare::Equal;
        s.stencil_test.reference = 2;
        s.stencil_test.pass = StencilOp::Replace;
        let resolved = s.resolve(64, false, true).unwrap();
        assert_eq!(resolved.stencil.unwrap().compare, Compare::Equal);
        assert_eq!(resolved.stencil.unwrap().reference, 2);
        assert_eq!(resolved.stencil_back.unwrap().compare, Compare::Always);
        assert_eq!(resolved.stencil_back.unwrap().reference, 0);
        // Matching front and back collapses `stencil_back` back to None.
        s.stencil_back = s.stencil_test;
        assert_eq!(s.resolve(64, false, true).unwrap().stencil_back, None);
        assert!(!lookup(b"glStencilFuncSeparate").is_null());
        assert!(!lookup(b"glStencilOpSeparate").is_null());
        assert!(!lookup(b"glStencilMaskSeparate").is_null());
    }
}
