//! Polygon mode exports the original GLSL outputs to a private stream.
//! The clipping kernel runs on that stream. Its output enters a small
//! pass-through vertex program which retains the original fragment stage.
use super::*;
use std::sync::OnceLock;

/// Boundaries in the structured VS instruction list before encoding. No
/// source or encoded byte pattern is used to infer where a calculation ends.
#[derive(Default, Debug)]
pub(super) struct Cuts {
    pub clip_start: usize,
    pub clip_end: usize,
    pub point_raw: usize,
    pub point_end: usize,
    pub position_raw: usize,
    pub fragment_body: usize,
}

#[derive(Debug)]
pub(super) struct Recipe {
    vertex: Box<[Op]>,
    cuts: Cuts,
    program: OnceLock<Box<PolygonProgram>>,
}

/// All offsets and strides are bytes. Each lane group is a full vec4:
/// position, live varyings, optional point size (X), then enabled clip
/// distances in ascending plane order. The clipped stream drops distances.
#[derive(Debug)]
pub struct PolygonProgram {
    capture: Program,
    raster: Program,
    clip: u8,
    varyings: u8,
}
impl PolygonProgram {
    /// Independent from any user-visible transform-feedback settings.
    pub fn capture(&self) -> &Program {
        &self.capture
    }
    /// The original input array must never be bound to this stage.
    pub fn raster(&self) -> &Program {
        &self.raster
    }
    pub fn clip_mask(&self) -> u8 {
        self.clip
    }
    pub fn varyings(&self) -> u8 {
        self.varyings
    }
    pub fn flat_mask(&self) -> u8 {
        self.raster.flat_mask() as u8
    }
    pub fn point_size(&self) -> bool {
        self.raster.writes_point_size()
    }
    /// The raster pass receives the application ID as a fragment push
    /// word, so neither private vertex stream needs an additional slot.
    pub fn primitive_id(&self) -> bool {
        self.raster.reads_primitive_id()
    }
    pub fn raw_stride(&self) -> u32 {
        self.raster_stride() + 16 * self.clip.count_ones().div_ceil(4)
    }
    pub fn raster_stride(&self) -> u32 {
        16 * (1 + u32::from(self.varyings) + u32::from(self.point_size()))
    }
}

impl Program {
    /// Lazily assemble the two internal stages for polygon clipping. A
    /// single linked generation has one shared, immutable pair of binaries.
    pub fn polygon(&self) -> Option<&PolygonProgram> {
        if self.second_sampler().is_some() {
            // Expanded polygons cannot bind the second descriptor table.
            // Do not expose a one-sampler variant of a two-sampler binary.
            return None;
        }
        if self.reads_instance_id() || self.flat_integer_attribute().is_some() {
            // This private capture spans instances and has just one push bank.
            return None;
        }
        let recipe = self.polygon.as_ref()?;
        if recipe.program.get().is_none() {
            let result = recipe.compile(self).ok()?;
            // Two contexts can race to assemble the same variant.
            let _ = recipe.program.set(Box::new(result));
        }
        recipe.program.get().map(Box::as_ref)
    }
    /// This program expects an expanded buffer of vec4 attributes.
    pub fn polygon_input(&self) -> bool {
        self.polygon_input
    }
}

impl Recipe {
    // A new raster copies its parent's fragment inputs. Keep an existing
    // raster in sync as well, without recompiling either executable.
    pub(super) fn require_texel_storage(&mut self) {
        if let Some(pair) = self.program.get_mut() {
            pair.raster.require_texel_storage();
        }
    }

    pub(super) fn new(mut ops: Vec<Op>, mut cuts: Cuts, fragment_body: usize) -> Self {
        cuts.fragment_body = fragment_body;
        ops.truncate(cuts.position_raw);
        Self {
            vertex: ops.into_boxed_slice(),
            cuts,
            program: OnceLock::new(),
        }
    }

    fn capture(&self, p: &Program, varyings: u8) -> Result<Program> {
        let mut ops = reserve(self.vertex.len() + 2).map_err(oom)?;
        let cuts = &self.cuts;
        let has_size = p.writes_point_size();
        ops.extend_from_slice(&self.vertex[..cuts.clip_start]);
        // Positions and ordinary varyings keep their existing slots.
        // Remap the dense clip channels after the optional size slot.
        for &op in &self.vertex[cuts.clip_start..cuts.clip_end] {
            ops.push(match op {
                Op::VaryingAddress(i) => Op::VaryingAddress(i + u8::from(has_size)),
                _ => op,
            })
        }
        if has_size {
            ops.extend_from_slice(&self.vertex[cuts.clip_end..cuts.point_raw]);
            for dst in 1..4 {
                ops.push(Op::Move { dst, src: 0 });
            }
            ops.extend([Op::VaryingAddress(varyings + 1), Op::StoreVarying]);
        }
        ops.extend_from_slice(&self.vertex[cuts.point_end..]);
        ops.extend([Op::VaryingAddress(0), Op::StoreVarying]);
        // Fail closed if the vertex compiler gains a side-effecting op.
        if ops.iter().any(|op| {
            !matches!(
                op,
                Op::Attribute
                    | Op::AttributeAt(_)
                    | Op::Move { .. }
                    | Op::Push { .. }
                    | Op::SelectWord { .. }
                    | Op::Arithmetic {
                        op: Alu::Fma(..)
                            | Alu::FMul(..)
                            | Alu::FMin(..)
                            | Alu::FMax(..)
                            | Alu::Floor(_)
                            | Alu::RoundEven(_)
                            | Alu::SinTable(_)
                            | Alu::CosTable(_)
                            | Alu::Reciprocal(_)
                            | Alu::ReciprocalSqrt(_)
                            | Alu::FAdd(..)
                            | Alu::FSub(..)
                            | Alu::Sub(..),
                        ..
                    }
                    | Op::VaryingAddress(_)
                    | Op::StoreVarying
            )
        }) {
            return Err(error(1, "polygon capture requires a pure vertex program"));
        }
        let mut code = Vec::new();
        encode_ops(&ops, &mut code)?;
        let mut out = metadata(p)?;
        out.attribute = owned(&p.attribute)?;
        out.attribute_active = p.attribute_active;
        out.position_width = p.position_width;
        out.locations = p.locations;
        out.uv = p.uv.as_deref().map(owned).transpose()?;
        out.color = p.color.as_deref().map(owned).transpose()?;
        let mut slots = vec!["gl_Position"];
        if varyings >= 1 {
            slots.push(
                p.varying
                    .as_deref()
                    .ok_or(error(1, "missing varying name"))?,
            )
        }
        if varyings == 2 {
            slots.push("secondary")
        }
        if has_size {
            slots.push("gl_PointSize")
        }
        slots.extend(
            ["clip0", "clip1"]
                .into_iter()
                .take(p.clip_mask.count_ones().div_ceil(4) as usize),
        );
        out.capture = Some(FeedbackProgram::polygon_capture(
            code,
            &p.vertex_push,
            p.words,
            &slots,
        )?);
        Ok(out)
    }

    fn raster(&self, p: &Program, varyings: u8) -> Result<Program> {
        let mut out = metadata(p)?;
        out.polygon_input = true;
        out.user_discard = p.user_discard;
        out.position_width = 4;
        out.attribute_active = true;
        out.attribute = owned("clip")?;
        out.locations = [
            Some(0),
            (varyings >= 1).then_some(1),
            (varyings == 2).then_some(2),
        ];
        out.uv = (varyings >= 1).then(|| owned("varying0")).transpose()?;
        out.color = (varyings == 2).then(|| owned("varying1")).transpose()?;
        out.varying = p.varying.as_deref().map(owned).transpose()?;
        out.flat_mask = p.flat_mask;
        out.point_size = p.point_size;
        out.point_coord = p.point_coord;
        out.targets
            .try_reserve_exact(p.targets.len())
            .map_err(oom)?;
        for (at, idx, name) in &p.targets {
            out.targets.push((*at, *idx, owned(name)?));
        }
        out.output_mask = p.output_mask;
        out.broadcast = p.broadcast;
        out.advanced = p.advanced;
        out.sampler = p.sampler.as_deref().map(owned).transpose()?;
        out.buffer_class = p.buffer_class;
        out.sampled_binding = p.sampled_binding;
        out.fragment_push
            .try_reserve_exact(p.fragment_push.len())
            .map_err(oom)?;
        out.fragment_push.extend_from_slice(&p.fragment_push);
        let mut ops = reserve(48).map_err(oom)?;
        let mut push = reserve(10).map_err(oom)?;
        push.extend([
            Push::Viewport(0),
            Push::Viewport(0),
            Push::Viewport(1),
            Push::Viewport(1),
            Push::Depth,
            Push::Depth,
        ]);
        for slot in 1..=varyings {
            load(&mut ops, slot, 4);
            ops.extend([Op::VaryingAddress(slot), Op::StoreVarying]);
        }
        if out.point_size {
            let slot = varyings + 1;
            load(&mut ops, slot, 1);
            clamp_point(&mut ops, &mut push)?;
            ops.extend([Op::VaryingAddress(slot), Op::StoreVaryingN(1)]);
        }
        load(&mut ops, 0, 4);
        project(&mut ops, &mut push, true)?;
        encode_ops(&ops, &mut out.code)?;
        out.vertex_push = push;
        out.refresh_push_flags();
        out.fragment_entry = out.code.len();
        out.fragment_schedule = p.fragment_schedule.clone();
        out.fragment_tuples = p
            .fragment_tuples
            .checked_sub(self.cuts.fragment_body)
            .ok_or(error(1, "invalid fragment tuple count"))?;
        out.reused_literals = p.reused_literals;
        out.saved_sample_words = p.saved_sample_words;
        // The only discarded fragment prefix comprises the clip-distance
        // loads/tests already handled by the clipping kernel. The rest is
        // position independent except for externally held BLEND return PCs.
        let start = p.fragment_entry + self.cuts.fragment_body * 16;
        let body = p
            .code
            .get(start..)
            .ok_or(error(1, "invalid fragment offset"))?;
        out.code.try_reserve_exact(body.len()).map_err(oom)?;
        out.code.extend_from_slice(body);
        for (dst, &pc) in out.blend_returns.iter_mut().zip(&p.blend_returns) {
            if pc != 0 {
                *dst = out.fragment_entry
                    + pc.checked_sub(start)
                        .ok_or(error(1, "invalid blend offset"))?;
            }
        }
        Ok(out)
    }

    fn compile(&self, p: &Program) -> Result<PolygonProgram> {
        let varyings = p.varying.is_some() as u8 + p.color.is_some() as u8;
        Ok(PolygonProgram {
            capture: self.capture(p, varyings)?,
            raster: self.raster(p, varyings)?,
            clip: p.clip_mask,
            varyings,
        })
    }
}
fn load(ops: &mut Vec<Op>, slot: u8, width: u8) {
    ops.push(Op::AttributeAt(slot));
    for dst in 0..width {
        ops.push(Op::Move { dst, src: 8 + dst });
    }
}

fn oom<T>(_: T) -> super::super::super::Diagnostic {
    error(1, "out of memory")
}

/// Keep the entire linked namespace, including words visible only to a
/// user's independent feedback request. The application can pass a single
/// immutable value snapshot to all three programs.
fn metadata(p: &Program) -> Result<Program> {
    let mut uniforms = reserve(p.uniforms.len()).map_err(oom)?;
    for u in &p.uniforms {
        uniforms.push(Uniform {
            name: owned(&u.name)?,
            word: u.word,
            components: u.components,
            columns: u.columns,
            array_len: u.array_len,
            scalar: u.scalar,
            initial: u.initial.clone(),
            location: u.location,
        });
    }
    Ok(Program {
        code: Vec::new(),
        fragment_entry: 0,
        fragment_tuples: 0,
        fast_scheduled: false,
        fragment_config: Default::default(),
        idvs_entries: None,
        idvs_wide: (false, false),
        uniform_guards: Vec::new(),
        vs_spec_uniform: None,
        fs_spec_uniform: None,
        mrt_preserves_regs: false,
        vertex_samples: false,
        push_flags: super::PushFlags::default(),
        id: super::next_program_id(),
        fragment_schedule: Default::default(),
        reused_literals: 0,
        saved_sample_words: 0,
        uniforms,
        blocks: p.blocks.clone(),
        words: p.words,
        vertex_push: Vec::new(),
        flat_integer: None,
        captured_inputs: 0,
        fragment_push: Vec::new(),
        attribute: String::new(),
        attribute_active: false,
        attributes: Vec::new(),
        general_attributes: Vec::new(),
        integer_inputs: Default::default(),
        varyings: Vec::new(),
        samplers: Vec::new(),
        sampler_kinds: Vec::new(),
        sampler_places: Vec::new(),
        uniform_locations: false,
        ubuf_vertex_uniforms: Vec::new(),
        ubuf_fragment_uniforms: Vec::new(),
        position_width: 4,
        direct_clip_xy: false,
        affine_pos2d: None,
        linear_pos3d: None,
        tile_position: None,
        locations: [None; 3],
        color: None,
        targets: Vec::new(),
        blend_returns: [0; 8],
        output_mask: 0,
        colorless: false,
        dual_source: false,
        broadcast: false,
        advanced: Default::default(),
        varying: None,
        sampler: None,
        second_sampler: None,
        buffer_class: None,
        sampled_binding: None,
        uv: None,
        depth_restore: false,
        clip_mask: 0,
        user_discard: false,
        quad_helpers: false,
        point_size: false,
        point_coord: false,
        flat_mask: 0,
        capture: None,
        polygon: None,
        polygon_input: false,
        raster_validated: std::sync::atomic::AtomicBool::new(false),
    })
}
