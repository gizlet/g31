//! A standalone stream-out vertex program with the same linked uniform and
//! attribute locations as the optional raster program. It exports the raw
//! GLSL values before clipping, perspective division or viewport conversion.
use super::*;

#[derive(Debug, PartialEq, Eq)]
pub struct FeedbackOutput {
    pub name: String,
    pub components: u8,
    pub buffer: u8,
    pub offset: u32,
}

#[derive(Debug, PartialEq, Eq)]
pub struct FeedbackVarying {
    pub name: String,
    pub scalar: blocks::Scalar,
    /// Rows and columns, and the number of array elements in the public GL query.
    pub components: u8,
    pub columns: u8,
    pub size: u16,
}

/// The form of a general vertex shader that writes to buffers.
#[derive(Clone, Copy, Debug)]
pub struct CaptureStage {
    pub wide_registers: bool,
    /// Memory that a thread needs.
    pub private_bytes: u32,
    pub samples: bool,
}

#[derive(Debug)]
pub struct FeedbackProgram {
    pub(super) code: Vec<u8>,
    pub(super) push: Vec<Push>,
    pub(super) words: usize,
    pub(super) outputs: Vec<FeedbackOutput>,
    pub(super) varyings: Vec<FeedbackVarying>,
    pub(super) strides: Vec<u32>,
    pub(super) interleaved: bool,
    /// None for a program that is not general.
    pub(super) stage: Option<CaptureStage>,
}

impl FeedbackProgram {
    pub(super) fn polygon_capture(
        code: Vec<u8>,
        source: &[Push],
        words: usize,
        names: &[&str],
    ) -> Result<Self> {
        let oom = |_| error(1, "out of memory");
        let mut push = reserve(source.len()).map_err(oom)?;
        push.extend_from_slice(source);
        let mut outputs = reserve(names.len()).map_err(oom)?;
        let mut varyings = reserve(names.len()).map_err(oom)?;
        for (i, name) in names.iter().enumerate() {
            outputs.push(FeedbackOutput {
                name: owned(name)?,
                components: 4,
                buffer: 0,
                offset: i as u32 * 16,
            });
            varyings.push(FeedbackVarying {
                name: owned(name)?,
                scalar: blocks::Scalar::Float,
                components: 4,
                columns: 1,
                size: 1,
            });
        }
        Ok(Self {
            code,
            push,
            words,
            outputs,
            varyings,
            strides: vec![names.len() as u32 * 16],
            interleaved: true,
            stage: None,
        })
    }
    pub fn code(&self) -> &[u8] {
        &self.code
    }
    pub fn outputs(&self) -> &[FeedbackOutput] {
        &self.outputs
    }
    pub fn varyings(&self) -> &[FeedbackVarying] {
        &self.varyings
    }
    pub fn strides(&self) -> &[u32] {
        &self.strides
    }
    pub fn interleaved(&self) -> bool {
        self.interleaved
    }
    pub fn stage(&self) -> Option<CaptureStage> {
        self.stage
    }
    /// Whether a general form loads some uniforms from memory.
    pub fn uses_uniform_buffer(&self) -> bool {
        self.push.contains(&Push::UniformBufferLo)
    }
    /// The constants of a general form. Returns their number.
    pub fn push_into(
        &self,
        values: &[f32],
        uniforms: u64,
        instance: u32,
        out: &mut [u32; 64],
    ) -> Result<usize> {
        if values.len() != self.words || instance > i32::MAX as u32 {
            return Err(error(1, "uniform data size mismatch"));
        }
        push_words(&self.push, [1; 2], values, uniforms, Some(instance), out)
    }
    pub fn push(&self, values: &[f32]) -> Result<Vec<u32>> {
        if values.len() != self.words {
            return Err(error(1, "uniform data size mismatch"));
        }
        let mut words = reserve(self.push.len() + 1).map_err(|_| error(1, "out of memory"))?;
        for slot in &self.push {
            words.push(match *slot {
                Push::Literal(v) => v,
                Push::Draw(_) => return Err(error(1, "draw system input in vertex feedback")),
                Push::PrimitiveId => return Err(error(1, "fragment input in vertex feedback")),
                Push::InstanceId | Push::FlatInstance(_) | Push::FlatInteger => {
                    return Err(error(1, "instance input requires separate captures"));
                }
                Push::TexelCount | Push::TexelExtent => {
                    return Err(error(1, "texel buffer only valid in fragment shader"));
                }
                Push::Uniform(i) => values[i as usize].to_bits(),
                Push::UniformF16Pair(lo, hi) => {
                    pack_v2f16(values[lo as usize], values[hi as usize])
                }
                Push::UniformF16ConstHi(lo, hi) => {
                    u32::from(super::f32_to_f16(values[lo as usize])) | (u32::from(hi) << 16)
                }
                Push::UniformBufferLo
                | Push::UniformBufferHi
                | Push::FragCoordYScale
                | Push::FragCoordYBias => {
                    return Err(error(1, "uniform buffer in vertex feedback unsupported"));
                }
                Push::AlphaReference => return Err(error(1, "fragment alpha in vertex feedback")),
                Push::Block(_) => return Err(error(1, "unresolved feedback block word")),
                // The first three register pairs remain reserved but no
                // transform-feedback code reads the viewport or depth range.
                Push::Viewport(_) | Push::Depth => 0,
            });
        }
        if !words.len().is_multiple_of(2) {
            words.push(0);
        }
        Ok(words)
    }
}

#[derive(Clone, Copy)]
#[allow(clippy::large_enum_variant)]
enum Source {
    Vector(Value),
    Attribute(u8),
}

fn blank_program(v: &Shader<'_>) -> Result<Program> {
    let pos = v.input.ok_or(error(1, "missing vertex input"))?;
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
        uniforms: reserve(56).map_err(|_| error(1, "out of memory"))?,
        blocks: Default::default(),
        words: 0,
        vertex_push: Vec::new(),
        flat_integer: None,
        captured_inputs: 0,
        fragment_push: Vec::new(),
        attribute: owned(pos.name)?,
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
        position_width: pos.width as u8,
        direct_clip_xy: false,
        affine_pos2d: None,
        linear_pos3d: None,
        tile_position: None,
        locations: v.locations,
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

fn capture(v: &Shader<'_>, name: &str) -> Result<(Source, u8, u8)> {
    if name == "gl_PointSize" {
        let value = v.point_size.ok_or(error(1, "unassigned gl_PointSize"))?;
        return Ok((Source::Vector(Value::single(value)), 1, 1));
    }
    if name == "gl_Position" {
        if v.main.len != 4 {
            return Err(error(1, "unassigned gl_Position"));
        }
        return Ok((Source::Vector(v.main), 4, 1));
    }
    if let Some(d) = v.output.filter(|d| d.name == name) {
        let source = if v.color.is_some() {
            Source::Attribute(1)
        } else {
            Source::Vector(v.varying.ok_or(error(d.line, "unassigned vertex output"))?)
        };
        return Ok((source, d.width as u8, 1));
    }
    if v.color_varying.is_some_and(|d| d.name == name) {
        return Ok((Source::Attribute(2), 4, 1));
    }
    if let Some((decl, value)) = v.extra.iter().find(|(d, _)| d.name == name) {
        return Ok((
            Source::Vector(value.ok_or(error(decl.line, "unassigned vertex output"))?),
            decl.width as u8,
            1,
        ));
    }
    let max = v.clip_count as usize;
    let (start, len) = if name == "gl_ClipDistance" {
        (0, max)
    } else {
        let index = name
            .strip_prefix("gl_ClipDistance[")
            .and_then(|n| n.strip_suffix(']'))
            .filter(|n| n.len() == 1)
            .and_then(|n| n.parse::<usize>().ok())
            .ok_or(error(1, "unknown transform feedback varying"))?;
        (index, 1)
    };
    if len == 0 || start + len > max {
        return Err(error(1, "invalid clip-distance capture"));
    }
    let mut value = Value::floats(len, 1);
    for i in 0..len {
        value.idx[i] = v.clip[start + i].ok_or(error(1, "unassigned clip distance"))?;
    }
    Ok((Source::Vector(value), 1, len as u8))
}

/// Link a GL vertex stage with captured varyings and an optional fragment
/// stage. The order of names is also the query and storage order.
pub fn link_with_feedback(
    vertex: &Shader<'_>,
    fragment: Option<&Shader<'_>>,
    clip: u8,
    bindings: &[(&str, u32, u32)],
    enabled: u8,
    names: &[&str],
    interleaved: bool,
) -> Result<Program> {
    unbound(
        vertex,
        fragment,
        clip,
        bindings,
        enabled,
        names,
        interleaved,
    )?
    .bind_blocks(vertex, fragment)
}

/// Generated pipelines must link the application VS with the original
/// fragment stage before allocating the shared block tail.
pub(super) fn unbound(
    vertex: &Shader<'_>,
    fragment: Option<&Shader<'_>>,
    clip: u8,
    bindings: &[(&str, u32, u32)],
    enabled: u8,
    names: &[&str],
    interleaved: bool,
) -> Result<Program> {
    if vertex.stage != Stage::Vertex || vertex.language == Language::Spirv {
        return Err(error(1, "transform feedback requires a GLSL vertex shader"));
    }
    if let Some(fragment) = fragment.filter(|f| vertex.general && f.general) {
        let request = general::capture::Request::new(vertex, names, interleaved)?;
        let request = (!names.is_empty()).then_some(request);
        return general::link_general(vertex, fragment, clip, enabled, bound(bindings), request);
    }
    if !names.is_empty() && !vertex.attributes.is_empty() {
        return Err(error(1, "capture with four input arrays is unsupported"));
    }
    if !names.is_empty() && vertex.integer.active() {
        return Err(error(
            1,
            "integer forwarding is unavailable for captured vertices",
        ));
    }
    let mut program = if let Some(fs) = fragment {
        link_indexed(vertex, fs, clip, bindings, enabled)?
    } else if !names.is_empty() {
        blank_program(vertex)?
    } else {
        return Err(error(1, "missing fragment shader or feedback outputs"));
    };
    if names.is_empty() {
        return Ok(program);
    }
    if names.len() > if interleaved { 16 } else { 4 } {
        return Err(error(1, "too many transform feedback outputs"));
    }
    let oom = |_| error(1, "out of memory");
    let mut outputs = reserve(16).map_err(oom)?;
    let mut varyings = reserve(names.len()).map_err(oom)?;
    let mut sources = reserve(16).map_err(oom)?;
    let mut strides = reserve(4).map_err(oom)?;
    strides.resize(if interleaved { 1 } else { names.len() }, 0u32);
    let mut live = [false; super::super::MAX_NODES];
    for (i, &name) in names.iter().enumerate() {
        if names[..i].contains(&name)
            || (name.starts_with("gl_ClipDistance[") && names.contains(&"gl_ClipDistance"))
        {
            return Err(error(1, "overlapping transform feedback outputs"));
        }
        let (source, components, size) = capture(vertex, name)?;
        let count = components * size;
        if !interleaved && count > 4 {
            return Err(error(1, "separate output exceeds four components"));
        }
        varyings.push(FeedbackVarying {
            name: owned(name)?,
            scalar: blocks::Scalar::Float,
            components,
            columns: 1,
            size: size.into(),
        });
        let buffer = if interleaved { 0 } else { i };
        for start in (0..count).step_by(4) {
            if outputs.len() == 16 {
                return Err(error(1, "feedback store limit"));
            }
            let width = (count - start).min(4);
            let offset = strides[buffer];
            strides[buffer] += u32::from(width) * 4;
            outputs.push(FeedbackOutput {
                name: owned(name)?,
                components: width,
                buffer: buffer as u8,
                offset,
            });
            let part = match source {
                Source::Vector(v) => {
                    let mut part = Value::floats(width as usize, 1);
                    for lane in 0..part.len {
                        part.idx[lane] = v.idx[start as usize + lane];
                        live[part.idx[lane]] = true;
                    }
                    Source::Vector(part)
                }
                other => other,
            };
            sources.push(part);
        }
    }
    let inputs = dependencies(vertex, &mut live);
    if inputs & (1u128 << super::super::INSTANCE_INPUT) != 0 {
        return Err(error(
            1,
            "capturing gl_InstanceID requires per-instance feedback",
        ));
    }
    let mut emitter = prepare(
        vertex,
        &mut program.uniforms,
        &mut program.words,
        inputs,
        &live,
    )?;
    for (i, source) in sources.into_iter().enumerate() {
        match source {
            Source::Vector(value) => {
                if inputs & 15 != 0 {
                    emitter.emit(Op::Attribute)?;
                }
                for (lane, &id) in value.idx[..value.len].iter().enumerate() {
                    emitter.scalar(id, lane as u8)?;
                }
            }
            Source::Attribute(slot) => {
                emitter.emit(Op::AttributeAt(slot))?;
                for lane in 0..outputs[i].components {
                    emitter.emit(Op::Move {
                        dst: lane,
                        src: 8 + lane,
                    })?;
                }
            }
        }
        emitter.emit(Op::VaryingAddress(i as u8))?;
        emitter.emit(Op::StoreVaryingN(outputs[i].components))?;
    }
    let mut code = Vec::new();
    let (push, _) = encode(emitter, &mut code)?;
    program.attribute_active |= inputs & ((1 << program.position_width) - 1) != 0;
    if let Some(uv) = vertex
        .uv
        .filter(|_| vertex.color.is_some() || inputs & 12 != 0)
    {
        program.uv = Some(owned(uv.name)?);
    }
    if let Some(color) = vertex.color {
        program.color = Some(owned(color.name)?);
    }
    program.capture = Some(FeedbackProgram {
        code,
        push,
        words: program.words,
        outputs,
        varyings,
        strides,
        interleaved,
        stage: None,
    });
    Ok(program)
}
