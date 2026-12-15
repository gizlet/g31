//! Per-component liveness and input/output staging for linked shader pairs.
use super::{COLOR_INPUT, Result, Shader, Stage, Value, error, reserve};
use crate::Expr;
use g31_bifrost::isa::{Alu, GraphicsOp as Op, PREFETCH_PADDING};

#[derive(Debug, PartialEq, Eq)]
pub struct Uniform {
    pub name: String,
    /// A scalar or vector occupies 1..=4 words. A column-major mat4
    /// occupies 16 consecutive words and a single GL uniform location.
    pub components: u8,
    /// Uniform offset in the caller's packed f32 input slice.
    pub word: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Push {
    Uniform(u8),
    Literal(u32),
    Viewport(u8),
    Depth,
}

#[derive(Debug)]
pub struct Program {
    code: Vec<u8>,
    fragment_entry: usize,
    uniforms: Vec<Uniform>,
    words: usize,
    vertex_push: Vec<Push>,
    fragment_push: Vec<Push>,
    attribute: String,
    attribute_active: bool,
    position_width: u8,
    locations: [Option<u8>; 3],
    color: Option<String>,
    target: Option<String>,
    varying: Option<String>,
    sampler: Option<String>,
    uv: Option<String>,
    depth_restore: bool,
    clip_mask: u8,
}

impl Program {
    /// Both stages, each with its own prefetch window. VS starts at 0.
    pub fn code(&self) -> &[u8] {
        &self.code
    }
    pub fn fragment_entry(&self) -> usize {
        self.fragment_entry
    }
    pub fn uniforms(&self) -> &[Uniform] {
        &self.uniforms
    }
    /// Report stage membership from the live FAU words produced by the
    /// linker, including uniforms shared by both stages.
    pub fn uses_uniform(&self, stage: Stage, index: usize) -> bool {
        let Some(uniform) = self.uniforms.get(index) else {
            return index == self.uniforms.len()
                && self.sampler.is_some()
                && stage == Stage::Fragment;
        };
        let words = uniform.word..uniform.word + uniform.components;
        let slots = match stage {
            Stage::Vertex => &self.vertex_push,
            Stage::Fragment => &self.fragment_push,
        };
        slots
            .iter()
            .any(|slot| matches!(slot,Push::Uniform(i) if words.contains(i)))
    }
    pub fn uniform_words(&self) -> usize {
        self.words
    }
    pub fn attribute(&self) -> &str {
        &self.attribute
    }
    /// Interface reflection only lists the position when a live output
    /// actually reads it, even when its declaration has a fixed location.
    pub fn active_attribute(&self) -> Option<&str> {
        self.attribute_active.then_some(self.attribute.as_str())
    }
    /// Explicit GLSL locations in logical position, UV, color order.
    /// API bindings and automatic allocation are resolved by the GL linker.
    pub fn attribute_locations(&self) -> [Option<u8>; 3] {
        self.locations
    }
    pub fn position_components(&self) -> u8 {
        self.position_width
    }
    pub fn color_attribute(&self) -> Option<&str> {
        self.color.as_deref()
    }
    pub fn target(&self) -> Option<&str> {
        self.target.as_deref()
    }
    /// If present, store to VS varying index 1 and load from FS varying
    /// index 0, both referencing one packed RGBA32F buffer (stride 16).
    pub fn varying(&self) -> Option<&str> {
        self.varying.as_deref()
    }
    pub fn sampler(&self) -> Option<&str> {
        self.sampler.as_deref()
    }
    pub fn uv_attribute(&self) -> Option<&str> {
        self.uv.as_deref()
    }
    pub fn restores_depth(&self) -> bool {
        self.depth_restore
    }
    pub fn clip_distance_mask(&self) -> u8 {
        self.clip_mask
    }
    pub fn interpolator_count(&self) -> usize {
        usize::from(self.varying.is_some())
            + usize::from(self.color.is_some())
            + (self.clip_mask.count_ones() as usize).div_ceil(4)
    }

    /// Return stage-local push words, padded to complete FAU register
    /// pairs. Do not reuse the corresponding allocations across live draws.
    pub fn push(&self, stage: Stage, viewport: [u32; 2], values: &[f32]) -> Result<Vec<u32>> {
        if values.len() != self.words {
            return Err(error(1, "uniform data size mismatch"));
        }
        if viewport.iter().any(|n| !(1..=65536).contains(n)) {
            return Err(error(1, "invalid viewport"));
        }
        let slots = match stage {
            Stage::Vertex => &self.vertex_push,
            Stage::Fragment => &self.fragment_push,
        };
        let mut data = reserve(slots.len() + 1).map_err(|_| error(1, "out of memory"))?;
        for s in slots {
            data.push(match *s {
                Push::Uniform(i) => values[usize::from(i)].to_bits(),
                Push::Literal(bits) => bits,
                Push::Viewport(axis) => (viewport[usize::from(axis)] as f32 * 0.5).to_bits(),
                Push::Depth => 0.5f32.to_bits(),
            });
        }
        if data.len() % 2 != 0 {
            data.push(0);
        }
        Ok(data)
    }
}

fn owned(name: &str) -> Result<String> {
    let mut s = String::new();
    s.try_reserve_exact(name.len())
        .map_err(|_| error(1, "out of memory"))?;
    s.push_str(name);
    Ok(s)
}

struct Emitter<'a> {
    shader: &'a Shader<'a>,
    instructions: Vec<Op>,
    slots: Vec<Push>,
    assigned: Vec<u8>,
    refs: Vec<u16>,
    uniform_map: [u8; 56],
}

impl Emitter<'_> {
    fn emit(&mut self, op: Op) -> Result<()> {
        if self.instructions.len() >= 4096 {
            return Err(error(1, "shader clause limit"));
        }
        self.instructions.push(op);
        Ok(())
    }

    fn scalar(&mut self, root: usize, target: u8) -> Result<()> {
        let source = self.shader;
        let refs = &mut self.refs;
        refs.fill(0);
        // Order a bounded SSA DAG in postorder. Loading all matrix words
        // in declaration order would exhaust scratch before the first dot.
        let mut order = reserve(root + 1).map_err(|_| error(1, "out of memory"))?;
        let mut pending = reserve(3 * root + 4).map_err(|_| error(1, "out of memory"))?;
        pending.push((root, false));
        while let Some((i, visited)) = pending.pop() {
            if visited {
                order.push(i);
                continue;
            }
            refs[i] += 1;
            if refs[i] != 1 {
                continue;
            }
            pending.push((i, true));
            pending.extend(source.nodes[i].sources().rev().map(|s| (s, false)));
        }
        // Reserve r0..3 for stores and r8..11 for attribute/texel.
        // A second FS interpolant lives in r12..15 across sampling.
        let color = source.stage == Stage::Fragment && source.color_varying.is_some();
        let mut free = if color { 0x00f0u16 } else { 0xf0f0u16 };
        for i in order {
            let line = source.lines[i];
            let e = source.nodes[i];
            if let Expr::Input(_, slot @ (0..4 | COLOR_INPUT..=63)) = e {
                let src = if slot < 4 {
                    8 + slot
                } else {
                    12 + (slot - COLOR_INPUT)
                };
                self.assigned[i] = src;
                if i == root {
                    self.emit(Op::Move { dst: target, src })?;
                }
                continue;
            }
            let dst = if i == root {
                target
            } else {
                if free == 0 {
                    return Err(error(
                        line,
                        "register pressure exceeds scalar graphics limit",
                    ));
                }
                let temp = free.trailing_zeros() as u8;
                free &= !(1 << temp);
                temp
            };
            let r = |node: usize| self.assigned[node];
            let op = match e {
                Expr::Input(_, slot) => Op::Push {
                    dst,
                    word: self.uniform_map[usize::from(slot - 4)],
                },
                Expr::Literal(_, bits) => {
                    let literal = Push::Literal(bits);
                    let slot = if let Some(n) = self.slots.iter().position(|x| *x == literal) {
                        n
                    } else {
                        if self.slots.len() == 64 {
                            return Err(error(line, "push constant limit"));
                        }
                        self.slots.push(literal);
                        self.slots.len() - 1
                    };
                    Op::Push {
                        dst,
                        word: slot as u8,
                    }
                }
                Expr::FAdd(x, y) => Op::Arithmetic {
                    dst,
                    op: Alu::FAdd(r(x), r(y)),
                },
                Expr::FSub(x, y) => Op::Arithmetic {
                    dst,
                    op: Alu::FSub(r(x), r(y)),
                },
                Expr::FMul(x, y) => Op::Arithmetic {
                    dst,
                    op: Alu::FMul(r(x), r(y)),
                },
                Expr::Fma(x, y, z) => Op::Arithmetic {
                    dst,
                    op: Alu::Fma(r(x), r(y), r(z)),
                },
                _ => return Err(error(line, "invalid graphics instruction type")),
            };
            self.emit(op)?;
            self.assigned[i] = dst;
            for s in e.sources() {
                self.refs[s] -= 1;
                let reg = self.assigned[s];
                if self.refs[s] == 0 && (reg < 8 || !color && reg >= 12) {
                    free |= 1 << reg;
                }
            }
        }
        Ok(())
    }

    fn pack_vector(&mut self, value: Value) -> Result<()> {
        for i in 0..4 {
            if i < value.len {
                self.scalar(value.idx[i], i as u8)?;
            } else {
                self.emit(Op::Move {
                    dst: i as u8,
                    src: 0,
                })?;
            }
        }
        Ok(())
    }

    fn stage(&mut self, write_varying: bool, clip: u8) -> Result<()> {
        match self.shader.stage {
            Stage::Vertex => {
                let reads_position = live_inputs(self.shader, write_varying) & 15 != 0;
                if self.shader.color.is_some() {
                    // The three attributes use distinct XYZ1, UV01 and
                    // RGBA descriptors. Preserve both varying exports
                    // before reusing the input lanes for position math.
                    for index in [1, 2] {
                        self.emit(Op::AttributeAt(index))?;
                        for i in 0..4 {
                            self.emit(Op::Move { dst: i, src: 8 + i })?;
                        }
                        self.emit(Op::VaryingAddress(index))?;
                        self.emit(Op::StoreVarying)?;
                    }
                    if reads_position {
                        self.emit(Op::AttributeAt(0))?;
                    }
                } else if reads_position {
                    self.emit(Op::Attribute)?;
                }
                if write_varying && self.shader.color.is_none() {
                    self.pack_vector(
                        self.shader
                            .varying
                            .ok_or(error(1, "missing vertex varying"))?,
                    )?;
                    self.emit(Op::VaryingAddress(1))?;
                    self.emit(Op::StoreVarying)?;
                }
                // Densely pack only enabled distances. A full precision
                // varying stores four distances in ascending plane order.
                let mut slot = 1 + u8::from(write_varying);
                let mut group = Value {
                    idx: [0; 16],
                    len: 0,
                };
                for plane in 0..8 {
                    if clip & (1 << plane) == 0 {
                        continue;
                    }
                    group.idx[group.len] =
                        self.shader.clip[plane].ok_or(error(1, "missing clip output"))?;
                    group.len += 1;
                    if group.len == 4 || plane == 7 - clip.leading_zeros() as usize {
                        self.pack_vector(group)?;
                        self.emit(Op::VaryingAddress(slot))?;
                        self.emit(Op::StoreVarying)?;
                        group.len = 0;
                        slot += 1;
                    }
                }
                self.pack_vector(self.shader.main)?;
                if self.shader.nodes[self.shader.main.idx[3]]
                    != Expr::Literal(crate::Type::F32, 1f32.to_bits())
                {
                    // Mali position records contain (window.xyz, 1/W).
                    // Limit reciprocal magnitudes before perspective divide
                    // so even signed zero does not generate huge infinities.
                    // G31 (v7) implements native FRCP.f32.
                    self.emit(Op::Arithmetic {
                        dst: 3,
                        op: Alu::Reciprocal(3),
                    })?;
                    for (bound, op) in [(-32768f32, Alu::FMax(3, 4)), (32768f32, Alu::FMin(3, 4))] {
                        if self.slots.len() >= 64 {
                            return Err(error(1, "perspective constants exceed push limit"));
                        }
                        let word = self.slots.len() as u8;
                        self.slots.push(Push::Literal(bound.to_bits()));
                        self.emit(Op::Push { dst: 4, word })?;
                        self.emit(Op::Arithmetic { dst: 3, op })?;
                    }
                    for axis in 0..3 {
                        self.emit(Op::Arithmetic {
                            dst: axis,
                            op: Alu::FMul(axis, 3),
                        })?;
                    }
                }
                for axis in 0..3 {
                    self.emit(Op::Viewport(axis))?;
                }
                self.emit(Op::VaryingAddress(0))?;
                self.emit(Op::StoreVarying)?;
            }
            Stage::Fragment => {
                let mut count = clip.count_ones() as u8;
                let mut slot = u8::from(write_varying);
                while count > 0 {
                    self.emit(Op::InterpolateClip(slot))?;
                    for lane in 0..count.min(4) {
                        self.emit(Op::DiscardNegative(lane))?;
                    }
                    count = count.saturating_sub(4);
                    slot += 1;
                }
                if self.shader.color_varying.is_some() {
                    self.emit(Op::InterpolateClip(1))?;
                    for i in 0..4 {
                        self.emit(Op::Move {
                            dst: 12 + i,
                            src: 8 + i,
                        })?;
                    }
                }
                if write_varying {
                    self.emit(Op::Interpolate)?;
                }
                if self.shader.sampler.is_some() {
                    self.emit(Op::Sample2D)?;
                    if !self.shader.main.idx[..4]
                        .iter()
                        .enumerate()
                        .all(|(i, &node)| {
                            self.shader.nodes[node] == Expr::Input(crate::Type::F32, i as u8)
                        })
                    {
                        // Preserve sampled lanes in the input registers before
                        // the ALU writes the final blend staging vector.
                        for i in 0..4 {
                            self.emit(Op::Move { dst: 8 + i, src: i })?;
                        }
                        self.pack_vector(self.shader.main)?;
                    }
                } else {
                    self.pack_vector(self.shader.main)?;
                }
                self.emit(Op::AlphaTest)?;
                self.emit(Op::Blend)?;
            }
        }
        Ok(())
    }
}

pub(super) fn live_inputs(shader: &Shader<'_>, include_varying: bool) -> u64 {
    let mut live = [false; super::MAX_NODES];
    // Plane enables may change between draws. Keep one uniform layout
    // across enabled masks even when a uniform is used by clips only.
    for &root in shader.clip.iter().flatten() {
        live[root] = true;
    }
    for root in [
        Some(shader.main),
        shader.varying.filter(|_| include_varying),
    ]
    .into_iter()
    .flatten()
    {
        for &id in &root.idx[..root.len] {
            live[id] = true;
        }
    }
    let mut mask = 0u64;
    for (i, &node) in shader.nodes.iter().enumerate().rev() {
        if !live[i] {
            continue;
        }
        if let Expr::Input(_, index) = node {
            mask |= 1 << index;
        }
        for dep in node.sources() {
            live[dep] = true;
        }
    }
    mask
}

fn build(
    shader: &Shader<'_>,
    uniforms: &mut Vec<Uniform>,
    words: &mut usize,
    varying: bool,
    clip: u8,
    code: &mut Vec<u8>,
) -> Result<Vec<Push>> {
    let oom = |_| error(1, "out of memory");
    let mut slots = reserve(64).map_err(oom)?;
    if shader.stage == Stage::Vertex {
        for axis in 0..2 {
            slots.extend([Push::Viewport(axis); 2]);
        }
        // The depth range can be changed at draw time. Never intern
        // shader literals into these two mutable viewport words.
        slots.extend([Push::Depth; 2]);
    }
    let live = live_inputs(shader, varying) >> 4;
    let mut cursor = 0;
    let mut uniform_map = [0; 56];
    for u in &shader.uniforms {
        let input = cursor;
        cursor += u.width;
        if (live >> input) & ((1 << u.width) - 1) == 0 {
            continue;
        }
        for i in 0..u.width {
            uniform_map[input + i] = (slots.len() + i) as u8;
        }
        let start = if let Some(old) = uniforms.iter().find(|old| old.name == u.name) {
            if usize::from(old.components) != u.width {
                return Err(error(u.line, "uniform type differs between stages"));
            }
            old.word
        } else {
            if *words + u.width > 112 {
                return Err(error(u.line, "linked uniform limit"));
            }
            let word = *words as u8;
            uniforms.push(Uniform {
                name: owned(u.name)?,
                components: u.width as u8,
                word,
            });
            *words += u.width;
            word
        };
        slots.extend((0..u.width as u8).map(|i| Push::Uniform(start + i)));
    }
    let mut emitter = Emitter {
        shader,
        slots,
        uniform_map,
        instructions: reserve(4096).map_err(oom)?,
        assigned: reserve(shader.nodes.len()).map_err(oom)?,
        refs: reserve(shader.nodes.len()).map_err(oom)?,
    };
    emitter.assigned.resize(shader.nodes.len(), 0);
    emitter.refs.resize(shader.nodes.len(), 0);
    emitter.stage(varying, clip)?;
    let ops = &emitter.instructions;
    code.try_reserve_exact(16 * ops.len() + PREFETCH_PADDING)
        .map_err(|_| error(1, "code allocation failed"))?;
    for (i, op) in ops.iter().enumerate() {
        let bytes = op
            .encode(ops.get(i + 1).copied())
            .map_err(|_| error(1, "graphics encoding failed"))?;
        code.extend_from_slice(&bytes);
    }
    code.resize(code.len() + PREFETCH_PADDING, 0);
    Ok(emitter.slots)
}

pub fn link(vertex: &Shader<'_>, fragment: &Shader<'_>) -> Result<Program> {
    link_with_clip_distances(vertex, fragment, 0)
}

/// Build a draw variant. The mask is the GL_CLIP_DISTANCEi enable state,
/// independent of which expressions the vertex shader declares.
pub fn link_with_clip_distances(
    vertex: &Shader<'_>,
    fragment: &Shader<'_>,
    mask: u8,
) -> Result<Program> {
    if (vertex.stage, fragment.stage) != (Stage::Vertex, Stage::Fragment) {
        return Err(error(1, "expected vertex and fragment stages"));
    }
    if vertex.language != fragment.language {
        return Err(error(1, "language version mismatch"));
    }
    if mask & !vertex.clip_outputs() != 0 {
        return Err(error(1, "enabled clip distance has no vertex output"));
    }
    for declared in &vertex.uniforms {
        if Some(declared.name) == fragment.sampler {
            return Err(error(declared.line, "sampler type mismatch"));
        }
        if let Some(other) = fragment.uniforms.iter().find(|d| d.name == declared.name)
            && other.width != declared.width
        {
            return Err(error(other.line, "uniform type differs between stages"));
        }
    }
    let varying = if let Some(input) = fragment
        .input
        .filter(|_| live_inputs(fragment, false) & 15 != 0)
    {
        let output = vertex
            .output
            .ok_or(error(input.line, "fragment input has no producer"))?;
        if input.width != output.width || input.name != output.name {
            return Err(error(input.line, "varying interface mismatch"));
        }
        Some(owned(input.name)?)
    } else {
        None
    };
    let color = match (vertex.color_varying, fragment.color_varying) {
        (Some(output), Some(input))
            if input.name == output.name && input.width == output.width && varying.is_some() =>
        {
            Some(owned(
                vertex
                    .color
                    .ok_or(error(output.line, "missing color attribute"))?
                    .name,
            )?)
        }
        (None, None) => None,
        _ => return Err(error(1, "color varying interface mismatch")),
    };
    let mut code = Vec::new();
    let mut words = 0;
    let mut uniforms = reserve(112).map_err(|_| error(1, "out of memory"))?;
    let vertex_push = build(
        vertex,
        &mut uniforms,
        &mut words,
        varying.is_some(),
        mask,
        &mut code,
    )?;
    let fragment_entry = code.len();
    let fragment_push = build(
        fragment,
        &mut uniforms,
        &mut words,
        varying.is_some(),
        mask,
        &mut code,
    )?;
    let position = vertex.input.ok_or(error(1, "missing position"))?;
    Ok(Program {
        code,
        depth_restore: false,
        clip_mask: mask,
        fragment_entry,
        uniforms,
        words,
        vertex_push,
        fragment_push,
        attribute: owned(position.name)?,
        attribute_active: live_inputs(vertex, varying.is_some()) & ((1 << position.width) - 1) != 0,
        position_width: position.width as u8,
        locations: vertex.locations,
        color,
        uv: vertex
            .uv
            .filter(|_| vertex.color.is_some() || live_inputs(vertex, varying.is_some()) & 12 != 0)
            .map(|d| owned(d.name))
            .transpose()?,
        target: fragment.output.map(|d| owned(d.name)).transpose()?,
        sampler: fragment.sampler.map(owned).transpose()?,
        varying,
    })
}

/// Driver-internal D24S8 restore program. The two sampled views alias
/// a separate immutable snapshot. The RGBA8 view provides the stencil
/// byte through A, the Z24X8 view returns normalized depth directly.
/// This shader exports only depth and stencil. It cannot write color.
pub fn depth_restore() -> Result<Program> {
    let vs = super::compile_shader(
        Stage::Vertex,
        include_str!("../../../tests/shaders/sampled.vert"),
    )?;
    let fs = super::compile_sampled_fragment(include_str!("../../../tests/shaders/sampled.frag"))?;
    let mut program = link(&vs, &fs)?;
    program.code.truncate(program.fragment_entry);
    let instructions = [
        Op::Interpolate,
        Op::Sample2D,
        Op::SampleDepth,
        Op::Push { dst: 5, word: 0 },
        Op::Arithmetic {
            dst: 6,
            op: Alu::FMul(3, 5),
        },
        Op::StencilInteger,
        Op::AlphaTest,
        Op::EmitDepthStencil,
    ];
    program
        .code
        .try_reserve_exact(instructions.len() * 16 + PREFETCH_PADDING)
        .map_err(|_| error(1, "out of memory"))?;
    for (i, op) in instructions.iter().enumerate() {
        program.code.extend_from_slice(
            &op.encode(instructions.get(i + 1).copied())
                .map_err(|_| error(1, "invalid depth restore clause"))?,
        );
    }
    program
        .code
        .resize(program.code.len() + PREFETCH_PADDING, 0);
    program
        .fragment_push
        .push(Push::Literal(255.0f32.to_bits()));
    program.target = None;
    program.depth_restore = true;
    Ok(program)
}
