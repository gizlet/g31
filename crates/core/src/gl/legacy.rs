//! Compatibility state and display lists. Compiled commands own copied
//! arguments. A call records a name, never the current body of that list.
use super::{
    dispatch::current,
    objects::*,
    texture::{self, OLD_UNITS, UNIT0},
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

pub(super) mod alpha;
#[cfg(test)]
mod arrays_test;
mod attrib;
mod entry;
mod matrix;
pub(super) mod replay;
pub(super) use entry::lookup;
#[cfg(test)]
mod routing_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod texture_tests;

const INVALID_ENUM: u32 = 0x500;
const COMPILE: u32 = 0x1300;
const COMPILE_AND_EXECUTE: u32 = 0x1301;
const MAX_NAMES: usize = 65536;
const LIST_BYTES: usize = 64 << 20;
pub(super) const MAX_VERTICES: usize = 65536;
const MAX_NESTING: usize = 64;
const REPLAY_BUDGET: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Vertex {
    pub position: [f32; 4],
    pub color: [f32; 4],
    pub texcoord: [f32; 4],
    pub normal: [f32; 3],
    pub edge: bool,
}

#[derive(Clone)]
enum Op {
    Begin(u32),
    End,
    Vertex([f32; 4]),
    Color([f32; 4]),
    CurrentAttribute(super::vertex::CurrentAttribute),
    Texcoord(u32, [f32; 4]),
    ActiveTexture(u32),
    TextureParameter(u32, u32, texture::Value),
    Upload(Arc<texture::Upload>),
    Copy(g31_abi::copy::Request),
    Normal([f32; 3]),
    Edge(bool),
    Matrix(Arc<matrix::Op>),
    EnableTexture(bool),
    EnableAlpha(bool),
    AlphaFunc(u32, f32),
    PushAttrib(u32),
    PopAttrib,
    EnableRaster(u32, bool),
    Discard(bool),
    Query(u32, Option<u32>),
    BindTexture(u32, u32),
    ReadBuffer(u32),
    DrawBuffer(u32),
    DrawBuffers(Arc<[u32]>),
    ColorState(Option<u32>, super::raster::ColorUpdate),
    PrimitiveChange(super::raster::primitive::Change),
    Base(u32),
    Call(u32),
    Calls(Arc<[u32]>),
    Invalid(u32),
}

struct Body {
    ops: Vec<Op>,
    bytes: usize,
    budget: Arc<AtomicUsize>,
}

impl Drop for Body {
    fn drop(&mut self) {
        self.budget.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

impl Body {
    fn push(&mut self, op: &Op) -> Result<()> {
        let payload = match op {
            Op::Calls(names) | Op::DrawBuffers(names) => std::mem::size_of_val(names.as_ref()),
            Op::Matrix(_) => size_of::<matrix::Op>(),
            Op::Upload(data) => size_of::<texture::Upload>()
                .checked_add(data.byte_len())
                .ok_or(OUT_OF_MEMORY)?,
            _ => 0,
        };
        let bytes = size_of::<Op>().checked_add(payload).ok_or(OUT_OF_MEMORY)?;
        self.budget
            .try_update(Ordering::AcqRel, Ordering::Acquire, |v| {
                v.checked_add(bytes).filter(|n| *n <= LIST_BYTES)
            })
            .map_err(|_| OUT_OF_MEMORY)?;
        self.bytes += bytes;
        self.ops.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        self.ops.push(op.clone());
        Ok(())
    }
}

/// One namespace for a share group. An empty generated list occupies a name
/// even before its first definition. Readers retain the last committed body.
#[derive(Default)]
pub(super) struct Lists {
    names: BTreeMap<u32, Option<Arc<Body>>>,
    budget: Arc<AtomicUsize>,
}

impl Lists {
    fn generate(&mut self, n: i32) -> Result<u32> {
        let n = usize::try_from(n).map_err(|_| INVALID_VALUE)?;
        if n == 0 || n > MAX_NAMES - self.names.len() {
            return Ok(0);
        }
        let mut first = 1u64;
        for &name in self.names.keys() {
            if u64::from(name) >= first + n as u64 {
                break;
            }
            first = u64::from(name) + 1;
        }
        let end = first + n as u64;
        if end > u64::from(u32::MAX) + 1 {
            return Ok(0);
        }
        for name in first..end {
            self.names.insert(name as u32, None);
        }
        Ok(first as u32)
    }

    fn delete(&mut self, start: u32, count: i32) -> Result<()> {
        let count = u32::try_from(count).map_err(|_| INVALID_VALUE)?;
        if count > 0 {
            let end = start.saturating_add(count - 1);
            self.names.retain(|&name, _| name < start || name > end);
        }
        Ok(())
    }
}

struct Builder {
    name: u32,
    mode: u32,
    inside: bool,
    failed: bool,
    body: Body,
}

pub(super) struct State {
    pub alpha: alpha::State,
    attributes: Vec<attrib::Saved>,
    matrices: matrix::Stacks,
    current: Vertex,
    enabled: u32,
    primitive_units: Option<u32>,
    bindings: [u32; OLD_UNITS],
    other_coords: [[f32; 4]; OLD_UNITS - 1],
    primitive: Option<u32>,
    vertices: Vec<Vertex>,
    overflow: bool,
    base: u32,
    compiler: Option<Builder>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            alpha: alpha::State::default(),
            attributes: Vec::new(),
            matrices: matrix::Stacks::default(),
            current: Vertex {
                position: [0., 0., 0., 1.],
                color: [1.; 4],
                texcoord: [0., 0., 0., 1.],
                normal: [0., 0., 1.],
                edge: true,
            },
            enabled: 0,
            primitive_units: None,
            bindings: [0; OLD_UNITS],
            other_coords: [[0., 0., 0., 1.]; OLD_UNITS - 1],
            primitive: None,
            vertices: Vec::new(),
            overflow: false,
            base: 0,
            compiler: None,
        }
    }
}

impl State {
    pub(super) fn model_view_projection(&self) -> [f32; 16] {
        self.matrices.mvp()
    }
    pub(super) fn compiling(&self) -> bool {
        self.compiler.is_some()
    }
    pub fn in_begin(&self) -> bool {
        self.primitive.is_some() || self.compiler.as_ref().is_some_and(|list| list.inside)
    }
    pub(super) fn edge_flag(&self) -> bool {
        self.current.edge
    }
    pub fn texture_2d_enabled(&self) -> bool {
        self.enabled & (1 << self.matrices.unit) != 0
    }

    pub(super) fn select_texture(&mut self, index: usize) {
        self.matrices.unit = index;
    }
    pub(super) fn bound_texture(&mut self, index: usize, name: u32) {
        self.bindings[index] = name;
    }

    pub(super) fn texture_stage(&self) -> Result<Option<usize>> {
        // The current generated program implements a single texture stage.
        // Reject a multi-stage combination before appending any triangles.
        let enabled = self.primitive_units.unwrap_or(self.enabled);
        match enabled.count_ones() {
            0 => Ok(None),
            1 => Ok(Some(enabled.trailing_zeros() as usize)),
            _ => Err(INVALID_OPERATION),
        }
    }

    fn coordinate(&self, index: usize) -> &[f32; 4] {
        if index == 0 {
            &self.current.texcoord
        } else {
            &self.other_coords[index - 1]
        }
    }
    pub fn integer(&self, name: u32) -> Result<i32> {
        if self.in_begin() {
            return Err(INVALID_OPERATION);
        }
        match name {
            0xb43 => Ok(self.current.edge.into()),
            0x0b30 => Ok(self.compiler.as_ref().map_or(0, |list| list.mode as i32)),
            0x0b31 => Ok(MAX_NESTING as i32),
            0x0b32 => Ok(self.base as i32),
            0x0b33 => Ok(self.compiler.as_ref().map_or(0, |list| list.name as i32)),
            0x0de1 => Ok(i32::from(self.texture_2d_enabled())),
            alpha::TEST => Ok(self.alpha.enabled.into()),
            0x0bb0 => Ok(self.attributes.len() as i32),
            0x0d35 => Ok(attrib::MAX as i32),
            0x0bc1 => Ok(self.alpha.func as i32),
            alpha::REFERENCE => {
                Ok((f64::from(self.alpha.reference) * f64::from(i32::MAX)).round() as i32)
            }
            0x84e0 => Ok((UNIT0 + self.matrices.unit as u32) as i32),
            0x8069 => Ok(self.bindings[self.matrices.unit] as i32),
            _ => self.matrices.integer(name),
        }
    }

    fn append(&mut self, position: [f32; 4]) -> Result<()> {
        if self.primitive.is_none() {
            return Err(INVALID_OPERATION);
        }
        if self.vertices.len() >= MAX_VERTICES || self.vertices.try_reserve(1).is_err() {
            self.overflow = true;
            return Err(OUT_OF_MEMORY);
        }
        let enabled = self.primitive_units.unwrap_or(self.enabled);
        let unit = if enabled == 0 {
            0
        } else {
            enabled.trailing_zeros() as usize
        };
        self.vertices.push(Vertex {
            position,
            texcoord: self.matrices.texcoord(unit, *self.coordinate(unit)),
            ..self.current
        });
        Ok(())
    }

    fn start_list(&mut self, group: &Group, name: u32, mode: u32) -> Result<()> {
        if self.in_begin() || self.compiler.is_some() {
            return Err(INVALID_OPERATION);
        }
        if name == 0 {
            return Err(INVALID_VALUE);
        }
        if !matches!(mode, COMPILE | COMPILE_AND_EXECUTE) {
            return Err(INVALID_ENUM);
        }
        self.compiler = Some(Builder {
            name,
            mode,
            inside: false,
            failed: false,
            body: Body {
                ops: Vec::new(),
                bytes: 0,
                budget: lock(group).lists.budget.clone(),
            },
        });
        Ok(())
    }

    fn finish_list(&mut self, group: &Group) -> Result<()> {
        if self.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let list = self.compiler.take().ok_or(INVALID_OPERATION)?;
        let mut shared = lock(group);
        if list.failed
            || (shared.lists.names.len() >= MAX_NAMES
                && !shared.lists.names.contains_key(&list.name))
        {
            return Err(OUT_OF_MEMORY);
        }
        shared
            .lists
            .names
            .insert(list.name, Some(Arc::new(list.body)));
        Ok(())
    }
}

type Draw = fn(&mut Binding, u32, &[Vertex], [f32; 16]) -> Result<()>;

/// Expand strips in original winding order. Incomplete trailing groups have
/// no effect. All vertices carry the attributes effective at glVertex time.
pub(super) fn expand<T: Copy>(mode: u32, mut vertices: Vec<T>) -> Result<(u32, Vec<T>)> {
    let n = vertices.len();
    if matches!(mode, 0 | 1 | 4) {
        let width = match mode {
            0 => 1,
            1 => 2,
            _ => 3,
        };
        vertices.truncate(n - n % width);
        return Ok((mode, vertices));
    }
    let count = match mode {
        2 if n >= 2 => 2 * n,
        2 | 3 => 2 * n.saturating_sub(1),
        5 | 6 | 9 => 3 * n.saturating_sub(2),
        7 => 6 * (n / 4),
        8 => 6 * (n / 2).saturating_sub(1),
        _ => return Err(INVALID_ENUM),
    };
    let mut out = Vec::new();
    out.try_reserve_exact(count).map_err(|_| OUT_OF_MEMORY)?;
    let mut emit = |indices: &[usize]| {
        for &i in indices {
            out.push(vertices[i]);
        }
    };
    match mode {
        2 | 3 => {
            for i in 1..n {
                emit(&[i - 1, i]);
            }
            if mode == 2 && n >= 2 {
                emit(&[n - 1, 0]);
            }
        }
        5 => {
            for i in 2..n {
                if i % 2 == 0 {
                    emit(&[i - 2, i - 1, i]);
                } else {
                    emit(&[i - 1, i - 2, i]);
                }
            }
        }
        6 | 9 => {
            for i in 2..n {
                emit(&[0, i - 1, i]);
            }
        }
        // Use the last supplied vertex as the provoking vertex for both triangles.
        7 => {
            for i in (3..n).step_by(4) {
                emit(&[i - 3, i - 2, i, i - 2, i - 1, i]);
            }
        }
        8 => {
            for i in (3..n).step_by(2) {
                emit(&[i - 3, i - 2, i, i - 1, i - 3, i]);
            }
        }
        _ => return Err(INVALID_ENUM),
    }
    debug_assert_eq!(count, out.len());
    Ok((if mode <= 3 { 1 } else { 4 }, out))
}

/// Bits correspond to directed edges 0->1, 1->2 and 2->0 after expand.
/// A shared edge of *different* polygons remains visible on each polygon.
pub(super) fn boundary(mode: u32, triangle: usize, total: usize) -> u8 {
    match mode {
        7 => [0b101, 0b011][triangle % 2],
        8 => [0b011, 0b101][triangle % 2],
        9 => 2 | u8::from(triangle == 0) | (u8::from(triangle + 1 == total) << 2),
        _ => 7,
    }
}

fn end(c: &mut Binding, draw: Draw) -> Result<()> {
    let mode = c.legacy.primitive.take().ok_or(INVALID_OPERATION)?;
    let input = std::mem::take(&mut c.legacy.vertices);
    if std::mem::take(&mut c.legacy.overflow) {
        return Err(OUT_OF_MEMORY);
    }
    let original = mode;
    let (mode, mut vertices) = expand(mode, input)?;
    if mode == 4 && c.raster.polygon_mode() {
        let n = vertices.len() / 3;
        for (i, triangle) in vertices.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let mask = boundary(original, i, n);
            for (edge, v) in triangle.iter_mut().enumerate() {
                v.edge = (mask & (1 << edge) != 0) && (matches!(original, 5 | 6 | 8) || v.edge);
            }
        }
    }
    let mvp = c.legacy.matrices.mvp();
    let result = if vertices.is_empty() {
        Ok(())
    } else {
        draw(c, mode, &vertices, mvp)
    };
    vertices.clear();
    c.legacy.vertices = vertices;
    result
}

struct Execution {
    draw: Draw,
    left: usize,
    error: Option<u32>,
}
impl Execution {
    fn call(&mut self, scope: &mut impl replay::Context, name: u32, depth: usize) {
        if depth == MAX_NESTING {
            return;
        }
        // Release the shared namespace before evaluating commands or drawing.
        let list = lock(&scope.binding().objects)
            .lists
            .names
            .get(&name)
            .cloned()
            .flatten();
        if let Some(list) = list {
            for command in &list.ops {
                if self.left == 0 {
                    self.error.get_or_insert(OUT_OF_MEMORY);
                    break;
                }
                self.visit(scope, command, depth + 1);
            }
        }
    }

    fn visit(&mut self, scope: &mut impl replay::Context, op: &Op, depth: usize) {
        if self.left == 0 {
            self.error.get_or_insert(OUT_OF_MEMORY);
            return;
        }
        self.left -= 1;
        let c = scope.binding();
        let result = match op {
            Op::Edge(edge) => {
                c.legacy.current.edge = *edge;
                Ok(())
            }
            Op::Color(color) => {
                c.legacy.current.color = *color;
                Ok(())
            }
            Op::Normal(normal) => {
                c.legacy.current.normal = *normal;
                Ok(())
            }
            Op::Texcoord(target, tc) => match target.wrapping_sub(UNIT0) as usize {
                0 => {
                    c.legacy.current.texcoord = *tc;
                    Ok(())
                }
                i if i < OLD_UNITS => {
                    c.legacy.other_coords[i - 1] = *tc;
                    Ok(())
                }
                _ => Err(INVALID_ENUM),
            },
            // Current generic attributes belong to the replay context.
            Op::CurrentAttribute(value) => value.apply(c),
            Op::Vertex(p) => c.legacy.append(*p),
            Op::End => {
                let result = end(c, self.draw);
                c.legacy.primitive_units = None;
                result
            }
            Op::Invalid(e) => Err(*e),
            Op::Call(0) => Err(INVALID_VALUE),
            Op::Call(name) => {
                self.call(scope, *name, depth);
                Ok(())
            }
            Op::Calls(names) => {
                // Resolve the base once per execution, not at compilation.
                // A nested ListBase affects future calls, not the rest of
                // this one array. Each list body is looked up by name.
                let base = c.legacy.base;
                for &offset in names.iter() {
                    if self.left == 0 {
                        self.error.get_or_insert(OUT_OF_MEMORY);
                        break;
                    }
                    self.left -= 1;
                    self.call(scope, base.wrapping_add(offset), depth);
                }
                Ok(())
            }
            _ if c.legacy.primitive.is_some() => Err(INVALID_OPERATION),
            Op::Begin(mode) if *mode <= 9 => {
                // An incomplete fixed-function texture does not blend.
                // Choose coordinates once per primitive, before appending
                // vertices, so an incomplete lower unit cannot mask the
                // actual stage. Multiple complete stages still need a
                // multi-sample program and are rejected at submission.
                let mut mask = if c.inputs.discard() {
                    0
                } else {
                    c.legacy.enabled
                };
                if mask.count_ones() > 1 {
                    let mut pending = mask;
                    while pending != 0 {
                        let unit = pending.trailing_zeros();
                        pending &= pending - 1;
                        if let Err(e) = super::vertex::handoff::before_sample(
                            c,
                            unit as i32,
                            g31_compiler::graphics::SamplerKind::Tex2D,
                        ) {
                            super::vertex::lose(c);
                            self.error.get_or_insert(e);
                            return;
                        }
                        if matches!(c.textures.selected(unit as i32), Ok(None)) {
                            mask &= !(1 << unit);
                        }
                    }
                }
                c.legacy.primitive_units = Some(mask);
                c.legacy.primitive = Some(*mode);
                Ok(())
            }
            Op::Begin(_) => Err(INVALID_ENUM),
            Op::Base(base) => {
                c.legacy.base = *base;
                Ok(())
            }
            Op::Matrix(op) => c.legacy.matrices.apply(**op),
            Op::AlphaFunc(func, reference) => c.legacy.alpha.set(*func, *reference),
            Op::PushAttrib(mask) => attrib::save(c, *mask),
            Op::PopAttrib => attrib::restore(c),
            Op::EnableRaster(cap, on) => super::raster::set_flag(c, *cap, Some(*on)).map(|_| ()),
            Op::EnableAlpha(enable) => {
                c.legacy.alpha.enabled = *enable;
                Ok(())
            }
            Op::Discard(enabled) => c
                .inputs
                .feedback_flag(c.client, RASTERIZER_DISCARD, Some(*enabled))
                .map(|_| ()),
            Op::Query(target, id) => c.inputs.query(*target, *id),
            Op::EnableTexture(enabled) => {
                let bit = 1 << c.legacy.matrices.unit;
                if *enabled {
                    c.legacy.enabled |= bit;
                } else {
                    c.legacy.enabled &= !bit;
                }
                Ok(())
            }
            Op::ActiveTexture(unit) => texture::select(c, *unit),
            Op::TextureParameter(target, p, v) => texture::parameter(c, *target, *p, *v),
            Op::BindTexture(target, name) => texture::bind_name(c, *target, *name),
            Op::ReadBuffer(mode) => c.apply_read_buffer(*mode),
            Op::DrawBuffer(mode) => c.apply_draw_buffers(&[*mode], false),
            Op::DrawBuffers(modes) => c.apply_draw_buffers(modes, true),
            Op::ColorState(slot, change) => change.apply(c, *slot),
            Op::PrimitiveChange(change) => change.apply(c),
            Op::Copy(request) => request.validate().map(|()| {
                if !scope.copy(*request, &mut self.error) {
                    self.left = 0;
                }
            }),
            Op::Upload(data) => {
                // Nested calls can repeatedly reference the same payload.
                // Bound copied bytes per top-level replay as well as the
                // memory retained by all lists in this share group.
                let cost = data.byte_len().div_ceil(LIST_BYTES / REPLAY_BUDGET);
                if cost > self.left {
                    self.left = 0;
                    Err(OUT_OF_MEMORY)
                } else {
                    self.left -= cost;
                    data.apply(c)
                }
            }
        };
        if let Err(e) = result {
            self.error.get_or_insert(e);
        }
    }
}

fn issue(c: &mut Binding, command: Op, draw: Draw) -> Result<()> {
    play(c, command, draw)
}

fn play(scope: &mut impl replay::Context, command: Op, draw: Draw) -> Result<()> {
    let c = scope.binding();
    if !c.compatibility {
        return Err(INVALID_OPERATION);
    }
    if let Some(builder) = &mut c.legacy.compiler {
        match command {
            Op::Begin(0..=9) => builder.inside = true,
            Op::End => builder.inside = false,
            _ => (),
        }
        if builder.failed
            || matches!(command, Op::Invalid(OUT_OF_MEMORY))
            || builder.body.push(&command).is_err()
        {
            builder.failed = true;
            // An interrupted COMPILE_AND_EXECUTE sequence must not leave
            // the executing context permanently inside a primitive.
            c.legacy.primitive = None;
            c.legacy.primitive_units = None;
            c.legacy.vertices.clear();
            c.legacy.overflow = false;
            return Err(OUT_OF_MEMORY);
        }
        if builder.mode == COMPILE {
            return Ok(());
        }
    }
    let mut execution = Execution {
        draw,
        left: REPLAY_BUDGET,
        error: None,
    };
    execution.visit(scope, &command, 0);
    execution.error.map_or(Ok(()), Err)
}

fn emit(op: Op) {
    current(|c| issue(c, op, super::legacy_draw::submit));
}

/// The input arrays are client state. Only their values enter a display
/// list, leaving disabled attributes and matrix evaluation until playback.
pub(super) fn array_elements(
    c: &mut Binding,
    mode: Option<u32>,
    range: std::ops::Range<usize>,
    inputs: &[(u32, Vec<[f32; 4]>)],
) -> Result<()> {
    let draw = super::legacy_draw::submit;
    if let Some(mode) = mode {
        issue(c, Op::Begin(mode), draw)?
    }
    for i in range {
        for (kind, data) in inputs {
            let v = data[i];
            let op = match *kind {
                0x8074 => Op::Vertex(v),
                0x8075 => Op::Normal([v[0], v[1], v[2]]),
                0x8076 => Op::Color(v),
                0x8079 => Op::Edge(v[0] != 0.),
                unit => Op::Texcoord(unit, v),
            };
            if let Err(e) = issue(c, op, draw) {
                if mode.is_some() {
                    c.legacy.vertices.clear();
                    c.legacy.primitive = None;
                    c.legacy.primitive_units = None;
                    c.legacy.overflow = false;
                }
                return Err(e);
            }
        }
    }
    if mode.is_some() {
        issue(c, Op::End, draw)?
    }
    Ok(())
}

pub(super) fn recording_upload(c: &Binding) -> bool {
    c.compatibility && c.legacy.compiler.is_some()
}

/// Capturing client bytes may exhaust image storage before an opcode
/// reaches Body::push. Keep the previous list definition in that case.
pub(super) fn upload_oom(c: &mut Binding) -> u32 {
    if let Some(builder) = &mut c.legacy.compiler {
        builder.failed = true;
    }
    OUT_OF_MEMORY
}

pub(super) fn upload(c: &mut Binding, data: Arc<texture::Upload>) -> Result<()> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    issue(c, Op::Upload(data), super::legacy_draw::submit)
}

/// Framebuffer bindings themselves execute immediately. Buffer selectors
/// instead resolve against the FBO current when the list executes.
pub(super) fn read_buffer(c: &mut Binding, mode: u32) -> Result<()> {
    issue(c, Op::ReadBuffer(mode), super::legacy_draw::submit)
}

pub(super) fn draw_buffer(c: &mut Binding, mode: u32) -> Result<()> {
    issue(c, Op::DrawBuffer(mode), super::legacy_draw::submit)
}

pub(super) fn draw_buffers(c: &mut Binding, modes: &[u32]) -> Result<()> {
    if c.legacy.compiler.is_none() {
        return c.apply_draw_buffers(modes, true);
    }
    issue(
        c,
        Op::DrawBuffers(Arc::from(modes)),
        super::legacy_draw::submit,
    )
}

pub(super) fn primitive_change(
    c: &mut Binding,
    change: super::raster::primitive::Change,
) -> Result<()> {
    issue(c, Op::PrimitiveChange(change), super::legacy_draw::submit)
}
pub(super) fn color_state(
    c: &mut Binding,
    index: Option<u32>,
    change: super::raster::ColorUpdate,
) -> Result<()> {
    issue(c, Op::ColorState(index, change), super::legacy_draw::submit)
}

pub(super) const RASTERIZER_DISCARD: u32 = 0x8c89;
pub(super) fn discard(c: &mut Binding, enabled: bool) -> Result<()> {
    issue(c, Op::Discard(enabled), super::legacy_draw::submit)
}
/// Begin/EndQuery are display-list commands. Name allocation, deletion
/// and result inspection always execute against the calling context.
pub(super) fn query(c: &mut Binding, target: u32, id: Option<u32>) -> Result<()> {
    issue(c, Op::Query(target, id), super::legacy_draw::submit)
}
pub(super) fn texture_2d(c: &mut Binding, enabled: bool) -> Result<()> {
    issue(c, Op::EnableTexture(enabled), super::legacy_draw::submit)
}
pub(super) fn enable_raster(c: &mut Binding, cap: u32, on: bool) -> Result<()> {
    issue(c, Op::EnableRaster(cap, on), super::legacy_draw::submit)
}
pub(super) fn current_attribute(
    c: &mut Binding,
    value: super::vertex::CurrentAttribute,
) -> Result<()> {
    issue(c, Op::CurrentAttribute(value), super::legacy_draw::submit)
}
pub(super) fn bind_texture(c: &mut Binding, target: u32, name: u32) -> Result<()> {
    issue(c, Op::BindTexture(target, name), super::legacy_draw::submit)
}

pub(super) fn active_texture(c: &mut Binding, unit: u32) -> Result<()> {
    issue(c, Op::ActiveTexture(unit), super::legacy_draw::submit)
}
pub(super) fn parameter(c: &mut Binding, target: u32, p: u32, v: texture::Value) -> Result<()> {
    issue(
        c,
        Op::TextureParameter(target, p, v),
        super::legacy_draw::submit,
    )
}
