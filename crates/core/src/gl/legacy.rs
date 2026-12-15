//! Compatibility state and display lists. Compiled commands own copied
//! arguments. A call records a name, never the current body of that list.
use super::{dispatch::current, objects::*};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

mod entry;
mod matrix;
pub(super) use entry::lookup;
#[cfg(test)]
mod tests;

const INVALID_ENUM: u32 = 0x500;
const COMPILE: u32 = 0x1300;
const COMPILE_AND_EXECUTE: u32 = 0x1301;
const MAX_NAMES: usize = 65536;
const LIST_BYTES: usize = 64 << 20;
const MAX_VERTICES: usize = 65536;
const MAX_NESTING: usize = 64;
const REPLAY_BUDGET: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Vertex {
    pub position: [f32; 4],
    pub color: [f32; 4],
    pub texcoord: [f32; 4],
    pub normal: [f32; 3],
}

#[derive(Clone)]
enum Op {
    Begin(u32),
    End,
    Vertex([f32; 4]),
    Color([f32; 4]),
    Texcoord([f32; 4]),
    Normal([f32; 3]),
    Matrix(Arc<matrix::Op>),
    EnableTexture(bool),
    BindTexture(u32),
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
        let bytes = size_of::<Op>()
            + match op {
                Op::Calls(names) => std::mem::size_of_val(names.as_ref()),
                Op::Matrix(_) => size_of::<matrix::Op>(),
                _ => 0,
            };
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
    matrices: matrix::Stacks,
    current: Vertex,
    textured: bool,
    primitive: Option<u32>,
    vertices: Vec<Vertex>,
    overflow: bool,
    base: u32,
    compiler: Option<Builder>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            matrices: matrix::Stacks::default(),
            current: Vertex {
                position: [0., 0., 0., 1.],
                color: [1.; 4],
                texcoord: [0., 0., 0., 1.],
                normal: [0., 0., 1.],
            },
            textured: false,
            primitive: None,
            vertices: Vec::new(),
            overflow: false,
            base: 0,
            compiler: None,
        }
    }
}

impl State {
    pub fn in_begin(&self) -> bool {
        self.primitive.is_some() || self.compiler.as_ref().is_some_and(|list| list.inside)
    }
    pub fn texture_2d_enabled(&self) -> bool {
        self.textured
    }
    pub fn integer(&self, name: u32) -> Result<i32> {
        if self.in_begin() {
            return Err(INVALID_OPERATION);
        }
        match name {
            0x0b30 => Ok(self.compiler.as_ref().map_or(0, |list| list.mode as i32)),
            0x0b31 => Ok(MAX_NESTING as i32),
            0x0b32 => Ok(self.base as i32),
            0x0b33 => Ok(self.compiler.as_ref().map_or(0, |list| list.name as i32)),
            0x0de1 => Ok(i32::from(self.textured)),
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
        self.vertices.push(Vertex {
            position,
            texcoord: self.matrices.texcoord(self.current.texcoord),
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
fn expand(mode: u32, mut vertices: Vec<Vertex>) -> Result<(u32, Vec<Vertex>)> {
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

fn end(c: &mut Binding, draw: Draw) -> Result<()> {
    let mode = c.legacy.primitive.take().ok_or(INVALID_OPERATION)?;
    let input = std::mem::take(&mut c.legacy.vertices);
    if std::mem::take(&mut c.legacy.overflow) {
        return Err(OUT_OF_MEMORY);
    }
    let (mode, mut vertices) = expand(mode, input)?;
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
    fn call(&mut self, c: &mut Binding, name: u32, depth: usize) {
        if depth == MAX_NESTING {
            return;
        }
        // Release the shared namespace before evaluating commands or drawing.
        let list = lock(&c.objects).lists.names.get(&name).cloned().flatten();
        if let Some(list) = list {
            for command in &list.ops {
                if self.left == 0 {
                    self.error.get_or_insert(OUT_OF_MEMORY);
                    break;
                }
                self.visit(c, command, depth + 1);
            }
        }
    }

    fn visit(&mut self, c: &mut Binding, op: &Op, depth: usize) {
        if self.left == 0 {
            self.error.get_or_insert(OUT_OF_MEMORY);
            return;
        }
        self.left -= 1;
        let result = match op {
            Op::Color(color) => {
                c.legacy.current.color = *color;
                Ok(())
            }
            Op::Normal(normal) => {
                c.legacy.current.normal = *normal;
                Ok(())
            }
            Op::Texcoord(tc) => {
                c.legacy.current.texcoord = *tc;
                Ok(())
            }
            Op::Vertex(p) => c.legacy.append(*p),
            Op::End => end(c, self.draw),
            Op::Call(name) => {
                self.call(c, *name, depth);
                Ok(())
            }
            Op::Calls(names) => {
                for &offset in names.iter() {
                    if self.left == 0 {
                        self.error.get_or_insert(OUT_OF_MEMORY);
                        break;
                    }
                    self.left -= 1;
                    self.call(c, c.legacy.base.wrapping_add(offset), depth);
                }
                Ok(())
            }
            _ if c.legacy.primitive.is_some() => Err(INVALID_OPERATION),
            Op::Begin(mode) if *mode <= 9 => {
                c.legacy.primitive = Some(*mode);
                Ok(())
            }
            Op::Begin(_) => Err(INVALID_ENUM),
            Op::Base(base) => {
                c.legacy.base = *base;
                Ok(())
            }
            Op::Matrix(op) => c.legacy.matrices.apply(**op),
            Op::EnableTexture(enabled) => {
                c.legacy.textured = *enabled;
                Ok(())
            }
            Op::BindTexture(name) => super::texture::bind_name(c, *name),
            Op::Invalid(e) => Err(*e),
        };
        if let Err(e) = result {
            self.error.get_or_insert(e);
        }
    }
}

fn issue(c: &mut Binding, command: Op, draw: Draw) -> Result<()> {
    if !c.compatibility {
        return Err(INVALID_OPERATION);
    }
    if let Some(builder) = &mut c.legacy.compiler {
        match command {
            Op::Begin(0..=9) => builder.inside = true,
            Op::End => builder.inside = false,
            _ => (),
        }
        if builder.failed || builder.body.push(&command).is_err() {
            builder.failed = true;
            // An interrupted COMPILE_AND_EXECUTE sequence must not leave
            // the executing context permanently inside a primitive.
            c.legacy.primitive = None;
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
    execution.visit(c, &command, 0);
    execution.error.map_or(Ok(()), Err)
}

fn emit(op: Op) {
    current(|c| issue(c, op, super::legacy_draw::submit));
}

pub(super) fn texture_2d(c: &mut Binding, enabled: bool) -> Result<()> {
    issue(c, Op::EnableTexture(enabled), super::legacy_draw::submit)
}
pub(super) fn bind_texture(c: &mut Binding, name: u32) -> Result<()> {
    issue(c, Op::BindTexture(name), super::legacy_draw::submit)
}
