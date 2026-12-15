//! Straight-line compute kernels for GPU primitive expansion. A workgroup
//! owns one immutable input record. Every invocation owns a distinct output
//! record. No expression may be used to construct a storage address.
mod emit;
use crate::{COMPUTE_BYTES, Dispatch1D, Error, Scratch, compute::compute_record, end, word};
use std::{
    cell::RefCell,
    collections::HashMap,
    sync::atomic::{AtomicU32, Ordering},
};

pub const MAX_UNIFORMS: usize = 60;
pub const MAX_CODE_BYTES: usize = 8 << 20;
const MAX_NODES: usize = MAX_CODE_BYTES / 16;
const NONE: u32 = u32::MAX;

/// An SSA result, usable only in the builder that produced it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Value {
    owner: u32,
    index: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Op {
    Literal(u32),
    Uniform(u8),
    Id(u8),
    Load(u32),
    Quad(u32, u8),
    Add,
    Sub,
    Mul,
    Min,
    Max,
    Rcp,
    Fma,
    Gt,
    Ge,
    Eq,
    Store(u32),
    Store4(u32),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Node {
    op: Op,
    args: [u32; 4],
}
impl Node {
    fn args(&self) -> impl Iterator<Item = u32> + '_ {
        self.args.iter().copied().take_while(|&i| i != NONE)
    }
    fn store(self) -> bool {
        matches!(self.op, Op::Store(_) | Op::Store4(_))
    }
}
#[derive(Default)]
struct Graph {
    nodes: Vec<Node>,
    interned: HashMap<Node, u32>,
    error: Option<Error>,
    uniforms: usize,
    vector_input: bool,
    vector_output: bool,
}
impl Graph {
    fn insert(&mut self, node: Node) -> Result<u32, Error> {
        if let Some(&id) = self.interned.get(&node) {
            return Ok(id);
        }
        let id = self.nodes.len();
        if id >= MAX_NODES {
            return Err(Error::InvalidJob);
        }
        self.nodes.try_reserve(1).map_err(|_| Error::InvalidJob)?;
        if !node.store() {
            self.interned
                .try_reserve(1)
                .map_err(|_| Error::InvalidJob)?;
            self.interned.insert(node, id as u32);
        }
        self.nodes.push(node);
        Ok(id as u32)
    }
}

/// All offsets and strides are bytes. Expressions are pure, including
/// input loads. Invalid expressions poison the builder and finish reports
/// the first error before emitting any executable.
pub struct Builder {
    owner: u32,
    input: u32,
    output: u32,
    local: u32,
    graph: RefCell<Graph>,
}

impl Builder {
    pub fn new(input_stride: u32, output_stride: u32, local: u32) -> Result<Self, Error> {
        if [input_stride, output_stride]
            .iter()
            .any(|s| *s == 0 || !s.is_multiple_of(4))
            || output_stride as usize > MAX_NODES * 16
        {
            return Err(Error::InvalidStride);
        }
        Dispatch1D::new(1, local)?;
        static NEXT: AtomicU32 = AtomicU32::new(1);
        let owner = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| Error::InvalidJob)?;
        Ok(Self {
            owner,
            input: input_stride,
            output: output_stride,
            local,
            graph: RefCell::default(),
        })
    }
    fn value(&self, op: Op, args: &[Value]) -> Value {
        let mut graph = self.graph.borrow_mut();
        let mut result = Value {
            owner: self.owner,
            index: NONE,
        };
        if graph.error.is_some() {
            return result;
        }
        let mut node = Node {
            op,
            args: [NONE; 4],
        };
        for (v, place) in args.iter().zip(&mut node.args) {
            if v.owner != self.owner || v.index as usize >= graph.nodes.len() {
                graph.error = Some(Error::InvalidRegister);
                return result;
            }
            *place = v.index;
        }
        match op {
            Op::Literal(bits) if !f32::from_bits(bits).is_finite() => {
                graph.error = Some(Error::InvalidUniform)
            }
            Op::Uniform(i) if usize::from(i) >= MAX_UNIFORMS => {
                graph.error = Some(Error::InvalidUniform)
            }
            Op::Uniform(i) => graph.uniforms = graph.uniforms.max(usize::from(i) + 1),
            Op::Load(at) | Op::Quad(at, _) | Op::Store(at) | Op::Store4(at) => {
                let vector = matches!(op, Op::Quad(..) | Op::Store4(_));
                let width = if vector { 16 } else { 4 };
                let stride = if node.store() {
                    self.output
                } else {
                    self.input
                };
                if !stride.is_multiple_of(width)
                    || !at.is_multiple_of(width)
                    || at.checked_add(width).is_none_or(|n| n > stride)
                {
                    graph.error = Some(Error::InvalidStride);
                }
                graph.vector_input |= matches!(op, Op::Quad(..));
                graph.vector_output |= matches!(op, Op::Store4(_));
            }
            _ => (),
        }
        if graph.error.is_none() {
            match graph.insert(node) {
                Ok(index) => result.index = index,
                Err(e) => graph.error = Some(e),
            }
        }
        result
    }
    pub fn literal(&self, x: f32) -> Value {
        self.value(Op::Literal(x.to_bits()), &[])
    }
    pub fn uniform(&self, i: u8) -> Value {
        self.value(Op::Uniform(i), &[])
    }
    pub fn local_x(&self) -> Value {
        self.value(Op::Id(55), &[])
    }
    pub fn group_x(&self) -> Value {
        self.value(Op::Id(57), &[])
    }
    pub fn global_x(&self) -> Value {
        self.value(Op::Id(60), &[])
    }
    pub fn load(&self, offset: u32) -> Value {
        self.value(Op::Load(offset), &[])
    }
    pub fn load4(&self, offset: u32) -> [Value; 4] {
        std::array::from_fn(|i| self.value(Op::Quad(offset, i as u8), &[]))
    }
    pub fn add(&self, x: Value, y: Value) -> Value {
        self.value(Op::Add, &[x, y])
    }
    pub fn sub(&self, x: Value, y: Value) -> Value {
        self.value(Op::Sub, &[x, y])
    }
    pub fn mul(&self, x: Value, y: Value) -> Value {
        self.value(Op::Mul, &[x, y])
    }
    pub fn min(&self, x: Value, y: Value) -> Value {
        self.value(Op::Min, &[x, y])
    }
    pub fn max(&self, x: Value, y: Value) -> Value {
        self.value(Op::Max, &[x, y])
    }
    pub fn rcp(&self, x: Value) -> Value {
        self.value(Op::Rcp, &[x])
    }
    pub fn fma(&self, x: Value, y: Value, z: Value) -> Value {
        self.value(Op::Fma, &[x, y, z])
    }
    pub fn gt(&self, x: Value, y: Value, yes: Value, no: Value) -> Value {
        self.value(Op::Gt, &[x, y, yes, no])
    }
    pub fn ge(&self, x: Value, y: Value, yes: Value, no: Value) -> Value {
        self.value(Op::Ge, &[x, y, yes, no])
    }
    pub fn eq(&self, x: Value, y: Value, yes: Value, no: Value) -> Value {
        self.value(Op::Eq, &[x, y, yes, no])
    }
    pub fn store(&self, offset: u32, v: Value) {
        self.value(Op::Store(offset), &[v]);
    }
    pub fn store4(&self, offset: u32, v: [Value; 4]) {
        self.value(Op::Store4(offset), &v);
    }
    pub fn finish(self) -> Result<Kernel, Error> {
        let graph = self.graph.into_inner();
        if let Some(error) = graph.error {
            return Err(error);
        }
        let mut defined = Vec::new();
        let words = (self.output / 4) as usize;
        defined
            .try_reserve_exact(words)
            .map_err(|_| Error::InvalidJob)?;
        defined.resize(words, false);
        for node in &graph.nodes {
            let (start, n) = match node.op {
                Op::Store(x) => (x / 4, 1),
                Op::Store4(x) => (x / 4, 4),
                _ => continue,
            };
            for item in &mut defined[start as usize..][..n] {
                if std::mem::replace(item, true) {
                    return Err(Error::Overlap);
                }
            }
        }
        if defined.contains(&false) {
            return Err(Error::InvalidTarget);
        }
        let (code, tls) = emit::compile(&graph.nodes, self.input, self.output)?;
        Ok(Kernel {
            code,
            tls,
            input: self.input,
            output: self.output,
            local: self.local,
            uniforms: graph.uniforms,
            vector_input: graph.vector_input,
            vector_output: graph.vector_output,
        })
    }
}

#[derive(Debug)]
pub struct Kernel {
    code: Vec<u8>,
    tls: u32,
    input: u32,
    output: u32,
    local: u32,
    uniforms: usize,
    vector_input: bool,
    vector_output: bool,
}
#[derive(Clone, Copy, Debug)]
pub struct Launch<'a> {
    pub job: u64,
    pub code: u64,
    pub input: u64,
    pub output: u64,
    pub tls: u64,
    pub groups: u32,
    pub uniforms: &'a [f32],
    pub shader_present: u64,
    pub threads_per_core: u32,
}
impl Kernel {
    pub fn code(&self) -> &[u8] {
        &self.code
    }
    pub fn input_stride(&self) -> u32 {
        self.input
    }
    pub fn output_stride(&self) -> u32 {
        self.output
    }
    pub fn local(&self) -> u32 {
        self.local
    }
    pub fn uniform_words(&self) -> usize {
        self.uniforms
    }
    pub fn tls_per_thread(&self) -> u32 {
        self.tls
    }
    pub fn scratch(&self, shader_present: u64, threads_per_core: u32) -> Result<Scratch, Error> {
        Scratch::plan(shader_present, threads_per_core, self.tls, None)
    }
    pub fn encode(&self, launch: Launch<'_>) -> Result<[u8; COMPUTE_BYTES], Error> {
        let Launch {
            job,
            code,
            input,
            output,
            tls,
            groups,
            uniforms,
            shader_present,
            threads_per_core,
        } = launch;
        let grid = Dispatch1D::new(groups, self.local)?;
        if uniforms.len() != self.uniforms || !uniforms.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidUniform);
        }
        let scratch = self.scratch(shader_present, threads_per_core)?;
        let storage = scratch.encode(tls, 0)?;
        let n = u64::from(groups);
        let mut spans = [(0, 0); 5];
        for (i, (base, length, align)) in [
            (job, COMPUTE_BYTES as u64, 64),
            (code, self.code.len() as u64, 16),
            (
                input,
                n * u64::from(self.input),
                if self.vector_input { 16 } else { 4 },
            ),
            (
                output,
                n * u64::from(self.local) * u64::from(self.output),
                if self.vector_output { 16 } else { 4 },
            ),
            (tls, u64::from(scratch.sizes()[0]), 4096),
        ]
        .into_iter()
        .enumerate()
        {
            if i == 4 && length == 0 {
                continue;
            }
            let last = end(base, length, align)?;
            if i == 1 && code >> 24 != (last - 1) >> 24 {
                return Err(Error::InvalidAddress);
            }
            if spans[..i]
                .iter()
                .any(|&(start, stop)| base < stop && start < last)
            {
                return Err(Error::Overlap);
            }
            spans[i] = (base, last);
        }
        let mut data = [0; 62];
        data[0] = input as u32;
        for (i, v) in uniforms.iter().enumerate() {
            data[i + 2] = v.to_bits();
        }
        let mut b = compute_record(job, code, output, &data[..2 + uniforms.len()]);
        grid.apply(&mut b);
        word(&mut b, 208, 0); // 64 work registers, no WLS
        b[241] |= 2; // workgroup X (r57)
        b[240] |= 0x80; // local XY (r55)
        b[256..288].copy_from_slice(&storage);
        Ok(b)
    }
    pub fn validate(&self, launch: Launch<'_>, image: &[u8]) -> Result<(), Error> {
        let expected = self.encode(launch)?;
        if image.len() < COMPUTE_BYTES {
            return Err(Error::Truncated);
        }
        if image != expected {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }
}
