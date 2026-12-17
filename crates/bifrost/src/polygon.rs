//! Straight-line compute kernels for GPU primitive expansion. Workgroups
//! read immutable records. Indexed reads are clamped in the shader before
//! computing an address. Each invocation owns a distinct output record.
mod emit;
use crate::{COMPUTE_BYTES, Dispatch1D, Error, Scratch, compute::compute_record, end, word};
pub(crate) use emit::encode_scatter;
use std::{
    cell::RefCell,
    collections::HashMap,
    sync::atomic::{AtomicU32, Ordering},
};

pub const MAX_UNIFORMS: usize = 60;
const MAX_EXACT_INTEGER: u32 = 1 << 24;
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
    RecordAddress,
    WordAddress,
    Gather(u32),
    BitsU32,
    UintToFloat,
    Add,
    Sub,
    Mul,
    Min,
    Max,
    Rcp,
    Floor,
    Fma,
    Gt,
    Ge,
    Eq,
    Store(u32),
    Store4(u32),
    AtomicIncrement,
    AtomicIncrementIf,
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
    fn side_effect(self) -> bool {
        matches!(
            self.op,
            Op::Store(_) | Op::Store4(_) | Op::AtomicIncrement | Op::AtomicIncrementIf
        )
    }
}

// u0/u1 are reserved for output/input. User parameters and bounds
// consume single lanes, while a counter address needs both lanes of
// one FAU pair to issue ATOM_C1 and ATOM_CX in the same tuple.
#[derive(Clone, Copy, Debug, Default)]
struct PushLayout {
    users: usize,
    records: bool,
    words: bool,
    counter: bool,
}
impl PushLayout {
    fn word_bound(self) -> usize {
        self.users + usize::from(self.records)
    }
    fn scalar_count(self) -> usize {
        self.word_bound() + usize::from(self.words)
    }
    fn count(self) -> usize {
        let n = self.scalar_count();
        if self.counter {
            n.next_multiple_of(2) + 2
        } else {
            n
        }
    }
}
#[derive(Default)]
struct Graph {
    nodes: Vec<Node>,
    interned: HashMap<Node, u32>,
    error: Option<Error>,
    push: PushLayout,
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
        if !node.side_effect() {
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
    groups_per_record: u32,
    graph: RefCell<Graph>,
}

impl Builder {
    pub fn new(input_stride: u32, output_stride: u32, local: u32) -> Result<Self, Error> {
        Self::new_grouped(input_stride, output_stride, local, 1)
    }
    /// Consecutive runs of workgroups share one immutable input record.
    /// Group and global IDs, as well as all output offsets, stay physical.
    pub fn new_grouped(
        input_stride: u32,
        output_stride: u32,
        local: u32,
        groups_per_record: u32,
    ) -> Result<Self, Error> {
        if [input_stride, output_stride]
            .iter()
            .any(|s| *s == 0 || !s.is_multiple_of(4))
            || output_stride as usize > MAX_NODES * 16
        {
            return Err(Error::InvalidStride);
        }
        Dispatch1D::new(groups_per_record, local)?;
        if !groups_per_record.is_power_of_two() {
            return Err(Error::InvalidExtent);
        }
        static NEXT: AtomicU32 = AtomicU32::new(1);
        let owner = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| Error::InvalidJob)?;
        Ok(Self {
            owner,
            input: input_stride,
            output: output_stride,
            local,
            groups_per_record,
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
            Op::Uniform(i) => graph.push.users = graph.push.users.max(usize::from(i) + 1),
            Op::RecordAddress => graph.push.records = true,
            Op::WordAddress => graph.push.words = true,
            Op::AtomicIncrement | Op::AtomicIncrementIf => graph.push.counter = true,
            Op::Load(at) | Op::Quad(at, _) | Op::Gather(at) | Op::Store(at) | Op::Store4(at) => {
                let vector = matches!(op, Op::Quad(..) | Op::Store4(_));
                let width = if vector { 16 } else { 4 };
                let stride = if node.side_effect() {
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
    /// Read a u32 field such as DrawArraysIndirect.count and convert it
    /// to f32. Integers through 2^24 are exact.
    pub fn load_u32(&self, offset: u32) -> Value {
        self.value(Op::UintToFloat, &[self.load(offset)])
    }
    pub fn load4(&self, offset: u32) -> [Value; 4] {
        std::array::from_fn(|i| self.value(Op::Quad(offset, i as u8), &[]))
    }
    /// Fetch one word at a static byte offset in an indexed input record.
    /// NaN and negative indices select zero. Positive indices truncate
    /// toward zero, saturating at the last record. The private address
    /// expression is shared by all fields gathered from the same index.
    pub fn gather(&self, index: Value, byte_offset: u32) -> Value {
        let base = self.value(Op::RecordAddress, &[index]);
        self.value(Op::Gather(byte_offset), &[base])
    }
    /// Fetch by absolute word index across all input records, using the
    /// same saturation rule. The launch must fit in 2^24 input words.
    pub fn gather_word(&self, index: Value) -> Value {
        let base = self.value(Op::WordAddress, &[index]);
        self.value(Op::Gather(0), &[base])
    }
    /// Produce the raw u32 bits for an indirect command or system value.
    /// Valid integer-valued f32 inputs through 2^24 convert exactly. Other
    /// inputs saturate to that range and truncate, with NaN selecting zero.
    pub fn bits_u32(&self, x: Value) -> Value {
        self.value(Op::BitsU32, &[x])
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
    pub fn floor(&self, x: Value) -> Value {
        self.value(Op::Floor, &[x])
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
    /// Add one modulo 2^32 to the separate global counter once per
    /// invocation. No value is returned. Each call issues a distinct
    /// atomic message in program order, even when adjacent.
    pub fn atomic_increment(&self) {
        self.value(Op::AtomicIncrement, &[]);
    }
    /// Add one when the f32 mask is 1.0. Other masks (including NaN)
    /// issue an atomic addition of zero to the same bound counter.
    pub fn atomic_increment_if(&self, mask: Value) {
        self.value(Op::AtomicIncrementIf, &[mask]);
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
        if graph.push.count() > MAX_UNIFORMS {
            return Err(Error::InvalidUniform);
        }
        let (code, tls) = emit::compile(
            &graph.nodes,
            self.input,
            self.output,
            self.groups_per_record,
            graph.push,
        )?;
        Ok(Kernel {
            code,
            tls,
            input: self.input,
            output: self.output,
            local: self.local,
            groups_per_record: self.groups_per_record,
            push: graph.push,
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
    groups_per_record: u32,
    push: PushLayout,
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
    pub fn groups_per_record(&self) -> u32 {
        self.groups_per_record
    }
    /// Exact input extent for a complete set of physical workgroups.
    pub fn input_bytes(&self, groups: u32) -> Result<u32, Error> {
        Dispatch1D::new(groups, self.local)?;
        if !groups.is_multiple_of(self.groups_per_record) {
            return Err(Error::InvalidExtent);
        }
        let bytes = (groups / self.groups_per_record)
            .checked_mul(self.input)
            .ok_or(Error::InvalidExtent)?;
        if self.gathers_words() && bytes / 4 > MAX_EXACT_INTEGER {
            return Err(Error::InvalidExtent);
        }
        Ok(bytes)
    }
    pub fn output_stride(&self) -> u32 {
        self.output
    }
    pub fn local(&self) -> u32 {
        self.local
    }
    pub fn uniform_words(&self) -> usize {
        self.push.users
    }
    /// Actual scalar push payload following the two 64-bit VAs. Hidden
    /// bounds follow the user uniforms in record, then word order. The
    /// optional counter VA follows on the next pair boundary.
    pub fn push_words(&self) -> usize {
        self.push.count()
    }
    pub fn gathers_records(&self) -> bool {
        self.push.records
    }
    pub fn gathers_words(&self) -> bool {
        self.push.words
    }
    pub fn uses_counter(&self) -> bool {
        self.push.counter
    }
    /// Byte offset of the 64-bit counter address in the JM job image.
    pub fn counter_offset(&self) -> Option<usize> {
        self.uses_counter()
            .then(|| 336 + 4 * (self.push_words() - 2))
    }
    pub fn tls_per_thread(&self) -> u32 {
        self.tls
    }
    pub fn scratch(&self, shader_present: u64, threads_per_core: u32) -> Result<Scratch, Error> {
        Scratch::plan(shader_present, threads_per_core, self.tls, None)
    }
    pub fn encode(&self, launch: Launch<'_>) -> Result<[u8; COMPUTE_BYTES], Error> {
        self.encode_with_counter(launch, 0)
    }
    /// The counter is a distinct, naturally aligned u32. Kernels without
    /// atomic instructions require a zero address.
    pub fn encode_with_counter(
        &self,
        launch: Launch<'_>,
        counter: u64,
    ) -> Result<[u8; COMPUTE_BYTES], Error> {
        if self.uses_counter() != (counter != 0) {
            return Err(Error::InvalidAddress);
        }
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
        let input_bytes = self.input_bytes(groups)?;
        if uniforms.len() != self.push.users || !uniforms.iter().all(|v| v.is_finite()) {
            return Err(Error::InvalidUniform);
        }
        let scratch = self.scratch(shader_present, threads_per_core)?;
        let storage = scratch.encode(tls, 0)?;
        let n = u64::from(groups);
        let mut spans = [(0, 0); 6];
        for (i, (base, length, align)) in [
            (job, COMPUTE_BYTES as u64, 64),
            (code, self.code.len() as u64, 16),
            (
                input,
                u64::from(input_bytes),
                if self.vector_input { 16 } else { 4 },
            ),
            (
                output,
                n * u64::from(self.local) * u64::from(self.output),
                if self.vector_output { 16 } else { 4 },
            ),
            (tls, u64::from(scratch.sizes()[0]), 4096),
            (counter, if self.uses_counter() { 4 } else { 0 }, 4),
        ]
        .into_iter()
        .enumerate()
        {
            if length == 0 {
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
        if self.gathers_records() {
            let records = groups / self.groups_per_record;
            data[2 + self.push.users] = ((records - 1) as f32).to_bits();
        }
        if self.gathers_words() {
            data[2 + self.push.word_bound()] = ((input_bytes / 4 - 1) as f32).to_bits();
        }
        if self.uses_counter() {
            let lo = self.push_words(); // +2 input words, -2 counter words
            data[lo] = counter as u32;
            data[lo + 1] = (counter >> 32) as u32;
        }
        let mut b = compute_record(job, code, output, &data[..2 + self.push_words()]);
        grid.apply(&mut b);
        word(&mut b, 208, 0); // 64 work registers, no WLS
        b[241] |= 2; // workgroup X (r57)
        b[240] |= 0x80; // local XY (r55)
        b[256..288].copy_from_slice(&storage);
        Ok(b)
    }
    pub fn validate(&self, launch: Launch<'_>, image: &[u8]) -> Result<(), Error> {
        self.validate_with_counter(launch, 0, image)
    }
    pub fn validate_with_counter(
        &self,
        launch: Launch<'_>,
        counter: u64,
        image: &[u8],
    ) -> Result<(), Error> {
        let expected = self.encode_with_counter(launch, counter)?;
        if image.len() < COMPUTE_BYTES {
            return Err(Error::Truncated);
        }
        if image != expected {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }
}
