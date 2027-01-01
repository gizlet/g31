//! Buffers that a compute shader can change, variables that a workgroup shares,
//! and the numbers of a thread.
use super::*;
use crate::glsl::graphics::blocks::{Part, Place};
use crate::glsl::graphics::buffer;
use acts::Deed;
use g31_bifrost::{atomic::Operation, isa::Place as Memory};
use places::Subscript;
use std::borrow::Cow;

/// In front of what the driver says about a buffer: the number of the block,
/// and `address`, `size`, or `last.` with the bytes of an access. The last is
/// the greatest offset where such an access ends inside of the buffer.
pub const STORAGE: &str = "gl_Storage.";
/// Three words with the numbers of workgroups.
pub const WORKGROUPS: &str = "gl_NumWorkGroups";
/// Threads of a workgroup along each axis, and in all.
pub const MAX_LOCAL: [u32; 3] = [128, 128, 64];
pub const MAX_THREADS: u32 = 128;
/// Workgroups of a dispatch along an axis. OpenGL and Vulkan refuse more.
pub const MAX_GROUPS: u32 = 65535;
/// Bytes that a workgroup can share.
pub const MAX_SHARED: u32 = 32768;
/// The registers r55 to r62, as the hardware fills them. The first has two
/// numbers of 16 bits.
pub(in crate::glsl::graphics) const GENERAL_THREAD_BASE: u16 =
    acts::GENERAL_ACT_BASE + 4 * acts::MAX_ACTS as u16;

/// What the language has for a thread of a compute shader.
pub(super) const THREAD_INPUTS: [&str; 5] = [
    WORKGROUPS,
    "gl_WorkGroupID",
    "gl_LocalInvocationID",
    "gl_GlobalInvocationID",
    "gl_LocalInvocationIndex",
];

/// What only compute shaders have.
#[derive(Clone, Debug, Default)]
pub(in crate::glsl::graphics) struct Compute<'a> {
    pub acts: Vec<acts::Act>,
    pub local_size: Option<[u32; 3]>,
    /// Bytes that the threads of a workgroup share.
    pub shared_bytes: u32,
    shared: Vec<Shared<'a>>,
    /// Bytes that each thread has for variables that are not in registers.
    pub private_bytes: u32,
    pub counters: counters::Counters,
    /// Those of `THREAD_INPUTS` that the shader names.
    pub inputs: Vec<&'static str>,
    pub(super) images: Vec<images::Image>,
    pub(super) declared_images: Vec<images::Images<'a>>,
}

/// A variable that they share.
#[derive(Clone, Debug)]
struct Shared<'a> {
    name: &'a str,
    place: Place,
}

/// A buffer block, a shared variable, or a part of one.
#[derive(Clone, Debug)]
pub(super) struct Reference {
    memory: Memory,
    /// The part and the constant bytes in front of it.
    place: Place,
    /// Further bytes that are known at run time only.
    moving: Option<usize>,
    /// What a subscript has selected from a matrix or a vector.
    vector: Option<Vector>,
    pub reads: bool,
    pub writes: bool,
}

impl Reference {
    /// An unsigned integer in a buffer with counters. `moving` is a part of the
    /// offset that only the running shader knows.
    pub(super) fn counter(block: usize, offset: u32, moving: Option<usize>) -> Self {
        Self {
            memory: Memory::Global,
            place: Place::word(block, offset),
            moving,
            vector: Some(Vector {
                scalar: blocks::Scalar::Uint,
                columns: 1,
                rows: 1,
                to_column: 0,
                to_row: 4,
            }),
            reads: true,
            writes: true,
        }
    }

    /// A variable in the private memory of a thread.
    pub(super) fn private(place: Place) -> Self {
        Self {
            memory: Memory::Private,
            place,
            moving: None,
            vector: None,
            reads: true,
            writes: true,
        }
    }

    pub(super) fn home(&self) -> (Memory, usize) {
        (self.memory, self.place.block)
    }
}

/// Scalars at regular distances.
#[derive(Clone, Copy, Debug)]
struct Vector {
    scalar: blocks::Scalar,
    columns: u32,
    rows: u32,
    to_column: u32,
    to_row: u32,
}

impl Vector {
    fn ty(&self) -> Ty {
        let class = class_of(self.scalar);
        let [columns, rows] = [self.columns, self.rows].map(|n| n as usize);
        Ty::plain(class, columns * rows, columns)
    }
}

pub(super) fn class_of(scalar: blocks::Scalar) -> Class {
    match scalar {
        blocks::Scalar::Float => Class::Float,
        blocks::Scalar::Int => Class::Sint,
        blocks::Scalar::Uint => Class::Uint,
        blocks::Scalar::Bool => Class::Bool,
    }
}

/// One scalar of a value and its bytes behind the start of the part.
#[derive(Clone, Copy)]
struct Lane {
    at: u32,
    scalar: blocks::Scalar,
}

/// What stands behind `atomic` in the name of a function.
pub(super) fn operation(name: &str) -> Option<Operation> {
    Some(match name {
        "Add" => Operation::Add,
        "Min" => Operation::Min,
        "Max" => Operation::Max,
        "And" => Operation::And,
        "Or" => Operation::Or,
        "Xor" => Operation::Xor,
        "Exchange" => Operation::Exchange,
        "CompSwap" => Operation::CompSwap,
        _ => return None,
    })
}

/// The same for numbers that can be negative.
pub(super) fn with_sign(operation: Operation) -> Operation {
    match operation {
        Operation::Min => Operation::SignedMin,
        Operation::Max => Operation::SignedMax,
        other => other,
    }
}

impl<'a> Reader<'a> {
    /// Declare a buffer, shared variables or the size of a workgroup. Returns
    /// false without having read anything if none of them is next.
    pub(super) fn memory_declaration(&mut self) -> Result<bool> {
        if self.stage != Stage::Compute {
            // OpenGL ES says that the other stages have no such buffers.
            return match self.translated {
                true => self.blocks.storage(&mut self.p),
                false => Ok(false),
            };
        }
        if self.p.current().text == "shared" {
            self.shared_variables()?;
            return Ok(true);
        }
        let next = self.p.tokens[self.p.at..].iter().map(|t| t.text).take(3);
        if next.clone().eq(["layout", "(", "local_size_x"])
            || next.clone().eq(["layout", "(", "local_size_y"])
            || next.eq(["layout", "(", "local_size_z"])
        {
            self.workgroup_size()?;
            return Ok(true);
        }
        self.blocks.storage(&mut self.p)
    }

    /// `layout(local_size_x = 8, local_size_y = 8) in;`
    fn workgroup_size(&mut self) -> Result<()> {
        let line = self.p.current().line;
        self.p.expect("layout")?;
        self.p.expect("(")?;
        let mut size = [1; 3];
        loop {
            let axis = match self.p.take()?.text {
                "local_size_x" => 0,
                "local_size_y" => 1,
                "local_size_z" => 2,
                _ => return Err(error(line, "unsupported layout qualifier")),
            };
            self.p.expect("=")?;
            let value = self.general_expr(0, 0)?;
            let bad = error(line, "size of a workgroup must be a positive constant");
            if value.len != 1 || !value.class.is_integer() {
                return Err(bad);
            }
            size[axis] = self.eval_const_u32(value.idx[0], 0).ok_or(bad)?;
            if !(1..=MAX_LOCAL[axis]).contains(&size[axis]) {
                return Err(error(line, "unsupported size of a workgroup"));
            }
            if !self.p.eat(",") {
                break;
            }
        }
        self.p.expect(")")?;
        self.p.expect("in")?;
        self.p.expect(";")?;
        if size.iter().product::<u32>() > MAX_THREADS {
            return Err(error(line, "too many threads in a workgroup"));
        }
        if self
            .compute
            .local_size
            .replace(size)
            .is_some_and(|old| old != size)
        {
            return Err(error(line, "two sizes of a workgroup"));
        }
        self.limit_threads(size);
        Ok(())
    }

    /// Say how large the numbers of a thread can be. Divisions and subscripts are
    /// cheaper then.
    fn limit_threads(&mut self, size: [u32; 3]) {
        let [x, y, z] = size.map(|n| i64::from(n) - 1);
        let most = i64::from(MAX_GROUPS);
        let group = [most - 1; 3];
        let global = size.map(|n| most * i64::from(n) - 1);
        let words = [y << 16 | x, z].into_iter().chain(group).chain(global);
        for (slot, most) in (GENERAL_THREAD_BASE..).zip(words) {
            let place = buffer::input_hint(slot);
            self.loop_tmp_bounds.retain(|hint| hint.0 != place);
            self.loop_tmp_bounds.push((place, 0, most));
        }
    }

    /// A subscript of something that has `count` elements. Zero takes the place of
    /// those outside.
    fn inside(&mut self, input: usize, count: u32, line: usize) -> Result<usize> {
        let nodes = &self.p.nodes;
        let (least, most) = buffer::int_bounds_with(nodes, input, 16, &self.loop_tmp_bounds);
        if 0 <= least && most < i64::from(count) {
            return Ok(input);
        }
        let limit = count;
        self.p.push(Expr::ClampIndex { input, limit }, line)
    }

    /// `shared vec4 a[8], b;`
    fn shared_variables(&mut self) -> Result<()> {
        self.p.expect("shared")?;
        self.eat_precision();
        let ty = self.p.take()?;
        let line = ty.line;
        let mut dimensions = Vec::new();
        while let Some(count) = self.length_up_to(MAX_SHARED / 4)? {
            dimensions.push(count as u32);
        }
        loop {
            let name = self.language.identifier(&mut self.p)?;
            let mut own = Vec::new();
            while let Some(count) = self.length_up_to(MAX_SHARED / 4)? {
                own.push(count as u32);
            }
            own.extend_from_slice(&dimensions);
            if own.contains(&0) {
                return Err(error(line, "expected a positive array length"));
            }
            self.blocks.global(name, line)?;
            let place =
                self.blocks
                    .workgroup_place(ty.text, &own, self.compute.shared_bytes, line)?;
            let (place, end) = place.ok_or(error(line, "unsupported type of a shared variable"))?;
            if end > MAX_SHARED {
                return Err(error(line, "too much memory of a workgroup"));
            }
            self.compute.shared_bytes = end;
            self.compute.shared.push(Shared { name, place });
            if !self.p.eat(",") {
                return self.p.expect(";");
            }
        }
    }

    /// What the hardware or the driver says about the threads.
    pub(super) fn thread_number(&mut self, name: &str, line: usize) -> Result<Option<Value>> {
        if self.stage != Stage::Compute {
            return Ok(None);
        }
        let size = self.compute.local_size.unwrap_or([1; 3]);
        let mut v = Value::of(Ty::plain(Class::Uint, 3, 1));
        match name {
            "gl_WorkGroupSize" => {
                if self.compute.local_size.is_none() {
                    return Err(error(line, "the size of a workgroup is not known here"));
                }
                for (lane, &size) in v.idx.iter_mut().zip(&size) {
                    *lane = self.word(size, line)?;
                }
            }
            "gl_LocalInvocationID" => v.idx[..3].copy_from_slice(&self.local_number(line)?),
            "gl_WorkGroupID" | "gl_GlobalInvocationID" => {
                let first = if name == "gl_WorkGroupID" { 2 } else { 5 };
                for (lane, slot) in v.idx.iter_mut().zip(first..first + 3) {
                    *lane = self.thread_word(slot, line)?;
                }
            }
            "gl_LocalInvocationIndex" => {
                let [x, y, z] = self.local_number(line)?;
                let mut index = x;
                for (number, factor) in [(y, size[0]), (z, size[0] * size[1])] {
                    let factor = self.word(factor, line)?;
                    let part = Expr::IMul(number, factor).fold(&self.p.nodes);
                    let part = self.p.push(part, line)?;
                    let sum = Expr::IAdd(index, part).fold(&self.p.nodes);
                    index = self.p.push(sum, line)?;
                }
                v = Value::single(index);
                v.class = Class::Uint;
            }
            WORKGROUPS => {
                let ty = Ty::plain(Class::Uint, 3, 1);
                return self
                    .driver_uniform(Cow::Borrowed(WORKGROUPS), ty, line)
                    .map(Some);
            }
            _ => return Ok(None),
        }
        Ok(Some(v))
    }

    fn thread_word(&mut self, k: u16, line: usize) -> Result<usize> {
        self.p
            .push(Expr::Input(Type::U32, GENERAL_THREAD_BASE + k), line)
    }

    /// The number of a thread in its workgroup.
    fn local_number(&mut self, line: usize) -> Result<[usize; 3]> {
        let size = self.compute.local_size.unwrap_or([1; 3]);
        let zero = self.word(0, line)?;
        let mut number = [zero; 3];
        if size[0] > 1 {
            let both = self.thread_word(0, line)?;
            // The fewer bits, the more is known about the number.
            let mask = self.word(size[0].next_power_of_two() - 1, line)?;
            number[0] = self.p.push(Expr::Bitwise(Bitwise::And, both, mask), line)?;
        }
        if size[1] > 1 {
            let both = self.thread_word(0, line)?;
            let shift = self.word(16, line)?;
            number[1] = self
                .p
                .push(Expr::Bitwise(Bitwise::Shr, both, shift), line)?;
        }
        if size[2] > 1 {
            number[2] = self.thread_word(1, line)?;
        }
        Ok(number)
    }

    /// Read a name with its fields and subscripts, if it is in memory that the
    /// shader can change.
    pub(super) fn reference(&mut self, depth: usize) -> Result<Option<Reference>> {
        let name = self.p.current();
        let private = self.private(name.text).cloned();
        let none = self.stage != Stage::Compute && !self.translated;
        if private.is_none() && (none || self.variable(name.text).is_some()) {
            return Ok(None);
        }
        let shared = self.compute.shared.iter().find(|s| s.name == name.text);
        let (mut reference, dimensions) = if let Some(place) = private {
            (Reference::private(place), Vec::new())
        } else if let Some(shared) = shared {
            let place = shared.place.clone();
            (
                Reference {
                    memory: Memory::Workgroup,
                    place,
                    moving: None,
                    vector: None,
                    reads: true,
                    writes: true,
                },
                Vec::new(),
            )
        } else {
            let Some((place, dimensions, block)) = self.blocks.storage_place(name.text) else {
                return Ok(None);
            };
            (
                Reference {
                    memory: Memory::Global,
                    place,
                    moving: None,
                    vector: None,
                    reads: block.reads,
                    writes: block.writes,
                },
                dimensions.to_vec(),
            )
        };
        self.p.take()?;
        let mut element = 0;
        for count in dimensions {
            self.p.expect("[")?;
            match self.subscript(count as usize, depth)? {
                Subscript::Constant(k) => element = element * count as usize + k,
                Subscript::Node(_) => {
                    return Err(error(name.line, "storage block index must be constant"));
                }
            }
        }
        reference.place.block += element;
        if self.words_at(&mut reference, depth)? {
            return Ok(Some(reference));
        }
        loop {
            if let Some(vector) = &mut reference.vector {
                let (count, stride) = match (vector.columns, vector.rows) {
                    (1, 1) => break,
                    (1, rows) => (rows, vector.to_row),
                    (columns, _) => (columns, vector.to_column),
                };
                if !self.p.eat("[") {
                    if vector.columns == 1 && self.components(&mut reference)? {
                        continue;
                    }
                    break;
                }
                if vector.columns > 1 {
                    vector.columns = 1;
                } else {
                    vector.rows = 1;
                }
                self.step_into(&mut reference, count, stride, depth)?;
                continue;
            }
            match reference.place.part() {
                Part::Record(_) if self.p.current().text == "." => {
                    self.p.take()?;
                    let field = self.p.take()?;
                    reference.place = reference
                        .place
                        .field(field.text)
                        .ok_or(error(field.line, "unknown block member"))?;
                }
                Part::Array(count, stride) if self.p.current().text == "[" => {
                    self.p.take()?;
                    self.step_into(&mut reference, count, stride, depth)?;
                    reference.place = reference.place.element();
                }
                Part::Value(shape, row_major) => {
                    let stride = reference.place.stride();
                    let (to_column, to_row) = match row_major {
                        true => (4, stride),
                        false => (stride, 4),
                    };
                    reference.vector = Some(Vector {
                        scalar: shape.scalar,
                        columns: shape.columns.into(),
                        rows: shape.rows.into(),
                        to_column,
                        to_row,
                    });
                }
                Part::Record(_) | Part::Array(..) => break,
            }
        }
        Ok(Some(reference))
    }

    /// Read `.f3[a][16]` behind an array of words in translated text: three
    /// floats at the sum of these bytes. Returns false without having read
    /// anything if this is not next.
    fn words_at(&mut self, reference: &mut Reference, depth: usize) -> Result<bool> {
        let next = self.p.tokens.get(self.p.at + 1);
        let next = next.filter(|_| self.translated && self.p.current().text == ".");
        let Some(&[kind, count @ b'1'..=b'4']) = next.map(|t| t.text.as_bytes()) else {
            return Ok(false);
        };
        let scalar = match kind {
            b'f' => blocks::Scalar::Float,
            b'i' => blocks::Scalar::Int,
            b'u' => blocks::Scalar::Uint,
            _ => return Ok(false),
        };
        let rows = u32::from(count - b'0');
        let line = self.p.take()?.line;
        self.p.take()?;
        let (mut offset, mut moving) = (0u32, None);
        while self.p.eat("[") {
            match self.subscript(1 << 31, depth)? {
                Subscript::Constant(bytes) => {
                    offset = offset
                        .checked_add(bytes as u32)
                        .filter(|&offset| offset < 1 << 31)
                        .ok_or(error(line, "subscript out of range"))?;
                }
                Subscript::Node(node) => {
                    let node = self.as_unsigned(node, line)?;
                    moving = Some(match moving {
                        Some(before) => self.p.push(Expr::IAdd(before, node), line)?,
                        None => node,
                    });
                }
            }
        }
        // What lies behind the memory of a workgroup belongs to another one.
        if let (Memory::Workgroup, Part::Array(words, _)) =
            (reference.memory, reference.place.part())
        {
            let last = (4 * words).saturating_sub(4 * rows);
            if let Some(node) = moving {
                let start = self.word(offset, line)?;
                let at = self.p.push(Expr::IAdd(node, start), line)?;
                moving = Some(self.inside(at, last + 1, line)?);
                offset = 0;
            }
            offset = offset.min(last);
        }
        reference.place.offset += offset;
        reference.moving = moving;
        reference.vector = Some(Vector {
            scalar,
            columns: 1,
            rows,
            to_column: 0,
            to_row: 4,
        });
        Ok(true)
    }

    /// Read a swizzle that takes neighbors in their order, such as `.y` or `.zw`.
    /// They are loaded without the others.
    fn components(&mut self, reference: &mut Reference) -> Result<bool> {
        let Some(vector) = &mut reference.vector else {
            return Ok(false);
        };
        let next = self.p.tokens.get(self.p.at + 1);
        let Some(&name) = next.filter(|_| self.p.current().text == ".") else {
            return Ok(false);
        };
        let swizzle = places::Swizzle::parse(name, vector.rows as usize)?;
        let lanes = swizzle.lanes();
        if lanes.windows(2).any(|pair| pair[1] != pair[0] + 1) {
            return Ok(false);
        }
        reference.place.offset += lanes[0] as u32 * vector.to_row;
        vector.rows = lanes.len() as u32;
        self.p.take()?;
        self.p.take()?;
        Ok(true)
    }

    /// Read `index]` and go to that element. `count` is zero for an array as
    /// long as its buffer.
    fn step_into(
        &mut self,
        reference: &mut Reference,
        count: u32,
        stride: u32,
        depth: usize,
    ) -> Result<()> {
        let line = self.p.current().line;
        let most = if count == 0 { u32::MAX } else { count };
        let node = match self.subscript(most as usize, depth)? {
            Subscript::Constant(k) => {
                let bytes = (k as u32).checked_mul(stride);
                let offset = bytes.and_then(|bytes| reference.place.offset.checked_add(bytes));
                reference.place.offset = offset
                    .filter(|&offset| offset < 1 << 31)
                    .ok_or(error(line, "subscript out of range"))?;
                return Ok(());
            }
            Subscript::Node(node) => node,
        };
        // What lies behind the memory of a workgroup belongs to another one, and a
        // thread could lose other variables.
        let node = if reference.memory != Memory::Global {
            let input = self.as_unsigned(node, line)?;
            self.inside(input, count, line)?
        } else {
            node
        };
        let bytes = self.steps(node, stride, line)?;
        reference.moving = Some(match reference.moving {
            Some(before) => self.p.push(Expr::IAdd(before, bytes), line)?,
            None => bytes,
        });
        Ok(())
    }

    /// The bytes in front of an element.
    pub(super) fn steps(&mut self, node: usize, stride: u32, line: usize) -> Result<usize> {
        let stride = self.word(stride, line)?;
        self.p.push(Expr::IMul(node, stride), line)
    }

    fn as_unsigned(&mut self, node: usize, line: usize) -> Result<usize> {
        match self.p.nodes[node].ty() {
            Type::I32 => self.p.push(Expr::ToUnsigned(node), line),
            _ => Ok(node),
        }
    }

    /// The type of what a reference leads to.
    pub(super) fn referred(&self, reference: &Reference, line: usize) -> Result<Ty> {
        let ty = match &reference.vector {
            Some(vector) => Some(vector.ty()),
            None => self.block_type(&reference.place),
        };
        let ty = ty.ok_or(error(line, "unsupported block member type"))?;
        if ty.lanes() == 0 {
            return Err(error(line, "an array without a length is no value"));
        }
        ty.value(line)
    }

    /// All scalars of a value, in its order. Those of each part can be in one access.
    fn memory_lanes(reference: &Reference) -> Vec<Vec<Lane>> {
        fn vectors(place: &Place, base: u32, out: &mut Vec<Vec<Lane>>) {
            let at = place.offset - base;
            match place.part() {
                Part::Record(_) => {
                    for field in place.fields() {
                        vectors(&field, base, out);
                    }
                }
                Part::Array(count, stride) => {
                    for k in 0..count {
                        let mut element = place.element();
                        element.offset += k * stride;
                        vectors(&element, base, out);
                    }
                }
                Part::Value(shape, row_major) => {
                    let stride = place.stride();
                    let (to_column, to_row) = match row_major {
                        true => (4, stride),
                        false => (stride, 4),
                    };
                    let vector = Vector {
                        scalar: shape.scalar,
                        columns: shape.columns.into(),
                        rows: shape.rows.into(),
                        to_column,
                        to_row,
                    };
                    columns(&vector, at, out);
                }
            }
        }
        fn columns(vector: &Vector, at: u32, out: &mut Vec<Vec<Lane>>) {
            for c in 0..vector.columns {
                let lane = |r| Lane {
                    at: at + c * vector.to_column + r * vector.to_row,
                    scalar: vector.scalar,
                };
                out.push((0..vector.rows).map(lane).collect());
            }
        }
        let mut out = Vec::new();
        match &reference.vector {
            Some(vector) => columns(vector, 0, &mut out),
            None => vectors(&reference.place, reference.place.offset, &mut out),
        }
        // Nobody else sees how many accesses it takes to copy a variable of a thread.
        match reference.memory {
            Memory::Private => vec![out.concat()],
            _ => out,
        }
    }

    /// What the driver says about the buffer of a block.
    fn storage_word(&mut self, block: usize, what: &str, line: usize) -> Result<usize> {
        let name = Cow::Owned(format!("{STORAGE}{block}.{what}"));
        let ty = Ty::plain(Class::Uint, 1, 1);
        Ok(self.driver_uniform(name, ty, line)?.idx[0])
    }

    /// The address of `bytes` in the part that `reference` leads to, `at` bytes
    /// behind its start. It never leads out of the buffer.
    pub(super) fn address(
        &mut self,
        reference: &Reference,
        at: u32,
        bytes: u32,
        line: usize,
    ) -> Result<usize> {
        let mut offset = self.word(reference.place.offset + at, line)?;
        if let Some(moving) = reference.moving {
            let sum = Expr::IAdd(moving, offset);
            offset = match reference.place.offset + at {
                0 => moving,
                _ => self.p.push(sum, line)?,
            };
        }
        if reference.memory != Memory::Global {
            return Ok(offset);
        }
        let block = reference.place.block;
        let last = self.storage_word(block, &format!("last.{bytes}"), line)?;
        let beyond = self
            .p
            .push(Expr::FCompare(FloatCmp::UGt, offset, last), line)?;
        let offset = self.p.push(
            Expr::FSelect {
                cond: beyond,
                yes: last,
                no: offset,
            },
            line,
        )?;
        let start = self.storage_word(block, "address", line)?;
        self.p.push(Expr::IAdd(start, offset), line)
    }

    /// The value that a reference leads to.
    pub(super) fn load(&mut self, reference: &Reference, line: usize) -> Result<Value> {
        if !reference.reads {
            return Err(error(line, "the shader may not read this buffer"));
        }
        let mut value = Value::of(self.referred(reference, line)?);
        let mut out = 0;
        for vector in Self::memory_lanes(reference) {
            for run in runs(&vector, |_, _| true) {
                let words = run.len() as u32;
                let address = self.address(reference, run[0].at, 4 * words, line)?;
                let ty = class_of(run[0].scalar);
                // The memory has integers for booleans.
                let raw = match ty {
                    Class::Bool => Type::U32,
                    _ => ty.node(),
                };
                let deed = Deed::Load(words as u8);
                let results = (run.len(), raw);
                let nodes = self.act(deed, reference.home(), address, &[], results, line)?;
                for &node in &nodes[..run.len()] {
                    value.idx[out] = match ty {
                        Class::Bool => self.is_set(node, line)?,
                        _ => node,
                    };
                    out += 1;
                }
            }
        }
        if value.len == 1 {
            value.idx = Lanes::all(value.idx[0]);
        }
        Ok(value)
    }

    fn is_set(&mut self, word: usize, line: usize) -> Result<usize> {
        let zero = self.word(0, line)?;
        let unset = self
            .p
            .push(Expr::FCompare(FloatCmp::IEq, word, zero), line)?;
        self.not_pred(unset, line)
    }

    /// Store the scalars of `new` that are not those of `old`.
    pub(super) fn store_changes(
        &mut self,
        reference: &Reference,
        old: &Value,
        new: &Value,
        line: usize,
    ) -> Result<()> {
        if !reference.writes {
            return Err(error(line, "the shader may not write to this buffer"));
        }
        let mut first = 0;
        for vector in Self::memory_lanes(reference) {
            let changed = |k: usize| old.idx[first + k] != new.idx[first + k];
            let mut at = 0;
            for run in runs(&vector, |a, b| changed(a) == changed(b)) {
                let nodes = &new.idx[first + at..first + at + run.len()];
                if changed(at) {
                    let mut data = [0; 4];
                    for (dst, (&node, lane)) in data.iter_mut().zip(nodes.iter().zip(run)) {
                        *dst = match lane.scalar {
                            blocks::Scalar::Bool => {
                                let [yes, no] = [self.word(1, line)?, self.word(0, line)?];
                                let choice = Expr::FSelect {
                                    cond: node,
                                    yes,
                                    no,
                                };
                                self.p.push(choice, line)?
                            }
                            _ => node,
                        };
                    }
                    let words = run.len();
                    let address = self.address(reference, run[0].at, 4 * words as u32, line)?;
                    let deed = Deed::Store(words as u8);
                    let nothing = (0, Type::U32);
                    self.act(
                        deed,
                        reference.home(),
                        address,
                        &data[..words],
                        nothing,
                        line,
                    )?;
                }
                at += run.len();
            }
            first += vector.len();
        }
        Ok(())
    }

    /// A value from memory that the shader can change, or the length of an
    /// array there. Returns None without having read anything if the next name
    /// is not in such memory.
    pub(super) fn memory_value(&mut self, depth: usize) -> Result<Option<Value>> {
        let line = self.p.current().line;
        let Some(reference) = self.reference(depth)? else {
            return Ok(None);
        };
        if let Part::Array(count, stride) = reference.place.part()
            && reference.vector.is_none()
            && self.eat_length()
        {
            if count != 0 {
                return self.signed_number(count as usize, line).map(Some);
            }
            return self.open_length(&reference, stride, line).map(Some);
        }
        self.load(&reference, line).map(Some)
    }

    /// Elements of an array that is as long as its buffer.
    fn open_length(&mut self, reference: &Reference, stride: u32, line: usize) -> Result<Value> {
        let unsigned = |node| Value {
            class: Class::Uint,
            ..Value::single(node)
        };
        let size = self.storage_word(reference.place.block, "size", line)?;
        let start = self.word(reference.place.offset, line)?;
        // The block can be longer than its buffer.
        let short = self
            .p
            .push(Expr::FCompare(FloatCmp::UGt, start, size), line)?;
        let rest = self.p.push(Expr::ISub(size, start), line)?;
        let zero = self.word(0, line)?;
        let rest = self.p.push(
            Expr::FSelect {
                cond: short,
                yes: zero,
                no: rest,
            },
            line,
        )?;
        let stride = self.word(stride, line)?;
        let mut length = self.integer_binary("/", unsigned(rest), unsigned(stride), line)?;
        length.class = Class::Sint;
        Ok(length)
    }

    /// Functions that change memory or wait for others. Returns None without
    /// having read anything if the next name is none of them.
    pub(super) fn memory_call(&mut self, depth: usize) -> Result<Option<Value>> {
        if self.stage != Stage::Compute {
            return Ok(None);
        }
        let name = self.p.current();
        let line = name.line;
        let wait = match name.text {
            "barrier" => Some(Deed::Barrier),
            "memoryBarrier"
            | "memoryBarrierBuffer"
            | "memoryBarrierShared"
            | "memoryBarrierImage"
            | "memoryBarrierAtomicCounter"
            | "groupMemoryBarrier" => Some(Deed::Fence),
            _ => None,
        };
        if let Some(deed) = wait {
            self.p.take()?;
            self.p.expect("(")?;
            self.p.eat("void");
            self.p.expect(")")?;
            let address = self.word(0, line)?;
            let nothing = (0, Type::U32);
            self.act(deed, (Memory::Global, 0), address, &[], nothing, line)?;
            return Ok(Some(Value::floats(0, 1)));
        }
        let Some(mut operation) = name.text.strip_prefix("atomic").and_then(operation) else {
            return Ok(None);
        };
        self.p.take()?;
        self.p.expect("(")?;
        let wrong = error(line, "an atomic function needs an integer in memory");
        let reference = self.reference(depth)?.ok_or(wrong)?;
        let ty = self.referred(&reference, line)?;
        if ty.lanes() != 1 || !ty.class.is_integer() {
            return Err(wrong);
        }
        if !reference.writes {
            return Err(error(line, "the shader may not write to this buffer"));
        }
        let mut operands = [0; 2];
        let count = if operation == Operation::CompSwap {
            2
        } else {
            1
        };
        for operand in &mut operands[..count] {
            self.p.expect(",")?;
            let value = self.general_expr(0, depth + 1)?;
            *operand = self.coerce_value(value, ty, line)?.idx[0];
        }
        self.p.expect(")")?;
        // The hardware wants the new word first.
        if count == 2 {
            operands.swap(0, 1);
        }
        if ty.class == Class::Sint {
            operation = with_sign(operation);
        }
        let address = self.address(&reference, 0, 4, line)?;
        let deed = Deed::Change(operation);
        let results = (1, Type::U32);
        let data = &operands[..count];
        let old = self.act(deed, reference.home(), address, data, results, line)?;
        let mut old = Value::single(old[0]);
        old.class = ty.class;
        Ok(Some(old))
    }
}

/// Split a vector into parts of up to four words that follow each other in
/// memory. `same` can keep two neighbors apart.
fn runs(vector: &[Lane], same: impl Fn(usize, usize) -> bool) -> Vec<&[Lane]> {
    let mut out = Vec::new();
    let mut start = 0;
    for k in 1..=vector.len() {
        if k == vector.len()
            || vector[k].at != vector[k - 1].at + 4
            || vector[k].scalar != vector[k - 1].scalar
            || k - start == 4
            || !same(k - 1, k)
        {
            out.push(&vector[start..k]);
            start = k;
        }
    }
    out
}

/// Limits that only shaders since GLSL ES 3.10 can name.
pub(super) fn limit(name: &str) -> Option<&'static [i32]> {
    const LOCAL: [i32; 3] = {
        let [x, y, z] = MAX_LOCAL;
        [x as i32, y as i32, z as i32]
    };
    Some(match name {
        "gl_MaxComputeWorkGroupCount" => &[65535; 3],
        "gl_MaxComputeWorkGroupSize" => &LOCAL,
        "gl_MaxComputeUniformComponents" => &[4096],
        "gl_MaxComputeTextureImageUnits" => &[16],
        "gl_MaxImageUnits" | "gl_MaxComputeImageUniforms" | "gl_MaxCombinedImageUniforms" => &[8],
        "gl_MaxVertexImageUniforms" | "gl_MaxFragmentImageUniforms" => &[0],
        "gl_MaxCombinedShaderOutputResources" => &[32],
        "gl_MaxAtomicCounterBindings"
        | "gl_MaxComputeAtomicCounterBuffers"
        | "gl_MaxCombinedAtomicCounterBuffers" => &[counters::COUNTER_BUFFERS as i32],
        "gl_MaxAtomicCounterBufferSize" => &[counters::COUNTER_BYTES as i32],
        "gl_MaxComputeAtomicCounters" | "gl_MaxCombinedAtomicCounters" => {
            &[counters::MAX_COUNTERS as i32]
        }
        "gl_MaxVertexAtomicCounterBuffers"
        | "gl_MaxFragmentAtomicCounterBuffers"
        | "gl_MaxVertexAtomicCounters"
        | "gl_MaxFragmentAtomicCounters" => &[0],
        _ => return None,
    })
}
