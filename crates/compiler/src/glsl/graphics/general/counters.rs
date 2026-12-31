//! Atomic counters of a compute shader: unsigned integers in buffers with binding
//! points of their own. For what follows they are as those in any other buffer.
use super::*;
use acts::Deed;
use g31_bifrost::atomic::Operation;
use memory::Reference;
use places::{Root, Subscript};

/// Binding points for buffers with counters, each of which a shader can use.
pub const COUNTER_BUFFERS: usize = 8;
/// Bytes that the counters of a binding point can take, and counters in all.
pub const COUNTER_BYTES: u32 = 16384;
pub const MAX_COUNTERS: u32 = 1024;
/// Their buffers follow the others where an access names its memory.
pub(in crate::glsl::graphics) const FIRST: usize = 128;

/// A counter that a shader uses, or an array of them. An array of arrays is several.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Counter {
    pub name: String,
    pub offset: u32,
    /// The length of an array.
    pub array: Option<u32>,
}

impl Counter {
    fn end(&self) -> u32 {
        self.offset + 4 * self.array.unwrap_or(1)
    }
}

/// The counters that belong to one binding point.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CounterBuffer {
    pub binding: u32,
    /// Bytes that they need.
    pub size: u32,
    /// Whether the shader changes any of them.
    pub changed: bool,
    pub counters: Vec<Counter>,
}

/// What a shader has declared.
#[derive(Clone, Debug, Default)]
pub(in crate::glsl::graphics) struct Counters {
    buffers: [Vec<Counter>; COUNTER_BUFFERS],
    /// Where the next one goes that does not say it.
    next: [u32; COUNTER_BUFFERS],
}

impl Counters {
    /// Forget those that nothing names.
    pub(super) fn keep(&mut self, used: impl Fn(&str) -> bool) {
        let variable = |c: &Counter| c.name.split('[').next().is_some_and(&used);
        for buffer in &mut self.buffers {
            buffer.retain(variable);
        }
    }

    /// All buffers with counters. Their numbers are those of their binding
    /// points in `changed`.
    pub(in crate::glsl::graphics) fn buffers(
        &self,
        changed: impl Fn(usize) -> bool,
    ) -> Vec<CounterBuffer> {
        let known = self.buffers.iter().enumerate();
        let known = known.filter(|(_, counters)| !counters.is_empty());
        let buffer = |(binding, counters): (usize, &Vec<Counter>)| CounterBuffer {
            binding: binding as u32,
            size: counters.iter().map(Counter::end).max().unwrap_or(0),
            changed: changed(FIRST + binding),
            counters: counters.clone(),
        };
        known.map(buffer).collect()
    }

    /// The place of the first of a variable's counters.
    fn declare(
        &mut self,
        binding: usize,
        offset: Option<u32>,
        name: &str,
        lengths: Lengths,
    ) -> Option<u32> {
        let offset = offset.unwrap_or(self.next[binding]);
        let new = lengths.all() as u32;
        let end = offset.checked_add(4 * new)?;
        let apart = |other: &Counter| other.end() <= offset || end <= other.offset;
        let known = self.buffers.iter().flatten();
        let count: u32 = known.map(|c| c.array.unwrap_or(1)).sum();
        let fits = offset.is_multiple_of(4)
            && end <= COUNTER_BYTES
            && count + new <= MAX_COUNTERS
            && self.buffers[binding].iter().all(apart);
        if !fits {
            return None;
        }
        self.next[binding] = end;
        let array = lengths.list().last().map(|&length| u32::from(length));
        let mut names = vec![name.to_owned()];
        for &length in lengths.around().list() {
            let elements = |name: String| (0..length).map(move |k| format!("{name}[{k}]"));
            names = names.into_iter().flat_map(elements).collect();
        }
        let step = 4 * array.unwrap_or(1) as usize;
        let offsets = (offset..end).step_by(step);
        let counters = names.into_iter().zip(offsets);
        self.buffers[binding].extend(counters.map(|(name, offset)| Counter {
            name,
            offset,
            array,
        }));
        Some(offset)
    }
}

impl<'a> Reader<'a> {
    pub(super) fn counter_follows(&self) -> bool {
        self.stage == Stage::Compute && self.p.current().text == "atomic_uint"
    }

    /// `atomic_uint a, b[2];` behind all qualifiers, or `atomic_uint;` to say
    /// where the next one goes.
    pub(super) fn counter_declaration(
        &mut self,
        binding: Option<u32>,
        offset: Option<u32>,
        precision: Option<blocks::Precision>,
    ) -> Result<()> {
        let line = self.p.take()?.line;
        if precision.is_some_and(|p| p != blocks::Precision::High) {
            return Err(error(line, "an atomic counter is highp"));
        }
        let binding = binding.ok_or(error(line, "an atomic counter needs a binding"))?;
        let binding = usize::try_from(binding).unwrap_or(usize::MAX);
        if binding >= COUNTER_BUFFERS {
            return Err(error(line, "no such binding point for atomic counters"));
        }
        let wrong = error(line, "wrong place of an atomic counter");
        if self.p.eat(";") {
            if let Some(offset) = offset {
                if !offset.is_multiple_of(4) || offset >= COUNTER_BYTES {
                    return Err(wrong);
                }
                self.compute.counters.next[binding] = offset;
            }
            return Ok(());
        }
        let common = self.lengths()?;
        let mut offset = offset;
        loop {
            let name = self.language.identifier(&mut self.p)?;
            let ty = self.array_of(Ty::plain(Class::Counter, 2, 1), common, line)?;
            if ty.array.is_open() {
                return Err(error(line, "an array of atomic counters without a length"));
            }
            self.blocks.global(name, line)?;
            let counters = &mut self.compute.counters;
            let place = counters.declare(binding, offset.take(), name, ty.array);
            let first = place.ok_or(wrong)?;
            let block = self.word((FIRST + binding) as u32, line)?;
            let mut lanes = Vec::new();
            for k in 0..ty.array.all() as u32 {
                lanes.extend([block, self.word(first + 4 * k, line)?]);
            }
            self.define_lanes(name, ty, &lanes, line)?;
            if !self.p.eat(",") {
                return self.p.expect(";");
            }
        }
    }

    /// The counter that a name stands for, with subscripts behind an array.
    fn counter(&mut self, depth: usize) -> Result<Reference> {
        let name = self.p.take()?;
        let wrong = error(name.line, "expected an atomic counter");
        let (counter, length) = match self.variable(name.text).ok_or(wrong)? {
            Root::Name(i) => (&self.names[i].1, None),
            Root::Array(k) => {
                let elements = &self.local_arrays[k].elems;
                (&elements[0], Some(elements.len()))
            }
        };
        if counter.class != Class::Counter {
            return Err(wrong);
        }
        let inner = counter.ty().array;
        let outer = length.map_or(Lengths::NONE, Lengths::one);
        let mut lengths = inner.within(outer).ok_or(wrong)?;
        let (block, start) = (counter.idx[0], counter.idx[1]);
        let Expr::Literal(_, block) = self.p.nodes[block] else {
            return Err(wrong);
        };
        // The argument of a function can be any element of an array.
        let (mut offset, mut moving) = match self.p.nodes[start] {
            Expr::Literal(_, offset) => (offset, None),
            _ => (0, Some(start)),
        };
        while !lengths.is_empty() {
            self.p.expect("[")?;
            let length = lengths.outer();
            lengths = lengths.inner();
            let step = 4 * lengths.all() as u32;
            match self.subscript(length, depth)? {
                Subscript::Constant(k) => offset += step * k as u32,
                Subscript::Node(node) => {
                    let steps = self.steps(node, step, name.line)?;
                    moving = Some(match moving {
                        Some(before) => self.p.push(Expr::IAdd(before, steps), name.line)?,
                        None => steps,
                    });
                }
            }
        }
        Ok(Reference::counter(block as usize, offset, moving))
    }

    /// Functions for counters. Returns None without having read anything if the
    /// next name is none of them.
    pub(super) fn counter_call(&mut self, depth: usize) -> Result<Option<Value>> {
        let name = self.p.current();
        let line = name.line;
        let step = match name.text {
            "atomicCounter" => None,
            "atomicCounterIncrement" => Some(1),
            "atomicCounterDecrement" => Some(u32::MAX),
            _ => return Ok(None),
        };
        if self.stage != Stage::Compute {
            return Ok(None);
        }
        self.p.take()?;
        self.p.expect("(")?;
        let counter = self.counter(depth)?;
        self.p.expect(")")?;
        let Some(step) = step else {
            return self.load(&counter, line).map(Some);
        };
        let step = self.word(step, line)?;
        let address = self.address(&counter, 0, 4, line)?;
        let deed = Deed::Change(Operation::Add);
        let results = (1, Type::U32);
        let [old, ..] = self.act(deed, counter.home(), address, &[step], results, line)?;
        // Only one of the functions gives the number from before.
        let number = match name.text {
            "atomicCounterDecrement" => self.p.push(Expr::IAdd(old, step), line)?,
            _ => old,
        };
        Ok(Some(Value {
            class: Class::Uint,
            ..Value::single(number)
        }))
    }
}
