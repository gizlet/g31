//! Programs of one compute shader.
use super::*;
use crate::glsl::graphics::general::{
    CounterBuffer, Deed, FIRST_COUNTERS, Image, ImageWord, STORAGE, WORKGROUPS,
};
use std::borrow::Cow;

/// What the driver has to put into a word of the uniforms for each dispatch.
/// Buffers have the numbers that they have in `Kernel::buffers`, followed by those
/// in `Kernel::counters`, and images those in `Kernel::images`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DriverWord {
    /// Where a buffer starts. The upper half of the address has to be zero.
    Address(u8),
    /// Bytes in a buffer.
    Size(u8),
    /// The greatest offset with that many bytes behind it in the buffer.
    Last(u8, u8),
    /// Number of workgroups along an axis.
    Groups(u8),
    Image(u8, ImageWord),
}

impl DriverWord {
    /// Uniforms of the driver have such names.
    pub(in crate::glsl::graphics) fn parse(name: &str) -> Option<Self> {
        if let Some((image, word)) = ImageWord::parse(name) {
            return Some(Self::Image(image, word));
        }
        let (buffer, what) = name.strip_prefix(STORAGE)?.split_once('.')?;
        let buffer = buffer.parse().ok()?;
        Some(match what {
            "address" => Self::Address(buffer),
            "size" => Self::Size(buffer),
            _ => Self::Last(buffer, what.strip_prefix("last.")?.parse().ok()?),
        })
    }

    /// Give the buffers of counters numbers behind the `buffers` others.
    fn numbered(self, buffers: usize, counters: &[CounterBuffer]) -> Self {
        let number = |k: u8| {
            let binding = usize::from(k).checked_sub(FIRST_COUNTERS);
            let at = |b: usize| counters.iter().position(|c| c.binding as usize == b);
            binding.and_then(at).map_or(k, |i| (buffers + i) as u8)
        };
        match self {
            Self::Address(k) => Self::Address(number(k)),
            Self::Size(k) => Self::Size(number(k)),
            Self::Last(k, bytes) => Self::Last(number(k), bytes),
            other => other,
        }
    }
}

/// What only programs of a compute shader have.
#[derive(Debug)]
pub struct Kernel {
    /// Threads of a workgroup along each axis.
    pub local_size: [u32; 3],
    /// Bytes that the threads of a workgroup share.
    pub shared_bytes: u32,
    /// Bytes that each thread has for itself.
    pub private_bytes: u32,
    pub wide_registers: bool,
    /// Whether its threads wait for each other.
    pub barrier: bool,
    /// The registers from r55 on that the hardware has to fill, one bit for
    /// each.
    pub thread_words: u8,
    /// Words of the uniforms that belong to the driver.
    pub driver: Vec<(u16, DriverWord)>,
    pub buffers: Vec<blocks::Buffer>,
    /// Buffers of atomic counters.
    pub counters: Vec<CounterBuffer>,
    pub images: Vec<Image>,
}

/// Compile a shader that `compile_general_shader` has read.
pub fn link_compute(shader: &Shader<'_>) -> Result<Program> {
    let mut linked = link_once(shader);
    let short = linked.as_ref().err().is_some_and(needs_memory);
    let mut shader = Cow::Borrowed(shader);
    while short
        && linked.is_err()
        && let Some(more) = shader.in_memory()
    {
        shader = Cow::Owned(more);
        linked = link_once(&shader).or(linked);
    }
    let (mut program, mut cost) = linked?;
    let often = shader.chooses_often();
    while (cost.is_high() || often)
        && let Some(more) = shader.in_memory().filter(|shader| !shader.is_last_try())
    {
        let same = more.private_bytes() == shader.private_bytes();
        shader = Cow::Owned(more);
        if !same
            && let Ok((other, other_cost)) = link_once(&shader)
            && other_cost.all < cost.all
        {
            (program, cost) = (other, other_cost);
        }
    }
    Ok(program)
}

fn link_once(shader: &Shader<'_>) -> Result<(Program, Cost)> {
    if shader.stage != Stage::Compute {
        return Err(error(1, "not a compute shader"));
    }
    let size = shader.compute.local_size;
    let local_size = size.ok_or(error(
        1,
        "a compute shader needs the size of its workgroups",
    ))?;
    let shader = &ready(opt::optimize(shader), shader);
    let (live, lookups, uses) = mark_general_live_roots(shader, false, &[], false);
    let mut samplers = Samplers::default();
    let units = samplers.add(shader, &lookups)?;

    let mut uniforms = Vec::new();
    let mut words = 0;
    let mut loaded = Vec::new();
    let plan = plan_stage_uniforms(shader, &live, &mut uniforms, &mut words, &mut loaded)?;
    hide_last(&mut uniforms, &mut [&mut loaded]);
    let mut blocks = blocks::Interface::alone(&shader.blocks)?;
    let [slices] = place_blocks(&mut blocks, [(shader, &live)], &mut words)?;

    let buffers = shader.blocks.buffers(|k| shader.changes_buffer(k));
    let counters = &shader.compute.counters;
    let counters = counters.buffers(|k| shader.changes_buffer(k));
    let mut driver = Vec::new();
    for uniform in &uniforms {
        if uniform.name == WORKGROUPS {
            driver.extend((uniform.word..).zip((0..3).map(DriverWord::Groups)));
        } else if let Some(word) = DriverWord::parse(&uniform.name) {
            driver.push((uniform.word, word.numbered(buffers.len(), &counters)));
        }
    }
    let images = shader.images(driver.iter().filter_map(|&(_, what)| match what {
        DriverWord::Image(k, word) => Some((k, word)),
        _ => None,
    }));
    let mut locations = Locations::new(&[shader])?;
    for image in &images {
        locations.add(&image.name, image.location, 1)?;
    }
    let thread_words = plan.thread_words;
    let mut code = Vec::new();
    let built = build_general_stage(
        shader,
        plan,
        slices,
        Exports::default(),
        &[],
        [false; MAX_VARYINGS],
        &[],
        &units,
        live,
        uses,
        Slots::default(),
        &mut code,
    )?;
    let barrier = |act: &Act| act.deed == Deed::Barrier;
    let cost = built.cost;
    let program = Program {
        fragment_entry: code.len(),
        code,
        uniforms,
        blocks: Arc::new(blocks),
        words,
        push_flags: super::super::PushFlags::from_pushes(&built.push, &[], words),
        vertex_push: built.push,
        sampler: samplers.names.first().cloned(),
        second_sampler: samplers.names.get(1).cloned(),
        samplers: samplers.names,
        sampler_kinds: samplers.kinds,
        sampler_places: samplers.places,
        uniform_locations: shader.uniform_locations,
        inputs: shader.thread_inputs(),
        ubuf_vertex_uniforms: loaded,
        kernel: Some(Box::new(Kernel {
            local_size,
            shared_bytes: shader.compute.shared_bytes,
            private_bytes: built.private_bytes,
            wide_registers: built.wide_regs,
            barrier: shader.compute.acts.iter().any(barrier),
            thread_words,
            driver,
            buffers,
            counters,
            images,
        })),
        id: next_program_id(),
        ..Program::default()
    };
    Ok((program, cost))
}
