//! The encoder for whole passes.
//!
//! It takes one draw after the other and writes each of them once, straight
//! into the memory that the GPU reads. What several draws have in common is
//! there once as well: the states of the shaders, the windows and the tables of
//! textures. No other form of a draw exists in between, and nobody has to know
//! how many there are, so that a pass of many small draws needs little CPU
//! time.
//!
//! `Encoder::draw` writes a draw. Several threads can have an encoder each for
//! draws of a pass that follow each other. `Pass::submit` writes all that
//! belongs to the pass as a whole, and hands it to the GPU.
use super::*;
use crate::ClearColor;
use crate::crew;
use crate::triangle::raster::{self, SampledImage, pair};
use crate::{ColorAttachment, MrtColor, Primitive};
use frame::Frame;
use g31_bifrost::draw;
use g31_bifrost::raster::{ColorState, Window};
use g31_bifrost::triangle::list::{GeneralMeshLayout, MAX_ATTRIBUTES, MAX_INPUT_BUFFERS_BYTES};
use memory::{Memory, Shared, Supply};
use packed::{DrawPlace, Inputs, ListDraw};
use shaders::Shaders;
use std::ops::Range;
use std::sync::{Mutex, PoisonError};
use vertices::Vertices;

mod capture;
mod dispatch;
mod encode;
mod frame;
mod memory;
mod ops;
mod shaders;
#[cfg(test)]
mod tests;
mod textures;
#[cfg(test)]
pub(super) use tests::LIKE_BEFORE;
mod vertices;
pub(in crate::triangle::batch) use vertices::Shape;

pub use capture::Captured;
pub use dispatch::Dispatch;
pub use ops::{DrawTargets, PassClear, RoutedDraw};

pub(super) const MAX_DRAWS: usize = 4096;
/// Outputs of a draw with more bytes than that are not between its descriptors.
const FEW: usize = 16 << 10;
/// Bytes of memory that an encoder takes at once.
const CHUNK: usize = 32 << 10;
/// What the vertex shader of a draw stores has a buffer of its own if it is as
/// large as this.
pub(super) const PIECE: usize = 2 << 20;

/// A single image that the draws of a pass go to.
#[derive(Clone, Copy)]
pub struct DrawTarget<'a> {
    pub color: ColorAttachment<'a>,
    pub offset: u64,
    pub clear: ClearColor,
    pub depth: Option<DepthStencil<'a>>,
    pub opts: packed::ListSubmitOpts,
}

/// A buffer that shaders of a pass read from any place.
#[derive(Clone, Copy)]
pub struct ReadBuffer<'a> {
    pub buffer: &'a Buffer,
    pub vertex: bool,
    pub fragment: bool,
}

/// What a pass has to wait for, and which images are its own already.
#[derive(Clone, Copy, Default)]
pub struct PassWaits<'a> {
    /// These have to be done before the vertex shaders run, and
    pub inputs: &'a [&'a Fence],
    /// these before the fragment shaders do.
    pub fragment: &'a [&'a Fence],
    /// More of the latter, known once the passes before are with the kernel.
    #[allow(clippy::type_complexity)]
    pub deferred: Option<&'a dyn Fn() -> io::Result<Vec<Fence>>>,
    pub writes: &'a [crate::ImageWrite],
    pub reads: Option<&'a std::sync::Mutex<Vec<crate::ImageWrite>>>,
    /// Those that count samples of some draws. The states of the draws have
    /// the addresses.
    pub queries: &'a [&'a crate::Occlusion],
    pub buffers: &'a [ReadBuffer<'a>],
}

/// How each of several targets takes the color of a draw.
#[derive(Clone, Copy)]
pub(super) struct Route<'a> {
    blend: &'a [crate::BlendMode; 8],
    masks: [u8; 8],
}

fn same_route(a: &Option<Route<'_>>, b: &Option<Route<'_>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => a.masks == b.masks && std::ptr::eq(a.blend, b.blend),
        _ => false,
    }
}

/// A draw with references to all that it needs. Draws that have something in
/// common have the same references, and the encoder does not look at it again.
#[derive(Clone, Copy)]
pub struct Call<'a> {
    program: &'a Program,
    uniforms: &'a [f32],
    image: Option<&'a SampledImage>,
    state: &'a RasterState,
    /// None if the state has it.
    place: Option<&'a DrawPlace>,
    vertices: Vertices<'a>,
    /// Only for passes with several targets.
    route: Option<Route<'a>>,
}

impl<'a> Call<'a> {
    /// A draw of a mesh. `place` is None if the state has it.
    pub fn mesh(
        mesh: &'a packed::GeneralMesh,
        program: &'a Program,
        uniforms: &'a [f32],
        image: Option<&'a SampledImage>,
        state: &'a RasterState,
        place: Option<&'a DrawPlace>,
    ) -> Self {
        Self {
            program,
            uniforms,
            image,
            state,
            place,
            vertices: Vertices::Mesh(mesh),
            route: None,
        }
    }

    pub fn new(draw: &'a ListDraw<'a>) -> Self {
        let place = draw.place();
        let call = |program, uniforms, image, state, vertices| Self {
            program,
            uniforms,
            image,
            state,
            place,
            vertices,
            route: None,
        };
        match draw {
            ListDraw::GeneralMesh {
                mesh,
                program,
                uniforms,
                texture,
                state,
            } => call(program, uniforms, *texture, state, Vertices::Mesh(mesh)),
            ListDraw::Arrays(a) => call(
                a.program,
                a.uniforms,
                a.texture,
                &a.state,
                Vertices::Arrays(a),
            ),
            ListDraw::Indexed {
                mesh,
                program,
                uniforms,
                state,
            } => call(program, uniforms, None, state, Vertices::Pairs(mesh)),
        }
    }

    /// The same for several targets. The state does not decide on their colors.
    pub fn to(self, blend: &'a [crate::BlendMode; 8], masks: [u8; 8]) -> Self {
        let route = Some(Route { blend, masks });
        Self { route, ..self }
    }
}

/// What each draw asks of its program.
#[derive(Clone, Copy)]
struct Facts<'a> {
    program: &'a Program,
    inputs: Inputs,
    /// The uniforms that a draw has to have.
    words: usize,
    /// Whether the shaders load some of them from memory.
    loads: bool,
    /// Room for the window and the constants of a draw.
    room: usize,
}

impl<'a> Facts<'a> {
    /// None if the shaders do not find all that they read where this encoder
    /// puts it.
    fn of(program: &'a Program) -> Option<Self> {
        let inputs = Inputs::of(program).filter(|_| supports(program))?;
        let (words, loads) = (program.uniform_words(), program.uses_uniform_buffer());
        let pairs = program.vertex_push_pairs() + program.fragment_push_pairs();
        let in_memory = if loads { 4 * words + 16 } else { 0 };
        Some(Self {
            program,
            inputs,
            words,
            loads,
            room: encode::STATE_BYTES + 8 * pairs as usize + in_memory,
        })
    }
}

/// Programs whose shaders find all that they read where this encoder puts it.
pub(super) fn supports(p: &Program) -> bool {
    Inputs::of(p).is_some()
        && !p.vertex_only()
        && !p.buffer_sampler()
        && !p.polygon_input()
        && p.texel_count_slot().is_none()
        && p.clip_distance_mask() == 0
        && (p.flat_mask() == 0 || p.is_general())
        && !p.fragment_reads_instance_id()
        && (!p.reads_instance_id() || p.hw_instance_id())
        && !p.reads_primitive_id()
        && p.flat_integer_attribute().is_none()
        && p.draw_slots() == [None; 3]
        && p.draws_apart()
        && p.has_fast_push()
}

/// Whether the encoder has a form for this state.
fn fits_state(program: &Program, state: &RasterState) -> bool {
    packed::is_fixed_mesh(state, program)
        && state.color_mask <= 15
        && state.position_w.is_none()
        && state.flat_integer.is_none()
        && state.texel_extent.is_none()
        && (!state.programmable_point_size || program.writes_point_size())
}

/// Whether this encoder can draw all of them. Else they need another path,
/// such as the one that `PreparedLists` starts.
fn accepts<'a>(draws: impl Iterator<Item = Call<'a>>) -> bool {
    let mut seen: Option<(Facts<'a>, Call<'a>)> = None;
    let mut count = 0;
    let mut primitives = 0;
    for draw in draws {
        // Most draws have the shaders and the state of the one before.
        let last = seen.filter(|(facts, _)| std::ptr::eq(facts.program, draw.program));
        let facts = match last {
            Some((facts, _)) => facts,
            None => match Facts::of(draw.program) {
                Some(facts) => facts,
                None => return false,
            },
        };
        let before = last.map(|(_, before)| before);
        let known = before.is_some_and(|b| std::ptr::eq(b.state, draw.state));
        if draw.uniforms.len() != facts.words || !known && !fits_state(draw.program, draw.state) {
            return false;
        }
        let known = before.is_some_and(|b| address(b.image) == address(draw.image));
        if !known && !textures::fit(draw.program, draw.image) {
            return false;
        }
        let Some(added) = draw.vertices.primitives(&facts, draw.state) else {
            return false;
        };
        count += 1;
        primitives += added;
        seen = Some((facts, draw));
    }
    count <= MAX_DRAWS && primitives <= packed::MAX_MESH_PASS_TRIANGLES
}

/// Tells images apart. Zero if there is none.
fn address(texture: Option<&SampledImage>) -> usize {
    texture.map_or(0, SampledImage::address)
}

/// Whether to run the vertex shader in two halves, from one job: the first one
/// for the positions of all vertices that belong to a triangle, and the other
/// one for those of triangles that can be seen. Else one job runs all of it for
/// every vertex, beside another one for the triangles.
///
/// What takes the time is above all the memory that the outputs go to, so that
/// vertices outside of the window or between the samples pay. Measured on the
/// hardware with two varyings, whole frames take up to 4% longer where all
/// vertices can be seen, as long where five of six can, and 12% less where half
/// of them can. One varying saves half as much.
pub(super) fn in_halves(program: &Program, state: &RasterState, shape: &Shape) -> bool {
    // Instances have to start on another line of the cache each.
    let aligned = shape.instances == 1 || shape.stored.is_multiple_of(4 * shape.instances);
    if state.primitive != Primitive::Triangles
        || !aligned
        || program.writes_point_size()
        || program.fragment_config().tls_per_thread != 0
    {
        return false;
    }
    let Some((first, second)) = program.idvs_entries() else {
        return false;
    };
    #[cfg(test)]
    if LIKE_BEFORE.get() {
        return shape.indices > 0 && use_idvs(program, state.cull_front || state.cull_back);
    }
    // The one job takes longer to start. Culling leaves out half of a figure.
    let whole = program.fragment_entry();
    let (least, twice) = match program.interpolator_count() {
        _ if state.cull_front || state.cull_back => (64, whole + 256),
        0 | 1 => return false,
        varyings => (512, 192 * varyings),
    };
    if (shape.vertices * shape.instances) < least {
        return false;
    }
    // Both halves of a skinned figure move its bones.
    let halves = program.code().len() - first;
    debug_assert!((first..program.code().len()).contains(&second));
    halves <= whole + twice || (1..shape.vertices / 2).contains(&shape.indices)
}

/// What all draws of a pass have in common, whoever writes them.
struct Pass<'a> {
    device: &'a Device,
    frame: Frame,
    queries: crate::triangle::occlusion::Batch<'a>,
    forward_pixels: bool,
    start: encode::Start,
}

impl<'a> Pass<'a> {
    /// The first draws can have the rest of the memory that this takes.
    fn new(
        device: &'a Device,
        frame: Frame,
        queries: &[&'a crate::Occlusion],
        supply: &mut impl Supply,
    ) -> io::Result<(Self, Memory<'a>)> {
        let mut memory = block(supply, encode::FIXED)?;
        let start = encode::Start::take(&mut memory, frame.bytes());
        let pass = Self {
            queries: crate::triangle::occlusion::Batch::of(device, queries)?,
            // A draw must not hide what another one counts.
            forward_pixels: device.1.forward_pixels && queries.is_empty(),
            frame,
            device,
            start,
        };
        Ok((pass, memory))
    }
}

/// Memory with so many bytes at least, for one encoder.
fn block<'m>(supply: &mut impl Supply, bytes: usize) -> io::Result<Memory<'m>> {
    let (bytes, gpu) = supply.block(bytes.max(chunk()))?;
    // SAFETY: the supply keeps the memory, which nobody else has, and goes
    // wherever the encoder does.
    Ok(unsafe { Memory::block(bytes, gpu) })
}

/// Draws of a pass that follow each other, while a thread writes them.
struct Encoder<'p, 'a, S> {
    pass: &'p Pass<'a>,
    /// What is free of the last block.
    memory: Memory<'a>,
    supply: S,
    /// Other memory for outputs, its size and what is in use.
    piece: (u64, usize, usize),
    programs: Vec<Facts<'a>>,
    shaders: Vec<(Shaders<'a>, shaders::Placed)>,
    /// The numbers of shaders by the hash of their program and state.
    recent: [u16; 32],
    textures: textures::Tables<'a>,
    /// Identities of code and its addresses.
    code: Vec<(u64, u64)>,
    /// Other buffers with vertices and indices.
    vertices: Vec<Buffer>,
    /// The tables of the last buffers with vertices that the GPU reads in place.
    streams: Vec<vertices::Placed<'a>>,
    last: Option<encode::Last<'a>>,
    chain: draw::Chain,
    jobs: memory::Jobs,
    /// Where the first draw says which one is before it.
    first: Option<encode::Before>,
    draws: usize,
    primitives: usize,
}

impl<'p, 'a, S: Supply> Encoder<'p, 'a, S> {
    /// `before` is the number of draws in front of these, and `memory` some of
    /// the supply that is free.
    pub fn new(pass: &'p Pass<'a>, memory: Memory<'a>, supply: S, before: usize) -> Self {
        Self {
            pass,
            memory,
            supply,
            piece: (0, 0, 0),
            programs: Vec::with_capacity(4),
            shaders: Vec::with_capacity(4),
            recent: [0; 32],
            textures: textures::Tables::default(),
            code: Vec::with_capacity(4),
            vertices: Vec::new(),
            streams: Vec::new(),
            last: None,
            chain: draw::Chain::after((encode::JOBS * before) as u32),
            jobs: memory::Jobs::default(),
            first: None,
            draws: 0,
            primitives: 0,
        }
    }

    /// Have room for so many bytes of descriptors in one block.
    fn reserve(&mut self, bytes: usize) -> io::Result<()> {
        if self.memory.room() < bytes {
            self.memory = block(&mut self.supply, bytes)?;
        }
        Ok(())
    }

    /// The address of memory for what the vertex shader of a draw stores, whose
    /// jobs have their room already.
    fn outputs(&mut self, bytes: usize) -> io::Result<u64> {
        if bytes <= FEW
            && let Some(gpu) = self.memory.outputs(bytes, encode::DRAW_BYTES)
        {
            return Ok(gpu);
        }
        let (gpu, size, used) = self.piece;
        if used + bytes <= size {
            self.piece.2 += bytes;
            return Ok(gpu + used as u64);
        }
        let size = bytes.max(chunk());
        let gpu = self.supply.outputs(size)?;
        self.piece = (gpu, size, bytes);
        Ok(gpu)
    }

    /// The address of the code with this identity.
    fn code(&mut self, id: u64, code: &[u8]) -> io::Result<u64> {
        if let Some(&(_, gpu)) = self.code.iter().find(|known| known.0 == id) {
            return Ok(gpu);
        }
        if !code.len().is_multiple_of(16) || code.len() > blends::LIMIT {
            return Err(invalid("shader code without alignment"));
        }
        let gpu = self.supply.code(id, code)?;
        self.code.push((id, gpu));
        Ok(gpu)
    }

    /// What the encoder knows of a program. None if it cannot draw with it.
    fn facts(&mut self, program: &'a Program) -> Option<Facts<'a>> {
        let same = |f: &&Facts<'a>| std::ptr::eq(f.program, program);
        if let Some(facts) = self.programs.iter().rev().find(same) {
            return Some(*facts);
        }
        let facts = Facts::of(program)?;
        self.programs.push(facts);
        Some(facts)
    }

    /// The number of the shaders in the state of a draw. None if the encoder
    /// has no form for it.
    fn shaders(
        &mut self,
        call: &Call<'a>,
        indexed: bool,
        attributes: u8,
        textures: u32,
    ) -> io::Result<Option<u16>> {
        let Call { program, state, .. } = *call;
        let hash =
            std::ptr::from_ref(program) as usize >> 4 ^ std::ptr::from_ref(state) as usize >> 5;
        let recent = hash % self.recent.len();
        let known = |s: &Shaders<'_>| {
            std::ptr::eq(s.program, program)
                && std::ptr::eq(s.state, state)
                && s.textures == textures
                && s.indexed == indexed
                && s.attributes == attributes
                && same_route(&s.route, &call.route)
        };
        let number = self.recent[recent];
        if self
            .shaders
            .get(usize::from(number))
            .is_some_and(|(s, _)| known(s))
        {
            return Ok(Some(number));
        }
        if !fits_state(program, state) {
            return Ok(None);
        }
        let Pass { frame, queries, .. } = self.pass;
        frame.check(program, state, call.route.is_some())?;
        if state.counter != 0 && (!queries.counts_at(state.counter) || program.restores_depth()) {
            return Err(invalid("a draw for an unknown query"));
        }
        state
            .validate_raster(frame.size, frame.depth.is_some())
            .map_err(io::Error::other)?;
        let key = Shaders {
            attributes,
            textures,
            indexed,
            ..Shaders::new(program, state, call.route)
        };
        let last = self.shaders.iter().enumerate().rev().take(32);
        let number = match last.into_iter().find(|(_, (old, _))| old.same(&key)) {
            Some((number, _)) => number as u16,
            None => self.place_shaders(key)?,
        };
        self.recent[recent] = number;
        Ok(Some(number))
    }

    /// Write the descriptors of new shaders.
    fn place_shaders(&mut self, mut key: Shaders<'a>) -> io::Result<u16> {
        let pass = self.pass;
        let frame = &pass.frame;
        let program = key.program;
        let colors = frame.colors(&key);
        let used = colors.iter().enumerate();
        let written = used.fold(0, |bits, (slot, color)| {
            bits | u8::from(color.is_some_and(|c| c.mask != 0)) << slot
        });
        blends::validate(program, &colors, written)?;
        for (slot, color) in colors.iter().enumerate() {
            if let Some(color) = color.filter(|c| c.needs_shader()) {
                let format = frame.format(slot);
                let (id, code) = blends::compile(slot, color, format, key.state, frame.mode)?;
                key.blends[slot] = Some(self.code(id, &code)?);
            }
        }
        key.code = self.code(program.id(), program.code())?;
        key.policy = frame.policy(pass.forward_pixels, &key);
        let targets = frame.targets(program);
        self.reserve(shaders::bytes(program, targets) + 64)?;
        let features = pass.device.info().tiler_features;
        let placed = key.write(&mut self.memory, frame, features)?;
        self.shaders.push((key, placed));
        u16::try_from(self.shaders.len() - 1).map_err(|_| invalid("too many shader states"))
    }
}

impl Pass<'_> {
    /// Write what belongs to the pass as a whole: the context of the tiler with
    /// its heap, and the memory of threads.
    fn finish(&self, (heap, heap_bytes): (u64, u32), scratch: Option<[u8; 32]>) -> io::Result<()> {
        let tiler = g31_bifrost::Tiler {
            extent: self.frame.size,
            samples: self.frame.mode.samples(),
            features: self.device.info().tiler_features,
            heap_gpu: heap,
            heap_bytes,
        };
        let tiler = tiler
            .encode(self.start.tiler.gpu)
            .map_err(io::Error::other)?;
        let mut storage = [0u8; encode::STORAGE_BYTES];
        match scratch {
            Some(words) => storage[..32].copy_from_slice(&words),
            None => storage[4] = 31,
        }
        // SAFETY: the supply has all memory, and no job has been submitted.
        unsafe {
            self.start.tiler.write(&tiler);
            self.start.storage.write(&storage);
        }
        Ok(())
    }

    /// The bytes of the heap that the tiler needs.
    fn heap_bytes<S>(&self, parts: &[Encoder<'_, '_, S>]) -> io::Result<u32> {
        // These are only addresses, but the GPU has to wait for each piece of
        // memory that it writes to in a new heap. Few sizes keep that rare.
        let all = parts.iter().map(|part| part.primitives).sum();
        let heap = packed::heap_bytes(self.frame.size, std::iter::once((true, all)))?;
        Ok(heap.next_power_of_two())
    }

    /// The memory that threads need, if some shader does.
    fn scratch<S>(&self, parts: &[Encoder<'_, '_, S>]) -> io::Result<Option<tls::Layout>> {
        let programs = parts.iter().flat_map(|part| &part.programs);
        let stack = programs.map(|f| f.program.fragment_config().tls_per_thread);
        stack
            .max()
            .filter(|&bytes| bytes != 0)
            .map(|bytes| tls::Layout::new(self.device.info(), bytes, 0, false))
            .transpose()
    }
}

/// Put the jobs of all parts of a pass in one chain.
fn join<S>(parts: &[Encoder<'_, '_, S>]) -> io::Result<memory::Jobs> {
    let mut all = memory::Jobs::default();
    let mut last = 0;
    for part in parts {
        // SAFETY: the parts have all memory, and no job has been submitted.
        unsafe {
            all.append(&part.jobs);
            if let Some(before) = part.first.as_ref().filter(|_| last != 0) {
                before.write(last);
            }
        }
        // It counts only the jobs of this part, which can be none.
        last = match part.chain.last() {
            0 => last,
            own => own,
        };
    }
    if all.first == 0 {
        return Err(invalid("a pass without any job"));
    }
    Ok(all)
}

#[cfg(not(test))]
const fn chunk() -> usize {
    CHUNK
}
#[cfg(test)]
fn chunk() -> usize {
    tests::SMALL_CHUNKS.get().unwrap_or(CHUNK)
}
/// Images that a fragment shader can read.
const MAX_TEXTURES: usize = g31_bifrost::texture::pair::MAX_MULTI_SAMPLERS;

/// Sorted by handle, each buffer once.
fn unique(mut buffers: Vec<Buffer>) -> Vec<Buffer> {
    buffers.sort_unstable_by_key(Buffer::handle);
    buffers.dedup_by_key(|b| b.handle());
    buffers
}

/// The draws of a pass in their order, which several threads can take at once.
pub trait Calls: Sync {
    /// The number of all draws.
    fn count(&self) -> usize;
    /// Those of a range.
    fn range(&self, range: Range<usize>) -> impl Iterator<Item = Call<'_>>;
}

impl Calls for [ListDraw<'_>] {
    fn count(&self) -> usize {
        self.len()
    }
    fn range(&self, range: Range<usize>) -> impl Iterator<Item = Call<'_>> {
        self[range].iter().map(Call::new)
    }
}

/// Draws that are worth another thread.
const SHARE: usize = 96;

/// Write all draws. None if they need another path. `first` has the memory for
/// the first ones.
fn encode<'p, 'a, S: Supply + Send, C: Calls + ?Sized>(
    pass: &'p Pass<'a>,
    first: (Memory<'a>, S),
    more: impl Fn() -> S + Sync,
    calls: &'a C,
) -> io::Result<Option<Vec<Encoder<'p, 'a, S>>>> {
    let count = calls.count();
    if count > MAX_DRAWS {
        return Ok(None);
    }
    let write = |(memory, supply): (_, S), range: Range<usize>| {
        let mut to = Encoder::new(pass, memory, supply, range.start);
        for call in calls.range(range) {
            if !to.draw(&call)? {
                return Ok(None);
            }
        }
        to.supply.end(to.memory.used());
        io::Result::Ok(Some(to))
    };
    let parts = match pass.device.1.helpers {
        true => crew::parts(count, SHARE),
        false => 1,
    };
    if parts == 1 {
        return Ok(write(first, 0..count)?.map(|all| vec![all]));
    }
    let first = Mutex::new(Some(first));
    let done: Vec<_> = (0..parts).map(|_| Mutex::new(None)).collect();
    crew::share(parts, &|part| {
        let own = match part {
            0 => first.lock().unwrap_or_else(PoisonError::into_inner).take(),
            _ => None,
        };
        let own = own.unwrap_or_else(|| (Memory::none(), more()));
        let range = count * part / parts..count * (part + 1) / parts;
        let written = write(own, range);
        *done[part].lock().unwrap_or_else(PoisonError::into_inner) = Some(written);
    });
    let result = |part: Mutex<Option<_>>| {
        let part = part.into_inner().unwrap_or_else(PoisonError::into_inner);
        part.unwrap_or(Ok(None))
    };
    done.into_iter().map(result).collect()
}

impl Device {
    /// Whether `submit_draws` can draw `draws` with this depth.
    pub fn accepts_draws(&self, draws: &[ListDraw<'_>]) -> bool {
        self.direct() && accepts(draws.iter().map(Call::new))
    }

    /// Draw `draws`, which `accepts_draws` has seen, into `target`.
    pub fn submit_draws(
        &self,
        target: &DrawTarget<'_>,
        draws: &[ListDraw<'_>],
        waits: PassWaits<'_>,
    ) -> io::Result<Fence> {
        let found = self.try_submit_draws(target, draws, waits)?;
        found.ok_or_else(|| invalid("draws for another encoder"))
    }

    /// The same for draws that nobody has looked at. None if they need another
    /// path.
    pub fn try_submit_draws<C: Calls + ?Sized>(
        &self,
        target: &DrawTarget<'_>,
        draws: &C,
        waits: PassWaits<'_>,
    ) -> io::Result<Option<Fence>> {
        if !self.direct() {
            return Ok(None);
        }
        let frame = Frame::one(self, target)?;
        let depth = target.depth.map(|z| z.buffer);
        let written: Vec<&Buffer> = [target.color.buffer].into_iter().chain(depth).collect();
        let checksums = frame.checksums(target.color);
        if draws.count() == 0 {
            let nothing = [ops::nothing()?];
            return self.submit_calls(frame, &nothing[..], &written, checksums, waits);
        }
        self.submit_calls(frame, draws, &written, checksums, waits)
    }

    fn submit_calls<C: Calls + ?Sized>(
        &self,
        frame: Frame,
        calls: &C,
        written: &[&Buffer],
        checksums: Option<Checksums>,
        waits: PassWaits<'_>,
    ) -> io::Result<Option<Fence>> {
        let mut supply = Shared::new(self);
        let (pass, memory) = Pass::new(self, frame, waits.queries, &mut supply)?;
        let first = (memory, supply);
        let Some(parts) = encode(&pass, first, || Shared::new(self), calls)? else {
            return Ok(None);
        };
        pass.submit(parts, written, checksums, waits).map(Some)
    }

    fn direct(&self) -> bool {
        !strict_audit() && self.1.trace.is_none()
    }
}

/// Handles of buffers, each once.
fn names<'b>(buffers: impl Iterator<Item = &'b Buffer>) -> Vec<u32> {
    let mut names: Vec<u32> = buffers.map(Buffer::handle).collect();
    names.sort_unstable();
    names.dedup();
    names
}

impl Pass<'_> {
    /// Hand the pass to the GPU. `written` has all images that it writes, that
    /// with the first color in front.
    fn submit(
        &self,
        mut parts: Vec<Encoder<'_, '_, Shared<'_>>>,
        written: &[&Buffer],
        checksums: Option<Checksums>,
        waits: PassWaits<'_>,
    ) -> io::Result<Fence> {
        let device = self.device;
        device.submit_chain()?;
        let jobs = join(&parts)?;
        let heap_bytes = self.heap_bytes(&parts)?;
        let heap = pool::heap(device, heap_bytes)?;
        let mut kept = vec![heap.clone()];
        let scratch = match self.scratch(&parts)? {
            Some(layout) => {
                let bytes = layout.tls_bytes();
                let pool = device.1.pool.as_ref();
                let (buffer, at) = match pool.and_then(|p| p.acquire_tls_slot(device, bytes)) {
                    Some(found) => found,
                    None => (device.allocate(bytes, MemoryKind::Data)?, 0),
                };
                let words = layout.encode_direct(buffer.mapping(), Some((buffer.mapping(), at)))?;
                kept.push(buffer);
                Some(words.1)
            }
            None => None,
        };
        self.finish((heap.gpu_va(), heap_bytes), scratch)?;
        let addresses = Addresses {
            geometry: self.start.tiler.gpu,
            fragment: self.start.frame.gpu,
            code: 0,
            heap: heap.gpu_va(),
            target: written[0].gpu_va(),
        };
        let mut frame = [0u8; frame::MAX_BYTES];
        let frame = &mut frame[..self.frame.bytes()];
        self.frame.encode(addresses, frame)?;

        let claims = self.queries.begin()?;
        // The kernel puts jobs that name the same buffer in order. What only
        // passes of this driver have is not among these.
        let mut vertex: Vec<Buffer> = Vec::new();
        let mut pieces = Vec::new();
        for part in &mut parts {
            vertex.append(&mut part.vertices);
            kept.append(&mut part.supply.kept);
            pieces.append(&mut part.supply.pieces);
        }
        let tables = parts.iter().map(|part| &part.textures);
        let (mut fragment, planes) = textures::buffers_of(tables, written)?;
        let programs = parts.iter().flat_map(|part| &part.programs);
        let samples = programs.clone().any(|f| f.program.samples_in_vertices());
        if samples {
            vertex.extend(fragment.iter().cloned());
        }
        for read in waits.buffers {
            if read.vertex {
                vertex.push(read.buffer.clone());
            }
            if read.fragment {
                fragment.push(read.buffer.clone());
            }
        }
        fragment.extend(written.iter().map(|&b| b.clone()));
        fragment.extend(self.queries.buffers().cloned());

        let deferred = match waits.deferred {
            Some(resolve) => resolve()?,
            None => Vec::new(),
        };
        // Look at the checksums only now. After the deferred waits, the passes
        // before this one have recorded what they wrote.
        if let Some(checksums) = &checksums {
            fragment.push(checksums.bind(device, frame)?);
        } else {
            drop_checksums(written.iter().copied());
        }
        // SAFETY: as in `finish`.
        unsafe { self.start.frame.write(frame) };
        crate::memory::memory_barrier();
        let handles = [names(vertex.iter()), names(fragment.iter())];
        kept.extend_from_slice(&pieces);
        let mut buffers = vertex;
        buffers.append(&mut fragment);
        buffers.append(&mut kept);
        let buffers = unique(buffers);
        let guard = waits.reads;
        let guard = guard.map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
        let extra = guard.as_deref().map_or(&[][..], Vec::as_slice);
        let leases = device.sample_reads(&planes, waits.writes, extra)?;
        let mut inputs = waits.inputs.to_vec();
        // Samples are counted by the fragment job alone.
        let mut before: Vec<&Fence> = Vec::new();
        claims.dependencies(waits.fragment, &mut before)?;
        before.extend(&deferred);
        if samples {
            // What draws an image comes before the first shader that reads it.
            inputs.extend(&before);
        }
        let finish = device.submit_graphics_pair_waits_opt(
            jobs.first,
            &handles[0],
            self.start.frame.gpu,
            &handles[1],
            buffers,
            leases,
            &inputs,
            &before,
            checksums.is_some(),
        )?;
        drop(guard);
        claims.publish(&finish);
        if let Some(checksums) = &checksums {
            checksums.submitted(&finish);
            crate::submit::run_submitted_hook(&finish);
        }
        pool::retire_heap(device, heap, &finish);
        device.retire_pieces(pieces, &finish);
        Ok(finish)
    }
}
