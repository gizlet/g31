//! The encoder for whole passes.
//!
//! It takes one draw after the other and writes each of them once, straight
//! into the memory that the GPU reads. What several draws have in common is
//! there once as well: the states of the shaders, the windows and the tables of
//! textures. No other form of a draw exists in between, and nobody has to know
//! how many there are, so that a pass of many small draws needs little CPU
//! time.
//!
//! `Encoder::draw` writes a draw, `Encoder::submit` all that belongs to the
//! pass as a whole. That also hands it to the GPU.
use super::*;
use crate::ClearColor;
use crate::triangle::raster::{self, SampledImage, pair};
use crate::{ColorAttachment, MrtColor, Primitive};
use fast_pass::BlendEntry;
use frame::Frame;
use g31_bifrost::draw;
use g31_bifrost::raster::{ColorState, Window};
use g31_bifrost::triangle::list::{GeneralMeshLayout, MAX_ATTRIBUTES, MAX_INPUT_BUFFERS_BYTES};
use memory::{Memory, Pooled, Supply};
use packed::{DrawPlace, Inputs, ListDraw};
use shaders::Shaders;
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
pub use ops::{DrawTargets, PassOp};

pub(super) const MAX_DRAWS: usize = 4096;
/// What the vertex shaders of a pass store goes into pieces of memory of this
/// size, unless all of it fits into one together with the descriptors. For new
/// memory the kernel takes more than 2 ms per MiB. A pass that needs a little
/// more than the ones before it should not need all of it anew.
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
struct Route<'a> {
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
struct Call<'a> {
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

    fn to(self, blend: &'a [crate::BlendMode; 8], masks: [u8; 8]) -> Self {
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

/// A pass that is being written.
struct Encoder<'a, S> {
    frame: Frame,
    queries: crate::triangle::occlusion::Batch<'a>,
    forward_pixels: bool,
    device: &'a Device,
    /// What is free of the last block.
    memory: Memory<'a>,
    supply: S,
    /// Bytes of the last block, and of the last piece for outputs with what is
    /// in use of it.
    block: usize,
    piece: (u64, usize, usize),
    /// Outputs go to memory of their own.
    apart: bool,
    start: encode::Start,
    programs: Vec<Facts<'a>>,
    shaders: Vec<(Shaders<'a>, shaders::Placed)>,
    /// The numbers of shaders by the hash of their program and state.
    recent: [u16; 32],
    textures: textures::Tables<'a>,
    blends: Vec<BlendEntry>,
    /// Other buffers with vertices and indices.
    vertices: Vec<Buffer>,
    /// The tables of the last buffers with vertices that the GPU reads in place.
    streams: Vec<vertices::Placed<'a>>,
    last: Option<encode::Last<'a>>,
    chain: draw::Chain,
    jobs: memory::Jobs,
    draws: usize,
    primitives: usize,
}

/// Identities of all that goes into the buffer with the code, and where it is.
struct Code {
    ids: Vec<u64>,
    places: Vec<u64>,
    bytes: usize,
}

impl<'a, S: Supply> Encoder<'a, S> {
    /// `expected` are bytes for descriptors and for outputs. There will be more
    /// if that was not enough.
    pub fn new(
        device: &'a Device,
        frame: Frame,
        queries: &[&'a crate::Occlusion],
        expected: [usize; 2],
        mut supply: S,
    ) -> io::Result<Self> {
        let all = expected[0].saturating_add(expected[1]);
        let apart = all > piece();
        let block = (encode::FIXED + if apart { expected[0] } else { all }).next_multiple_of(4096);
        let (bytes, gpu) = supply.block(block)?;
        let block = bytes.len();
        // SAFETY: the supply keeps the memory, nobody else writes there, and
        // the encoder has both.
        let mut memory = unsafe { Memory::block(bytes, gpu) };
        let start = encode::Start::take(&mut memory, frame.bytes());
        Ok(Self {
            queries: crate::triangle::occlusion::Batch::of(device, queries)?,
            // A draw must not hide what another one counts.
            forward_pixels: device.1.forward_pixels && queries.is_empty(),
            frame,
            device,
            memory,
            supply,
            block,
            piece: (0, 0, 0),
            apart,
            start,
            programs: Vec::with_capacity(4),
            shaders: Vec::with_capacity(4),
            recent: [0; 32],
            textures: textures::Tables::default(),
            blends: Vec::new(),
            vertices: Vec::new(),
            streams: Vec::new(),
            last: None,
            chain: draw::Chain::default(),
            jobs: memory::Jobs::default(),
            draws: 0,
            primitives: 0,
        })
    }

    /// Have room for so many bytes of descriptors in one block.
    fn reserve(&mut self, bytes: usize) -> io::Result<()> {
        if self.memory.room() >= bytes {
            return Ok(());
        }
        let next = (2 * self.block).min(piece()).max(bytes);
        let (bytes, gpu) = self.supply.block(next)?;
        self.block = bytes.len();
        // SAFETY: as in `new`.
        self.memory = unsafe { Memory::block(bytes, gpu) };
        Ok(())
    }

    /// The address of memory for what the vertex shader of a draw stores, whose
    /// jobs have their room already.
    fn outputs(&mut self, bytes: usize) -> io::Result<u64> {
        if !self.apart
            && let Some(gpu) = self.memory.outputs(bytes, encode::DRAW_BYTES)
        {
            return Ok(gpu);
        }
        let (gpu, size, used) = self.piece;
        if used + bytes <= size {
            self.piece.2 += bytes;
            return Ok(gpu + used as u64);
        }
        let size = bytes.max(piece());
        let gpu = self.supply.outputs(size)?;
        self.piece = (gpu, size, bytes);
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
        self.frame.check(program, state, call.route.is_some())?;
        if state.counter != 0
            && (!self.queries.counts_at(state.counter) || program.restores_depth())
        {
            return Err(invalid("a draw for an unknown query"));
        }
        let has_depth = self.frame.depth.is_some();
        state
            .validate_raster(self.frame.size, has_depth)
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

    /// Give new shaders their place. What is there follows at the end, once it
    /// is known where the code is.
    fn place_shaders(&mut self, mut key: Shaders<'a>) -> io::Result<u16> {
        let colors = self.frame.colors(&key);
        let used = colors.iter().enumerate();
        let written = used.fold(0, |bits, (slot, color)| {
            bits | u8::from(color.is_some_and(|c| c.mask != 0)) << slot
        });
        blends::validate(key.program, &colors, written)?;
        for (slot, color) in colors.iter().enumerate() {
            if let Some(color) = color.filter(|c| c.needs_shader()) {
                let format = self.frame.format(slot);
                let entry = blends::compile(slot, color, format, key.state, self.frame.mode)?;
                key.blends[slot] = Some(entry.0);
                if !self.blends.iter().any(|b| b.0 == entry.0) {
                    self.blends.push(entry);
                }
            }
        }
        key.policy = self.frame.policy(self.forward_pixels, &key);
        let targets = self.frame.targets(key.program);
        self.reserve(shaders::bytes(key.program, targets) + 64)?;
        let placed = shaders::Placed::take(&mut self.memory, key.program, targets);
        self.shaders.push((key, placed));
        u16::try_from(self.shaders.len() - 1).map_err(|_| invalid("too many shader states"))
    }

    /// Decide where all code is. Passes find the code of others by the sorted
    /// identities.
    fn code(&mut self) -> io::Result<Code> {
        let mut parts: Vec<(u64, usize)> = Vec::with_capacity(self.programs.len());
        let programs = self.shaders.iter().map(|(s, _)| s.program);
        parts.extend(programs.map(|p| (p.id(), p.code().len())));
        parts.sort_unstable();
        parts.dedup();
        self.blends.sort_unstable_by_key(|b| b.0);
        parts.extend(self.blends.iter().map(|b| (b.0, b.1.len())));
        let mut code = Code {
            ids: Vec::with_capacity(parts.len()),
            places: Vec::with_capacity(parts.len()),
            bytes: 0,
        };
        for (id, bytes) in parts {
            if !code.bytes.is_multiple_of(16) {
                return Err(invalid("shader code without alignment"));
            }
            code.ids.push(id);
            code.places.push(code.bytes as u64);
            code.bytes += bytes;
        }
        if code.bytes > blends::LIMIT {
            return Err(invalid("too much shader code in one pass"));
        }
        for (s, _) in &mut self.shaders {
            s.code = code.place(s.program.id());
            s.blends = s.blends.map(|id| id.map(|id| code.place(id)));
        }
        Ok(code)
    }

    /// Calls `put` with all code in its order.
    fn each_code(
        &self,
        code: &Code,
        mut put: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        for &id in &code.ids {
            let program = self.shaders.iter().map(|(s, _)| s.program);
            let blend = || self.blends.iter().find(|b| b.0 == id).map(|b| &b.1[..]);
            match program.into_iter().find(|p| p.id() == id) {
                Some(program) => put(program.code())?,
                None => put(blend().ok_or_else(|| invalid("code of no shader"))?)?,
            }
        }
        Ok(())
    }

    /// The bytes of the heap that the tiler needs.
    fn heap_bytes(&self) -> io::Result<u32> {
        // These are only addresses, but the GPU has to wait for each piece of
        // memory that it writes to in a new heap. Few sizes keep that rare.
        let one = std::iter::once((true, self.primitives));
        let heap = packed::heap_bytes(self.frame.size, one)?;
        Ok(heap.next_power_of_two())
    }

    /// The memory that threads need, if some shader does.
    fn scratch(&self) -> io::Result<Option<tls::Layout>> {
        let programs = self.shaders.iter().map(|(s, _)| s.program);
        let stack = programs.map(|p| p.fragment_config().tls_per_thread).max();
        stack
            .filter(|&bytes| bytes != 0)
            .map(|bytes| tls::Layout::new(self.device.info(), bytes, 0, false))
            .transpose()
    }

    /// Write what the whole pass has in common: the context of the tiler with
    /// its heap, the memory of threads and the states of all shaders.
    fn finish(
        &mut self,
        code: u64,
        (heap, heap_bytes): (u64, u32),
        scratch: Option<[u8; 32]>,
    ) -> io::Result<()> {
        let features = self.device.info().tiler_features;
        let tiler = g31_bifrost::Tiler {
            extent: self.frame.size,
            samples: self.frame.mode.samples(),
            features,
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
        let pass = shaders::Whole {
            frame: &self.frame,
            features,
            heap_bytes,
            code,
        };
        // SAFETY: the supply has all memory, and no job has been submitted.
        unsafe {
            self.start.tiler.write(&tiler);
            self.start.storage.write(&storage);
            for (shaders, place) in &self.shaders {
                shaders.write(place, &pass)?;
            }
        }
        Ok(())
    }
}

impl Code {
    fn place(&self, id: u64) -> u64 {
        let found = self.ids.iter().position(|&old| old == id);
        found.map_or(0, |i| self.places[i])
    }
}

#[cfg(not(test))]
const fn piece() -> usize {
    PIECE
}
#[cfg(test)]
fn piece() -> usize {
    tests::SMALL_PIECES.get().unwrap_or(PIECE)
}

/// Images that a fragment shader can read.
const MAX_TEXTURES: usize = g31_bifrost::texture::pair::MAX_MULTI_SAMPLERS;

/// Sorted by handle, each buffer once.
fn unique(mut buffers: Vec<Buffer>) -> Vec<Buffer> {
    buffers.sort_unstable_by_key(Buffer::handle);
    buffers.dedup_by_key(|b| b.handle());
    buffers
}

/// How much memory draws need, for descriptors and for what the vertex shaders
/// store.
fn expected<'a>(draws: impl Iterator<Item = Call<'a>>) -> [usize; 2] {
    let mut program: Option<(&Program, [usize; 2])> = None;
    let mut all = [4096, 0];
    for draw in draws {
        let known = program.filter(|(p, _)| std::ptr::eq(*p, draw.program));
        let (_, [room, stride]) = *program.insert(known.unwrap_or_else(|| {
            let p = draw.program;
            let room = Facts::of(p).map_or(0, |facts| facts.room);
            (p, [room, encode::VECTOR + p.varying_bytes() + 2])
        }));
        all[0] += encode::DRAW_BYTES + room + draw.vertices.inline_bytes();
        // Each of up to three streams starts on a line of the cache.
        all[1] += draw.vertices.count() * stride + 3 * 64;
    }
    all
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
    pub fn try_submit_draws(
        &self,
        target: &DrawTarget<'_>,
        draws: &[ListDraw<'_>],
        waits: PassWaits<'_>,
    ) -> io::Result<Option<Fence>> {
        let nothing;
        let draws = if draws.is_empty() {
            nothing = [ops::nothing()?];
            &nothing
        } else {
            draws
        };
        self.submit_calls(target, draws.iter().map(Call::new), waits)
    }

    fn submit_calls<'a>(
        &'a self,
        target: &DrawTarget<'_>,
        draws: impl Iterator<Item = Call<'a>> + Clone,
        waits: PassWaits<'a>,
    ) -> io::Result<Option<Fence>> {
        if !self.direct() {
            return Ok(None);
        }
        let frame = Frame::one(self, target)?;
        let room = expected(draws.clone());
        let mut pass = Encoder::new(self, frame, waits.queries, room, Pooled::new(self))?;
        for draw in draws {
            if !pass.draw(&draw)? {
                return Ok(None);
            }
        }
        let depth = target.depth.map(|z| z.buffer);
        let written: Vec<&Buffer> = [target.color.buffer].into_iter().chain(depth).collect();
        let checksums = pass.frame.checksums(target.color);
        pass.submit(&written, checksums, waits).map(Some)
    }

    fn direct(&self) -> bool {
        !strict_audit() && self.1.trace.is_none()
    }
}

impl Encoder<'_, Pooled<'_>> {
    /// Hand the pass to the GPU. `written` has all images that it writes, that
    /// with the first color in front.
    fn submit(
        mut self,
        written: &[&Buffer],
        checksums: Option<Checksums>,
        waits: PassWaits<'_>,
    ) -> io::Result<Fence> {
        let device = self.device;
        device.submit_chain()?;
        let heap_bytes = self.heap_bytes()?;
        let mut ring = None;
        let scratch = match self.scratch()? {
            Some(layout) => {
                let bytes = layout.tls_bytes();
                let pool = device.1.pool.as_ref();
                let (buffer, at) = match pool.and_then(|p| p.acquire_tls_slot(device, bytes)) {
                    Some(found) => found,
                    None => (device.allocate(bytes, MemoryKind::Data)?, 0),
                };
                let words = layout.encode_direct(buffer.mapping(), Some((buffer.mapping(), at)))?;
                ring = Some(buffer);
                Some(words.1)
            }
            None => None,
        };
        let code = self.code()?;
        let rest = pool::acquire_rest(device, heap_bytes, code.bytes, &code.ids)?;
        if !rest.code_hit {
            let mut at = 0;
            self.each_code(&code, |bytes| {
                rest.code.write(at, bytes)?;
                at += bytes.len() as u64;
                Ok(())
            })?;
            rest.code.seal();
        }
        self.finish(
            rest.code.gpu_va(),
            (rest.heap.gpu_va(), heap_bytes),
            scratch,
        )?;
        let addresses = Addresses {
            geometry: self.start.tiler.gpu,
            fragment: self.start.frame.gpu,
            code: rest.code.gpu_va(),
            heap: rest.heap.gpu_va(),
            target: written[0].gpu_va(),
        };
        let mut frame = [0u8; frame::MAX_BYTES];
        let frame = &mut frame[..self.frame.bytes()];
        self.frame.encode(addresses, frame)?;

        let claims = self.queries.begin()?;
        let Pooled { blocks, pieces, .. } = &self.supply;
        let others = unique(std::mem::take(&mut self.vertices));
        // The first one is what puts both jobs of the pass in order.
        let count = 2 + blocks.len() + pieces.len() + others.len();
        let mut vertex: Vec<u32> = Vec::with_capacity(count);
        let own = blocks.iter().chain([&rest.code, &rest.heap]).chain(pieces);
        vertex.extend(own.map(Buffer::handle));
        for handle in others.iter().map(Buffer::handle) {
            if !vertex.contains(&handle) {
                vertex.push(handle);
            }
        }
        let (mut buffers, planes) = self.textures.buffers(written)?;
        buffers.reserve(count + 4);
        let samples = self
            .programs
            .iter()
            .any(|f| f.program.samples_in_vertices());
        if samples {
            let images = unique(buffers.clone());
            let new = images.iter().map(Buffer::handle);
            let new: Vec<u32> = new.filter(|handle| !vertex.contains(handle)).collect();
            vertex.extend(new);
        }
        // The kernel puts jobs that name the same buffer in order.
        let mut others = others;
        for read in waits.buffers {
            let handle = read.buffer.handle();
            if read.vertex && !vertex.contains(&handle) {
                vertex.push(handle);
            }
            let list = if read.fragment {
                &mut buffers
            } else {
                &mut others
            };
            list.push(read.buffer.clone());
        }
        let own = blocks.iter().chain([&rest.code, &rest.heap]).chain(pieces);
        buffers.extend(own.cloned());
        buffers.extend(ring);
        buffers.extend(written.iter().map(|&b| b.clone()));
        buffers.extend(self.queries.buffers().cloned());
        let mut buffers = unique(buffers);

        let deferred = match waits.deferred {
            Some(resolve) => resolve()?,
            None => Vec::new(),
        };
        // Look at the checksums only now. After the deferred waits, the passes
        // before this one have recorded what they wrote.
        if let Some(checksums) = &checksums {
            buffers.push(checksums.bind(device, frame)?);
            buffers = unique(buffers);
        } else {
            drop_checksums(written.iter().copied());
        }
        // SAFETY: as in `finish`.
        unsafe { self.start.frame.write(frame) };
        crate::memory::memory_barrier();
        // The fragment job reads no vertices, but they have to stay alive.
        let handles: Vec<u32> = buffers.iter().map(Buffer::handle).collect();
        buffers.extend(others);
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
            self.jobs.first,
            &vertex,
            self.start.frame.gpu,
            &handles,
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
        let Pooled { blocks, pieces, .. } = self.supply;
        rest.publish(&code.ids, blocks, &finish);
        device.retire_pieces(pieces, &finish);
        Ok(finish)
    }
}
