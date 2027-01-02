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
use crate::crew;
use crate::triangle::raster::{self, SampledImage, pair};
use crate::{ColorAttachment, MrtColor, Primitive};
use frame::Frame;
use g31_bifrost::draw;
use g31_bifrost::raster::{ColorState, Window};
use g31_bifrost::triangle::list::{GeneralMeshLayout, MAX_ATTRIBUTES, MAX_INPUT_BUFFERS_BYTES};
use memory::{Shared, Supply};
use packed::{DrawPlace, Inputs, ListDraw};
use shaders::Shaders;
use std::ops::Range;
use std::sync::{Mutex, PoisonError};
use vertices::Vertices;

mod bands;
mod capture;
mod dispatch;
mod encode;
mod frame;
mod memory;
mod ops;
mod shaders;
pub(super) use memory::Memory;
pub(super) use shaders::{Descriptors, Key, Mix, Placed};
mod submit;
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
#[cfg(test)]
use submit::join;

pub(super) const MAX_DRAWS: usize = 4096;
/// Outputs of a draw with more bytes than that are not between its descriptors.
const FEW: usize = 16 << 10;
/// Bytes of memory that an encoder takes at once.
const CHUNK: usize = 32 << 10;
/// What the vertex shader of a draw stores has a buffer of its own if it is as
/// large as this.
pub(super) const PIECE: usize = 2 << 20;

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
    /// What the fragment shader costs if it is a long one, see `bands`.
    long: u32,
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
            long: bands::cost(program),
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
    frame: Frame<'a>,
    queries: crate::triangle::occlusion::Batch<'a>,
    forward_pixels: bool,
    start: encode::Start,
    /// The number before those of its jobs, if the pass can wait for others.
    waits: Option<u16>,
    /// What the only target has, and a program that brings it into the tiles.
    preload: Option<(&'a Program, &'a SampledImage)>,
}

impl<'a> Pass<'a> {
    /// `memory` has `encode::FIXED` bytes at least. The first draws can have the rest.
    fn new(
        device: &'a Device,
        frame: Frame<'a>,
        queries: crate::triangle::occlusion::Batch<'a>,
        memory: &mut Memory<'_>,
    ) -> Self {
        Self {
            // A draw must not hide what another one counts.
            forward_pixels: device.1.forward_pixels && queries.is_empty(),
            queries,
            start: encode::Start::take(memory, frame.bytes()),
            frame,
            device,
            waits: None,
            preload: None,
        }
    }
}

/// Memory with so many bytes at least, for one encoder.
fn block<'m>(supply: &mut impl Supply, bytes: usize) -> io::Result<Memory<'m>> {
    let (bytes, gpu) = supply.block(bytes.max(chunk()))?;
    // SAFETY: the supply keeps the memory, which nobody else has, and goes
    // wherever the encoder does.
    Ok(unsafe { Memory::block(bytes, gpu) })
}

/// Shaders that draws of a pass have.
struct Known<'a> {
    shaders: Shaders<'a>,
    key: Key,
    placed: Placed,
}

/// Draws of a pass that follow each other, while a thread writes them. It is large, so that it
/// should stay where it is.
struct Encoder<'p, 'a, S> {
    pass: &'p Pass<'a>,
    /// What is free of the last block.
    memory: Memory<'a>,
    supply: S,
    /// Other memory for outputs, its size and what is in use.
    piece: (u64, usize, usize),
    programs: Vec<Facts<'a>>,
    shaders: Vec<Known<'a>>,
    /// The numbers of shaders by the hash of their program and state.
    recent: [u16; 32],
    textures: textures::Tables<'a>,
    /// Other buffers with vertices and indices.
    vertices: Vec<Buffer>,
    /// The tables of the last buffers with vertices that the GPU reads in place.
    streams: Vec<vertices::Placed<'a>>,
    last: Option<encode::Last<'a>>,
    chain: draw::Chain,
    jobs: memory::Jobs,
    /// Where the first draw says which one is before it.
    first: Option<encode::Before>,
    primitives: usize,
    /// What the draws need of a heap that the pass shares with others, and how many tuples
    /// their fragment shaders run. Only if it can wait for them.
    load: packed::HeapLoad,
    work: u64,
    /// What draws with long fragment shaders do.
    long: bands::Rows,
    /// The address of what the hardware draws in front of each tile.
    preload: Option<u64>,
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
            programs: Vec::new(),
            shaders: Vec::new(),
            recent: [0; 32],
            textures: textures::Tables::default(),
            vertices: Vec::new(),
            streams: Vec::new(),
            last: None,
            chain: draw::Chain::after(
                u32::from(pass.waits.unwrap_or_default()) + (encode::JOBS * before) as u32,
            ),
            jobs: memory::Jobs::default(),
            first: None,
            primitives: 0,
            load: packed::HeapLoad::new(pass.frame.size),
            work: 0,
            long: bands::Rows::default(),
            preload: None,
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
        if !code.len().is_multiple_of(16) || code.len() > blends::LIMIT {
            return Err(invalid("shader code without alignment"));
        }
        self.supply.code(id, code)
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
        let shaders = Shaders {
            program,
            state,
            route: call.route,
            indexed,
            attributes,
            textures,
        };
        let number = self.recent[recent];
        let known = self.shaders.get(usize::from(number));
        if known.is_some_and(|known| known.shaders.is(&shaders)) {
            return Ok(Some(number));
        }
        if !fits_state(program, state) {
            return Ok(None);
        }
        let Pass { frame, queries, .. } = self.pass;
        frame.check(program, state)?;
        if state.counter != 0 && (!queries.counts_at(state.counter) || program.restores_depth()) {
            return Err(invalid("a draw for an unknown query"));
        }
        state
            .validate_raster(frame.size, frame.depth.is_some())
            .map_err(io::Error::other)?;
        let key = shaders.key(frame, self.pass.forward_pixels);
        let last = self.shaders.iter().enumerate().rev().take(32);
        let number = match last.into_iter().find(|(_, old)| old.key == key) {
            Some((number, _)) => number,
            None => {
                let placed = match self.supply.shaders(&key) {
                    Some(placed) => placed,
                    None => self.describe(&shaders, &key)?,
                };
                self.shaders.push(Known {
                    shaders,
                    key,
                    placed,
                });
                self.shaders.len() - 1
            }
        };
        let number = u16::try_from(number).map_err(|_| invalid("too many shader states"))?;
        self.recent[recent] = number;
        Ok(Some(number))
    }

    /// Write the descriptors of shaders that no pass has had yet.
    fn describe(&mut self, shaders: &Shaders<'a>, key: &Key) -> io::Result<Placed> {
        let pass = self.pass;
        let frame = &pass.frame;
        let program = shaders.program;
        let colors = frame.colors(shaders);
        let used = colors.iter().enumerate();
        let written = used.fold(0, |bits, (slot, color)| {
            bits | u8::from(color.is_some_and(|c| c.mask != 0)) << slot
        });
        blends::validate(program, &colors, written)?;
        let mut code = vec![program.id()];
        let mut blends = [None; 8];
        for (slot, color) in colors.iter().enumerate() {
            if let Some(color) = color.filter(|c| c.needs_shader()) {
                let format = frame.format(slot);
                let (id, own) = blends::compile(slot, color, format, shaders.state, frame.mode)?;
                blends[slot] = Some(self.code(id, &own)?);
                code.push(id);
            }
        }
        // The state does not decide on the colors of a draw that says so for each target.
        let [color, ..] = colors;
        let state = RasterState {
            blend: color.map_or_else(Default::default, |c| c.blend),
            color_mask: color.map_or(0, |c| c.mask),
            ..*shaders.state
        };
        let linked = shaders::Linked {
            code: self.code(program.id(), program.code())?,
            blends,
            policy: frame.policy(pass.forward_pixels, program, &state),
        };
        let features = pass.device.info().tiler_features;
        let new = shaders.encode(frame, &state, &colors, &linked, features)?;
        self.supply.add_shaders(key, &new, &code)
    }

    /// Write the draws of a range.
    fn write<C: Calls + ?Sized>(
        &mut self,
        calls: &'a C,
        range: Range<usize>,
    ) -> io::Result<Tried<()>> {
        if let Some((program, image)) = self.pass.preload.filter(|_| range.start == 0) {
            self.load_picture(program, image)?;
        }
        for call in calls.range(range) {
            if !self.draw(&call)? {
                return Ok(Tried::Refused);
            }
            if self.primitives > packed::MAX_MESH_PASS_TRIANGLES {
                return Ok(Tried::TooLarge);
            }
        }
        self.supply.end(self.memory.used());
        Ok(Tried::Done(()))
    }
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

/// What becomes of some draws that shall be one pass.
enum Tried<T> {
    Done(T),
    /// The encoder has no form for one of them.
    Refused,
    /// They have too many triangles, or are too many themselves.
    TooLarge,
}

/// Write all draws with so many threads. `first` has the memory for the first ones.
fn encode<'p, 'a, S: Supply + Send, C: Calls + ?Sized>(
    pass: &'p Pass<'a>,
    first: (Memory<'a>, S),
    more: impl Fn() -> S + Sync,
    calls: &'a C,
    parts: usize,
) -> io::Result<Tried<Vec<Encoder<'p, 'a, S>>>> {
    let count = calls.count();
    let write = |(memory, supply): (_, S), range: Range<usize>| {
        let mut to = Encoder::new(pass, memory, supply, range.start);
        io::Result::Ok(match to.write(calls, range)? {
            Tried::Done(()) => Tried::Done(to),
            Tried::Refused => Tried::Refused,
            Tried::TooLarge => Tried::TooLarge,
        })
    };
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
    let mut all = Vec::with_capacity(parts);
    let mut primitives = 0;
    for part in done {
        let part = part.into_inner().unwrap_or_else(PoisonError::into_inner);
        match part.unwrap_or(Ok(Tried::Refused))? {
            Tried::Done(part) => {
                primitives += part.primitives;
                all.push(part);
            }
            Tried::Refused => return Ok(Tried::Refused),
            Tried::TooLarge => return Ok(Tried::TooLarge),
        }
    }
    Ok(match primitives > packed::MAX_MESH_PASS_TRIANGLES {
        true => Tried::TooLarge,
        false => Tried::Done(all),
    })
}

impl Device {
    /// Whether OpenGL uses this encoder in the process.
    fn direct(&self) -> bool {
        !strict_audit() && self.1.trace.is_none()
    }

    /// Whether OpenGL uses this encoder in the process, and it has a form for these draws.
    pub fn accepts_list(&self, draws: &[ListDraw<'_>]) -> bool {
        self.direct() && accepts(draws.iter().map(Call::new))
    }

    /// Whether the encoder has a form for a draw.
    pub fn accepts(&self, call: Call<'_>) -> bool {
        accepts(std::iter::once(call))
    }
}
