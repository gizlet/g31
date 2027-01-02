//! The encoder for whole passes.
//!
//! It writes every draw once, straight into the memory that the GPU reads.
//! What several draws have in common is there once as well: the states of the
//! shaders, the windows and the tables of textures. No other form of a draw
//! exists in between, so that a pass of many small draws needs little CPU time.
//!
//! `DirectPass::new` checks the draws and finds out how much memory they take,
//! `DirectPass::encode` fills that memory, and `Device::submit_direct` hands
//! it to the GPU.
use super::*;
use crate::ClearColor;
use crate::triangle::raster::{self, SampledImage, pair};
use crate::{ColorAttachment, MrtColor, Primitive};
use fast_pass::BlendEntry;
use frame::Frame;
use g31_bifrost::raster::{ColorState, Window};
use g31_bifrost::triangle::list::{GeneralMeshLayout, MAX_ATTRIBUTES, MAX_INPUT_BUFFERS_BYTES};
use packed::{DrawPlace, ListDraw};
use shaders::Shaders;
use vertices::{Stream, Vertices};

mod capture;
mod dispatch;
mod encode;
mod frame;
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
/// References to images that a pass remembers.
const SEEN: usize = 64;
/// States that a draw is compared with first.
const FEW: usize = 8;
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

struct Item<'a> {
    program: &'a Program,
    uniforms: &'a [f32],
    state: &'a RasterState,
    place: Option<&'a DrawPlace>,
    image: Option<&'a SampledImage>,
    route: Option<Route<'a>>,
    shape: Shape,
    stream: u32,
    /// The piece of memory and the place in it for all that the vertex shader
    /// stores.
    outputs: (u32, usize),
    shaders: u16,
    textures: Option<u16>,
    indexed: bool,
    /// The shaders get the constants of the draw before.
    repeats: bool,
}

impl Item<'_> {
    /// Whether another draw has the same shaders and state.
    fn like(
        &self,
        common: &Common<'_>,
        route: &Option<Route<'_>>,
        indexed: bool,
        inputs: u8,
    ) -> bool {
        std::ptr::eq(self.program, common.program)
            && std::ptr::eq(self.state, common.state)
            && self.indexed == indexed
            && self.shape.inputs == inputs
            && same_route(&self.route, route)
    }
}

fn same_route(a: &Option<Route<'_>>, b: &Option<Route<'_>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => a.masks == b.masks && std::ptr::eq(a.blend, b.blend),
        _ => false,
    }
}

/// Whether two draws have the same constants. Only a few take less time to
/// compare than to write.
fn same_constants(a: &[f32], b: &[f32]) -> bool {
    const FEW: usize = 32;
    a.len() == b.len()
        && (std::ptr::eq(a, b)
            || a.len() <= FEW && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()))
}

/// A pass whose draws have all been checked.
pub(super) struct DirectPass<'a> {
    frame: Frame,
    queries: crate::triangle::occlusion::Batch<'a>,
    /// Numbers of items by the hash of what they have in common with others.
    recent: [u16; 32],
    /// Addresses of images by their hash, with the numbers of their tables.
    seen: [(usize, u16); SEEN],
    forward_pixels: bool,
    features: u64,
    items: Vec<Item<'a>>,
    streams: Vec<Stream<'a>>,
    shaders: Vec<Shaders<'a>>,
    textures: Vec<&'a SampledImage>,
    programs: Vec<&'a Program>,
    blends: Vec<BlendEntry>,
    /// Identities of all that goes into the buffer with the code.
    code_ids: Vec<u64>,
    code_bytes: usize,
    bytes: usize,
    /// The bytes in use of each piece of memory for outputs. None if they are
    /// among the others.
    pieces: Vec<usize>,
    heap_bytes: u32,
    scratch: Option<tls::Layout>,
}

/// Bytes that all vertices of a draw store: positions, varyings and sizes.
fn outputs(shape: &Shape, shaders: &Shaders<'_>) -> [usize; 3] {
    let vertices = shape.stored as usize;
    shaders
        .strides
        .map(|stride| (vertices * usize::from(stride)).next_multiple_of(64))
}

/// Programs whose shaders find all that they read where this encoder puts it.
pub(super) fn supports(p: &Program) -> bool {
    packed::Inputs::of(p).is_some()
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

/// Whether this encoder can draw all of them. Else they need another path,
/// such as the one that `PreparedLists` starts.
fn accepts<'a, 'd: 'a>(draws: impl Iterator<Item = &'a ListDraw<'d>>) -> bool {
    let mut seen: Option<Seen<'a>> = None;
    let mut count = 0;
    let mut primitives = 0;
    for draw in draws {
        let (program, uniforms, texture, state) = parts(draw);
        if uniforms.len() != program.uniform_words() {
            return false;
        }
        // Most draws have the shaders and the state of the one before.
        let seen = match &mut seen {
            Some(seen) if std::ptr::eq(seen.program, program) => seen,
            _ if supports(program) => seen.insert(Seen::of(program)),
            _ => return false,
        };
        if !(seen.takes_state(state) && seen.takes_texture(texture)) {
            return false;
        }
        let Some(added) = seen.primitives(draw, state) else {
            return false;
        };
        count += 1;
        primitives += added;
    }
    count <= MAX_DRAWS && primitives <= packed::MAX_MESH_PASS_TRIANGLES
}

/// What the draws with a program have shown so far. None of it has to be
/// looked at again for the next one.
struct Seen<'a> {
    program: &'a Program,
    state: Option<&'a RasterState>,
    /// The mesh with the buffers of the last draw.
    buffers: Option<&'a packed::GeneralMesh>,
    /// Addresses of images, zero for none of them.
    textures: [Option<usize>; 4],
}

impl<'a> Seen<'a> {
    fn of(program: &'a Program) -> Self {
        Self {
            program,
            state: None,
            buffers: None,
            textures: [None; 4],
        }
    }
    fn takes_state(&mut self, state: &'a RasterState) -> bool {
        let last = self.state.replace(state);
        last.is_some_and(|last| std::ptr::eq(last, state))
            || packed::is_fixed_mesh(state, self.program)
                && state.color_mask <= 15
                && state.position_w.is_none()
                && state.flat_integer.is_none()
                && state.texel_extent.is_none()
                && (!state.programmable_point_size || self.program.writes_point_size())
    }
    fn takes_texture(&mut self, texture: Option<&SampledImage>) -> bool {
        let address = address(texture);
        // They are beside each other, and have a few hundred bytes each.
        let slot = address.wrapping_mul(0x9e37_79b9) >> 12 & 3;
        self.textures[slot] == Some(address) || {
            self.textures[slot] = Some(address);
            fits_textures(self.program, texture)
        }
    }
    /// The number of primitives if the shaders can read the vertices.
    fn primitives(&mut self, draw: &'a ListDraw<'_>, state: &RasterState) -> Option<usize> {
        let ListDraw::GeneralMesh { mesh, .. } = draw else {
            return Vertices::accepted(draw, self.program, state);
        };
        let of = mesh.in_buffers().map(|place| place.of);
        let known =
            of.is_some() && of.map(std::ptr::from_ref) == self.buffers.map(std::ptr::from_ref);
        self.buffers = of;
        ((known || mesh.fits(self.program))
            && state.primitive == mesh.primitive()
            && mesh.primitives() != 0)
            .then(|| mesh.primitives())
    }
}

/// Tells images apart. Zero if there is none.
fn address(texture: Option<&SampledImage>) -> usize {
    texture.map_or(0, SampledImage::address)
}

/// Program, uniforms, textures and state.
type Parts<'a> = (
    &'a Program,
    &'a [f32],
    Option<&'a SampledImage>,
    &'a RasterState,
);

/// What draws can have in common. The driver gives them the same references
/// then.
#[derive(Clone, Copy)]
struct Common<'a> {
    program: &'a Program,
    state: &'a RasterState,
    texture: Option<&'a SampledImage>,
}

impl Common<'_> {
    fn hash(&self) -> usize {
        std::ptr::from_ref(self.program) as usize >> 4
            ^ std::ptr::from_ref(self.state) as usize >> 5
            ^ address(self.texture) >> 3
    }
}

fn parts<'a>(draw: &'a ListDraw<'_>) -> Parts<'a> {
    match draw {
        ListDraw::GeneralMesh {
            program,
            uniforms,
            texture,
            state,
            ..
        } => (program, uniforms, *texture, state),
        ListDraw::Arrays(a) => (a.program, a.uniforms, a.texture, &a.state),
        ListDraw::Indexed {
            program,
            uniforms,
            state,
            ..
        } => (program, uniforms, None, state),
    }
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

fn fits_textures(program: &Program, texture: Option<&SampledImage>) -> bool {
    let views = texture.map_or(0, |t| t.view_count());
    if texture.is_some() != program.needs_sampled_image()
        || !pair::matches_views(program, views)
        || views > MAX_TEXTURES
    {
        return false;
    }
    // Only the driver itself reads depth and stencil at once.
    texture.is_none_or(|image| {
        let depth_pair = image.info.plane().is_some_and(|p| p.depth_pair);
        depth_pair == program.restores_depth()
            && image.info.texels().is_none()
            && (views == 1
                || image
                    .views()
                    .all(|v| pair::ordinary(v.info) && !v.attachment_load))
    })
}

impl<'a> DirectPass<'a> {
    /// A pass with draws that `accepts` has seen. `routes` has one entry for
    /// each draw if the frame has several targets, else none at all.
    fn new(
        device: &Device,
        frame: Frame,
        draws: &'a [ListDraw<'a>],
        routes: &[Route<'a>],
        queries: &[&'a crate::Occlusion],
    ) -> io::Result<Self> {
        if draws.is_empty() {
            return Err(invalid("a pass without any draw"));
        }
        let info = device.info();
        let mut pass = Self {
            frame,
            queries: crate::triangle::occlusion::Batch::of(device, queries)?,
            recent: [0; 32],
            seen: [(0, 0); SEEN],
            // A draw must not hide what another one counts.
            forward_pixels: device.1.forward_pixels && queries.is_empty(),
            features: info.tiler_features,
            items: Vec::with_capacity(draws.len()),
            streams: Vec::new(),
            shaders: Vec::new(),
            textures: Vec::new(),
            programs: Vec::new(),
            blends: Vec::new(),
            code_ids: Vec::new(),
            code_bytes: 0,
            bytes: encode::START,
            pieces: Vec::new(),
            heap_bytes: 0,
            scratch: None,
        };
        let mut primitives = 0usize;
        // The vertices come behind all descriptors.
        let mut inputs = 0usize;
        for (i, draw) in draws.iter().enumerate() {
            primitives += pass.draw(device, draw, routes.get(i).copied(), &mut inputs)?;
        }
        pass.finish(device, inputs, primitives)?;
        Ok(pass)
    }

    /// Room for what a draw stores.
    fn room(&mut self, bytes: usize) -> (u32, usize) {
        let recent = self.pieces.iter_mut().enumerate().rev().take(4);
        let mut fitting = recent.filter(|(_, used)| **used + bytes <= piece());
        if let Some((number, used)) = fitting.next() {
            let at = *used;
            *used += bytes;
            return (number as u32, at);
        }
        self.pieces.push(bytes);
        ((self.pieces.len() - 1) as u32, 0)
    }

    /// The vertices of a draw, and the number of the stream that they are in.
    fn vertices(
        &mut self,
        draw: &'a ListDraw<'a>,
        program: &Program,
        state: &RasterState,
        inputs: &mut usize,
    ) -> io::Result<(Shape, u32)> {
        if let Some(before) = self.items.last()
            && std::ptr::eq(before.program, program)
            && let Some(shape) = self.streams[before.stream as usize].add(draw)
        {
            return Ok((shape, before.stream));
        }
        let (mut stream, shape) = Stream::new(draw, program, state)?;
        self.bytes += stream.bytes();
        stream.inputs = *inputs;
        *inputs += stream.input_bytes().next_multiple_of(64);
        self.streams.push(stream);
        Ok((shape, (self.streams.len() - 1) as u32))
    }

    /// Returns the number of its primitives.
    fn draw(
        &mut self,
        device: &Device,
        draw: &'a ListDraw<'a>,
        route: Option<Route<'a>>,
        inputs: &mut usize,
    ) -> io::Result<usize> {
        let (program, uniforms, image, state) = parts(draw);
        let place = draw.place();
        if place.is_some_and(|place| !place.is_valid()) {
            return Err(invalid("invalid viewport or scissor"));
        }
        let (shape, stream) = self.vertices(draw, program, state, inputs)?;
        let common = Common {
            program,
            state,
            texture: image,
        };
        let indexed = in_halves(program, state, &shape);
        let like = |b: &&Item<'a>| b.like(&common, &route, indexed, shape.inputs);
        let (shaders, textures, repeats) = if let Some(b) = self.items.last().filter(like) {
            let repeats = b.place == place && same_constants(b.uniforms, uniforms);
            let (shaders, textures) = (b.shaders, b.textures);
            // Programs mostly change the texture from draw to draw.
            let same = address(b.image) == address(image);
            let textures = match image {
                Some(image) if !same => Some(self.textures(device, image, program)?.0),
                _ => textures,
            };
            (shaders, textures, repeats)
        } else {
            let (shaders, textures) = self.state(device, &common, route, indexed, shape.inputs)?;
            (shaders, textures, false)
        };
        let bytes = outputs(&shape, &self.shaders[usize::from(shaders)]);
        let outputs = self.room(bytes.iter().sum());
        self.bytes += encode::DRAW_BYTES;
        if !repeats {
            let pairs = program.vertex_push_pairs() + program.fragment_push_pairs();
            self.bytes += encode::STATE_BYTES + 8 * pairs as usize;
            if program.uses_uniform_buffer() {
                self.bytes += 4 * uniforms.len() + 16;
            }
        }
        self.items.push(Item {
            program,
            uniforms,
            state,
            place,
            image,
            route,
            shape,
            stream,
            outputs,
            shaders,
            textures,
            indexed,
            repeats,
        });
        let list = if shape.indices != 0 {
            shape.indices
        } else {
            shape.vertices
        };
        Ok(state.primitive.count(list as usize) * shape.instances as usize)
    }

    /// The numbers of the shaders and of the textures for a draw that is not
    /// like the one before.
    fn state(
        &mut self,
        device: &Device,
        common: &Common<'a>,
        route: Option<Route<'a>>,
        indexed: bool,
        inputs: u8,
    ) -> io::Result<(u16, Option<u16>)> {
        let &Common {
            program,
            state,
            texture: image,
        } = common;
        let number = self.items.len() as u16;
        let found = std::mem::replace(&mut self.recent[common.hash() % 32], number);
        let before = self.items.get(usize::from(found)).filter(|b| {
            b.like(common, &route, indexed, inputs) && address(b.image) == address(image)
        });
        if let Some(b) = before {
            return Ok((b.shaders, b.textures));
        }
        let (textures, counts) = match image {
            None => (None, 0),
            Some(image) => {
                let (slot, counts) = self.textures(device, image, program)?;
                (Some(slot), counts)
            }
        };
        // Programs take turns between a few states, and each time with other textures.
        let known = |s: &Shaders<'_>| {
            std::ptr::eq(s.program, program)
                && std::ptr::eq(s.state, state)
                && s.textures == counts
                && s.indexed == indexed
                && s.attributes == inputs
                && same_route(&s.route, &route)
        };
        let mut recent = self.shaders.iter().enumerate().rev().take(FEW);
        if let Some((slot, _)) = recent.find(|(_, s)| known(s)) {
            return Ok((slot as u16, textures));
        }
        self.frame.check(program, state, route.is_some())?;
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
            attributes: inputs,
            textures: counts,
            indexed,
            ..Shaders::new(program, state, route)
        };
        Ok((self.shaders(key)?, textures))
    }

    fn program(&mut self, program: &'a Program) {
        if !self.programs.iter().rev().any(|p| p.id() == program.id()) {
            self.programs.push(program);
        }
    }

    /// The number of a table that has the images of a draw, and the counts of
    /// textures and samplers that its shaders have to know.
    fn textures(
        &mut self,
        device: &Device,
        image: &'a SampledImage,
        program: &Program,
    ) -> io::Result<(u16, u32)> {
        let views = image.view_count();
        let counts = if program.restores_depth() {
            crate::triangle::TextureTable::new(true, Some(program)).counts()
        } else {
            (views as u32) << 16 | views as u32
        };
        // Draws with the same images have the same reference most of the time. These are
        // beside each other, and have a few hundred bytes each.
        let address = address(Some(image));
        let seen = (address as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58;
        let seen = &mut self.seen[seen as usize % SEEN];
        if seen.0 == address {
            return Ok((seen.1, counts));
        }
        let same = |old: &SampledImage| {
            old.view_count() == views
                && old.views().zip(image.views()).all(|(a, b)| {
                    a.info.mapping.gpu_va == b.info.mapping.gpu_va
                        && a.info.mapping.generation == b.info.mapping.generation
                        && a.info.sampler == b.info.sampler
                        && a.info.params == b.info.params
                })
        };
        let recent = self.textures.iter().enumerate().rev().take(16);
        if let Some((slot, _)) = recent.into_iter().find(|(_, old)| same(old)) {
            *seen = (address, slot as u16);
            return Ok((slot as u16, counts));
        }
        self.bytes += textures::room(device, image)?;
        self.textures.push(image);
        let slot = u16::try_from(self.textures.len() - 1).map_err(io::Error::other)?;
        *seen = (address, slot);
        Ok((slot, counts))
    }

    /// The number of the descriptors for these shaders in this state.
    fn shaders(&mut self, mut key: Shaders<'a>) -> io::Result<u16> {
        let recent = self.shaders.iter().enumerate().rev().take(32);
        if let Some((slot, _)) = recent.into_iter().find(|(_, old)| old.same(&key)) {
            return Ok(slot as u16);
        }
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
        self.program(key.program);
        self.bytes += shaders::bytes(key.program, self.frame.targets(key.program));
        self.shaders.push(key);
        u16::try_from(self.shaders.len() - 1).map_err(|_| invalid("too many shader states"))
    }

    /// Decide on all sizes and places, once every draw is known.
    fn finish(&mut self, device: &Device, inputs: usize, primitives: usize) -> io::Result<()> {
        // Passes find the code of others by the sorted identities.
        self.programs.sort_unstable_by_key(|p| p.id());
        self.blends.sort_unstable_by_key(|b| b.0);
        self.code_ids.extend(self.programs.iter().map(|p| p.id()));
        self.code_ids.extend(self.blends.iter().map(|b| b.0));
        let mut places = Vec::with_capacity(self.code_ids.len());
        let programs = self.programs.iter().map(|p| (p.id(), p.code().len()));
        let blends = self.blends.iter().map(|b| (b.0, b.1.len()));
        for (id, bytes) in programs.chain(blends) {
            if !self.code_bytes.is_multiple_of(16) {
                return Err(invalid("shader code without alignment"));
            }
            places.push((id, self.code_bytes as u64));
            self.code_bytes += bytes;
        }
        if self.code_bytes > blends::LIMIT {
            return Err(invalid("too much shader code in one pass"));
        }
        let place = |id: u64| {
            let found = places.iter().find(|(old, _)| *old == id);
            found.map_or(0, |(_, at)| *at)
        };
        for s in &mut self.shaders {
            s.code = place(s.program.id());
            s.blends = s.blends.map(|id| id.map(place));
        }
        let descriptors = self.bytes.next_multiple_of(64);
        self.bytes = descriptors + inputs;
        let together = matches!(self.pieces[..], [only] if self.bytes + only <= piece());
        for stream in &mut self.streams {
            stream.inputs += descriptors;
        }
        if together {
            for item in &mut self.items {
                item.outputs.1 += self.bytes;
            }
        }
        if together {
            self.bytes += self.pieces.drain(..).sum::<usize>();
        }
        // These are only addresses, but the GPU has to wait for each piece of
        // memory that it writes to in a new heap. Few sizes keep that rare.
        let heap = packed::heap_bytes(self.frame.size, std::iter::once((true, primitives)))?;
        self.heap_bytes = heap.next_power_of_two();
        let programs = self.programs.iter();
        let stack = programs.map(|p| p.fragment_config().tls_per_thread).max();
        self.scratch = stack
            .filter(|&bytes| bytes != 0)
            .map(|bytes| tls::Layout::new(device.info(), bytes, self.bytes, false))
            .transpose()?;
        Ok(())
    }

    /// The buffers of all textures, and the images that passes can write. The
    /// write lease of the pass covers what it samples from its own images, such
    /// as another level of its target.
    fn images(&self, written: &[&Buffer]) -> io::Result<(Vec<Buffer>, Vec<&Buffer>)> {
        let mut buffers = Vec::with_capacity(2 * self.textures.len());
        let mut sources = Vec::with_capacity(self.textures.len());
        for view in self.textures.iter().flat_map(|t| t.views()) {
            if !view.known_tables()?.can_move() {
                buffers.push(view.buffer.clone());
            }
            if let Some(source) = &view.source {
                let shared = view.sampled_plane().is_some();
                sources.push((source.handle(), !shared, source));
            }
        }
        sources.sort_unstable_by_key(|&(handle, own, _)| (handle, own));
        sources.dedup_by_key(|&mut (handle, ..)| handle);
        let mut planes: Vec<&Buffer> = Vec::with_capacity(sources.len());
        for &(_, own, source) in &sources {
            buffers.push(source.clone());
            let mut known = planes.iter().chain(written);
            if !own && !known.any(|old| old.shares_image(source)) {
                planes.push(source);
            }
        }
        Ok((buffers, planes))
    }

    fn write_code(&self, code: &Buffer) -> io::Result<()> {
        let programs = self.programs.iter().map(|p| p.code());
        let blends = self.blends.iter().map(|(_, bytes)| &bytes[..]);
        let mut at = 0;
        for bytes in programs.chain(blends) {
            code.write(at, bytes)?;
            at += bytes.len() as u64;
        }
        code.seal();
        Ok(())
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

impl Device {
    /// Whether `submit_draws` can draw `draws` with this depth.
    pub fn accepts_draws(&self, draws: &[ListDraw<'_>]) -> bool {
        self.direct() && accepts(draws.iter())
    }

    /// Draw `draws` into `target`.
    pub fn submit_draws(
        &self,
        target: &DrawTarget<'_>,
        draws: &[ListDraw<'_>],
        waits: PassWaits<'_>,
    ) -> io::Result<Fence> {
        let frame = Frame::one(self, target)?;
        let nothing;
        let draws = if draws.is_empty() {
            nothing = [ops::nothing()?];
            &nothing
        } else {
            draws
        };
        let pass = DirectPass::new(self, frame, draws, &[], waits.queries)?;
        let depth = target.depth.map(|z| z.buffer);
        let written: Vec<&Buffer> = [target.color.buffer].into_iter().chain(depth).collect();
        let checksums = pass.frame.checksums(target.color);
        self.submit_direct(&pass, &written, checksums, waits)
    }

    fn direct(&self) -> bool {
        !strict_audit() && self.1.trace.is_none()
    }

    /// `written` has all images that the pass writes, that with the first
    /// color in front.
    fn submit_direct(
        &self,
        pass: &DirectPass<'_>,
        written: &[&Buffer],
        checksums: Option<Checksums>,
        waits: PassWaits<'_>,
    ) -> io::Result<Fence> {
        self.submit_chain()?;
        let ring = pass.scratch.and_then(|layout| {
            let pool = self.1.pool.as_ref()?;
            pool.acquire_tls_slot(self, layout.tls_bytes())
        });
        let own = pass.scratch.filter(|_| ring.is_none());
        let size = own.map_or(pass.bytes, |layout| layout.allocation() as usize);
        let size = u32::try_from(size).map_err(|_| invalid("geometry allocation overflow"))?;
        let single = <[u64; 1]>::try_from(&pass.code_ids[..]).ok();
        let pool::Scratch {
            mut geometry,
            fragment,
            code,
            heap,
            cache,
        } = pool::acquire_fast(
            self,
            size,
            pass.frame.bytes() as u32,
            pool::Heap::Needed(pass.heap_bytes),
            pass.code_bytes,
            single.map(|[id]| id),
            single.is_none().then_some(&pass.code_ids[..]),
            |bytes, kind| self.allocate(bytes, kind),
        )?;
        let pieces = self.take_pieces(&pass.pieces)?;
        let outputs: Vec<u64> = pieces.iter().map(Buffer::gpu_va).collect();
        let mut others: Vec<Buffer> = Vec::new();
        let mut meshes = vec![0u64; pass.streams.len()];
        for (stream, address) in pass.streams.iter().zip(&mut meshes) {
            if let Vertices::Mesh(mesh) = stream.vertices
                && !mesh.is_inline()
            {
                let (buffer, offset) = mesh.gpu_slice(self)?;
                *address = buffer.gpu_va() + offset;
                let last = others.last().map(Buffer::handle);
                if last != Some(buffer.handle()) {
                    others.push(buffer);
                }
                others.extend(mesh.extra_gpu_bos().iter().flatten().cloned());
            }
        }
        let others = unique(others);
        let scratch = match pass.scratch {
            Some(layout) => {
                let ring = ring.as_ref().map(|(bo, at)| (bo.mapping(), *at));
                Some(layout.encode_direct(geometry.mapping(), ring)?.1)
            }
            None => None,
        };
        let addresses = Addresses {
            geometry: geometry.gpu_va(),
            fragment: fragment.gpu_va(),
            code: code.gpu_va(),
            heap: heap.gpu_va(),
            target: written[0].gpu_va(),
        };
        let mut job = Ok(0);
        geometry.initialize_data(size, |bytes| {
            job = pass.encode(bytes, addresses, &meshes, &outputs, scratch);
        })?;
        let job = job?;
        if !cache.code_hit() {
            pass.write_code(&code)?;
        }
        let mut frame = [0u8; frame::MAX_BYTES];
        let frame = &mut frame[..pass.frame.bytes()];
        pass.frame.encode(addresses, frame)?;

        let claims = pass.queries.begin()?;
        // The first one is what puts both jobs of the pass in order.
        let mut vertex: Vec<u32> = Vec::with_capacity(3 + pieces.len() + others.len());
        for handle in [&geometry, &code, &heap].map(Buffer::handle) {
            if !vertex.contains(&handle) {
                vertex.push(handle);
            }
        }
        vertex.extend(pieces.iter().chain(&others).map(Buffer::handle));
        let (mut buffers, planes) = pass.images(written)?;
        buffers.reserve(8 + pieces.len());
        let vertices_sample = pass.programs.iter().any(|p| p.samples_in_vertices());
        if vertices_sample {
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
        buffers.extend([&geometry, &fragment, &code, &heap].map(Clone::clone));
        buffers.extend(pieces.iter().cloned());
        buffers.extend(ring.map(|(buffer, _)| buffer));
        buffers.extend(written.iter().map(|&b| b.clone()));
        buffers.extend(pass.queries.buffers().cloned());
        let mut buffers = unique(buffers);

        if checksums.is_none() {
            fragment.write(0, frame)?;
        }
        let deferred = match waits.deferred {
            Some(resolve) => resolve()?,
            None => Vec::new(),
        };
        // Look at the checksums only now. After the deferred waits, the passes
        // before this one have recorded what they wrote.
        if let Some(checksums) = &checksums {
            let table = checksums.bind(self, frame)?;
            fragment.write(0, frame)?;
            buffers.push(table);
            buffers = unique(buffers);
        } else {
            drop_checksums(written.iter().copied());
        }
        // The fragment job reads no vertices, but they have to stay alive.
        let handles: Vec<u32> = buffers.iter().map(Buffer::handle).collect();
        buffers.extend(others);
        let buffers = unique(buffers);
        let guard = waits.reads;
        let guard = guard.map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
        let extra = guard.as_deref().map_or(&[][..], Vec::as_slice);
        let samples = self.sample_reads(&planes, waits.writes, extra)?;
        let mut inputs = waits.inputs.to_vec();
        // Samples are counted by the fragment job alone.
        let mut before: Vec<&Fence> = Vec::new();
        claims.dependencies(waits.fragment, &mut before)?;
        before.extend(&deferred);
        if vertices_sample {
            // What draws an image comes before the first shader that reads it.
            inputs.extend(&before);
        }
        let finish = self.submit_graphics_pair_waits_opt(
            job,
            &vertex,
            fragment.gpu_va(),
            &handles,
            buffers,
            samples,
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
        cache.publish(&geometry, &fragment, code, heap, &finish);
        self.retire_pieces(pieces, &finish);
        Ok(finish)
    }
}
