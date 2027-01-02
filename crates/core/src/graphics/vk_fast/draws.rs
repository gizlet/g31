//! The draws of a pass and all that they need. What several of them have in
//! common is there once: the state of a pipeline, the textures of a descriptor
//! set, a mesh and the words of the uniforms. A draw refers to these by numbers,
//! so that one after another with the same state costs little.
//!
//! Several threads collect the draws of a long pass, some each. What two of them
//! have in common is there twice then.
use super::*;
use g31_linux::{Call, Calls, crew};
use std::ops::Range;

/// A pass as its caller describes it.
pub(super) struct Pass<'a> {
    pub desc: &'a abi::PassDesc,
    /// What the steps refer to: draws and clears without numbers.
    pub states: &'a [abi::DrawDesc],
    /// What commands can change between draws with the same state.
    pub dynamics: &'a [abi::Dynamic],
    pub steps: &'a [abi::Step],
    pub lists: &'a [abi::Lists],
    /// The push constants of all draws.
    pub push: &'a [u8],
    /// One for each state, if there are several samples.
    pub coverage: Option<&'a [abi::Coverage4]>,
    /// One for each state if some of them count samples, else none at all.
    pub counters: &'a [Option<&'a Occlusion>],
    pub clears: &'a [abi::DepthClear],
    /// All bits of the colors to start with, if the caller has them.
    pub colors: Option<[ClearColor; abi::MAX_COLOR_ATTACHMENTS]>,
    pub resolve: Option<&'a abi::ColorAttachment>,
    /// One for each state if some of them have more buffers or attributes than their
    /// description, else none at all.
    pub vertices: &'a [abi::VertexLists],
}

// SAFETY: the pointers in the descriptions are to what the caller lends for the time of the
// call. Nobody changes that, and every thread that reads it is done before the call returns.
unsafe impl Sync for Pass<'_> {}

/// What the draws go to.
pub(super) struct Targets<'a> {
    pub size: [u32; 2],
    pub colors: &'a [abi::ColorAttachment],
    pub depth: Option<&'a abi::DepthAttachment>,
    /// The color is one of the driver that nobody sees.
    pub depth_only: bool,
}

/// What draws with the same state have in common.
pub(super) struct Shared<'a> {
    pub prog: &'a VkProgram,
    pub sources: Sources<'a>,
    /// Where the samples are counted.
    pub counter: Option<&'a Occlusion>,
    coverage: Option<abi::Coverage4>,
    /// The mesh of the first draw, if the GPU reads its vertices in place.
    base: Option<Base>,
    /// The numbers of the last draw that had a mesh, and the number of this.
    last: Option<([u32; 5], u32)>,
}

/// A state together with the numbers that commands can change.
pub(super) struct Variant {
    /// The numbers of the state and of what it takes from there.
    state: u32,
    dynamic: u32,
    /// Without the place, unless the pass has only a few draws.
    raster: RasterState,
    pub blends: [BlendMode; 8],
    pub masks: [u8; 8],
}

/// Passes with more draws than this keep the places of these apart. The ways for short ones
/// know only whole states.
const SHORT: usize = 4;

/// Variants that a draw is compared with, as programs take turns between a few.
const RECENT: usize = 8;

/// The buffers that the vertices come from, and what an element of them has.
#[derive(Clone, Copy)]
pub(super) struct Sources<'a> {
    pub vbs: &'a [abi::BoundVb],
    pub attrs: &'a [abi::VertexAttr],
}

impl<'a> Sources<'a> {
    /// # Safety
    /// The caller lends what the lists name.
    unsafe fn of(desc: &'a abi::DrawDesc, lists: Option<&abi::VertexLists>) -> io::Result<Self> {
        let Some(lists) = lists else {
            return Ok(Self {
                vbs: &desc.vbs[..desc.vbs.len().min(desc.vb_count as usize)],
                attrs: &desc.attrs[..desc.attrs.len().min(desc.attr_count as usize)],
            });
        };
        if lists.vb_count.max(lists.attr_count) as usize > abi::MAX_VERTEX_INPUTS {
            return Err(refused!());
        }
        // SAFETY: just what the caller promises.
        unsafe {
            Ok(Self {
                vbs: lent(lists.vbs, lists.vb_count)?,
                attrs: lent(lists.attrs, lists.attr_count)?,
            })
        }
    }
}

/// A draw with its numbers, and with all buffers.
pub(super) struct Drawn<'a> {
    desc: abi::DrawDesc,
    pub vbs: &'a [abi::BoundVb],
    pub attrs: &'a [abi::VertexAttr],
}

impl<'a> Drawn<'a> {
    pub fn new(desc: &abi::DrawDesc, step: &abi::Step, sources: Sources<'a>) -> Self {
        Self {
            desc: with_numbers(desc, step),
            vbs: sources.vbs,
            attrs: sources.attrs,
        }
    }
}

impl std::ops::Deref for Drawn<'_> {
    type Target = abi::DrawDesc;
    fn deref(&self) -> &abi::DrawDesc {
        &self.desc
    }
}

struct Base {
    mesh: Arc<GeneralMesh>,
    /// The first vertex in the buffers of the application.
    vertex: i64,
}

/// An entry of a table, once a draw has asked for it.
enum Entry<T> {
    New,
    Known(T),
    /// Draws with it are left out.
    Without,
}

/// The buffers and textures of some draws, for one program.
struct Table<'a> {
    prog: &'a VkProgram,
    /// Where the words of the uniforms start, in which the push constants are
    /// still missing.
    words: usize,
    textures: &'a [abi::BoundTexture],
    /// The number of the view for the first variant of the program that a draw had, and
    /// those for other variants. Most programs have only one.
    view: u32,
    others: Vec<u32>,
}

/// A fragment shader and the textures in the order that it has.
struct View<'a> {
    shader: &'a Program,
    texture: Option<SampledImage>,
}

/// A mesh, and what is known of the area that it covers.
struct Mesh {
    mesh: Arc<GeneralMesh>,
    coverage: Option<keep::Coverage>,
}

/// A draw by the numbers of its parts.
#[derive(Clone, Copy)]
struct Listed {
    /// The number of its step.
    ordinal: u32,
    variant: u32,
    view: u32,
    mesh: u32,
    /// `NONE` if its state has it.
    place: u32,
    /// Where its uniforms are, and how many words.
    words: [u32; 2],
}

/// Stands for no mesh, and for other things that are not there.
const NONE: u32 = u32::MAX;

/// Lists that are long for a pass with many draws.
#[derive(Default)]
struct Long {
    variants: Vec<Variant>,
    places: Vec<DrawPlace>,
    words: Vec<f32>,
    listed: Vec<Listed>,
}

/// The memory of earlier passes, for the next ones.
static LONG: Mutex<Vec<Long>> = Mutex::new(Vec::new());

impl Long {
    fn take() -> Self {
        let mut kept = LONG.lock().unwrap_or_else(|e| e.into_inner());
        kept.pop().unwrap_or_default()
    }
}

impl Drop for Stretch<'_> {
    fn drop(&mut self) {
        /// Nobody keeps more than that, for so many threads.
        const MOST: usize = 1 << 20;
        const THREADS: usize = 4;
        let mut long = std::mem::take(&mut self.long);
        if size_of_val(&long.words[..]) > MOST {
            return;
        }
        long.variants.clear();
        long.places.clear();
        long.words.clear();
        long.listed.clear();
        let mut kept = LONG.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() < THREADS {
            kept.push(long);
        }
    }
}

/// The draws of a pass.
pub(super) struct Draws<'a> {
    parts: Vec<Stretch<'a>>,
    pub uses: Uses,
}

/// What the draws of a pass do besides drawing to its images.
#[derive(Default)]
pub(super) struct Uses {
    /// The clears between the draws.
    pub clears: Vec<InlineClear>,
    /// The buffers that the shaders read, and whether those for vertices and for pixels do.
    pub buffers: Vec<(Buffer, [bool; 2])>,
    /// Images that the draws sample where they are, and what other memory they
    /// read, by reservations.
    pub sampled: Vec<(u64, Handle)>,
    pub read: Vec<u64>,
    pub tests_depth: bool,
    pub writes_depth: bool,
    /// Whether some draw has no mesh, so that only its primitives can be drawn.
    lacks_mesh: bool,
}

impl Uses {
    fn reads(&mut self, buffer: &Buffer, stages: [bool; 2]) {
        let handle = buffer.handle();
        let mut known = self.buffers.iter_mut();
        match known.find(|(b, _)| b.handle() == handle) {
            Some((_, known)) => (0..2).for_each(|i| known[i] |= stages[i]),
            None => {
                self.read.push(buffer.mapping().reservation);
                self.buffers.push((buffer.clone(), stages));
            }
        }
    }

    /// Add those of later draws.
    fn append(&mut self, mut other: Self) {
        self.clears.append(&mut other.clears);
        for (buffer, stages) in &other.buffers {
            self.reads(buffer, *stages);
        }
        self.sampled.append(&mut other.sampled);
        self.sampled.sort_unstable();
        self.sampled.dedup();
        self.tests_depth |= other.tests_depth;
        self.writes_depth |= other.writes_depth;
        self.lacks_mesh |= other.lacks_mesh;
    }
}

/// Draws that follow each other, which one thread collects.
struct Stretch<'a> {
    pass: &'a Pass<'a>,
    states: Vec<Entry<Shared<'a>>>,
    /// For each entry of the lists the number of its table, if a draw has asked for it.
    tables: Vec<u32>,
    found: Vec<Option<Table<'a>>>,
    long: Long,
    views: Vec<View<'a>>,
    meshes: Vec<Mesh>,
    uses: Uses,
}

// SAFETY: the same as for `Pass`. The handles here are some of those from there.
unsafe impl Send for Stretch<'_> {}
// SAFETY: the same.
unsafe impl Sync for Stretch<'_> {}

/// A draw with references to all that it needs.
pub(super) struct PreparedDraw<'a> {
    pub ordinal: u32,
    pub step: &'a abi::Step,
    /// Without the numbers.
    pub desc: &'a abi::DrawDesc,
    pub shader: &'a Program,
    pub uniforms: &'a [f32],
    pub texture: Option<&'a SampledImage>,
    pub variant: &'a Variant,
    /// None if the state has it.
    place: Option<&'a DrawPlace>,
    pub mesh: Option<&'a GeneralMesh>,
    pub coverage: Option<&'a keep::Coverage>,
    shared: &'a Shared<'a>,
}

impl<'a> PreparedDraw<'a> {
    /// The state for an encoder, which can have the place `apart`.
    pub fn state(&self, apart: bool) -> DrawState<'a> {
        match self.place {
            Some(place) if apart => DrawState::At(&self.variant.raster, place),
            Some(_) => self.whole_state().into(),
            None => DrawState::Shared(&self.variant.raster),
        }
    }

    pub fn whole_state(&self) -> RasterState {
        let raster = &self.variant.raster;
        self.place.map_or(*raster, |place| place.with(raster))
    }

    /// The same draw for an encoder that takes one after the other, with what happens to the
    /// colors of several targets or not. None if it has no mesh.
    fn call(self, routed: bool) -> Option<Call<'a>> {
        let Variant {
            raster,
            blends,
            masks,
            ..
        } = self.variant;
        let (image, place) = (self.texture, self.place);
        let call = Call::mesh(self.mesh?, self.shader, self.uniforms, image, raster, place);
        Some(match routed {
            true => call.to(blends, *masks),
            false => call,
        })
    }

    pub fn primitive(&self) -> Primitive {
        self.variant.raster.primitive
    }

    /// The viewport and the scissor.
    pub fn window(&self) -> [Option<[i32; 4]>; 2] {
        let raster = &self.variant.raster;
        let own = || [raster.viewport, raster.scissor];
        self.place
            .map_or_else(own, |place| [place.viewport, place.scissor])
    }
}

impl<'a> std::ops::Deref for PreparedDraw<'a> {
    type Target = Shared<'a>;
    fn deref(&self) -> &Shared<'a> {
        self.shared
    }
}

/// The numbers of a draw in the place where older code looks for them.
fn with_numbers(desc: &abi::DrawDesc, step: &abi::Step) -> abi::DrawDesc {
    abi::DrawDesc {
        count: step.count,
        instances: step.instances,
        first: step.first,
        vertex_offset: step.vertex_offset,
        first_instance: step.first_instance,
        ..*desc
    }
}

fn numbers(step: &abi::Step) -> [u32; 5] {
    let base = step.vertex_offset as u32;
    [
        step.count,
        step.instances,
        step.first,
        base,
        step.first_instance,
    ]
}

/// The items that a caller lends.
///
/// # Safety
/// They are there, unless there is none.
unsafe fn lent<'a, T>(items: *const T, count: u32) -> io::Result<&'a [T]> {
    match count {
        0 => Ok(&[]),
        _ if items.is_null() || !items.is_aligned() => Err(refused!()),
        // SAFETY: just what the caller promises.
        _ => Ok(unsafe { std::slice::from_raw_parts(items, count as usize) }),
    }
}

const _: () = assert!(
    abi::MAX_LINE_WIDTH == g31_linux::MAX_LINE_WIDTH
        && abi::MAX_POINT_SIZE == g31_linux::MAX_POINT_SIZE
);

impl<'a> Shared<'a> {
    fn of(
        desc: &abi::DrawDesc,
        sources: Sources<'a>,
        coverage: Option<abi::Coverage4>,
        counter: Option<&'a Occlusion>,
    ) -> io::Result<Self> {
        if desc.program.is_null() || !desc.program.cast::<VkProgram>().is_aligned() {
            return Err(refused!());
        }
        Ok(Self {
            // SAFETY: the caller keeps its programs for the time of the call.
            prog: unsafe { &*desc.program.cast::<VkProgram>() },
            sources,
            counter,
            coverage,
            base: None,
            last: None,
        })
    }
}

/// Where draws with these numbers go in images of this size.
fn place_of(of: &abi::Dynamic, size: [u32; 2]) -> DrawPlace {
    let viewport = of.viewport.map(|v| v.round() as i32);
    let full = [0, 0, size[0] as i32, size[1] as i32];
    let scissor = of.scissor.map(|v| v.max(0));
    let inside = scissor[0] > 0
        || scissor[1] > 0
        || scissor[0] + scissor[2] < full[2]
        || scissor[1] + scissor[3] < full[3];
    DrawPlace {
        viewport: (viewport != full).then_some(viewport),
        scissor: inside.then_some(scissor),
        depth_range: of.depth_range.map(|z| z.clamp(0.0, 1.0)),
    }
}

impl Variant {
    /// What `desc` says with these numbers, for instances that start at zero.
    fn of(
        desc: &abi::DrawDesc,
        shared: &Shared<'_>,
        targets: &Targets<'_>,
        (state, dynamic): (u32, u32),
        numbers: &abi::Dynamic,
    ) -> Self {
        let program = &shared.prog.inner.program;
        let with_depth = targets.depth.is_some();
        let depth = (with_depth && desc.depth_test != 0).then(|| DepthTest {
            compare: map_compare(desc.depth_compare),
            write: desc.depth_write != 0,
        });
        let stencil = |s: abi::StencilDesc, numbers: abi::StencilNumbers| StencilTest {
            compare: map_compare(s.compare),
            reference: numbers.reference,
            compare_mask: numbers.compare_mask,
            write_mask: numbers.write_mask,
            fail: map_stencil_op(s.fail),
            depth_fail: map_stencil_op(s.depth_fail),
            pass: map_stencil_op(s.pass),
        };
        let [front, back] = numbers.stencil;
        let stencils = (with_depth && desc.stencil_test != 0).then(|| {
            let front = stencil(desc.stencil, front);
            (front, stencil(desc.stencil_back, back))
        });
        let mut blends = [BlendMode::Replace; 8];
        let mut masks = [if targets.depth_only { 0 } else { 0xf }; 8];
        for i in 0..(desc.blend_count as usize).min(8) {
            let target = targets.colors.get(i).filter(|c| !c.bo.is_null());
            let Some(format) = target.filter(|_| !targets.depth_only).map(|c| c.format) else {
                masks[i] = 0;
                continue;
            };
            let state = color_state(desc.blends[i], numbers.blend_constants, format);
            (blends[i], masks[i]) = (state.blend, state.mask);
            // The blend unit has one constant for all targets.
            let constants = numbers.blend_constants.map(|v| v.clamp(0.0, 1.0));
            if let Some(constant) = state.blend.unit_constant()
                && let Some(first) = blends[..i].iter().find_map(|b| b.unit_constant())
                && first != constant
                && let Some(a) = arithmetic(desc.blends[i], constants)
            {
                let opaque = targets::lacks_alpha(format);
                blends[i] = BlendMode::Arithmetic(if opaque { a.for_opaque_target() } else { a });
            }
        }
        if program.written_colors() == 0 {
            masks = [0; 8];
        }
        let primitive = primitive_of(desc.topology);
        let [constant, slope, clamp] = numbers.depth_bias;
        let sample = shared.coverage;
        let raster = RasterState {
            primitive,
            primitive_size: match primitive {
                Primitive::Lines => numbers.line_width.clamp(1., abi::MAX_LINE_WIDTH),
                Primitive::Points | Primitive::Triangles => 1.,
            },
            programmable_point_size: primitive == Primitive::Points && program.writes_point_size(),
            // The first row of an image is the top in Vulkan.
            point_coord_lower_left: true,
            counter: shared.counter.map_or(0, Occlusion::address),
            flip_y: false,
            front_ccw: desc.front_face == 0,
            cull_front: (desc.cull_mode & 1) != 0,
            cull_back: (desc.cull_mode & 2) != 0,
            // It is only for polygons.
            depth_bias: (desc.depth_bias_enable != 0 && desc.topology >= 3).then_some(DepthBias {
                factor: slope,
                // OpenGL's units are two steps of the depths, those of Vulkan one.
                units: constant / 2.,
                clamp,
            }),
            blend: blends[0],
            color_mask: masks[0],
            sample_mask: sample.map_or(u16::MAX, |s| u16::from(s.mask)),
            alpha_to_coverage: sample.is_some_and(|s| s.alpha_to_coverage != 0),
            depth,
            stencil: stencils.map(|(front, _)| front),
            stencil_back: stencils.and_then(|(front, back)| (back != front).then_some(back)),
            first_provoking: true,
            rectangular_lines: true,
            ..RasterState::default()
        };
        Self {
            state,
            dynamic,
            raster,
            blends,
            masks,
        }
    }

    /// Whether a draw changes the stencil if it changes anything at all.
    fn writes_stencil(&self) -> bool {
        let front = self.raster.stencil;
        let back = self.raster.stencil_back;
        let keeps = |s: &StencilTest| {
            [s.fail, s.depth_fail, s.pass] == [StencilOp::Keep; 3] || s.write_mask == 0
        };
        front.iter().chain(&back).any(|s| !keeps(s))
    }
}

/// Whether draws with one or the other numbers have the same state, which may have the place.
fn same_numbers(a: &abi::Dynamic, b: &abi::Dynamic, with_place: bool) -> bool {
    a.stencil == b.stencil
        && a.depth_bias == b.depth_bias
        && a.line_width == b.line_width
        && a.blend_constants == b.blend_constants
        && (!with_place
            || a.scissor == b.scissor && a.viewport == b.viewport && a.depth_range == b.depth_range)
}

/// Fill in the words of a program that come from push constants. Those that
/// nobody has given stay zero.
fn push_into(copies: &[SpirvUniformCopy], push: &[u8], words: &mut [f32]) -> io::Result<()> {
    for copy in copies {
        let bytes = push.get(copy.src_word as usize * 4..).unwrap_or_default();
        let to = copy.dst_word as usize;
        let words = words.get_mut(to..to + copy.words as usize);
        let words = words.ok_or_else(|| refused!())?;
        for (word, &value) in words.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *word = f32::from_bits(u32::from_le_bytes(value));
        }
    }
    Ok(())
}

/// The state of the session, for one thread or for several at once.
enum Lent<'s> {
    Whole(&'s mut SessionState),
    Shared {
        state: &'s Mutex<&'s mut SessionState>,
        /// Whether no dispatch is on its way, which could write to the buffers of the draws.
        quiet: bool,
        /// What this thread has read last.
        blocks: UniformBlocks,
        scratch: Vec<u8>,
    },
}

impl Lent<'_> {
    fn with<T>(&mut self, f: impl FnOnce(&mut SessionState) -> T) -> T {
        /// Somebody else has it only for a moment, less than it takes to sleep.
        const TRIES: u32 = 2000;
        match self {
            Self::Whole(st) => f(st),
            Self::Shared { state, .. } => {
                for _ in 0..TRIES {
                    if let Ok(mut st) = state.try_lock() {
                        return f(&mut st);
                    }
                    std::hint::spin_loop();
                }
                f(&mut state.lock().unwrap_or_else(|e| e.into_inner()))
            }
        }
    }

    /// Read a buffer that the GPU no longer writes.
    fn read(&mut self, bo: &Buffer, offset: u64, out: &mut [u8]) -> io::Result<()> {
        if let Self::Shared { quiet: true, .. } = self
            && bo.read(offset, out).is_ok()
        {
            return Ok(());
        }
        self.with(|st| st.read_bo(bo, offset, out))
    }

    /// The same for uniforms, which draws often share.
    fn read_uniforms(&mut self, bo: &Buffer, offset: u64, out: &mut [u8]) -> io::Result<()> {
        let mut blocks = match self {
            Self::Whole(st) => return st.read_uniforms(bo, offset, out),
            Self::Shared { blocks, .. } => std::mem::take(blocks),
        };
        let read = blocks.read(bo, offset, out, |out| self.read(bo, offset, out));
        if let Self::Shared { blocks: place, .. } = self {
            *place = blocks;
        }
        read
    }

    /// Memory for a moment, which `put_scratch` takes back.
    fn take_scratch(&mut self) -> Vec<u8> {
        std::mem::take(match self {
            Self::Whole(st) => &mut st.scratch,
            Self::Shared { scratch, .. } => scratch,
        })
    }

    fn put_scratch(&mut self, memory: Vec<u8>) {
        match self {
            Self::Whole(st) => st.scratch = memory,
            Self::Shared { scratch, .. } => *scratch = memory,
        }
    }
}

/// What all threads that collect the draws of a pass have in common.
struct Job<'a, 's> {
    session: &'s VkSession,
    pass: &'a Pass<'a>,
    targets: Targets<'a>,
    /// Whether the encoder for whole passes is in use.
    whole: bool,
    /// Whether another encoder can take meshes, as far as the targets go.
    packs: bool,
}

// SAFETY: the same as for `Pass`.
unsafe impl Sync for Job<'_, '_> {}

/// Who collects the draws of a part, and for what.
struct Collector<'a, 's> {
    job: &'s Job<'a, 's>,
    st: Lent<'s>,
    /// The first step of the part.
    first: usize,
    out: Stretch<'a>,
}

/// Draws that are worth another thread.
const SHARE: usize = 64;

/// Find all that the draws of a pass need. A draw that fails is left out,
/// unless more memory can help: `again` marks the attempt after that.
pub(super) fn collect<'a>(
    session: &VkSession,
    st: &mut SessionState,
    pass: &'a Pass<'a>,
    targets: Targets<'a>,
    again: bool,
) -> io::Result<Draws<'a>> {
    let one = matches!(targets.colors, [c] if c.format != VK_FMT_R16G16_SFLOAT);
    let packs = pass.clears.is_empty()
        && one
        && (pass.coverage.is_none()
            || (targets.colors[0].load_op != abi::LOAD_OP_LOAD
                && targets.depth.is_none_or(|d| {
                    d.load_op != abi::LOAD_OP_LOAD && d.stencil_load_op != abi::LOAD_OP_LOAD
                })));
    let job = Job {
        session,
        pass,
        targets,
        whole: Whole::enabled(&session.pooled_fpk),
        packs,
    };
    let count = pass.steps.len();
    let parts = match job.whole && !again {
        true => crew::parts(count, SHARE),
        false => 1,
    };
    let parts = if parts == 1 {
        vec![Collector::new(&job, Lent::Whole(st), 0..count).run(0..count, again)?]
    } else {
        let quiet = st.kernels.is_empty();
        let state = Mutex::new(st);
        let done: Vec<_> = (0..parts).map(|_| Mutex::new(None)).collect();
        crew::share(parts, &|i| {
            let range = count * i / parts..count * (i + 1) / parts;
            let st = Lent::Shared {
                state: &state,
                quiet,
                blocks: UniformBlocks::default(),
                scratch: Vec::new(),
            };
            let part = Collector::new(&job, st, range.clone()).run(range, again);
            *done[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(part);
        });
        let part = |done: Mutex<Option<_>>| {
            let done = done.into_inner().unwrap_or_else(|e| e.into_inner());
            done.unwrap_or_else(|| Err(refused!()))
        };
        done.into_iter().map(part).collect::<io::Result<_>>()?
    };
    let mut draws = Draws {
        parts,
        uses: Uses::default(),
    };
    for (i, part) in draws.parts.iter_mut().enumerate() {
        let uses = std::mem::take(&mut part.uses);
        match i {
            0 => draws.uses = uses,
            _ => draws.uses.append(uses),
        }
    }
    Ok(draws)
}

impl<'a, 's> Collector<'a, 's> {
    fn new(job: &'s Job<'a, 's>, st: Lent<'s>, range: Range<usize>) -> Self {
        let pass = job.pass;
        let mut long = Long::take();
        long.listed.reserve(range.len());
        Self {
            job,
            st,
            first: range.start,
            out: Stretch {
                pass,
                states: pass.states.iter().map(|_| Entry::New).collect(),
                tables: vec![NONE; pass.lists.len()],
                found: Vec::with_capacity(pass.lists.len().min(range.len())),
                long,
                views: Vec::with_capacity(pass.lists.len().min(range.len())),
                meshes: Vec::new(),
                uses: Uses::default(),
            },
        }
    }

    fn run(mut self, range: Range<usize>, again: bool) -> io::Result<Stretch<'a>> {
        for (ordinal, step) in range.clone().zip(&self.job.pass.steps[range]) {
            match self.step(ordinal as u32, step) {
                Ok(()) => (),
                Err(e) if !again && out_of_memory(&e) => return Err(e),
                Err(e) => report(format_args!("a draw was left out: {e}")),
            }
        }
        Ok(self.out)
    }

    fn step(&mut self, ordinal: u32, step: &'a abi::Step) -> io::Result<()> {
        let pass = self.out.pass;
        let desc = pass.states.get(step.state as usize);
        let desc = desc.ok_or_else(|| refused!())?;
        if desc.program.is_null() && desc.topology == INLINE_CLEAR_TOPOLOGY {
            self.clear(ordinal, desc);
            return Ok(());
        }
        let corners = primitive_of(desc.topology).vertices();
        if step.instances == 0 || (step.count as usize) < corners {
            return Ok(());
        }
        let last = self.out.long.listed.last().copied();
        let before = last.map(|last| (last, &pass.steps[last.ordinal as usize]));
        let like = before.filter(|(_, old)| old.state == step.state);
        if like.is_none() && !self.state(step, desc)? {
            return Ok(());
        }
        let Entry::Known(Shared { prog, .. }) = self.out.states[step.state as usize] else {
            return Ok(());
        };
        let [view, start, len] = match like {
            Some((last, old))
                if old.lists == step.lists && (old.push == step.push || prog.push.is_empty()) =>
            {
                [last.view, last.words[0], last.words[1]]
            }
            _ => match self.uniforms(prog, step)? {
                Some(found) => found,
                None => return Ok(()),
            },
        };
        let &Job { whole, packs, .. } = self.job;
        let mesh = if whole || packs && desc.topology >= 3 && !self.starts_cleared() {
            match like {
                Some((last, old)) if numbers(old) == numbers(step) => last.mesh,
                _ => self.mesh(step, desc)?,
            }
        } else {
            NONE
        };
        // The hardware counts the instances of a mesh from zero.
        let reads = self.out.views[view as usize].shader.reads_instance_id();
        let first = if reads { step.first_instance } else { 0 };
        let variant = self.variant(like.map(|(last, _)| last.variant), step, desc, first)?;
        let place = match before {
            _ if !self.places_apart() => NONE,
            Some((last, old)) if old.dynamic == step.dynamic => last.place,
            _ => self.place(step)?,
        };
        self.out.uses.lacks_mesh |= mesh == NONE;
        self.out.long.listed.push(Listed {
            ordinal,
            variant,
            view,
            mesh,
            place,
            words: [start, len],
        });
        Ok(())
    }

    /// Whether the places of the draws are not in their states.
    fn places_apart(&self) -> bool {
        self.job.pass.steps.len() > SHORT
    }

    /// The number of the place of a draw that is somewhere else than the one before.
    fn place(&mut self, step: &abi::Step) -> io::Result<u32> {
        let numbers = self.out.pass.dynamics.get(step.dynamic as usize);
        let place = place_of(numbers.ok_or_else(|| refused!())?, self.job.targets.size);
        let places = &mut self.out.long.places;
        if places.last() != Some(&place) {
            places.push(place);
        }
        Ok(places.len() as u32 - 1)
    }

    /// The number of the state of a draw with its numbers. `last` is that of the draw
    /// before, if this one has the same state.
    fn variant(
        &mut self,
        last: Option<u32>,
        step: &abi::Step,
        desc: &abi::DrawDesc,
        first_instance: u32,
    ) -> io::Result<u32> {
        let dynamics = self.out.pass.dynamics;
        let numbers = dynamics.get(step.dynamic as usize);
        let numbers = numbers.ok_or_else(|| refused!())?;
        let with_place = !self.places_apart();
        let variants = &mut self.out.long.variants;
        let same = |v: &Variant| {
            v.state == step.state
                && v.raster.instance_id == first_instance
                && (v.dynamic == step.dynamic
                    || same_numbers(&dynamics[v.dynamic as usize], numbers, with_place))
        };
        if let Some(last) = last.filter(|&last| same(&variants[last as usize])) {
            return Ok(last);
        }
        let mut recent = variants.iter().enumerate().rev().take(RECENT);
        if let Some((number, _)) = recent.find(|(_, v)| same(v)) {
            return Ok(number as u32);
        }
        let Entry::Known(shared) = &self.out.states[step.state as usize] else {
            return Err(refused!());
        };
        let which = (step.state, step.dynamic);
        let targets = &self.job.targets;
        let mut new = Variant::of(desc, shared, targets, which, numbers);
        new.raster.instance_id = first_instance;
        if with_place {
            new.raster = place_of(numbers, targets.size).with(&new.raster);
        }
        let (depth, stencil) = (new.raster.depth, new.raster.stencil);
        let uses = &mut self.out.uses;
        uses.tests_depth |= depth.is_some() || stencil.is_some();
        uses.writes_depth |= depth.is_some_and(|depth| depth.write) || new.writes_stencil();
        variants.push(new);
        Ok(variants.len() as u32 - 1)
    }

    /// Whether a pass with several samples has had a clear already, for which
    /// it needs another way.
    fn starts_cleared(&self) -> bool {
        self.out.pass.coverage.is_some() && !self.out.uses.clears.is_empty()
    }

    fn clear(&mut self, ordinal: u32, desc: &abi::DrawDesc) {
        let color = desc.blends[0];
        let (slot, color, color_mask) = if desc.blend_count > 0 && color.enable != 0 {
            let words = match color.enable {
                abi::CLEAR_WORDS => ClearColor::words(desc.blend_constants.map(f32::to_bits)),
                _ => [color.src_rgb, color.dst_rgb, color.op_rgb, color.src_a].into(),
            };
            (Some(color.dst_a), words, color.mask & 0xf)
        } else {
            (None, ClearColor::default(), 0)
        };
        let depth = (desc.depth_write != 0).then_some(desc.depth_range[0].clamp(0.0, 1.0));
        let stencil =
            (desc.stencil_test != 0).then_some((desc.stencil.reference, desc.stencil.write_mask));
        let uses = &mut self.out.uses;
        uses.tests_depth |= depth.is_some() || stencil.is_some();
        uses.writes_depth |= depth.is_some() || stencil.is_some();
        let clear = RectClear {
            color,
            color_mask,
            scissor: Some(desc.scissor),
            depth,
            stencil,
            ..Default::default()
        };
        uses.clears.push((ordinal, slot, clear));
    }

    /// Look at the state of a draw, if it is a new one. False if there is
    /// nothing to draw with it.
    fn state(&mut self, step: &abi::Step, desc: &'a abi::DrawDesc) -> io::Result<bool> {
        let number = step.state as usize;
        match self.out.states[number] {
            Entry::New => (),
            Entry::Known(_) => return Ok(true),
            Entry::Without => return Ok(false),
        }
        self.out.states[number] = Entry::Without;
        let pass = self.out.pass;
        let sample = match pass.coverage {
            Some(all) => Some(*all.get(number).ok_or_else(|| refused!())?),
            None => None,
        };
        if sample.is_some_and(|s| s.mask == 0) {
            return Ok(false);
        }
        let counter = pass.counters.get(number).copied().flatten();
        let lists = match pass.vertices {
            [] => None,
            all => Some(all.get(number).ok_or_else(|| refused!())?),
        };
        // SAFETY: the caller lends them for the time of the call.
        let sources = unsafe { Sources::of(desc, lists)? };
        let shared = Shared::of(desc, sources, sample, counter)?;
        self.out.states[number] = Entry::Known(shared);
        Ok(true)
    }

    /// The number of the view and the words of a draw. None if its buffers or
    /// textures have failed before.
    fn uniforms(&mut self, prog: &'a VkProgram, step: &abi::Step) -> io::Result<Option<[u32; 3]>> {
        let lists = step.lists as usize;
        let known = self.out.tables.get(lists).ok_or_else(|| refused!())?;
        let found = match self.out.found.get(*known as usize) {
            Some(Some(table)) if std::ptr::eq(table.prog, prog) => *known as usize,
            // Draws with it are left out.
            Some(None) => return Ok(None),
            _ => {
                let number = self.out.found.len();
                self.out.tables[lists] = number as u32;
                self.out.found.push(None);
                self.out.found[number] = Some(self.table(prog, step.lists)?);
                number
            }
        };
        let Some(table) = &mut self.out.found[found] else {
            return Ok(None);
        };
        let from = table.words..table.words + prog.inner.program.uniform_words();
        let words = &mut self.out.long.words;
        let start = words.len();
        words.extend_from_within(from);
        let pass = self.out.pass;
        let push = pass.push.get(step.push as usize..);
        push_into(&prog.push, push.unwrap_or_default(), &mut words[start..])?;
        let (shader, map, len) = prog.inner.select_fragment_in_place(&mut words[start..]);
        words.truncate(start + len);
        let views = &mut self.out.views;
        let is = |n: u32| {
            views
                .get(n as usize)
                .is_some_and(|v| std::ptr::eq(v.shader, shader))
        };
        let known = match is(table.view) {
            true => Some(table.view),
            false => table.others.iter().copied().find(|&n| is(n)),
        };
        let view = match known {
            Some(view) => view,
            None => {
                let session = self.job.session;
                let sampled = &mut self.out.uses.sampled;
                let texture = self.st.with(|st| {
                    let (device, budget) = (&session.device, &session.budget);
                    resolve_draw_texture(device, budget, st, table.textures, sampled, map)
                })?;
                views.push(View { shader, texture });
                let view = views.len() as u32 - 1;
                match table.view {
                    NONE => table.view = view,
                    _ => table.others.push(view),
                }
                view
            }
        };
        Ok(Some([view, start as u32, len as u32]))
    }

    /// Read the buffers that the program gets with these lists.
    fn table(&mut self, prog: &'a VkProgram, number: u32) -> io::Result<Table<'a>> {
        let lists = self.out.pass.lists[number as usize];
        // SAFETY: the caller lends them for the time of the call.
        let (ubos, textures) = unsafe {
            (
                lent(lists.ubos, lists.ubo_count)?,
                lent(lists.textures, lists.texture_count)?,
            )
        };
        let start = self.out.long.words.len();
        let count = prog.inner.program.uniform_words();
        self.out.long.words.resize(start + count, 0.0);
        let words = &mut self.out.long.words[start..];
        build_uniforms(prog, ubos, &mut self.st, words)?;
        let program = &prog.inner;
        put_sizes(&program.texture_sizes, &program.samplers, textures, words);
        self.blocks(prog, ubos, start)?;
        // The last ones are there for their size only.
        let count = program.program.sampler_count().min(textures.len());
        let textures = &textures[..count];
        Ok(Table {
            prog,
            words: start,
            textures,
            view: NONE,
            others: Vec::new(),
        })
    }

    /// Say where the buffers are that the shaders read themselves.
    fn blocks(
        &mut self,
        prog: &VkProgram,
        bound: &[abi::BoundUbo],
        start: usize,
    ) -> io::Result<()> {
        let own = &prog.inner.buffers;
        if own.is_empty() {
            return Ok(());
        }
        let mut blocks = Vec::with_capacity(own.len());
        for buffer in own {
            let of = |u: &&abi::BoundUbo| (u.set, u.binding) == (buffer.set, buffer.binding);
            let part = bound.iter().find(of).ok_or_else(|| refused!())?;
            let part = abi::BoundBuffer {
                bo: part.bo,
                offset: part.offset,
                range: part.range,
            };
            let device = &self.job.session.device;
            // SAFETY: the caller keeps the buffers of the draws during the call.
            let block = self.st.with(|st| unsafe { st.block(device, part) })?;
            let stages = [buffer.vertex, buffer.fragment];
            self.out.uses.reads(&block.buffer, stages);
            blocks.push(block);
        }
        for &(word, what) in &prog.inner.buffer_words {
            let value = kernel::Block::word(&blocks, what).ok_or_else(|| refused!())?;
            let word = self.out.long.words.get_mut(start + word as usize);
            *word.ok_or_else(|| refused!())? = f32::from_bits(value);
        }
        Ok(())
    }

    /// The number of the mesh of a draw, `NONE` if it cannot have one.
    fn mesh(&mut self, step: &abi::Step, desc: &'a abi::DrawDesc) -> io::Result<u32> {
        let Entry::Known(shared) = &mut self.out.states[step.state as usize] else {
            return Ok(NONE);
        };
        let numbers = numbers(step);
        if let Some((_, mesh)) = shared.last.filter(|(last, _)| *last == numbers) {
            return Ok(mesh);
        }
        let near = match &shared.base {
            Some(base) => mesh_like(&mut self.st, base, desc, shared.sources.vbs, step)?,
            None => None,
        };
        let mesh = if let Some(mesh) = near {
            Mesh {
                mesh,
                coverage: None,
            }
        } else {
            // The first draw may cover all of a picture that would be read back,
            // or tell which part of it is drawn at all. To find that out takes a
            // look at the vertices, which pays for a few of a flat drawing.
            let covers = self.job.packs
                && self.out.pass.coverage.is_none()
                && desc.topology >= 3
                && self.first == 0
                && self.out.long.listed.is_empty()
                && self.job.targets.colors[0].load_op == abi::LOAD_OP_LOAD
                && step.count <= 96
                && shared.prog.inner.program.affine_pos2d().is_some();
            let (device, id) = (&self.job.session.device, self.out.pass.desc.submit_id);
            let whole = Drawn::new(desc, step, shared.sources);
            let (st, prog) = (&mut self.st, shared.prog);
            let found = st.with(|st| build_or_get_mesh(st, device, id, prog, &whole, covers))?;
            let Some((mesh, coverage)) = found else {
                return Ok(NONE);
            };
            if shared.base.is_none() && mesh.is_direct() && step.instances == 1 {
                let vertex = match desc.ib_bo.is_null() {
                    true => i64::from(step.first),
                    false => i64::from(step.vertex_offset) + i64::from(mesh.first_index()),
                };
                shared.base = Some(Base {
                    mesh: mesh.clone(),
                    vertex,
                });
            }
            Mesh { mesh, coverage }
        };
        self.out.meshes.push(mesh);
        let number = self.out.meshes.len() as u32 - 1;
        shared.last = Some((numbers, number));
        Ok(number)
    }
}

impl Stretch<'_> {
    fn prepared(&self, draw: &Listed) -> PreparedDraw<'_> {
        let step = &self.pass.steps[draw.ordinal as usize];
        let variant = &self.long.variants[draw.variant as usize];
        let Entry::Known(shared) = &self.states[variant.state as usize] else {
            unreachable!("a draw has its state");
        };
        let view = &self.views[draw.view as usize];
        let mesh = self.meshes.get(draw.mesh as usize);
        let [start, len] = draw.words.map(|n| n as usize);
        PreparedDraw {
            ordinal: draw.ordinal,
            step,
            desc: &self.pass.states[variant.state as usize],
            shader: view.shader,
            uniforms: &self.long.words[start..start + len],
            texture: view.texture.as_ref(),
            variant,
            place: self.long.places.get(draw.place as usize),
            mesh: mesh.map(|m| &*m.mesh),
            coverage: mesh.and_then(|m| m.coverage.as_ref()),
            shared,
        }
    }
}

/// The draws of a pass for the encoder that takes one after the other.
pub(super) struct Sequence<'d> {
    parts: &'d [Stretch<'d>],
    /// One in front of them that reads every pixel of the earlier picture, so that the store
    /// keeps those that no draw touches.
    first: Option<&'d ListDraw<'d>>,
    /// Whether the pass has several targets or samples.
    routed: bool,
}

impl Calls for Sequence<'_> {
    fn count(&self) -> usize {
        let draws = self.parts.iter().map(|part| part.long.listed.len());
        usize::from(self.first.is_some()) + draws.sum::<usize>()
    }

    fn range(&self, range: Range<usize>) -> impl Iterator<Item = Call<'_>> {
        let first = self.first.filter(|_| range.start == 0 && range.end != 0);
        let behind = usize::from(self.first.is_some());
        let [from, to] = [range.start, range.end].map(|n| n.saturating_sub(behind));
        let mut before = 0;
        let draws = self.parts.iter().flat_map(move |part| {
            let all = &part.long.listed[..];
            let [from, to] = [from, to].map(|n| n.saturating_sub(before).min(all.len()));
            before += all.len();
            all[from..to].iter().map(move |draw| part.prepared(draw))
        });
        let routed = self.routed;
        let draws = draws.filter_map(move |draw| draw.call(routed));
        first.map(Call::new).into_iter().chain(draws)
    }
}

impl Draws<'_> {
    pub fn len(&self) -> usize {
        self.parts.iter().map(|part| part.long.listed.len()).sum()
    }

    /// The draws in front of the step with this number.
    pub fn in_front(&self, ordinal: u32) -> usize {
        let in_front = |part: &Stretch<'_>| {
            let draws = &part.long.listed;
            draws.partition_point(|draw| draw.ordinal < ordinal)
        };
        self.parts.iter().map(in_front).sum()
    }

    /// Where the samples of some draws are counted.
    pub fn counters(&self) -> Vec<&Occlusion> {
        let mut all: Vec<&Occlusion> = Vec::new();
        for state in self.parts.iter().flat_map(|part| &part.states) {
            if let Entry::Known(Shared {
                counter: Some(counter),
                ..
            }) = state
                && !all.iter().any(|known| known.address() == counter.address())
            {
                all.push(counter);
            }
        }
        all
    }

    /// All of them in their order, behind `first`. None if some cannot be drawn so.
    pub fn sequence<'d>(
        &'d self,
        first: Option<&'d ListDraw<'d>>,
        routed: bool,
    ) -> Option<Sequence<'d>> {
        (!self.uses.lacks_mesh).then_some(Sequence {
            parts: &self.parts,
            first,
            routed,
        })
    }

    pub fn iter(&self) -> impl Iterator<Item = PreparedDraw<'_>> {
        let parts = self.parts.iter();
        parts.flat_map(|part| part.long.listed.iter().map(|draw| part.prepared(draw)))
    }

    pub fn prepared(&self) -> Vec<PreparedDraw<'_>> {
        let mut all = Vec::with_capacity(self.len());
        all.extend(self.iter());
        all
    }
}

fn read_bound(bound: &abi::BoundUbo, out: &mut [u8], st: &mut Lent<'_>) -> io::Result<()> {
    let len = out
        .len()
        .min(usize::try_from(bound.range).unwrap_or(usize::MAX));
    if bound.bo.is_null() || !bound.bo.cast::<Buffer>().is_aligned() {
        return Err(refused!());
    }
    // SAFETY: caller keeps BO live during submission.
    let bo = unsafe { &*bound.bo.cast::<Buffer>() };
    let len = len.min(bo.size().saturating_sub(bound.offset) as usize);
    if len != 0 {
        st.read_uniforms(bo, bound.offset, &mut out[..len])?;
    }
    Ok(())
}

/// The words of a program that come from uniform buffers. Those of the push
/// constants stay as they are.
fn build_uniforms(
    prog: &VkProgram,
    ubos: &[abi::BoundUbo],
    st: &mut Lent<'_>,
    words: &mut [f32],
) -> io::Result<()> {
    // Read each buffer once, up to the last byte that the program needs.
    // Most programs need little enough for the stack.
    let total: usize = prog.ubos.iter().map(|ubo| ubo.bytes).sum();
    if total == 0 {
        return Ok(());
    }
    let mut small = [0u8; 512];
    let mut large = Vec::new();
    let bytes = if total <= small.len() {
        &mut small[..total]
    } else {
        large = st.take_scratch();
        large.clear();
        large.resize(total, 0);
        &mut large[..]
    };
    let mut starts = [0usize; abi::MAX_UBOS];
    let mut at = 0;
    let mut read = Ok(());
    for (ubo, start) in prog.ubos.iter().zip(&mut starts) {
        *start = at;
        if ubo.bytes == 0 {
            continue;
        }
        let of = |u: &&abi::BoundUbo| (u.set, u.binding) == ubo.place;
        read = match ubos.iter().find(of) {
            Some(bound) => read_bound(bound, &mut bytes[at..at + ubo.bytes], st),
            None => Err(refused!()),
        };
        if read.is_err() {
            break;
        }
        at += ubo.bytes;
    }
    if read.is_ok() {
        // The copies are in the order of their buffers.
        let mut i = 0;
        for copy in &prog.inner.uniform_copies {
            let place = (copy.set, copy.binding);
            if copy.set == PUSH_SET {
                continue;
            }
            if prog.ubos[i].place != place {
                let of = |ubo: &UboUse| ubo.place == place;
                i = prog.ubos.iter().position(of).expect("a buffer per copy");
            }
            let from = starts[i] + copy.src_word as usize * 4;
            let to = copy.dst_word as usize;
            let len = copy.words as usize;
            let words = words.get_mut(to..to + len).ok_or_else(|| refused!())?;
            let (values, _) = bytes[from..from + len * 4].as_chunks::<4>();
            for (word, &value) in words.iter_mut().zip(values) {
                *word = f32::from_bits(u32::from_le_bytes(value));
            }
        }
    }
    if total > small.len() {
        st.put_scratch(large);
    }
    read
}

/// The sizes of textures that a shader asks for.
pub(super) fn put_sizes(
    sizes: &[SpirvTextureSize],
    samplers: &[SpirvSampler],
    textures: &[abi::BoundTexture],
    uniforms: &mut [f32],
) {
    for size in sizes {
        let image = |s: &SpirvSampler| (s.img_set, s.img_binding);
        let slot = samplers
            .iter()
            .position(|s| image(s) == (size.img_set, size.img_binding));
        let found = slot.and_then(|slot| Some((samplers[slot].kind, textures.get(slot)?)));
        let Some((kind, t)) = found else {
            continue;
        };
        // All samples and sides are layers of their own for the texture unit.
        let in_one = match kind {
            SamplerKind::CubeArray | SamplerKind::CubeArrayShadow => 6,
            SamplerKind::Tex2DMSArray => 4,
            _ => 1,
        };
        let dims = match size.levels {
            true => [t.mip_count; 3],
            false => [t.width, t.height, (t.layer_count / in_one).max(1)],
        };
        let to = uniforms.iter_mut().skip(size.dst_word as usize);
        for (to, dim) in to.zip(dims).take(size.components.into()) {
            *to = f32::from_bits(dim);
        }
    }
}

/// The smallest and the largest index.
pub(super) fn index_range(kind: IndexType, bytes: &[u8]) -> Option<(usize, usize)> {
    let of = |(lo, hi): (u32, u32)| (lo as usize, hi as usize);
    let ends = |(lo, hi): (u32, u32), v: u32| (lo.min(v), hi.max(v));
    let start = (u32::MAX, 0);
    match kind {
        IndexType::U8 => {
            let (mut lo, mut hi) = (u8::MAX, 0);
            for &v in bytes {
                (lo, hi) = (lo.min(v), hi.max(v));
            }
            Some((usize::from(lo), usize::from(hi)))
        }
        IndexType::U16 => {
            let (mut lo, mut hi) = (u16::MAX, 0);
            for &v in bytes.as_chunks::<2>().0 {
                let v = u16::from_le_bytes(v);
                (lo, hi) = (lo.min(v), hi.max(v));
            }
            Some((usize::from(lo), usize::from(hi)))
        }
        IndexType::U32 => {
            let words = bytes.as_chunks::<4>().0.iter();
            Some(of(words.fold(start, |r, &v| ends(r, u32::from_le_bytes(v)))))
        }
        IndexType::None => None,
    }
}

/// Vertices of a direct mesh whose indices have this width.
pub(super) fn most_vertices(kind: IndexType) -> usize {
    match kind {
        IndexType::U8 => usize::from(u8::MAX) + 1,
        IndexType::U16 => usize::from(u16::MAX),
        IndexType::U32 | IndexType::None => 6 * g31_linux::MAX_MESH_PASS_TRIANGLES,
    }
}

/// Which vertices and indices of the buffers of another draw a draw reads.
#[derive(Debug, PartialEq, Eq)]
struct Part {
    /// Vertices from the first one of the other draw to the first one here.
    by: i32,
    vertices: usize,
    /// The number of the first vertex in the indices, and where these start.
    first: u32,
    at: u64,
    indices: usize,
}

/// The draw has the state of one that starts at `vertex` and whose indices are
/// of this `kind`, in a buffer of `size` bytes. `range` finds the ends of them.
/// None if the draw takes a closer look.
fn part_of(
    desc: &abi::DrawDesc,
    vbs: &[abi::BoundVb],
    step: &abi::Step,
    vertex: i64,
    kind: IndexType,
    size: u64,
    range: impl FnOnce(u64, usize) -> io::Result<Option<(usize, usize)>>,
) -> io::Result<Option<Part>> {
    let corners = primitive_of(desc.topology).vertices();
    if step.instances != 1 {
        return Ok(None);
    }
    let count = step.count as usize;
    let (vertices, start, first, at, indices) = if !desc.ib_bo.is_null() {
        let width = kind.byte_width();
        let count = count / corners * corners;
        let at = desc.ib_offset + u64::from(step.first) * width as u64;
        let len = count * width;
        if count == 0 || at + len as u64 > desc.ib_end.min(size) {
            return Ok(None);
        }
        let Some((lo, hi)) = range(at, len)? else {
            return Ok(None);
        };
        let first = lo.min((hi + 1).saturating_sub(corners));
        let vertices = (hi - first + 1).max(corners);
        if vertices > most_vertices(kind) || GeneralMesh::is_sparse(hi - lo + 1, count, 1) {
            return Ok(None);
        }
        let start = i64::from(step.vertex_offset) + first as i64;
        (vertices, start, first as u32, at, count)
    } else if matches!(desc.topology, 2 | 4 | 5) {
        let indices = corners * (count + 1).saturating_sub(corners);
        if count > ASSEMBLED_VERTICES {
            return Ok(None);
        }
        (count, i64::from(step.first), 0, 0, indices)
    } else {
        let vertices = count / corners * corners;
        if vertices > most_vertices(IndexType::None) {
            return Ok(None);
        }
        (vertices, i64::from(step.first), 0, 0, 0)
    };
    if vertices == 0 || start < 0 {
        return Ok(None);
    }
    // A vertex at the very end of its buffer can be shorter than the others.
    let end = |vb: &abi::BoundVb| {
        let bytes = (start + vertices as i64).checked_mul(vb.stride.into())?;
        vb.offset.checked_add_signed(bytes)
    };
    if !vbs
        .iter()
        .all(|vb| end(vb).is_some_and(|end| end <= vb.end))
    {
        return Ok(None);
    }
    Ok(i32::try_from(start - vertex).ok().map(|by| Part {
        by,
        vertices,
        first,
        at,
        indices,
    }))
}

/// The mesh of a draw that has the state of the draw of `base`. None if that
/// takes a closer look.
fn mesh_like(
    st: &mut Lent<'_>,
    base: &Base,
    desc: &abi::DrawDesc,
    vbs: &[abi::BoundVb],
    step: &abi::Step,
) -> io::Result<Option<Arc<GeneralMesh>>> {
    let kind = base.mesh.index_type();
    // SAFETY: the mesh of `base` has the same buffer with indices, if there is
    // one, and the caller keeps it.
    let buffer = unsafe { desc.ib_bo.cast::<Buffer>().as_ref() };
    let size = buffer.map_or(0, Buffer::size);
    let range = |at, len| {
        let buffer = buffer.ok_or_else(|| refused!())?;
        let read = &mut |bo: &Buffer, at, out: &mut [u8]| st.read(bo, at, out);
        let bytes = InlineBuf::read_with(read, buffer, at, len)?;
        Ok(index_range(kind, bytes.as_slice()))
    };
    let Some(part) = part_of(desc, vbs, step, base.vertex, kind, size, range)? else {
        return Ok(None);
    };
    let Part {
        by,
        vertices,
        first,
        at,
        indices,
    } = part;
    let part = g31_linux::MeshPart {
        primitive: base.mesh.primitive(),
        by,
        vertices,
        indices: (indices != 0).then_some(g31_linux::PartIndices {
            offset: at,
            count: indices,
            first,
        }),
    };
    Ok(GeneralMesh::shifted(&base.mesh, part).map(Arc::new))
}

#[cfg(test)]
mod tests;
