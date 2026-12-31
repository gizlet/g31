//! One nonindexed opaque triangle for the JM graphics path. Communicate
//! input positions and color through attribute and push data, with reusable
//! executable code. Each draw owns fresh tiler context, heap and writebacks.
pub mod list;
pub mod native;
use crate::{
    CLEAR_BYTES, ClearPass, Color, Error, JobType, Layout, Samples, Surface, Target, Tiler, double,
    end, isa, single, word,
};

/// Order in the backing plane. Tile storage and shader results stay RGBA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreOrder {
    Rgba,
    Bgra,
}

/// Tile sample count and color writeback are independent on v7. Depth
/// and stencil always retain every sample of the selected tile pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SampleMode {
    #[default]
    Single,
    Layered4,
    Resolve4,
}
impl SampleMode {
    pub const fn samples(self) -> Samples {
        match self {
            Self::Single => Samples::One,
            Self::Layered4 | Self::Resolve4 => Samples::Four,
        }
    }
    pub const fn resolve(self) -> bool {
        matches!(self, Self::Resolve4)
    }
    pub const fn color_planes(self) -> u32 {
        if matches!(self, Self::Layered4) { 4 } else { 1 }
    }
    fn color_bytes(self, triangle: &Triangle) -> Result<u64, Error> {
        u64::from(triangle.stride)
            .checked_mul(u64::from(triangle.size[1]))
            .and_then(|size| size.checked_mul(u64::from(self.color_planes())))
            .ok_or(Error::InvalidAddress)
    }

    /// Check the tiler context of a fresh draw or the head of a chain.
    /// Writeback mode itself is in the separate fragment descriptor.
    pub fn validate_geometry(self, b: &[u8; GEOMETRY_BYTES]) -> Result<(), Error> {
        if sample_pattern(b) != self.samples().pattern() {
            return Err(Error::InvalidSamples);
        }
        Ok(())
    }
}

pub(crate) fn sample_pattern(b: &[u8; GEOMETRY_BYTES]) -> u32 {
    (u32::from_le_bytes(b[CONTEXT + 8..CONTEXT + 12].try_into().unwrap()) >> 13) & 7
}

/// Geometry image layout. Vertex and tiler headers, then aligned descriptors
/// and the per-draw input/output area. The trailing tiler allocation includes
/// the heap descriptor at CONTEXT + 192.
pub const CLIP_BUFFERS: usize = 2112;
/// Three vertices of up to three interleaved RGBA32F attributes, followed
/// by one 8-byte attribute descriptor per active index. The input buffer
/// descriptor stays at 768 and retains its zero terminator.
pub const EXTENDED_VERTICES: usize = 2240;
pub const EXTENDED_INPUT: usize = EXTENDED_VERTICES + 3 * 3 * 16;
pub const GEOMETRY_BYTES: usize = 2432;
const _: () = assert!(
    EXTENDED_INPUT + 3 * 8 <= GEOMETRY_BYTES
        && EXTENDED_VERTICES.is_multiple_of(64)
        && GEOMETRY_BYTES.is_multiple_of(64)
);
pub const VS_PUSH: usize = 1344;
pub const FS_PUSH: usize = 1600;
pub const VARYING_BUFFERS: usize = 1856;
/// With a VS point size output, the buffer table is always at
/// CLIP_BUFFERS. Reuse its former 64-byte slot for the R16F values.
pub const POINT_SIZE: usize = VARYING_BUFFERS;
pub const VARYING_DATA: usize = 1920;
pub const TILER_JOB: usize = 192;
pub const POSITIONS: usize = 1024;
pub const CONTEXT: usize = 1088;
/// Size and alignment of one lazily backed Panfrost heap granule.
pub const HEAP_BYTES: u32 = 2 << 20;
/// A batch can reserve at most 32 granules in the 32-bit GPU VA space.
pub const MAX_HEAP_BYTES: u32 = 32 * HEAP_BYTES;
pub const VS: usize = 448;
pub const FS: usize = 512;
pub const TLS: usize = 640;
/// Linked programs move all pushes into VS_PUSH and FS_PUSH, freeing
/// the old fixed-color slot for an aligned TLS descriptor on MRT draws.
pub const MRT_TLS: usize = COLOR;
const VIEWPORT: usize = 704;
const INPUT_BUFFER: usize = 768;
const OUTPUT_BUFFER: usize = 800;
const INPUT: usize = 832;
const OUTPUT: usize = 840;
const VIEW: usize = 864;
const COLOR: usize = 896;
const VERTICES: usize = 960;

#[derive(Debug, Clone, Copy)]
pub struct Addresses {
    pub geometry: u64,
    pub fragment: u64,
    pub code: u64,
    pub heap: u64,
    pub target: u64,
}

#[derive(Debug)]
pub struct Jobs<C = [u8; isa::GRAPHICS_CODE_BYTES]> {
    pub geometry: [u8; GEOMETRY_BYTES],
    pub fragment: [u8; CLEAR_BYTES],
    pub code: C,
}

pub fn bind_point_size_in_place(b: &mut [u8; GEOMETRY_BYTES], gpu: u64) -> Result<(), Error> {
    end(gpu, GEOMETRY_BYTES as u64, 64)?;
    let addr = |offset: usize| gpu + offset as u64;
    let streams = usize::from(u16::from_le_bytes([b[526], b[527]]));
    let slot = streams + 1;
    if streams > 5 || usize::from(u16::from_le_bytes([b[462], b[463]])) != slot {
        return Err(Error::InvalidTarget);
    }
    // The last attributes overlap part of the fixed shader's legacy
    // viewport words. Only a linked VS with its own push bank is safe.
    if b[112..120] != addr(VS_PUSH).to_le_bytes()
        || b[120..128] != addr(VS).to_le_bytes()
        || b[152..160] != addr(OUTPUT).to_le_bytes()
    {
        return Err(Error::InvalidAddress);
    }
    let old = u64::from_le_bytes(b[144..152].try_into().unwrap());
    let source = if streams == 0 && old == addr(OUTPUT_BUFFER) {
        OUTPUT_BUFFER
    } else if (1..=2).contains(&streams) && old == addr(VARYING_BUFFERS) {
        VARYING_BUFFERS
    } else if streams != 0 && old == addr(CLIP_BUFFERS) {
        CLIP_BUFFERS
    } else {
        return Err(Error::InvalidAddress);
    };
    if streams != 0 && b[400..408] != old.to_le_bytes() {
        return Err(Error::InvalidAddress);
    }
    b.copy_within(source..source + slot * 16, CLIP_BUFFERS);
    b[POINT_SIZE..VARYING_DATA].fill(0);
    let output = CLIP_BUFFERS + 16 * slot;
    b[output..output + 32].fill(0);
    double(b, output, addr(POINT_SIZE) | 1);
    word(b, output + 8, 2);
    word(b, output + 12, 6);
    double(b, OUTPUT + 8 * slot, (199 << 22) | slot as u64);
    b[462..464].copy_from_slice(&((slot + 1) as u16).to_le_bytes());
    double(b, 144, addr(CLIP_BUFFERS));
    if streams != 0 {
        double(b, 400, addr(CLIP_BUFFERS));
    }
    Ok(())
}

pub fn bind_smooth_streams_in_place(
    b: &mut [u8; GEOMETRY_BYTES],
    gpu: u64,
    streams: usize,
) -> Result<(), Error> {
    if !(1..=2).contains(&streams) {
        return Err(Error::InvalidTarget);
    }
    bind_streams_in_place(b, gpu, streams, VARYING_BUFFERS)
}

/// The bits of `words` name the streams that have 32-bit words, no floats.
pub fn bind_general_streams_in_place(
    b: &mut [u8; GEOMETRY_BYTES],
    gpu: u64,
    streams: usize,
    words: u16,
) -> Result<(), Error> {
    if !(1..=6).contains(&streams) {
        return Err(Error::InvalidTarget);
    }
    let table = if streams >= 3 {
        CLIP_BUFFERS
    } else {
        VARYING_BUFFERS
    };
    bind_streams_in_place(b, gpu, streams, table)?;
    for slot in (0..streams).filter(|i| words >> i & 1 != 0).map(|i| i + 1) {
        word(b, OUTPUT + 8 * slot, output_format(true) | slot as u32);
    }
    Ok(())
}

/// What the numbers of a varying are in memory. A register always has 32 bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Numbers {
    #[default]
    Floats,
    /// Floats of 16 bits.
    Halves,
    /// Whatever a flat varying has.
    Words,
}

/// A vector that a vertex shader stores for the fragment shader.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Varying {
    pub numbers: Numbers,
    pub lanes: u8,
    /// Bytes from the first one of the same vertex to this one.
    pub offset: u16,
}
impl Varying {
    /// How much memory it takes. Each one starts at a multiple of four bytes.
    pub const fn bytes(self) -> usize {
        let number = match self.numbers {
            Numbers::Halves => 2,
            Numbers::Floats | Numbers::Words => 4,
        };
        (number * self.lanes as usize).next_multiple_of(4)
    }

    /// The first word of its descriptor, but for the number of the buffer.
    pub const fn format(self) -> u32 {
        let first = match self.numbers {
            Numbers::Floats => 159,
            Numbers::Halves => 191,
            Numbers::Words => 125,
        };
        // A lane that is not there is 0, or 1 for the last one.
        let order = if self.lanes == 4 { 0 } else { 16 };
        (first + 8 * self.lanes as u32) << 22 | order << 10
    }
}

/// The format of a varying in the encoders that give it four lanes in any case.
pub const fn output_format(words: bool) -> u32 {
    let numbers = if words {
        Numbers::Words
    } else {
        Numbers::Floats
    };
    let varying = Varying {
        numbers,
        lanes: 4,
        offset: 0,
    };
    varying.format()
}

pub fn apply_discard_in_place(b: &mut [u8; GEOMETRY_BYTES]) {
    crate::raster::late_fragment(b, true);
}

pub fn bind_clip_streams_in_place(
    b: &mut [u8; GEOMETRY_BYTES],
    gpu: u64,
    streams: usize,
) -> Result<(), Error> {
    if !(1..=3).contains(&streams) {
        return Err(Error::InvalidTarget);
    }
    bind_streams_in_place(b, gpu, streams, CLIP_BUFFERS)?;
    crate::raster::late_fragment(b, true);
    Ok(())
}

fn bind_streams_in_place(
    b: &mut [u8; GEOMETRY_BYTES],
    gpu: u64,
    streams: usize,
    table: usize,
) -> Result<(), Error> {
    end(gpu, GEOMETRY_BYTES as u64, 64)?;
    let addr = |at: usize| gpu + at as u64;
    if b[152..160] != addr(OUTPUT).to_le_bytes() {
        return Err(Error::InvalidAddress);
    }
    b[VS + 14..VS + 16].copy_from_slice(&(streams as u16 + 1).to_le_bytes());
    word(b, FS + 12, (streams as u32) << 16);
    double(b, 144, addr(table));
    double(b, 400, addr(table));
    double(b, 408, addr(OUTPUT + 8));
    b[table..table + (streams + 2) * 16].fill(0);
    b.copy_within(OUTPUT_BUFFER..OUTPUT_BUFFER + 16, table);
    for i in 0..streams {
        let slot = i + 1;
        let base = table + slot * 16;
        word(b, OUTPUT + 8 * slot, output_format(false) | slot as u32);
        word(b, OUTPUT + 8 * slot + 4, 0);
        let data_off = if streams <= 3 {
            VARYING_DATA + 64 * i
        } else {
            VARYING_DATA + 48 * (i % 4)
        };
        double(b, base, addr(data_off) | 1);
        word(b, base + 8, 16);
        word(b, base + 12, 48);
    }
    Ok(())
}

impl<C> Jobs<C> {
    /// Append a VS-only R16F output after position and the ordinary
    /// interpolants. Reserve it even when the current topology ignores
    /// point size. The fragment attribute count stays unchanged.
    pub fn bind_point_size(&mut self, gpu: u64) -> Result<(), Error> {
        bind_point_size_in_place(&mut self.geometry, gpu)
    }

    /// Ordinary smooth vertex outputs (UV and optionally RGBA). Unlike
    /// clip distances they do not introduce a fragment discard.
    pub fn bind_smooth_streams(&mut self, gpu: u64, streams: usize) -> Result<(), Error> {
        bind_smooth_streams_in_place(&mut self.geometry, gpu, streams)
    }

    /// General smooth vertex outputs (`1..=3` vec4 streams). Three streams use
    /// `CLIP_BUFFERS` (disjoint from `EXTENDED_VERTICES` for <= 3 attributes).
    pub fn bind_general_streams(&mut self, gpu: u64, streams: usize) -> Result<(), Error> {
        bind_general_streams_in_place(&mut self.geometry, gpu, streams, 0)
    }

    /// Up to two additional f32 vec4 streams carry eight user clip
    /// distances. Vertex slot 0 remains the mandatory SNAP4 position.
    /// The fragment table starts at vertex slot 1.
    pub fn bind_clip_streams(&mut self, gpu: u64, streams: usize) -> Result<(), Error> {
        bind_clip_streams_in_place(&mut self.geometry, gpu, streams)
    }

    /// A fragment discard changes coverage even without a varying table.
    pub fn apply_discard(&mut self) {
        crate::raster::late_fragment(&mut self.geometry, true);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Triangle {
    pub size: [u32; 2],
    pub stride: u32,
    /// Fixed shaders expect normalized XY. A linked shader instead receives
    /// the finite attribute pair in object space before its transforms.
    pub points: [[f32; 2]; 3],
    pub color: [u8; 4],
    pub clear: [u8; 4],
}

fn validate(
    a: Addresses,
    target_bytes: u64,
    code_bytes: u64,
    heap_bytes: u32,
) -> Result<(), Error> {
    if !(HEAP_BYTES..=MAX_HEAP_BYTES).contains(&heap_bytes)
        || !heap_bytes.is_multiple_of(HEAP_BYTES)
    {
        return Err(Error::InvalidTiler);
    }
    let regions = [
        (a.geometry, GEOMETRY_BYTES as u64, 64),
        (a.fragment, CLEAR_BYTES as u64, 64),
        (a.code, code_bytes, 16),
        (a.heap, u64::from(heap_bytes), u64::from(HEAP_BYTES)),
        (a.target, target_bytes, 64),
    ];
    for (i, &(gpu, len, alignment)) in regions.iter().enumerate() {
        let last = end(gpu, len, alignment)?;
        if regions[..i]
            .iter()
            .any(|&(start, n, _)| start < last && gpu < start + n)
        {
            return Err(Error::Overlap);
        }
    }
    if a.code >> 24 != (a.code + code_bytes - 1) >> 24 {
        return Err(Error::InvalidAddress);
    }
    Ok(())
}

fn vec4(b: &mut [u8], at: usize, values: [f32; 4]) {
    for (i, x) in values.into_iter().enumerate() {
        word(b, at + i * 4, x.to_bits());
    }
}

/// Expand a fresh position-only fetch into an interleaved array. The
/// original points reside in VERTICES. Keep those XY values unchanged.
pub(crate) fn bind_vertex_inputs(
    b: &mut [u8; GEOMETRY_BYTES],
    z: [f32; 3],
    w: [f32; 3],
    uv: Option<[[f32; 2]; 3]>,
    colors: Option<[[f32; 4]; 3]>,
) -> Result<(), Error> {
    let gpu = u64::from_le_bytes(b[128..136].try_into().unwrap())
        .checked_sub(INPUT_BUFFER as u64)
        .ok_or(Error::InvalidAddress)?;
    end(gpu, GEOMETRY_BYTES as u64, 64)?;
    if b[136..144] != (gpu + INPUT as u64).to_le_bytes()
        || b[INPUT_BUFFER..INPUT_BUFFER + 8] != ((gpu + VERTICES as u64) | 1).to_le_bytes()
    {
        return Err(Error::InvalidAddress);
    }
    let count = 1 + usize::from(uv.is_some()) + usize::from(colors.is_some());
    let stride = count * 16;
    for (i, depth) in z.into_iter().enumerate() {
        let at = EXTENDED_VERTICES + i * stride;
        let old = VERTICES + i * 16;
        b.copy_within(old..old + 8, at);
        word(b, at + 8, depth.to_bits());
        // W belongs to the input, prior to the MVP and perspective divide.
        word(b, at + 12, w[i].to_bits());
        if let Some(tex) = uv {
            vec4(b, at + 16, [tex[i][0], tex[i][1], 0.0, 1.0]);
        }
        if let Some(rgba) = colors {
            vec4(b, at + 32, rgba[i]);
        }
    }
    for i in 0..count {
        // All reads address buffer 0, with a distinct signed byte offset.
        word(b, EXTENDED_INPUT + i * 8, (191 << 22) | (1 << 9));
        word(b, EXTENDED_INPUT + i * 8 + 4, (i * 16) as u32);
    }
    double(b, INPUT_BUFFER, (gpu + EXTENDED_VERTICES as u64) | 1);
    word(b, INPUT_BUFFER + 8, stride as u32);
    word(b, INPUT_BUFFER + 12, (3 * stride) as u32);
    double(b, 136, gpu + EXTENDED_INPUT as u64);
    b[VS + 12..VS + 14].copy_from_slice(&(count as u16).to_le_bytes());
    Ok(())
}

impl Triangle {
    /// Submit geometry on JS1, then submit fragment on JS0 with the
    /// geometry completion point as input. Both chains retain their
    /// reachable descriptors, shader BO and the private HEAP | NOEXEC BO.
    pub fn encode(&self, a: Addresses, tiler_features: u64) -> Result<Jobs, Error> {
        self.encode_with_samples(a, tiler_features, SampleMode::Single)
    }
    pub fn encode_with_samples(
        &self,
        a: Addresses,
        tiler_features: u64,
        mode: SampleMode,
    ) -> Result<Jobs, Error> {
        if self
            .points
            .iter()
            .flatten()
            .any(|x| !(-1.0..=1.0).contains(x))
        {
            return Err(Error::InvalidExtent);
        }
        self.encode_with_order(a, tiler_features, StoreOrder::Rgba, mode, HEAP_BYTES)
    }
    fn encode_with_order(
        &self,
        a: Addresses,
        tiler_features: u64,
        order: StoreOrder,
        mode: SampleMode,
        heap_bytes: u32,
    ) -> Result<Jobs, Error> {
        let [w, h] = self.size;
        if self.points.iter().flatten().any(|x| !x.is_finite()) {
            return Err(Error::InvalidExtent);
        }
        let mut fragment = [0; CLEAR_BYTES];
        let target_bytes = mode.color_bytes(self)?;
        validate(a, target_bytes, isa::GRAPHICS_CODE_BYTES as u64, heap_bytes)?;
        let addr = |offset: usize| a.geometry + offset as u64;
        let color = Target {
            surface: Surface {
                gpu: a.target,
                bytes: target_bytes,
                layout: Layout::Linear { pitch: self.stride },
            },
            clear: match order {
                StoreOrder::Rgba => Color::Rgba8(self.clear),
                StoreOrder::Bgra => Color::Bgra8(self.clear),
            },
            resolve: mode.resolve(),
        };
        ClearPass {
            extent: self.size,
            samples: mode.samples(),
            colors: &[color],
            depth: None,
        }
        .encode_for_tiler(a.fragment, addr(CONTEXT), &mut fragment)?;
        let mut g = [0; GEOMETRY_BYTES];
        let b = &mut g[..];
        // Vertex → tiler. Single instance with three independent vertices.
        single(JobType::Vertex, b);
        double(b, 24, addr(TILER_JOB));
        word(b, 32, 2);
        word(b, 36, 0x2800_0000); // split=2, group Z at bit 32
        word(b, 40, 5 << 26);
        word(b, 64, 3);
        for (field, offset) in [
            (112, VIEW),
            (120, VS),
            (128, INPUT_BUFFER),
            (136, INPUT),
            (144, OUTPUT_BUFFER),
            (152, OUTPUT),
            (176, TLS),
        ] {
            double(b, field, addr(offset));
        }
        let t = &mut b[TILER_JOB..VS];
        word(t, 16, 2 << 16 | (JobType::Tiler as u32) << 1 | 1);
        word(t, 20, 1);
        word(t, 32, 2);
        word(t, 36, 0x2800_0000);
        // TRIANGLES, no index buffer, first provoking vertex, both Z culls.
        word(t, 40, 8 | (7 << 15) | (6 << 26));
        word(t, 52, 2);
        word(t, 64, 1.0f32.to_bits());
        double(t, 72, addr(CONTEXT));
        word(t, 128, 3);
        for (field, offset) in [
            (144, POSITIONS),
            (176, COLOR),
            (184, FS),
            (224, VIEWPORT),
            (240, TLS),
        ] {
            double(t, field, addr(offset));
        }

        double(b, VS, a.code);
        word(b, VS + 12, 0x0001_0001); // one input attribute, one output varying
        word(b, VS + 16, 2 << 12);
        word(b, VS + 48, (3 << 13) | (2 << 15)); // vertex/instance ID and two uniform pairs
        double(b, FS, a.code + isa::FRAGMENT_ENTRY as u64);
        word(b, FS + 16, crate::raster::FIXED_FRAGMENT);
        let msaa = u32::from(mode.samples() == Samples::Four) << 16;
        word(
            b,
            FS + 32,
            crate::raster::CLIP_DEPTH | (7 << 24) | msaa | 0xffff,
        );
        word(b, FS + 48, (1 << 7) | (2 << 15)); // coverage and two uniform pairs
        // Replace all channels: source + source * zero. Fixed opaque
        // conversion of four f32 channels into RGBA8 tile-buffer format.
        word(b, FS + 64, (1 << 9) | (1 << 11));
        word(b, FS + 68, 0xf012_2122);
        word(b, FS + 72, 1 | (3 << 3));
        word(b, FS + 76, (237 << 12) | (1 << 24));
        word(b, TLS + 4, 31);
        vec4(
            b,
            VIEWPORT,
            [
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::INFINITY,
                f32::INFINITY,
            ],
        );
        word(b, VIEWPORT + 20, 1.0f32.to_bits());
        word(b, VIEWPORT + 28, (w - 1) | ((h - 1) << 16));

        // Type 1D, FP32 vec4, 16-byte stride. Each table has a zeroed
        // terminator descriptor to prevent prefetch past the allocation.
        for (buffer, offset) in [(INPUT_BUFFER, VERTICES), (OUTPUT_BUFFER, POSITIONS)] {
            double(b, buffer, addr(offset) | 1);
            word(b, buffer + 8, 16);
            word(b, buffer + 12, 48);
        }
        word(b, INPUT, 191 << 22); // RGBA32F with RGBA order
        word(b, OUTPUT, 94 << 22); // SNAP4 writes the position vector
        let x = w as f32 * 0.5;
        let y = h as f32 * 0.5;
        vec4(b, VIEW, [x, x, y, y]);
        vec4(b, COLOR, self.color.map(|v| f32::from(v) / 255.0));
        for (i, [x, y]) in self.points.into_iter().enumerate() {
            vec4(b, VERTICES + i * 16, [x, y, 0.5, 1.0]);
        }
        let tiler = Tiler {
            extent: self.size,
            samples: mode.samples(),
            features: tiler_features,
            heap_gpu: a.heap,
            heap_bytes,
        };
        b[CONTEXT..VS_PUSH].copy_from_slice(&tiler.encode(addr(CONTEXT))?);
        Ok(Jobs {
            geometry: g,
            fragment,
            code: isa::flat_shaders(),
        })
    }
}

/// Linked executable and instantiated push words. Push arrays contain
/// complete 64-bit pairs. The vertex executable is always first.
pub struct Stages<'a, 'p> {
    pub code: &'a [u8],
    pub fragment_entry: usize,
    pub vertex_push: &'p [u32],
    pub fragment_push: &'p [u32],
    pub varying: bool,
}

impl Triangle {
    pub fn encode_linked<'a>(
        &self,
        a: Addresses,
        tiler_features: u64,
        stages: Stages<'a, '_>,
    ) -> Result<Jobs<&'a [u8]>, Error> {
        self.encode_linked_with_order(a, tiler_features, stages, StoreOrder::Rgba)
    }
    pub fn encode_linked_with_order<'a>(
        &self,
        a: Addresses,
        tiler_features: u64,
        stages: Stages<'a, '_>,
        order: StoreOrder,
    ) -> Result<Jobs<&'a [u8]>, Error> {
        self.encode_linked_with_samples(a, tiler_features, stages, order, SampleMode::Single)
    }
    pub fn encode_linked_with_samples<'a>(
        &self,
        a: Addresses,
        tiler_features: u64,
        stages: Stages<'a, '_>,
        order: StoreOrder,
        mode: SampleMode,
    ) -> Result<Jobs<&'a [u8]>, Error> {
        self.encode_linked_with_heap(a, tiler_features, stages, order, mode, HEAP_BYTES)
    }

    /// Draw lists in a single batch share one private tiler heap.
    /// Every record must describe its complete reservation, aligned to
    /// HEAP_BYTES regardless of the number of reserved granules.
    pub fn encode_linked_with_heap<'a>(
        &self,
        a: Addresses,
        tiler_features: u64,
        stages: Stages<'a, '_>,
        order: StoreOrder,
        mode: SampleMode,
        heap_bytes: u32,
    ) -> Result<Jobs<&'a [u8]>, Error> {
        let Stages {
            code,
            fragment_entry,
            vertex_push,
            fragment_push,
            varying,
        } = stages;
        if fragment_entry < 128
            || !fragment_entry.is_multiple_of(16)
            || !code.len().is_multiple_of(16)
            || code.len().saturating_sub(fragment_entry) < 128
            || code[fragment_entry - isa::PREFETCH_PADDING..fragment_entry]
                .iter()
                .any(|&x| x != 0)
            || code[code.len() - isa::PREFETCH_PADDING..]
                .iter()
                .any(|&x| x != 0)
        {
            return Err(Error::InvalidJob);
        }
        if vertex_push.len() < 6
            || [vertex_push, fragment_push]
                .iter()
                .any(|v| v.len() > 64 || !v.len().is_multiple_of(2))
        {
            return Err(Error::InvalidUniform);
        }
        validate(a, mode.color_bytes(self)?, code.len() as u64, heap_bytes)?;
        let Jobs {
            mut geometry,
            fragment,
            ..
        } = self.encode_with_order(a, tiler_features, order, mode, heap_bytes)?;
        let b = &mut geometry;
        let addr = |pos: usize| a.geometry + pos as u64;
        double(b, FS, a.code + fragment_entry as u64);
        for (data, storage, pointer, rsd, preload) in [
            (vertex_push, VS_PUSH, 112, VS, 3 << 13),
            (fragment_push, FS_PUSH, 368, FS, 1 << 7),
        ] {
            double(b, pointer, if data.is_empty() { 0 } else { addr(storage) });
            word(b, rsd + 48, preload | ((data.len() as u32 / 2) << 15));
            for (i, &value) in data.iter().enumerate() {
                word(b, storage + i * 4, value);
            }
        }
        let mut jobs = Jobs {
            geometry,
            fragment,
            code,
        };
        if varying {
            jobs.bind_smooth_streams(a.geometry, 1)?;
        }
        Ok(jobs)
    }

    /// Encode only the 2,048-byte geometry record (vertex/tiler/RSD/tiler-ctx)
    /// directly into `out`, skipping the 640-byte fragment FBD that is unused
    /// for non-head draws (`i > 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_linked_geometry_into(
        &self,
        out: &mut [u8; GEOMETRY_BYTES],
        a: Addresses,
        tiler_features: u64,
        stages: Stages<'_, '_>,
        mode: SampleMode,
        heap_bytes: u32,
        trusted: bool,
    ) -> Result<(), Error> {
        self.encode_linked_geometry_into_opt(
            out,
            a,
            tiler_features,
            stages,
            mode,
            heap_bytes,
            trusted,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_linked_geometry_into_opt(
        &self,
        out: &mut [u8; GEOMETRY_BYTES],
        a: Addresses,
        tiler_features: u64,
        stages: Stages<'_, '_>,
        mode: SampleMode,
        heap_bytes: u32,
        trusted: bool,
        encode_tiler: bool,
    ) -> Result<(), Error> {
        let Stages {
            code,
            fragment_entry,
            vertex_push,
            fragment_push,
            varying,
        } = stages;
        if !trusted {
            if fragment_entry < 128
                || !fragment_entry.is_multiple_of(16)
                || !code.len().is_multiple_of(16)
                || code.len().saturating_sub(fragment_entry) < 128
                || code[fragment_entry - isa::PREFETCH_PADDING..fragment_entry]
                    .iter()
                    .any(|&x| x != 0)
                || code[code.len() - isa::PREFETCH_PADDING..]
                    .iter()
                    .any(|&x| x != 0)
            {
                return Err(Error::InvalidJob);
            }
            if vertex_push.len() < 6
                || [vertex_push, fragment_push]
                    .iter()
                    .any(|v| v.len() > 64 || !v.len().is_multiple_of(2))
            {
                return Err(Error::InvalidUniform);
            }
            validate(a, mode.color_bytes(self)?, code.len() as u64, heap_bytes)?;
        }
        let [w, h] = self.size;
        if encode_tiler {
            out.fill(0);
        } else {
            out[..CONTEXT].fill(0);
            out[VS_PUSH..].fill(0);
        }
        let b = &mut out[..];
        let addr = |offset: usize| a.geometry + offset as u64;
        single(JobType::Vertex, b);
        double(b, 24, addr(TILER_JOB));
        word(b, 32, 2);
        word(b, 36, 0x2800_0000);
        word(b, 40, 5 << 26);
        word(b, 64, 3);
        for (field, offset) in [
            (112, VIEW),
            (120, VS),
            (128, INPUT_BUFFER),
            (136, INPUT),
            (144, OUTPUT_BUFFER),
            (152, OUTPUT),
            (176, TLS),
        ] {
            double(b, field, addr(offset));
        }
        let t = &mut b[TILER_JOB..VS];
        word(t, 16, 2 << 16 | (JobType::Tiler as u32) << 1 | 1);
        word(t, 20, 1);
        word(t, 32, 2);
        word(t, 36, 0x2800_0000);
        word(t, 40, 8 | (7 << 15) | (6 << 26));
        word(t, 52, 2);
        word(t, 64, 1.0f32.to_bits());
        double(t, 72, addr(CONTEXT));
        word(t, 128, 3);
        for (field, offset) in [
            (144, POSITIONS),
            (176, COLOR),
            (184, FS),
            (224, VIEWPORT),
            (240, TLS),
        ] {
            double(t, field, addr(offset));
        }
        double(b, VS, a.code);
        word(b, VS + 12, 0x0001_0001);
        word(b, VS + 16, 2 << 12);
        double(b, FS, a.code + fragment_entry as u64);
        word(b, FS + 16, crate::raster::FIXED_FRAGMENT);
        let msaa = u32::from(mode.samples() == Samples::Four) << 16;
        word(
            b,
            FS + 32,
            crate::raster::CLIP_DEPTH | (7 << 24) | msaa | 0xffff,
        );
        word(b, FS + 64, (1 << 9) | (1 << 11));
        word(b, FS + 68, 0xf012_2122);
        word(b, FS + 72, 1 | (3 << 3));
        word(b, FS + 76, (237 << 12) | (1 << 24));
        word(b, TLS + 4, 31);
        vec4(
            b,
            VIEWPORT,
            [
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::INFINITY,
                f32::INFINITY,
            ],
        );
        word(b, VIEWPORT + 20, 1.0f32.to_bits());
        word(b, VIEWPORT + 28, (w - 1) | ((h - 1) << 16));
        for (buffer, offset) in [(INPUT_BUFFER, VERTICES), (OUTPUT_BUFFER, POSITIONS)] {
            double(b, buffer, addr(offset) | 1);
            word(b, buffer + 8, 16);
            word(b, buffer + 12, 48);
        }
        word(b, INPUT, 191 << 22);
        word(b, OUTPUT, 94 << 22);
        let x = w as f32 * 0.5;
        let y = h as f32 * 0.5;
        vec4(b, VIEW, [x, x, y, y]);
        vec4(b, COLOR, self.color.map(|v| f32::from(v) / 255.0));
        for (i, [px, py]) in self.points.into_iter().enumerate() {
            vec4(b, VERTICES + i * 16, [px, py, 0.5, 1.0]);
        }
        if encode_tiler {
            let tiler = Tiler {
                extent: self.size,
                samples: mode.samples(),
                features: tiler_features,
                heap_gpu: a.heap,
                heap_bytes,
            };
            b[CONTEXT..VS_PUSH].copy_from_slice(&tiler.encode(addr(CONTEXT))?);
        }
        for (data, storage, pointer, rsd, preload) in [
            (vertex_push, VS_PUSH, 112, VS, 3 << 13),
            (fragment_push, FS_PUSH, 368, FS, 1 << 7),
        ] {
            double(b, pointer, if data.is_empty() { 0 } else { addr(storage) });
            word(b, rsd + 48, preload | ((data.len() as u32 / 2) << 15));
            for (i, &value) in data.iter().enumerate() {
                word(b, storage + i * 4, value);
            }
        }
        if varying {
            bind_smooth_streams_in_place(out, a.geometry, 1)?;
        }
        Ok(())
    }
}

/// Join independently initialized draw records into a single JS1 chain.
/// Vertex jobs use independent storage. Each tiler waits for that draw's
/// vertex and for the preceding tiler, preserving order in one polygon list.
/// Emit only the first record's fragment image after the complete JS1 chain.
pub fn chain_draws(base: u64, records: &mut [[u8; GEOMETRY_BYTES]]) -> Result<(), Error> {
    let count = records.len();
    if count == 0 || count > usize::from(u16::MAX) / 2 {
        return Err(Error::InvalidJob);
    }
    end(base, (count * GEOMETRY_BYTES) as u64, 64)?;
    let pattern = sample_pattern(&records[0]);
    if (pattern != Samples::One.pattern() && pattern != Samples::Four.pattern())
        || records.iter().any(|b| sample_pattern(b) != pattern)
    {
        return Err(Error::InvalidSamples);
    }
    let is_idvs =
        |b: &[u8; GEOMETRY_BYTES]| -> bool { ((b[16] >> 1) & 127) == JobType::IndexedVertex as u8 };
    let context = base + CONTEXT as u64;
    // Reject stale relocations and incompatible render areas before
    // replacing any job header or discarding the later private contexts.
    for (i, b) in records.iter().enumerate() {
        let own = context + (i * GEOMETRY_BYTES) as u64;
        let tiler_ptr = if is_idvs(b) { 72 } else { TILER_JOB + 72 };
        if b[tiler_ptr..tiler_ptr + 8] != own.to_le_bytes()
            || b[CONTEXT + 24..CONTEXT + 32] != (own + 192).to_le_bytes()
        {
            return Err(Error::InvalidAddress);
        }
        if b[CONTEXT + 12..CONTEXT + 16] != records[0][CONTEXT + 12..CONTEXT + 16] {
            return Err(Error::InvalidExtent);
        }
    }
    let mut job_index = 0u32;
    let mut prev_tiler = 0u32;
    for (i, b) in records.iter_mut().enumerate() {
        let next = if i + 1 == count {
            0
        } else {
            base + ((i + 1) * GEOMETRY_BYTES) as u64
        };
        if is_idvs(b) {
            job_index += 1;
            let idx = job_index;
            word(
                b,
                16,
                (idx << 16) | ((JobType::IndexedVertex as u32) << 1) | 1,
            );
            word(b, 20, prev_tiler);
            double(b, 24, next);
            double(b, 72, context);
            prev_tiler = idx;
        } else {
            let v_idx = job_index + 1;
            let t_idx = job_index + 2;
            job_index = t_idx;
            word(b, 16, (v_idx << 16) | ((JobType::Vertex as u32) << 1) | 1);
            word(
                b,
                TILER_JOB + 16,
                (t_idx << 16) | ((JobType::Tiler as u32) << 1) | 1,
            );
            word(b, TILER_JOB + 20, (prev_tiler << 16) | v_idx);
            double(b, TILER_JOB + 24, next);
            double(b, TILER_JOB + 72, context);
            prev_tiler = t_idx;
        }
        if i > 0 {
            // Only the first record owns this pass's mutable context.
            b[CONTEXT..VS_PUSH].fill(0);
        }
    }
    Ok(())
}

/// Fast release clone of a packed Triangles draw differing only in scissor
/// and vertex arena. Shares draw 0's immutable VS/FS RSD, push banks, TLS,
/// and attribute format tables for Mali-G31 descriptor cache locality.
pub fn clone_packed_scissor(
    src: &[u8; GEOMETRY_BYTES],
    dst_gpu: u64,
    state: &crate::raster::RasterState,
    size: [u32; 2],
) -> [u8; GEOMETRY_BYTES] {
    let mut b = *src;
    relocate_packed_scissor(&mut b, dst_gpu, state, size);
    b
}

/// In-place relocation for a copied non-general packed draw record.
pub fn relocate_packed_scissor(
    b: &mut [u8; GEOMETRY_BYTES],
    dst_gpu: u64,
    state: &crate::raster::RasterState,
    size: [u32; 2],
) {
    word(b, 40, 5 << 26);
    b[233] &= !3;
    double(b, 248, 0);
    double(b, 24, dst_gpu + TILER_JOB as u64);
    double(b, 128, dst_gpu + INPUT_BUFFER as u64);
    double(b, 144, dst_gpu + VARYING_BUFFERS as u64);
    double(b, 400, dst_gpu + VARYING_BUFFERS as u64);
    double(b, 416, dst_gpu + VIEWPORT as u64);
    double(b, TILER_JOB + 72, dst_gpu + CONTEXT as u64);
    double(b, CONTEXT + 24, dst_gpu + CONTEXT as u64 + 192);
    state.patch_scissor(b, size);
}

/// Fast release clone of a packed general-shader Triangles draw differing only
/// in scissor, uniforms, sampler table, and vertex/index arena. Shares `src`'s
/// immutable VS/FS RSD, TLS, and attribute format descriptor tables.
pub fn clone_packed_general(
    src: &[u8; GEOMETRY_BYTES],
    dst_gpu: u64,
    state: &crate::raster::RasterState,
    size: [u32; 2],
    streams: usize,
) -> [u8; GEOMETRY_BYTES] {
    let mut b = *src;
    relocate_packed_general(&mut b, dst_gpu, state, size, streams);
    b
}

/// In-place relocation for a copied general-shader draw record, avoiding
/// intermediate `[u8; GEOMETRY_BYTES]` stack copies.
pub fn relocate_packed_general(
    b: &mut [u8; GEOMETRY_BYTES],
    dst_gpu: u64,
    state: &crate::raster::RasterState,
    size: [u32; 2],
    streams: usize,
) {
    word(b, 40, 5 << 26);
    b[233] &= !3;
    double(b, 248, 0);
    double(b, 24, dst_gpu + TILER_JOB as u64);
    double(b, 128, dst_gpu + INPUT_BUFFER as u64);
    let vtable = match streams {
        0 => OUTPUT_BUFFER,
        1 | 2 => VARYING_BUFFERS,
        _ => CLIP_BUFFERS,
    };
    double(b, 144, dst_gpu + vtable as u64);
    if streams > 0 {
        double(b, 400, dst_gpu + vtable as u64);
    }
    double(b, 416, dst_gpu + VIEWPORT as u64);
    double(b, TILER_JOB + 72, dst_gpu + CONTEXT as u64);
    double(b, CONTEXT + 24, dst_gpu + CONTEXT as u64 + 192);
    state.patch_scissor(b, size);
}

/// Patch VS and FS push uniform banks on a cloned geometry record when only
/// uniforms (and optionally scissor/arena) differ from the previous draw.
pub fn patch_packed_pushes(
    b: &mut [u8; GEOMETRY_BYTES],
    dst_gpu: u64,
    vs_push: &[u32],
    fs_push: &[u32],
) {
    if !vs_push.is_empty() {
        double(b, 112, dst_gpu + VS_PUSH as u64);
        for (i, &w) in vs_push.iter().take(64).enumerate() {
            word(b, VS_PUSH + 4 * i, w);
        }
    }
    if !fs_push.is_empty() {
        double(b, 368, dst_gpu + FS_PUSH as u64);
        for (i, &w) in fs_push.iter().take(64).enumerate() {
            word(b, FS_PUSH + 4 * i, w);
        }
    }
}

/// Four dense F32 streams occupy a private 64-byte stride per vertex.
/// No expanded, clip-plane or point-size table may alias this range.
pub const FOUR_VERTICES: usize = EXTENDED_VERTICES - 64;
const _: () = assert!(
    FOUR_VERTICES.is_multiple_of(64)
        && FOUR_VERTICES >= VARYING_DATA + 64
        && FOUR_VERTICES + 3 * 64 <= EXTENDED_INPUT
        && EXTENDED_INPUT + 4 * 8 <= GEOMETRY_BYTES
);
pub type ExtraAttributes<'a> = &'a [[[f32; 4]; 3]; 3];

/// Extend a validated XYZ1 triangle by three independent vertex arrays.
pub fn bind_four_inputs(
    b: &mut [u8; GEOMETRY_BYTES],
    gpu: u64,
    attrs: ExtraAttributes<'_>,
) -> Result<(), Error> {
    end(gpu, GEOMETRY_BYTES as u64, 64)?;
    let at = |i| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    if at(128) != gpu + INPUT_BUFFER as u64
        || at(136) != gpu + EXTENDED_INPUT as u64
        || at(144) != gpu + VARYING_BUFFERS as u64
        || at(400) != gpu + VARYING_BUFFERS as u64
        || at(INPUT_BUFFER) != (gpu + EXTENDED_VERTICES as u64) | 1
        || at(INPUT_BUFFER + 8) != (48 << 32) | 16
        || at(EXTENDED_INPUT) != (191 << 22) | (1 << 9)
        || (at(VS + 8) >> 32) != 0x0002_0001
        || (at(FS + 8) >> 48) != 1
        || b[TILER_JOB + 40] != 8
        || b[32..36] != 2u32.to_le_bytes()
        || attrs
            .iter()
            .any(|rows| rows.iter().flatten().any(|v| !v.is_finite()))
    {
        return Err(Error::InvalidTarget);
    }
    // Preserve all three positions before moving the first row over
    // the old position data. Each attr is indexed by vertex, not draw.
    let old: [u8; 48] = b[EXTENDED_VERTICES..EXTENDED_VERTICES + 48]
        .try_into()
        .unwrap();
    for i in 0..3 {
        let offset = FOUR_VERTICES + i * 64;
        b[offset..offset + 16].copy_from_slice(&old[i * 16..i * 16 + 16]);
        for (slot, rows) in attrs.iter().enumerate() {
            vec4(b, offset + (slot + 1) * 16, rows[i]);
        }
    }
    for slot in 1..4 {
        word(b, EXTENDED_INPUT + 8 * slot, (191 << 22) | (1 << 9));
        word(b, EXTENDED_INPUT + 8 * slot + 4, (16 * slot) as u32);
    }
    double(b, INPUT_BUFFER, (gpu + FOUR_VERTICES as u64) | 1);
    word(b, INPUT_BUFFER + 8, 64);
    word(b, INPUT_BUFFER + 12, 192);
    b[VS + 12..VS + 14].copy_from_slice(&4u16.to_le_bytes());
    Ok(())
}

/// Bind `1..=4` arbitrary vec4 attributes per vertex for a general shader
/// without touching `CLIP_BUFFERS` when `attrs.len() <= 3` (supporting 3
/// smooth varying streams simultaneously). The lanes may hold any bits, such
/// as those of negative whole numbers.
pub fn bind_general_inputs(
    b: &mut [u8; GEOMETRY_BYTES],
    gpu: u64,
    attrs: &[[[f32; 4]; 3]],
    integers: list::Integers,
) -> Result<(), Error> {
    let count = attrs.len();
    if !(1..=4).contains(&count) {
        return Err(Error::InvalidTarget);
    }
    end(gpu, GEOMETRY_BYTES as u64, 64)?;
    let stride = count * 16;
    let base_off = if count == 4 {
        FOUR_VERTICES
    } else {
        EXTENDED_VERTICES
    };
    for v in 0..3 {
        let at = base_off + v * stride;
        for (slot, rows) in attrs.iter().enumerate() {
            vec4(b, at + slot * 16, rows[v]);
        }
    }
    for slot in 0..count {
        word(b, EXTENDED_INPUT + 8 * slot, integers.vector(slot));
        word(b, EXTENDED_INPUT + 8 * slot + 4, (16 * slot) as u32);
    }
    double(b, INPUT_BUFFER, (gpu + base_off as u64) | 1);
    word(b, INPUT_BUFFER + 8, stride as u32);
    word(b, INPUT_BUFFER + 12, (3 * stride) as u32);
    double(b, 136, gpu + EXTENDED_INPUT as u64);
    b[VS + 12..VS + 14].copy_from_slice(&(count as u16).to_le_bytes());
    Ok(())
}

/// Bind `1..=8` vec4 attribute format descriptors for a general shader whose
/// input buffer pointer/stride/size will be overwritten immediately by a
/// packed or split-BO mesh binder. For `1..=4` attributes the table lives in
/// `EXTENDED_INPUT`; for `5..=8` attributes it uses the unused 144-byte
/// `EXTENDED_VERTICES` inline scratch area (`64` bytes for 8 descriptors).
pub fn bind_general_input_table(
    b: &mut [u8; GEOMETRY_BYTES],
    gpu: u64,
    count: usize,
    integers: list::Integers,
) -> Result<(), Error> {
    if !(1..=8).contains(&count) {
        return Err(Error::InvalidTarget);
    }
    end(gpu, GEOMETRY_BYTES as u64, 64)?;
    let table = if count > 4 {
        EXTENDED_VERTICES
    } else {
        EXTENDED_INPUT
    };
    for slot in 0..count {
        word(b, table + 8 * slot, integers.vector(slot));
        word(b, table + 8 * slot + 4, (16 * slot) as u32);
    }
    double(b, 136, gpu + table as u64);
    b[VS + 12..VS + 14].copy_from_slice(&(count as u16).to_le_bytes());
    Ok(())
}

#[cfg(test)]
mod opt_tests {
    use super::*;

    #[test]
    fn encode_linked_geometry_without_tiler_matches_outside_context() {
        let tri = Triangle {
            size: [128, 96],
            stride: 512,
            points: [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]],
            color: [10, 20, 30, 255],
            clear: [0; 4],
        };
        let addrs = Addresses {
            geometry: 0x0200_0000,
            fragment: 0x0300_0000,
            code: 0x0400_0000,
            heap: 0x0500_0000,
            target: 0x0600_0000,
        };
        let code = [0u8; 256];
        let vpush = [1u32, 2, 3, 4, 5, 6];
        let fpush = [7u32, 8];
        let mk = || Stages {
            code: &code,
            fragment_entry: 128,
            vertex_push: &vpush,
            fragment_push: &fpush,
            varying: true,
        };
        let mut full = [0xAAu8; GEOMETRY_BYTES];
        let mut no_tiler = [0xAAu8; GEOMETRY_BYTES];
        tri.encode_linked_geometry_into(
            &mut full,
            addrs,
            0x209,
            mk(),
            SampleMode::Single,
            HEAP_BYTES,
            true,
        )
        .unwrap();
        tri.encode_linked_geometry_into_opt(
            &mut no_tiler,
            addrs,
            0x209,
            mk(),
            SampleMode::Single,
            HEAP_BYTES,
            true,
            false,
        )
        .unwrap();
        assert_eq!(&no_tiler[..CONTEXT], &full[..CONTEXT]);
        assert_eq!(&no_tiler[VS_PUSH..], &full[VS_PUSH..]);
        assert!(no_tiler[CONTEXT..VS_PUSH].iter().all(|&b| b == 0xAA));
    }
}
