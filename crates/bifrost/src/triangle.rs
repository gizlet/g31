//! One nonindexed opaque triangle for the JM graphics path. Communicate
//! input positions and color through attribute and push data, with reusable
//! executable code. Each draw owns fresh tiler context, heap and writebacks.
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

/// Geometry image layout. Vertex and tiler headers, then aligned descriptors
/// and the per-draw input/output area. The trailing tiler allocation includes
/// the heap descriptor at CONTEXT + 192.
pub const CLIP_BUFFERS: usize = 2112;
pub const GEOMETRY_BYTES: usize = 2240;
pub const VS_PUSH: usize = 1344;
pub const FS_PUSH: usize = 1600;
pub const VARYING_BUFFERS: usize = 1856;
pub const VARYING_DATA: usize = 1920;
pub const TILER_JOB: usize = 192;
pub const POSITIONS: usize = 1024;
pub const CONTEXT: usize = 1088;
pub const HEAP_BYTES: u32 = 2 << 20;
const VS: usize = 448;
const FS: usize = 512;
const TLS: usize = 640;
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

impl<C> Jobs<C> {
    /// Up to two additional f32 vec4 streams carry eight user clip
    /// distances. Vertex slot 0 remains the mandatory SNAP4 position.
    /// The fragment table starts at vertex slot 1.
    pub fn bind_clip_streams(&mut self, gpu: u64, streams: usize) -> Result<(), Error> {
        if !(1..=3).contains(&streams) {
            return Err(Error::InvalidTarget);
        }
        end(gpu, GEOMETRY_BYTES as u64, 64)?;
        let b = &mut self.geometry;
        let addr = |at: usize| gpu + at as u64;
        word(b, VS + 12, 1 | ((streams as u32 + 1) << 16));
        word(b, FS + 12, (streams as u32) << 16);
        // Discards affect coverage. Force late Z/S writes so clipped
        // samples cannot update depth, stencil or occlusion state.
        word(
            b,
            FS + 16,
            (2 << 8) | (2 << 12) | (1 << 16) | (3 << 21) | (3 << 23),
        );
        double(b, 144, addr(CLIP_BUFFERS));
        double(b, 400, addr(CLIP_BUFFERS));
        double(b, 408, addr(OUTPUT + 8));
        b[CLIP_BUFFERS..].fill(0);
        b.copy_within(OUTPUT_BUFFER..OUTPUT_BUFFER + 16, CLIP_BUFFERS);
        for i in 0..streams {
            let slot = i + 1;
            let base = CLIP_BUFFERS + slot * 16;
            word(b, OUTPUT + 8 * slot, (191 << 22) | slot as u32);
            word(b, OUTPUT + 8 * slot + 4, 0);
            double(b, base, addr(VARYING_DATA + 64 * i) | 1);
            word(b, base + 8, 16);
            word(b, base + 12, 48);
        }
        Ok(())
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

fn validate(a: Addresses, target_bytes: u64, code_bytes: u64) -> Result<(), Error> {
    let regions = [
        (a.geometry, GEOMETRY_BYTES as u64, 64),
        (a.fragment, CLEAR_BYTES as u64, 64),
        (a.code, code_bytes, 16),
        (a.heap, u64::from(HEAP_BYTES), u64::from(HEAP_BYTES)),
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

impl Triangle {
    /// Submit geometry on JS1, then submit fragment on JS0 with the
    /// geometry completion point as input. Both chains retain their
    /// reachable descriptors, shader BO and the private HEAP | NOEXEC BO.
    pub fn encode(&self, a: Addresses, tiler_features: u64) -> Result<Jobs, Error> {
        if self
            .points
            .iter()
            .flatten()
            .any(|x| !(-1.0..=1.0).contains(x))
        {
            return Err(Error::InvalidExtent);
        }
        self.encode_with_order(a, tiler_features, StoreOrder::Rgba)
    }
    fn encode_with_order(
        &self,
        a: Addresses,
        tiler_features: u64,
        order: StoreOrder,
    ) -> Result<Jobs, Error> {
        let [w, h] = self.size;
        if self.points.iter().flatten().any(|x| !x.is_finite()) {
            return Err(Error::InvalidExtent);
        }
        let mut fragment = [0; CLEAR_BYTES];
        let color = Target {
            surface: Surface {
                gpu: a.target,
                bytes: u64::from(self.stride) * u64::from(h),
                layout: Layout::Linear { pitch: self.stride },
            },
            clear: match order {
                StoreOrder::Rgba => Color::Rgba8(self.clear),
                StoreOrder::Bgra => Color::Bgra8(self.clear),
            },
            resolve: false,
        };
        ClearPass {
            extent: self.size,
            samples: Samples::One,
            colors: &[color],
            depth: None,
        }
        .encode(a.fragment, &mut fragment)?;
        validate(
            a,
            u64::from(self.stride) * u64::from(h),
            isa::GRAPHICS_CODE_BYTES as u64,
        )?;
        let addr = |offset: usize| a.geometry + offset as u64;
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
        word(b, FS + 16, (2 << 8) | (2 << 12)); // fixed depth source and split register file
        word(b, FS + 32, crate::raster::CLIP_DEPTH | (7 << 24) | 0xffff);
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
            samples: Samples::One,
            features: tiler_features,
            heap_gpu: a.heap,
            heap_bytes: HEAP_BYTES,
        };
        b[CONTEXT..VS_PUSH].copy_from_slice(&tiler.encode(addr(CONTEXT))?);
        // Enable bin traversal. The fragment-only clear form leaves this null.
        double(&mut fragment, 120, addr(CONTEXT));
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
        validate(
            a,
            u64::from(self.stride) * u64::from(self.size[1]),
            code.len() as u64,
        )?;
        let Jobs {
            mut geometry,
            fragment,
            ..
        } = self.encode_with_order(a, tiler_features, order)?;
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
        if varying {
            // Position = VS output 0. Color = VS output 1 / FS input 0,
            // backed by buffer 1 in the same terminated buffer array.
            word(b, VS + 12, 0x20001);
            word(b, FS + 12, 0x10000);
            double(b, 144, addr(VARYING_BUFFERS));
            double(b, 400, addr(VARYING_BUFFERS));
            double(b, 408, addr(OUTPUT + 8));
            word(b, OUTPUT + 8, (191 << 22) | 1);
            b.copy_within(OUTPUT_BUFFER..OUTPUT_BUFFER + 16, VARYING_BUFFERS);
            double(b, VARYING_BUFFERS + 16, addr(VARYING_DATA) | 1);
            word(b, VARYING_BUFFERS + 24, 16);
            word(b, VARYING_BUFFERS + 28, 48);
        }
        Ok(Jobs {
            geometry,
            fragment,
            code,
        })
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
    let context = base + CONTEXT as u64;
    for (i, b) in records.iter_mut().enumerate() {
        let previous = (i as u32) * 2;
        word(
            b,
            16,
            ((previous + 1) << 16) | ((JobType::Vertex as u32) << 1) | 1,
        );
        word(
            b,
            TILER_JOB + 16,
            ((previous + 2) << 16) | ((JobType::Tiler as u32) << 1) | 1,
        );
        word(b, TILER_JOB + 20, (previous << 16) | (previous + 1));
        let next = if i + 1 == count {
            0
        } else {
            base + ((i + 1) * GEOMETRY_BYTES) as u64
        };
        double(b, TILER_JOB + 24, next);
        double(b, TILER_JOB + 72, context);
        if i > 0 {
            // Only the first record owns this pass's mutable context.
            b[CONTEXT..VS_PUSH].fill(0);
        }
    }
    Ok(())
}
