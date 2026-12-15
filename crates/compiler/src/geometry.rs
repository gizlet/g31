//! The GPU owns all variable-length geometry output. A fixed-size segment
//! for each (input primitive, invocation) pair is followed by a scan of the
//! actual counts and a stable gather into an independent primitive list.
//! See OpenGL ES 3.2 sections 10.5, 11.3 and 12.
pub(crate) mod kernels;
#[cfg(test)]
mod tests;
use crate::glsl::geometry::Shader;
use g31_bifrost::{Dispatch1D, Error, polygon::Kernel};
use std::sync::{Arc, Mutex};

const HEADER: u32 = 16;
/// Position, a vec4 varying and [point size, primitive ID, 0, 0].
pub const VERTEX: u32 = 48;
/// DrawArraysIndirectCommand and four u32 counts in order: emitted
/// vertices, complete primitives, expanded list vertices, invocations.
pub const INDIRECT: u32 = 32;
const EXACT: u32 = 1 << 24;
const MAX_STORAGE: u64 = 128 << 20;

#[derive(Clone, Copy, Debug, Hash, Eq, Ord, PartialEq, PartialOrd)]
pub enum Arena {
    Input,
    Control,
    Evaluated,
    RankA,
    RankB,
    Ranked,
    Segments,
    ScanA,
    ScanB,
    Vertices,
    Indirect,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub arena: Arena,
    pub offset: u32,
    pub bytes: u32,
}
impl Region {
    pub(crate) fn start(arena: Arena, bytes: u32) -> Self {
        Self {
            arena,
            offset: 0,
            bytes,
        }
    }
}

#[derive(Debug)]
pub struct Stage<'a> {
    pub kernel: &'a Kernel,
    pub uniforms: Vec<f32>,
    pub groups: u32,
    pub input: Region,
    pub output: Region,
}

#[derive(Debug)]
pub struct Pipeline<'a> {
    shader: &'a Shader,
    primitives: u32,
    segments: u32,
    programs: Arc<Programs>,
}

#[derive(Debug, PartialEq, Eq)]
struct Shape {
    segments: u32,
    capacity: u32,
    width: u32,
}

#[derive(Debug)]
pub(crate) struct Programs {
    shape: Shape,
    counts: Kernel,
    scan: Kernel,
    compact: Kernel,
    indirect: Kernel,
}
impl Programs {
    // Only immutable, internal programs are shared. Compile outside the
    // lock and keep neither a user's GS nor any launch state in this cache.
    pub(crate) fn shared(segments: u32, capacity: u32, width: u32) -> Result<Arc<Self>, Error> {
        Self::get(Shape {
            segments,
            capacity,
            width,
        })
    }
    fn get(shape: Shape) -> Result<Arc<Self>, Error> {
        static CACHE: Mutex<Vec<Arc<Programs>>> = Mutex::new(Vec::new());
        let lookup = |items: &mut Vec<Arc<Programs>>| {
            let i = items.iter().position(|p| p.shape == shape)?;
            let item = items.remove(i);
            items.push(item.clone());
            Some(item)
        };
        if let Some(hit) = lookup(&mut *CACHE.lock().map_err(|_| Error::InvalidJob)?) {
            return Ok(hit);
        }
        let Shape {
            segments,
            capacity,
            width,
        } = shape;
        let stride = HEADER + VERTEX * capacity;
        let counts = kernels::counts(stride, width)?;
        let scan = kernels::scan()?;
        let compact = kernels::compact(stride, capacity, segments)?;
        let indirect = kernels::indirect(segments)?;
        let mut guard = CACHE.lock().map_err(|_| Error::InvalidJob)?;
        if let Some(hit) = lookup(&mut guard) {
            return Ok(hit);
        }
        let item = Arc::new(Self {
            shape,
            counts,
            scan,
            compact,
            indirect,
        });
        if guard.len() >= 16 {
            guard.remove(0);
        }
        guard.try_reserve(1).map_err(|_| Error::InvalidJob)?;
        guard.push(item.clone());
        Ok(item)
    }
}

impl<'a> Pipeline<'a> {
    /// Layout and program generation depend only on the input extent and
    /// the GS declaration, never on results of prior GPU work.
    pub fn new(shader: &'a Shader, primitives: u32) -> Result<Self, Error> {
        Dispatch1D::new(primitives, shader.invocations)?;
        let segments = primitives * shader.invocations;
        let width = shader.output_vertices;
        if !(1..=3).contains(&shader.input_vertices)
            || !(1..=3).contains(&width)
            || !(1..=256).contains(&shader.max_vertices)
            || shader.max_primitives != shader.max_vertices.saturating_sub(width - 1).max(1)
            || segments > 65535
            || shader.kernel.local() != shader.invocations
            || shader.kernel.input_stride() != shader.input_vertices * 16
            || shader.kernel.uniform_words() != 2
        {
            return Err(Error::InvalidExtent);
        }
        let capacity = width * shader.max_primitives;
        let stride = HEADER + VERTEX * capacity;
        if shader.kernel.output_stride() != stride {
            return Err(Error::InvalidStride);
        }
        // All inclusive counts, IDs and word offsets must be representable
        // as exact integers in the v7 f32 instruction sequence.
        if u64::from(segments) * u64::from(stride + HEADER) > u64::from(EXACT) * 4 {
            return Err(Error::InvalidExtent);
        }
        let result = Self {
            shader,
            primitives,
            segments,
            programs: Programs::get(Shape {
                segments,
                capacity,
                width,
            })?,
        };
        if result
            .arenas()
            .map(|(_, size)| u64::from(size))
            .sum::<u64>()
            > MAX_STORAGE
        {
            return Err(Error::InvalidExtent);
        }
        Ok(result)
    }
    pub fn uses_counter(&self) -> bool {
        self.shader.kernel.uses_counter()
    }
    pub fn primitives(&self) -> u32 {
        self.primitives
    }
    pub fn input_vertices(&self) -> u32 {
        self.shader.input_vertices
    }
    pub fn output_vertices(&self) -> u32 {
        self.shader.output_vertices
    }
    pub fn segments(&self) -> u32 {
        self.segments
    }
    pub fn capacity(&self) -> u32 {
        self.output_vertices() * self.shader.max_primitives
    }
    pub fn segment_stride(&self) -> u32 {
        self.shader.kernel.output_stride()
    }

    pub fn arenas(&self) -> impl Iterator<Item = (Arena, u32)> {
        use Arena::*;
        std::iter::once((Input, self.primitives * self.shader.kernel.input_stride()))
            .chain(self.programs.arenas())
    }

    /// Split draws pass their first original primitive index. Restart
    /// affects assembly, but the ID wraps only at an instance boundary.
    pub fn stages(&self, first_primitive: u32, per_instance: u32) -> Result<Vec<Stage<'_>>, Error> {
        use Arena::*;
        if !(1..=EXACT).contains(&per_instance) || first_primitive > EXACT - self.primitives {
            return Err(Error::InvalidUniform);
        }
        let mut stages = vec![Stage {
            kernel: &self.shader.kernel,
            uniforms: vec![first_primitive as f32, per_instance as f32],
            groups: self.primitives,
            input: Region::start(Input, self.primitives * self.shader.kernel.input_stride()),
            output: Region::start(Segments, self.segments * self.segment_stride()),
        }];
        self.programs.append(&mut stages);
        Ok(stages)
    }
}
impl Programs {
    pub(crate) fn arenas(&self) -> impl Iterator<Item = (Arena, u32)> {
        use Arena::*;
        let n = self.shape.segments;
        [
            (Segments, n * (self.counts.input_stride() + HEADER)),
            (ScanA, n * HEADER),
            (ScanB, if n > 2 { n * HEADER } else { 0 }),
            (
                Vertices,
                n * self.compact.local() * self.compact.output_stride(),
            ),
            (Indirect, INDIRECT),
        ]
        .into_iter()
        .filter(|&(_, size)| size != 0)
    }
    pub(crate) fn append<'a>(&'a self, stages: &mut Vec<Stage<'a>>) {
        use Arena::*;
        let n = self.shape.segments;
        let records = Region::start(Segments, n * self.counts.input_stride());
        let prefix = append_scan(stages, n, records, [ScanA, ScanB], &self.counts, &self.scan);
        let whole = Region::start(Segments, records.bytes + prefix.bytes);
        stages.push(Stage {
            kernel: &self.compact,
            uniforms: vec![],
            groups: n,
            input: whole,
            output: Region::start(
                Vertices,
                n * self.compact.local() * self.compact.output_stride(),
            ),
        });
        stages.push(Stage {
            kernel: &self.indirect,
            uniforms: vec![],
            groups: 1,
            input: prefix,
            output: Region::start(Indirect, INDIRECT),
        });
    }
}

pub(crate) fn append_scan<'a>(
    stages: &mut Vec<Stage<'a>>,
    n: u32,
    records: Region,
    temps: [Arena; 2],
    counts: &'a Kernel,
    scan: &'a Kernel,
) -> Region {
    let prefix = Region {
        arena: records.arena,
        offset: records.bytes,
        bytes: n * HEADER,
    };
    let mut current = Region::start(temps[0], n * HEADER);
    stages.push(Stage {
        kernel: counts,
        uniforms: vec![],
        groups: n,
        input: records,
        output: current,
    });
    let mut distance = 1;
    loop {
        let last = distance * 2 >= n;
        let next = if last {
            prefix
        } else {
            Region::start(
                if current.arena == temps[0] {
                    temps[1]
                } else {
                    temps[0]
                },
                n * HEADER,
            )
        };
        stages.push(Stage {
            kernel: scan,
            uniforms: vec![distance as f32],
            groups: n,
            input: current,
            output: next,
        });
        if last {
            break;
        }
        distance *= 2;
        current = next;
    }
    prefix
}
