//! The jobs of one draw or dispatch, and the tables that belong to it alone.
//!
//! Every part has an address of its own. Draws that use the same shaders and
//! state point to the same renderer states, and only the rest is written for
//! each of them.
use crate::JobType;

/// Bytes of a vertex job and the tiler job behind it.
pub const JOB_PAIR_BYTES: usize = VERTEX_JOB_BYTES + 256;
/// Bytes of a job that shades vertices when the tiler asks for them.
pub const INDEXED_JOB_BYTES: usize = 384;
pub const VERTEX_JOB_BYTES: usize = 192;
pub const DISPATCH_JOB_BYTES: usize = 192;
pub const STATE_BYTES: usize = 64;
/// Where a job has the numbers of up to two jobs that it waits for, 16 bits each.
pub const DEPENDENCIES: usize = 20;
/// Where a job has the address of the next one.
pub const NEXT: usize = 24;
/// Four vectors per vertex, and a descriptor with addresses of 64 bits.
const DRAW_FLAGS: u32 = 3;
const TILER_SPLIT: u32 = 6 << 26;
/// Near and far planes cull whole primitives.
const DEPTH_CULL: u32 = 3 << 16;
const SECONDARY_SHADER: u32 = 1 << 18;

/// Two words, the first one at the lower address.
const fn join(low: u32, high: u32) -> u64 {
    low as u64 | (high as u64) << 32
}

/// Fill a line of the cache. Jobs go straight to memory that the CPU does not
/// cache, so that each byte is written once and in order.
pub fn line(out: &mut [u8; 64], words: [u64; 8]) {
    for (out, word) in out.as_chunks_mut::<8>().0.iter_mut().zip(words) {
        *out = word.to_le_bytes();
    }
}

/// The part of a draw that one of its two stages reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stage {
    /// Winding, culling and the encoded number of vertices of an instance.
    pub flags: u32,
    /// The hardware adds it to the number of a vertex to find its inputs, but
    /// not to find its outputs.
    pub first: u32,
    pub position: u64,
    pub textures: u64,
    pub samplers: u64,
    pub push: u64,
    pub renderer: u64,
    pub attribute_buffers: u64,
    pub attributes: u64,
    pub varying_buffers: u64,
    pub varyings: u64,
    pub viewport: u64,
    pub occlusion: u64,
    pub storage: u64,
}

impl Stage {
    fn encode(&self, [first, second]: &mut [[u8; 64]; 2]) {
        line(
            first,
            [
                join(DRAW_FLAGS | self.flags, self.first),
                0,
                self.position,
                0,
                self.textures,
                self.samplers,
                self.push,
                self.renderer,
            ],
        );
        line(
            second,
            [
                self.attribute_buffers,
                self.attributes,
                self.varying_buffers,
                self.varyings,
                self.viewport,
                self.occlusion,
                self.storage,
                0,
            ],
        );
    }
}

/// Instance and vertex numbers of the vertex shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Invocation([u32; 2]);

impl Invocation {
    /// The caller has checked that both numbers fit into 32 bits together.
    pub fn new(vertices: u32, instances: u32) -> Self {
        if instances == 1 {
            return Self([vertices - 1, 0x2800_0000]);
        }
        let shift = vertices.next_power_of_two().ilog2();
        Self([
            (vertices - 1) | ((instances - 1) << shift),
            (2 << 28) | (shift << 22),
        ])
    }
    const fn word(self) -> u64 {
        join(self.0[0], self.0[1])
    }
}

/// Position of a job in the chain of a pass. Tiler jobs run in order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Chain {
    index: u32,
    tiler: u32,
}

impl Chain {
    /// For jobs that come behind so many others, which somebody else numbers.
    pub fn after(jobs: u32) -> Self {
        Self {
            index: jobs,
            tiler: 0,
        }
    }

    pub fn jobs(self) -> u32 {
        self.index
    }

    /// The number of the last tiler job, or zero.
    pub fn last(self) -> u32 {
        self.tiler
    }

    /// The numbers of a vertex job and a tiler job, and the tiler job that has
    /// to be done first. For jobs that are not written by this module.
    pub fn pair(&mut self) -> [u32; 3] {
        let before = self.tiler;
        self.index += 2;
        self.tiler = self.index;
        [self.index - 1, self.index, before]
    }

    /// The number of a job of the other kind, and that of the one before it.
    pub fn single(&mut self) -> [u32; 2] {
        let before = self.tiler;
        self.index += 1;
        self.tiler = self.index;
        [self.index, before]
    }
}

const fn header(kind: JobType, index: u32, dependencies: u32) -> u64 {
    join((index << 16) | ((kind as u32) << 1) | 1, dependencies)
}

/// A vertex shader whose results do not go to the tiler.
#[derive(Clone, Copy, Debug)]
pub struct VertexState {
    pub code: u64,
    /// Samplers, and textures in the upper half.
    pub textures: u32,
    pub attributes: u8,
    pub outputs: u16,
    /// Pairs of constants.
    pub push_pairs: u32,
    /// The shader has 64 registers instead of 32.
    pub wide_registers: bool,
}

/// The descriptor that `Stage::renderer` points to.
pub fn vertex_state(state: VertexState) -> [u8; STATE_BYTES] {
    /// The hardware loads the numbers of the vertex and the instance.
    const NUMBERS: u32 = 3 << 13;
    let mut out = [0; STATE_BYTES];
    let counts = u32::from(state.outputs) << 16 | u32::from(state.attributes);
    line(
        &mut out,
        [
            state.code,
            join(state.textures, counts),
            if state.wide_registers { 0 } else { 2 << 12 },
            0,
            0,
            0,
            u64::from(NUMBERS | state.push_pairs << 15),
            0,
        ],
    );
    out
}

/// A vertex job for all vertices. `next` is the address of the one behind it.
pub fn vertex_job(
    out: &mut [u8; VERTEX_JOB_BYTES],
    index: u32,
    next: u64,
    invocation: Invocation,
    vertices: u32,
    stage: &Stage,
) {
    let ([head, draw @ ..], []) = out.as_chunks_mut::<64>() else {
        return;
    };
    let split = if vertices >= 64 { 6 } else { 5 };
    let header = header(JobType::Vertex, index, 0);
    line(
        head,
        [0, 0, header, next, invocation.word(), split << 26, 0, 0],
    );
    if let Some(draw) = draw.first_chunk_mut() {
        stage.encode(draw);
    }
}

/// A compute shader.
#[derive(Clone, Copy, Debug)]
pub struct KernelState {
    pub code: u64,
    /// Samplers, and textures in the upper half.
    pub textures: u32,
    /// Pairs of constants.
    pub push_pairs: u32,
    /// The shader has 64 registers instead of 32.
    pub wide_registers: bool,
    /// Its threads wait for each other.
    pub barrier: bool,
    /// The registers from r55 on that the hardware fills with the numbers of a
    /// thread, one bit for each.
    pub numbers: u8,
}

/// The same for a compute shader.
pub fn kernel_state(state: KernelState) -> [u8; STATE_BYTES] {
    let mut out = [0; STATE_BYTES];
    let registers = if state.wide_registers { 0 } else { 2 << 12 };
    line(
        &mut out,
        [
            state.code,
            state.textures.into(),
            registers | u64::from(state.barrier) << 11,
            0,
            0,
            0,
            u64::from(u32::from(state.numbers) << 7 | state.push_pairs << 15),
            0,
        ],
    );
    out
}

/// Threads of a workgroup and workgroups of a dispatch along each axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    invocation: u64,
    split: u32,
}

impl Grid {
    /// All six numbers have to fit into 32 bits together.
    pub fn new(local: [u32; 3], groups: [u32; 3]) -> Option<Self> {
        let bits = |n: u32| (n - 1).checked_ilog2().map_or(0, |log| log + 1);
        let mut shifts = [0; 7];
        let mut packed = 0u64;
        for (i, n) in local.into_iter().chain(groups).enumerate() {
            shifts[i + 1] = shifts[i] + bits(n);
            if shifts[i + 1] > 32 {
                return None;
            }
            packed |= u64::from(n - 1) << shifts[i];
        }
        let [_, y, z, groups_x, groups_y, groups_z, _] = shifts;
        // Barriers need all threads of a workgroup in the same task.
        let split = groups_x << 28;
        let places = y | z << 5 | groups_x << 10 | groups_y << 16 | groups_z << 22 | split;
        Some(Self {
            invocation: packed | u64::from(places) << 32,
            split: local.into_iter().map(|n| bits(n + 1)).sum(),
        })
    }
}

/// A job for a whole dispatch. It starts after all jobs in front of it in the
/// chain. `next` is the address of the one behind it.
pub fn dispatch_job(
    out: &mut [u8; DISPATCH_JOB_BYTES],
    index: u32,
    next: u64,
    grid: Grid,
    stage: &Stage,
) {
    const BARRIER: u64 = 1 << 8;
    let ([head, draw @ ..], []) = out.as_chunks_mut::<64>() else {
        return;
    };
    let header = header(JobType::Compute, index, 0) | BARRIER;
    let split = u64::from(grid.split) << 26;
    line(head, [0, 0, header, next, grid.invocation, split, 0, 0]);
    if let Some(draw) = draw.first_chunk_mut() {
        stage.encode(draw);
    }
}

/// Both stages of a draw. `next` stays zero, for the end of the chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Draw {
    pub invocation: Invocation,
    pub vertices: u32,
    /// Draw mode, index type, format of point sizes and provoking vertex.
    pub primitive: u32,
    /// Vertices or indices of an instance.
    pub count: u32,
    pub indices: u64,
    /// Added to each index.
    pub index_bias: i32,
    /// Width of points and lines, or the address of the sizes.
    pub size: u64,
    pub tiler: u64,
    pub vertex: Stage,
    pub fragment: Stage,
}

impl Draw {
    /// The front of a job with primitives.
    fn head(&self, out: &mut [[u8; 64]; 2], header: u64, extra: u32) {
        let flags = self.primitive | DEPTH_CULL | TILER_SPLIT | extra;
        line(
            &mut out[0],
            [
                0,
                0,
                header,
                0,
                self.invocation.word(),
                join(flags, self.index_bias as u32),
                join(0, self.count - 1),
                self.indices,
            ],
        );
        line(&mut out[1], [self.size, self.tiler, 0, 0, 0, 0, 0, 0]);
    }

    /// A vertex job for all vertices, then the tiler job. `gpu` is where the
    /// first one will be.
    pub fn pair(&self, out: &mut [u8; JOB_PAIR_BYTES], chain: &mut Chain, gpu: u64) {
        let [vertex, tiler, before] = chain.pair();
        let Some((first, second)) = out.split_first_chunk_mut::<VERTEX_JOB_BYTES>() else {
            return;
        };
        let next = gpu + VERTEX_JOB_BYTES as u64;
        let (count, stage) = (self.vertices, &self.vertex);
        vertex_job(first, vertex, next, self.invocation, count, stage);
        let header = header(JobType::Tiler, tiler, (before << 16) | vertex);
        if let [head, draw] = second.as_chunks_mut::<64>().0.as_chunks_mut::<2>().0 {
            self.head(head, header, 0);
            self.fragment.encode(draw);
        }
    }

    /// One job that computes the varyings of visible vertices only.
    pub fn indexed(&self, out: &mut [u8; INDEXED_JOB_BYTES], chain: &mut Chain) {
        let [index, before] = chain.single();
        let header = header(JobType::IndexedVertex, index, before);
        if let [head, fragment, vertex] = out.as_chunks_mut::<64>().0.as_chunks_mut::<2>().0 {
            self.head(head, header, SECONDARY_SHADER);
            self.fragment.encode(fragment);
            self.vertex.encode(vertex);
        }
    }
}
