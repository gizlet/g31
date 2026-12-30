//! The jobs of one draw and the tables that belong to it alone.
//!
//! Every part has an address of its own. Draws that use the same shaders and
//! state point to the same renderer states, and only the rest is written for
//! each of them.
use crate::{JobType, double, word};

/// Bytes of a vertex job and the tiler job behind it.
pub const JOB_PAIR_BYTES: usize = 192 + 256;
/// Bytes of a job that shades vertices when the tiler asks for them.
pub const INDEXED_JOB_BYTES: usize = 384;
/// Where a job has the address of the next one.
pub const NEXT: usize = 24;
const DRAW_BYTES: usize = 128;
/// Four vectors per vertex, and a descriptor with addresses of 64 bits.
const DRAW_FLAGS: u32 = 3;
const TILER_SPLIT: u32 = 6 << 26;
/// Near and far planes cull whole primitives.
const DEPTH_CULL: u32 = 3 << 16;
const SECONDARY_SHADER: u32 = 1 << 18;

/// The part of a draw that one of its two stages reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stage {
    /// Winding, culling and the encoded number of vertices of an instance.
    pub flags: u32,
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
    fn encode(&self, out: &mut [u8]) {
        word(out, 0, DRAW_FLAGS | self.flags);
        for (at, address) in [
            (16, self.position),
            (32, self.textures),
            (40, self.samplers),
            (48, self.push),
            (56, self.renderer),
            (64, self.attribute_buffers),
            (72, self.attributes),
            (80, self.varying_buffers),
            (88, self.varyings),
            (96, self.viewport),
            (104, self.occlusion),
            (112, self.storage),
        ] {
            double(out, at, address);
        }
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
}

/// Position of a job in the chain of a pass. Tiler jobs run in order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Chain {
    index: u32,
    tiler: u32,
}

impl Chain {
    pub fn jobs(self) -> u32 {
        self.index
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

fn header(out: &mut [u8], kind: JobType, index: u32, dependencies: u32) {
    word(out, 16, (index << 16) | ((kind as u32) << 1) | 1);
    word(out, 20, dependencies);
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
    fn primitive(&self, out: &mut [u8], extra: u32) {
        word(out, 0, self.primitive | DEPTH_CULL | TILER_SPLIT | extra);
        word(out, 4, self.index_bias as u32);
        word(out, 12, self.count - 1);
        double(out, 16, self.indices);
        double(out, 24, self.size);
        double(out, 32, self.tiler);
    }

    /// A vertex job for all vertices, then the tiler job. `gpu` is where the
    /// first one will be.
    pub fn pair(&self, out: &mut [u8; JOB_PAIR_BYTES], chain: &mut Chain, gpu: u64) {
        out.fill(0);
        let [vertex, tiler, before] = chain.pair();
        let (first, second) = out.split_at_mut(192);
        header(first, JobType::Vertex, vertex, 0);
        double(first, NEXT, gpu + 192);
        let split = if self.vertices >= 64 { 6 } else { 5 };
        word(first, 40, split << 26);
        self.vertex.encode(&mut first[64..64 + DRAW_BYTES]);
        header(second, JobType::Tiler, tiler, (before << 16) | vertex);
        self.primitive(&mut second[40..80], 0);
        self.fragment.encode(&mut second[128..128 + DRAW_BYTES]);
        for job in [first, second] {
            word(job, 32, self.invocation.0[0]);
            word(job, 36, self.invocation.0[1]);
        }
    }

    /// One job that computes the varyings of visible vertices only.
    pub fn indexed(&self, out: &mut [u8; INDEXED_JOB_BYTES], chain: &mut Chain) {
        out.fill(0);
        let [index, before] = chain.single();
        header(out, JobType::IndexedVertex, index, before);
        word(out, 32, self.invocation.0[0]);
        word(out, 36, self.invocation.0[1]);
        self.primitive(&mut out[40..80], SECONDARY_SHADER);
        self.fragment.encode(&mut out[128..128 + DRAW_BYTES]);
        self.vertex.encode(&mut out[256..256 + DRAW_BYTES]);
    }
}
