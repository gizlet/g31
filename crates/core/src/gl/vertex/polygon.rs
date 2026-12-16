//! A boundary expansion is a private vertex job followed by a GPU clip
//! kernel. No transformed value or generated index is read on the CPU.
use super::*;
use g31_compiler::polygon::Params;
use g31_linux::{Device, Expanded, Primitive, RasterState};
use std::{ops::Range, time::Duration};

pub(super) enum Edges {
    Uniform(u8),
    // Per source triangle, repeated for each instance of the vertex array.
    PerPrimitive(Vec<u8>),
}
impl Edges {
    pub fn bytes(&self) -> usize {
        match self {
            Self::Uniform(_) => 0,
            Self::PerPrimitive(v) => v.capacity(),
        }
    }
    pub(super) fn at(&self, i: usize) -> u8 {
        match self {
            Self::Uniform(mask) => *mask,
            Self::PerPrimitive(v) => v[i % v.len()],
        }
    }
}

const SLICE_BYTES: usize = 4 << 20;
pub(super) const OUTPUT_LIMIT: usize = 64 << 20;
const MAX_IN_FLIGHT: usize = 16;

#[derive(Clone, Debug)]
struct Slice {
    range: Range<usize>,
    params: Params,
    bytes: usize,
}

/// The CPU sizes every allocation from the worst case. Runs of user
/// edge flags stay together provided their expansion fits one slice.
fn slices(
    packet: &Packet,
    kind: Primitive,
    params: Params,
    mut emit: impl FnMut(Slice) -> Result<()>,
) -> Result<()> {
    let stages = packet.state.program.polygon().ok_or(INVALID_OPERATION)?;
    let bytes = stages.raster_stride() as usize
        * kind.vertices()
        * (9 + stages.clip_mask().count_ones() as usize);
    let stride = bytes + 3 * stages.raw_stride() as usize;
    let limit = (SLICE_BYTES / stride).min(65535);
    if limit == 0 {
        return Err(OUT_OF_MEMORY);
    }
    let mut first = 0;
    while first < packet.vertices.len() {
        let flags = packet.edges.at(first);
        let mut stop = first + 1;
        let end = packet.vertices.len().min(first + limit);
        while stop < end && packet.edges.at(stop) == flags {
            stop += 1
        }
        emit(Slice {
            range: first..stop,
            params: Params {
                edges: flags,
                ..params
            },
            bytes: bytes * (stop - first),
        })?;
        first = stop;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(super) struct Budget {
    pub output: usize,
    pub blocks: [usize; 2],
    pub scratch: usize,
}
impl Budget {
    pub fn host_bytes(&self) -> usize {
        self.blocks.iter().sum::<usize>() * size_of::<Block>() + self.scratch
    }
    pub fn with_packet(mut self, packet: &Packet, page: usize) -> Result<Self> {
        if let Some(g) = &packet.generated {
            self.output = self
                .output
                .checked_add(g.bytes)
                .filter(|n| *n <= OUTPUT_LIMIT)
                .ok_or(OUT_OF_MEMORY)?;
            self.blocks[0] += g.batches;
            return Ok(self);
        }
        if !packet.raster.expands() {
            return Ok(self);
        }
        let native = packet.raster.resolve(1, false, true)?;
        for side in 0..packet.raster.passes() {
            let (state, params) = packet.raster.polygon_pass(native, side, [1; 2], true);
            if let Some(params) = params {
                params.uniforms().map_err(|_| INVALID_VALUE)?;
                slices(packet, state.primitive, params, |slice| {
                    self.blocks[side] += 1;
                    // Expansion copies only one slice of input at a time.
                    self.scratch = self
                        .scratch
                        .max(3 * slice.range.len() * size_of::<g31_linux::Vertex>());
                    self.output = self
                        .output
                        .checked_add(slice.bytes.next_multiple_of(page))
                        .ok_or(OUT_OF_MEMORY)?;
                    if self.output > OUTPUT_LIMIT {
                        return Err(OUT_OF_MEMORY);
                    }
                    Ok(())
                })?;
            }
        }
        Ok(self)
    }
}
struct Block {
    packet: usize,
    range: Range<usize>,
    source: Work,
}

enum Work {
    Expand(Primitive, Params),
    Ready(Expanded<'static>),
}
#[derive(Default)]
pub(super) struct Prepared {
    sides: [Vec<Block>; 2],
    // Each unfinished slice is issued once, independent of pass splits.
    next: [usize; 2],
}

fn error(e: std::io::Error) -> u32 {
    use std::io::ErrorKind::*;
    match e.kind() {
        OutOfMemory | WouldBlock => OUT_OF_MEMORY,
        InvalidInput | Unsupported => INVALID_OPERATION,
        _ => 0x507,
    }
}
impl Prepared {
    pub(super) fn plan(inputs: &Inputs, size: [u32; 2], depth: bool) -> Result<Self> {
        let mut out = Self::default();
        for (blocks, count) in out.sides.iter_mut().zip(inputs.budget.expansion.blocks) {
            blocks.try_reserve_exact(count).map_err(|_| OUT_OF_MEMORY)?;
        }
        for (index, packet) in inputs.pending.iter().enumerate() {
            if let Some(g) = &packet.generated {
                if g.outputs.len() != g.batches {
                    return Err(INVALID_OPERATION);
                }
                let mut start = 0;
                for generation in &g.outputs {
                    let stop = start + generation.primitive_capacity() as usize;
                    let source = generation
                        .expanded(&packet.state.program)
                        .and_then(|s| s.retain(&packet.state.program))
                        .map_err(error)?;
                    out.sides[0].push(Block {
                        packet: index,
                        range: start..stop,
                        source: Work::Ready(source),
                    });
                    start = stop;
                }
                if start != g.capacity {
                    return Err(INVALID_OPERATION);
                }
                continue;
            }
            if !packet.raster.expands() {
                continue;
            }
            let native = packet.raster.resolve(size[1], false, depth)?;
            for side in 0..packet.raster.passes() {
                let (state, Some(params)) = packet.raster.polygon_pass(native, side, size, depth)
                else {
                    continue;
                };
                slices(packet, state.primitive, params, |slice| {
                    let blocks = &mut out.sides[side];
                    if blocks.len() >= inputs.budget.expansion.blocks[side] {
                        return Err(INVALID_OPERATION);
                    }
                    blocks.push(Block {
                        packet: index,
                        range: slice.range,
                        source: Work::Expand(state.primitive, slice.params),
                    });
                    Ok(())
                })?;
            }
        }
        Ok(out)
    }

    pub(super) fn issue(
        &mut self,
        device: &Device,
        packets: &[Packet],
    ) -> Result<Option<g31_linux::Fence>> {
        for (next, blocks) in self.next.iter_mut().zip(&mut self.sides) {
            while let Some(block) = blocks.get_mut(*next) {
                *next += 1;
                let Work::Expand(kind, params) = block.source else {
                    continue;
                };
                let packet = packets.get(block.packet).ok_or(INVALID_OPERATION)?;
                let vertices = packet.vertex_range(3 * block.range.start..3 * block.range.end)?;
                let program = &packet.state.program;
                let source = device
                    .expand_polygons(program, &packet.state.values, &vertices, params, kind, &[])
                    .and_then(|s| s.retain(program))
                    .map_err(error)?;
                let done = source.completion().clone();
                block.source = Work::Ready(source);
                return Ok(Some(done));
            }
        }
        Ok(None)
    }

    pub fn new(device: &Device, inputs: &Inputs, size: [u32; 2], depth: bool) -> Result<Self> {
        let mut out = Self::plan(inputs, size, depth)?;
        let mut outstanding = VecDeque::new();
        while let Some(done) = out.issue(device, &inputs.pending)? {
            outstanding.push_back(done);
            if outstanding.len() >= MAX_IN_FLIGHT {
                for fence in outstanding.drain(..) {
                    fence.wait(Duration::from_secs(5)).map_err(error)?;
                }
            }
        }
        Ok(out)
    }

    pub fn get(&self, side: usize, packet: usize, v: usize) -> Result<(&Expanded<'_>, u32)> {
        let blocks = &self.sides[side];
        let i =
            blocks.partition_point(|b| b.packet < packet || b.packet == packet && b.range.end <= v);
        let block = blocks
            .get(i)
            .filter(|b| b.packet == packet && b.range.contains(&v))
            .ok_or(INVALID_OPERATION)?;
        let Work::Ready(source) = &block.source else {
            return Err(INVALID_OPERATION);
        };
        Ok((source, (v - block.range.start) as u32))
    }
}

pub(super) fn state_for(
    packet: &Packet,
    base: RasterState,
    v: usize,
    side: usize,
    size: [u32; 2],
    depth: bool,
) -> Result<(RasterState, bool)> {
    let base = RasterState {
        texel_extent: packet.state.texel_extent,
        ..base
    };
    if packet.generated.is_some() {
        return Ok((base, true));
    }
    if packet.per_instance == 0
        || v >= packet.primitives()
        || !packet.primitives().is_multiple_of(packet.per_instance)
    {
        return Err(INVALID_OPERATION);
    }
    let (mut state, expansion) = packet.raster.polygon_pass(base, side, size, depth);
    state.primitive_id = (v % packet.per_instance) as u32;
    state.instance_id = (v / packet.per_instance) as u32;
    // Capture the provoking input after strip/fan rotation. Flat integer
    // inputs retain a separate job per triangle and use shader indexing.
    state.flat_integer = match (
        &packet.flat_integer,
        packet.state.program.flat_integer_attribute(),
    ) {
        (None, None) => None,
        (Some(words), Some(_)) if expansion.is_none() => {
            let lane = if packet.raster.first_provoking() {
                0
            } else {
                2
            };
            Some(words.get(v).ok_or(INVALID_OPERATION)?[lane][0])
        }
        _ => return Err(INVALID_OPERATION),
    };
    if expansion.is_some() {
        Ok((state, true))
    } else {
        Ok((packet.triangle_state(v, state), false))
    }
}
