//! Indirect draws use one immutable command layout and a private, fixed-capacity
//! stream. JS1 can enable prevalidated job types and fill their selected FAU
//! words. Only the subsequent geometry and fragment work may consume them.
use super::{
    Buffer, Device, Fence, GEOMETRY_BYTES, ImageUse, Mapping, MemoryKind, Program, SampleMode,
    SampleReads, Stage, invalid,
};
use crate::{
    submit::{Continuation, RenderWrite, Reservation},
    triangle::vertices::Source,
};
use g31_bifrost::{
    COMPUTE_BYTES,
    draw_indirect::{Addresses, Plan, Prepared, SCRATCH_BYTES, STREAM_OFFSET, Span},
};
use g31_execution::{Address, AddressSpace, Chain, CheckedChain};
use std::{io, ops::Range, sync::Arc};

mod graph;
use graph::{Inputs, Private};

/// One bounded slice of a logical command. All offsets and binding sizes
/// are in bytes. A repeated submission gets fresh geometry and scratch.
#[derive(Clone, Copy)]
pub struct IndirectBatch<'a> {
    pub program: &'a Program,
    pub command: &'a Buffer,
    pub command_offset: u64,
    pub vertices: &'a Buffer,
    pub vertex_offset: u64,
    pub vertex_bytes: u64,
    pub stride: u32,
    pub attribute: u32,
    /// Index binding, byte offset, byte length and element width.
    /// GLES also accepts one-byte indices without primitive restart.
    pub indices: Option<(&'a Buffer, u64, u64, u32)>,
    pub draw_index: u32,
    pub robust: bool,
    /// Whether the command may specify a nonzero first instance.
    pub first_instance: bool,
    /// Start and length of this slice in vertices, before index lookup.
    pub first_lane: u32,
    pub count: u32,
    pub instance: u32,
    pub max_instances: u32,
    pub max_vertices: u32,
    /// GPU draw count word and byte offset. For counted commands draw_index
    /// is the absolute ordinal in the caller's range 0..maxDrawCount.
    pub count_buffer: Option<(&'a Buffer, u64)>,
}

impl IndirectBatch<'_> {
    pub(in crate::triangle) fn validate_gles(
        &self,
        size: [u32; 2],
        mode: SampleMode,
        state: crate::RasterState,
    ) -> io::Result<()> {
        if self.count_buffer.is_some() || self.first_instance || self.draw_index != 0 {
            return Err(invalid("unsupported GLES indirect command"));
        }
        crate::validate_gles_indirect(self.program, size, mode == SampleMode::Layered4, state)
    }

    fn plan(&self, restore: u32) -> io::Result<Plan> {
        if !self.count.is_multiple_of(3)
            || self.indices.is_some_and(|(_, offset, _, w)| {
                !matches!(w, 1 | 2 | 4) || !offset.is_multiple_of(u64::from(w))
            })
        {
            return Err(invalid("invalid indirect triangle count or index width"));
        }
        Ok(Plan {
            width: self.indices.map_or(0, |(_, _, _, width)| width),
            triangles: self.count / 3,
            first_lane: self.first_lane,
            restore,
            instance: self.instance,
            max_instances: self.max_instances,
            max_vertices: self.max_vertices,
            stride: self.stride,
            attribute: self.attribute,
            robust: self.robust,
            first_instance: self.first_instance,
            counted: self.count_buffer.is_some(),
            draw_index: self.draw_index,
            draw_slots: self.program.draw_slots(),
        })
    }

    pub(in crate::triangle) fn validate(
        &self,
        d: &Device,
        dst: &Buffer,
        output: Range<u64>,
        keep: bool,
        mode: SampleMode,
    ) -> io::Result<()> {
        let restore = if keep { 2 * mode.color_planes() } else { 0 };
        self.plan(restore)?
            .code_bytes()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        if self.program.sampler().is_some()
            || self.sources().any(|b| {
                b.file_id() != d.id()
                    || !b.address_data()
                    || b.shares_image(dst) && b.mapping() != dst.mapping()
            })
        {
            return Err(invalid("invalid indirect vertex source"));
        }
        Inputs::new(self).validate(dst.mapping(), output, self.attribute)
    }

    fn sources(&self) -> impl Iterator<Item = &Buffer> {
        [
            Some(self.command),
            Some(self.vertices),
            self.indices.map(|i| i.0),
            self.count_buffer.map(|c| c.0),
        ]
        .into_iter()
        .flatten()
    }

    // A group retains its inputs between slices. Each helper also keeps
    // its exact GPU reads pinned if the group wait is abandoned.
    pub(in crate::triangle) fn reads(
        &self,
        dst: &Buffer,
        handles: Option<&[u32]>,
    ) -> io::Result<SampleReads> {
        let mut planes: Vec<&Buffer> = Vec::new();
        planes.try_reserve_exact(4).map_err(io::Error::other)?;
        for bo in [
            Some(self.command),
            (self.vertex_bytes >= 8).then_some(self.vertices),
            self.indices.filter(|v| v.2 >= u64::from(v.3)).map(|v| v.0),
            self.count_buffer.map(|v| v.0),
        ]
        .into_iter()
        .flatten()
        {
            // Disjoint reads in the destination share its exclusive lease.
            if handles.is_none_or(|h| h.contains(&bo.handle()))
                && !bo.shares_image(dst)
                && !planes.iter().any(|other| bo.shares_image(other))
            {
                planes.push(bo);
            }
        }
        SampleReads::acquire(&planes)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "The checked graphics graphs and their private GPU allocations remain linked"
    )]
    pub(super) fn submit(
        self,
        d: &Device,
        geometry: &Buffer,
        source: Source<'_>,
        dst: &Buffer,
        records: &mut [[u8; GEOMETRY_BYTES]],
        graphics: Graphics,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        let plan = self.plan(source.stream.first_application_draw() as u32)?;
        let scratch = source.buffer;
        let job = d.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let code = d.allocate(
            plan.code_bytes().map_err(io::Error::other)? as u32,
            MemoryKind::Code,
        )?;
        let private = Private {
            job: job.mapping(),
            code: code.mapping(),
            scratch: scratch.mapping(),
            geometry: geometry.mapping(),
        };
        let inputs = Inputs::new(&self);
        let prepared = inputs.prepare(plan, private)?;
        let (space, chain) = inputs.graph(plan, private, &prepared)?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        let mut available = vec![&job, &code, geometry, scratch];
        available.extend(self.sources());
        let bos = references(&checked, &available)?;
        let reads = self.reads(dst, Some(checked.handles()))?;
        let writer = RenderWrite::intermediate(scratch, graphics.writer.clone())?;
        let [helper, vertex, fragment] = d.reserve_draw()?;
        let result = fragment.defer();
        let device = d.clone();
        let draw = Continuation::new(&result, move |ready| {
            graphics.submit(&device, ready, vertex, fragment)
        });

        let mut arena = Vec::new();
        arena
            .try_reserve_exact(SCRATCH_BYTES as usize)
            .map_err(io::Error::other)?;
        arena.resize(SCRATCH_BYTES as usize, 0);
        prepared.initialize(&mut arena).map_err(io::Error::other)?;
        prepared.arm(records).map_err(io::Error::other)?;
        // This is the sole upload. Neither continuation holds the CPU
        // prototype, and no DMA consumer can begin until audit succeeds.
        geometry.write(0, records.as_flattened())?;
        scratch.write_with(0, &arena, Some(writer.guard()?))?;
        job.write(0, prepared.job())?;
        code.write(0, prepared.code())?;
        let pin = writer.clone();
        let output = scratch.clone();
        let mut read = crate::timing::job_reader(d);
        let check = Box::new(move || {
            verify(
                &prepared,
                &mut arena,
                |bytes| read(&job, bytes),
                |at, bytes| output.read_with(at, bytes, Some(pin.guard()?)),
            )
        });
        d.submit_checked(
            &checked,
            &bos.iter().collect::<Vec<_>>(),
            deps,
            Stage::VertexTiler,
            ImageUse::PrepareDraw(reads, writer, draw),
            Some(helper),
            Some(check),
        )?;
        Ok(result)
    }
}

fn verify(
    p: &Prepared,
    arena: &mut [u8],
    read_job: impl FnOnce(&mut [u8]) -> io::Result<()>,
    mut read: impl FnMut(u64, &mut [u8]) -> io::Result<()>,
) -> io::Result<()> {
    if arena.len() != SCRATCH_BYTES as usize {
        return Err(invalid("invalid draw completion arena"));
    }
    let mut job = [0; COMPUTE_BYTES];
    read_job(&mut job)?;
    let (prefix, tail) = arena.split_at_mut(STREAM_OFFSET as usize);
    let suffix = &mut tail[p.stream().bytes as usize..];
    read(0, prefix)?;
    read(STREAM_OFFSET + p.stream().bytes, suffix)?;
    p.completed_parts(&job, prefix, suffix)
        .map_err(io::Error::other)
}

fn references(chain: &CheckedChain<'_>, pool: &[&Buffer]) -> io::Result<Vec<Buffer>> {
    let mut objects = Vec::new();
    objects
        .try_reserve_exact(chain.handles().len())
        .map_err(io::Error::other)?;
    for (i, (&handle, reservation)) in chain.handles().iter().zip(chain.reservations()).enumerate()
    {
        let b = pool
            .iter()
            .copied()
            .find(|b| {
                b.handle() == handle
                    && b.file_id() == chain.file()
                    && b.reservation_id() == reservation
                    && b.generation() == chain.generations()[i]
                    && b.size() == chain.sizes()[i]
                    && b.gpu_va() == chain.gpu_vas()[i]
            })
            .ok_or(invalid("missing indirect draw allocation"))?;
        objects.push(b.clone());
    }
    Ok(objects)
}

// Own the already validated graph, native programs and all render leases.
// No caller-owned binding, shader or command pointer crosses retirement.
pub(super) struct Graphics {
    first: CheckedChain<'static>,
    second: CheckedChain<'static>,
    vt: Vec<Buffer>,
    fs: Vec<Buffer>,
    samples: SampleReads,
    writer: Arc<RenderWrite>,
}
impl Graphics {
    pub(super) fn new(
        (space, first, second): (AddressSpace, Chain, Chain),
        pool: &[&Buffer],
        samples: SampleReads,
        writer: Arc<RenderWrite>,
    ) -> io::Result<Self> {
        // Traverse on the submitting thread, before arming the helper.
        // Retain compact proofs and BO pins, never the large edge lists.
        let space = Arc::new(space);
        let first = space.check_shared(&first).map_err(io::Error::other)?;
        let second = space.check_shared(&second).map_err(io::Error::other)?;
        let vt = references(&first, pool)?;
        let fs = references(&second, pool)?;
        Ok(Self {
            first,
            second,
            vt,
            fs,
            samples,
            writer,
        })
    }
    fn submit(
        self,
        d: &Device,
        ready: &Fence,
        vertex: Reservation,
        fragment: Reservation,
    ) -> io::Result<Fence> {
        // submit_reserved rechecks handles, generations, reservations, VAs and sizes
        // against the allocations still pinned by these two stages.
        crate::submit::resume_graphics(
            ready,
            self.writer,
            self.samples,
            |dep, usage| {
                d.submit_reserved(
                    &self.first,
                    &self.vt.iter().collect::<Vec<_>>(),
                    &[dep],
                    Stage::VertexTiler,
                    usage,
                    Some(vertex),
                )
            },
            |dep, usage| {
                d.submit_reserved(
                    &self.second,
                    &self.fs.iter().collect::<Vec<_>>(),
                    &[dep],
                    Stage::Fragment,
                    usage,
                    Some(fragment),
                )
            },
        )
    }
}
