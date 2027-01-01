//! Vertex-only transform feedback on JS1. The host expands attributes in
//! primitive order. The linked shader writes all captured varying values.
#[cfg(test)]
mod tests;
mod trig;

/// The GL front end expands up to 65,536 input triangles per draw.
pub const MAX_FEEDBACK_VERTICES: usize = 196_608;

/// One expanded vertex in primitive order. Only linked attribute lanes
/// are uploaded. Absent position lanes have GL's zero and one defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vertex {
    pub position: [f32; 4],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}
impl Default for Vertex {
    fn default() -> Self {
        Self {
            position: [0., 0., 0., 1.],
            uv: [0., 0.],
            color: [1.; 4],
        }
    }
}

use crate::{Buffer, Device, Fence, MemoryKind, Stage, invalid, submit::ImageUse};
use g31_bifrost::{
    feedback::{self, JOB_BYTES, Job, MAX_STREAMS, MAX_VARYINGS, Stream, Varying},
    isa::PREFETCH_PADDING,
};
use g31_compiler::graphics::Program;
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::io;

// Sixteen vertices align even a scalar varying to a cache line. Retain
// complete pairs and triples at every internal boundary as well.
const STEP: u32 = feedback::MAX_VERTICES / 48 * 48;
const _: () = assert!(STEP > 0 && JOB_BYTES.is_multiple_of(64));
type Record = [u8; JOB_BYTES];

#[derive(Clone, Copy)]
struct Format {
    width: u8,
    uv: bool,
    color: bool,
}
impl Format {
    fn new(width: u8, uv: bool, color: bool) -> io::Result<Self> {
        if !(2..=4).contains(&width) || color && (!uv || width == 2) {
            return Err(invalid("invalid feedback input layout"));
        }
        Ok(Self { width, uv, color })
    }
    fn attributes(self) -> u8 {
        1 + u8::from(self.width > 2 && self.uv) + u8::from(self.color)
    }
    fn stride(self) -> u32 {
        u32::from(self.attributes()) * 16
    }
    fn pack(self, vertices: &[Vertex]) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        out.try_reserve_exact(
            vertices
                .len()
                .checked_mul(self.stride() as usize)
                .ok_or_else(|| invalid("vertex upload too large"))?,
        )
        .map_err(io::Error::other)?;
        let mut attribute = |values: [f32; 4]| {
            for lane in values {
                out.extend_from_slice(&lane.to_le_bytes());
            }
        };
        for v in vertices {
            let [x, y, z, w] = v.position;
            let [s, t] = v.uv;
            if self.width == 2 {
                attribute(if self.uv {
                    [x, y, s, t]
                } else {
                    [x, y, 0., 1.]
                });
            } else {
                attribute([x, y, z, if self.width == 4 { w } else { 1. }]);
                if self.uv {
                    attribute([s, t, 0., 1.]);
                }
                if self.color {
                    attribute(v.color);
                }
            }
        }
        Ok(out)
    }
}

struct Plan<'a> {
    count: u32,
    format: Format,
    code: &'a [u8],
    push: Vec<u32>,
    strides: &'a [u32],
    varyings: Vec<Varying>,
}

#[derive(Clone, Copy)]
struct Storage<'a> {
    jobs: Mapping,
    code: Mapping,
    input: Mapping,
    targets: &'a [Mapping],
}

struct Slice<'a> {
    first: u32,
    address: u64,
    index: u16,
    next: u64,
    job: Job<'a>,
}

impl<'a> Plan<'a> {
    fn new(p: &'a Program, values: &[f32], count: usize) -> io::Result<Self> {
        let f = p
            .feedback()
            .ok_or_else(|| invalid("no linked feedback outputs"))?;
        let code = f.code();
        let strides = f.strides();
        let outputs = f.outputs();
        if !(1..=MAX_FEEDBACK_VERTICES).contains(&count)
            || !(1..=MAX_STREAMS).contains(&strides.len())
            || !(1..=MAX_VARYINGS).contains(&outputs.len())
            || values.len() != p.uniform_words()
            || code.len() < 32 + PREFETCH_PADDING
            || code.len() > 8 << 20
            || !code.len().is_multiple_of(16)
            || code[code.len() - PREFETCH_PADDING..]
                .iter()
                .any(|&x| x != 0)
        {
            return Err(invalid("invalid feedback program or draw size"));
        }
        let mut varyings = Vec::new();
        varyings
            .try_reserve_exact(outputs.len())
            .map_err(io::Error::other)?;
        let mut cursor = [0u32; MAX_STREAMS];
        for field in outputs {
            let slot = usize::from(field.buffer);
            if slot >= strides.len()
                || field.offset != cursor[slot]
                || !(1..=4).contains(&field.components)
            {
                return Err(invalid("non-contiguous feedback varying"));
            }
            cursor[slot] += u32::from(field.components) * 4;
            varyings.push(Varying {
                buffer: field.buffer,
                offset: field.offset,
                components: field.components,
            });
        }
        if strides != &cursor[..strides.len()] || strides.contains(&0) {
            return Err(invalid("incomplete feedback output strides"));
        }
        let format = Format::new(
            p.position_components(),
            p.uv_attribute().is_some(),
            p.color_attribute().is_some(),
        )?;
        let push = f.push(values).map_err(io::Error::other)?;
        Ok(Self {
            count: count as u32,
            format,
            code,
            push,
            strides,
            varyings,
        })
    }
    fn slices(&self) -> u32 {
        1 + self
            .count
            .saturating_sub(feedback::MAX_VERTICES)
            .div_ceil(STEP)
    }
    fn outputs(&self, file: u64, outputs: &[Mapping]) -> io::Result<()> {
        if outputs.len() != self.strides.len() {
            return Err(invalid("feedback buffer count mismatch"));
        }
        for (i, (&m, &stride)) in outputs.iter().zip(self.strides).enumerate() {
            if m.file != file
                || !m.gpu_va.is_multiple_of(64)
                || u64::from(self.count) * u64::from(stride) > m.size
                || outputs[..i]
                    .iter()
                    .any(|b| b.handle == m.handle || b.reservation == m.reservation)
            {
                return Err(invalid("invalid feedback buffer ownership or size"));
            }
        }
        Ok(())
    }
    fn resources(&self, s: Storage<'_>) -> io::Result<AddressSpace> {
        self.outputs(s.jobs.file, s.targets)?;
        if s.jobs.size < u64::from(self.slices()) * JOB_BYTES as u64
            || s.input.size < u64::from(self.format.stride()) * u64::from(self.count)
        {
            return Err(invalid("truncated feedback input or job storage"));
        }
        s.code
            .executable(0, self.code.len() as u64)
            .map_err(io::Error::other)?;
        let control = [s.jobs, s.code, s.input];
        let mut space = AddressSpace::new(s.jobs.file);
        for (i, &m) in control.iter().enumerate() {
            if control[..i]
                .iter()
                .chain(s.targets)
                .any(|b| b.handle == m.handle || b.reservation == m.reservation)
            {
                return Err(invalid("aliased feedback control buffer"));
            }
            space.insert(m).map_err(io::Error::other)?;
        }
        for &m in s.targets {
            space.insert(m).map_err(io::Error::other)?;
        }
        Ok(space)
    }

    fn visit(
        &self,
        s: Storage<'_>,
        mut f: impl FnMut(Slice<'_>) -> io::Result<()>,
    ) -> io::Result<()> {
        for iteration in 0..self.slices() {
            let first = iteration * STEP;
            let last = iteration + 1 == self.slices();
            let vertices = if last { self.count - first } else { STEP };
            let address = s.jobs.gpu_va + u64::from(iteration) * JOB_BYTES as u64;
            let next = if last { 0 } else { address + JOB_BYTES as u64 };
            let offset = |stride: u32| u64::from(first) * u64::from(stride);
            let mut streams = [Stream::default(); MAX_STREAMS];
            for ((dst, m), &stride) in streams.iter_mut().zip(s.targets).zip(self.strides) {
                *dst = Stream {
                    gpu: m.gpu_va + offset(stride),
                    bytes: m.size - offset(stride),
                    stride,
                };
            }
            let job = Job {
                vertices,
                attributes: self.format.attributes(),
                code: s.code.gpu_va,
                code_bytes: self.code.len() as u64,
                input: s.input.gpu_va + offset(self.format.stride()),
                push: &self.push,
                streams: &streams[..self.strides.len()],
                varyings: &self.varyings,
            };
            f(Slice {
                first,
                address,
                index: (iteration + 1) as u16,
                next,
                job,
            })?;
        }
        Ok(())
    }

    fn encode(&self, s: Storage<'_>) -> io::Result<Vec<Record>> {
        self.resources(s)?;
        let mut data = Vec::new();
        data.try_reserve_exact(self.slices() as usize)
            .map_err(io::Error::other)?;
        self.visit(s, |part| {
            let image = part
                .job
                .encode_linked(part.address, part.index, part.next)
                .map_err(io::Error::other)?;
            data.push(image);
            Ok(())
        })?;
        Ok(data)
    }

    fn graph(&self, s: Storage<'_>, records: &[Record]) -> io::Result<(AddressSpace, Chain)> {
        if records.len() != self.slices() as usize {
            return Err(invalid("missing feedback job"));
        }
        let space = self.resources(s)?;
        let mut chain = Chain::new(Address::new(s.jobs.bo(), 0, 192));
        self.visit(s, |part| {
            let i = usize::from(part.index) - 1;
            let bytes = &records[i];
            let job = &part.job;
            job.validate_linked(part.address, part.index, part.next, bytes)
                .map_err(io::Error::other)?;
            if i == 0 {
                job.validate_shader(self.code).map_err(io::Error::other)?;
            }
            let at = |p: usize, n: usize| {
                Address::new(s.jobs.bo(), (i * JOB_BYTES + p) as u64, n as u64)
            };
            let ptr = |p: usize| u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap());
            let root = at(0, 192);
            let rsd = at(feedback::RSD, 64);
            let input = at(feedback::INPUT, 32);
            let output = at(feedback::OUTPUT, 16 * (s.targets.len() + 1));
            if part.next != 0 {
                chain.reference(root, at(JOB_BYTES, 192), ptr(24));
            }
            if !job.push.is_empty() {
                chain.reference(root, at(feedback::PUSH, 256), ptr(112));
            }
            chain.reference(root, rsd, ptr(120));
            chain.reference(root, input, ptr(128));
            chain.reference(
                root,
                at(feedback::ATTRIBUTES, 8 * usize::from(job.attributes)),
                ptr(136),
            );
            chain.reference(root, output, ptr(144));
            chain.reference(
                root,
                at(feedback::VARYINGS, 8 * job.varyings.len()),
                ptr(152),
            );
            chain.reference(root, at(feedback::TLS, 32), ptr(176));
            chain.reference(
                rsd,
                Address::new(s.code.bo(), 0, job.code_bytes),
                ptr(feedback::RSD),
            );
            let record = |base| [ptr(base), ptr(base + 8)];
            chain
                .vertex_stream(
                    input,
                    s.input,
                    part.first,
                    job.vertices,
                    self.format.stride(),
                    record(feedback::INPUT),
                )
                .map_err(io::Error::other)?;
            for (slot, (&target, &stride)) in s.targets.iter().zip(self.strides).enumerate() {
                chain
                    .vertex_stream(
                        output,
                        target,
                        part.first,
                        job.vertices,
                        stride,
                        record(feedback::OUTPUT + 16 * slot),
                    )
                    .map_err(io::Error::other)?;
            }
            Ok(())
        })?;
        Ok((space, chain))
    }
}

impl Device {
    /// Run the linked transform feedback variant over expanded vertices.
    /// Supply one fresh native data BO per nonempty stream. Each starts at
    /// byte zero and stores exactly vertex_count × linked_stride bytes.
    /// All outputs stay unavailable until the shared fence retires.
    pub fn transform_feedback(
        &self,
        program: &Program,
        uniforms: &[f32],
        vertices: &[Vertex],
        targets: &[&Buffer],
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        let plan = Plan::new(program, uniforms, vertices.len())?;
        self.submit_feedback(plan, vertices, targets, inputs)
    }

    fn submit_feedback(
        &self,
        plan: Plan<'_>,
        vertices: &[Vertex],
        targets: &[&Buffer],
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        if vertices.len() != plan.count as usize {
            return Err(invalid("feedback vertex count mismatch"));
        }
        if targets.len() != plan.strides.len() {
            return Err(invalid("missing feedback output BO"));
        }
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(targets.len())
            .map_err(io::Error::other)?;
        for (i, target) in targets.iter().enumerate() {
            if !target.transfer_data()
                || target.is_imported()
                || targets[..i].iter().any(|other| target.shares_image(other))
            {
                return Err(invalid("expected distinct native feedback output buffers"));
            }
            outputs.push(target.mapping());
        }
        plan.outputs(self.id(), &outputs)?;
        let input = self.allocate(plan.count * plan.format.stride(), MemoryKind::Data)?;
        let jobs = self.allocate(plan.slices() * JOB_BYTES as u32, MemoryKind::Data)?;
        let code = self.allocate(plan.code.len() as u32, MemoryKind::Code)?;
        let storage = Storage {
            jobs: jobs.mapping(),
            code: code.mapping(),
            input: input.mapping(),
            targets: &outputs,
        };
        let records = plan.encode(storage)?;
        let (space, graph) = plan.graph(storage, &records)?;
        let checked = space.check(&graph).map_err(io::Error::other)?;
        input.write(0, &plan.format.pack(vertices)?)?;
        code.write(0, plan.code)?;
        jobs.write(0, records.as_flattened())?;
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(3 + targets.len())
            .map_err(io::Error::other)?;
        buffers.extend([&jobs, &code, &input]);
        buffers.extend_from_slice(targets);
        self.submit_inner(
            &checked,
            &buffers,
            inputs,
            Stage::VertexTiler,
            ImageUse::Feedback(targets),
        )
    }
}
