//! Vertex capture and variable-rate geometry are private JS1 stages. There
//! is one publication point for the segments, packed vertices and indirect
//! command. Neither output counts nor shader values cross the CPU here.

use super::{Buffer, Device, Fence, MemoryKind, Program, invalid, polygon::launch};
use crate::{MAX_FEEDBACK_VERTICES, Vertex, submit::ImageUse};
use g31_compiler::geometry::{Arena, Pipeline, Region, Stage};
use std::{io, time::Duration};
#[cfg(test)]
mod tests;

/// The three buffers belong to one geometry generation. All accessors
/// return the same completion fence because the scan writes into the
/// segment arena and the final stage still reads its prefix sums.
#[derive(Debug)]
pub struct GeometryOutput {
    vertices: Buffer,
    indirect: Buffer,
    segments: Buffer,
    counter: Option<Buffer>,
    done: Fence,
    width: u32,
    primitive_capacity: u32,
}
impl GeometryOutput {
    #[cfg(test)]
    pub(in crate::triangle) fn fixture(device: &Device, width: u32, capacity: u32) -> Self {
        Self {
            vertices: Buffer::retirement_fixture(device),
            indirect: Buffer::retirement_fixture_at(device, 2),
            segments: Buffer::retirement_fixture_at(device, 3),
            counter: None,
            done: crate::submit::faults::test_fence(device, crate::Status::Success),
            width,
            primitive_capacity: capacity,
        }
    }
    /// Dense triangle, line or point list. Padding is outside the draw count.
    pub fn vertices(&self) -> &Buffer {
        &self.vertices
    }
    /// DrawArraysIndirectCommand followed by the four unsigned counters.
    pub fn indirect(&self) -> &Buffer {
        &self.indirect
    }
    /// Original per-invocation payloads followed by the inclusive scan.
    pub fn segments(&self) -> &Buffer {
        &self.segments
    }
    /// The GS updates this u32 once per user atomic instruction.
    pub fn counter(&self) -> Option<&Buffer> {
        self.counter.as_ref()
    }
    /// Number of physical list slots before accounting for the actual
    /// GPU-generated indirect count. Padding of the final lane is excluded.
    pub fn primitive_capacity(&self) -> u32 {
        self.primitive_capacity
    }
    /// Bind the same fragment program to a passthrough VS. Only compacted
    /// storage can select this fetch layout. No count or vertex is mapped.
    pub fn expanded<'a>(&self, program: &'a Program) -> io::Result<super::polygon::Expanded<'a>> {
        super::polygon::Expanded::geometry(
            program,
            &self.vertices,
            &self.indirect,
            self.width,
            self.primitive_capacity,
            &self.done,
        )
    }
    pub fn vertex_fence(&self) -> &Fence {
        &self.done
    }
    pub fn segment_fence(&self) -> &Fence {
        &self.done
    }
    pub fn indirect_fence(&self) -> &Fence {
        &self.done
    }
    pub fn wait(&self, timeout: Duration) -> io::Result<()> {
        self.done.wait(timeout)
    }
}

const HEADER: u32 = 16;
const VERTEX: u32 = 48;
const INDIRECT: u32 = 32;
const NAMES: [Arena; 6] = [
    Arena::Input,
    Arena::Segments,
    Arena::ScanA,
    Arena::ScanB,
    Arena::Vertices,
    Arena::Indirect,
];
fn index(arena: Arena) -> usize {
    match arena {
        Arena::Input => 0,
        Arena::Segments => 1,
        Arena::ScanA => 2,
        Arena::ScanB => 3,
        Arena::Vertices => 4,
        Arena::Indirect => 5,
    }
}
fn multiply(n: u32, stride: u32) -> io::Result<u32> {
    n.checked_mul(stride)
        .filter(|&bytes| bytes != 0)
        .ok_or(invalid("invalid geometry buffer size"))
}

struct Shape {
    sizes: [u32; 6],
    groups: u32,
    segments: u32,
    payload: u32,
    rounds: usize,
    lanes: u32,
}
impl Shape {
    fn validate(
        p: &Pipeline<'_>,
        program: &Program,
        uniforms: usize,
        vertices: usize,
    ) -> io::Result<Self> {
        let feedback = program
            .feedback()
            .ok_or(invalid("geometry requires captured clip positions"))?;
        if uniforms != program.uniform_words()
            || feedback.strides() != [16]
            || feedback.outputs().len() != 1
            || feedback.outputs()[0].name != "gl_Position"
            || feedback.outputs()[0].components != 4
            || feedback.outputs()[0].buffer != 0
            || feedback.outputs()[0].offset != 0
        {
            return Err(invalid("expected a single homogeneous position output"));
        }
        let groups = p.primitives();
        let segments = p.segments();
        let capacity = p.capacity();
        if !(1..=65535).contains(&groups)
            || !(1..=65535).contains(&segments)
            || !segments.is_multiple_of(groups)
            || !(1..=3).contains(&p.output_vertices())
            || capacity == 0
            || !capacity.is_multiple_of(p.output_vertices())
            || vertices > MAX_FEEDBACK_VERTICES
            || multiply(groups, p.input_vertices())? as usize != vertices
        {
            return Err(invalid("invalid geometry primitive or invocation count"));
        }
        let rounds = (segments.next_power_of_two().ilog2() as usize).max(1);
        let payload = multiply(segments, p.segment_stride())?;
        let scan = multiply(segments, HEADER)?;
        let total = payload
            .checked_add(scan)
            .filter(|&n| n <= 1 << 26)
            .ok_or(invalid("geometry gather exceeds the exact word range"))?;
        let lanes = capacity.min(64);
        let packed = multiply(
            multiply(segments, lanes)?,
            multiply(capacity.div_ceil(lanes), VERTEX)?,
        )?;
        let expected = [
            multiply(vertices as u32, 16)?,
            total,
            scan,
            if rounds > 1 { scan } else { 0 },
            packed,
            INDIRECT,
        ];
        let mut sizes = [0; 6];
        for (name, bytes) in p.arenas() {
            let slot = &mut sizes[index(name)];
            if *slot != 0 || bytes == 0 || !bytes.is_multiple_of(16) {
                return Err(invalid("empty or duplicate geometry allocation"));
            }
            *slot = bytes;
        }
        if sizes != expected {
            return Err(invalid("inconsistent geometry allocation layout"));
        }
        Ok(Self {
            sizes,
            groups,
            segments,
            payload,
            rounds,
            lanes,
        })
    }

    // Check producer order and suballocation boundaries independently
    // from the shader. Each scan reads a fully written table. Its final
    // destination is adjacent to, never on top of, the original payload.
    fn schedule(&self, stages: &[Stage<'_>], first: u32, per_instance: u32) -> io::Result<()> {
        use Arena::*;
        let size = |name| self.sizes[index(name)];
        let full = |arena| (arena, 0, size(arena));
        let raw = (Segments, 0, self.payload);
        let tail = (Segments, self.payload, size(ScanA));
        if stages.len() != self.rounds + 4
            || !(1..=1 << 24).contains(&per_instance)
            || first > (1 << 24) - self.groups
        {
            return Err(invalid("invalid geometry stages or primitive ID origin"));
        }
        let range = |r: Region| (r.arena, r.offset, r.bytes);
        let mut table = ScanA;
        for (i, s) in stages.iter().enumerate() {
            let (input, output, groups, local) = if i == 0 {
                if s.uniforms != [first as f32, per_instance as f32] {
                    return Err(invalid("unexpected geometry invocation uniforms"));
                }
                (full(Input), raw, self.groups, self.segments / self.groups)
            } else if i == 1 {
                (raw, full(ScanA), self.segments, 1)
            } else if i <= self.rounds + 1 {
                if !s.kernel.gathers_records() || s.uniforms != [(1u32 << (i - 2)) as f32] {
                    return Err(invalid("invalid prefix scan distance"));
                }
                let from = full(table);
                table = if table == ScanA { ScanB } else { ScanA };
                (
                    from,
                    if i == self.rounds + 1 {
                        tail
                    } else {
                        full(table)
                    },
                    self.segments,
                    1,
                )
            } else if i == self.rounds + 2 {
                if !s.kernel.gathers_words() {
                    return Err(invalid("missing packed vertex gather"));
                }
                (full(Segments), full(Vertices), self.segments, self.lanes)
            } else {
                (tail, full(Indirect), 1, 1)
            };
            if range(s.input) != input
                || range(s.output) != output
                || s.groups != groups
                || s.kernel.local() != local
                || s.uniforms.len() != s.kernel.uniform_words()
                || i != 0 && s.kernel.uses_counter()
                || s.input.arena == s.output.arena
                || multiply(s.groups, s.kernel.input_stride())? != s.input.bytes
                || multiply(
                    multiply(s.groups, s.kernel.local())?,
                    s.kernel.output_stride(),
                )? != s.output.bytes
            {
                return Err(invalid(
                    "geometry stage reads an unwritten range or has the wrong grid",
                ));
            }
        }
        Ok(())
    }
}

// Each command is consumed once. A failure must not restart the capture
// or publish an accepted prefix. Only the final indirect job owns the
// public write leases, including the optional counter.
fn submit_chain<C, F>(
    mut stages: Vec<C>,
    capture: impl FnOnce() -> io::Result<F>,
    mut send: impl FnMut(C, &F, bool) -> io::Result<F>,
) -> io::Result<F> {
    let indirect = stages
        .pop()
        .ok_or(invalid("missing geometry draw command"))?;
    let mut ready = capture()?;
    for stage in stages {
        ready = send(stage, &ready, false)?;
    }
    send(indirect, &ready, true)
}

impl Device {
    /// Run the linked VS once, then emit, scan, compact and generate
    /// the indirect draw entirely on JS1. An error can follow an accepted
    /// private prefix. Drop it without exposing buffers or replaying jobs.
    #[allow(
        clippy::too_many_arguments,
        reason = "The geometry grid carries both draw and instance origins"
    )]
    pub fn expand_geometry(
        &self,
        program: &Program,
        values: &[f32],
        vertices: &[Vertex],
        geometry: &Pipeline<'_>,
        first_primitive: u32,
        per_instance: u32,
        inputs: &[&Fence],
    ) -> io::Result<GeometryOutput> {
        self.expand_geometry_with_counter(
            program,
            values,
            vertices,
            geometry,
            first_primitive,
            per_instance,
            inputs,
            0,
        )
    }
    /// Initialize a private atomic location from the caller's SSBO value.
    /// Only the GS stage sees its VA. Scan passes have no side effects on it.
    #[allow(
        clippy::too_many_arguments,
        reason = "The same geometry dispatch with an explicit initial atomic value"
    )]
    pub fn expand_geometry_with_counter(
        &self,
        program: &Program,
        values: &[f32],
        vertices: &[Vertex],
        geometry: &Pipeline<'_>,
        first_primitive: u32,
        per_instance: u32,
        inputs: &[&Fence],
        initial: u32,
    ) -> io::Result<GeometryOutput> {
        let shape = Shape::validate(geometry, program, values.len(), vertices.len())?;
        let stages = geometry
            .stages(first_primitive, per_instance)
            .map_err(io::Error::other)?;
        shape.schedule(&stages, first_primitive, per_instance)?;
        let mut buffers: [Option<Buffer>; 6] = Default::default();
        for name in NAMES {
            let bytes = shape.sizes[index(name)];
            if bytes != 0 {
                buffers[index(name)] = Some(self.allocate(bytes, MemoryKind::Data)?);
            }
        }
        let bo = |name| {
            buffers[index(name)]
                .as_ref()
                .ok_or(invalid("missing geometry buffer"))
        };
        let counter = if stages[0].kernel.uses_counter() {
            let counter = self.allocate(4, MemoryKind::Data)?;
            counter.write(0, &initial.to_le_bytes())?;
            Some(counter)
        } else {
            None
        };
        // No ioctl can execute work before all descriptors, resources,
        // hidden gather bounds and graph references have been checked.
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(stages.len())
            .map_err(io::Error::other)?;
        for (i, stage) in stages.iter().enumerate() {
            let plan = launch::Plan::compute(
                stage.kernel,
                stage.groups,
                &stage.uniforms,
                self.info(),
                [stage.input.offset, stage.output.offset],
            )?;
            commands.push(plan.prepare(
                self,
                bo(stage.input.arena)?,
                bo(stage.output.arena)?,
                counter.as_ref().filter(|_| i == 0),
            )?);
        }
        let packed = bo(Arena::Vertices)?;
        let counters = bo(Arena::Indirect)?;
        let raw = bo(Arena::Segments)?;
        // Scan targets alternate between two private BOs. The job
        // dependencies establish write-after-read order without obtaining
        // a second writer lease on an earlier, still active scan target.
        let outputs = [packed, counters, raw, counter.as_ref().unwrap_or(raw)];
        let outputs = &outputs[..3 + usize::from(counter.is_some())];
        let done = submit_chain(
            commands,
            || self.transform_feedback(program, values, vertices, &[bo(Arena::Input)?], inputs),
            |cmd, ready, last| {
                cmd.submit(
                    self,
                    ready,
                    if last {
                        ImageUse::Feedback(outputs)
                    } else {
                        ImageUse::None
                    },
                )
            },
        )?;
        Ok(GeometryOutput {
            vertices: packed.clone(),
            indirect: counters.clone(),
            segments: raw.clone(),
            counter,
            done,
            width: geometry.output_vertices(),
            primitive_capacity: geometry.segments()
                * (geometry.capacity() / geometry.output_vertices()),
        })
    }
}
