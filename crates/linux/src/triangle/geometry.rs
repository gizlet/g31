//! Vertex capture and variable-rate geometry are private JS1 stages. There
//! is one publication point for the segments, packed vertices and indirect
//! command. Neither output counts nor shader values cross the CPU here.

use super::{Buffer, Device, Fence, MemoryKind, Program, invalid, polygon::launch};
use crate::{MAX_FEEDBACK_VERTICES, Vertex, submit::ImageUse};
use g31_compiler::geometry::{Arena, Pipeline, Region, Stage};
use std::{io, time::Duration};
mod tessellation;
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
    /// The control or geometry shader updates this u32 on the GPU.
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
const NAMES: [Arena; 11] = [
    Arena::Input,
    Arena::Segments,
    Arena::ScanA,
    Arena::ScanB,
    Arena::Vertices,
    Arena::Indirect,
    Arena::Control,
    Arena::Evaluated,
    Arena::RankA,
    Arena::RankB,
    Arena::Ranked,
];
fn index(arena: Arena) -> usize {
    match arena {
        Arena::Input => 0,
        Arena::Segments => 1,
        Arena::ScanA => 2,
        Arena::ScanB => 3,
        Arena::Vertices => 4,
        Arena::Indirect => 5,
        Arena::Control => 6,
        Arena::Evaluated => 7,
        Arena::RankA => 8,
        Arena::RankB => 9,
        Arena::Ranked => 10,
    }
}
fn multiply(n: u32, stride: u32) -> io::Result<u32> {
    n.checked_mul(stride)
        .filter(|&bytes| bytes != 0)
        .ok_or_else(|| invalid("invalid geometry buffer size"))
}

const EXACT: u32 = 1 << 24;
const STORAGE_LIMIT: u64 = 128 << 20;

type Steps<'a, 'b> = std::slice::Iter<'a, Stage<'b>>;

fn next<'a, 'b>(steps: &mut Steps<'a, 'b>) -> io::Result<&'a Stage<'b>> {
    steps
        .next()
        .ok_or_else(|| invalid("missing geometry pipeline stage"))
}

// Validate the physical grid and the logical read range independently.
// No user uniforms or counter can accidentally leak into an internal pass.
fn stage(
    s: &Stage<'_>,
    input: Region,
    output: Region,
    grid: [u32; 3],
    uniforms: &[f32],
    counter: bool,
) -> io::Result<()> {
    let [groups, local, sharing] = grid;
    if s.input != input
        || s.output != output
        || input.arena == output.arena
        || s.groups != groups
        || s.kernel.local() != local
        || s.kernel.groups_per_record() != sharing
        || !sharing.is_power_of_two()
        || !groups.is_multiple_of(sharing)
        || s.uniforms != uniforms
        || uniforms.len() != s.kernel.uniform_words()
        || s.kernel.uses_counter() != counter
        || multiply(groups / sharing, s.kernel.input_stride())? != input.bytes
        || s.kernel.input_bytes(groups).map_err(io::Error::other)? != input.bytes
        || multiply(multiply(groups, local)?, s.kernel.output_stride())? != output.bytes
    {
        return Err(invalid(
            "geometry stage reads an unwritten range or has the wrong grid",
        ));
    }
    Ok(())
}

struct Shape {
    sizes: [u32; NAMES.len()],
    groups: u32,
    segments: u32,
    lanes: u32,
    width: u32,
    primitive_capacity: u32,
}
fn capture_input(program: &Program, uniforms: usize, vertices: usize) -> io::Result<u32> {
    let feedback = program
        .feedback()
        .ok_or_else(|| invalid("geometry requires captured clip positions"))?;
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
    if !(1..=MAX_FEEDBACK_VERTICES).contains(&vertices) {
        return Err(invalid("invalid position capture count"));
    }
    multiply(vertices as u32, 16)
}
impl Shape {
    fn whole(&self, name: Arena) -> Region {
        Region {
            arena: name,
            offset: 0,
            bytes: self.sizes[index(name)],
        }
    }

    // The count pass only writes the four-word headers. Each subsequent
    // rank pass alternates between independent tables. Its final output
    // occupies a nonoverlapping suffix of the original payload BO.
    fn scan_storage(
        &mut self,
        name: Arena,
        tables: [Arena; 2],
        n: u32,
        stride: u32,
    ) -> io::Result<()> {
        let records = multiply(n, stride)?;
        let scan = multiply(n, HEADER)?;
        let total = records
            .checked_add(scan)
            .filter(|&b| b <= EXACT * 4)
            .ok_or_else(|| invalid("geometry gather exceeds the exact word range"))?;
        self.sizes[index(name)] = total;
        self.sizes[index(tables[0])] = scan;
        self.sizes[index(tables[1])] = if n > 2 { scan } else { 0 };
        Ok(())
    }

    fn output(
        input: u32,
        groups: u32,
        segments: u32,
        width: u32,
        capacity: u32,
        stride: u32,
    ) -> io::Result<Self> {
        if !(1..=65535).contains(&groups)
            || !(1..=65535).contains(&segments)
            || !segments.is_multiple_of(groups)
            || !(1..=3).contains(&width)
            || !capacity.is_multiple_of(width)
            || multiply(capacity, VERTEX)?.checked_add(HEADER) != Some(stride)
        {
            return Err(invalid("invalid geometry primitive or invocation count"));
        }
        let lanes = capacity.min(64);
        let mut out = Self {
            sizes: [0; NAMES.len()],
            groups,
            segments,
            lanes,
            width,
            primitive_capacity: multiply(segments, capacity / width)?,
        };
        out.sizes[index(Arena::Input)] = input;
        out.sizes[index(Arena::Vertices)] = multiply(
            multiply(segments, lanes)?,
            multiply(capacity.div_ceil(lanes), VERTEX)?,
        )?;
        out.sizes[index(Arena::Indirect)] = INDIRECT;
        out.scan_storage(
            Arena::Segments,
            [Arena::ScanA, Arena::ScanB],
            segments,
            stride,
        )?;
        Ok(out)
    }
    fn check_arenas(&self, arenas: impl Iterator<Item = (Arena, u32)>) -> io::Result<()> {
        let mut actual = [0; NAMES.len()];
        for (name, bytes) in arenas {
            let slot = &mut actual[index(name)];
            if *slot != 0 || bytes == 0 || !bytes.is_multiple_of(16) {
                return Err(invalid("empty or duplicate geometry allocation"));
            }
            *slot = bytes;
        }
        if actual != self.sizes || actual.into_iter().map(u64::from).sum::<u64>() > STORAGE_LIMIT {
            return Err(invalid("inconsistent geometry allocation layout"));
        }
        Ok(())
    }

    fn validate(
        p: &Pipeline<'_>,
        program: &Program,
        uniforms: usize,
        vertices: usize,
    ) -> io::Result<Self> {
        let input = capture_input(program, uniforms, vertices)?;
        if multiply(p.primitives(), p.input_vertices())? as usize != vertices {
            return Err(invalid("geometry input count mismatch"));
        }
        let shape = Self::output(
            input,
            p.primitives(),
            p.segments(),
            p.output_vertices(),
            p.capacity(),
            p.segment_stride(),
        )?;
        shape.check_arenas(p.arenas())?;
        Ok(shape)
    }

    fn payload(&self, name: Arena, table: Arena) -> Region {
        Region {
            arena: name,
            offset: 0,
            bytes: self.whole(name).bytes - self.whole(table).bytes,
        }
    }
    fn scan(
        &self,
        steps: &mut Steps<'_, '_>,
        name: Arena,
        tables: [Arena; 2],
        n: u32,
    ) -> io::Result<Region> {
        let raw = self.payload(name, tables[0]);
        let mut current = self.whole(tables[0]);
        let tail = Region {
            arena: name,
            offset: raw.bytes,
            bytes: current.bytes,
        };
        stage(next(steps)?, raw, current, [n, 1, 1], &[], false)?;
        let mut distance = 1;
        loop {
            let last = distance * 2 >= n;
            let dst = if last {
                tail
            } else {
                self.whole(tables[usize::from(current.arena == tables[0])])
            };
            let pass = next(steps)?;
            if !pass.kernel.gathers_records() {
                return Err(invalid("missing prefix scan gather"));
            }
            stage(pass, current, dst, [n, 1, 1], &[distance as f32], false)?;
            if last {
                return Ok(tail);
            }
            current = dst;
            distance *= 2;
        }
    }
    fn finish(&self, steps: &mut Steps<'_, '_>) -> io::Result<()> {
        use Arena::*;
        let tail = self.scan(steps, Segments, [ScanA, ScanB], self.segments)?;
        let compact = next(steps)?;
        if !compact.kernel.gathers_words() {
            return Err(invalid("missing packed vertex gather"));
        }
        stage(
            compact,
            self.whole(Segments),
            self.whole(Vertices),
            [self.segments, self.lanes, 1],
            &[],
            false,
        )?;
        stage(
            next(steps)?,
            tail,
            self.whole(Indirect),
            [1, 1, 1],
            &[],
            false,
        )?;
        if steps.next().is_some() {
            return Err(invalid("unexpected trailing geometry stage"));
        }
        Ok(())
    }

    fn schedule(&self, stages: &[Stage<'_>], first: u32, per_instance: u32) -> io::Result<()> {
        if !(1..=EXACT).contains(&per_instance) || first > EXACT - self.groups {
            return Err(invalid("invalid geometry stages or primitive ID origin"));
        }
        let mut steps = stages.iter();
        let gs = next(&mut steps)?;
        stage(
            gs,
            self.whole(Arena::Input),
            self.payload(Arena::Segments, Arena::ScanA),
            [self.groups, self.segments / self.groups, 1],
            &[first as f32, per_instance as f32],
            gs.kernel.uses_counter(),
        )?;
        self.finish(&mut steps)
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
        .ok_or_else(|| invalid("missing geometry draw command"))?;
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
        self.run_geometry(program, values, vertices, &shape, &stages, inputs, initial)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Submit a validated stage sequence and its immutable capture together"
    )]
    fn run_geometry(
        &self,
        program: &Program,
        values: &[f32],
        vertices: &[Vertex],
        shape: &Shape,
        stages: &[Stage<'_>],
        inputs: &[&Fence],
        initial: u32,
    ) -> io::Result<GeometryOutput> {
        let mut buffers: [Option<Buffer>; NAMES.len()] = Default::default();
        for name in NAMES {
            let bytes = shape.sizes[index(name)];
            if bytes != 0 {
                buffers[index(name)] = Some(self.allocate(bytes, MemoryKind::Data)?);
            }
        }
        let bo = |name| {
            buffers[index(name)]
                .as_ref()
                .ok_or_else(|| invalid("missing geometry buffer"))
        };
        let counter = if stages.iter().any(|stage| stage.kernel.uses_counter()) {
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
        for stage in stages {
            let plan = launch::Plan::compute(
                stage.kernel,
                stage.groups,
                &stage.uniforms,
                self.info(),
                [stage.input.offset, stage.output.offset],
            )?;
            if stage.input.bytes != plan.input_bytes || stage.output.bytes != plan.output_bytes {
                return Err(invalid("incorrect stage span in geometry dispatch"));
            }
            commands.push(plan.prepare(
                self,
                bo(stage.input.arena)?,
                bo(stage.output.arena)?,
                counter.as_ref().filter(|_| stage.kernel.uses_counter()),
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
            width: shape.width,
            primitive_capacity: shape.primitive_capacity,
        })
    }
}
