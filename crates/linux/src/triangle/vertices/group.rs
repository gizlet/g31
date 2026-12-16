//! GLES indirect draws use an exclusive lease across the entire logical
//! command. No intervening context may consume a partial color result.
use super::*;
mod progress;
use crate::submit::{SampleReads, dependencies};
use g31_bifrost::draw_indirect::{MAX_INSTANCES, MAX_VERTICES};
use std::time::{Duration, Instant};

#[cfg(test)]
mod tests;

/// Validate the linked shader and resolved raster state without opening
/// a device. The GLES path has at most one untextured color output and uses the
/// last vertex of each complete triangle as its provoking vertex.
pub fn validate_gles_indirect(
    program: &Program,
    size: [u32; 2],
    samples4: bool,
    state: RasterState,
) -> io::Result<()> {
    validate_shader(program)?;
    let color_mask = match program.output_mask() {
        1 => 15,
        0 if program.may_discard() => 0,
        _ => return Err(invalid("unsupported indirect fragment outputs")),
    };
    let supported = RasterState {
        color_mask,
        viewport: state.viewport,
        scissor: state.scissor,
        flip_y: state.flip_y,
        front_ccw: state.front_ccw,
        sample_mask: state.sample_mask,
        alpha_to_coverage: state.alpha_to_coverage,
        ..Default::default()
    };
    if program.sampler().is_some()
        || program.draw_slots() != [None; 3]
        || state != supported
        || !samples4 && (state.sample_mask != u16::MAX || state.alpha_to_coverage)
        || state.sample_mask > 15 && state.sample_mask != u16::MAX
    {
        return Err(invalid("unsupported GLES indirect draw state"));
    }
    state
        .validate_raster(size, false)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))
}

/// Only the immutable capacity determines this schedule. The actual
/// number of active vertices and instances never leaves the GPU.
fn slices(draw: IndirectBatch<'_>, mode: SampleMode) -> impl Iterator<Item = IndirectBatch<'_>> {
    let full = 3 * (MAX_BATCH_DRAWS as u32 - 2 * mode.color_planes());
    (0..draw.max_instances).flat_map(move |instance| {
        (0..draw.max_vertices)
            .step_by(full as usize)
            .map(move |first_lane| IndirectBatch {
                instance,
                first_lane,
                count: full.min(draw.max_vertices - first_lane),
                ..draw
            })
    })
}

// Admission pins the destination and every live input domain. No ioctl
// can have been accepted when this step returns an error.
struct Admission {
    occlusion: Option<crate::Occlusion>,
    device: Device,
    target: Buffer,
    size: [u32; 2],
    stride: u32,
    bgra: bool,
    offset: u32,
    clear: Option<[u8; 4]>,
    mode: SampleMode,
    state: RasterState,
    inputs: Vec<Fence>,
    _reads: SampleReads,
    writer: Arc<RenderWrite>,
}

/// An admitted, single-use draw. Dropping it without launch releases the
/// leases and preserves all prior contents. No client borrow is retained.
#[must_use]
pub struct PreparedIndirectGroup {
    progress: Option<crate::submit::StreamPermit>,
    admission: Admission,
    program: Arc<Program>,
    command: (Buffer, u64),
    vertices: (Buffer, u64, u64),
    indices: Option<(Buffer, u64, u64, u32)>,
    stride: u32,
    attribute: u32,
    robust: bool,
    max_vertices: u32,
    max_instances: u32,
}

impl PreparedIndirectGroup {
    /// Consume the draw outside the caller's locks. Never replay a failed
    /// launch, even if the reported error would normally be transient.
    pub fn launch(mut self, timeout: Duration) -> io::Result<()> {
        // A caller choosing the synchronous path no longer needs a
        // continuation slot, even if the initial plan reserved one.
        self.progress.take();
        self.admission.launch(self.draw(), timeout)
    }

    fn draw(&self) -> IndirectBatch<'_> {
        IndirectBatch {
            program: &self.program,
            command: &self.command.0,
            command_offset: self.command.1,
            vertices: &self.vertices.0,
            vertex_offset: self.vertices.1,
            vertex_bytes: self.vertices.2,
            indices: self.indices.as_ref().map(|(b, o, n, w)| (b, *o, *n, *w)),
            stride: self.stride,
            attribute: self.attribute,
            robust: self.robust,
            max_vertices: self.max_vertices,
            max_instances: self.max_instances,
            count: self.max_vertices,
            draw_index: 0,
            first_lane: 0,
            instance: 0,
            first_instance: false,
            count_buffer: None,
        }
    }
}

fn sample_mode(samples4: bool) -> SampleMode {
    if samples4 {
        SampleMode::Layered4
    } else {
        SampleMode::Single
    }
}

impl Device {
    /// Validate and reserve one full GLES draw before dequeuing the GL
    /// packet. The retained program must be the exact linked generation.
    #[allow(
        clippy::too_many_arguments,
        reason = "Retain all immutable draw and target bindings"
    )]
    pub fn prepare_indirect_group_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        draw: IndirectBatch<'_>,
        program: Arc<Program>,
        samples4: bool,
        inputs: &[&Fence],
        state: RasterState,
    ) -> io::Result<PreparedIndirectGroup> {
        self.prepare_indirect_group_at_with_occlusion(
            dst, offset, clear, draw, program, samples4, inputs, state, None,
        )
    }

    /// Validate and reserve one full GLES draw before dequeuing the GL
    /// packet. The retained program must be the exact linked generation.
    #[allow(
        clippy::too_many_arguments,
        reason = "Retain all immutable draw and target bindings"
    )]
    pub fn prepare_indirect_group_at_with_occlusion(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        draw: IndirectBatch<'_>,
        program: Arc<Program>,
        samples4: bool,
        inputs: &[&Fence],
        state: RasterState,
        occlusion: Option<&crate::Occlusion>,
    ) -> io::Result<PreparedIndirectGroup> {
        if let Some(q) = occlusion {
            q.check(self)?;
        }
        if !std::ptr::eq(program.as_ref(), draw.program) {
            return Err(invalid("different indirect shader generation"));
        }
        let mut admission = self.admit_group(
            dst,
            offset,
            clear,
            draw,
            sample_mode(samples4),
            inputs,
            state,
        )?;
        admission.occlusion = occlusion.cloned();
        Ok(PreparedIndirectGroup {
            progress: None,
            admission,
            program,
            command: (draw.command.clone(), draw.command_offset),
            vertices: (draw.vertices.clone(), draw.vertex_offset, draw.vertex_bytes),
            indices: draw.indices.map(|(b, o, n, w)| (b.clone(), o, n, w)),
            stride: draw.stride,
            attribute: draw.attribute,
            robust: draw.robust,
            max_vertices: draw.max_vertices,
            max_instances: draw.max_instances,
        })
    }

    /// Execute one complete GLES indirect draw synchronously, outside
    /// all context and shared object locks. The caller supplies the full
    /// budget (count == max_vertices) and no preselected slice.
    ///
    /// A missing clear preserves the exact target, even on the first
    /// slice. Only the first slice consumes an explicit clear. Submissions
    /// after that snapshot the preceding image under the same writer.
    #[allow(
        clippy::too_many_arguments,
        reason = "One bounded GL draw plus destination and completion budget"
    )]
    pub fn render_indirect_group_at(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        draw: IndirectBatch<'_>,
        samples4: bool,
        inputs: &[&Fence],
        state: RasterState,
        timeout: Duration,
    ) -> io::Result<()> {
        self.admit_group(
            dst,
            offset,
            clear,
            draw,
            sample_mode(samples4),
            inputs,
            state,
        )?
        .launch(draw, timeout)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "One admission covers all sources and the complete target"
    )]
    fn admit_group(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        draw: IndirectBatch<'_>,
        mode: SampleMode,
        inputs: &[&Fence],
        state: RasterState,
    ) -> io::Result<Admission> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        if draw.instance != 0
            || draw.first_lane != 0
            || draw.count != draw.max_vertices
            || !(1..=MAX_INSTANCES).contains(&draw.max_instances)
            || !(3..=MAX_VERTICES).contains(&draw.max_vertices)
            || !draw.max_vertices.is_multiple_of(3)
        {
            return Err(invalid("invalid logical GLES indirect draw budget"));
        }
        dst.validate(self, offset)?;
        draw.validate_gles(dst.size, mode, state)?;
        let range = output_span(dst, offset, mode)?;
        for (index, slice) in slices(draw, mode).enumerate() {
            slice.validate(
                self,
                dst.buffer,
                range.clone(),
                index != 0 || clear.is_none(),
                mode,
            )?;
        }

        let (_, inputs) = dependencies(self.id(), inputs)?;
        let reads = draw.reads(dst.buffer, None)?;
        let writer = RenderWrite::group(dst.buffer)?;
        Ok(Admission {
            occlusion: None,
            device: self.clone(),
            target: dst.buffer.clone(),
            size: dst.size,
            stride: dst.stride,
            bgra: dst.bgra,
            offset,
            clear,
            mode,
            state,
            inputs,
            _reads: reads,
            writer,
        })
    }
}

impl Admission {
    fn launch(&self, draw: IndirectBatch<'_>, timeout: Duration) -> io::Result<()> {
        self.run(draw, timeout, |slice, load, waits, owner| {
            self.issue(slice, load, waits, owner)
        })
    }
    fn issue(
        &self,
        slice: IndirectBatch<'_>,
        load: Option<[u8; 4]>,
        waits: &[&Fence],
        owner: &Arc<RenderWrite>,
    ) -> io::Result<Fence> {
        let dst = ColorAttachment {
            buffer: &self.target,
            size: self.size,
            stride: self.stride,
            bgra: self.bgra,
        };
        self.device.render_indirect(
            dst,
            self.offset,
            load,
            slice,
            self.mode,
            waits,
            self.state,
            Some(owner),
            self.occlusion.as_ref(),
        )
    }
    fn run(
        &self,
        draw: IndirectBatch<'_>,
        timeout: Duration,
        mut submit: impl FnMut(
            IndirectBatch<'_>,
            Option<[u8; 4]>,
            &[&Fence],
            &Arc<RenderWrite>,
        ) -> io::Result<Fence>,
    ) -> io::Result<()> {
        let start = Instant::now();
        let inputs: Vec<_> = self.inputs.iter().collect();
        let mut previous = None;
        for slice in slices(draw, self.mode) {
            if self.device.is_lost() {
                return Err(io::Error::from_raw_os_error(libc::ENODEV));
            }
            if start.elapsed() >= timeout {
                return Err(io::ErrorKind::TimedOut.into());
            }
            let next = match &previous {
                None => submit(slice, self.clear, &inputs, &self.writer)?,
                Some(fence) => submit(slice, None, &[fence], &self.writer)?,
            };
            next.wait(timeout.saturating_sub(start.elapsed()))?;
            previous = Some(next);
        }
        if self.device.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        self.writer.publish_group()
    }
}
