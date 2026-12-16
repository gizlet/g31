//! GLES indirect draws use an exclusive lease across the entire logical
//! command. No intervening context may consume a partial color result.
use super::*;
use g31_bifrost::draw_indirect::{MAX_INSTANCES, MAX_VERTICES};
use std::time::{Duration, Instant};

#[cfg(test)]
mod tests;

/// Validate the linked shader and resolved raster state without opening
/// a device. The GLES path has one untextured color output and uses the
/// last vertex of each complete triangle as its provoking vertex.
pub fn validate_gles_indirect(
    program: &Program,
    size: [u32; 2],
    samples4: bool,
    state: RasterState,
) -> io::Result<()> {
    validate_shader(program)?;
    let supported = RasterState {
        viewport: state.viewport,
        scissor: state.scissor,
        flip_y: state.flip_y,
        front_ccw: state.front_ccw,
        sample_mask: state.sample_mask,
        alpha_to_coverage: state.alpha_to_coverage,
        ..Default::default()
    };
    if program.sampler().is_some()
        || program.output_mask() != 1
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

impl Device {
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
        let mode = if samples4 {
            SampleMode::Layered4
        } else {
            SampleMode::Single
        };
        self.run_group(
            dst,
            offset,
            clear,
            draw,
            mode,
            inputs,
            state,
            timeout,
            |slice, load, waits, owner| {
                self.render_indirect(dst, offset, load, slice, mode, waits, state, Some(owner))
            },
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Exercise the same admission and publication policy with synthetic fences"
    )]
    fn run_group(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        draw: IndirectBatch<'_>,
        mode: SampleMode,
        inputs: &[&Fence],
        state: RasterState,
        timeout: Duration,
        mut submit: impl FnMut(
            IndirectBatch<'_>,
            Option<[u8; 4]>,
            &[&Fence],
            &Arc<RenderWrite>,
        ) -> io::Result<Fence>,
    ) -> io::Result<()> {
        let start = Instant::now();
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

        let _reads = draw.reads(dst.buffer, None)?;
        let writer = RenderWrite::group(dst.buffer)?;
        let mut previous = None;
        for slice in slices(draw, mode) {
            if self.is_lost() {
                return Err(io::Error::from_raw_os_error(libc::ENODEV));
            }
            if start.elapsed() >= timeout {
                return Err(io::ErrorKind::TimedOut.into());
            }
            let next = match &previous {
                None => submit(slice, clear, inputs, &writer)?,
                Some(fence) => submit(slice, None, &[fence], &writer)?,
            };
            next.wait(timeout.saturating_sub(start.elapsed()))?;
            previous = Some(next);
        }
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        writer.publish_group()
    }
}
