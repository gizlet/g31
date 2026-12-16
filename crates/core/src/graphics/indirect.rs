//! Validate fixed batch metadata at the private graphics boundary.
//! Counts, first vertex/index and base values are owned by the GPU.
use super::{
    Buffer, ColorAttachment, Device, GraphicsDraw, GraphicsTarget, Handle, Program, end, null_mut,
};
use g31_abi::{
    CountDraw, GraphicsSampling, INDIRECT_DRAWS, INDIRECT_INSTANCES, INDIRECT_VERTICES,
    IndirectDraw,
};
use g31_linux::IndirectBatch;

#[derive(Debug, PartialEq)]
struct Checked {
    target_end: u64,
    arguments_end: u64,
    vertex_end: u64,
    index_end: Option<u64>,
    coverage: Option<(u16, bool)>,
}

fn checked(draw: &GraphicsDraw, r: &IndirectDraw) -> Option<Checked> {
    let coverage = match (r.samples, r.sample_mask, r.alpha_to_coverage) {
        (1, 1, 0) => None,
        (4, mask @ 1..=15, alpha @ 0..=1) => Some((mask as u16, alpha == 1)),
        _ => return None,
    };
    let max = 3 * (g31_linux::MAX_BATCH_DRAWS as u32 - 2 * r.samples);
    if r.reserved != 0
        || r.robust > 1
        || r.first_instance > 1
        || r.draw_index >= INDIRECT_DRAWS
        || r.instance >= INDIRECT_INSTANCES
        || !(r.first_lane == 0 && r.count == max
            || r.first_lane == max && r.count == INDIRECT_VERTICES - max)
        || (!draw.clear.is_null() && (r.first_lane != 0 || r.instance != 0 || r.draw_index != 0))
        || draw.vertex_count != 0
        || !draw.vertex_stride.is_multiple_of(4)
        || draw.vertex_stride > 2048
        || r.attribute > 2047
        || r.vertex_bytes != 0
            && !draw
                .vertex_offset
                .checked_add(u64::from(r.attribute))?
                .is_multiple_of(4)
        || !r.argument_offset.is_multiple_of(4)
        || [draw.target, draw.vertices, r.arguments]
            .iter()
            .any(|p| p.is_null() || !p.cast::<Buffer>().is_aligned())
    {
        return None;
    }
    let target_end = end(
        &GraphicsTarget {
            target: draw.target,
            target_offset: draw.target_offset,
            width: draw.width,
            height: draw.height,
            row_pitch: draw.row_pitch,
            bgra: draw.bgra,
        },
        r.samples,
    )?;
    // Overlapping inputs are legal. CPU validation must never inspect
    // argument words to infer a narrower dynamic access range.
    let read_end = |token: Handle, start: u64, size: u64| {
        let until = start.checked_add(size)?;
        (until <= u64::from(u32::MAX)
            && (size == 0
                || token != draw.target
                || until <= draw.target_offset
                || start >= target_end))
            .then_some(until)
    };
    let index_end = match r.index_width {
        0 if r.indices.is_null() && r.index_offset == 0 && r.index_bytes == 0 => None,
        2 | 4
            if !r.indices.is_null()
                && r.indices.cast::<Buffer>().is_aligned()
                && r.index_offset.is_multiple_of(u64::from(r.index_width))
                && r.index_bytes > 0 =>
        {
            Some(read_end(r.indices, r.index_offset, r.index_bytes)?)
        }
        _ => return None,
    };
    Some(Checked {
        target_end,
        coverage,
        index_end,
        arguments_end: read_end(
            r.arguments,
            r.argument_offset,
            if index_end.is_some() { 20 } else { 16 },
        )?,
        vertex_end: read_end(draw.vertices, draw.vertex_offset, r.vertex_bytes)?,
    })
}

pub(super) unsafe extern "C" fn submit(
    device: Handle,
    pipeline: Handle,
    draw: *const GraphicsDraw,
    request: *const IndirectDraw,
    source: *const GraphicsSampling,
) -> Handle {
    unsafe { dispatch(device, pipeline, draw, request, source, None) }
}

pub(super) unsafe extern "C" fn submit_count(
    device: Handle,
    pipeline: Handle,
    draw: *const GraphicsDraw,
    request: *const CountDraw,
    source: *const GraphicsSampling,
) -> Handle {
    if request.is_null() || !request.is_aligned() {
        return null_mut();
    }
    // SAFETY: the caller lends a complete count descriptor for this call.
    let r = unsafe { request.read() };
    unsafe {
        dispatch(
            device,
            pipeline,
            draw,
            &r.base,
            source,
            Some((r.count_buffer, r.count_offset)),
        )
    }
}

fn count_end(draw: &GraphicsDraw, target_end: u64, token: Handle, at: u64) -> Option<u64> {
    let end = at.checked_add(4)?;
    (!token.is_null()
        && token.cast::<Buffer>().is_aligned()
        && at.is_multiple_of(4)
        && end <= u64::from(u32::MAX)
        && (token != draw.target || end <= draw.target_offset || at >= target_end))
        .then_some(end)
}

unsafe fn dispatch(
    device: Handle,
    pipeline: Handle,
    draw: *const GraphicsDraw,
    request: *const IndirectDraw,
    source: *const GraphicsSampling,
    count: Option<(Handle, u64)>,
) -> Handle {
    if device.is_null()
        || !device.cast::<Device>().is_aligned()
        || pipeline.is_null()
        || !pipeline.cast::<Program>().is_aligned()
        || draw.is_null()
        || !draw.is_aligned()
        || request.is_null()
        || !request.is_aligned()
        || !source.is_null()
    {
        return null_mut();
    }
    // SAFETY: the caller retains immutable descriptors, the live tokens
    // they name, and four optional clear bytes for this entire call.
    let (draw, r) = unsafe { (draw.read(), request.read()) };
    let Some(c) = checked(&draw, &r) else {
        return null_mut();
    };
    // SAFETY: type, non-null and alignment were checked above. The
    // graphics queue pins all referenced allocations before submission.
    let (device, program, target, vertices, command) = unsafe {
        (
            &*device.cast::<Device>(),
            &*pipeline.cast::<Program>(),
            &*draw.target.cast::<Buffer>(),
            &*draw.vertices.cast::<Buffer>(),
            &*r.arguments.cast::<Buffer>(),
        )
    };
    let fits = |bo: &Buffer, end: u64| bo.file_id() == device.id() && end <= bo.size();
    if program.sampled_binding().is_some()
        || !fits(target, c.target_end)
        || !fits(vertices, c.vertex_end)
        || !fits(command, c.arguments_end)
    {
        return null_mut();
    }
    let indices = if let Some(end) = c.index_end {
        // SAFETY: checked only accepts a live index token for this form.
        let bo = unsafe { &*r.indices.cast::<Buffer>() };
        if !fits(bo, end) {
            return null_mut();
        }
        Some((bo, r.index_offset, r.index_bytes, r.index_width))
    } else {
        None
    };
    let count_buffer = if let Some((token, at)) = count {
        let Some(end) = count_end(&draw, c.target_end, token, at) else {
            return null_mut();
        };
        // SAFETY: count_end validates the token's alignment. As with the
        // argument BO, only device identity and allocation size are read.
        let bo = unsafe { &*token.cast::<Buffer>() };
        if !fits(bo, end) {
            return null_mut();
        }
        Some((bo, at))
    } else {
        None
    };
    let batch = IndirectBatch {
        count_buffer,
        program,
        command,
        command_offset: r.argument_offset,
        vertices,
        vertex_offset: draw.vertex_offset,
        vertex_bytes: r.vertex_bytes,
        stride: draw.vertex_stride,
        attribute: r.attribute,
        indices,
        draw_index: r.draw_index,
        robust: r.robust != 0,
        first_instance: r.first_instance != 0,
        first_lane: r.first_lane,
        count: r.count,
        instance: r.instance,
        max_instances: INDIRECT_INSTANCES,
        max_vertices: INDIRECT_VERTICES,
    };
    let dst = ColorAttachment {
        buffer: target,
        size: [draw.width, draw.height],
        stride: draw.row_pitch,
        bgra: draw.bgra != 0,
    };
    let clear = unsafe { draw.clear.cast::<[u8; 4]>().as_ref() }.copied();
    crate::fence::issue(|| {
        device.render_indirect_at(
            dst,
            draw.target_offset as u32,
            clear,
            batch,
            c.coverage,
            &[],
        )
    })
}

#[cfg(test)]
mod tests;
