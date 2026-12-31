//! Capture logical parameters once and preserve element and byte offsets
//! independently when a draw spans more than one hardware batch.
use super::*;

pub(super) unsafe extern "system" fn draw(
    cmd: vk::CommandBuffer,
    count: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) {
    unsafe { record(cmd, count, instances, first, None, first_instance) }
}
pub(super) unsafe extern "system" fn draw_indexed(
    cmd: vk::CommandBuffer,
    count: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
) {
    unsafe { record(cmd, count, instances, first, Some(base), first_instance) }
}

// Intersect in framebuffer coordinates. Both sums were checked at
// recording. Empty intersections leave the load clear pending.
pub(super) fn intersection(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    let mut r = [0; 4];
    for i in 0..2 {
        r[i] = a[i].max(b[i]);
        r[i + 2] = (a[i] + a[i + 2]).min(b[i] + b[i + 2]).saturating_sub(r[i]);
    }
    r
}
impl State {
    pub(super) fn draw_state(
        &self,
        scope: &rendering::Scope,
    ) -> Result<(Arc<Pipeline>, u32, [u32; 4])> {
        if scope.vk.as_ref().is_some_and(|v| v.required) || self.query.is_some() {
            return Err(UNSUPPORTED);
        }
        let p = self.pipeline.upgrade().ok_or(INVALID)?;
        if p.dynamic != scope.dynamic
            || p.format != scope.target.format
            || p.samples != scope.target.samples
        {
            return Err(INVALID);
        }
        // VUID-vkCmdDraw-None-08608. Binding a pipeline with static
        // state clears the corresponding setter. A later setter makes
        // the draw invalid until that pipeline is bound again.
        let viewport = p.viewport.xor(self.viewport).ok_or(INVALID)?;
        let scissor = p.scissor.xor(self.scissor).ok_or(INVALID)?;
        if viewport != scope.target.size {
            return Err(UNSUPPORTED);
        }
        let stride = self.stride(&p)?;
        let rect = intersection(scissor, scope.area);
        Ok((p, stride, rect))
    }
}

unsafe fn record(
    cmd: vk::CommandBuffer,
    count: u32,
    instances: u32,
    first: u32,
    base: Option<i32>,
    first_instance: u32,
) {
    unsafe {
        command::record_draw(cmd, |stream, state, place| {
            let mut place = place.ok_or(INVALID)?;
            let numbers = vk_fast::Numbers {
                count,
                instances,
                first,
                vertex_offset: base.unwrap_or(0),
                first_instance,
            };
            if let Some(inside) = place.list()
                && inside.repeat(state, numbers, base.is_some())
            {
                return Ok(());
            }
            if let Some(vp) = state.vk_pipeline.upgrade() {
                let numbers = vk_fast::Arguments::Direct(numbers);
                return vk_fast::record_draw(&vp, state, place, numbers, base.is_some());
            }
            let rendering::Place::Pass(scope) = place else {
                return Err(UNSUPPORTED);
            };
            let samples = scope.target.samples.as_raw();
            let clears = match &scope.vk {
                Some(list) => list.inside.color_clears(samples).ok_or(UNSUPPORTED)?,
                None => Vec::new(),
            };
            let (p, active_stride, rect) = state.draw_state(scope)?;
            scope.vk = None;
            if !clears.is_empty() {
                scope.flush_load(stream)?;
            }
            for clear in clears {
                stream
                    .graphics(Recorded::attachment_clear(scope, clear))
                    .map_err(error)?;
            }
            // Validate against the full command, including any unused last
            // elements. Only complete triangles become physical batches.
            let index = base
                .map(|b| {
                    let (bound, width) = state.index.as_ref().ok_or(INVALID)?;
                    let offset = bound.offset + u64::from(first) * u64::from(*width);
                    if offset + u64::from(count) * u64::from(*width) > bound.end {
                        return Err(INVALID);
                    }
                    Ok((bound, *width, offset, b))
                })
                .transpose()?;
            if instances == 0 || count < 3 {
                return Ok(());
            }
            let bound = p
                .sampled
                .map(|idx| {
                    state
                        .sets
                        .get(idx)
                        .and_then(Option::as_ref)
                        .filter(|bound| bound.valid_for(&p.layout, idx))
                        .cloned()
                        .ok_or(INVALID)
                })
                .transpose()?;
            let input = state.input.as_ref().ok_or(INVALID)?;
            let count = count / 3 * 3;
            let stride = u64::from(active_stride);
            let (start, count, tail) = if index.is_some() {
                if !(input.offset + u64::from(p.offset)).is_multiple_of(4)
                    || input.offset == input.end && !p.layout.robust
                {
                    return Err(INVALID);
                }
                (input.offset, count, None)
            } else {
                let start = input.offset + u64::from(p.offset) + u64::from(first) * stride;
                let (count, tail) =
                    robust::split(start, input.end, active_stride, count, p.layout.robust)?;
                (start, count, tail)
            };
            // The simple vertex shader has no side effects. If no sample is
            // writable the load clear still belongs to the scope's next draw.
            if p.mask == 0 || rect[2] == 0 || rect[3] == 0 {
                return Ok(());
            }
            let size = scope.target.size;
            let region = if rect == [0, 0, size[0], size[1]] {
                None
            } else {
                let device = cmd.get()?.device.get()?;
                if !device
                    .queue
                    .backend
                    .render
                    .as_ref()
                    .is_some_and(|r| r.api.graphics_scissor().is_some())
                {
                    return Err(UNSUPPORTED);
                }
                Some(Region::Scissor(rect))
            };
            // Each preserved sample needs two internal restore triangles.
            let per_batch = 3 * (1024 - 2 * p.samples.as_raw());
            let batches = count.div_ceil(per_batch) + u32::from(tail.is_some());
            if u64::from(batches) * u64::from(instances) * (1 + u64::from(index.is_some()))
                > queue::MAX_OPS as u64
            {
                return Err(OOM);
            }
            // Capture the logical command once, before splitting it into
            // physical batches or replacing an incomplete final triangle.
            let parameters = matches!(p.program.profile, cache::Profile::DrawParameters).then_some(
                g31_abi::DrawValues {
                    base_vertex: base.map_or(first, |b| b as u32),
                    base_instance: first_instance,
                    draw_index: 0,
                    samples: p.samples.as_raw(),
                    sample_mask: p.mask,
                    alpha_to_coverage: p.alpha_to_coverage.into(),
                },
            );
            // One immutable, per-vertex RG32F input. Only a single-slice
            // indexed command can reuse its gather without a later slice
            // overwriting the private stream. Keep the full recording budget.
            let repeatable = index.is_some()
                && batches == 1
                && bound.is_none()
                && matches!(p.program.profile, cache::Profile::Standard);
            let mut emit = |at, n, fetch, skip, repeat| {
                let indices = index.map(|(bound, width, offset, base)| indexed::Source {
                    buffer: bound.binding.clone(),
                    repeat,
                    request: g31_abi::VertexGather {
                        index_offset: offset + u64::from(skip) * u64::from(width),
                        vertex_offset: input.offset,
                        vertex_bytes: input.end - input.offset,
                        width,
                        count: n,
                        base,
                        attribute: p.offset,
                        stride: active_stride,
                        robust: p.layout.robust.into(),
                    },
                });
                let vertices = Vertices {
                    indices,
                    indirect: None,
                    fetch,
                    parameters,
                    stride: active_stride,
                    buffer: input.binding.clone(),
                    pipeline: state.pipeline.clone(),
                    offset: if index.is_some() { input.offset } else { at },
                    count: n,
                };
                stream
                    .graphics(Recorded {
                        texture: bound.clone().map(Texture::Set),
                        target_mip: 0,
                        target: Reference::Attachment(scope.capture()),
                        resolve_src: None,
                        region,
                        clear: scope.clear.take(),
                        vertices: Some(vertices),
                    })
                    .map_err(error)
            };
            // The current pipeline has per-vertex input only. Each
            // instance replays the same geometry and original BaseInstance.
            for instance in 0..instances {
                let mut at = start;
                let mut left = count;
                while left > 0 {
                    let n = left.min(per_batch);
                    emit(
                        at,
                        n,
                        Fetch::Direct,
                        count - left,
                        repeatable && instance != 0,
                    )?;
                    at += u64::from(n) * stride;
                    left -= n;
                }
                if let Some(n) = tail {
                    emit(at, 3, Fetch::Boundary(n), 0, false)?;
                }
            }
            Ok(())
        })
    }
}

#[test]
fn nonnegative_scissors_clip_without_wrapping_and_may_have_empty_intersections() {
    let checked = |x, y, width, height| {
        scissor(&vk::Rect2D {
            offset: vk::Offset2D { x, y },
            extent: vk::Extent2D { width, height },
        })
    };
    assert!(checked(-1, 2, 3, 4).is_err());
    assert!(checked(0, -1, 3, 4).is_err());
    assert!(checked(i32::MAX, 0, 1, 1).is_err());
    assert!(checked(0, 0, 1, u32::MAX).is_err());
    let a = [2, 4, 7, 5];
    assert_eq!(intersection(a, checked(0, 0, 16, 16).unwrap()), a);
    assert_eq!(intersection(a, checked(6, 2, 40, 4).unwrap()), [6, 4, 3, 2]);
    assert_eq!(intersection(a, checked(9, 4, 1, 1).unwrap())[2], 0);
    assert_eq!(intersection(a, checked(2, 5, 7, 0).unwrap())[3], 0);
    assert_eq!(intersection(a, checked(i32::MAX, 0, 0, 1).unwrap())[2], 0);
}
