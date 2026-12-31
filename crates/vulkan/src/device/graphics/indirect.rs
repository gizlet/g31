//! One fixed schedule per API argument record. The command address and
//! draw ordinal are immutable. Its four or five words remain device data
//! through admission, cancellation and every executable replay.
use super::*;
use g31_abi::{INDIRECT_DRAWS, INDIRECT_INSTANCES, INDIRECT_VERTICES, IndirectDraw};
use std::ops::Range;

#[derive(Clone)]
struct Region<M> {
    buffer: M,
    bytes: Range<u64>,
}

impl Region<Weak<memory::Backing>> {
    fn resolve(
        &self,
        target: &image::Binding,
        level: image::Level,
    ) -> std::result::Result<Region<Arc<memory::Allocation>>, Error> {
        let backing = self
            .buffer
            .upgrade()
            .filter(|b| b.memory.live())
            .ok_or(Error::StaleObject)?;
        let dst = target.backing.offset + level.offset;
        if self.bytes.start < backing.offset
            || self.bytes.end > backing.memory.size
            || Arc::ptr_eq(&backing.memory, &target.backing.memory)
                && self.bytes.start < dst + level.bytes
                && dst < self.bytes.end
        {
            return Err(Error::InvalidRange);
        }
        Ok(Region {
            buffer: backing.memory.clone(),
            bytes: self.bytes.clone(),
        })
    }
}

impl Region<Arc<memory::Allocation>> {
    fn access(&self, stage: Stage) -> Access {
        let id = Arc::as_ptr(&self.buffer) as u64;
        Access {
            allocation: id,
            reservation: id,
            bytes: self.bytes.clone(),
            image: None,
            stage,
            mode: Mode::Read,
            owner: Some(0),
        }
    }
}

pub(super) struct Batch<M> {
    arguments: Region<M>,
    counter: Option<Region<M>>,
    indices: Option<Region<M>>,
    width: u32,
    pub(super) vertex_bytes: u64,
    draw_index: u32,
    first_instance: bool,
    instance: u32,
    first_lane: u32,
    count: u32,
}

impl Batch<Weak<memory::Backing>> {
    pub(super) fn resolve(
        &self,
        target: &image::Binding,
        level: image::Level,
    ) -> std::result::Result<Box<Batch<Arc<memory::Allocation>>>, Error> {
        let arguments = self.arguments.resolve(target, level)?;
        let indices = self
            .indices
            .as_ref()
            .map(|r| r.resolve(target, level))
            .transpose()?;
        Ok(Box::new(Batch {
            arguments,
            counter: self
                .counter
                .as_ref()
                .map(|c| c.resolve(target, level))
                .transpose()?,
            indices,
            width: self.width,
            vertex_bytes: self.vertex_bytes,
            draw_index: self.draw_index,
            first_instance: self.first_instance,
            instance: self.instance,
            first_lane: self.first_lane,
            count: self.count,
        }))
    }
}

impl Batch<Arc<memory::Allocation>> {
    pub(super) fn belongs_to(&self, render: &Arc<Render>) -> bool {
        let same = |r: &Region<Arc<memory::Allocation>>| {
            !r.buffer.bo.is_null()
                && r.buffer
                    .render
                    .as_ref()
                    .is_some_and(|owner| Arc::ptr_eq(owner, render))
        };
        same(&self.arguments)
            && self.counter.as_ref().is_none_or(same)
            && self.indices.as_ref().is_none_or(same)
    }

    pub(super) fn counter(&self) -> Option<(g31_abi::Handle, u64)> {
        self.counter.as_ref().map(|c| (c.buffer.bo, c.bytes.start))
    }

    pub(super) fn command(&self, p: &Pipeline) -> IndirectDraw {
        let (indices, index_offset, index_bytes) =
            self.indices.as_ref().map_or((ptr::null_mut(), 0, 0), |r| {
                (r.buffer.bo, r.bytes.start, r.bytes.end - r.bytes.start)
            });
        IndirectDraw {
            arguments: self.arguments.buffer.bo,
            argument_offset: self.arguments.bytes.start,
            indices,
            index_offset,
            index_bytes,
            index_width: self.width,
            vertex_bytes: self.vertex_bytes,
            attribute: p.offset,
            draw_index: self.draw_index,
            robust: p.layout.robust.into(),
            first_instance: self.first_instance.into(),
            samples: p.samples.as_raw(),
            sample_mask: p.mask,
            alpha_to_coverage: p.alpha_to_coverage.into(),
            first_lane: self.first_lane,
            count: self.count,
            instance: self.instance,
            reserved: 0,
        }
    }
}

impl Invocation {
    pub(crate) fn indirect_access(&self) -> Option<(Access, Option<Access>, Option<Access>)> {
        let batch = self.vertices.as_ref()?.indirect.as_ref()?;
        Some((
            batch.arguments.access(Stage::Indirect),
            batch.counter.as_ref().map(|r| r.access(Stage::Indirect)),
            batch.indices.as_ref().map(|r| r.access(Stage::Vertex)),
        ))
    }
}

// No size or stride spans are computed for an empty call. In particular
// a single command ignores even a nonsensical stride. Validate the end of
// the last record against VkBuffer, independently of DeviceMemory padding.
pub(super) fn range(
    bytes: u64,
    start: u64,
    draws: u32,
    stride: u32,
    record: u64,
    multi: bool,
) -> Result {
    if draws > 1 && !multi {
        return Err(INVALID);
    }
    // The core expands these on the GPU, one by one. General pipelines have
    // no such limit.
    if draws > INDIRECT_DRAWS {
        return Err(OOM);
    }
    span(bytes, start, draws, stride, record, false)
}

fn span(bytes: u64, start: u64, draws: u32, stride: u32, record: u64, counted: bool) -> Result {
    let stride = u64::from(stride);
    // Count commands require a valid stride even with zero or one slots.
    if !start.is_multiple_of(4)
        || (counted || draws > 1) && (!stride.is_multiple_of(4) || stride < record)
    {
        return Err(INVALID);
    }
    if draws == 0 {
        return Ok(());
    }
    let end = start
        .checked_add(u64::from(draws - 1) * stride)
        .and_then(|at| at.checked_add(record));
    if end.is_none_or(|n| n > bytes) {
        return Err(INVALID);
    }
    Ok(())
}

pub(super) unsafe extern "system" fn record<const INDEXED: bool>(
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: u64,
    count: u32,
    stride: u32,
) {
    unsafe { schedule::<INDEXED>(cmd, buffer, offset, None, count, stride) }
}

pub(super) unsafe extern "system" fn counted<const INDEXED: bool>(
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: u64,
    counter: vk::Buffer,
    at: u64,
    max: u32,
    stride: u32,
) {
    unsafe { schedule::<INDEXED>(cmd, buffer, offset, Some((counter, at)), max, stride) }
}

/// The place of the arguments for a general pipeline, if there are any draws.
unsafe fn general<const INDEXED: bool>(
    device: vk::Device,
    buffer: vk::Buffer,
    offset: u64,
    counter: Option<(vk::Buffer, u64)>,
    draws: u32,
    stride: u32,
) -> Result<Option<vk_fast::Place<Weak<memory::Backing>>>> {
    let usage = vk::BufferUsageFlags::INDIRECT_BUFFER;
    let source = unsafe { buffer.get()? };
    let backing = source.backing(device, usage)?;
    let record = if INDEXED { 20 } else { 16 };
    span(
        source.size,
        offset,
        draws,
        stride,
        record,
        counter.is_some(),
    )?;
    let counter = match counter {
        Some((buffer, at)) => {
            let word = unsafe { buffer.get()? };
            let memory = word.backing(device, usage)?;
            if !at.is_multiple_of(4) || at.checked_add(4).is_none_or(|end| end > word.size) {
                return Err(INVALID);
            }
            Some((Arc::downgrade(memory), memory.offset + at))
        }
        None => None,
    };
    Ok((draws != 0).then(|| vk_fast::Place {
        buffer: Arc::downgrade(backing),
        start: backing.offset + offset,
        stride,
        draws,
        indexed: INDEXED,
        counter,
    }))
}

unsafe fn schedule<const INDEXED: bool>(
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: u64,
    counter: Option<(vk::Buffer, u64)>,
    count: u32,
    stride: u32,
) {
    // SAFETY: command recording borrows handles only for this call. The
    // sealed stream owns weak generations. No client pointer escapes.
    unsafe {
        command::record_graphics(cmd, |stream, state, place| {
            let d = cmd.get()?.device;
            let logical = d.get()?;
            if !logical.queue.backend.render.as_ref().is_some_and(|r| {
                if counter.is_some() {
                    logical.draw_indirect_count && r.api.graphics_count().is_some()
                } else {
                    r.api.graphics_indirect().is_some()
                }
            }) {
                return Err(UNSUPPORTED);
            }
            let pass = place.ok_or(INVALID)?;
            if let Some(p) = state.vk_pipeline.upgrade() {
                // The core draws them like any other draws.
                if counter.is_none() && count > 1 && !logical.multi_draw_indirect {
                    return Err(INVALID);
                }
                let place = general::<INDEXED>(d, buffer, offset, counter, count, stride)?;
                return match place {
                    Some(place) => {
                        let place = vk_fast::Arguments::Indirect(Box::new(place));
                        vk_fast::record_draw(&p, state, pass, place, INDEXED)
                    }
                    None => Ok(()),
                };
            }
            let rendering::Place::Pass(scope) = pass else {
                return Err(UNSUPPORTED);
            };
            let (p, vertex_stride, rect) = state.draw_state(scope)?;
            let [w, h] = scope.target.size;
            if p.sampled.is_some() || rect != [0, 0, w, h] {
                return Err(UNSUPPORTED);
            }
            let vertex = state.input.as_ref().ok_or(INVALID)?;
            if vertex.offset != vertex.end
                && !(vertex.offset + u64::from(p.offset)).is_multiple_of(4)
            {
                return Err(INVALID);
            }
            let (indices, width, record) = if INDEXED {
                let (source, width) = state.index.as_ref().ok_or(INVALID)?;
                (
                    Some(Region {
                        buffer: source.binding.clone(),
                        bytes: source.offset..source.end,
                    }),
                    *width,
                    20,
                )
            } else {
                (None, 0, 16)
            };
            let source = buffer.get()?;
            let backing = source.backing(d, vk::BufferUsageFlags::INDIRECT_BUFFER)?;
            let (counter, count) = if let Some((buffer, at)) = counter {
                let word = buffer.get()?;
                let memory = word.backing(d, vk::BufferUsageFlags::INDIRECT_BUFFER)?;
                if !at.is_multiple_of(4) || at.checked_add(4).is_none_or(|end| end > word.size) {
                    return Err(INVALID);
                }
                // maxDrawCount bounds the entire argument range. Only the
                // device-read count is limited by maxDrawIndirectCount.
                span(source.size, offset, count, stride, record, true)?;
                let start = memory.offset.checked_add(at).ok_or(INVALID)?;
                (
                    Some(Region {
                        buffer: Arc::downgrade(memory),
                        bytes: start..start.checked_add(4).ok_or(INVALID)?,
                    }),
                    count.min(INDIRECT_DRAWS),
                )
            } else {
                range(
                    source.size,
                    offset,
                    count,
                    stride,
                    record,
                    logical.multi_draw_indirect,
                )?;
                (None, count)
            };
            if count == 0 || p.mask == 0 {
                return Ok(());
            }
            let limit = 3 * (1024 - 2 * p.samples.as_raw());
            let slices = INDIRECT_VERTICES.div_ceil(limit);
            let budget = u64::from(count) * u64::from(INDIRECT_INSTANCES) * u64::from(slices);
            if budget > queue::MAX_OPS as u64 {
                return Err(OOM);
            }
            let origin = backing.offset + offset;
            for draw_index in 0..count {
                let start = origin + u64::from(draw_index) * u64::from(stride);
                let arguments = Region {
                    buffer: Arc::downgrade(backing),
                    bytes: start..start + record,
                };
                for instance in 0..INDIRECT_INSTANCES {
                    for n in 0..slices {
                        let first_lane = n * limit;
                        let batch = Batch {
                            arguments: arguments.clone(),
                            counter: counter.clone(),
                            indices: indices.clone(),
                            width,
                            vertex_bytes: vertex.end - vertex.offset,
                            draw_index,
                            first_instance: logical.draw_indirect_first_instance,
                            instance,
                            first_lane,
                            count: (INDIRECT_VERTICES - first_lane).min(limit),
                        };
                        let vertices = Vertices {
                            indices: None,
                            indirect: Some(Box::new(batch)),
                            fetch: Fetch::Direct,
                            parameters: None,
                            stride: vertex_stride,
                            buffer: vertex.binding.clone(),
                            pipeline: state.pipeline.clone(),
                            offset: vertex.offset,
                            count: 0,
                        };
                        // Only the first slice consumes the load-clear, even
                        // when the argument record later disables every lane.
                        stream
                            .graphics(Recorded {
                                texture: None,
                                target_mip: 0,
                                target: Reference::Attachment(scope.capture()),
                                resolve_src: None,
                                region: None,
                                clear: scope.clear.take(),
                                vertices: Some(vertices),
                            })
                            .map_err(error)?;
                    }
                }
            }
            Ok(())
        });
    }
}
