//! Query pools on the single ordered graphics/compute queue.
//! A recording only names a weak generation. For timestamps, admission
//! reserves transitions in stream order and execution publishes values after
//! confirmed GPU writes. `samples` is for the other kind of queries.
use super::*;
use std::{ops::Range, sync::Weak};
use vk::{PipelineStageFlags2 as Stage, QueryResultFlags as Flags};

mod execution;
mod layout;
pub(crate) mod samples;
mod state;
#[cfg(test)]
mod tests;
pub(crate) use execution::Invocation;
use layout::Layout;
use state::{Action, Storage};
type Execution<T> = std::result::Result<T, Error>;

pub(crate) struct Pool {
    count: u32,
    kind: Kind,
}

enum Kind {
    Timestamps {
        storage: Arc<Storage>,
        clock: Option<(Arc<queue::Render>, u32)>,
    },
    Samples(Arc<samples::Counts>),
}

impl Object for vk::QueryPool {
    type Data = Owned<Arc<Pool>>;
}

impl Pool {
    fn range(&self, first: u32, count: u32) -> Result<Range<usize>> {
        let end = first.checked_add(count).ok_or(INVALID)?;
        if first >= self.count || end > self.count {
            return Err(INVALID);
        }
        Ok(first as usize..end as usize)
    }

    /// How the results lie in memory.
    fn layout(&self, count: u32, stride: u64, flags: Flags) -> Result<Layout> {
        match self.kind {
            Kind::Timestamps { .. } => Layout::new(count, stride, flags),
            Kind::Samples(_) => Layout::with_partial(count, stride, flags),
        }
    }
}

unsafe extern "system" fn make(
    d: vk::Device,
    info: *const vk::QueryPoolCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::QueryPool,
) -> vk::Result {
    status(|| unsafe {
        if out.is_null() || !out.is_aligned() {
            return Err(INVALID);
        }
        out.write(vk::QueryPool::null());
        let dev = d.get()?;
        dev.queue.check_live()?;
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::QUERY_POOL_CREATE_INFO || info.query_count == 0 {
            return Err(INVALID);
        }
        // pipelineStatistics is ignored for these pools.
        if !info.p_next.is_null() || !info.flags.is_empty() {
            return Err(UNSUPPORTED);
        }
        if info.query_count as usize > queue::MAX_OPS {
            return Err(OOM);
        }
        let render = &dev.queue.backend.render;
        let kind = match info.query_type {
            vk::QueryType::TIMESTAMP => Kind::Timestamps {
                storage: Storage::new(info.query_count as usize)?,
                clock: render
                    .clone()
                    .filter(|_| (36..=64).contains(&dev.timestamp_bits))
                    .map(|r| (r, dev.timestamp_bits)),
            },
            vk::QueryType::OCCLUSION
                if render.as_ref().is_some_and(|r| graphics::counts_samples(r)) =>
            {
                Kind::Samples(samples::Counts::new(info.query_count as usize)?)
            }
            _ => return Err(UNSUPPORTED),
        };
        let pool = Pool {
            count: info.query_count,
            kind,
        };
        create(out, alloc, Owned::new(&dev.queue, Arc::new(pool)))
    })
}

unsafe extern "system" fn host_reset(d: vk::Device, h: vk::QueryPool, first: u32, count: u32) {
    let _ = status(|| unsafe {
        let dev = d.get()?;
        dev.queue.check_live()?;
        if !dev.host_query_reset {
            return Err(UNSUPPORTED);
        }
        let pool = h.get()?.on(&dev.queue)?;
        let range = pool.range(first, count)?;
        match &pool.kind {
            Kind::Timestamps { storage, .. } => storage.reset(range),
            Kind::Samples(counts) => {
                counts.reset(range);
                Ok(())
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn get(
    d: vk::Device,
    h: vk::QueryPool,
    first: u32,
    count: u32,
    size: usize,
    data: *mut c_void,
    stride: u64,
    flags: Flags,
) -> vk::Result {
    status(|| unsafe {
        let queue = &d.get()?.queue;
        let pool = h.get()?.on(queue)?;
        let range = pool.range(first, count)?;
        let layout = pool.layout(count, stride, flags)?;
        layout.check_host(data, size)?;
        let live = || queue.check_live();
        let values = match &pool.kind {
            Kind::Timestamps { storage, .. } => storage.snapshot(range, layout.wait(), live)?,
            Kind::Samples(counts) => counts.snapshot(range, layout.wait(), live)?,
        };
        layout.write_host(data, size, &values)
    })
}

struct Destination<T> {
    memory: T,
    offset: u64,
    layout: Layout,
    row: u32,
}

pub(crate) struct Recorded {
    pool: Weak<Pool>,
    range: Range<usize>,
    action: Action,
    destination: Option<Destination<Weak<memory::Backing>>>,
}

impl Recorded {
    fn new(pool: &Arc<Pool>, range: Range<usize>, action: Action) -> Self {
        Self {
            pool: Arc::downgrade(pool),
            range,
            action,
            destination: None,
        }
    }
    pub(crate) fn live(&self) -> bool {
        self.pool.strong_count() != 0
            && self
                .destination
                .as_ref()
                .is_none_or(|d| d.memory.upgrade().is_some_and(|m| m.memory.live()))
    }
    pub(crate) fn extra_ops(&self) -> usize {
        self.range.len().saturating_sub(1)
    }
}

unsafe extern "system" fn reset(cmd: vk::CommandBuffer, h: vk::QueryPool, first: u32, count: u32) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            let dev = cmd.get()?.device.get()?;
            let pool = h.get()?.on(&dev.queue)?;
            let range = pool.range(first, count)?;
            if range.is_empty() {
                return Ok(());
            }
            match pool.kind {
                Kind::Timestamps { .. } => {
                    stream.query(Recorded::new(pool, range, Action::Reset), &[])
                }
                Kind::Samples(_) => {
                    let command = samples::Command::Reset(Arc::downgrade(pool), range);
                    stream.samples(command, &[])
                }
            }
            .map_err(error)
        })
    }
}

unsafe fn record_timestamp(
    cmd: vk::CommandBuffer,
    stage: Stage,
    h: vk::QueryPool,
    index: u32,
    modern: bool,
) {
    unsafe {
        command::record_graphics(cmd, |stream, _, place| {
            let command = cmd.get()?;
            if modern && !command.synchronization2 {
                return Err(UNSUPPORTED);
            }
            if stage.as_raw().count_ones() != 1 {
                return Err(INVALID);
            }
            // The entire preceding submission prefix retires before this
            // marker, even if the requested stage could execute earlier.
            if !matches!(
                stage,
                // HOST needs no queue capability for timestamp commands.
                // The marker still samples the device clock.
                Stage::HOST
                    | Stage::EARLY_FRAGMENT_TESTS
                    | Stage::LATE_FRAGMENT_TESTS
                    | Stage::INDEX_INPUT
            ) {
                barrier::queue_stages(stage)?;
            }
            let dev = command.device.get()?;
            let pool = h.get()?.on(&dev.queue)?;
            match pool.kind {
                Kind::Timestamps { clock: Some(_), .. } => (),
                Kind::Timestamps { clock: None, .. } => return Err(UNSUPPORTED),
                Kind::Samples(_) => return Err(INVALID),
            }
            let range = pool.range(index, 1)?;
            match place {
                // A pass can start with a deferred load clear. The marker
                // must not leapfrog it or cause the next draw to clear twice.
                Some(rendering::Place::Pass(scope)) => scope.flush_load(stream)?,
                Some(rendering::Place::Any(_)) => return Err(UNSUPPORTED),
                None => {}
            }
            stream
                .query(Recorded::new(pool, range, Action::Write), &[])
                .map_err(error)
        });
    }
}
unsafe extern "system" fn write(
    cmd: vk::CommandBuffer,
    stage: vk::PipelineStageFlags,
    h: vk::QueryPool,
    index: u32,
) {
    unsafe { record_timestamp(cmd, Stage::from_raw(stage.as_raw().into()), h, index, false) }
}
unsafe extern "system" fn write2(
    cmd: vk::CommandBuffer,
    stage: Stage,
    h: vk::QueryPool,
    index: u32,
) {
    unsafe { record_timestamp(cmd, stage, h, index, true) }
}

unsafe extern "system" fn copy(
    cmd: vk::CommandBuffer,
    h: vk::QueryPool,
    first: u32,
    count: u32,
    dst: vk::Buffer,
    offset: u64,
    stride: u64,
    flags: Flags,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            let d = cmd.get()?.device;
            let pool = h.get()?.on(&d.get()?.queue)?;
            let range = pool.range(first, count)?;
            let buffer = dst.get()?;
            let binding = buffer.backing(d, vk::BufferUsageFlags::TRANSFER_DST)?;
            let layout = pool.layout(count, stride, flags)?;
            layout.check_copy(offset, buffer.size)?;
            let base = binding.offset.checked_add(offset).ok_or(INVALID)?;
            let id = Arc::as_ptr(&binding.memory) as u64;
            let access = |bytes| g31_execution::Access {
                allocation: id,
                reservation: id,
                bytes,
                image: None,
                stage: g31_execution::Stage::Transfer,
                mode: g31_execution::Mode::Write,
                owner: Some(0),
            };
            if matches!(pool.kind, Kind::Samples(_)) {
                let end = base.checked_add(layout.bytes()).ok_or(INVALID)?;
                if end > binding.memory.size {
                    return Err(INVALID);
                }
                if range.is_empty() {
                    return Ok(());
                }
                let to = samples::Rows {
                    memory: Arc::downgrade(binding),
                    offset: base,
                    layout,
                };
                let command = samples::Command::Copy(Arc::downgrade(pool), range, to);
                return stream.samples(command, &[access(base..end)]).map_err(error);
            }
            // Each row is an independent GPU update. Never mark padding as
            // written and never capture a timestamp value during recording.
            for (row, slot) in range.enumerate() {
                let row = row as u32;
                let shape = layout.row(row, Some(0))?.ok_or(INVALID)?;
                let at = base.checked_add(shape.offset).ok_or(INVALID)?;
                let end = at.checked_add(shape.bytes().len() as u64).ok_or(INVALID)?;
                if end > binding.memory.size {
                    return Err(INVALID);
                }
                let mut op = Recorded::new(pool, slot..slot + 1, Action::Copy);
                op.destination = Some(Destination {
                    memory: Arc::downgrade(binding),
                    offset: base,
                    layout,
                    row,
                });
                stream.query(op, &[access(at..end)]).map_err(error)?;
            }
            Ok(())
        })
    }
}

pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCreateQueryPool" => entry!(make, vk::PFN_vkCreateQueryPool),
        b"vkDestroyQueryPool" => entry!(destroy::<vk::QueryPool>, vk::PFN_vkDestroyQueryPool),
        b"vkResetQueryPool" => entry!(host_reset, vk::PFN_vkResetQueryPool),
        b"vkGetQueryPoolResults" => entry!(get, vk::PFN_vkGetQueryPoolResults),
        b"vkCmdResetQueryPool" => entry!(reset, vk::PFN_vkCmdResetQueryPool),
        b"vkCmdWriteTimestamp" => entry!(write, vk::PFN_vkCmdWriteTimestamp),
        b"vkCmdWriteTimestamp2" => entry!(write2, vk::PFN_vkCmdWriteTimestamp2),
        b"vkCmdCopyQueryPoolResults" => entry!(copy, vk::PFN_vkCmdCopyQueryPoolResults),
        _ => samples::lookup(name),
    }
}
