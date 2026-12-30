use super::*;
use g31_execution::{Binary, Submit, Timeline, WaitMode};
use std::time::{Duration, Instant};

mod barrier;
pub(crate) mod event;
pub(crate) mod query;
mod submit;
#[cfg(test)]
mod tests;
pub(super) use barrier::{barrier_scope, family};

// A live queue resides inside the parent device's stable slot. Store its
// identity for validation, never a callback or a borrow of client memory.
pub(super) struct Owned<T> {
    pub(super) owner: usize,
    value: T,
}
impl<T> Owned<T> {
    fn new(queue: &Queue, value: T) -> Self {
        Self {
            owner: ptr::from_ref(queue).addr(),
            value,
        }
    }
    pub(super) fn on(&self, queue: &Queue) -> Result<&T> {
        if ptr::from_ref(queue).addr() != self.owner {
            return Err(INVALID);
        }
        Ok(&self.value)
    }
}

pub(super) enum Fence {
    Unsignaled,
    Signaled,
    Pending(Ticket),
}
impl Object for vk::Fence {
    type Data = Owned<Mutex<Fence>>;
}

impl Fence {
    fn done(&self) -> Result<bool> {
        match self {
            Self::Unsignaled => Ok(false),
            Self::Signaled => Ok(true),
            Self::Pending(t) => match t.status() {
                Some(Ok(())) => Ok(true),
                Some(Err(e)) => Err(error(e)),
                None => Ok(false),
            },
        }
    }
}

unsafe extern "system" fn fence(
    device: vk::Device,
    info: *const vk::FenceCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Fence,
) -> vk::Result {
    status(|| unsafe {
        let queue = &device.get()?.queue;
        queue.check_live()?;
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::FENCE_CREATE_INFO
            || !vk::FenceCreateFlags::SIGNALED.contains(info.flags)
        {
            return Err(INVALID);
        }
        if !info.p_next.is_null() {
            return Err(UNSUPPORTED);
        }
        let state = if info.flags.contains(vk::FenceCreateFlags::SIGNALED) {
            Fence::Signaled
        } else {
            Fence::Unsignaled
        };
        create(out, alloc, Owned::new(queue, Mutex::new(state)))
    })
}

unsafe extern "system" fn get_status(device: vk::Device, fence: vk::Fence) -> vk::Result {
    status(|| unsafe {
        let queue = &device.get()?.queue;
        queue.check_live()?;
        if fence.get()?.on(queue)?.lock().unwrap().done()? {
            Ok(())
        } else {
            Err(vk::Result::NOT_READY)
        }
    })
}

unsafe extern "system" fn reset(
    device: vk::Device,
    n: u32,
    fences: *const vk::Fence,
) -> vk::Result {
    status(|| unsafe {
        let queue = &device.get()?.queue;
        queue.check_live()?;
        let handles = items(fences, n)?;
        if handles.is_empty() {
            return Err(INVALID);
        }
        // Reset is externally synchronized. Validate every fence before
        // touching any, so a pending last handle cannot reset the prefix.
        for f in handles {
            let guard = f.get()?.on(queue)?.lock().unwrap();
            if matches!(*guard, Fence::Pending(_)) && !guard.done()? {
                return Err(INVALID);
            }
        }
        for f in handles {
            *f.get()?.on(queue)?.lock().unwrap() = Fence::Unsignaled;
        }
        Ok(())
    })
}

unsafe extern "system" fn wait(
    device: vk::Device,
    n: u32,
    fences: *const vk::Fence,
    all: vk::Bool32,
    ns: u64,
) -> vk::Result {
    status(|| unsafe {
        let queue = &device.get()?.queue;
        let handles = items(fences, n)?;
        if handles.is_empty() {
            return Err(INVALID);
        }
        let start = Instant::now();
        let budget = Duration::from_nanos(ns);
        if all != 0 || handles.len() == 1 {
            queue.check_live()?;
            let mut done = 0;
            for handle in handles {
                let ticket = match &*handle.get()?.on(queue)?.lock().unwrap() {
                    Fence::Signaled => None,
                    Fence::Pending(t) => Some(t.clone()),
                    // Another thread may still submit it.
                    Fence::Unsignaled => break,
                };
                if let Some(ticket) = ticket {
                    match ticket.wait(budget.saturating_sub(start.elapsed())) {
                        Ok(()) => (),
                        Err(g31_execution::Error::Timeout) => return Err(vk::Result::TIMEOUT),
                        Err(e) => return Err(error(e)),
                    }
                }
                done += 1;
            }
            if done == handles.len() {
                return Ok(());
            }
        }
        loop {
            queue.check_live()?;
            let mut ready = 0;
            for handle in handles {
                ready += usize::from(handle.get()?.on(queue)?.lock().unwrap().done()?);
            }
            if ready == handles.len() || (all == 0 && ready > 0) {
                return Ok(());
            }
            let left = budget.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Err(vk::Result::TIMEOUT);
            }
            std::thread::sleep(left.min(Duration::from_millis(1)));
        }
    })
}

pub(super) enum Semaphore {
    Binary(Binary),
    Timeline(Timeline),
}
impl Object for vk::Semaphore {
    type Data = Owned<Semaphore>;
}

unsafe extern "system" fn semaphore(
    device: vk::Device,
    info: *const vk::SemaphoreCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Semaphore,
) -> vk::Result {
    status(|| unsafe {
        let info = &items(info, 1)?[0];
        let logical = device.get()?;
        logical.queue.check_live()?;
        if info.s_type != vk::StructureType::SEMAPHORE_CREATE_INFO || !info.flags.is_empty() {
            return Err(INVALID);
        }
        let sync = logical.queue.backend.sync();
        let mut kind_info = None;
        chain(info.p_next, |kind, p| {
            if kind != vk::StructureType::SEMAPHORE_TYPE_CREATE_INFO {
                return Err(UNSUPPORTED);
            }
            if kind_info.is_some() {
                return Err(INVALID);
            }
            let flags = &*p.cast::<vk::SemaphoreTypeCreateInfo<'_>>();
            kind_info = Some((flags.semaphore_type, flags.initial_value));
            Ok(())
        })?;
        let sem = match kind_info {
            None | Some((vk::SemaphoreType::BINARY, _)) => Semaphore::Binary(sync.binary()),
            Some((vk::SemaphoreType::TIMELINE, value)) if logical.timeline => {
                Semaphore::Timeline(sync.timeline(value))
            }
            _ => return Err(UNSUPPORTED),
        };
        create(out, alloc, Owned::new(&logical.queue, sem))
    })
}

unsafe fn timeline(queue: &Queue, handle: vk::Semaphore) -> Result<Timeline> {
    let Semaphore::Timeline(t) = (unsafe { handle.get()? }).on(queue)? else {
        return Err(INVALID);
    };
    Ok(t.clone())
}

unsafe extern "system" fn value(
    device: vk::Device,
    handle: vk::Semaphore,
    out: *mut u64,
) -> vk::Result {
    status(|| unsafe {
        let queue = &device.get()?.queue;
        queue.check_live()?;
        *out.as_mut().ok_or(INVALID)? = timeline(queue, handle)?.value();
        Ok(())
    })
}

unsafe extern "system" fn signal(
    device: vk::Device,
    info: *const vk::SemaphoreSignalInfo<'_>,
) -> vk::Result {
    status(|| unsafe {
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::SEMAPHORE_SIGNAL_INFO || !info.p_next.is_null() {
            return Err(INVALID);
        }
        let queue = &device.get()?.queue;
        let point = timeline(queue, info.semaphore)?.at(info.value);
        queue.backend.sync().host_signal(point).map_err(error)
    })
}

unsafe extern "system" fn wait_points(
    device: vk::Device,
    info: *const vk::SemaphoreWaitInfo<'_>,
    ns: u64,
) -> vk::Result {
    status(|| unsafe {
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::SEMAPHORE_WAIT_INFO
            || !info.p_next.is_null()
            || !vk::SemaphoreWaitFlags::ANY.contains(info.flags)
            || info.semaphore_count == 0
        {
            return Err(INVALID);
        }
        let queue = &device.get()?.queue;
        let mode = if info.flags.contains(vk::SemaphoreWaitFlags::ANY) {
            WaitMode::Any
        } else {
            WaitMode::All
        };
        let values = items(info.p_values, info.semaphore_count)?;
        let mut points = Vec::new();
        points.try_reserve_exact(values.len()).map_err(|_| OOM)?;
        for (s, &v) in items(info.p_semaphores, info.semaphore_count)?
            .iter()
            .zip(values)
        {
            points.push(timeline(queue, *s)?.at(v));
        }
        queue
            .backend
            .sync()
            .wait(&points, mode, Duration::from_nanos(ns))
            .map_err(error)
    })
}

pub(super) fn lookup(cmd: &[u8]) -> vk::PFN_vkVoidFunction {
    match cmd {
        b"vkCmdPipelineBarrier2" => entry!(barrier::record, vk::PFN_vkCmdPipelineBarrier2),
        b"vkQueueSubmit" => entry!(submit::legacy, vk::PFN_vkQueueSubmit),
        b"vkQueueSubmit2" => entry!(submit::modern, vk::PFN_vkQueueSubmit2),
        b"vkQueueBindSparse" => entry!(submit::sparse, vk::PFN_vkQueueBindSparse),
        b"vkCreateFence" => entry!(fence, vk::PFN_vkCreateFence),
        b"vkDestroyFence" => entry!(destroy::<vk::Fence>, vk::PFN_vkDestroyFence),
        b"vkGetFenceStatus" => entry!(get_status, vk::PFN_vkGetFenceStatus),
        b"vkResetFences" => entry!(reset, vk::PFN_vkResetFences),
        b"vkWaitForFences" => entry!(wait, vk::PFN_vkWaitForFences),
        b"vkCreateSemaphore" => entry!(semaphore, vk::PFN_vkCreateSemaphore),
        b"vkDestroySemaphore" => entry!(destroy::<vk::Semaphore>, vk::PFN_vkDestroySemaphore),
        b"vkWaitSemaphores" => entry!(wait_points, vk::PFN_vkWaitSemaphores),
        b"vkSignalSemaphore" => entry!(signal, vk::PFN_vkSignalSemaphore),
        b"vkGetSemaphoreCounterValue" => entry!(value, vk::PFN_vkGetSemaphoreCounterValue),
        _ => event::lookup(cmd).or_else(|| query::lookup(cmd)),
    }
}
