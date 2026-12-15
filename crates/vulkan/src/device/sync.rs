use super::*;
use g31_execution::{Binary, Submit, Timeline, WaitMode};
use std::time::{Duration, Instant};

pub(super) enum Fence {
    Unsignaled,
    Signaled,
    Pending(Ticket),
}
impl Object for vk::Fence {
    type Data = Mutex<Fence>;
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
    _: vk::Device,
    info: *const vk::FenceCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Fence,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        let state = if info.flags.contains(vk::FenceCreateFlags::SIGNALED) {
            Fence::Signaled
        } else {
            Fence::Unsignaled
        };
        create(out, alloc, Mutex::new(state))
    })
}

unsafe extern "system" fn get_status(device: vk::Device, fence: vk::Fence) -> vk::Result {
    status(|| unsafe {
        device.get()?.queue.check_live()?;
        if fence.get()?.lock().unwrap().done()? {
            Ok(())
        } else {
            Err(vk::Result::NOT_READY)
        }
    })
}

unsafe extern "system" fn reset(_: vk::Device, n: u32, fences: *const vk::Fence) -> vk::Result {
    status(|| unsafe {
        for f in items(fences, n)? {
            let mut guard = f.get()?.lock().unwrap();
            if matches!(*guard, Fence::Pending(_)) && !guard.done()? {
                return Err(INVALID);
            }
            *guard = Fence::Unsignaled;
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
        let start = Instant::now();
        let budget = Duration::from_nanos(ns);
        loop {
            queue.check_live()?;
            let mut ready = 0;
            for handle in handles {
                ready += usize::from(handle.get()?.lock().unwrap().done()?);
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
    type Data = Semaphore;
}

unsafe extern "system" fn semaphore(
    device: vk::Device,
    info: *const vk::SemaphoreCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Semaphore,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        let logical = device.get()?;
        let sync = logical.queue.backend.sync();
        let mut sem = Semaphore::Binary(sync.binary());
        chain(info.p_next, |kind, p| {
            if kind == vk::StructureType::SEMAPHORE_TYPE_CREATE_INFO {
                let flags = &*p.cast::<vk::SemaphoreTypeCreateInfo<'_>>();
                if flags.semaphore_type == vk::SemaphoreType::TIMELINE && logical.timeline {
                    sem = Semaphore::Timeline(sync.timeline(flags.initial_value));
                } else if flags.semaphore_type != vk::SemaphoreType::BINARY {
                    return Err(UNSUPPORTED);
                }
            }
            Ok(())
        })?;
        create(out, alloc, sem)
    })
}

unsafe fn timeline(handle: vk::Semaphore) -> Result<Timeline> {
    let Semaphore::Timeline(t) = (unsafe { handle.get()? }) else {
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
        device.get()?.queue.check_live()?;
        *out.as_mut().ok_or(INVALID)? = timeline(handle)?.value();
        Ok(())
    })
}

unsafe extern "system" fn signal(
    device: vk::Device,
    info: *const vk::SemaphoreSignalInfo<'_>,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        let point = timeline(info.semaphore)?.at(info.value);
        device
            .get()?
            .queue
            .backend
            .sync()
            .host_signal(point)
            .map_err(error)
    })
}

unsafe extern "system" fn wait_points(
    device: vk::Device,
    info: *const vk::SemaphoreWaitInfo<'_>,
    ns: u64,
) -> vk::Result {
    status(|| unsafe {
        let info = info.as_ref().ok_or(INVALID)?;
        let mode = if info.flags.contains(vk::SemaphoreWaitFlags::ANY) {
            WaitMode::Any
        } else {
            WaitMode::All
        };
        let values = items(info.p_values, info.semaphore_count)?;
        let mut points = Vec::new();
        for (s, &v) in items(info.p_semaphores, info.semaphore_count)?
            .iter()
            .zip(values)
        {
            points.push(timeline(*s)?.at(v));
        }
        device
            .get()?
            .queue
            .backend
            .sync()
            .wait(&points, mode, Duration::from_nanos(ns))
            .map_err(error)
    })
}

unsafe fn copy_submit(info: &vk::SubmitInfo<'_>) -> Result<(Submit, Vec<Arc<queue::Buffer>>)> {
    let mut submit = Submit::default();
    let mut waits = &[][..];
    let mut signals = &[][..];
    unsafe {
        chain(info.p_next, |kind, p| {
            if kind == vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO {
                let times = &*p.cast::<vk::TimelineSemaphoreSubmitInfo<'_>>();
                waits = items(
                    times.p_wait_semaphore_values,
                    times.wait_semaphore_value_count,
                )?;
                signals = items(
                    times.p_signal_semaphore_values,
                    times.signal_semaphore_value_count,
                )?;
            }
            Ok(())
        })?;
        let stages = items(info.p_wait_dst_stage_mask, info.wait_semaphore_count)?;
        for (i, s) in items(info.p_wait_semaphores, info.wait_semaphore_count)?
            .iter()
            .enumerate()
        {
            if stages[i].is_empty() {
                return Err(INVALID);
            }
            match s.get()? {
                Semaphore::Binary(b) => submit.binary_waits.push(b.clone()),
                Semaphore::Timeline(t) => submit.waits.push(t.at(*waits.get(i).ok_or(INVALID)?)),
            }
        }
        for (i, s) in items(info.p_signal_semaphores, info.signal_semaphore_count)?
            .iter()
            .enumerate()
        {
            match s.get()? {
                Semaphore::Binary(b) => submit.binary_signals.push(b.clone()),
                Semaphore::Timeline(t) => {
                    submit.signals.push(t.at(*signals.get(i).ok_or(INVALID)?))
                }
            }
        }
        let mut streams = Vec::new();
        for cmd in items(info.p_command_buffers, info.command_buffer_count)? {
            streams.push(cmd.get()?.stream.clone());
        }
        Ok((submit, streams))
    }
}

unsafe extern "system" fn submit(
    queue: vk::Queue,
    count: u32,
    infos: *const vk::SubmitInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    status(|| unsafe {
        let queue = Queue::get(queue)?;
        let mut batches = Vec::new();
        batches.try_reserve(count as usize).map_err(|_| OOM)?;
        for info in items(infos, count)? {
            batches.push(copy_submit(info)?);
        }
        if batches.is_empty() {
            batches.push((Submit::default(), Vec::new()));
        }
        let mut output = if fence == vk::Fence::null() {
            None
        } else {
            Some(fence.get()?.lock().unwrap())
        };
        if output
            .as_deref()
            .is_some_and(|v| !matches!(v, Fence::Unsignaled))
        {
            return Err(INVALID);
        }
        let mut tail = queue.tail.lock().unwrap();
        for (i, (submit, commands)) in batches.into_iter().enumerate() {
            let ticket = match queue.backend.submit(&commands, submit) {
                Ok(ticket) => ticket,
                Err(e) if i == 0 => return Err(error(e)),
                Err(_) => {
                    // Earlier batches are already accepted. Do not report
                    // retryable allocation failure after partial execution.
                    queue.backend.sync().lose();
                    return Err(LOST);
                }
            };
            *tail = Some(ticket);
        }
        if let Some(state) = output.as_deref_mut() {
            *state = Fence::Pending(tail.as_ref().unwrap().clone());
        }
        Ok(())
    })
}

pub(super) fn lookup(cmd: &[u8]) -> vk::PFN_vkVoidFunction {
    match cmd {
        b"vkQueueSubmit" => entry!(submit, vk::PFN_vkQueueSubmit),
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
        _ => None,
    }
}
