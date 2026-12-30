//! Both Vulkan submission ABIs are converted to the same owned queue input.
//! Decode the whole call before reserving the first semaphore or fence.
use super::*;
use vk::PipelineStageFlags2 as Stage;

#[derive(Default)]
struct Batch {
    sync: Submit,
    commands: Vec<Arc<queue::Buffer>>,
}

// Bound aggregate host copies across all arrays in a single call, including
// storage for the executor's generated binary and timeline dependencies.
struct Budget(usize);
impl Budget {
    fn reserve<T>(&mut self, list: &mut Vec<T>, count: usize) -> Result {
        let bytes = count.checked_mul(size_of::<T>()).ok_or(OOM)?;
        self.0 = self.0.checked_sub(bytes).ok_or(OOM)?;
        list.try_reserve_exact(count).map_err(|_| OOM)
    }
}

impl Batch {
    fn new(budget: &mut Budget, waits: u32, signals: u32, commands: u32) -> Result<Self> {
        let mut b = Self::default();
        let (w, s) = (waits as usize, signals as usize);
        let deps = w.checked_add(s).ok_or(OOM)?;
        budget.reserve(&mut b.sync.binary_waits, w)?;
        budget.reserve(&mut b.sync.binary_signals, s)?;
        budget.reserve(&mut b.sync.waits, deps)?;
        budget.reserve(&mut b.sync.signals, s)?;
        budget.reserve(&mut b.sync.after, deps)?;
        budget.reserve(&mut b.commands, commands as usize)?;
        Ok(b)
    }

    unsafe fn point(
        &mut self,
        queue: &Queue,
        sem: vk::Semaphore,
        value: Option<u64>,
        signal: bool,
    ) -> Result {
        // SAFETY: the Vulkan caller pins handles for input capture. Only
        // service-owned synchronization objects survive the call.
        match unsafe { sem.get()? }.on(queue)? {
            Semaphore::Binary(b) if signal => self.sync.binary_signals.push(b.clone()),
            Semaphore::Binary(b) => self.sync.binary_waits.push(b.clone()),
            Semaphore::Timeline(t) if signal => self.sync.signals.push(t.at(value.ok_or(INVALID)?)),
            Semaphore::Timeline(t) => self.sync.waits.push(t.at(value.ok_or(INVALID)?)),
        }
        Ok(())
    }

    unsafe fn stream(&mut self, queue: &Queue, cmd: vk::CommandBuffer, inspect: bool) -> Result {
        let cmd = unsafe { cmd.get()? };
        let state = if inspect {
            cmd.stream.state()
        } else {
            cmd.stream.quick_state()
        };
        if !ptr::eq(queue, &unsafe { cmd.device.get()? }.queue)
            || !matches!(state, queue::State::Executable | queue::State::Pending)
        {
            return Err(INVALID);
        }
        self.commands.push(cmd.stream.clone());
        Ok(())
    }
}

unsafe fn copy_legacy(
    queue: &Queue,
    info: &vk::SubmitInfo<'_>,
    budget: &mut Budget,
    inspect: bool,
) -> Result<Batch> {
    if info.s_type != vk::StructureType::SUBMIT_INFO {
        return Err(INVALID);
    }
    let mut b = Batch::new(
        budget,
        info.wait_semaphore_count,
        info.signal_semaphore_count,
        info.command_buffer_count,
    )?;
    let mut waits = &[][..];
    let mut signals = &[][..];
    // SAFETY: all pNext and counted inputs are read only until return.
    unsafe {
        let mut has_times = false;
        chain(info.p_next, |kind, p| {
            if kind != vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO {
                return Err(UNSUPPORTED);
            }
            let times = &*p.cast::<vk::TimelineSemaphoreSubmitInfo<'_>>();
            if has_times
                || times.wait_semaphore_value_count != 0
                    && times.wait_semaphore_value_count != info.wait_semaphore_count
                || times.signal_semaphore_value_count != 0
                    && times.signal_semaphore_value_count != info.signal_semaphore_count
            {
                return Err(INVALID);
            }
            has_times = true;
            waits = items(
                times.p_wait_semaphore_values,
                times.wait_semaphore_value_count,
            )?;
            signals = items(
                times.p_signal_semaphore_values,
                times.signal_semaphore_value_count,
            )?;
            Ok(())
        })?;
        let stages = items(info.p_wait_dst_stage_mask, info.wait_semaphore_count)?;
        for (i, &sem) in items(info.p_wait_semaphores, info.wait_semaphore_count)?
            .iter()
            .enumerate()
        {
            if stages[i].is_empty() && !queue.synchronization2 {
                return Err(INVALID);
            }
            barrier::queue_stages(Stage::from_raw(stages[i].as_raw().into()))?;
            b.point(queue, sem, waits.get(i).copied(), false)?;
        }
        for (i, &sem) in items(info.p_signal_semaphores, info.signal_semaphore_count)?
            .iter()
            .enumerate()
        {
            b.point(queue, sem, signals.get(i).copied(), true)?;
        }
        for &cmd in items(info.p_command_buffers, info.command_buffer_count)? {
            b.stream(queue, cmd, inspect)?;
        }
    }
    Ok(b)
}

unsafe fn copy_modern(
    queue: &Queue,
    info: &vk::SubmitInfo2<'_>,
    budget: &mut Budget,
    inspect: bool,
) -> Result<Batch> {
    if info.s_type != vk::StructureType::SUBMIT_INFO_2 {
        return Err(INVALID);
    }
    if !info.flags.is_empty() || !info.p_next.is_null() {
        return Err(UNSUPPORTED);
    }
    let mut b = Batch::new(
        budget,
        info.wait_semaphore_info_count,
        info.signal_semaphore_info_count,
        info.command_buffer_info_count,
    )?;
    // SAFETY: fields are consumed immediately. The serial executor waits for
    // the complete preceding job and publishes signals only after retirement.
    unsafe {
        for (signal, points) in [
            (
                false,
                items(info.p_wait_semaphore_infos, info.wait_semaphore_info_count)?,
            ),
            (
                true,
                items(
                    info.p_signal_semaphore_infos,
                    info.signal_semaphore_info_count,
                )?,
            ),
        ] {
            for p in points {
                if p.s_type != vk::StructureType::SEMAPHORE_SUBMIT_INFO || p.device_index != 0 {
                    return Err(INVALID);
                }
                if !p.p_next.is_null() {
                    return Err(UNSUPPORTED);
                }
                barrier::queue_stages(p.stage_mask)?;
                b.point(queue, p.semaphore, Some(p.value), signal)?;
            }
        }
        for c in items(info.p_command_buffer_infos, info.command_buffer_info_count)? {
            // Zero selects all devices. The only explicit mask here is 1.
            if c.s_type != vk::StructureType::COMMAND_BUFFER_SUBMIT_INFO || c.device_mask > 1 {
                return Err(INVALID);
            }
            if !c.p_next.is_null() {
                return Err(UNSUPPORTED);
            }
            b.stream(queue, c.command_buffer, inspect)?;
        }
    }
    Ok(b)
}

/// No resource is sparse, so there is nothing to bind. Semaphores and fences
/// take their turn all the same.
unsafe fn copy_sparse(
    queue: &Queue,
    info: &vk::BindSparseInfo<'_>,
    budget: &mut Budget,
    inspect: bool,
) -> Result<Batch> {
    if info.s_type != vk::StructureType::BIND_SPARSE_INFO {
        return Err(INVALID);
    }
    if [
        info.buffer_bind_count,
        info.image_opaque_bind_count,
        info.image_bind_count,
    ] != [0; 3]
    {
        return Err(UNSUPPORTED);
    }
    let waits = info.wait_semaphore_count as usize;
    let mut stages = Vec::new();
    budget.reserve(&mut stages, waits)?;
    stages.resize(waits, vk::PipelineStageFlags::ALL_COMMANDS);
    let info = vk::SubmitInfo {
        p_next: info.p_next,
        wait_semaphore_count: info.wait_semaphore_count,
        p_wait_semaphores: info.p_wait_semaphores,
        p_wait_dst_stage_mask: stages.as_ptr(),
        signal_semaphore_count: info.signal_semaphore_count,
        p_signal_semaphores: info.p_signal_semaphores,
        ..Default::default()
    };
    // SAFETY: the arrays are those of the application, or live until the end.
    unsafe { copy_legacy(queue, &info, budget, inspect) }
}

unsafe fn enqueue<T>(
    queue: &Queue,
    infos: &[T],
    fence: vk::Fence,
    copy: unsafe fn(&Queue, &T, &mut Budget, bool) -> Result<Batch>,
) -> Result {
    queue.check_live()?;
    let mut budget = Budget(32 << 20);
    let mut batches = Vec::new();
    budget.reserve(&mut batches, infos.len().max(1))?;
    let inspect = infos.len() > 1;
    for info in infos {
        batches.push(unsafe { copy(queue, info, &mut budget, inspect)? });
    }
    if batches.is_empty() {
        // Even submitCount zero must retire after earlier queue operations.
        batches.push(Batch::default());
    }
    let mut output = if fence == vk::Fence::null() {
        None
    } else {
        Some(unsafe { fence.get()? }.on(queue)?.lock().unwrap())
    };
    if output
        .as_deref()
        .is_some_and(|v| !matches!(v, Fence::Unsignaled))
    {
        return Err(INVALID);
    }
    let mut tail = queue.tail.lock().unwrap();
    for (i, batch) in batches.into_iter().enumerate() {
        let ticket = match queue.backend.submit(&batch.commands, batch.sync) {
            Ok(ticket) => ticket,
            Err(e) if i == 0 => return Err(error(e)),
            Err(_) => {
                // After partial admission no retry or unattached fence can
                // safely represent the whole call. Wake all device waiters.
                queue.backend.sync().lose();
                return Err(LOST);
            }
        };
        *tail = Some(ticket);
    }
    if let Some(state) = output.as_deref_mut() {
        *state = Fence::Pending(tail.as_ref().ok_or(LOST)?.clone());
    }
    Ok(())
}

pub(super) unsafe extern "system" fn legacy(
    queue: vk::Queue,
    count: u32,
    infos: *const vk::SubmitInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    status(|| unsafe { enqueue(Queue::get(queue)?, items(infos, count)?, fence, copy_legacy) })
}

pub(super) unsafe extern "system" fn sparse(
    queue: vk::Queue,
    count: u32,
    infos: *const vk::BindSparseInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    status(|| unsafe { enqueue(Queue::get(queue)?, items(infos, count)?, fence, copy_sparse) })
}

pub(super) unsafe extern "system" fn modern(
    queue: vk::Queue,
    count: u32,
    infos: *const vk::SubmitInfo2<'_>,
    fence: vk::Fence,
) -> vk::Result {
    status(|| unsafe {
        let queue = Queue::get(queue)?;
        if !queue.synchronization2 {
            return Err(UNSUPPORTED);
        }
        enqueue(queue, items(infos, count)?, fence, copy_modern)
    })
}
