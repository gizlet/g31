use super::super::sync::{Fence, Semaphore};
use super::*;
use g31_execution::{Binary, Submit};
use std::sync::TryLockError;

unsafe fn binary(q: &Queue, handle: vk::Semaphore) -> Result<Binary> {
    match unsafe { handle.get()? }.on(q)? {
        Semaphore::Binary(b) => Ok(b.clone()),
        _ => Err(INVALID),
    }
}

/// Only the compositor, X server or scanout release proves availability.
/// Also wait for the queue operation which consumed the previous binary
/// payload to retire, even if display release arrived before that point.
fn available(shared: &Shared, state: &mut Cycle) -> Result<Option<usize>> {
    if state.closed {
        return Err(STALE);
    }
    if let Some(code) = state.failure {
        return Err(code);
    }
    let guard = match shared.surface.platform.try_lock() {
        Ok(g) => g,
        Err(TryLockError::WouldBlock) => return Ok(None),
        Err(TryLockError::Poisoned(_)) => return Err(wsi::LOST),
    };
    let platform = guard.as_ref().ok_or(wsi::LOST)?;
    for step in 0..state.slots.len() {
        let i = (state.next + step) % state.slots.len();
        let slot = &mut state.slots[i];
        platform.status(slot.frame)?;
        if let Ownership::Display(ticket) = &slot.owner {
            match ticket.status() {
                Some(Err(_)) => return Err(LOST),
                Some(Ok(())) if platform.released(slot.frame.key)? => {
                    slot.owner = Ownership::Available
                }
                _ => (),
            }
        }
        if matches!(slot.owner, Ownership::Available) {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

unsafe fn acquire(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    timeout: u64,
    semaphore: vk::Semaphore,
    fence: vk::Fence,
    out: *mut u32,
) -> Result {
    if out.is_null() || !out.is_aligned() || semaphore.is_null() && fence.is_null() {
        return Err(INVALID);
    }
    let chain = unsafe { swapchain.get()? };
    let queue = &unsafe { device.get()? }.queue;
    if chain.device != device || !queue.swapchain {
        return Err(INVALID);
    }
    let sem = if semaphore.is_null() {
        None
    } else {
        Some(unsafe { binary(queue, semaphore)? })
    };
    let target = if fence.is_null() {
        None
    } else {
        Some(unsafe { fence.get()? }.on(queue)?)
    };
    let shared = &chain.shared;
    let start = Instant::now();
    let limit = Duration::from_nanos(timeout);
    loop {
        queue.check_live()?;
        {
            let active = shared.surface.active.lock().unwrap();
            if *active != Some(shared.id) {
                return Err(STALE);
            }
            let mut state = shared.state.lock().unwrap();
            if let Some(i) = available(shared, &mut state)? {
                // Validate both outputs before committing either. A busy
                // semaphore or invalid fence leaves the image in the pool.
                let mut fence = target.map(|f| f.lock().unwrap());
                if fence
                    .as_deref()
                    .is_some_and(|f| !matches!(f, Fence::Unsignaled))
                {
                    return Err(INVALID);
                }
                state.slots[i].owner = Ownership::Application;
                state.slots[i].mark(true);
                if let Some(b) = &sem
                    && let Err(e) = queue.backend.sync().acquired(b)
                {
                    state.slots[i].mark(false);
                    state.slots[i].owner = Ownership::Available;
                    return Err(error(e));
                }
                if let Some(f) = fence.as_deref_mut() {
                    *f = Fence::Signaled
                }
                state.next = (i + 1) % state.slots.len();
                // SAFETY: exactly one writable u32 was checked above.
                unsafe { out.write(i as u32) }
                return Ok(());
            }
        }
        if timeout == 0 {
            return Err(vk::Result::NOT_READY);
        }
        let left = if timeout == u64::MAX {
            Duration::MAX
        } else {
            limit.saturating_sub(start.elapsed())
        };
        if left.is_zero() {
            return Err(vk::Result::TIMEOUT);
        }
        std::thread::sleep(left.min(Duration::from_millis(1)));
    }
}

unsafe extern "system" fn next(
    device: vk::Device,
    swap: vk::SwapchainKHR,
    timeout: u64,
    sem: vk::Semaphore,
    fence: vk::Fence,
    index: *mut u32,
) -> vk::Result {
    status(|| unsafe { acquire(device, swap, timeout, sem, fence, index) })
}

unsafe extern "system" fn next2(
    device: vk::Device,
    info: *const vk::AcquireNextImageInfoKHR<'_>,
    out: *mut u32,
) -> vk::Result {
    status(|| unsafe {
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::ACQUIRE_NEXT_IMAGE_INFO_KHR
            || info.device_mask != 1
            || !info.p_next.is_null()
        {
            return Err(INVALID);
        }
        acquire(
            device,
            info.swapchain,
            info.timeout,
            info.semaphore,
            info.fence,
            out,
        )
    })
}

#[derive(Clone)]
struct Request {
    shared: Arc<Shared>,
    index: usize,
}
impl Request {
    fn reserve(&self) -> Result<vk::Result> {
        let mut state = self.shared.state.lock().unwrap();
        let slot = state.slots.get(self.index).ok_or(INVALID)?;
        if !matches!(slot.owner, Ownership::Application)
            || slot
                .binding
                .projected
                .read(&slot.binding, 0)
                .map_err(error)?
                .0
                != vk::ImageLayout::PRESENT_SRC_KHR
        {
            return Err(INVALID);
        }
        let mut result = state.failure.unwrap_or(vk::Result::SUCCESS);
        if result == vk::Result::SUCCESS {
            let platform = self.shared.surface.platform.lock().unwrap();
            if let Err(e) = platform.as_ref().ok_or(wsi::LOST)?.status(slot.frame) {
                result = e;
                state.failure = Some(e);
            }
        }
        let slot = &mut state.slots[self.index];
        slot.owner = Ownership::Reserved;
        slot.mark(false);
        Ok(result)
    }
    fn finish(&self, ticket: Option<&Ticket>) {
        let mut state = self.shared.state.lock().unwrap();
        if let Some(slot) = state.slots.get_mut(self.index) {
            slot.owner = if let Some(t) = ticket {
                Ownership::Submitted(t.clone())
            } else {
                slot.mark(true);
                Ownership::Application
            };
        }
    }

    // The progress engine never waits on a window-system roundtrip, or
    // borrows a VkPresentInfoKHR, semaphore handle or application allocator.
    fn poll(&self, elapsed: Duration) -> std::result::Result<bool, Error> {
        let expired = elapsed >= Duration::from_secs(5);
        let mut state = match self.shared.state.try_lock() {
            Ok(s) => s,
            Err(TryLockError::WouldBlock) if !expired => return Ok(false),
            Err(_) => return Err(Error::DeviceLost),
        };
        if state.closed || state.failure.is_some() {
            return Ok(true);
        }
        let slot = &mut state.slots[self.index];
        let ticket = match &slot.owner {
            Ownership::Reserved if expired => return Err(Error::DeviceLost),
            Ownership::Reserved => return Ok(false),
            Ownership::Submitted(t) => t.clone(),
            _ => return Ok(true),
        };
        let guard = match self.shared.surface.platform.try_lock() {
            Ok(g) => g,
            Err(TryLockError::WouldBlock) if !expired => return Ok(false),
            Err(_) => {
                state.failure = Some(wsi::LOST);
                return Ok(true);
            }
        };
        let Some(platform) = guard.as_ref() else {
            state.failure = Some(wsi::LOST);
            return Ok(true);
        };
        match platform.present(slot.frame.key) {
            Ok(()) => slot.owner = Ownership::Display(ticket),
            Err(vk::Result::NOT_READY) if !expired => return Ok(false),
            Err(vk::Result::NOT_READY) => state.failure = Some(STALE),
            Err(e) => state.failure = Some(e),
        }
        Ok(true)
    }
    fn complete_in_call(&self, failed: Option<vk::Result>) -> vk::Result {
        let Ok(mut state) = self.shared.state.lock() else {
            return LOST;
        };
        // A mixed present may already have handed some images to the
        // server. Only cancel a pending synchronous handoff on timeout.
        // The same mutex protects poll's native call from a late commit.
        if let Some(e) = failed
            && (e == LOST
                || (self.shared.surface.synchronous
                    && state
                        .slots
                        .get(self.index)
                        .is_some_and(|slot| matches!(slot.owner, Ownership::Submitted(_)))))
        {
            state.failure.get_or_insert(e);
        }
        state.failure.unwrap_or(vk::Result::SUCCESS)
    }
}

unsafe fn enqueue(queue: &Queue, info: &vk::PresentInfoKHR<'_>) -> Result {
    if !queue.swapchain
        || info.s_type != vk::StructureType::PRESENT_INFO_KHR
        || info.swapchain_count == 0
    {
        return Err(INVALID);
    }
    queue.check_live()?;
    let mut submit = Submit::default();
    let mut pending = Vec::new();
    let mut results = Vec::new();
    let n = info.swapchain_count as usize;
    if n > queue::MAX_OPS || info.wait_semaphore_count as usize > queue::MAX_OPS {
        return Err(OOM);
    }
    if !info.p_results.is_null() && !info.p_results.is_aligned() {
        return Err(INVALID);
    }
    unsafe {
        chain(info.p_next, |kind, p| {
            if kind != vk::StructureType::DEVICE_GROUP_PRESENT_INFO_KHR {
                return Err(UNSUPPORTED);
            }
            let g = &*p.cast::<vk::DeviceGroupPresentInfoKHR>();
            if g.swapchain_count != info.swapchain_count
                || g.mode != vk::DeviceGroupPresentModeFlagsKHR::LOCAL
                || items(g.p_device_masks, g.swapchain_count)?
                    .iter()
                    .any(|&mask| mask != 1)
            {
                return Err(INVALID);
            }
            Ok(())
        })?
    }
    pending.try_reserve_exact(n).map_err(|_| OOM)?;
    results.try_reserve_exact(n).map_err(|_| OOM)?;
    submit
        .binary_waits
        .try_reserve_exact(info.wait_semaphore_count as usize)
        .map_err(|_| OOM)?;
    // SAFETY: all input arrays are fully copied during vkQueuePresentKHR.
    unsafe {
        for &h in items(info.p_wait_semaphores, info.wait_semaphore_count)? {
            submit.binary_waits.push(binary(queue, h)?)
        }
        let swaps = items(info.p_swapchains, info.swapchain_count)?;
        let indices = items(info.p_image_indices, info.swapchain_count)?;
        for (s, &index) in swaps.iter().zip(indices) {
            let chain = s.get()?;
            if !ptr::eq(&chain.device.get()?.queue, queue) {
                return Err(INVALID);
            }
            pending.push(Request {
                shared: chain.shared.clone(),
                index: index as usize,
            });
        }
    }
    let mut tail = queue.tail.lock().unwrap();
    for (i, p) in pending.iter().enumerate() {
        match p.reserve() {
            Ok(code) => results.push(code),
            Err(e) => {
                for previous in &pending[..i] {
                    previous.finish(None)
                }
                return Err(e);
            }
        }
    }
    let pending = Arc::new(pending);
    let work = pending.clone();
    let result = queue.backend.sync().submit(submit, move || {
        let start = Instant::now();
        Ok(Box::new(move || {
            // Entries in the same present call share semaphore waits but
            // can make independent progress on separate display servers.
            let mut done = true;
            for p in work.iter() {
                done &= p.poll(start.elapsed())?;
            }
            Ok(done)
        }))
    });
    for p in pending.iter() {
        p.finish(result.as_ref().ok())
    }
    let ticket = result.map_err(error)?;
    *tail = Some(ticket.clone());
    drop(tail);
    if pending.iter().any(|p| p.shared.surface.synchronous) {
        // On Wayland attach/damage/commit must be issued within this
        // vkQueuePresentKHR call. Do not wait for the later display release.
        let failed = match ticket.wait(Duration::from_secs(5)) {
            Ok(()) => None,
            Err(Error::Timeout) => Some(STALE),
            Err(_) => Some(LOST),
        };
        for (p, code) in pending.iter().zip(&mut results) {
            *code = p.complete_in_call(failed);
        }
    }
    let mut overall = vk::Result::SUCCESS;
    for (i, code) in results.into_iter().enumerate() {
        if !info.p_results.is_null() {
            unsafe { info.p_results.add(i).write(code) }
        }
        if code != vk::Result::SUCCESS && (overall == vk::Result::SUCCESS || code == wsi::LOST) {
            overall = code
        }
    }
    if overall == vk::Result::SUCCESS {
        Ok(())
    } else {
        Err(overall)
    }
}
unsafe extern "system" fn present(
    handle: vk::Queue,
    info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    status(|| unsafe { enqueue(Queue::get(handle)?, &items(info, 1)?[0]) })
}
unsafe extern "system" fn group(
    device: vk::Device,
    out: *mut vk::DeviceGroupPresentCapabilitiesKHR<'_>,
) -> vk::Result {
    status(|| unsafe {
        if !device.get()?.queue.swapchain {
            return Err(UNSUPPORTED);
        }
        let v = out.as_mut().ok_or(INVALID)?;
        v.present_mask.fill(0);
        v.present_mask[0] = 1;
        v.modes = vk::DeviceGroupPresentModeFlagsKHR::LOCAL;
        Ok(())
    })
}
unsafe extern "system" fn group_modes(
    d: vk::Device,
    s: vk::SurfaceKHR,
    out: *mut vk::DeviceGroupPresentModeFlagsKHR,
) -> vk::Result {
    status(|| unsafe {
        let q = &d.get()?.queue;
        if !q.swapchain || out.is_null() {
            return Err(INVALID);
        }
        let render = q.backend.render.as_ref().ok_or(LOST)?;
        get_surface(s, render)?.caps(render)?;
        out.write(vk::DeviceGroupPresentModeFlagsKHR::LOCAL);
        Ok(())
    })
}
pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkAcquireNextImageKHR" => entry!(next, vk::PFN_vkAcquireNextImageKHR),
        b"vkAcquireNextImage2KHR" => entry!(next2, vk::PFN_vkAcquireNextImage2KHR),
        b"vkQueuePresentKHR" => entry!(present, vk::PFN_vkQueuePresentKHR),
        b"vkGetDeviceGroupPresentCapabilitiesKHR" => {
            entry!(group, vk::PFN_vkGetDeviceGroupPresentCapabilitiesKHR)
        }
        b"vkGetDeviceGroupSurfacePresentModesKHR" => {
            entry!(group_modes, vk::PFN_vkGetDeviceGroupSurfacePresentModesKHR)
        }
        _ => None,
    }
}
