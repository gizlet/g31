//! Core ABI ownership of GPU work. Each job retires before its successor
//! is submitted, including dependencies across transfers and dispatches.

use super::Result;
use g31_abi::{Api, Handle};
use g31_execution::{Access, Error, Mode, Poll, Stage};
use std::{
    os::fd::{AsRawFd, BorrowedFd},
    sync::{Arc, Mutex},
};

pub(crate) struct Render {
    pub(crate) api: &'static Api,
    pub(crate) device: Handle,
}

// SAFETY: the core synchronizes device operations and Arc keeps the opaque
// object alive while submitting from a different thread.
unsafe impl Send for Render {}
unsafe impl Sync for Render {}

impl Render {
    pub(crate) fn open(node: BorrowedFd<'_>) -> Result<Arc<Self>> {
        let api = g31_abi::core(
            g31_abi::LINEAR
                | g31_abi::ASYNC_CLEAR
                | g31_abi::BUFFER_TRANSFER
                | g31_abi::ROBUST_FEATURES,
        )
        .ok_or(Error::DeviceLost)?;
        // SAFETY: the core duplicates a validated render fd.
        let device = unsafe { (api.open)(node.as_raw_fd()) };
        if device.is_null() {
            return Err(Error::DeviceLost);
        }
        if unsafe { api.compute_robust() }.is_none() {
            unsafe { (api.close)(device) };
            return Err(Error::DeviceLost);
        }
        Ok(Arc::new(Self { api, device }))
    }

    pub(crate) fn compute(&self) -> &'static g31_abi::Compute {
        // SAFETY: the matching, process-lifetime API was checked at open.
        unsafe { &*(self.api.compute)() }
    }
}

impl Drop for Render {
    fn drop(&mut self) {
        // SAFETY: last reference, paired with open.
        unsafe { (self.api.close)(self.device) };
    }
}

pub struct Image {
    render: Arc<Render>,
    pub(super) domain: Arc<Mutex<()>>,
    bo: Handle,
    width: u32,
    height: u32,
    stride: u32,
    bytes: u32,
}

// SAFETY: the core synchronizes CPU access and keeps its own references for
// submitted work. Each immutable recording owns a strong reference.
unsafe impl Send for Image {}
unsafe impl Sync for Image {}

impl Image {
    pub(super) fn new(
        render: Arc<Render>,
        domain: Arc<Mutex<()>>,
        width: u32,
        height: u32,
    ) -> Result<Arc<Self>> {
        if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
            return Err(Error::InvalidRange);
        }
        let stride = width
            .checked_mul(4)
            .and_then(|n| n.checked_next_multiple_of(64))
            .ok_or(Error::InvalidRange)?;
        let bytes = height
            .checked_mul(stride)
            .filter(|n| *n != 0)
            .ok_or(Error::InvalidRange)?;
        // SAFETY: the borrowed device stays live during allocation.
        let bo = unsafe { (render.api.create)(render.device, bytes) };
        if bo.is_null() {
            return Err(Error::OutOfMemory);
        }
        Ok(Arc::new(Self {
            render,
            domain,
            bo,
            width,
            height,
            stride,
            bytes,
        }))
    }

    pub(super) fn access(&self) -> Access {
        // SAFETY: the BO belongs to this render file and is live.
        let id = unsafe { (self.render.api.handle)(self.bo) } as u64;
        Access {
            allocation: id,
            reservation: id,
            bytes: 0..self.bytes.into(),
            image: None,
            stage: Stage::Transfer,
            mode: Mode::Write,
            owner: Some(0),
        }
    }

    /// Query the complete row including its padding after the submit ticket
    /// has succeeded. The caller is responsible for external synchronization.
    pub fn read_row(&self, y: u32, data: &mut [u8]) -> Result<()> {
        if y >= self.height || data.len() != self.stride as usize {
            return Err(Error::InvalidRange);
        }
        let offset = u64::from(y) * u64::from(self.stride);
        // SAFETY: the row is in bounds and the output borrow is exclusive.
        let status = unsafe {
            (self.render.api.transfer)(self.bo, offset, data.as_mut_ptr(), data.len(), false)
        };
        if status == 0 {
            Ok(())
        } else {
            Err(Error::DeviceLost)
        }
    }

    pub fn stride(&self) -> u32 {
        self.stride
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: sole remaining BO owner; its device is still alive.
        unsafe { (self.render.api.destroy)(self.bo) };
    }
}

#[derive(Clone)]
pub(super) struct Clear {
    pub image: Arc<Image>,
    pub rgba: u32,
}

use crate::device::graphics::vk_fast;

pub(super) enum Work {
    Graphics(crate::device::graphics::Invocation),
    VkPass(vk_fast::ResolvedPass),
    VkBlit(vk_fast::ResolvedBlit),
    VkCopy(vk_fast::ResolvedCopy),
    Gather(crate::device::graphics::Gather),
    Clear(Clear),
    Compute(crate::device::Invocation),
    Address(crate::device::address::Invocation),
    Transfer(crate::device::transfer::Invocation),
    Event(crate::device::event::Invocation),
    Query(crate::device::query::Invocation),
}

impl Work {
    pub(super) fn is_vk_fast(&self) -> bool {
        matches!(self, Self::VkPass(_) | Self::VkBlit(_) | Self::VkCopy(_))
    }

    pub(super) fn belongs_to(&self, render: &Arc<Render>) -> bool {
        match self {
            Self::Gather(job) => job.belongs_to(render),
            Self::Graphics(target) => target.belongs_to(render),
            Self::VkPass(pass) => pass.belongs_to(render),
            Self::VkBlit(blit) => blit.belongs_to(render),
            Self::VkCopy(copy) => copy.belongs_to(render),
            Self::Clear(clear) => Arc::ptr_eq(render, &clear.image.render),
            Self::Compute(invocation) => invocation.belongs_to(render),
            Self::Address(invocation) => invocation.belongs_to(render),
            Self::Transfer(transfer) => transfer.belongs_to(render),
            Self::Query(q) => q.belongs_to(render),
            Self::Event(_) => true, // single logical queue, validated at record time
        }
    }
}

struct Active {
    api: &'static Api,
    work: Work,
    fence: Handle,
}

// SAFETY: the progress thread owns the fence exclusively. All access goes
// through the core, which uses a mutex for the observable fence status.
unsafe impl Send for Active {}

impl Active {
    fn begin(
        mut work: Work,
        rest: &mut std::vec::IntoIter<Work>,
        submit_id: u64,
        vk_session: Option<&Arc<vk_fast::Session>>,
        vk_dirty: &mut bool,
    ) -> Result<Option<Self>> {
        match &work {
            Work::VkPass(pass) => {
                let s = vk_session.ok_or(Error::DeviceLost)?;
                // Both operations have already passed normal queue admission.
                // Do not search past a barrier or consume a declined resolve.
                let next = match rest.as_slice().first() {
                    Some(Work::Graphics(resolve)) => Some(resolve),
                    _ => None,
                };
                if pass.execute(s, submit_id, next)? {
                    rest.next();
                }
                *vk_dirty = true;
                return Ok(None);
            }
            Work::VkBlit(blit) => {
                let s = vk_session.ok_or(Error::DeviceLost)?;
                blit.execute(s)?;
                *vk_dirty = true;
                return Ok(None);
            }
            Work::VkCopy(copy) => {
                let s = vk_session.ok_or(Error::DeviceLost)?;
                copy.execute(s)?;
                *vk_dirty = false;
                return Ok(None);
            }
            _ => {
                if *vk_dirty {
                    if let Some(s) = vk_session {
                        s.wait()?;
                    }
                    *vk_dirty = false;
                }
            }
        }
        let (api, fence) = match &mut work {
            Work::VkPass(_) | Work::VkBlit(_) | Work::VkCopy(_) => unreachable!(),
            Work::Gather(job) => job.start()?,
            Work::Graphics(target) => target.start()?,
            Work::Address(dispatch) => match dispatch.start().map_err(|_| Error::DeviceLost)? {
                Some(job) => job,
                None => return Ok(None),
            },
            Work::Query(q) => match q.start()? {
                Some(job) => job,
                None => return Ok(None),
            },
            Work::Event(event) => {
                // The preceding job has already retired successfully. A
                // host signal was checked on admission, so never block here.
                event.complete()?;
                return Ok(None);
            }
            // Indirect counts are unknown until this accepted work runs.
            // Invalid device-side parameters stop the execution queue, so
            // pending fences and all later submissions must see device loss.
            Work::Compute(dispatch) => match dispatch.start().map_err(|_| Error::DeviceLost)? {
                Some(job) => job,
                None => return Ok(None),
            },
            Work::Transfer(transfer) => {
                if vk_session.is_some() {
                    transfer.execute_cpu()?;
                    return Ok(None);
                }
                transfer.start()?
            }
            Work::Clear(clear) => {
                let image = &clear.image;
                let device = &image.render;
                // SAFETY: image owns both opaque objects through submission.
                let fence = unsafe {
                    (device.api.clear_async)(
                        device.device,
                        image.bo,
                        image.width,
                        image.height,
                        image.stride,
                        clear.rgba,
                    )
                };
                (device.api, fence)
            }
        };
        if fence.is_null() {
            return Err(Error::DeviceLost);
        }
        Ok(Some(Self { api, fence, work }))
    }

    fn complete(&mut self, cancel: &g31_execution::Cancellation) -> Result<bool> {
        // SAFETY: the active job owns this live core fence.
        match unsafe { (self.api.fence_status)(self.fence) } {
            0 => Ok(false),
            1 => {
                if let Work::Compute(invocation) = &self.work
                    && let Some(image) = &invocation.storage_image
                {
                    // Publish a new generation only after the writer's fence.
                    // A following sampled use must drop its old texture view.
                    image
                        .generation
                        .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                }
                if let Work::Transfer(transfer) = &self.work {
                    transfer.bump_image_generation();
                }
                if let Work::Query(q) = &mut self.work {
                    cancel.check()?;
                    q.complete(cancel)?;
                }
                Ok(true)
            }
            code @ -4095..=-1 => Err(Error::FenceFailed(code)),
            _ => Err(Error::FenceUnknown),
        }
    }
}

impl Drop for Active {
    fn drop(&mut self) {
        // SAFETY: the backend owns the independent retirement reference.
        unsafe { (self.api.fence_destroy)(self.fence) }
    }
}

pub(super) fn execute_vk_inline(
    work: Vec<Work>,
    cancel: &g31_execution::Cancellation,
    submit_id: u64,
    vk_session: &Arc<vk_fast::Session>,
) -> Result<()> {
    let mut vk_dirty = false;
    for item in work {
        cancel.check()?;
        match item {
            Work::VkPass(pass) => {
                pass.execute(vk_session, submit_id, None)?;
                vk_dirty = true;
            }
            Work::VkBlit(blit) => {
                blit.execute(vk_session)?;
                vk_dirty = true;
            }
            Work::VkCopy(copy) => {
                copy.execute(vk_session)?;
                vk_dirty = false;
            }
            _ => unreachable!(),
        }
    }
    if vk_dirty {
        vk_session.wait()?;
    }
    Ok(())
}

pub(super) fn execute(
    work: Vec<Work>,
    cancel: g31_execution::Cancellation,
    mut layouts: Option<super::layouts::Commit>,
    submit_id: u64,
    vk_session: Option<Arc<vk_fast::Session>>,
) -> Result<Poll> {
    let mut rest = work.into_iter();
    let mut vk_dirty = false;
    cancel.check()?;
    let mut active = match rest.next() {
        Some(first) => Active::begin(
            first,
            &mut rest,
            submit_id,
            vk_session.as_ref(),
            &mut vk_dirty,
        )?,
        None if layouts.is_some() => None,
        None => return Err(Error::InvalidRange),
    };
    Ok(Box::new(move || {
        // A running fence gets one poll. Synchronous resets and already
        // retired work can progress without a 1 ms sleep per command.
        // Bound non-Vk steps so legacy synchronous work still yields regularly;
        // pipelined `Vk*` passes execute through `VkSession` backpressure.
        let mut non_vk = 0usize;
        let mut vk_sync = 0usize;
        while non_vk < 64 && vk_sync < 2048 {
            cancel.check()?;
            if let Some(job) = &mut active
                && !job.complete(&cancel)?
            {
                return Ok(false);
            }
            drop(active.take());
            let Some(next) = rest.next() else {
                if vk_dirty {
                    if let Some(s) = vk_session.as_ref() {
                        s.wait()?;
                    }
                    vk_dirty = false;
                }
                let done = match &mut layouts {
                    Some(commit) => commit.try_finish()?,
                    None => true,
                };
                if done {
                    layouts = None;
                }
                return Ok(done);
            };
            let is_vk = next.is_vk_fast();
            let is_vk_xfer = vk_session.is_some() && matches!(next, Work::Transfer(_));
            cancel.check()?;
            active = Active::begin(
                next,
                &mut rest,
                submit_id,
                vk_session.as_ref(),
                &mut vk_dirty,
            )?;
            if is_vk_xfer {
                vk_sync += 1;
            } else if !is_vk {
                non_vk += 1;
            }
        }
        Ok(false)
    }))
}
