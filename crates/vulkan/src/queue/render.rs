//! Core ABI ownership of GPU work. Each job retires before its successor
//! is submitted, including dependencies across transfers and dispatches.
//! Only the general graphics path keeps passes in flight. The core orders
//! them, also across submissions, and everything else waits for them first.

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

use crate::device::{general, graphics::vk_fast, transfer};

pub(super) enum Work {
    Graphics(Box<crate::device::graphics::Invocation>),
    VkPass(Box<vk_fast::ResolvedPass>),
    VkBlit(vk_fast::ResolvedBlit),
    VkCopy(vk_fast::ResolvedCopy),
    VkClear(vk_fast::ResolvedClear),
    VkDispatch(general::Resolved),
    /// A compressed image that has rows from now on.
    VkRows(Arc<crate::device::image::Binding>),
    Gather(crate::device::graphics::Gather),
    Clear(Clear),
    Compute(crate::device::Invocation),
    Address(crate::device::address::Invocation),
    Transfer(transfer::Invocation),
    Event(crate::device::event::Invocation),
    Query(crate::device::query::Invocation),
    Samples(crate::device::query::samples::Step),
}

impl Work {
    fn is_vk_fast(&self) -> bool {
        matches!(
            self,
            Self::VkPass(_)
                | Self::VkBlit(_)
                | Self::VkCopy(_)
                | Self::VkClear(_)
                | Self::VkDispatch(_)
                | Self::VkRows(_)
        )
    }

    /// Whether these take the CPU so little time that waking the encoding
    /// thread is not worth it. It must not wait for a dispatch either, nor for
    /// transfers, which only a session hands to the GPU without a wait.
    pub(super) fn light(work: &[Self], session: bool) -> bool {
        const DRAWS: usize = 32;
        let dispatched = work.iter().any(|job| matches!(job, Self::VkDispatch(_)));
        work.len() <= DRAWS
            && work
                .iter()
                .try_fold(0, |sum, job| match job {
                    Self::VkPass(pass) if dispatched && pass.is_indirect() => None,
                    Self::VkPass(pass) => Some(sum + pass.draw_count()),
                    Self::VkDispatch(dispatch) if !dispatch.is_indirect() => Some(sum + 1),
                    Self::Transfer(copy) if session && copy.has_words() => Some(sum + 1),
                    Self::VkBlit(_) | Self::VkCopy(_) | Self::VkClear(_) | Self::VkRows(_) => {
                        Some(sum)
                    }
                    Self::Samples(step) if !step.waits() => Some(sum),
                    _ => None,
                })
                .is_some_and(|draws| draws <= DRAWS)
    }

    pub(super) fn belongs_to(&self, render: &Arc<Render>) -> bool {
        match self {
            Self::Gather(job) => job.belongs_to(render),
            Self::Graphics(target) => target.belongs_to(render),
            Self::VkPass(pass) => pass.belongs_to(render),
            Self::VkBlit(blit) => blit.belongs_to(render),
            Self::VkCopy(copy) => copy.belongs_to(render),
            Self::VkClear(clear) => clear.belongs_to(render),
            Self::VkDispatch(dispatch) => dispatch.belongs_to(render),
            Self::VkRows(image) => {
                let of = image.backing.memory.render.as_ref();
                of.is_some_and(|of| Arc::ptr_eq(of, render))
            }
            Self::Clear(clear) => Arc::ptr_eq(render, &clear.image.render),
            Self::Compute(invocation) => invocation.belongs_to(render),
            Self::Address(invocation) => invocation.belongs_to(render),
            Self::Transfer(transfer) => transfer.belongs_to(render),
            Self::Query(q) => q.belongs_to(render),
            Self::Samples(step) => step.belongs_to(render),
            Self::Event(_) => true, // single logical queue, validated at record time
        }
    }
}

/// The passes that the session may have in flight.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flight {
    None,
    /// Only those of earlier submissions.
    Earlier,
    Own,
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
        flight: &mut Flight,
    ) -> Result<Option<Self>> {
        match &work {
            Work::VkPass(pass) => {
                let s = vk_session.ok_or(Error::DeviceLost)?;
                // Both operations have already passed normal queue admission.
                // Do not search past a barrier or consume a declined resolve.
                let next = match rest.as_slice().first() {
                    Some(Work::VkBlit(blit)) => Some(blit),
                    _ => None,
                };
                if pass.execute(s, submit_id, next)? {
                    rest.next();
                }
                *flight = Flight::Own;
                return Ok(None);
            }
            Work::VkBlit(blit) => {
                let s = vk_session.ok_or(Error::DeviceLost)?;
                blit.execute(s)?;
                *flight = Flight::Own;
                return Ok(None);
            }
            Work::VkCopy(copy) => {
                let s = vk_session.ok_or(Error::DeviceLost)?;
                copy.execute(s)?;
                *flight = Flight::Own;
                return Ok(None);
            }
            Work::VkRows(image) => {
                vk_session.ok_or(Error::DeviceLost)?.to_rows(image)?;
                *flight = Flight::Own;
                return Ok(None);
            }
            Work::VkClear(clear) => {
                let s = vk_session.ok_or(Error::DeviceLost)?;
                // A pass behind it that loads the image can start with the
                // clear. Clears of other images may lie between them.
                let other = |job: &Work| match job {
                    Work::VkClear(next) => !next.overlaps(clear),
                    _ => false,
                };
                let next = rest.as_mut_slice().iter_mut().find(|job| !other(job));
                if let Some(Work::VkPass(pass)) = next
                    && pass.start_with(clear)
                {
                    return Ok(None);
                }
                clear.execute(s)?;
                *flight = Flight::Own;
                return Ok(None);
            }
            Work::VkDispatch(first) => {
                let s = vk_session.ok_or(Error::DeviceLost)?;
                let next = rest.as_slice().iter().map_while(|job| match job {
                    Work::VkDispatch(dispatch) => Some(dispatch),
                    _ => None,
                });
                let all: Vec<_> = std::iter::once(first).chain(next).collect();
                let more = all.len() - 1;
                general::Resolved::execute(&all, s)?;
                rest.by_ref().take(more).for_each(drop);
                *flight = Flight::Own;
                return Ok(None);
            }
            Work::Transfer(first) if let Some(s) = vk_session => {
                let next = rest.as_slice().iter().map_while(|job| match job {
                    Work::Transfer(transfer) => Some(transfer),
                    _ => None,
                });
                let all: Vec<_> = std::iter::once(first).chain(next).collect();
                let more = all.len() - 1;
                transfer::Invocation::execute(&all, s)?;
                rest.by_ref().take(more).for_each(drop);
                *flight = Flight::Own;
                return Ok(None);
            }
            // The passes before it do not have to be done.
            Work::Samples(step) if !step.waits() => {
                step.run()?;
                return Ok(None);
            }
            _ => {
                if *flight != Flight::None {
                    if let Some(s) = vk_session {
                        s.wait()?;
                    }
                    *flight = Flight::None;
                }
            }
        }
        let (api, fence) = match &mut work {
            Work::VkPass(_)
            | Work::VkBlit(_)
            | Work::VkCopy(_)
            | Work::VkClear(_)
            | Work::VkDispatch(_)
            | Work::VkRows(_) => {
                unreachable!()
            }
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
            Work::Samples(step) => {
                step.run()?;
                return Ok(None);
            }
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
            Work::Transfer(transfer) => transfer.start()?,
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
                    image.written();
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

/// The end of the passes that a submission leaves to the GPU.
pub(super) type Handover = Arc<Mutex<Option<vk_fast::Mark>>>;

/// Carry out a submission up to the point where only the GPU is left to do
/// something for it.
pub(super) fn encode(
    work: Vec<Work>,
    cancel: g31_execution::Cancellation,
    submit_id: u64,
    vk_session: Option<Arc<vk_fast::Session>>,
    handover: Handover,
) -> Result<Poll> {
    let mut rest = work.into_iter();
    let mut flight = match &vk_session {
        Some(_) => Flight::Earlier,
        None => Flight::None,
    };
    cancel.check()?;
    let session = vk_session.clone();
    let mut active: Option<Active> = None;
    let mut proceed = move || {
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
                if flight == Flight::Own
                    && let Some(s) = &vk_session
                {
                    *handover.lock().unwrap() = s.mark()?;
                    flight = Flight::None;
                }
                return Ok(true);
            };
            let is_vk = next.is_vk_fast();
            let is_vk_xfer =
                vk_session.is_some() && matches!(next, Work::Transfer(_) | Work::Samples(_));
            cancel.check()?;
            active = Active::begin(next, &mut rest, submit_id, vk_session.as_ref(), &mut flight)?;
            if is_vk_xfer {
                vk_sync += 1;
            } else if !is_vk {
                non_vk += 1;
            }
        }
        Ok(false)
    };
    Ok(Box::new(move || {
        // Small passes of one submission go to the kernel together.
        let collected = session.as_ref().map(|s| s.collect()).transpose()?;
        let done = proceed()?;
        if let Some(passes) = collected {
            passes.submit()?;
        }
        Ok(done)
    }))
}

/// Follow a submission to its end.
pub(super) fn finish(handover: &Handover, waker: g31_execution::Waker) -> Poll {
    let mut mark = handover.lock().unwrap().take();
    Box::new(move || {
        if let Some(end) = &mark {
            if !end.reached(&waker)? {
                return Ok(false);
            }
            mark = None;
        }
        Ok(true)
    })
}
