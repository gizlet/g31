//! Logical continuations share the per-file completion service. A logical
//! queue and a separate hardware queue each hold at most MAX_PENDING.
use super::*;

// Single-sample Keep and Z/S restore each use a full VS+FS snapshot
// pair before the final VS+FS. Layered snapshots take one job per plane set.
pub(crate) const SINGLE: usize = 6;
// Indirect groups use one linear Keep copy plus helper, VS and FS.
const INDIRECT: usize = 4;
// Eight colors, packed Z/S, indirect GS patchers and both graphics slots.
pub(super) const MAX_SLICE: usize =
    g31_bifrost::MAX_COLORS + 1 + crate::triangle::mrt::MAX_GS_PATCHES + 2;
const _: () = assert!(MAX_SLICE <= MAX_PENDING);

#[must_use]
pub struct StreamPermit {
    budget: usize,
    owner: std::sync::Weak<Render>,
    permit: Permit,
    service: Arc<Progress>,
}

type Step = Box<dyn FnMut(Option<&Fence>) -> io::Result<Option<Fence>> + Send>;

pub(super) struct Stream {
    permit: Option<Permit>,
    budget: usize,
    service: std::sync::Weak<Progress>,
    owner: std::sync::Weak<Render>,
    started: Instant,
    timeout: Duration,
    previous: Option<Fence>,
    step: Option<Step>,
    notify: Option<Box<dyn FnOnce(bool) + Send>>,
}

impl Stream {
    // A stream's deadline may precede the service's next idle poll.
    // Round up rather than spinning during the last fractional millisecond.
    pub(super) fn poll_ms(&self, limit: i32) -> i32 {
        let left = self.timeout.saturating_sub(self.started.elapsed());
        left.as_nanos().div_ceil(1_000_000).min(limit as u128) as i32
    }

    pub(super) fn advance(&mut self) -> bool {
        if self.notify.is_none() {
            return true;
        }
        let result = self.resume();
        if matches!(result, Ok(false)) {
            return false;
        }
        self.finish(result.is_ok());
        true
    }
    fn resume(&mut self) -> io::Result<bool> {
        let owner = self
            .owner
            .upgrade()
            .ok_or_else(|| invalid("released render device"))?;
        if owner.lost.load(Ordering::Acquire) {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        if self.started.elapsed() >= self.timeout {
            return Err(io::ErrorKind::TimedOut.into());
        }
        if let Some(prior) = &self.previous {
            let status = prior.status();
            if status == Status::Active {
                return Ok(false);
            }
            status.result()?;
            if self.step.is_none() {
                // An observer never launches work or consumes hardware
                // credits. Status includes all predecessors and audits.
                if owner.lost.load(Ordering::Acquire) {
                    return Err(io::Error::from_raw_os_error(libc::ENODEV));
                }
                return Ok(true);
            }
        }
        let service = self
            .service
            .upgrade()
            .ok_or_else(|| invalid("released completion service"))?;
        let Some(_slots) = service.slice(self.budget)? else {
            return Ok(false);
        };
        let step = self
            .step
            .as_mut()
            .ok_or_else(|| invalid("finished graphics stream"))?;
        self.previous = step(self.previous.as_ref())?;
        if owner.lost.load(Ordering::Acquire)
            || self
                .previous
                .as_ref()
                .is_some_and(|f| !Arc::ptr_eq(&f.0.render, &owner))
        {
            return Err(invalid("lost or foreign graphics stream"));
        }
        Ok(self.previous.is_none())
    }
    fn finish(&mut self, ok: bool) {
        // Release all submitted resources and group leases before
        // publishing completion. Physical Pending records retain their
        // own BO pins and image leases through actual retirement.
        self.previous.take();
        self.step.take();
        self.permit.take();
        if let Some(done) = self.notify.take() {
            done(ok);
        }
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        // A rejected enqueue or a disconnected observer cannot strand
        // a waiter or expose a submitted prefix as a completed pass.
        self.finish(false);
    }
}

impl Device {
    /// Reserve one logical command stream before removing a retryable
    /// packet. Dropping the permit releases unused capacity immediately.
    pub fn reserve_stream(&self) -> io::Result<StreamPermit> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        let service = self.progress()?;
        Ok(StreamPermit {
            owner: Arc::downgrade(&self.0),
            permit: Permit::take(&service.logical)?,
            budget: MAX_SLICE,
            service,
        })
    }
}

impl StreamPermit {
    /// Use for a single color target with optional packed Z/S.
    pub fn single_target(mut self) -> Self {
        self.budget = SINGLE;
        self
    }
    pub(crate) fn indirect_group(mut self) -> Self {
        self.budget = INDIRECT;
        self
    }
    /// Start with step(None), then resume only after the returned fence
    /// succeeds. Return Ok(None) on completion or Err to cancel. The
    /// deadline covers the entire pass. Neither callback may wait for a
    /// GPU or application signal, retain caller borrows or reenter GL.
    /// Capture all required BOs and the device in the owned step.
    pub fn start(
        self,
        timeout: Duration,
        step: impl FnMut(Option<&Fence>) -> io::Result<Option<Fence>> + Send + 'static,
        done: impl FnOnce(bool) + Send + 'static,
    ) -> io::Result<()> {
        self.enqueue(timeout, None, Some(Box::new(step)), done)
    }

    /// Notify retirement of an already submitted fence on this render file.
    /// A logical permit bounds registration even when no hardware credits
    /// are available. The caller must reserve before submitting the pass.
    ///
    /// Exactly one notification, including false on registration failure,
    /// timeout, unknown completion or device loss. The callback may run
    /// before this method returns. It must not block or reenter GL. Failure
    /// does not cancel hardware work and never permits replay.
    pub fn observe(
        self,
        fence: Fence,
        timeout: Duration,
        done: impl FnOnce(bool) + Send + 'static,
    ) -> io::Result<()> {
        self.enqueue(timeout, Some(fence), None, done)
    }

    fn enqueue(
        self,
        timeout: Duration,
        previous: Option<Fence>,
        step: Option<Step>,
        done: impl FnOnce(bool) + Send + 'static,
    ) -> io::Result<()> {
        let stream = Box::new(Stream {
            permit: Some(self.permit),
            budget: self.budget,
            service: Arc::downgrade(&self.service),
            owner: self.owner,
            started: Instant::now(),
            timeout,
            previous,
            step,
            notify: Some(Box::new(done)),
        });
        if let Some(fence) = &stream.previous {
            if !stream.owner.ptr_eq(&Arc::downgrade(&fence.0.render)) {
                return Err(invalid("foreign observed fence"));
            }
            fence.require_attached()?;
            if fence.0.render.lost.load(Ordering::Acquire) {
                return Err(io::Error::from_raw_os_error(libc::ENODEV));
            }
        }
        self.service.send(Accepted {
            job: None,
            stream: Some(stream),
            quarantine: self.service.quarantine.clone(),
        })
    }
}
