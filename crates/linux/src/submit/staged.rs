//! A draw helper must pass its writeback check before its consumer can
//! enter the kernel. Reserve all three admissions up front and hand off
//! from the same retirement service without polling or waiting on it.
use super::*;

impl Device {
    pub(crate) fn reserve_draw(&self) -> io::Result<[Reservation; 3]> {
        let [a, b, c] = self.progress()?.take_many()?;
        Ok([
            Reservation::one(self, a)?,
            Reservation::one(self, b)?,
            Reservation::one(self, c)?,
        ])
    }
}

impl Reservation {
    pub(crate) fn defer(&self) -> Fence {
        self.fence.0.deferred.store(true, Ordering::Release);
        self.fence.clone()
    }
}

impl Fence {
    // A binary syncobj has no underlying dma_fence until the ioctl has
    // succeeded. Only status/wait are usable during this interval.
    pub(super) fn require_attached(&self) -> io::Result<()> {
        if self.0.deferred.load(Ordering::Acquire) {
            self.status().result()?;
            // The observer may have both submitted and retired this work
            // between the initial flag read and acquiring the status lock.
            if self.0.deferred.load(Ordering::Acquire) {
                return Err(invalid("missing deferred hardware fence"));
            }
        }
        Ok(())
    }
}

type Resume = Box<dyn FnOnce(&Fence) -> io::Result<Fence> + Send>;

/// On a rejected fragment ioctl the accepted vertex work still owns a
/// pin on the destination. Never expose that destination between slots.
pub(crate) fn resume_graphics(
    ready: &Fence,
    writer: Arc<RenderWrite>,
    samples: SampleReads,
    vertex: impl FnOnce(&Fence, ImageUse<'_>) -> io::Result<Fence>,
    fragment: impl FnOnce(&Fence, ImageUse<'_>) -> io::Result<Fence>,
) -> io::Result<Fence> {
    ready.status().result()?;
    let next = vertex(ready, ImageUse::Geometry(writer.clone()))?;
    let mut pin = Some(writer);
    fragment(
        &next,
        ImageUse::Fragment {
            samples,
            writer: Some(&mut pin),
        },
    )
}

pub(crate) struct Continuation {
    output: Fence,
    resume: Option<Resume>,
}

impl Continuation {
    pub(crate) fn new(
        output: &Fence,
        resume: impl FnOnce(&Fence) -> io::Result<Fence> + Send + 'static,
    ) -> Self {
        Self {
            output: output.clone(),
            resume: Some(Box::new(resume)),
        }
    }

    pub(super) fn advance(mut self, helper: &Fence) {
        let status = helper.status();
        let resume = self
            .resume
            .take()
            .expect("one callback per completed helper");
        if status != Status::Success || self.output.status() != Status::Active {
            drop(resume);
            self.output.finish(status);
            return;
        }
        match resume(helper) {
            Ok(f) if f.id() == self.output.id() && !f.0.deferred.load(Ordering::Acquire) => (),
            Ok(_) => self.output.finish(Status::Unknown),
            Err(e) => {
                let errno = e.raw_os_error().unwrap_or(libc::EIO);
                self.output.finish(Status::Failed(errno));
            }
        }
    }
}

impl Drop for Continuation {
    fn drop(&mut self) {
        // An observer panic or a rejected enqueue cannot leave a client
        // waiting forever on an unattached syncobj.
        if self.output.0.deferred.load(Ordering::Acquire) {
            self.output.finish(Status::Unknown);
        }
    }
}

impl Pending {
    pub(super) fn publish(&self, status: Status) {
        if let Some(trace) = &self.trace {
            trace.publish(status);
        }
        self.fence.finish(status);
    }

    pub(super) fn fail(&self, status: Status) {
        // A quarantined helper can retain storage indefinitely. Immediately
        // inform its client even if actual retirement is still unobservable.
        self.publish(status);
        if let Some(draw) = &self.leases.draw {
            draw.output.finish(status);
        }
    }
}
