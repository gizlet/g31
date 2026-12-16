//! Resume a whole indirect pass from its previous JS0 on the existing
//! retirement service. No slice needs an application poll to advance.
use super::*;

impl PreparedIndirectGroup {
    /// Reserve capacity before the GL packet becomes irreversible.
    /// An unissued group still releases its inputs and target on drop.
    pub fn reserve_progress(mut self) -> io::Result<Self> {
        if self.progress.is_none() {
            self.progress = Some(self.admission.device.reserve_stream()?);
        }
        Ok(self)
    }

    /// Enqueue all slices under a single target writer and deadline.
    /// The callback may release captured pins but must never wait or reenter GL.
    pub fn start(
        self,
        timeout: Duration,
        done: impl FnOnce(bool) + Send + 'static,
    ) -> io::Result<()> {
        self.start_with(
            timeout,
            |a, slice, load, waits| a.issue(slice, load, waits, &a.writer),
            done,
        )
    }

    pub(super) fn start_with(
        mut self,
        timeout: Duration,
        mut submit: impl FnMut(
            &Admission,
            IndirectBatch<'_>,
            Option<[u8; 4]>,
            &[&Fence],
        ) -> io::Result<Fence>
        + Send
        + 'static,
        done: impl FnOnce(bool) + Send + 'static,
    ) -> io::Result<()> {
        let permit = match self.progress.take() {
            Some(permit) => permit,
            None => match self.admission.device.reserve_stream() {
                Ok(permit) => permit,
                Err(e) => {
                    drop(self);
                    done(false);
                    return Err(e);
                }
            },
        };
        let mut next = 0;
        permit.indirect_group().start(
            timeout,
            move |previous| {
                let a = &self.admission;
                let Some(slice) = slices(self.draw(), a.mode).nth(next) else {
                    a.writer.publish_group()?;
                    return Ok(None);
                };
                let fence = match previous {
                    Some(f) => submit(a, slice, None, &[f])?,
                    None => {
                        let inputs: Vec<_> = a.inputs.iter().collect();
                        submit(a, slice, a.clear, &inputs)?
                    }
                };
                next += 1;
                Ok(Some(fence))
            },
            done,
        )
    }
}
