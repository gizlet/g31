//! Query work is serialized with ordinary JS0 and JS1 fences. A write
//! owns the private readback until the caller has consumed its result.
use super::*;
use g31_abi::{Api, ComputeTimestamp, Handle};

struct Marker {
    ops: &'static ComputeTimestamp,
    token: Handle,
}
// SAFETY: Marker is exclusively owned by the queue's progress task.
unsafe impl Send for Marker {}
impl Drop for Marker {
    fn drop(&mut self) {
        unsafe { (self.ops.destroy_timestamp)(self.token) };
    }
}
pub(crate) struct Invocation {
    reservation: state::Reservation,
    job: Job,
}
enum Job {
    Reset,
    Write {
        render: Arc<queue::Render>,
        bits: u32,
        marker: Option<Marker>,
    },
    Copy(Destination<Arc<memory::Allocation>>),
}
impl Recorded {
    pub(crate) fn resolve(&self) -> Execution<Invocation> {
        let pool = self.pool.upgrade().ok_or(Error::StaleObject)?;
        let Kind::Timestamps { storage, clock } = &pool.kind else {
            return Err(Error::InvalidSync);
        };
        let job = match self.action {
            Action::Reset => Job::Reset,
            Action::Write => {
                let (render, bits) = clock.clone().ok_or(Error::InvalidSync)?;
                Job::Write {
                    render,
                    bits,
                    marker: None,
                }
            }
            Action::Copy => {
                let dest = self.destination.as_ref().ok_or(Error::InvalidRange)?;
                let live = dest
                    .memory
                    .upgrade()
                    .filter(|b| b.memory.live())
                    .ok_or(Error::StaleObject)?;
                Job::Copy(Destination {
                    memory: live.memory.clone(),
                    offset: dest.offset,
                    layout: dest.layout,
                    row: dest.row,
                })
            }
        };
        // Pin the payload, never the generation referenced by the
        // recorded handles. A pending submission cannot revive a replay.
        Ok(Invocation {
            reservation: storage.reserve(self.range.clone(), self.action)?,
            job,
        })
    }
}

impl Invocation {
    pub(crate) fn belongs_to(&self, render: &Arc<queue::Render>) -> bool {
        match &self.job {
            Job::Reset => true,
            Job::Write { render: r, .. } => Arc::ptr_eq(render, r),
            Job::Copy(d) => d
                .memory
                .render
                .as_ref()
                .is_some_and(|r| Arc::ptr_eq(render, r)),
        }
    }
    pub(crate) fn start(&mut self) -> Execution<Option<(&'static Api, Handle)>> {
        match &mut self.job {
            Job::Reset => {
                self.reservation.complete(None)?;
                Ok(None)
            }
            Job::Write { render, marker, .. } => {
                let mut token = ptr::null_mut();
                // SAFETY: this queue holds the corresponding open device.
                let ops = unsafe { render.api.compute_timestamp() }.ok_or(Error::DeviceLost)?;
                let fence = unsafe { (ops.write_timestamp)(render.device, &mut token) };
                if !token.is_null() {
                    *marker = Some(Marker { ops, token });
                }
                if fence.is_null() || token.is_null() {
                    if !fence.is_null() {
                        unsafe { (render.api.fence_destroy)(fence) };
                    }
                    return Err(Error::DeviceLost);
                }
                Ok(Some((render.api, fence)))
            }
            Job::Copy(dest) => {
                let render = dest.memory.render.as_ref().ok_or(Error::DeviceLost)?;
                if !render.api.header.supports(
                    g31_abi::MAJOR,
                    g31_abi::MINOR,
                    g31_abi::API_BYTES,
                    g31_abi::BUFFER_TRANSFER,
                ) || dest.memory.bo.is_null()
                {
                    return Err(Error::DeviceLost);
                }
                let value = self.reservation.copy_value()?;
                let row = dest
                    .layout
                    .row(dest.row, Some(value))
                    .ok()
                    .flatten()
                    .ok_or(Error::DeviceLost)?;
                let at = dest
                    .offset
                    .checked_add(row.offset)
                    .ok_or(Error::DeviceLost)?;
                let data = row.bytes();
                // SAFETY: the binding and range were checked at recording.
                // The core stages this row's inline bytes before returning.
                let fence = unsafe {
                    (render.api.transfer_buffer)(
                        render.device,
                        ptr::null_mut(),
                        0,
                        dest.memory.bo,
                        at,
                        data.len() as u64,
                        0,
                        data.as_ptr(),
                    )
                };
                Ok(Some((render.api, fence)))
            }
        }
    }
    pub(crate) fn complete(&mut self, cancel: &g31_execution::Cancellation) -> Execution<()> {
        let value = match &self.job {
            Job::Write {
                bits,
                marker: Some(m),
                ..
            } => {
                let mut ticks = 0;
                // SAFETY: invoked only after a successful poll of the
                // paired core fence, before releasing either object.
                if !unsafe { (m.ops.read_timestamp)(m.token, &mut ticks) } {
                    return Err(Error::DeviceLost);
                }
                Some(ticks & (u64::MAX >> (64 - *bits)))
            }
            Job::Copy(_) => None,
            _ => return Err(Error::DeviceLost),
        };
        // The provider may have been in a CPU visibility operation when
        // an independent submit failed. Never publish after observing loss.
        cancel.check()?;
        self.reservation.complete(value)
    }
}
