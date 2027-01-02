//! What the GPU still does for a session. The next commands do not wait for
//! it: a mark tells when the work before it has ended.
use super::*;
use std::ffi::c_void;

/// The passes and copies in flight at one place in the stream of commands.
pub(crate) struct Mark {
    fences: Vec<Fence>,
    /// Small copies that come behind all of that.
    asked: VecDeque<Arc<Asked>>,
    failed: bool,
}

struct Argument(*mut c_void);
// SAFETY: the interface allows the callback on any thread.
unsafe impl Send for Argument {}

impl SessionState {
    /// Commands that come next may write to buffers behind the session's back.
    pub(super) fn buffers_changed(&mut self) {
        self.buffer_changes += 1;
        self.staged.clear();
        self.uniform_blocks.0.clear();
    }

    /// Forget what has ended, and give back the images that nothing in flight
    /// uses any more.
    pub(super) fn retire(&mut self) {
        let active = |f: &Fence| f.status() == Status::Active;
        self.inflight.retain(active);
        self.pending_transfers.retain(|(_, f)| active(f));
        self.kernels.retain(|(_, f)| active(f));
        self.marked.retain(|asked| asked.waits());
        for i in (0..self.active_writes.len()).rev() {
            // The last command on an image follows all earlier ones on it.
            let status = self.active_writes[i]
                .reservation()
                .and_then(|res| self.last_fence.get(&res))
                .map_or(Status::Success, Fence::status);
            if status != Status::Active {
                self.give_back(i, status == Status::Success);
            }
        }
        self.last_fence.retain(|_, f| active(f));
    }

    /// Have the GPU finish with an image, so that the CPU can write to it.
    /// Everything else goes on.
    pub(super) fn settle(&mut self, bo: &Buffer) -> io::Result<()> {
        self.settle_kernels(bo)?;
        let res = bo.mapping().reservation;
        if let Some(f) = self.last_fence.remove(&res)
            && let Err(e) = f.wait(WAIT_TIMEOUT)
        {
            let _ = self.drain_all();
            return Err(e);
        }
        self.pending_transfers.retain(|&(r, _)| r != res);
        // No job reads an image that can be leased for writing.
        self.ensure_write(bo, false)?;
        if let Some(i) = self.active_writes.iter().position(|w| w.owns(bo)) {
            self.give_back(i, true);
        }
        Ok(())
    }

    fn give_back(&mut self, i: usize, ok: bool) {
        let lease = self.active_writes.swap_remove(i);
        if ok | !self.active_write_dirty.swap_remove(i) {
            lease.complete();
        }
    }

    /// Where the commands so far have copied these bytes of an image from. The
    /// source is as they left it until the next mark.
    pub(super) fn staged_source(&self, bo: &Buffer, at: u64, len: u64) -> Option<(Buffer, u64)> {
        let overlaps = |c: &&PendingCopy| {
            c.dst.handle() == bo.handle() && c.dst_offset < at + len && at < c.dst_offset + c.bytes
        };
        let c = self.staged.iter().rev().find(overlaps)?;
        (c.dst_offset <= at && at + len <= c.dst_offset + c.bytes)
            .then(|| (c.src.clone(), c.src_offset + (at - c.dst_offset)))
    }
}

pub(crate) unsafe extern "C" fn mark_vk_session(session: Handle) -> Handle {
    if session.is_null() || !session.cast::<VkSession>().is_aligned() {
        return null_mut();
    }
    let s = unsafe { &*session.cast::<VkSession>() };
    let mut st = s.state.lock().unwrap_or_else(|e| e.into_inner());
    st.buffers_changed();
    let flushed = st.flush_but_asked(s);
    st.retire();
    let asked = std::mem::take(&mut st.asked);
    st.marked.extend(asked.iter().cloned());
    let mark = Mark {
        fences: st.inflight.iter().cloned().collect(),
        asked: asked.into(),
        failed: false,
    };
    drop(st);
    if s.outcome("a copy", flushed) != 0 {
        return null_mut();
    }
    allocate(mark).cast()
}

pub(crate) unsafe extern "C" fn poll_vk_mark(
    session: Handle,
    mark: Handle,
    wake: g31_abi::MarkWake,
    argument: *mut c_void,
) -> i32 {
    if session.is_null()
        || !session.cast::<VkSession>().is_aligned()
        || mark.is_null()
        || !mark.cast::<Mark>().is_aligned()
    {
        return -1;
    }
    // SAFETY: the caller owns the mark and keeps the session.
    let (s, mark) = unsafe { (&*session.cast::<VkSession>(), &mut *mark.cast::<Mark>()) };
    loop {
        mark.fences.retain(|f| {
            let status = f.status();
            mark.failed |= !matches!(status, Status::Active | Status::Success);
            status == Status::Active
        });
        // The last one mostly ends last.
        if let Some(last) = mark.fences.last() {
            let argument = Argument(argument);
            last.on_complete(move |_| {
                let Argument(argument) = { argument };
                // SAFETY: called once, as announced by the result below.
                unsafe { wake(argument) }
            });
            return 0;
        }
        let Some(asked) = mark.asked.pop_front().filter(|_| !mark.failed) else {
            break;
        };
        match asked.finish(s) {
            Ok(fence) => mark.fences.extend(fence),
            Err(e) => {
                s.outcome("a small copy", Err::<(), _>(e));
            }
        }
    }
    // Commands that are being encoded right now see to this themselves.
    if let Ok(mut st) = s.state.try_lock() {
        st.retire();
    }
    let ended = if mark.failed {
        Err(io::Error::other("the GPU did not finish it"))
    } else {
        Ok(())
    };
    match s.outcome("part of a render pass", ended) {
        0 => 1,
        lost => lost,
    }
}

pub(crate) unsafe extern "C" fn destroy_vk_mark(mark: Handle) {
    // SAFETY: the caller passes its only reference, or null.
    unsafe { release(mark.cast::<Mark>()) }
}
