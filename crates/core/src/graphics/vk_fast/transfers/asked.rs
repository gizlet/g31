//! Small copies that nobody has to make at once.
//!
//! A job of the GPU for a few bytes takes the CPU much longer than to copy them, but the GPU may
//! still work on what they come from. So they wait. The next command of the session has the GPU
//! make them first. If there is none, whoever waits for the mark behind them finds that the GPU
//! has nothing left to do, and makes them.
use super::*;

/// So many of them wait at a time.
const MOST: usize = 16;

pub(in crate::graphics::vk_fast) struct Asked {
    from: Buffer,
    to: Buffer,
    pieces: Pieces,
    /// Only changes while the session is locked.
    state: Mutex<State>,
}

#[derive(Clone)]
enum State {
    Waits,
    /// A job of the GPU makes it.
    Given(Fence),
    Done,
}

impl Asked {
    /// The same copy for later, if the GPU could take it over.
    fn new(transfer: &Transfer<'_>) -> Option<Arc<Self>> {
        let From::Buffer(from) = transfer.from else {
            return None;
        };
        transfer.pieces.is_made_of(4).then(|| {
            Arc::new(Self {
                from: from.clone(),
                to: transfer.to.clone(),
                pieces: transfer.pieces,
                state: Mutex::new(State::Waits),
            })
        })
    }

    fn state(&self) -> State {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.clone()
    }

    fn set(&self, state: State) {
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = state;
    }

    pub(in crate::graphics::vk_fast) fn waits(&self) -> bool {
        matches!(self.state(), State::Waits)
    }

    fn transfer(&self) -> Transfer<'_> {
        Transfer {
            from: From::Buffer(&self.from),
            to: &self.to,
            pieces: self.pieces,
        }
    }

    /// The GPU has done everything that comes before. Returns the fence of the job that makes the
    /// copy, if there is one.
    pub(in crate::graphics::vk_fast) fn finish(
        &self,
        session: &VkSession,
    ) -> io::Result<Option<Fence>> {
        let mut state = self.state();
        if matches!(state, State::Waits) {
            let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
            state = self.state();
            if matches!(state, State::Waits) {
                // It is no use to try again after an error.
                self.set(State::Done);
                st.retire();
                st.buffers_changed();
                // Whatever comes behind would have made it already.
                self.from.mark_retired();
                self.to.mark_retired();
                self.transfer().by_cpu(&mut st)?;
            }
        }
        Ok(match state {
            State::Given(fence) => Some(fence),
            State::Waits | State::Done => None,
        })
    }
}

fn bytes(pieces: &Pieces) -> u64 {
    pieces.bytes.saturating_mul(pieces.count)
}

impl SessionState {
    /// Keep these copies for later. False if they cannot wait.
    pub(super) fn ask_for(
        &mut self,
        session: &VkSession,
        all: &[Transfer<'_>],
    ) -> io::Result<bool> {
        let wanted: u64 = all.iter().map(|t| bytes(&t.pieces)).sum();
        if wanted > FEW[0] || all.len() > MOST {
            return Ok(false);
        }
        let Some(asked) = all.iter().map(Asked::new).collect::<Option<Vec<_>>>() else {
            return Ok(false);
        };
        // Those before the last mark do not wait for the next one.
        let waiting: u64 = self.asked.iter().map(|a| bytes(&a.pieces)).sum();
        if !self.marked.is_empty()
            || self.asked.len() + asked.len() > MOST
            || waiting + wanted > FEW[0]
        {
            self.settle_asked(session)?;
        }
        for transfer in all {
            let changed = transfer.to.mapping().reservation;
            self.depth_uniform.remove(&changed);
        }
        self.asked.extend(asked);
        Ok(true)
    }

    /// Have the GPU make the copies that wait, before another command.
    pub(in crate::graphics::vk_fast) fn settle_asked(
        &mut self,
        session: &VkSession,
    ) -> io::Result<()> {
        if self.asked.is_empty() && self.marked.is_empty() {
            return Ok(());
        }
        let marked = std::mem::take(&mut self.marked);
        let asked = std::mem::take(&mut self.asked);
        let mut all: Vec<_> = marked.into_iter().chain(asked).collect();
        all.retain(|asked| asked.waits());
        if all.is_empty() {
            return Ok(());
        }
        session.pooled.submit_chain()?;
        self.buffers_changed();
        let mut batch = Batch::default();
        let mut idle = Idle {
            all: self.inflight.is_empty() && self.active_writes.is_empty(),
            ..Idle::default()
        };
        let mut given = Vec::new();
        let mut failure = Ok(());
        for asked in &all {
            let transfer = asked.transfer();
            if transfer.is_quick(self, &batch, &mut idle) && transfer.by_cpu(self).is_ok() {
                asked.set(State::Done);
            } else if batch.transfer(session, &transfer, 0).is_ok() {
                given.push(asked);
            } else {
                asked.set(State::Done);
                failure = failure.and(Err(refused!()));
            }
        }
        let submitted = batch.submit(session, self);
        let fence = self.kernels.last().map(|(_, fence)| fence.clone());
        for asked in given {
            asked.set(match &fence {
                Some(fence) if submitted.is_ok() => State::Given(fence.clone()),
                _ => State::Done,
            });
        }
        submitted.and(failure)
    }
}
