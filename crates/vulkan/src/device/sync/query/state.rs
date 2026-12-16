//! Keep the host-visible slot separate from its projected queue tail.
//! A reservation is private to one replay. Cancelled reservations must
//! never allow a successor to consume a different reset or timestamp.
use super::*;
use std::{collections::VecDeque, sync::Condvar};
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Action {
    Reset,
    Write,
    Copy,
}

#[derive(Default)]
struct Slot {
    // None includes both untouched slots and executed resets. Only a reset
    // (or a queued reset) permits the next timestamp write.
    visible: Option<u64>,
    committed: u64,
    pending: VecDeque<Transition>,
}

struct Transition {
    predecessor: u64,
    serial: u64,
    available: bool,
}

#[derive(Default)]
struct State {
    slots: Vec<Slot>,
    serial: u64,
    reserved: usize,
}
impl State {
    fn next(&mut self) -> Execution<u64> {
        self.serial = self.serial.checked_add(1).ok_or(Error::OutOfMemory)?;
        Ok(self.serial)
    }
}

pub(super) struct Storage {
    state: Mutex<State>,
    changed: Condvar,
}

impl Storage {
    pub(super) fn new(count: usize) -> Result<Arc<Self>> {
        let mut slots = Vec::new();
        slots.try_reserve_exact(count).map_err(|_| OOM)?;
        slots.resize_with(count, Slot::default);
        Ok(Arc::new(Self {
            state: Mutex::new(State {
                slots,
                ..State::default()
            }),
            changed: Condvar::new(),
        }))
    }

    pub(super) fn reset(&self, range: Range<usize>) -> Result {
        let mut state = self.state.lock().unwrap();
        if !state
            .slots
            .get(range.clone())
            .is_some_and(|slots| slots.iter().all(|s| s.pending.is_empty()))
        {
            return Err(INVALID);
        }
        let serial = state.next().map_err(error)?;
        for slot in &mut state.slots[range] {
            slot.visible = None;
            slot.committed = serial;
        }
        Ok(())
    }

    pub(super) fn snapshot(
        &self,
        range: Range<usize>,
        wait: bool,
        live: impl Fn() -> Result,
    ) -> Result<Vec<Option<u64>>> {
        let mut values = Vec::new();
        values.try_reserve_exact(range.len()).map_err(|_| OOM)?;
        loop {
            // No pool mutex is held while checking the queue. Device loss
            // can also occur in an unrelated submission with no pool signal.
            live()?;
            let state = self.state.lock().unwrap();
            let slots = state.slots.get(range.clone()).ok_or(INVALID)?;
            if !wait || slots.iter().all(|s| s.visible.is_some()) {
                values.extend(slots.iter().map(|s| s.visible));
                drop(state);
                live()?;
                return Ok(values);
            }
            drop(
                self.changed
                    .wait_timeout(state, Duration::from_millis(20))
                    .unwrap(),
            );
        }
    }

    pub(super) fn reserve(
        self: &Arc<Self>,
        range: Range<usize>,
        action: Action,
    ) -> Execution<Reservation> {
        let mut state = self.state.lock().unwrap();
        if range.is_empty() || action != Action::Reset && range.len() != 1 {
            return Err(Error::InvalidRange);
        }
        if range.len() > queue::MAX_OPS - state.reserved {
            return Err(Error::BudgetExceeded);
        }
        let slots = state
            .slots
            .get_mut(range.clone())
            .ok_or(Error::InvalidRange)?;
        // First validate and allocate for the complete range. Nothing
        // below this loop can publish just a prefix on allocation failure.
        for slot in slots {
            let (prior, ready) = slot
                .pending
                .back()
                .map_or((slot.committed, slot.visible.is_some()), |p| {
                    (p.serial, p.available)
                });
            if action != Action::Reset && (prior == 0 || ready != (action == Action::Copy)) {
                return Err(Error::InvalidSync);
            }
            slot.pending
                .try_reserve(1)
                .map_err(|_| Error::OutOfMemory)?;
        }
        let serial = state.next()?;
        state.reserved += range.len();
        for slot in &mut state.slots[range.clone()] {
            let predecessor = slot.pending.back().map_or(slot.committed, |p| p.serial);
            slot.pending.push_back(Transition {
                predecessor,
                serial,
                available: action != Action::Reset,
            });
        }
        Ok(Reservation {
            storage: self.clone(),
            range,
            serial,
            action,
            retired: false,
        })
    }
}

pub(super) struct Reservation {
    storage: Arc<Storage>,
    range: Range<usize>,
    serial: u64,
    action: Action,
    retired: bool,
}

impl Reservation {
    fn validate(&self, state: &State) -> Execution<()> {
        if self.retired
            || state.slots[self.range.clone()].iter().any(|s| {
                s.pending
                    .front()
                    .is_none_or(|p| p.serial != self.serial || p.predecessor != s.committed)
            })
        {
            return Err(Error::DeviceLost);
        }
        Ok(())
    }
    pub(super) fn copy_value(&self) -> Execution<u64> {
        let state = self.storage.state.lock().unwrap();
        self.validate(&state)?;
        if self.action != Action::Copy {
            return Err(Error::InvalidSync);
        }
        state.slots[self.range.start]
            .visible
            .ok_or(Error::DeviceLost)
    }
    pub(super) fn complete(&mut self, value: Option<u64>) -> Execution<()> {
        let mut state = self.storage.state.lock().unwrap();
        self.validate(&state)?;
        if (self.action == Action::Write) != value.is_some() {
            return Err(Error::InvalidSync);
        }
        for slot in &mut state.slots[self.range.clone()] {
            slot.pending.pop_front();
            slot.committed = self.serial;
            if self.action != Action::Copy {
                slot.visible = value;
            }
        }
        state.reserved -= self.range.len();
        self.retired = true;
        drop(state);
        self.storage.changed.notify_all();
        Ok(())
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        if self.retired {
            return;
        }
        let mut state = self.storage.state.lock().unwrap();
        for slot in &mut state.slots[self.range.clone()] {
            if let Some(i) = slot.pending.iter().position(|p| p.serial == self.serial) {
                slot.pending.remove(i);
            }
        }
        state.reserved -= self.range.len();
        drop(state);
        self.storage.changed.notify_all();
    }
}
