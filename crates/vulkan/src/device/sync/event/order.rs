//! An event has an observed state and an ordered set of reservations.
//! Pending semaphore waits may postpone execution indefinitely. Neither
//! recording nor admission publishes a signal to the host.
use super::*;
use std::collections::VecDeque;

type Execution<T> = std::result::Result<T, Error>;

#[derive(Clone)]
pub(super) enum Signal {
    Host,
    Legacy(Stage),
    Modern(Arc<Dependency>),
}

pub(super) enum Action {
    Set(Signal),
    Reset,
    LegacyWait(Stage, Dependency),
    ModernWait(Vec<Dependency>),
}

struct Transition {
    previous: u64,
    serial: u64,
    signal: Option<Signal>,
}

#[derive(Default)]
pub(super) struct State {
    next: u64,
    committed: u64,
    signal: Option<Signal>,
    planned: VecDeque<Transition>,
}

impl State {
    pub fn is_set(&self) -> bool {
        self.signal.is_some()
    }

    pub fn host(&mut self, set: bool) -> Result {
        if !self.planned.is_empty() {
            return Err(INVALID);
        }
        if self.is_set() != set {
            self.next = self.next.checked_add(1).ok_or(OOM)?;
            self.committed = self.next;
            self.signal = set.then_some(Signal::Host);
        }
        Ok(())
    }

    fn reserve(&mut self, action: &Action, index: usize, sources: &mut Stage) -> Execution<u64> {
        let (previous, signal) = match self.planned.back() {
            Some(last) => (last.serial, last.signal.clone()),
            None => (self.committed, self.signal.clone()),
        };
        let signal = match action {
            Action::Reset => None,
            // Setting an already signaled event generates no new dependency.
            Action::Set(next) => signal.or_else(|| Some(next.clone())),
            Action::LegacyWait(..) => {
                *sources |= match &signal {
                    Some(Signal::Host) => Stage::HOST,
                    Some(Signal::Legacy(stage)) => *stage,
                    _ => return Err(Error::InvalidSync),
                };
                signal
            }
            Action::ModernWait(deps) => {
                let expected = deps.get(index).ok_or(Error::InvalidSync)?;
                match &signal {
                    Some(Signal::Host) if expected.host_only() => (),
                    Some(Signal::Modern(actual)) if actual.as_ref() == expected => (),
                    _ => return Err(Error::InvalidSync),
                }
                signal
            }
        };
        if self.planned.len() >= queue::MAX_OPS {
            return Err(Error::BudgetExceeded);
        }
        self.planned
            .try_reserve(1)
            .map_err(|_| Error::OutOfMemory)?;
        let serial = self.next.checked_add(1).ok_or(Error::OutOfMemory)?;
        self.next = serial;
        self.planned.push_back(Transition {
            previous,
            serial,
            signal,
        });
        Ok(serial)
    }
}

struct Reservation {
    event: Arc<Event>,
    serial: u64,
    retired: bool,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        // Validation, resource admission or the preceding GPU job failed.
        // Never substitute a different generation if a predecessor vanished.
        if !self.retired {
            let mut state = self.event.state.lock().unwrap();
            if let Some(i) = state.planned.iter().position(|p| p.serial == self.serial) {
                state.planned.remove(i);
            }
        }
    }
}

pub(crate) struct Recorded {
    pub(super) events: Vec<Weak<Event>>,
    pub(super) action: Action,
}

impl Recorded {
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn seal(&self, h: &mut sha2::Sha256) -> Option<()> {
        use sha2::Digest;
        h.update(self.events.len().to_le_bytes());
        for e in &self.events {
            h.update(e.as_ptr().addr().to_le_bytes());
        }
        let deps: &[Dependency] = match &self.action {
            Action::Reset => {
                h.update([0]);
                &[]
            }
            Action::Set(Signal::Modern(dep)) => {
                h.update([1]);
                std::slice::from_ref(dep.as_ref())
            }
            Action::ModernWait(deps) => {
                h.update([2]);
                deps
            }
            _ => return None,
        };
        h.update(deps.len().to_le_bytes());
        for dep in deps {
            h.update(dep.0.len().to_le_bytes());
            for s in &dep.0 {
                if !matches!(s.resource, Barrier::Memory) {
                    return None;
                }
                h.update(s.src.as_raw().to_le_bytes());
                h.update(s.read.as_raw().to_le_bytes());
                h.update(s.dst.as_raw().to_le_bytes());
                h.update(s.write.as_raw().to_le_bytes());
            }
        }
        Some(())
    }

    pub(super) fn wait_dependencies(&self) -> &[Dependency] {
        match &self.action {
            Action::LegacyWait(_, dep) => std::slice::from_ref(dep),
            Action::ModernWait(deps) => deps,
            _ => &[],
        }
    }

    fn resources(&self) -> impl Iterator<Item = &Barrier> {
        let deps: &[Dependency] = match &self.action {
            Action::Set(Signal::Modern(dep)) => std::slice::from_ref(dep.as_ref()),
            _ => self.wait_dependencies(),
        };
        deps.iter().flat_map(|d| d.0.iter()).map(|s| &s.resource)
    }

    pub(crate) fn extra_ops(&self) -> usize {
        self.resources()
            .map(|resource| match resource {
                Barrier::Image(b) => b.levels(),
                _ => 0,
            })
            .sum()
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        let refs = self.events.capacity() * size_of::<Weak<Event>>();
        let scopes = match &self.action {
            Action::Set(Signal::Modern(dep)) => {
                // The Arc allocation contains both reference counters and
                // the vector header; the elements occupy a separate block.
                2 * size_of::<usize>() + size_of::<Dependency>() + dep.bytes()
            }
            Action::LegacyWait(_, dep) => dep.bytes(),
            Action::ModernWait(deps) => {
                deps.capacity() * size_of::<Dependency>()
                    + deps.iter().map(Dependency::bytes).sum::<usize>()
            }
            _ => 0,
        };
        refs + scopes
    }

    pub(crate) fn live(&self) -> bool {
        self.events.iter().all(|w| w.strong_count() != 0)
            && self.resources().all(|resource| match resource {
                Barrier::Memory => true,
                Barrier::Buffer(w, ..) => w.0.upgrade().is_some_and(|b| b.memory.live()),
                Barrier::Image(image) => image.live(),
            })
    }

    pub(crate) fn resolve(&self) -> Execution<Invocation> {
        // The queue domain serializes collection across all command buffers,
        // including secondary streams. Replays get distinct reservations.
        let mut pins = Vec::new();
        for resource in self.resources() {
            let backing = match resource {
                Barrier::Memory => continue,
                Barrier::Buffer(w, ..) => {
                    w.0.upgrade()
                        .filter(|b| b.memory.live())
                        .ok_or(Error::StaleObject)?
                }
                Barrier::Image(image) => image.resolve()?.backing.clone(),
            };
            pins.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
            // Retain storage, not the VkBuffer lifetime token. Pending
            // events cannot make a stale reference in another stream live.
            pins.push(backing.memory.clone());
        }
        let mut tokens = Vec::new();
        tokens
            .try_reserve_exact(self.events.len())
            .map_err(|_| Error::OutOfMemory)?;
        let mut sources = Stage::empty();
        for (i, weak) in self.events.iter().enumerate() {
            let event = weak.upgrade().ok_or(Error::StaleObject)?;
            let serial = event
                .state
                .lock()
                .unwrap()
                .reserve(&self.action, i, &mut sources)?;
            tokens.push(Reservation {
                event,
                serial,
                retired: false,
            });
        }
        if let Action::LegacyWait(mask, _) = self.action
            && mask != sources
        {
            return Err(Error::InvalidSync);
        }
        Ok(Invocation {
            tokens,
            _pins: pins,
        })
    }
}

pub(crate) struct Invocation {
    tokens: Vec<Reservation>,
    _pins: Vec<Arc<memory::Allocation>>,
}
impl Invocation {
    pub(crate) fn complete(&mut self) -> Execution<()> {
        for token in &mut self.tokens {
            let mut state = token.event.state.lock().unwrap();
            let next = state.planned.front().ok_or(Error::DeviceLost)?;
            if next.serial != token.serial || next.previous != state.committed {
                return Err(Error::DeviceLost);
            }
            let next = state.planned.pop_front().ok_or(Error::DeviceLost)?;
            state.committed = next.serial;
            state.signal = next.signal;
            token.retired = true;
        }
        Ok(())
    }
}

#[test]
fn event_pins_memory_without_extending_the_buffer_generation() {
    let handle = memory::fixture(16);
    // SAFETY: transfer the fixture's allocation into the sole binding.
    let memory = unsafe {
        let owned = handle.get().unwrap().clone();
        handle.release();
        owned
    };
    let allocation = Arc::downgrade(&memory);
    let binding = Arc::new(memory::Backing { memory, offset: 0 });
    let event = Arc::new(Event {
        device_only: false,
        state: Mutex::default(),
    });
    let ignored = vk::QUEUE_FAMILY_IGNORED;
    let dependency = Dependency(vec![Scope {
        src: Stage::COPY,
        read: vk::AccessFlags2::TRANSFER_WRITE,
        dst: Stage::DRAW_INDIRECT,
        write: vk::AccessFlags2::INDIRECT_COMMAND_READ,
        resource: Barrier::Buffer(Resource(Arc::downgrade(&binding)), 4, 12, ignored, ignored),
    }]);
    let packet = Recorded {
        events: vec![Arc::downgrade(&event)],
        action: Action::Set(Signal::Modern(Arc::new(dependency))),
    };
    let mut pending = packet.resolve().unwrap();
    drop(binding);
    assert!(!packet.live());
    assert!(matches!(packet.resolve(), Err(Error::StaleObject)));
    assert!(allocation.upgrade().is_some());
    pending.complete().unwrap();
    drop(pending);
    assert!(event.state.lock().unwrap().is_set());
    assert!(allocation.upgrade().is_none());
}
