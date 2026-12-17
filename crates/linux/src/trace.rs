//! Opt-in submission evidence for one render file. No GPU work, waits or
//! global logger are added. Identifiers are logical, never kernel handles,
//! virtual addresses or pointers. All event times are CLOCK_MONOTONIC.
use super::{Buffer, Device, Fence, Stage, Status, invalid};
use std::io;
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

const MAX_SUBMITS: usize = 8192;
const MAX_REFERENCES: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label {
    pub frame_id: u64,
    pub batch_id: u64,
    pub image_id: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allocation {
    pub generation: u64,
    pub reservation: u64,
    pub bytes: u64,
}

#[derive(Debug)]
pub struct Attempt {
    pub label: Label,
    pub submit_id: u64,
    pub file_id: u64,
    pub stage: Stage,
    pub requirements: u32,
    pub predecessors: Vec<u64>,
    pub buffers: Vec<Allocation>,
    pub submit_enter_ns: u64,
    pub submit_return_ns: u64,
    pub submit_thread_cpu_ns: u64,
    /// Zero if accepted. An ioctl rejection has no fence observation.
    pub errno: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event {
    pub ns: u64,
    pub status: Status,
}

#[derive(Debug)]
pub struct Submission<'a> {
    pub attempt: &'a Attempt,
    /// First terminal sync_file read. Never a GPU end timestamp.
    pub observed: Option<Event>,
    /// Publication to the client, including failures or quarantine.
    pub published: Option<Event>,
}

#[derive(Default)]
struct Slot {
    attempt: OnceLock<Attempt>,
    observed: OnceLock<Event>,
    published: OnceLock<Event>,
}

struct Log {
    slots: Vec<Slot>,
    count: AtomicUsize,
    incomplete: AtomicBool,
}

pub struct Capture {
    device: Device,
    log: Arc<Log>,
}

pub(crate) struct Scope {
    label: Label,
    log: Arc<Log>,
}

impl std::fmt::Debug for Scope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.label.fmt(f)
    }
}

impl Capture {
    pub fn new(device: &Device, capacity: usize) -> io::Result<Self> {
        if !(1..=MAX_SUBMITS).contains(&capacity) {
            return Err(invalid("invalid submission trace capacity"));
        }
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(capacity)
            .map_err(io::Error::other)?;
        slots.resize_with(capacity, Slot::default);
        let mut device = device.clone();
        device.1.trace = None;
        Ok(Self {
            device,
            log: Arc::new(Log {
                slots,
                count: AtomicUsize::new(0),
                incomplete: AtomicBool::new(false),
            }),
        })
    }

    /// Associate work with an explicit logical batch. Replays must use
    /// their current label. Other views of this render file are untouched.
    pub fn view(&self, label: Label) -> Device {
        let mut device = self.device.clone();
        device.1.trace = Some(Arc::new(Scope {
            label,
            log: self.log.clone(),
        }));
        device
    }

    /// Call after the producers have stopped and the last fence has
    /// completed. A running or truncated capture is never a valid prefix.
    pub fn snapshot(&self) -> io::Result<Vec<Submission<'_>>> {
        let count = self.log.count.load(Ordering::Acquire);
        let mut rows = Vec::new();
        rows.try_reserve_exact(count).map_err(io::Error::other)?;
        for slot in &self.log.slots[..count] {
            let attempt = slot.attempt.get().ok_or(io::ErrorKind::WouldBlock)?;
            let published = slot.published.get().copied();
            let observed = slot.observed.get().copied();
            if attempt.errno == 0 && published.is_none() {
                return Err(io::ErrorKind::WouldBlock.into());
            }
            if attempt.submit_return_ns < attempt.submit_enter_ns
                || published.is_some_and(|p| p.ns < attempt.submit_return_ns)
                || observed.is_some_and(|p| p.ns < attempt.submit_return_ns)
            {
                return Err(invalid("submission clock moved backwards"));
            }
            rows.push(Submission {
                attempt,
                observed,
                published,
            });
        }
        if self.log.incomplete.load(Ordering::Acquire) {
            return Err(invalid("incomplete submission trace"));
        }
        if self.log.count.load(Ordering::Acquire) != count {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        Ok(rows)
    }
}

fn time(id: libc::clockid_t) -> Option<u64> {
    let mut value = std::mem::MaybeUninit::<libc::timespec>::uninit();
    // SAFETY: clock_gettime initializes value on success.
    if unsafe { libc::clock_gettime(id, value.as_mut_ptr()) } != 0 {
        return None;
    }
    let t = unsafe { value.assume_init() };
    let ns = u64::try_from(t.tv_nsec)
        .ok()
        .filter(|n| *n < 1_000_000_000)?;
    u64::try_from(t.tv_sec)
        .ok()?
        .checked_mul(1_000_000_000)?
        .checked_add(ns)
}

impl Log {
    fn invalidate(&self) {
        self.incomplete.store(true, Ordering::Release);
    }
    fn stamp(&self, clock: libc::clockid_t) -> u64 {
        time(clock).unwrap_or_else(|| {
            self.invalidate();
            0
        })
    }
}

pub(crate) struct Ticket {
    log: Arc<Log>,
    index: usize,
}

pub(crate) struct Prepared {
    log: Arc<Log>,
    attempt: Attempt,
}

impl Scope {
    /// Capture only validated, deduplicated inputs. Prepare this before
    /// acquiring the map locks. Failure must not alter rendering.
    pub(crate) fn prepare(
        &self,
        fence: &Fence,
        stage: Stage,
        requirements: u32,
        inputs: &[Fence],
        pins: &[Buffer],
    ) -> Option<Prepared> {
        if self.log.incomplete.load(Ordering::Acquire) {
            return None;
        }
        let mut predecessors = Vec::new();
        let mut buffers = Vec::new();
        if self.label.frame_id == 0
            || self.label.batch_id == 0
            || self.label.image_id == 0
            || pins.is_empty()
            || pins.len().saturating_add(inputs.len()) > MAX_REFERENCES
            || predecessors.try_reserve_exact(inputs.len()).is_err()
            || buffers.try_reserve_exact(pins.len()).is_err()
        {
            self.log.invalidate();
            return None;
        }
        predecessors.extend(inputs.iter().map(Fence::id));
        buffers.extend(pins.iter().map(|bo| {
            let m = bo.mapping();
            Allocation {
                generation: m.generation,
                reservation: m.reservation,
                bytes: m.size,
            }
        }));
        Some(Prepared {
            log: self.log.clone(),
            attempt: Attempt {
                label: self.label,
                submit_id: fence.id(),
                file_id: pins[0].file_id(),
                stage,
                requirements,
                predecessors,
                buffers,
                submit_enter_ns: 0,
                submit_return_ns: 0,
                submit_thread_cpu_ns: 0,
                errno: 0,
            },
        })
    }
}

impl Prepared {
    /// Exactly one call even when the recorder is full. Reserve the
    /// sequence number at the ioctl boundary, after all admission checks.
    pub(crate) fn issue<T>(
        mut self,
        submit: impl FnOnce() -> io::Result<T>,
    ) -> (io::Result<T>, Option<Ticket>) {
        let Ok(index) = self
            .log
            .count
            .try_update(Ordering::AcqRel, Ordering::Relaxed, |i| {
                (i < self.log.slots.len()).then_some(i + 1)
            })
        else {
            self.log.invalidate();
            return (submit(), None);
        };
        let start = self.log.stamp(libc::CLOCK_THREAD_CPUTIME_ID);
        self.attempt.submit_enter_ns = self.log.stamp(libc::CLOCK_MONOTONIC);
        let result = submit();
        self.attempt.submit_return_ns = self.log.stamp(libc::CLOCK_MONOTONIC);
        self.attempt.submit_thread_cpu_ns = self
            .log
            .stamp(libc::CLOCK_THREAD_CPUTIME_ID)
            .checked_sub(start)
            .unwrap_or_else(|| {
                self.log.invalidate();
                0
            });
        if let Err(e) = &result {
            self.attempt.errno = e.raw_os_error().unwrap_or(libc::EIO);
        }
        if self.log.slots[index].attempt.set(self.attempt).is_err() {
            self.log.invalidate();
        }
        let ticket = result.is_ok().then_some(Ticket {
            log: self.log,
            index,
        });
        (result, ticket)
    }
}

impl Ticket {
    pub(crate) fn observe(&self, status: Status) {
        let event = Event {
            ns: self.log.stamp(libc::CLOCK_MONOTONIC),
            status,
        };
        if self.log.slots[self.index].observed.set(event).is_err() {
            self.log.invalidate();
        }
    }

    pub(crate) fn publish(&self, status: Status) {
        // A client can be notified of loss before its BOs may be freed.
        // Later disposal must not rewrite the first terminal outcome.
        self.log.slots[self.index].published.get_or_init(|| Event {
            ns: self.log.stamp(libc::CLOCK_MONOTONIC),
            status,
        });
    }
}
