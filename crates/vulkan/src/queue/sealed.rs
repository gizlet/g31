//! Test-only observation of the immutable secondary used in JM-15.
//! Hash typed recording fields, never Rust padding, kernel memory, queued
//! submission state, descriptor contents or GPU-written buffer contents.
//! Object identities are local to one process. Only equality is reported.
use super::*;
use sha2::{Digest, Sha256};
use std::cell::RefCell;

#[derive(Default)]
struct Observation {
    buffer: Weak<Buffer>,
    digest: Option<[u8; 32]>,
    recordings: u32,
}

thread_local! {
    static WATCH:RefCell<Option<Observation>>=const{RefCell::new(None)};
}

pub(crate) struct Watch(std::marker::PhantomData<std::rc::Rc<()>>);

impl Watch {
    pub(crate) fn start() -> Self {
        WATCH.with_borrow_mut(|o| assert!(o.replace(Observation::default()).is_none()));
        Self(std::marker::PhantomData)
    }
    pub(crate) fn verify(&self) {
        WATCH.with_borrow(|o| {
            let o = o.as_ref().unwrap();
            assert_eq!(
                o.recordings, 1,
                "exactly one secondary recording is permitted"
            );
            let before = o.digest.expect("the secondary was never sealed");
            let stream = o.buffer.upgrade().expect("live secondary");
            assert_eq!(
                digest(&stream),
                Some(before),
                "the sealed JM-15 stream changed"
            );
        })
    }
}
impl Drop for Watch {
    fn drop(&mut self) {
        WATCH.with_borrow_mut(|w| *w = None);
    }
}

// Called at vkEndCommandBuffer. No application pointer or driver handle
// crosses into the test from a foreign Vulkan implementation.
pub(crate) fn observe(buffer: &Arc<Buffer>) {
    WATCH.with_borrow_mut(|w| {
        if let Some(o) = w {
            o.recordings = o.recordings.saturating_add(1);
            if o.recordings == 1 {
                o.buffer = Arc::downgrade(buffer);
                o.digest = digest(buffer);
            }
        }
    });
}

fn digest(buffer: &Buffer) -> Option<[u8; 32]> {
    let data = buffer.data.lock().unwrap();
    let Recording::Sealed(stream) = &data.recording else {
        return None;
    };
    if !data.simultaneous() || !data.generation.load(Ordering::Acquire) || buffer.primary() {
        return None;
    }
    let mut hash = Sha256::new();
    hash.update(b"g31.jm15.secondary.v1");
    hash.update(Arc::as_ptr(&data.generation).addr().to_le_bytes());
    hash.update(data.usage.as_raw().to_le_bytes());
    hash.update(data.budget.ops.to_le_bytes());
    hash.update(data.budget.inline.to_le_bytes());
    hash.update(stream.iter().len().to_le_bytes());
    let mut counts = [0; 3];
    for (op, accesses) in stream.iter() {
        hash.update(accesses.len().to_le_bytes());
        for a in accesses {
            if a.image.is_some() {
                return None;
            }
            hash.update(a.allocation.to_le_bytes());
            hash.update(a.reservation.to_le_bytes());
            hash.update(a.bytes.start.to_le_bytes());
            hash.update(a.bytes.end.to_le_bytes());
            hash.update([a.stage as u8, a.mode as u8, u8::from(a.owner.is_some())]);
            hash.update(a.owner.unwrap_or_default().to_le_bytes());
        }
        match op {
            Op::Transfer(t) => {
                hash.update([1]);
                t.seal(&mut hash)?;
                counts[0] += 1;
            }
            Op::Compute(c) => {
                hash.update([2]);
                c.seal(&mut hash)?;
                counts[1] += 1;
            }
            Op::Event(e) => {
                hash.update([3]);
                e.seal(&mut hash)?;
                counts[2] += 1;
            }
            _ => return None,
        }
    }
    (counts == [2, 2, 3]).then(|| hash.finalize().into())
}
