use super::*;
use crate::submit::faults::{fixture, test_fence};
use std::cell::Cell;

/// Places in buffers without memory, and how many buffers they needed.
struct Made {
    device: crate::Device,
    places: Places,
    buffers: Cell<u32>,
}

impl Made {
    fn new() -> Self {
        Self {
            device: fixture(),
            places: Places::default(),
            buffers: Cell::new(0),
        }
    }

    fn take(&self, bytes: u64) -> Place {
        let allocate = |_| {
            self.buffers.set(self.buffers.get() + 1);
            let handle = self.buffers.get();
            Ok(Buffer::retirement_fixture_at(&self.device, handle))
        };
        self.places.take(bytes, allocate).unwrap()
    }
}

#[test]
fn counters_share_buffers_but_no_line() {
    for (bytes, step) in [(8, 64), (64, 64), (72, 128), (512, 512)] {
        let made = Made::new();
        let count = 4096 / step;
        let places: Vec<Place> = (0..2 * count).map(|_| made.take(bytes)).collect();
        assert_eq!(made.buffers.get(), 2);
        for (i, place) in places.iter().enumerate() {
            let i = i as u64;
            assert_eq!(place.slab.handle(), 1 + (i / count) as u32);
            assert_eq!(place.offset, i % count * step);
            assert!(place.slab.is_client_ordered());
        }
    }
}

#[test]
fn a_place_is_free_after_its_last_job() {
    let made = Made::new();
    let all: Vec<Place> = (0..64).map(|_| made.take(8)).collect();
    let busy = test_fence(&made.device, Status::Active);
    let gave = |i: usize, last| made.places.give(all[i].clone(), last);
    gave(5, State::Submitted(busy.clone()));
    gave(6, State::Empty);
    gave(
        7,
        State::Submitted(test_fence(&made.device, Status::Success)),
    );
    // A job that nobody knows the end of may write there at any time.
    gave(8, State::Failed);
    gave(
        9,
        State::Submitted(test_fence(&made.device, Status::Unknown)),
    );
    let failed = Status::Failed(libc::EIO);
    gave(10, State::Submitted(test_fence(&made.device, failed)));
    let mut taken = [made.take(8), made.take(8), made.take(8)].map(|p| p.offset / 64);
    taken.sort();
    assert_eq!(taken, [6, 7, 10]);
    assert_eq!(made.buffers.get(), 1);
    assert_eq!(made.take(8).slab.handle(), 2);
}
