//! Several independent local framebuffer snapshots may share one logical
//! stream. The progress service requests the next step only after the
//! preceding physical fence and all of its audits succeeded.
use super::*;
use crate::gl::framebuffer::{DepthPublish, DepthState};

// Metadata bound only. The total retained packet, triangle and byte
// budgets of the two original streams also apply across all targets.
pub(super) const MAX_TARGETS: usize = 32;

#[derive(Default)]
struct Footprint {
    bytes: usize,
    packets: usize,
    triangles: usize,
}

impl Footprint {
    // At most MAX_TARGETS independently bounded batches plus one candidate.
    // Include one Prepared per packet (it holds both sampler charges), both
    // destination leases and the depth publication reference. acquire_writes
    // initially reserves nine entries even for a single color attachment.
    fn add(&mut self, bytes: usize, packets: usize, triangles: usize, clears: usize) {
        self.bytes += size_of::<Lane>()
            + 9 * size_of::<ImageWrite>()
            + size_of::<Arc<DepthState>>()
            + bytes
            + packets * size_of::<Option<Prepared>>()
            + (clears + 1) * size_of::<(usize, RectClear)>();
        self.packets += packets;
        self.triangles += triangles + 2 * clears;
    }

    fn fits(&self) -> bool {
        if cfg!(any(test, debug_assertions)) {
            self.bytes <= 2 * MAX_BYTES
                && self.packets <= 2 * g31_linux::MAX_PACKED_DRAWS
                && self.triangles <= 2 * MAX_TRIANGLES
        } else {
            self.bytes <= 2 * MAX_BYTES
                && self.packets <= 2 * MAX_TRIANGLES
                && self.triangles <= 4 * MAX_TRIANGLES
        }
    }
}

/// A homogeneous forecast is safe to compare past two targets only
/// while every simulated batch can fill without forcing an earlier
/// global storage drain. Charge an extra metadata entry per target to
/// cover the tentative packet in fits(), including an append.
pub(super) fn forecast_limit(cost: Cost, limit: usize) -> usize {
    if !(2..=g31_linux::MAX_PACKED_DRAWS).contains(&limit)
        || !(1..=MAX_BYTES).contains(&cost.bytes)
        || !(1..=g31_linux::MAX_PACKED_DRAWS).contains(&cost.packets)
        || !(1..=MAX_TRIANGLES).contains(&cost.triangles)
    {
        return 2;
    }
    let mut one = Footprint::default();
    one.add(
        cost.bytes * limit,
        cost.packets * limit,
        cost.triangles * limit,
        limit - 1,
    );
    one.add(0, 0, 0, 0);
    MAX_TARGETS
        .min(2 * MAX_BYTES / one.bytes)
        .min(2 * g31_linux::MAX_PACKED_DRAWS / one.packets)
        .min(2 * MAX_TRIANGLES / one.triangles)
        .max(2)
}

pub(super) fn fits<'a>(
    existing: impl Iterator<Item = &'a Draws>,
    input: &Inputs,
    append: bool,
) -> bool {
    let mut footprint = Footprint::default();
    for draws in existing {
        footprint.add(
            draws.bytes,
            draws.packets.len(),
            draws.triangles,
            draws.clears.len(),
        );
    }
    footprint.add(
        input.packet_bytes(),
        input.pending.len(),
        input.operation_count(),
        usize::from(append),
    );
    footprint.fits()
}

pub(super) struct Lane {
    first: Batch,
    rest: Vec<Batch>,
    permit: StreamPermit,
    write: Vec<ImageWrite>,
    depth: Vec<Arc<DepthState>>,
}

// A joined segment's load becomes a pair of explicit triangles. Keep
// charging the original packet snapshots, including each segment's spare
// clear entry and separate image references, until the final completion.
pub(super) fn room_for_clears(slots: &[Lane]) -> bool {
    let mut cost = Footprint::default();
    for lane in slots {
        for (i, b) in lane.batches().enumerate() {
            let d = &b.draws;
            cost.add(d.bytes, d.packets.len(), d.triangles, d.clears.len());
            if i != 0 {
                cost.triangles += 2;
            }
        }
    }
    cost.fits()
}

// A flat index from choose() is valid only until a lane grows. Keep the
// lane number and local position separately while committing the capture.
#[derive(Clone, Copy)]
pub(super) struct Position {
    lane: usize,
    segment: usize,
}

impl Position {
    pub(super) fn locate(slots: &[Lane], index: usize) -> Result<Self> {
        Self::from_lengths(slots.iter().map(|s| 1 + s.rest.len()), index)
    }

    fn from_lengths(lengths: impl Iterator<Item = usize>, mut index: usize) -> Result<Self> {
        for (lane, len) in lengths.enumerate() {
            if index < len {
                return Ok(Self {
                    lane,
                    segment: index,
                });
            }
            index -= len;
        }
        Err(LOST)
    }

    pub(super) fn draws(self, slots: &mut [Lane], target: Target) -> Result<&mut Draws> {
        let lane = slots.get_mut(self.lane).ok_or(LOST)?;
        let batch = match self.segment {
            0 => &mut lane.first,
            n => lane.rest.get_mut(n - 1).ok_or(LOST)?,
        };
        if batch.target != target {
            return Err(LOST);
        }
        Ok(&mut batch.draws)
    }
}

impl Lane {
    pub(super) fn batches(&self) -> impl Iterator<Item = &Batch> + Clone {
        std::iter::once(&self.first).chain(&self.rest)
    }

    // A fresh segment owns its own commands and load operation. Its
    // predecessor already holds the permit, depth publication and every
    // destination lease. Reacquiring a lease here would conflict with it.
    pub(super) fn extend(
        slots: &mut [Self],
        index: usize,
        batch: Batch,
    ) -> Result<Option<Position>> {
        let at = Position::locate(slots, index)?;
        let lane = &mut slots[at.lane];
        let old = lane.batches().nth(at.segment).ok_or(LOST)?;
        if old.target != batch.target {
            return Err(LOST);
        }
        // Never publish the completion of another depth view, even if
        // two view descriptions refer to the same backing storage.
        let same_depth = match (&old.depth, &batch.depth) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                Arc::ptr_eq(&a.initialized, &b.initialized)
                    && a.offset == b.offset
                    && a.stride == b.stride
                    && a.format == b.format
                    && a.samples == b.samples
                    && a.size == b.size
            }
            _ => false,
        };
        if !same_depth {
            return Ok(None);
        }
        lane.rest.try_reserve_exact(1).map_err(|_| OUT_OF_MEMORY)?;
        lane.rest.push(batch);
        Ok(Some(Position {
            lane: at.lane,
            segment: lane.rest.len(),
        }))
    }

    // Acquire all resources before committing any packet. A failed
    // reservation leaves the existing streams ready for ordinary drain.
    pub(super) fn push(slots: &mut Vec<Self>, batch: Batch) -> Result<Option<Position>> {
        let acquire = || {
            acquire_writes(
                std::iter::once(&batch.color.buffer).chain(batch.depth.iter().map(|z| &z.buffer)),
            )
        };
        if slots.len() < 2 {
            slots.try_reserve_exact(1).map_err(|_| OUT_OF_MEMORY)?;
            let Ok(permit) = batch.device.reserve_stream() else {
                return Ok(None);
            };
            let Ok(write) = acquire() else {
                return Ok(None);
            };
            slots.push(Self {
                first: batch,
                rest: Vec::new(),
                permit,
                write,
                depth: Vec::new(),
            });
            Ok(Some(Position {
                lane: slots.len() - 1,
                segment: 0,
            }))
        } else {
            let slot = usize::from(slots[0].rest.len() > slots[1].rest.len());
            let lane = &mut slots[slot];
            lane.rest.try_reserve_exact(1).map_err(|_| OUT_OF_MEMORY)?;
            lane.write
                .try_reserve_exact(1 + usize::from(batch.depth.is_some()))
                .map_err(|_| OUT_OF_MEMORY)?;
            lane.depth
                .try_reserve_exact(usize::from(batch.depth.is_some()))
                .map_err(|_| OUT_OF_MEMORY)?;
            let Ok(mut write) = acquire() else {
                return Ok(None);
            };
            lane.write.append(&mut write);
            if let Some(z) = &batch.depth {
                lane.depth.push(z.initialized.clone());
            }
            lane.rest.push(batch);
            Ok(Some(Position {
                lane: slot,
                segment: lane.rest.len(),
            }))
        }
    }

    pub(super) fn submit(self, band_limit: Option<NonZeroU32>) -> Result<Pass> {
        // A single Outputs cannot describe all writers in a longer lane.
        // Force queue.prefix() to wait before allowing a later dependency.
        let outputs = self.rest.is_empty().then_some(self.first.target.outputs);
        let first_depth = self
            .first
            .depth
            .as_ref()
            .map(|p| (p.initialized.clone(), self.first.depth_publish()));
        let mut rest_depths: Vec<(Arc<DepthState>, DepthPublish)> = Vec::new();
        for b in &self.rest {
            if let Some(z) = &b.depth {
                let state = b.depth_publish();
                if let Some(slot) = rest_depths
                    .iter_mut()
                    .find(|(existing, _)| Arc::ptr_eq(existing, &z.initialized))
                {
                    slot.1 = state;
                } else {
                    rest_depths.push((z.initialized.clone(), state));
                }
            }
        }
        let write = self.write;
        drop(self.depth);
        let (token, done) = gpu_draw::Running::pair();
        self.permit
            .single_target()
            .start(
                TIMEOUT,
                try_group(
                    self.first,
                    self.rest,
                    Batch::encode,
                    move |first, rest| match band_limit {
                        Some(limit) => first.try_bands(rest, limit),
                        None => Ok(None),
                    },
                ),
                move |ok| {
                    if ok {
                        if let Some((z, state)) = first_depth {
                            z.publish(state);
                        }
                        for (z, state) in rest_depths {
                            z.publish(state);
                        }
                        for lease in write {
                            lease.complete();
                        }
                    } else {
                        drop(write);
                    }
                    done(ok);
                },
            )
            .map_err(|_| LOST)?;
        Ok(Pass {
            token,
            outputs,
            extra_outputs: SmallIds::new(),
            fence: None,
            write_slot: None,
            held_slot: None,
            worker: None,
            extra_held: SmallIds::new(),
            reads: SmallIds::new(),
            leases_transferred: false,
            deferred_write: false,
            held_deferred_steal: false,
            superseded: false,
        })
    }
}

// The first call takes no predecessor. Every continuation requires one.
// Retain the whole snapshot through the final fence, including prepared
// sampler charges. The progress service drops this step before publication.
fn try_group<T, F>(
    first: T,
    rest: Vec<T>,
    encode: impl Fn(&T) -> std::io::Result<F>,
    group: impl Fn(&T, &[T]) -> std::io::Result<Option<F>>,
) -> impl FnMut(Option<&F>) -> std::io::Result<Option<F>> {
    let mut cursor = Some(0);
    move |previous| {
        let Some(i) = cursor.take() else {
            return Err(std::io::Error::other("render lane already closed"));
        };
        if previous.is_some() != (i != 0) {
            return Err(std::io::Error::other("invalid render predecessor"));
        }
        // Only the initial, unsubmitted state can decline grouping.
        // A failure after a partial submit consumes this cursor forever.
        if i == 0
            && !rest.is_empty()
            && let Some(fence) = group(&first, &rest)?
        {
            cursor = Some(rest.len() + 1);
            return Ok(Some(fence));
        }
        let next = if i == 0 {
            Some(&first)
        } else {
            rest.get(i - 1)
        };
        let Some(next) = next else {
            return Ok(None);
        };
        let fence = encode(next)?;
        cursor = Some(i + 1);
        Ok(Some(fence))
    }
}

#[cfg(test)]
fn steps<T, F>(
    first: T,
    rest: Vec<T>,
    encode: impl Fn(&T) -> std::io::Result<F>,
) -> impl FnMut(Option<&F>) -> std::io::Result<Option<F>> {
    try_group(first, rest, encode, |_, _| Ok(None))
}

#[test]
fn growing_the_first_lane_shifts_the_flat_index_of_every_later_segment() {
    for counts in [[1, 1], [2, 1], [2, 2], [5, 3], [3, 8], [1, 31]] {
        let mut flat = 0;
        for (lane, n) in counts.into_iter().enumerate() {
            for segment in 0..n {
                let at = Position::from_lengths(counts.into_iter(), flat).unwrap();
                assert_eq!((at.lane, at.segment), (lane, segment));
                flat += 1;
            }
        }
        assert!(matches!(
            Position::from_lengths(counts.into_iter(), flat),
            Err(LOST)
        ));
    }
}

#[test]
fn a_new_segment_gets_a_load_clear_but_an_append_must_pay_for_both_triangles() {
    let mut f = Footprint::default();
    f.add(
        0,
        2 * g31_linux::MAX_PACKED_DRAWS - 1,
        2 * MAX_TRIANGLES - 2,
        0,
    );
    f.add(0, 1, 2, 0);
    assert!(f.fits());
    f.packets += 1;
    assert!(!f.fits());
    f.packets -= 1;
    f.triangles += 2;
    assert!(!f.fits());
    f.triangles -= 2;
    f.bytes = 2 * MAX_BYTES;
    assert!(f.fits());
    f.bytes += 1;
    assert!(!f.fits());
}

#[test]
fn a_join_commits_once_and_a_partial_failure_never_replays_the_originals() {
    use std::io;
    for outcome in [Ok(Some(17)), Err(io::ErrorKind::Interrupted)] {
        let attempts = Cell::new(0);
        let mut run = try_group(
            3,
            vec![4, 5],
            |_| panic!("replayed a submitted prefix"),
            |a, b| {
                assert_eq!((*a, b), (3, &[4, 5][..]));
                attempts.set(attempts.get() + 1);
                outcome.map_err(io::Error::from)
            },
        );
        assert_eq!(run(None).map_err(|e| e.kind()), outcome);
        if outcome.is_ok() {
            assert_eq!(run(Some(&17)).unwrap(), None);
        }
        assert!(run(Some(&17)).is_err());
        assert!(run(None).is_err());
        assert_eq!(attempts.get(), 1);
    }
    let mut fallback = try_group(3, vec![4, 5], |v| Ok(*v), |_, _| Ok(None));
    assert_eq!(fallback(None).unwrap(), Some(3));
    assert_eq!(fallback(Some(&3)).unwrap(), Some(4));
    assert_eq!(fallback(Some(&4)).unwrap(), Some(5));
    assert_eq!(fallback(Some(&5)).unwrap(), None);
}

#[test]
fn each_callback_advances_one_job_and_never_replays_a_failed_prefix() {
    use std::io;
    let mut good = steps(1, vec![3, 5], |v| Ok(*v));
    assert_eq!(good(None).unwrap(), Some(1));
    assert_eq!(good(Some(&1)).unwrap(), Some(3));
    assert_eq!(good(Some(&3)).unwrap(), Some(5));
    assert_eq!(good(Some(&5)).unwrap(), None);
    assert!(good(Some(&5)).is_err());

    let count = Cell::new(0);
    let mut failed = steps(1, vec![2, 3], |v| {
        count.set(count.get() + 1);
        if *v != 1 {
            return Err(io::ErrorKind::Interrupted.into());
        }
        Ok(*v)
    });
    assert_eq!(failed(None).unwrap(), Some(1));
    assert!(failed(Some(&1)).is_err());
    assert!(failed(Some(&1)).is_err());
    assert_eq!(count.get(), 2);

    let mut missing = steps(2, vec![4], |v| Ok(*v));
    assert_eq!(missing(None).unwrap(), Some(2));
    assert!(missing(None).is_err());
    assert!(missing(Some(&2)).is_err());
    let mut unexpected = steps(1, vec![2], |v| Ok(*v));
    assert!(unexpected(Some(&0)).is_err());
}
