//! Several independent local framebuffer snapshots may share one logical
//! stream. The progress service requests the next step only after the
//! preceding physical fence and all of its audits succeeded.
use super::*;
use std::sync::atomic::AtomicBool;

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
            + size_of::<Arc<AtomicBool>>()
            + bytes
            + packets * size_of::<Option<Prepared>>()
            + (clears + 1) * size_of::<(usize, RectClear)>();
        self.packets += packets;
        self.triangles += triangles + 2 * clears;
    }

    fn fits(&self) -> bool {
        self.bytes <= 2 * MAX_BYTES
            && self.packets <= 2 * g31_linux::MAX_PACKED_DRAWS
            && self.triangles <= 2 * MAX_TRIANGLES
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
    depth: Vec<Arc<AtomicBool>>,
}

impl Lane {
    pub(super) fn batches(&self) -> impl Iterator<Item = &Batch> + Clone {
        std::iter::once(&self.first).chain(&self.rest)
    }

    pub(super) fn batches_mut(&mut self) -> impl Iterator<Item = &mut Batch> {
        std::iter::once(&mut self.first).chain(&mut self.rest)
    }

    // Acquire all resources before committing any packet. A failed
    // reservation leaves the existing streams ready for ordinary drain.
    pub(super) fn push(slots: &mut Vec<Self>, batch: Batch) -> Result<bool> {
        let acquire = || {
            acquire_writes(
                std::iter::once(&batch.color.buffer).chain(batch.depth.iter().map(|z| &z.buffer)),
            )
        };
        if slots.len() < 2 {
            slots.try_reserve_exact(1).map_err(|_| OUT_OF_MEMORY)?;
            let Ok(permit) = batch.device.reserve_stream() else {
                return Ok(false);
            };
            let Ok(write) = acquire() else {
                return Ok(false);
            };
            slots.push(Self {
                first: batch,
                rest: Vec::new(),
                permit,
                write,
                depth: Vec::new(),
            });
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
                return Ok(false);
            };
            lane.write.append(&mut write);
            if let Some(z) = &batch.depth {
                lane.depth.push(z.initialized.clone());
            }
            lane.rest.push(batch);
        }
        Ok(true)
    }

    pub(super) fn submit(self) -> Result<Pass> {
        // A single Outputs cannot describe all writers in a longer lane.
        // Force queue.prefix() to wait before allowing a later dependency.
        let outputs = self.rest.is_empty().then_some(self.first.target.outputs);
        let publish = publish_writes(self.first.depth.as_ref(), self.write);
        let (token, done) = gpu_draw::Running::pair();
        self.permit
            .single_target()
            .start(
                TIMEOUT,
                steps(self.first, self.rest, Batch::encode),
                move |ok| {
                    if ok {
                        for z in self.depth {
                            z.store(true, Ordering::Release);
                        }
                    }
                    publish(ok);
                    done(ok);
                },
            )
            .map_err(|_| LOST)?;
        Ok(Pass { token, outputs })
    }
}

// The first call takes no predecessor. Every continuation requires one.
// Retain the whole snapshot through the final fence, including prepared
// sampler charges. The progress service drops this step before publication.
fn steps<T, F>(
    first: T,
    rest: Vec<T>,
    encode: impl Fn(&T) -> std::io::Result<F>,
) -> impl FnMut(Option<&F>) -> std::io::Result<Option<F>> {
    let mut cursor = Some(0);
    move |previous| {
        let Some(i) = cursor.take() else {
            return Err(std::io::Error::other("render lane already closed"));
        };
        if previous.is_some() != (i != 0) {
            return Err(std::io::Error::other("invalid render predecessor"));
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
