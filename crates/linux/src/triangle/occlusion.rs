//! A private counter per logical query generation. The report can span
//! multiple passes. Only a successful final JS0 fence permits CPU access.
use crate::{Buffer, Device, Fence, MemoryKind, RasterDraw, Render, Status, invalid};
use g31_bifrost::occlusion::{self, Counter};
use g31_execution::Mapping;
use places::Place;
pub(crate) use places::Places;
use std::{
    io,
    sync::{Arc, Mutex, MutexGuard, TryLockError, atomic::Ordering},
    time::Duration,
};

mod places;

const MAX_BYTES: usize = u64::BITS as usize * 8;
type Storage = [u8; MAX_BYTES];

#[derive(Debug, Default)]
enum State {
    #[default]
    Empty,
    Submitted(Fence),
    Failed,
}

#[derive(Debug)]
struct Report {
    owner: Arc<Render>,
    places: Arc<Places>,
    place: Place,
    counter: Counter,
    state: Mutex<State>,
}

impl Drop for Report {
    fn drop(&mut self) {
        let last = self.state.get_mut().map(std::mem::take);
        let last = last.unwrap_or(State::Failed);
        self.places.give(self.place.clone(), last);
    }
}

/// One per-core accumulator, shared by clones. Only application draws
/// belonging to this generation may reference it.
#[derive(Clone, Debug)]
pub struct Occlusion(Arc<Report>);

impl Device {
    /// Allocate and clear all physical core slots, including holes.
    pub fn occlusion(&self) -> io::Result<Occlusion> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        let bytes = occlusion::bytes(self.info().shader_present).map_err(io::Error::other)?;
        let allocate = |bytes| self.allocate(bytes, MemoryKind::Data);
        let place = self.1.counters.take(bytes, allocate)?;
        Occlusion::initialize(self, place, Place::write)
    }
}

impl Occlusion {
    fn initialize(
        device: &Device,
        place: Place,
        write: impl FnOnce(&Place, &[u8]) -> io::Result<()>,
    ) -> io::Result<Self> {
        let counter =
            Counter::new(place.gpu(), device.info().shader_present).map_err(io::Error::other)?;
        if place.slab.file_id() != device.id()
            || !place.slab.address_data()
            || place.slab.is_imported()
            || place.slab.size() < place.offset + counter.bytes()
        {
            return Err(invalid("invalid occlusion report storage"));
        }
        write(&place, &[0; MAX_BYTES][..counter.bytes() as usize])?;
        Ok(Self(Arc::new(Report {
            owner: device.0.clone(),
            places: device.1.counters.clone(),
            place,
            counter,
            state: Mutex::new(State::Empty),
        })))
    }

    /// Where the GPU counts.
    pub fn address(&self) -> u64 {
        self.0.counter.gpu()
    }

    pub(crate) fn check(&self, device: &Device) -> io::Result<()> {
        if !Arc::ptr_eq(&self.0.owner, &device.0) || device.id() != self.0.place.slab.file_id() {
            return Err(invalid("foreign occlusion report"));
        }
        self.0.acquire()?.prior()?;
        Ok(())
    }

    /// A query with no submitted raster work returns NotFound. A live
    /// submission returns WouldBlock. All other failures are terminal.
    pub fn read(&self) -> io::Result<u64> {
        self.read_with(Place::read)
    }

    /// Wait until the GPU has counted for everything that was submitted. This
    /// tells nothing about the result.
    pub fn wait(&self, timeout: Duration) -> io::Result<()> {
        let fence = match &*self.0.acquire()? {
            State::Submitted(fence) => fence.clone(),
            State::Empty | State::Failed => return Ok(()),
        };
        match fence.wait(timeout) {
            Err(e) if e.kind() == io::ErrorKind::TimedOut => Err(e),
            _ => Ok(()),
        }
    }

    fn read_with(&self, read: impl FnOnce(&Place, &mut [u8]) -> io::Result<()>) -> io::Result<u64> {
        let r = &self.0;
        let mut state = r.acquire()?;
        match &*state {
            State::Empty => return Err(io::ErrorKind::NotFound.into()),
            State::Submitted(f) => match f.status() {
                Status::Success => (),
                Status::Active => return Err(io::ErrorKind::WouldBlock.into()),
                Status::Failed(_) | Status::Unknown => {
                    return Err(io::Error::other("failed occlusion fence"));
                }
            },
            State::Failed => return Err(io::Error::other("failed occlusion generation")),
        }
        // Keep this generation stable from the fence observation through the
        // complete per-core sum.
        let mut storage: Storage = [0; MAX_BYTES];
        let bytes = &mut storage[..r.counter.bytes() as usize];
        let result = read(&r.place, bytes)
            .and_then(|_| r.live())
            .and_then(|_| r.counter.sum(bytes).map_err(io::Error::other));
        if result.is_err() {
            *state = State::Failed;
        }
        result.map_err(io::Error::other)
    }
}

impl Report {
    fn live(&self) -> io::Result<()> {
        if self.owner.lost.load(Ordering::Acquire) {
            Err(io::Error::from_raw_os_error(libc::ENODEV))
        } else {
            Ok(())
        }
    }
    fn acquire(&self) -> io::Result<MutexGuard<'_, State>> {
        self.live()?;
        self.state.try_lock().map_err(|e| match e {
            TryLockError::WouldBlock => io::ErrorKind::WouldBlock.into(),
            TryLockError::Poisoned(_) => io::Error::other("interrupted occlusion generation"),
        })
    }
}

impl State {
    fn prior(&self) -> io::Result<Option<&Fence>> {
        match self {
            Self::Empty => Ok(None),
            Self::Submitted(f) if matches!(f.status(), Status::Success | Status::Active) => {
                Ok(Some(f))
            }
            Self::Submitted(_) | Self::Failed => Err(io::Error::other("failed occlusion query")),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Binding {
    pub mapping: Mapping,
    pub counter: Counter,
}

impl Binding {
    /// Where the counter lies in its buffer.
    fn offset(&self) -> Option<u64> {
        let offset = self.counter.gpu().checked_sub(self.mapping.gpu_va)?;
        let end = offset.checked_add(self.counter.bytes())?;
        (end <= self.mapping.size).then_some(offset)
    }
}

/// The slot table freezes exact descriptor destinations. Each report is there
/// once, in the order of the addresses, and so are the buffers they lie in.
#[derive(Default)]
pub(crate) struct Batch<'a> {
    slots: Vec<Option<Binding>>,
    reports: Vec<&'a Report>,
    buffers: Vec<&'a Buffer>,
}
impl RasterDraw<'_> {
    pub(in crate::triangle) fn check_query(&self, device: &Device) -> io::Result<()> {
        if let Some(query) = self.occlusion {
            if self.draw.program.restores_depth() || self.texture.is_some_and(|t| t.attachment_load)
            {
                return Err(invalid("attachment restore cannot count samples"));
            }
            query.check(device)?;
        }
        Ok(())
    }
}

impl<'a> Batch<'a> {
    pub fn capture(device: &Device, draws: &[RasterDraw<'a>]) -> io::Result<Self> {
        let mut batch = Self::default();
        if draws.iter().all(|d| d.occlusion.is_none()) {
            return Ok(batch);
        }
        batch
            .slots
            .try_reserve_exact(draws.len())
            .map_err(io::Error::other)?;
        batch
            .reports
            .try_reserve_exact(draws.len())
            .map_err(io::Error::other)?;
        for draw in draws {
            let Some(q) = draw.occlusion else {
                batch.slots.push(None);
                continue;
            };
            draw.check_query(device)?;
            let report = q.0.as_ref();
            batch.slots.push(Some(Binding {
                mapping: report.place.slab.mapping(),
                counter: report.counter,
            }));
            batch.reports.push(report);
        }
        batch.distinct()
    }
    /// The reports of a pass whose draws have the addresses already.
    pub fn of(device: &Device, queries: &[&'a Occlusion]) -> io::Result<Self> {
        let mut batch = Self::default();
        for query in queries {
            query.check(device)?;
            batch.reports.push(query.0.as_ref());
        }
        batch.distinct()
    }
    pub fn is_empty(&self) -> bool {
        self.reports.is_empty()
    }
    fn distinct(mut self) -> io::Result<Self> {
        self.reports.sort_unstable_by_key(|r| r.counter.gpu());
        self.reports.dedup_by(|a, b| std::ptr::eq(*a, *b));
        let mut pairs = self.reports.windows(2);
        if pairs.any(|pair| pair[1].counter.gpu() < pair[0].counter.gpu() + pair[0].counter.bytes())
        {
            return Err(invalid("aliased occlusion generations"));
        }
        self.buffers = self.reports.iter().map(|r| &r.place.slab).collect();
        self.buffers.dedup_by_key(|slab| slab.handle());
        Ok(self)
    }
    /// Whether one of them counts at this address.
    pub fn counts_at(&self, address: u64) -> bool {
        let at = |r: &&Report| r.counter.gpu();
        self.reports.binary_search_by_key(&address, at).is_ok()
    }
    pub fn at(&self, i: usize) -> Option<&Binding> {
        self.slots.get(i)?.as_ref()
    }
    pub fn buffers(&self) -> impl ExactSizeIterator<Item = &'a Buffer> + '_ {
        self.buffers.iter().copied()
    }

    /// Acquire only private report locks in the order of their addresses. No
    /// retirement callback takes these locks, and no GPU wait occurs while held.
    pub fn begin(&self) -> io::Result<Claims<'_>> {
        let mut states = Vec::new();
        states
            .try_reserve_exact(self.reports.len())
            .map_err(io::Error::other)?;
        for r in &self.reports {
            let state = r.acquire()?;
            state.prior()?;
            states.push(state);
        }
        Ok(Claims { states })
    }
}

pub(crate) struct Claims<'a> {
    states: Vec<MutexGuard<'a, State>>,
}

impl Claims<'_> {
    pub fn dependencies<'a>(
        &'a self,
        inputs: &[&'a Fence],
        out: &mut Vec<&'a Fence>,
    ) -> io::Result<()> {
        out.try_reserve_exact(inputs.len() + self.states.len())
            .map_err(io::Error::other)?;
        out.extend_from_slice(inputs);
        for state in &self.states {
            if let Some(f) = state.prior()? {
                out.push(f);
            }
        }
        Ok(())
    }
    pub fn publish(mut self, finish: &Fence) {
        for mut state in self.states.drain(..) {
            *state = State::Submitted(finish.clone());
        }
    }
}

impl Drop for Claims<'_> {
    fn drop(&mut self) {
        // Once a batch has begun, a partial enqueue must not expose any
        // preceding prefix of the query as if the latest work succeeded.
        for state in &mut self.states {
            **state = State::Failed;
        }
    }
}

// The same query may occur in several disjoint runs of the same batch.
// Its backing allocation must never serve another role in either slot.
pub(super) fn validate_roles(
    records: &[super::Record<'_>],
    fixed: [Mapping; 5],
    mrt: Option<&super::mrt::Frame>,
    depth: Option<super::raster::DepthInfo>,
) -> io::Result<()> {
    let mut reports = std::collections::HashMap::new();
    for binding in records.iter().filter_map(|r| r.counter) {
        let m = binding.mapping;
        if m.bda || m.generation == 0 || binding.offset().is_none() {
            return Err(invalid("invalid occlusion mapping"));
        }
        if let Some(known) = reports.get(&m.reservation) {
            if known != &m {
                return Err(invalid("aliased occlusion report"));
            }
        } else {
            reports.try_reserve(1).map_err(io::Error::other)?;
            reports.insert(m.reservation, m);
        }
    }
    if reports.is_empty() {
        return Ok(());
    }
    let shared = |m: Mapping| reports.contains_key(&m.reservation);
    if fixed.into_iter().any(shared)
        || depth.is_some_and(|p| shared(p.mapping))
        || mrt.is_some_and(|f| f.slots.iter().flatten().any(|p| shared(p.mapping)))
        || records.iter().any(|r| {
            r.fetch.is_some_and(|p| shared(p.mapping))
                || r.polygon.is_some_and(|p| shared(p.mapping))
                || r.indirect.is_some_and(|(m, _)| shared(m))
                || r.textures()
                    .any(|v| shared(v.mapping) || v.separate_storage().is_some_and(shared))
        })
    {
        return Err(invalid("occlusion report aliases graphics storage"));
    }
    Ok(())
}

pub(super) fn attach(
    record: &super::Record<'_>,
    space: &mut g31_execution::AddressSpace,
    first: &mut g31_execution::Chain,
    second: &mut g31_execution::Chain,
    tiler: g31_execution::Address,
    arena: g31_execution::Address,
) -> io::Result<()> {
    occlusion::validate(record.geometry, record.counter.map(|b| b.counter))
        .map_err(io::Error::other)?;
    if let Some(binding) = record.counter {
        let bo = space.insert(binding.mapping).map_err(io::Error::other)?;
        let offset = binding
            .offset()
            .ok_or_else(|| invalid("invalid occlusion mapping"))?;
        let target = g31_execution::Address::new(bo, offset, binding.counter.bytes());
        first.reference(
            tiler,
            target,
            super::ptr(record.geometry, occlusion::POINTER),
        );
        second.indirect(arena, target);
    }
    Ok(())
}

#[cfg(test)]
impl Occlusion {
    pub(crate) fn inert(device: &Device, handle: u32) -> Self {
        // The standalone graph fixtures use low integers for their
        // synthetic handles and reservations. Keep these domains disjoint
        // even when this test is the only one in the process.
        while crate::next_id().unwrap() <= 64 {}
        let place = Place {
            slab: Buffer::retirement_fixture_at(device, handle),
            offset: 0,
        };
        Self::initialize(device, place, |_, bytes| {
            assert_eq!(bytes.len(), device.info().shader_span() as usize * 8);
            assert!(bytes.iter().all(|b| *b == 0));
            Ok(())
        })
        .unwrap()
    }
}
#[cfg(test)]
mod tests;
