//! Immutable shared recording. The front end owns typed opcodes, while this
//! layer captures uploads, descriptor references, resource accesses and
//! private scratch. A replay never patches the command block itself.

use crate::{Access, Device, Error, Hazard, Poll, Snapshot, Submit, Ticket};
use std::{ops::Range, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub set: u32,
    pub binding: u32,
    pub element: u32,
}

#[derive(Debug)]
enum Source {
    Captured(Snapshot),
    Late(Descriptor),
}

#[derive(Debug)]
struct View {
    source: Source,
    range: Range<usize>,
}

/// An index into the binding table owned by the recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewId(usize);

#[derive(Debug)]
struct Record<C> {
    op: C,
    accesses: Range<usize>,
}

#[derive(Debug)]
pub struct Recorder<C> {
    ops: Vec<Record<C>>,
    accesses: Vec<Access>,
    views: Vec<View>,
    scratch: usize,
    limit: usize,
    device_addresses: bool,
}

impl<C> Recorder<C> {
    /// max_scratch bounds the size of one active instance. The progress
    /// service further bounds how many instances can be active at once.
    pub fn new(max_scratch: usize) -> Self {
        Self {
            ops: Vec::new(),
            accesses: Vec::new(),
            views: Vec::new(),
            scratch: 0,
            limit: max_scratch,
            device_addresses: false,
        }
    }

    /// Record the offset by value and the exact version by reference.
    pub fn capture(&mut self, snapshot: Snapshot, range: Range<usize>) -> Result<ViewId, Error> {
        if range.end > snapshot.bytes().len() {
            return Err(Error::InvalidRange);
        }
        self.view(Source::Captured(snapshot), range)
    }

    /// Only for descriptors whose rules allow resolution after recording.
    pub fn late(&mut self, descriptor: Descriptor, range: Range<usize>) -> Result<ViewId, Error> {
        self.view(Source::Late(descriptor), range)
    }

    fn view(&mut self, source: Source, range: Range<usize>) -> Result<ViewId, Error> {
        if range.is_empty() {
            return Err(Error::InvalidRange);
        }
        self.views.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        let id = ViewId(self.views.len());
        self.views.push(View { source, range });
        Ok(id)
    }

    pub fn uses_device_addresses(&mut self) {
        self.device_addresses = true;
    }

    /// Offsets are relative to the instance's private scratch arena.
    pub fn scratch(&mut self, size: usize, align: usize) -> Result<Range<usize>, Error> {
        if !align.is_power_of_two() {
            return Err(Error::InvalidAlignment);
        }
        if size == 0 {
            return Err(Error::InvalidRange);
        }
        let begin = self
            .scratch
            .checked_next_multiple_of(align)
            .ok_or(Error::InvalidRange)?;
        let end = begin.checked_add(size).ok_or(Error::InvalidRange)?;
        if end > self.limit {
            return Err(Error::BudgetExceeded);
        }
        self.scratch = end;
        Ok(begin..end)
    }

    pub fn record(&mut self, op: C, accesses: &[Access]) -> Result<(), Error> {
        for a in accesses {
            a.validate()?;
        }
        self.ops.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        self.accesses
            .try_reserve(accesses.len())
            .map_err(|_| Error::OutOfMemory)?;
        let start = self.accesses.len();
        self.accesses.extend_from_slice(accesses);
        self.ops.push(Record {
            op,
            accesses: start..self.accesses.len(),
        });
        Ok(())
    }

    pub fn seal(self) -> Commands<C> {
        Commands(Arc::new(self))
    }
}

#[derive(Debug)]
pub struct Commands<C>(Arc<Recorder<C>>);

impl<C> Clone for Commands<C> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<C> Commands<C> {
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&C, &[Access])> {
        self.0
            .ops
            .iter()
            .map(|record| (&record.op, &self.0.accesses[record.accesses.clone()]))
    }

    pub fn uses_device_addresses(&self) -> bool {
        self.0.device_addresses
    }

    /// Resolve all late references against one descriptor-table snapshot.
    /// Keep this lightweight object pending until its waits have been met.
    pub fn resolve(
        &self,
        mut lookup: impl FnMut(Descriptor) -> Result<Snapshot, Error>,
    ) -> Result<Resolved<C>, Error> {
        let mut versions = Vec::new();
        versions
            .try_reserve_exact(self.0.views.len())
            .map_err(|_| Error::OutOfMemory)?;
        for view in &self.0.views {
            let snapshot = match &view.source {
                Source::Captured(s) => s.clone(),
                Source::Late(d) => lookup(*d)?,
            };
            if view.range.end > snapshot.bytes().len() {
                return Err(Error::InvalidRange);
            }
            versions.push(snapshot);
        }
        Ok(Resolved {
            commands: self.clone(),
            versions,
        })
    }

    /// Enumerate conflicts for a command being prepared against its known
    /// predecessors, preserving the exact source and destination scopes.
    pub fn dependencies(
        &self,
        index: usize,
    ) -> Result<impl Iterator<Item = (usize, &Access, &Access, Hazard)>, Error> {
        let target = self.0.ops.get(index).ok_or(Error::InvalidRange)?;
        let accesses = &self.0.accesses[target.accesses.clone()];
        Ok(self
            .iter()
            .take(index)
            .enumerate()
            .flat_map(move |(n, (_, prev))| {
                prev.iter().flat_map(move |src| {
                    accesses.iter().filter_map(move |dst| {
                        let hazard = src.before(dst);
                        (hazard.execution || hazard.implicit_reservation)
                            .then_some((n, src, dst, hazard))
                    })
                })
            }))
    }
}

#[derive(Debug)]
pub struct Resolved<C> {
    commands: Commands<C>,
    versions: Vec<Snapshot>,
}

impl<C> Resolved<C> {
    pub fn instantiate(self) -> Result<Instance<C>, Error> {
        let size = self.commands.0.scratch;
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(size)
            .map_err(|_| Error::OutOfMemory)?;
        scratch.resize(size, 0);
        Ok(Instance {
            resolved: self,
            scratch,
        })
    }
}

impl<C: Send + Sync + 'static> Resolved<C> {
    /// The callback submits work and returns a nonblocking completion query.
    /// Preserve all references even if the application frees its command pool.
    pub fn submit(
        self,
        device: &Device,
        submit: Submit,
        encode: impl FnOnce(&mut Instance<C>) -> Result<Poll, Error> + Send + 'static,
    ) -> Result<Ticket, Error> {
        device.submit(submit, move || {
            let mut instance = self.instantiate()?;
            let mut poll = encode(&mut instance)?;
            Ok(Box::new(move || {
                let _keep_alive = &instance;
                poll()
            }))
        })
    }
}

#[derive(Debug)]
pub struct Instance<C> {
    resolved: Resolved<C>,
    scratch: Vec<u8>,
}

impl<C> Instance<C> {
    pub fn commands(&self) -> &Commands<C> {
        &self.resolved.commands
    }
    pub fn scratch(&mut self) -> &mut [u8] {
        &mut self.scratch
    }
    pub fn view(&self, id: ViewId) -> Result<&[u8], Error> {
        let range = &self
            .commands()
            .0
            .views
            .get(id.0)
            .ok_or(Error::InvalidRange)?
            .range;
        Ok(&self.resolved.versions[id.0].bytes()[range.clone()])
    }
}
