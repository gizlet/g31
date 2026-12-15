//! CPU-visible upload storage. A binding points at a logical object. An
//! immutable snapshot pins one version of the bytes until its final user
//! (recording, submission, display or external client) releases it.

use crate::Error;
use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Expand to non-coherent atom boundaries without crossing the allocation end.
pub fn atom_range(range: Range<usize>, atom: usize, size: usize) -> Result<Range<usize>, Error> {
    if !atom.is_power_of_two() {
        return Err(Error::InvalidAlignment);
    }
    if range.is_empty() || range.end > size {
        return Err(Error::InvalidRange);
    }
    let end = range.end.checked_next_multiple_of(atom).unwrap_or(size);
    Ok((range.start & !(atom - 1))..end.min(size))
}

#[derive(Debug)]
struct Budget {
    limit: usize,
    used: AtomicUsize,
    peak: AtomicUsize,
}

#[derive(Debug)]
struct Storage {
    bytes: Vec<u8>,
    budget: Arc<Budget>,
    charged: usize,
}

impl Storage {
    fn new(budget: &Arc<Budget>, size: usize) -> Result<Self, Error> {
        if size == 0 {
            return Err(Error::InvalidRange);
        }
        let prior = budget
            .used
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                n.checked_add(size).filter(|&total| total <= budget.limit)
            })
            .map_err(|_| Error::BudgetExceeded)?;
        let mut result = Self {
            bytes: Vec::new(),
            budget: budget.clone(),
            charged: size,
        };
        result
            .bytes
            .try_reserve_exact(size)
            .map_err(|_| Error::OutOfMemory)?;
        budget.peak.fetch_max(prior + size, Ordering::Relaxed);
        Ok(result)
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.charged, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferId {
    pub name: u32,
    pub generation: u64,
}

#[derive(Debug, Clone)]
pub struct Snapshot {
    id: BufferId,
    version: u64,
    storage: Arc<Storage>,
}

impl Snapshot {
    pub fn id(&self) -> BufferId {
        self.id
    }
    pub fn version(&self) -> u64 {
        self.version
    }
    pub fn bytes(&self) -> &[u8] {
        &self.storage.bytes
    }
    pub fn same_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
    }
}

/// Keep this in a VAO or binding table. A deleted name can be reused without
/// changing the object retained here. A draw captures the current snapshot.
#[derive(Clone, Debug)]
pub struct Binding(Arc<Mutex<Snapshot>>);

impl Binding {
    pub fn snapshot(&self) -> Snapshot {
        self.0.lock().unwrap().clone()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Update {
    InPlace,
    Renamed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadStats {
    pub live: usize,
    pub peak: usize,
    pub renamed: u64,
    pub preserved_bytes: u64,
    pub blocked: u64,
}

/// Use one bounded pool per allocation class. Backpressure is reported to the
/// caller, which can flush or wait for retirement *outside* the binding lock.
#[derive(Debug)]
pub struct Buffers {
    names: BTreeMap<u32, (Binding, bool)>,
    budget: Arc<Budget>,
    generation: u64,
    stats: UploadStats,
}

impl Buffers {
    pub fn new(limit: usize) -> Self {
        Self {
            names: BTreeMap::new(),
            budget: Arc::new(Budget {
                limit,
                used: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
            }),
            generation: 0,
            stats: UploadStats::default(),
        }
    }

    /// Set stable_storage for exported or persistently mapped bytes.
    pub fn create(
        &mut self,
        name: u32,
        data: &[u8],
        stable_storage: bool,
    ) -> Result<Binding, Error> {
        if name == 0 || self.names.contains_key(&name) {
            return Err(Error::MappingConflict);
        }
        let generation = self.generation.checked_add(1).ok_or(Error::OutOfMemory)?;
        let mut storage = Storage::new(&self.budget, data.len())?;
        storage.bytes.extend_from_slice(data);
        let binding = Binding(Arc::new(Mutex::new(Snapshot {
            id: BufferId { name, generation },
            version: 1,
            storage: Arc::new(storage),
        })));
        self.names.insert(name, (binding.clone(), stable_storage));
        self.generation = generation;
        Ok(binding)
    }

    pub fn bind(&self, name: u32) -> Result<Binding, Error> {
        self.names
            .get(&name)
            .map(|(b, _)| b.clone())
            .ok_or(Error::StaleObject)
    }

    pub fn delete(&mut self, name: u32) -> Result<(), Error> {
        self.names
            .remove(&name)
            .map(|_| ())
            .ok_or(Error::StaleObject)
    }

    pub fn stats(&self) -> UploadStats {
        UploadStats {
            live: self.budget.used.load(Ordering::Relaxed),
            peak: self.budget.peak.load(Ordering::Relaxed),
            ..self.stats
        }
    }

    /// Capture the client's bytes before returning. On failure leave the
    /// published version unchanged, including the unmodified prefix and tail.
    pub fn update(&mut self, name: u32, offset: usize, data: &[u8]) -> Result<Update, Error> {
        let (binding, stable) = self.names.get(&name).ok_or(Error::StaleObject)?;
        let mut current = binding.0.lock().unwrap();
        let len = current.bytes().len();
        let end = offset
            .checked_add(data.len())
            .filter(|&end| end <= len)
            .ok_or(Error::InvalidRange)?;
        if data.is_empty() {
            return Ok(Update::InPlace);
        }
        let next = current.version.checked_add(1).ok_or(Error::OutOfMemory)?;
        let update = if let Some(storage) = Arc::get_mut(&mut current.storage) {
            storage.bytes[offset..end].copy_from_slice(data);
            Update::InPlace
        } else {
            if *stable {
                self.stats.blocked += 1;
                return Err(Error::Busy);
            }
            let mut new =
                Storage::new(&self.budget, len).inspect_err(|_| self.stats.blocked += 1)?;
            new.bytes.extend_from_slice(&current.bytes()[..offset]);
            new.bytes.extend_from_slice(data);
            new.bytes.extend_from_slice(&current.bytes()[end..]);
            current.storage = Arc::new(new);
            self.stats.renamed += 1;
            self.stats.preserved_bytes = self
                .stats
                .preserved_bytes
                .saturating_add((len - data.len()) as u64);
            Update::Renamed
        };
        current.version = next;
        Ok(update)
    }
}
