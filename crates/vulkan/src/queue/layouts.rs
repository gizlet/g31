//! The diagnostic family has one queue. Layout validation follows the
//! queue's submission order, including recursive secondary commands. A
//! failed preflight or admission never changes the next submit's inputs.
use super::*;
use crate::device::image::Binding;
use std::{
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
    sync::atomic::AtomicU8,
};
use vk::ImageLayout;

#[derive(Default)]
struct LayoutHasher(u64);

impl Hasher for LayoutHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type LayoutMap =
    HashMap<(usize, u32), (Arc<Binding>, ImageLayout), BuildHasherDefault<LayoutHasher>>;

pub(super) struct Transition {
    image: Weak<Binding>,
    part: u32,
    before: Option<ImageLayout>,
    after: Option<ImageLayout>,
}
impl Transition {
    pub(super) fn new(
        image: &Arc<Binding>,
        part: u32,
        before: Option<ImageLayout>,
        after: Option<ImageLayout>,
    ) -> Self {
        let (image, part) = image.place(part);
        Self {
            image: Arc::downgrade(&image),
            part,
            before,
            after,
        }
    }
    pub(super) fn resolve(&self) -> Result<Arc<Binding>> {
        self.image
            .upgrade()
            .filter(|image| image.live())
            .ok_or(Error::StaleObject)
    }
}

#[derive(Default)]
pub(super) struct Pending {
    images: LayoutMap,
    deferred: bool,
}
impl Pending {
    pub(super) fn wait(&mut self, t: &Transition) -> Result<()> {
        self.deferred |= t.after.is_some();
        self.apply(t)
    }
    pub(super) fn apply(&mut self, t: &Transition) -> Result<()> {
        let id = (t.image.as_ptr() as usize, t.part);
        if let Some((image, layout)) = self.images.get_mut(&id) {
            if !image.live() {
                return Err(Error::StaleObject);
            }
            match &image.acquired {
                Some(flag) if !flag.load(Ordering::Acquire) => return Err(Error::InvalidSync),
                None if t.before == Some(ImageLayout::PRESENT_SRC_KHR)
                    || t.after == Some(ImageLayout::PRESENT_SRC_KHR) =>
                {
                    return Err(Error::InvalidSync);
                }
                _ => (),
            }
            if t.before.is_some_and(|old| old != *layout) {
                return Err(Error::InvalidSync);
            }
            if let Some(next) = t.after {
                *layout = next;
            }
            return Ok(());
        }
        let image = t.resolve()?;
        self.apply_image(image, t.part, t.before, t.after)
    }
    pub(super) fn apply_ref(
        &mut self,
        image: &Arc<Binding>,
        part: u32,
        before: Option<ImageLayout>,
        after: Option<ImageLayout>,
    ) -> Result<()> {
        debug_assert_eq!(image.place(part).1, part);
        // Fast hit path: avoid cloning/dropping `Arc<Binding>` and calling
        // `try_reserve` when `(image, part)` is already tracked in this batch.
        let id = (Arc::as_ptr(image) as usize, part);
        if let Some((_, layout)) = self.images.get_mut(&id) {
            match &image.acquired {
                Some(flag) if !flag.load(Ordering::Acquire) => return Err(Error::InvalidSync),
                None if before == Some(ImageLayout::PRESENT_SRC_KHR)
                    || after == Some(ImageLayout::PRESENT_SRC_KHR) =>
                {
                    return Err(Error::InvalidSync);
                }
                _ => (),
            }
            if before.is_some_and(|old| old != *layout) {
                return Err(Error::InvalidSync);
            }
            if let Some(next) = after {
                *layout = next;
            }
            return Ok(());
        }
        self.apply_image(Arc::clone(image), part, before, after)
    }
    fn apply_image(
        &mut self,
        image: Arc<Binding>,
        part: u32,
        before: Option<ImageLayout>,
        after: Option<ImageLayout>,
    ) -> Result<()> {
        // Validate ownership at submit, never at recording: a reusable
        // command buffer may be recorded before acquiring the image.
        match &image.acquired {
            Some(flag) if !flag.load(Ordering::Acquire) => return Err(Error::InvalidSync),
            None if before == Some(ImageLayout::PRESENT_SRC_KHR)
                || after == Some(ImageLayout::PRESENT_SRC_KHR) =>
            {
                return Err(Error::InvalidSync);
            }
            _ => (),
        }
        let id = (Arc::as_ptr(&image) as usize, part);
        self.images.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        // The strong reference in each entry prevents pointer reuse.
        let (_, layout) = match self.images.entry(id) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let (value, pending) = image.projected.read(&image, part)?;
                self.deferred |= pending;
                e.insert((image, value))
            }
        };
        if before.is_some_and(|old| old != *layout) {
            return Err(Error::InvalidSync);
        }
        if let Some(next) = after {
            *layout = next
        }
        Ok(())
    }
    pub(super) fn publish(self) {
        for ((_, part), (image, layout)) in self.images {
            // The parts are immutable and the entry pins the binding.
            *image
                .layout_at(part)
                .expect("validated part")
                .lock()
                .unwrap() = layout;
        }
    }
}

// A queued present or another submit must see an accepted wait's layout.
// The ordinary layout cell still holds the previous value while the wait is
// blocked. No strong edge from a binding leads back to the command stream.
const RESERVED: u8 = 0;
const ADMITTED: u8 = 1;
const CANCELLED: u8 = 2;

pub(super) struct Admission {
    state: AtomicU8,
    cancel: g31_execution::Cancellation,
}
impl Admission {
    pub(super) fn admit(&self) {
        let _ =
            self.state
                .compare_exchange(RESERVED, ADMITTED, Ordering::AcqRel, Ordering::Acquire);
    }
    fn visible(&self) -> bool {
        // Cancellation wakes waiters before dropping queued jobs. Do not
        // expose a cancelled projection in that interval, including to WSI.
        self.state.load(Ordering::Acquire) == ADMITTED && self.cancel.check().is_ok()
    }
}
struct Entry {
    part: u32,
    value: ImageLayout,
    ticket: Arc<Admission>,
}
#[derive(Default)]
pub(crate) struct Projections(Mutex<Vec<Entry>>);
impl Projections {
    pub(crate) fn read(&self, image: &Binding, part: u32) -> Result<(ImageLayout, bool)> {
        let rows = self.0.lock().unwrap();
        if let Some(row) = rows
            .iter()
            .rev()
            .find(|r| r.part == part && r.ticket.visible())
        {
            return Ok((row.value, true));
        }
        Ok((
            *image
                .layout_at(part)
                .ok_or(Error::InvalidRange)?
                .lock()
                .unwrap(),
            false,
        ))
    }
}

struct Update {
    image: Arc<Binding>,
    part: u32,
    value: ImageLayout,
}

pub(super) struct Commit {
    ticket: Arc<Admission>,
    updates: Vec<Update>,
}

impl Pending {
    pub(super) fn reserve(
        &mut self,
        cancel: &g31_execution::Cancellation,
    ) -> Result<Option<Commit>> {
        if !self.deferred {
            return Ok(None);
        }
        let mut updates = Vec::new();
        updates
            .try_reserve_exact(self.images.len())
            .map_err(|_| Error::OutOfMemory)?;
        for ((_, part), (image, value)) in self.images.drain() {
            updates.push(Update { image, part, value });
        }
        // Group parts by their pinned image. Acquire each projection lock
        // exactly once, in the same deterministic order for every batch.
        updates.sort_unstable_by_key(|u| (Arc::as_ptr(&u.image).addr(), u.part));
        let commit = Commit {
            ticket: Arc::new(Admission {
                state: AtomicU8::new(RESERVED),
                cancel: cancel.clone(),
            }),
            updates,
        };
        for group in commit.groups() {
            let mut rows = group[0].image.projected.0.lock().unwrap();
            rows.try_reserve(group.len())
                .map_err(|_| Error::OutOfMemory)?;
            rows.extend(group.iter().map(|u| Entry {
                part: u.part,
                value: u.value,
                ticket: commit.ticket.clone(),
            }));
        }
        Ok(Some(commit))
    }
}

fn attempt<T>(lock: &Mutex<T>) -> Result<Option<std::sync::MutexGuard<'_, T>>> {
    use std::sync::TryLockError;
    match lock.try_lock() {
        Ok(g) => Ok(Some(g)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Poisoned(_)) => Err(Error::DeviceLost),
    }
}

impl Commit {
    pub(super) fn admission(&self) -> Arc<Admission> {
        self.ticket.clone()
    }
    fn groups(&self) -> impl Iterator<Item = &[Update]> {
        self.updates
            .chunk_by(|a, b| Arc::ptr_eq(&a.image, &b.image))
    }
    pub(super) fn try_finish(&mut self) -> Result<bool> {
        self.ticket.cancel.check()?;
        match self.ticket.state.load(Ordering::Acquire) {
            RESERVED => return Ok(false),
            ADMITTED => (),
            _ => return Err(Error::DeviceLost),
        }
        let mut projections = Vec::new();
        let mut cells = Vec::new();
        projections
            .try_reserve_exact(self.groups().count())
            .map_err(|_| Error::OutOfMemory)?;
        cells
            .try_reserve_exact(self.updates.len())
            .map_err(|_| Error::OutOfMemory)?;
        for group in self.groups() {
            let image = &group[0].image;
            let Some(rows) = attempt(&image.projected.0)? else {
                return Ok(false);
            };
            for edit in group {
                // A presentation may already own a WSI image. Acquisition
                // was validated at admission, not again at retirement.
                if rows
                    .iter()
                    .find(|r| r.part == edit.part)
                    .is_none_or(|r| !Arc::ptr_eq(&r.ticket, &self.ticket))
                {
                    return Err(Error::DeviceLost);
                }
                let Some(cell) = attempt(image.layout_at(edit.part).ok_or(Error::InvalidRange)?)?
                else {
                    return Ok(false);
                };
                cells.push((cell, edit.value));
            }
            projections.push(rows);
        }
        // No blocking lock is acquired while any projection is held.
        // All destinations stay locked until the last one has been
        // updated. Cancellation and these stores share one publication gate.
        if !self.ticket.cancel.publish(&mut cells)? {
            return Ok(false);
        }
        for rows in &mut projections {
            rows.retain(|r| !Arc::ptr_eq(&r.ticket, &self.ticket));
        }
        drop(cells);
        drop(projections);
        self.updates.clear();
        Ok(true)
    }
}

impl Drop for Commit {
    fn drop(&mut self) {
        if self.updates.is_empty() {
            return;
        }
        self.ticket.state.store(CANCELLED, Ordering::Release);
        for group in self.groups() {
            let mut rows = group[0].image.projected.0.lock().unwrap();
            // A later wait cannot inherit a projection that never ran.
            for edit in group {
                if let Some(i) = rows
                    .iter()
                    .position(|r| r.part == edit.part && Arc::ptr_eq(&r.ticket, &self.ticket))
                {
                    for r in rows[i..].iter().filter(|r| r.part == edit.part) {
                        r.ticket.state.store(CANCELLED, Ordering::Release);
                    }
                }
            }
            rows.retain(|r| !Arc::ptr_eq(&r.ticket, &self.ticket));
        }
    }
}
