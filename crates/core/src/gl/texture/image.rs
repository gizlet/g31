//! Image units are context state, independent of the active sampler unit.
//! Bind holds the object. Dispatch selects a particular immutable generation.
use super::*;
use crate::gl::{framebuffer, vertex};
use std::sync::OnceLock;
mod load;
mod texels;
pub(in crate::gl) use texels::{Texels, find, in_buffer, share};

pub(in crate::gl) const LIMIT: u32 = 8;
const READ_ONLY: u32 = 0x88b8;
const WRITE_ONLY: u32 = 0x88b9;
const READ_WRITE: u32 = 0x88ba;

#[derive(Clone)]
pub(super) struct Unit {
    slot: Option<Slot>,
    name: u32,
    level: i32,
    /// Whether shaders see all layers of the level, or only this one.
    layered: bool,
    layer: i32,
    access: u32,
    format: u32,
}
impl Default for Unit {
    fn default() -> Self {
        Self {
            slot: None,
            name: 0,
            level: 0,
            layered: false,
            layer: 0,
            access: READ_ONLY,
            format: R32UI,
        }
    }
}

impl Units {
    fn image(&self, unit: u32) -> Result<&Unit> {
        self.images.get(unit as usize).ok_or(INVALID_VALUE)
    }
    pub(super) fn forget_image(&mut self, slot: &Slot) {
        for binding in &mut self.images {
            if binding.slot.as_ref().is_some_and(|s| Arc::ptr_eq(s, slot)) {
                *binding = Unit::default();
            }
        }
    }
}

// ES 3.2 table 8.26. Format compatibility is an access check, not a
// restriction on creating the binding.
fn legal_format(format: u32) -> bool {
    matches!(
        format,
        0x8814
            | 0x881a
            | 0x822e
            | 0x8d70
            | 0x8d76
            | 0x8d7c
            | R32UI
            | 0x8d82
            | 0x8d88
            | 0x8d8e
            | R32I
            | RGBA8
            | 0x8f97
    )
}

pub(super) extern "C" fn bind(
    unit: u32,
    name: u32,
    level: i32,
    layered: u8,
    layer: i32,
    access: u32,
    format: u32,
) {
    current(|c| {
        if c.client != Client::Es {
            return Err(INVALID_OPERATION);
        }
        // ES 3.2 §2.3 defines the generic enum error. §8.23 gives
        // format (but not access) an explicit INVALID_VALUE error.
        if !matches!(access, READ_ONLY | WRITE_ONLY | READ_WRITE) {
            return Err(INVALID_ENUM);
        }
        if unit >= LIMIT || level < 0 || layer < 0 || !legal_format(format) {
            return Err(INVALID_VALUE);
        }
        // Only a texture with several images keeps which of them the unit has.
        let mut several = false;
        let slot = if name == 0 {
            None
        } else {
            let tex = lock(&c.objects)
                .textures
                .names
                .get(&name)
                .and_then(Clone::clone)
                .ok_or(INVALID_VALUE)?;
            {
                let texture = lock(&tex);
                if !texture.immutable && texture.buffer.is_none() {
                    return Err(INVALID_OPERATION);
                }
                several = matches!(
                    texture.target,
                    TEXTURE_2D_ARRAY | TEXTURE_3D | TEXTURE_CUBE_MAP
                );
            }
            Some(tex)
        };
        // Detaching retains all other state. Deletion resets the whole unit.
        c.textures.images[unit as usize] = Unit {
            slot,
            name,
            level,
            layered: several && layered != 0,
            layer: if several { layer } else { 0 },
            access,
            format,
        };
        Ok(())
    })
}

pub(in crate::gl) fn indexed(c: &Binding, key: u32, index: u32) -> Result<i64> {
    let unit = c.textures.image(index)?;
    Ok(match key {
        0x8f3a => i64::from(unit.name),
        0x8f3b => i64::from(unit.level),
        0x8f3c => unit.layered.into(),
        0x8f3d => unit.layer.into(),
        0x8f3e => i64::from(unit.access),
        0x906e => i64::from(unit.format),
        _ => return Err(INVALID_ENUM),
    })
}

pub(in crate::gl) struct StorePlan {
    slot: Slot,
    level: i32,
    previous: Arc<Level>,
    budget: Arc<AtomicUsize>,
    prepared: OnceLock<PreparedStore>,
    retired: Arc<Mutex<std::sync::Weak<Level>>>,
    word: bool,
}

struct PreparedStore {
    identity: (u64, u32, u64, u32),
    full: bool,
}

pub(in crate::gl) struct LoadPlan(BoundLevel);

/// Bridges preparation and submission. The Linux submission retains its
/// own read lease after acceptance. Neither cache owns an ImageRead.
pub(in crate::gl) struct PreparedLoad {
    pub(in crate::gl) plane: Plane,
    _read: g31_linux::ImageRead,
}

enum Operation {
    Load,
    Store,
    Word { write: bool, signed: bool },
}

struct BoundLevel {
    slot: Slot,
    level: i32,
    previous: Arc<Level>,
}
impl BoundLevel {
    fn capture(c: &mut Binding, unit: u32, op: Operation) -> Result<Option<Self>> {
        Self::capture_mode(c, unit, op, false)
    }
    fn capture_mode(
        c: &mut Binding,
        unit: u32,
        op: Operation,
        overwrite: bool,
    ) -> Result<Option<Self>> {
        if c.client != Client::Es {
            return Err(INVALID_OPERATION);
        }
        if vertex::lost(c) || c.frames.device.as_ref().is_some_and(Device::is_lost) {
            return Err(0x507);
        }
        let binding = c.textures.image(unit)?.clone();
        let Some(slot) = binding.slot else {
            return Ok(None);
        };
        let level = binding.level;
        let allowed = match op {
            Operation::Load | Operation::Word { write: false, .. } => binding.access != WRITE_ONLY,
            Operation::Word { write: true, .. } => binding.access == READ_WRITE,
            Operation::Store => binding.access != READ_ONLY,
        };
        let required = match op {
            Operation::Word { signed: true, .. } => R32I,
            Operation::Word { signed: false, .. } => R32UI,
            Operation::Load | Operation::Store => RGBA8,
        };
        if !allowed || binding.format != required {
            return Err(INVALID_OPERATION);
        }
        // Flush a preceding draw of this exact attachment before capturing
        // its identity. The flush may replace a CPU image with a Plane.
        if overwrite {
            framebuffer::before_overwrite(c, &slot, level)?;
        } else {
            framebuffer::before_update(c, &slot, level)?;
        }
        let previous = {
            let texture = lock(&slot);
            if !texture.immutable || texture.buffer.is_some() {
                return Err(INVALID_OPERATION);
            }
            let (first, last) = texture.window();
            if !(first..=last).contains(&(level as usize)) {
                return Ok(None);
            }
            let Some(image) = texture.at(level as usize) else {
                return Ok(None);
            };
            if image.size.contains(&0) {
                return Ok(None);
            }
            // Immutable textures use BY_SIZE. Check completeness against
            // the storage format, even through a normalized image view.
            if matches!(image.internal, R32I | R32UI) {
                if !texture.params.sampling.fits(image.internal) {
                    return Ok(None);
                }
            } else if image.internal != RGBA8 {
                return if matches!(op, Operation::Load) {
                    Err(INVALID_OPERATION)
                } else {
                    Ok(None)
                };
            }
            if image.source.buffer().is_some_and(|b| b.image_failed()) {
                return Err(INVALID_OPERATION);
            }
            image.clone()
        };

        Ok(Some(Self {
            slot,
            level,
            previous,
        }))
    }
}

impl StorePlan {
    /// A missing or inaccessible image is a no-op for a pure imageStore.
    /// The supported shader writes an rgba8-qualified image2D.
    pub(in crate::gl) fn new(c: &mut Binding, unit: u32) -> Result<Option<Self>> {
        Ok(BoundLevel::capture(c, unit, Operation::Store)?
            .map(|level| Self::from_level(c, level, false)))
    }
    /// As `new`, for a caller that orders itself against detached passes
    /// using this level (`handoff::join_writers`) before preparing a plane.
    pub(in crate::gl) fn new_overwrite(c: &mut Binding, unit: u32) -> Result<Option<Self>> {
        Ok(BoundLevel::capture_mode(c, unit, Operation::Store, true)?
            .map(|level| Self::from_level(c, level, false)))
    }
    fn from_level(c: &Binding, level: BoundLevel, word: bool) -> Self {
        let BoundLevel {
            slot,
            level,
            previous,
        } = level;
        let objects = lock(&c.objects);
        let budget = objects.textures.budget.clone();
        let retired = objects.textures.retired_store.clone();
        Self {
            retired,
            slot,
            level,
            previous,
            budget,
            prepared: OnceLock::new(),
            word,
        }
    }

    /// Reservation of the level's current GPU plane. None for any other
    /// source, which callers must treat as possibly written by a pass.
    pub(in crate::gl) fn current_reservation(&self) -> Option<u64> {
        match &self.previous.source {
            Source::Rendered(plane) => Some(plane.buffer.mapping().reservation),
            _ => None,
        }
    }

    pub(in crate::gl) fn same_target(&self, other: &Self) -> bool {
        self.level == other.level && Arc::ptr_eq(&self.slot, &other.slot)
    }

    pub(in crate::gl) fn size(&self) -> [u32; 2] {
        self.previous.size
    }

    fn identity(plane: &Plane) -> (u64, u32, u64, u32) {
        let buffer = &plane.buffer;
        (
            buffer.file_id(),
            buffer.handle(),
            buffer.generation(),
            plane.stride,
        )
    }
    fn take_retired(&self, device: &Device, full: bool) -> Option<Plane> {
        // Keep the current level immutable while the new job is pending.
        // A prior draw may still hold the older generation as an Arc or
        // keep just the physical buffer alive in a prepared descriptor.
        let retired = lock(&self.slot).retired_store.take()?;
        if !full
            || self.word
            || self.previous.internal != RGBA8
            || retired.size != self.size()
            || retired.internal != RGBA8
        {
            return None;
        }
        let Level { source, gpu, .. } = Arc::try_unwrap(retired).ok()?;
        drop(gpu);
        let Source::Rendered(mut plane) = source else {
            return None;
        };
        let [width, height] = self.size();
        let pitch = width.checked_mul(4)?.checked_next_multiple_of(64)?;
        if plane.offset != 0
            || plane.samples != 0
            || plane.size != self.size()
            || plane.stride != pitch
            || plane.format.to_le_bytes() != *b"AB24"
            || Arc::get_mut(&mut plane.initialized).is_none()
            || !plane
                .buffer
                .reusable_image_store(device, pitch.checked_mul(height)?, &self.budget)
        {
            return None;
        }
        plane.initialized = Arc::default();
        Some(plane)
    }
    pub(in crate::gl) fn prepare(&self, device: &Device, full: bool) -> Result<Plane> {
        if self.prepared.get().is_some() {
            return Err(INVALID_OPERATION);
        }
        let plane = match self.take_retired(device, full) {
            Some(plane) => plane,
            None => plane_like(device, &self.previous, &self.budget)?,
        };
        if self.word {
            // Every invocation can touch only one shared word. Even
            // full-sized grids must preserve the counter and its neighbors.
            seed_word(device, &self.previous, &plane)?;
        } else if !full {
            copy::seed(device, &self.previous, &plane)?;
        }
        self.prepared
            .set(PreparedStore {
                identity: Self::identity(&plane),
                full,
            })
            .map_err(|_| INVALID_OPERATION)?;
        Ok(plane)
    }
    /// Called after fence success. No texture lock crosses a GPU operation.
    pub(in crate::gl) fn publish(self, plane: Plane) -> Result<()> {
        if self
            .prepared
            .get()
            .is_none_or(|p| p.identity != Self::identity(&plane))
            || plane.size != self.size()
            || plane.offset != 0
            || plane.samples != 0
            || plane.format != framebuffer::fourcc_for_gl(self.previous.internal)
            || plane.buffer.image_failed()
        {
            return Err(INVALID_OPERATION);
        }
        self.replace(Source::Rendered(plane))
    }

    fn replace(self, source: Source) -> Result<()> {
        let mut texture = lock(&self.slot);
        let image = texture.at_mut(self.level)?;
        if !image
            .as_ref()
            .is_some_and(|v| Arc::ptr_eq(v, &self.previous))
        {
            return Err(INVALID_OPERATION);
        }
        *image = Some(Arc::new(Level::new(
            self.previous.size,
            self.previous.internal,
            source,
        )));
        texture.plane_budget = Some(self.budget);
        texture.touch();
        // Drop only the name's cached snapshot. In-flight draws, shared
        // readers and publication plans retain their own exact generation.
        if texture
            .cached_sample
            .as_ref()
            .is_some_and(|cached| Arc::ptr_eq(&cached.5.level, &self.previous))
        {
            texture.cached_sample = None;
        }
        super::bump_storage_epoch();
        if self.prepared.get().is_some_and(|p| p.full)
            && !self.word
            && self.previous.internal == RGBA8
            && let Source::Rendered(p) = &self.previous.source
            && p.buffer.size() <= (MAX_STORAGE / 8) as u64
            && !p.buffer.is_imported()
            && !p.buffer.is_afbc()
        {
            // One weak reservation per share group bounds additional
            // retained storage. The texture remains the sole cache owner.
            texture.retired_store = reserve_retired(&self.retired, self.previous);
        }
        Ok(())
    }
}

fn reserve_retired<T>(reservation: &Mutex<std::sync::Weak<T>>, prior: Arc<T>) -> Option<Arc<T>> {
    let mut owner = lock(reservation);
    if owner.strong_count() != 0 {
        return None;
    }
    *owner = Arc::downgrade(&prior);
    Some(prior)
}

pub(in crate::gl) enum WordPlan {
    Read(LoadPlan),
    Modify(StorePlan),
}
impl WordPlan {
    #[cfg(test)]
    pub(in crate::gl) fn capture(
        c: &mut Binding,
        unit: u32,
        xy: [i32; 2],
        write: bool,
    ) -> Result<Option<Self>> {
        Self::capture_typed(c, unit, xy, write, false)
    }
    pub(in crate::gl) fn capture_typed(
        c: &mut Binding,
        unit: u32,
        xy: [i32; 2],
        write: bool,
        signed: bool,
    ) -> Result<Option<Self>> {
        let op = Operation::Word { write, signed };
        let Some(bound) = BoundLevel::capture(c, unit, op)? else {
            return Ok(None);
        };
        if xy
            .into_iter()
            .zip(bound.previous.size)
            .any(|(i, limit)| i < 0 || i as u32 >= limit)
        {
            // Invalid coordinates read zero. Never redirect an atomic to
            // the first valid texel as a masked ordinary load could do.
            return Ok(None);
        }
        Ok(Some(if write {
            Self::Modify(StorePlan::from_level(c, bound, true))
        } else {
            Self::Read(LoadPlan(bound))
        }))
    }
    pub(in crate::gl) fn depends_on(&self, other: &StorePlan) -> bool {
        match self {
            Self::Read(plan) => plan.same_target(other),
            Self::Modify(plan) => plan.same_target(other),
        }
    }
}

/// Room for the texels of a level, in the order that shaders count on.
fn plane_like(device: &Device, level: &Level, budget: &Arc<AtomicUsize>) -> Result<Plane> {
    Plane::texture_for_format(device, level.size, level.internal, budget, false)
}

pub(in crate::gl) fn view(plane: &Plane) -> g31_linux::ImageStoreSource<'_> {
    g31_linux::ImageStoreSource {
        buffer: &plane.buffer,
        offset: u64::from(plane.offset),
        size: plane.size,
        stride: plane.stride,
    }
}
pub(super) fn seed_word(device: &Device, level: &Level, dst: &Plane) -> Result<()> {
    if let Source::Rendered(plane) = &level.source {
        let src = plane.local(device)?;
        let fence = device
            .copy_image_words(view(&src), view(dst), &[])
            .map_err(|err| {
                if device.is_lost() {
                    0x507
                } else if err.kind() == std::io::ErrorKind::OutOfMemory {
                    OUT_OF_MEMORY
                } else {
                    INVALID_OPERATION
                }
            })?;
        fence
            .wait(std::time::Duration::from_secs(5))
            .map_err(|_| 0x507u32)
    } else if matches!(level.source, Source::Owned(_)) {
        copy::seed(device, level, dst)
    } else {
        Err(INVALID_OPERATION)
    }
}

#[cfg(test)]
mod tests;
