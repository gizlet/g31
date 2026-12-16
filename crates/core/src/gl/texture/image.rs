//! Image units are context state, independent of the active sampler unit.
//! Bind holds the object. Dispatch selects a particular immutable generation.
use super::*;
use crate::gl::{framebuffer, vertex};
use std::sync::OnceLock;
mod load;

pub(in crate::gl) const LIMIT: u32 = 8;
const READ_ONLY: u32 = 0x88b8;
const WRITE_ONLY: u32 = 0x88b9;
const READ_WRITE: u32 = 0x88ba;
const R32UI: u32 = 0x8236;

#[derive(Clone)]
pub(super) struct Unit {
    slot: Option<Slot>,
    name: u32,
    level: i32,
    access: u32,
    format: u32,
}
impl Default for Unit {
    fn default() -> Self {
        Self {
            slot: None,
            name: 0,
            level: 0,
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
            | 0x8235
            | RGBA8
            | 0x8f97
    )
}

pub(super) extern "C" fn bind(
    unit: u32,
    name: u32,
    level: i32,
    _layered: u8,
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
            }
            Some(tex)
        };
        // Both supported texture targets are single-layer. Explicit detach
        // retains level, access and format. Deletion resets the whole unit.
        c.textures.images[unit as usize] = Unit {
            slot,
            name,
            level,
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
        0x8f3c | 0x8f3d => 0,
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
    prepared: OnceLock<(u64, u32, u64, u32)>,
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
}

struct BoundLevel {
    slot: Slot,
    level: i32,
    previous: Arc<Level>,
}
impl BoundLevel {
    fn capture(c: &mut Binding, unit: u32, op: Operation) -> Result<Option<Self>> {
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
            Operation::Load => binding.access != WRITE_ONLY,
            Operation::Store => binding.access != READ_ONLY,
        };
        if !allowed || binding.format != RGBA8 {
            return Err(INVALID_OPERATION);
        }
        // Flush a preceding draw of this exact attachment before capturing
        // its identity. The flush may replace a CPU image with a Plane.
        framebuffer::before_update(c, &slot, level)?;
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
            if image.internal != RGBA8 {
                return match op {
                    Operation::Load => Err(INVALID_OPERATION),
                    Operation::Store => Ok(None),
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
        let Some(BoundLevel {
            slot,
            level,
            previous,
        }) = BoundLevel::capture(c, unit, Operation::Store)?
        else {
            return Ok(None);
        };
        let budget = lock(&c.objects).textures.budget.clone();
        Ok(Some(Self {
            slot,
            level,
            previous,
            budget,
            prepared: OnceLock::new(),
        }))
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
    pub(in crate::gl) fn prepare(&self, device: &Device, full: bool) -> Result<Plane> {
        if self.prepared.get().is_some() {
            return Err(INVALID_OPERATION);
        }
        let plane = Plane::texture(device, self.size(), &self.budget)?;
        if !full {
            copy::seed(device, &self.previous, &plane)?;
        }
        self.prepared
            .set(Self::identity(&plane))
            .map_err(|_| INVALID_OPERATION)?;
        Ok(plane)
    }
    /// Called after fence success. No texture lock crosses a GPU operation.
    pub(in crate::gl) fn publish(self, plane: Plane) -> Result<()> {
        if self.prepared.get() != Some(&Self::identity(&plane))
            || plane.size != self.size()
            || plane.offset != 0
            || plane.samples != 0
            || plane.format.to_le_bytes() != *b"AB24"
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
        *image = Some(Arc::new(Level::new(self.previous.size, RGBA8, source)));
        texture.plane_budget = Some(self.budget);
        texture.chain = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
