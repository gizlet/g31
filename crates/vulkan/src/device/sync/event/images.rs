//! Preserve the exact barrier for matching. Resolved mip indices alone
//! would make REMAINING_MIP_LEVELS compare equal to an explicit count.
use super::*;
use image::Parts;
use std::{collections::HashMap, sync::atomic::Ordering};
use vk::ImageLayout as L;

type Execution<T> = std::result::Result<T, Error>;

#[derive(PartialEq, Eq)]
pub(super) struct ImageScope {
    image: Resource<image::Binding>,
    family: [u32; 2],
    range: [u32; 5],
    old: L,
    new: L,
    parts: Parts,
    before: Option<L>,
    after: Option<L>,
}

impl ImageScope {
    pub(super) unsafe fn copy(
        device: vk::Device,
        b: &vk::ImageMemoryBarrier2<'_>,
        sync2: bool,
    ) -> Result<Self> {
        let r = b.subresource_range;
        // SAFETY: the borrowed handle and range are checked by the same
        // path used by pipeline barriers. This does not record a layout.
        let checked = unsafe {
            image_ops::validate_transition(device, b.image, r, b.old_layout, b.new_layout, sync2)?
        };
        Ok(Self {
            image: Resource(Arc::downgrade(&checked.image)),
            family: [b.src_queue_family_index, b.dst_queue_family_index],
            range: [
                r.aspect_mask.as_raw(),
                r.base_mip_level,
                r.level_count,
                r.base_array_layer,
                r.layer_count,
            ],
            old: b.old_layout,
            new: b.new_layout,
            parts: checked.parts,
            before: checked.before,
            after: checked.after,
        })
    }

    pub(super) fn levels(&self) -> usize {
        self.parts.len()
    }

    pub(super) fn live(&self) -> bool {
        self.image.0.upgrade().is_some_and(|i| i.live())
    }

    pub(super) fn resolve(&self) -> Execution<Arc<image::Binding>> {
        let image = self
            .image
            .0
            .upgrade()
            .filter(|i| i.live())
            .ok_or(Error::StaleObject)?;
        if image
            .acquired
            .as_ref()
            .is_some_and(|flag| !flag.load(Ordering::Acquire))
            || image.acquired.is_none()
                && (self.before == Some(L::PRESENT_SRC_KHR)
                    || self.after == Some(L::PRESENT_SRC_KHR))
        {
            return Err(Error::InvalidSync);
        }
        Ok(image)
    }
}

// Barriers within a single wait run as one dependency, never as a chain
// of image transitions. A repeated identical transition is applied once.
#[derive(Default)]
pub(super) struct Overlaps(HashMap<(usize, u32), (L, L)>);
impl Overlaps {
    pub(super) fn unique(&mut self, image: &ImageScope) -> Execution<Parts> {
        if image.after.is_none() {
            return Ok(image.parts);
        }
        let mut fresh = image.parts;
        for part in image.parts.iter() {
            self.0.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
            let pair = (image.old, image.new);
            if let Some(old) = self.0.insert((image.image.0.as_ptr().addr(), part), pair) {
                if old != pair {
                    return Err(Error::InvalidSync);
                }
                let mut known = Parts::default();
                known.insert(part);
                fresh.remove(known);
            }
        }
        Ok(fresh)
    }
}

impl Recorded {
    pub(crate) fn wait_images(
        &self,
        mut apply: impl FnMut(&Arc<image::Binding>, u32, Option<L>, Option<L>) -> Execution<()>,
    ) -> Execution<()> {
        let deps = self.wait_dependencies();
        if !deps.is_empty() {
            let mut seen = Overlaps::default();
            for scope in deps.iter().flat_map(|d| &d.0) {
                if let Barrier::Image(b) = &scope.resource {
                    let image = b.resolve()?;
                    for part in seen.unique(b)?.iter() {
                        apply(&image, part, b.before, b.after)?;
                    }
                }
            }
        }
        Ok(())
    }
}
