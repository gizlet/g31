//! Preserve the exact barrier for matching. Resolved mip indices alone
//! would make REMAINING_MIP_LEVELS compare equal to an explicit count.
use super::*;
use vk::ImageLayout as L;

#[derive(PartialEq, Eq)]
pub(super) struct ImageScope {
    image: Resource<image::Binding>,
    family: [u32; 2],
    range: [u32; 5],
    old: L,
    new: L,
}

impl ImageScope {
    pub(super) unsafe fn copy(device: vk::Device, b: &vk::ImageMemoryBarrier2<'_>) -> Result<Self> {
        let r = b.subresource_range;
        // SAFETY: the borrowed handle and range are checked by the same
        // path used by pipeline barriers.
        let image = unsafe { image_ops::transition(device, b.image, r)? };
        Ok(Self {
            image: Resource(Arc::downgrade(&image)),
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
        })
    }

    pub(super) fn live(&self) -> bool {
        self.resolve().is_ok()
    }

    pub(super) fn resolve(&self) -> std::result::Result<Arc<image::Binding>, Error> {
        let image = self.image.0.upgrade().filter(|i| i.live());
        image.ok_or(Error::StaleObject)
    }
}
