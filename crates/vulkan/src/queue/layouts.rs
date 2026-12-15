//! The diagnostic family has one queue. Layout validation follows the
//! queue's submission order, including recursive secondary commands. A
//! failed preflight or admission never changes the next submit's inputs.
use super::*;
use crate::device::image::Binding;
use std::collections::HashMap;
use vk::ImageLayout;

pub(super) struct Transition {
    image: Weak<Binding>,
    mip: u32,
    before: Option<ImageLayout>,
    after: Option<ImageLayout>,
}
impl Transition {
    pub(super) fn new(
        image: &Arc<Binding>,
        mip: u32,
        before: Option<ImageLayout>,
        after: Option<ImageLayout>,
    ) -> Self {
        Self {
            image: Arc::downgrade(image),
            mip,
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
pub(super) struct Pending(HashMap<(usize, u32), (Arc<Binding>, ImageLayout)>);
impl Pending {
    pub(super) fn apply(&mut self, t: &Transition) -> Result<()> {
        let image = t.resolve()?;
        // Validate ownership at submit, never at recording: a reusable
        // command buffer may be recorded before acquiring the image.
        match &image.acquired {
            Some(flag) if !flag.load(Ordering::Acquire) => return Err(Error::InvalidSync),
            None if t.before == Some(ImageLayout::PRESENT_SRC_KHR)
                || t.after == Some(ImageLayout::PRESENT_SRC_KHR) =>
            {
                return Err(Error::InvalidSync);
            }
            _ => (),
        }
        let id = (Arc::as_ptr(&image) as usize, t.mip);
        self.0.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        // The strong reference in each entry prevents pointer reuse.
        let (_, layout) = match self.0.entry(id) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let value = *image
                    .layout_at(t.mip)
                    .ok_or(Error::InvalidRange)?
                    .lock()
                    .unwrap();
                e.insert((image, value))
            }
        };
        if t.before.is_some_and(|old| old != *layout) {
            return Err(Error::InvalidSync);
        }
        if let Some(next) = t.after {
            *layout = next
        }
        Ok(())
    }
    pub(super) fn publish(self) {
        for ((_, mip), (image, layout)) in self.0 {
            // Mip storage is immutable and the entry pins the binding.
            *image.layout_at(mip).expect("validated mip").lock().unwrap() = layout;
        }
    }
}
