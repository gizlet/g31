//! The diagnostic family has one queue. Layout validation follows the
//! queue's submission order, including recursive secondary commands. A
//! failed preflight or admission never changes the next submit's inputs.
use super::*;
use crate::device::image::Binding;
use std::collections::HashMap;
use vk::ImageLayout;

pub(super) struct Transition {
    image: Weak<Binding>,
    before: Option<ImageLayout>,
    after: Option<ImageLayout>,
}
impl Transition {
    pub(super) fn new(
        image: &Arc<Binding>,
        before: Option<ImageLayout>,
        after: Option<ImageLayout>,
    ) -> Self {
        Self {
            image: Arc::downgrade(image),
            before,
            after,
        }
    }
    pub(super) fn resolve(&self) -> Result<Arc<Binding>> {
        self.image
            .upgrade()
            .filter(|image| image.backing.memory.live())
            .ok_or(Error::StaleObject)
    }
}

#[derive(Default)]
pub(super) struct Pending(HashMap<usize, (Arc<Binding>, ImageLayout)>);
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
        let id = Arc::as_ptr(&image) as usize;
        self.0.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        // The strong reference in each entry prevents pointer reuse.
        let (_, layout) = self.0.entry(id).or_insert_with(|| {
            let value = *image.layout.lock().unwrap();
            (image, value)
        });
        if t.before.is_some_and(|old| old != *layout) {
            return Err(Error::InvalidSync);
        }
        if let Some(next) = t.after {
            *layout = next
        }
        Ok(())
    }
    pub(super) fn publish(self) {
        for (image, layout) in self.0.into_values() {
            *image.layout.lock().unwrap() = layout;
        }
    }
}
