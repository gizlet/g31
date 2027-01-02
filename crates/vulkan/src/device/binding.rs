//! Recordings retain the fixed-binding revision and capture dynamic offsets
//! in binding order. Other descriptor values are frozen at queue admission.
use super::{
    memory::{Descriptor, View},
    pipeline::PipelineLayout,
    *,
};

pub(super) const UNIFORM_RANGE: u64 = 16384;

use vk::DescriptorType as Ty;
mod layout;
mod pool;
#[cfg(test)]
mod tests;
mod update;
pub(crate) use layout::GENERAL;
pub(super) use layout::{Layout, validate_layouts};
use layout::{Slot, parse_layout};
use pool::{allocate, create_pool, free, reset};
pub(super) use update::update;

pub(super) enum Uniform {
    Inline([u8; 4]),
    Buffer(View),
}

#[derive(Clone)]
enum Value {
    Buffer(Descriptor),
    Texture(sampling::Descriptor),
    StorageImage(std::sync::Weak<rendering::View>),
    SampledImage(std::sync::Weak<rendering::View>),
    Sampler(std::sync::Weak<sampling::Sampler>),
    Texels(std::sync::Weak<texels::View>),
}

struct Contents {
    live: bool,
    // Any write to a fixed binding invalidates a previous capture of this
    // set. Updating a late binding must not invalidate its fixed siblings.
    revision: u64,
    values: Vec<Option<Value>>,
    words: Vec<Option<[u8; 4]>>,
}
impl Contents {
    fn new(layout: &Layout) -> Result<Self> {
        let mut values = Vec::new();
        let mut words = Vec::new();
        values
            .try_reserve_exact(usize::from(layout.values))
            .map_err(|_| OOM)?;
        words
            .try_reserve_exact(usize::from(layout.words))
            .map_err(|_| OOM)?;
        values.resize(usize::from(layout.values), None);
        // Vulkan permits unwritten inline words at consumption. Use zero for
        // these values and reserve None for an explicitly invalid update.
        words.resize(usize::from(layout.words), Some([0; 4]));
        Ok(Self {
            live: true,
            revision: 0,
            values,
            words,
        })
    }

    fn touch(&mut self, slot: Slot) {
        if !slot.late {
            if let Some(next) = self.revision.checked_add(1) {
                self.revision = next;
            } else {
                self.live = false;
            }
        }
    }
}

pub(super) struct Set {
    // Sets in the same pool often share a complete layout. Keep that
    // immutable description alive independently of its public handle.
    pub(super) layout: Arc<Layout>,
    pool_update: bool,
    data: Mutex<Contents>,
}
impl Object for vk::DescriptorSet {
    type Data = Arc<Set>;
}

#[derive(Clone)]
pub(super) struct Bound {
    // A disturbed slot keeps the disturbing layout, but no descriptors.
    set: Option<Arc<Set>>,
    layout: Arc<PipelineLayout>,
    revision: u64,
    deltas: [u32; layout::DYNAMIC + 1],
}

/// Stir a number into a hash.
pub(super) fn mix(hash: u64, number: u64) -> u64 {
    let hash = (hash ^ number).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    hash ^ hash >> 32
}

impl Bound {
    /// The same for two that are the `same`.
    pub(super) fn hash(&self, start: u64) -> u64 {
        let set = self.set.as_ref().map_or(0, |set| Arc::as_ptr(set) as u64);
        let hash = mix(mix(start, set), Arc::as_ptr(&self.layout) as u64);
        let pairs = self.deltas.chunks(2);
        let pairs = pairs.map(|pair| pair.iter().fold(0, |all, &d| all << 32 | u64::from(d)));
        pairs.fold(mix(hash, self.revision), mix)
    }

    /// Whether both are one set, bound with the same layout and offsets.
    pub(super) fn same(&self, other: &Self) -> bool {
        let set = |bound: &Self| bound.set.as_ref().map(Arc::as_ptr);
        set(self) == set(other)
            && Arc::ptr_eq(&self.layout, &other.layout)
            && self.revision == other.revision
            && self.deltas == other.deltas
    }

    #[cfg(all(test, target_os = "linux"))]
    pub(super) fn seal(&self, h: &mut sha2::Sha256) -> Option<()> {
        use sha2::Digest;
        h.update(Arc::as_ptr(self.set.as_ref()?).addr().to_le_bytes());
        h.update(Arc::as_ptr(&self.layout).addr().to_le_bytes());
        h.update(self.revision.to_le_bytes());
        for n in self.deltas {
            h.update(n.to_le_bytes());
        }
        Some(())
    }

    pub(super) unsafe fn capture(
        handle: vk::DescriptorSet,
        pipeline: &Arc<PipelineLayout>,
        index: usize,
        dynamic: &mut &[u32],
    ) -> Result<Self> {
        let set = unsafe { handle.get()? };
        let layout = pipeline.sets.get(index).ok_or(INVALID)?;
        if set.layout != *layout {
            return Err(INVALID);
        }
        let mut deltas = [0; layout::DYNAMIC + 1];
        for s in layout.slots().iter().filter(|s| s.dynamic()) {
            for i in 0..s.count {
                let delta = dynamic.split_off_first().copied().ok_or(INVALID)?;
                if !delta.is_multiple_of(4) {
                    return Err(INVALID);
                }
                deltas[usize::from(s.dynamic_index) + usize::from(i)] = delta;
            }
        }
        let revision = set.data.lock().unwrap().revision;
        Ok(Self {
            set: Some(set.clone()),
            layout: pipeline.clone(),
            revision,
            deltas,
        })
    }

    fn delta(&self, s: Slot, element: usize) -> u32 {
        if s.dynamic() {
            self.deltas[usize::from(s.dynamic_index) + element]
        } else {
            0
        }
    }
    fn compatible(&self, pipeline: &PipelineLayout, index: usize) -> bool {
        if std::ptr::eq(self.layout.as_ref(), pipeline) {
            return index < pipeline.sets.len();
        }
        self.layout.device == pipeline.device
            && self.layout.push_words == pipeline.push_words
            && self
                .layout
                .sets
                .get(..=index)
                .is_some_and(|prefix| pipeline.sets.get(..=index) == Some(prefix))
    }

    pub(super) fn install(self, slots: &mut [Option<Self>], index: usize) {
        // Vulkan "Pipeline Layout Compatibility". Lower slots compare
        // their own prefixes. Higher slots depend on what was at index,
        // including poison left by a previous incompatible binding.
        let higher = slots[index]
            .as_ref()
            .is_some_and(|prev| !prev.compatible(&self.layout, index));
        for (i, slot) in slots.iter_mut().enumerate() {
            if let Some(prev) = slot
                && (i < index && !prev.compatible(&self.layout, i) || i > index && higher)
            {
                prev.set = None;
                prev.layout = self.layout.clone();
            }
        }
        slots[index] = Some(self);
    }

    pub(super) fn valid_for(&self, pipeline: &PipelineLayout, index: usize) -> bool {
        self.set.is_some() && self.compatible(pipeline, index)
    }

    fn contents(
        &self,
        pipeline: &PipelineLayout,
        index: usize,
    ) -> Result<std::sync::MutexGuard<'_, Contents>> {
        let set = self.set.as_ref().ok_or(INVALID)?;
        if !self.compatible(pipeline, index) {
            return Err(INVALID);
        }
        let data = set.data.lock().unwrap();
        if !data.live || data.revision != self.revision {
            return Err(INVALID);
        }
        Ok(data)
    }

    fn primary(&self, pipeline: &PipelineLayout, index: usize) -> Result<Slot> {
        let l = pipeline.sets.get(index).ok_or(INVALID)?;
        l.slot(l.binding.ok_or(INVALID)?).ok_or(INVALID)
    }

    pub(super) fn live(&self, pipeline: &PipelineLayout, index: usize) -> bool {
        self.contents(pipeline, index).is_ok_and(|data| {
            // Unused uniform slots are not resources of this draw. Only
            // require fields reflected by its shader through uniform().
            if self.late() {
                return true;
            }
            let Ok(s) = self.primary(pipeline, index) else {
                return false;
            };
            data.values[usize::from(s.first)]
                .as_ref()
                .is_some_and(|view| match view {
                    Value::Buffer(v) => v.shifted(self.delta(s, 0)).is_ok(),
                    Value::Texture(v) => v.resolve().is_ok(),
                    Value::SampledImage(v) | Value::StorageImage(v) => v.upgrade().is_some(),
                    Value::Sampler(v) => v.upgrade().is_some(),
                    Value::Texels(v) => v.upgrade().is_some(),
                })
        })
    }

    pub(super) fn resolve(&self, pipeline: &PipelineLayout, index: usize) -> Result<View> {
        let s = self.primary(pipeline, index)?;
        match &self.contents(pipeline, index)?.values[usize::from(s.first)] {
            Some(Value::Buffer(v)) => v.shifted(self.delta(s, 0)),
            _ => Err(INVALID),
        }
    }
    pub(super) fn storage_image(
        &self,
        pipeline: &PipelineLayout,
        index: usize,
        binding: u32,
    ) -> Result<Arc<image::Binding>> {
        let slot = pipeline
            .sets
            .get(index)
            .and_then(|s| s.slot(binding))
            .filter(|s| s.ty == Ty::STORAGE_IMAGE)
            .ok_or(INVALID)?;
        let data = self.contents(pipeline, index)?;
        let Some(Value::StorageImage(view)) = &data.values[usize::from(slot.first)] else {
            return Err(INVALID);
        };
        view.upgrade().ok_or(INVALID)?.storage(pipeline.device)
    }
    pub(super) fn sampled(
        &self,
        pipeline: &PipelineLayout,
        index: usize,
    ) -> Result<sampling::Resolved> {
        let s = self.primary(pipeline, index)?;
        match &self.contents(pipeline, index)?.values[usize::from(s.first)] {
            Some(Value::Texture(v)) => v.resolve(),
            _ => Err(INVALID),
        }
    }
    pub(super) fn lock_for<'a>(
        &'a self,
        pipeline: &'a PipelineLayout,
        index: usize,
    ) -> Result<LockedBound<'a>> {
        let set_layout = pipeline.sets.get(index).ok_or(INVALID)?;
        let data = self.contents(pipeline, index)?;
        Ok(LockedBound {
            bound: self,
            layout: set_layout,
            data,
        })
    }

    pub(super) fn late(&self) -> bool {
        self.set.as_ref().is_some_and(|set| set.layout.late)
    }

    // A missing late value is allowed through recording only. Inline bytes
    // are copied at admission. A UBO view retains storage but defers reading
    // its bytes until the worker reaches this command's execution point.
    pub(super) fn uniform(
        &self,
        pipeline: &PipelineLayout,
        index: usize,
        binding: u32,
        offset: u32,
        admission: bool,
    ) -> Result<Option<Uniform>> {
        let s = pipeline
            .sets
            .get(index)
            .ok_or(INVALID)?
            .uniform_slot(binding, offset, 4)?;
        let data = self.contents(pipeline, index)?;
        if !admission && s.late {
            return Ok(None);
        }
        let at = usize::from(s.first);
        if s.inline() {
            let word = data.words[at + offset as usize / 4].ok_or(INVALID)?;
            Ok(Some(Uniform::Inline(word)))
        } else {
            let Some(Value::Buffer(v)) = &data.values[at] else {
                return Err(INVALID);
            };
            let mut view = v.shifted(self.delta(s, 0))?;
            if u64::from(offset) + 4 > view.range {
                // A missing binding, stale allocation, or invalid dynamic
                // offset was already rejected. Never map a partial word.
                return if pipeline.robust {
                    Ok(Some(Uniform::Inline([0; 4])))
                } else {
                    Err(INVALID)
                };
            }
            view.offset = view.offset.checked_add(u64::from(offset)).ok_or(INVALID)?;
            view.range = 4;
            Ok(Some(Uniform::Buffer(view)))
        }
    }
}
unsafe extern "system" fn create_layout(
    device: vk::Device,
    info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::DescriptorSetLayout,
) -> vk::Result {
    status(|| unsafe { create(out, alloc, Arc::new(parse_layout(device, info)?)) })
}

// Query and creation must agree even when a feature was exposed by
// the physical device but left disabled by this logical device.
unsafe extern "system" fn layout_support(
    device: vk::Device,
    info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    out: *mut vk::DescriptorSetLayoutSupport<'_>,
) {
    if !out.is_null() && out.is_aligned() {
        // SAFETY: the application owns both structures during this call.
        // Leave the caller's header and any unrecognized output chain intact.
        unsafe { (*out).supported = parse_layout(device, info).is_ok().into() };
    }
}

pub(super) struct LockedBound<'a> {
    bound: &'a Bound,
    layout: &'a Layout,
    data: std::sync::MutexGuard<'a, Contents>,
}
impl LockedBound<'_> {
    pub(super) fn uniform_buffer(&self, binding: u32) -> Result<View> {
        self.buffer(binding, Slot::uniform)
    }
    pub(super) fn storage_buffer(&self, binding: u32) -> Result<View> {
        self.buffer(binding, Slot::storage)
    }
    fn buffer(&self, binding: u32, is: fn(Slot) -> bool) -> Result<View> {
        let (s, at) = self.layout.place(binding).ok_or(INVALID)?;
        if !is(s) {
            return Err(INVALID);
        }
        let element = at - usize::from(s.first);
        match &self.data.values[at] {
            Some(Value::Buffer(v)) => v.shifted(self.bound.delta(s, element)),
            _ => Err(INVALID),
        }
    }
    /// The value of a binding as a shader names it.
    fn value(&self, binding: u32) -> Result<(Slot, usize, &Option<Value>)> {
        let (s, at) = self.layout.place(binding).ok_or(INVALID)?;
        Ok((s, at, &self.data.values[at]))
    }
    pub(super) fn image_view(&self, binding: u32) -> Result<Arc<rendering::View>> {
        match self.value(binding)?.2 {
            Some(Value::SampledImage(v)) => v.upgrade().ok_or(INVALID),
            Some(Value::Texture(t)) => t.view(),
            _ => Err(INVALID),
        }
    }
    pub(super) fn texels(&self, binding: u32, device: vk::Device) -> Result<texels::Resolved> {
        let (s, _, value) = self.value(binding)?;
        match value {
            Some(Value::Texels(view)) => view.upgrade().ok_or(INVALID)?.resolve(device, s.stored()),
            _ => Err(INVALID),
        }
    }
    pub(super) fn stored_view(&self, binding: u32) -> Result<Arc<rendering::View>> {
        match self.value(binding)?.2 {
            Some(Value::StorageImage(v)) => v.upgrade().ok_or(INVALID),
            _ => Err(INVALID),
        }
    }
    pub(super) fn sampler_settings(
        &self,
        binding: u32,
        device: vk::Device,
    ) -> Result<sampling::Settings> {
        let (_, at, value) = self.value(binding)?;
        if let Some(settings) = self.layout.fixed(at) {
            return Ok(settings);
        }
        match value {
            Some(Value::Sampler(smp)) => smp.upgrade().ok_or(INVALID)?.settings(device),
            Some(Value::Texture(t)) => t.sampler_settings(),
            _ => Err(INVALID),
        }
    }
}

pub(super) fn lookup(cmd: &[u8]) -> vk::PFN_vkVoidFunction {
    match cmd {
        b"vkGetDescriptorSetLayoutSupport" => {
            entry!(layout_support, vk::PFN_vkGetDescriptorSetLayoutSupport)
        }
        b"vkCreateDescriptorSetLayout" => {
            entry!(create_layout, vk::PFN_vkCreateDescriptorSetLayout)
        }
        b"vkDestroyDescriptorSetLayout" => entry!(
            destroy::<vk::DescriptorSetLayout>,
            vk::PFN_vkDestroyDescriptorSetLayout
        ),
        b"vkCreateDescriptorPool" => entry!(create_pool, vk::PFN_vkCreateDescriptorPool),
        b"vkDestroyDescriptorPool" => entry!(
            destroy::<vk::DescriptorPool>,
            vk::PFN_vkDestroyDescriptorPool
        ),
        b"vkAllocateDescriptorSets" => entry!(allocate, vk::PFN_vkAllocateDescriptorSets),
        b"vkFreeDescriptorSets" => entry!(free, vk::PFN_vkFreeDescriptorSets),
        b"vkResetDescriptorPool" => entry!(reset, vk::PFN_vkResetDescriptorPool),
        b"vkUpdateDescriptorSets" => entry!(update, vk::PFN_vkUpdateDescriptorSets),
        _ => None,
    }
}
