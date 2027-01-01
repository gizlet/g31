//! Descriptor metadata is stored in canonical binding order. Number gaps cost
//! no space. Inline data is counted in bytes at the API, in words internally.
use super::*;
use vk::ShaderStageFlags as Stage;

/// Descriptors of a kind that a stage can have, and all stages of a pipeline
/// layout together.
#[derive(Clone, Copy)]
pub(crate) struct Limit {
    pub stage: u32,
    pub all: u32,
}
impl Limit {
    /// So many for each of the stages that there are: for vertices, fragments
    /// and compute shaders.
    const fn each(stage: u32) -> Self {
        Self {
            stage,
            all: 3 * stage,
        }
    }
    const fn total(all: u32) -> Self {
        Self { stage: all, all }
    }
}
const NONE: Limit = Limit::total(u32::MAX);

pub(crate) struct Limits {
    /// All uniform buffers, and those with a dynamic offset or without.
    pub uniform: Limit,
    pub uniform_dynamic: Limit,
    uniform_fixed: Limit,
    pub storage: Limit,
    pub storage_dynamic: Limit,
    pub samplers: Limit,
    pub sampled: Limit,
    pub storage_images: Limit,
    pub inputs: Limit,
    inline: Limit,
}
/// What the general compiler makes of the shaders.
pub(crate) const GENERAL: Limits = Limits {
    uniform: Limit::each(12),
    uniform_dynamic: Limit::total(8),
    uniform_fixed: NONE,
    storage: Limit::each(g31_abi::vk::MAX_STAGE_BUFFERS),
    storage_dynamic: Limit::total(4),
    samplers: Limit::each(g31_abi::vk::MAX_SAMPLERS as u32),
    sampled: Limit::each(g31_abi::vk::MAX_SAMPLERS as u32),
    storage_images: Limit::each(g31_abi::vk::MAX_KERNEL_IMAGES as u32),
    inputs: Limit::total(g31_abi::vk::MAX_INPUT_ATTACHMENTS),
    inline: Limit::total(4),
};
/// The same without general compute shaders.
const PLAIN: Limits = Limits {
    uniform: Limit { stage: 12, all: 20 },
    uniform_fixed: Limit::total(12),
    storage: NONE,
    storage_dynamic: NONE,
    samplers: NONE,
    sampled: NONE,
    storage_images: Limit::total(4),
    ..GENERAL
};
/// The dynamic offsets of a set.
pub(super) const DYNAMIC: usize =
    (GENERAL.uniform_dynamic.all + GENERAL.storage_dynamic.all) as usize;
const MAX_BINDINGS: usize = 1024;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Slot {
    pub name: u32,
    pub ty: Ty,
    stages: Stage,
    pub count: u16,
    pub late: bool,
    pub first: u16,
    pub dynamic_index: u8,
}
impl Slot {
    pub fn storage(self) -> bool {
        matches!(self.ty, Ty::STORAGE_BUFFER | Ty::STORAGE_BUFFER_DYNAMIC)
    }
    fn combined(self) -> bool {
        self.ty == Ty::COMBINED_IMAGE_SAMPLER
    }
    pub fn dynamic(self) -> bool {
        matches!(
            self.ty,
            Ty::STORAGE_BUFFER_DYNAMIC | Ty::UNIFORM_BUFFER_DYNAMIC
        )
    }
    pub fn uniform(self) -> bool {
        matches!(self.ty, Ty::UNIFORM_BUFFER | Ty::UNIFORM_BUFFER_DYNAMIC)
    }
    pub fn inline(self) -> bool {
        self.ty == Ty::INLINE_UNIFORM_BLOCK
    }
    pub fn separate_tex(self) -> bool {
        matches!(
            self.ty,
            Ty::SAMPLED_IMAGE | Ty::SAMPLER | Ty::INPUT_ATTACHMENT | Ty::UNIFORM_TEXEL_BUFFER
        )
    }
    /// Images and texel buffers for loads and stores.
    pub fn stored(self) -> bool {
        matches!(self.ty, Ty::STORAGE_IMAGE | Ty::STORAGE_TEXEL_BUFFER)
    }
    pub fn range(self) -> std::ops::Range<usize> {
        let first = usize::from(self.first);
        let len = usize::from(self.count) / (if self.inline() { 4 } else { 1 });
        first..first + len
    }
}

#[derive(Default, PartialEq, Eq)]
pub(in crate::device) struct Layout {
    pub device: vk::Device,
    // Existing compute and sampling pipelines reflect a single output
    // buffer or combined sampler, independent of uniform bindings.
    pub binding: Option<u32>,
    pub late: bool,
    pub sampled: bool,
    pub(super) update_pool: bool,
    sampler: vk::Sampler,
    pub(super) immutable: Option<sampling::Settings>,
    slots: Vec<Slot>,
    pub(super) charge: pool::Counts,
    pub(super) values: u16,
    pub(super) words: u16,
}
impl Object for vk::DescriptorSetLayout {
    type Data = Arc<Layout>;
}
impl Layout {
    pub(in crate::device) fn immutable_sampler(&self) -> bool {
        self.immutable.is_some()
    }
    pub(super) fn slots(&self) -> &[Slot] {
        &self.slots
    }

    pub(super) fn slot(&self, name: u32) -> Option<Slot> {
        self.slots()
            .iter()
            .copied()
            .find(|s| s.name == name && s.count != 0)
    }

    pub(in crate::device) fn descriptor(&self, name: u32) -> Option<(Ty, u32, Stage)> {
        let s = self.slot(name)?;
        Some((s.ty, u32::from(s.count), s.stages))
    }

    pub(in crate::device) fn uniform(
        &self,
        name: u32,
        stage: Stage,
        offset: u32,
        bytes: u32,
    ) -> Result {
        let (_, _, stages) = self.descriptor(name).ok_or(INVALID)?;
        if !stages.contains(stage) {
            return Err(INVALID);
        }
        self.uniform_slot(name, offset, bytes).map(|_| ())
    }

    pub(super) fn uniform_slot(&self, name: u32, offset: u32, bytes: u32) -> Result<Slot> {
        let s = self.slot(name).ok_or(INVALID)?;
        let limit = if s.inline() {
            u64::from(s.count)
        } else if s.uniform() {
            UNIFORM_RANGE
        } else {
            return Err(INVALID);
        };
        if bytes == 0
            || !offset.is_multiple_of(4)
            || !bytes.is_multiple_of(4)
            || u64::from(offset) + u64::from(bytes) > limit
        {
            return Err(INVALID);
        }
        Ok(s)
    }

    pub(in crate::device) fn accepts(&self, binding: u32, first: u32, count: u32, ty: Ty) -> bool {
        self.span(binding, first, count)
            .is_some_and(|(s, _)| s.ty == ty)
    }

    // Consecutive nonempty bindings must agree in type, stage visibility
    // and flags. Immutable samplers can only be the sole primary binding.
    pub(super) fn span(
        &self,
        binding: u32,
        first: u32,
        count: u32,
    ) -> Option<(Slot, std::ops::Range<usize>)> {
        let slots = self.slots();
        let i = slots.binary_search_by_key(&binding, |s| s.name).ok()?;
        let start = slots[i];
        if count == 0
            || first >= u32::from(start.count)
            || start.inline() && !(first | count).is_multiple_of(4)
        {
            return None;
        }
        let mut needed = first.checked_add(count)?;
        for s in &slots[i..] {
            if s.count == 0 {
                continue;
            }
            if (start.ty, start.stages, start.late) != (s.ty, s.stages, s.late) {
                return None;
            }
            if needed <= u32::from(s.count) {
                let divisor = if start.inline() { 4 } else { 1 };
                let at = usize::from(start.first) + (first / divisor) as usize;
                return Some((start, at..at + (count / divisor) as usize));
            }
            needed -= u32::from(s.count);
        }
        None
    }
}

/// Whether a pipeline can have all these sets.
pub(in crate::device) fn validate_layouts<'a>(
    device: &Logical,
    sets: impl Iterator<Item = &'a Layout> + Clone,
) -> Result {
    let most = match device.kernels {
        Some(_) => GENERAL,
        None => PLAIN,
    };
    let images = match device.vk_fast {
        true => most.storage_images,
        false => Limit::total(1),
    };
    let texture = |s: Slot| matches!(s.ty, Ty::SAMPLED_IMAGE | Ty::UNIFORM_TEXEL_BUFFER);
    let kinds: [(&dyn Fn(Slot) -> bool, Limit); 10] = [
        (&Slot::uniform, most.uniform),
        (&|s| s.uniform() && s.dynamic(), most.uniform_dynamic),
        (&|s| s.uniform() && !s.dynamic(), most.uniform_fixed),
        (&Slot::storage, most.storage),
        (&|s| s.storage() && s.dynamic(), most.storage_dynamic),
        (&|s| s.combined() || s.ty == Ty::SAMPLER, most.samplers),
        (&|s| s.combined() || texture(s), most.sampled),
        (&Slot::stored, images),
        (&|s| s.ty == Ty::INPUT_ATTACHMENT, most.inputs),
        (&Slot::inline, most.inline),
    ];
    let slots = sets.flat_map(Layout::slots).copied();
    for (is, limit) in kinds {
        let (mut all, mut stages) = (0, [0; 32]);
        for s in slots.clone().filter(|&s| s.count != 0 && is(s)) {
            let count = if s.inline() { 1 } else { u32::from(s.count) };
            all += count;
            let used = (0..32).filter(|i| s.stages.as_raw() >> i & 1 != 0);
            used.for_each(|i| stages[i] += count);
        }
        if all > limit.all || stages.iter().any(|&n| n > limit.stage) {
            return Err(UNSUPPORTED);
        }
    }
    Ok(())
}

pub(super) unsafe fn parse_layout(
    device: vk::Device,
    info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
) -> Result<Layout> {
    // SAFETY: descriptions and their pNext chain are valid for this call.
    // Capture flags alongside each binding before sorting by binding number.
    unsafe {
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::DESCRIPTOR_SET_LAYOUT_CREATE_INFO {
            return Err(INVALID);
        }
        let pool = vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL;
        if info.binding_count as usize > MAX_BINDINGS || !pool.contains(info.flags) {
            return Err(UNSUPPORTED);
        }
        let mut layout = Layout {
            device,
            update_pool: info.flags.contains(pool),
            ..Default::default()
        };
        let bindings = items(info.p_bindings, info.binding_count)?;
        layout
            .slots
            .try_reserve_exact(bindings.len())
            .map_err(|_| OOM)?;
        layout.slots.resize(bindings.len(), Slot::default());
        let mut seen = false;
        chain(info.p_next, |kind, ptr| {
            if kind == vk::StructureType::DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO {
                if std::mem::replace(&mut seen, true) {
                    return Err(INVALID);
                }
                let flags = &*ptr.cast::<vk::DescriptorSetLayoutBindingFlagsCreateInfo<'_>>();
                if flags.binding_count != 0 && flags.binding_count != info.binding_count {
                    return Err(INVALID);
                }
                for (s, &f) in layout
                    .slots
                    .iter_mut()
                    .zip(items(flags.p_binding_flags, flags.binding_count)?)
                {
                    if !vk::DescriptorBindingFlags::UPDATE_AFTER_BIND.contains(f) {
                        return Err(UNSUPPORTED);
                    }
                    s.late = !f.is_empty();
                }
            }
            Ok(())
        })?;
        let d = device.get()?;
        let general = d.kernels.is_some();
        for (s, b) in layout.slots.iter_mut().zip(bindings) {
            s.name = b.binding;
            s.ty = b.descriptor_type;
            s.stages = b.stage_flags;
            s.count = b.descriptor_count.try_into().map_err(|_| UNSUPPORTED)?;
            let late = match s.ty {
                Ty::STORAGE_BUFFER | Ty::STORAGE_BUFFER_DYNAMIC => d.update_after_bind,
                Ty::COMBINED_IMAGE_SAMPLER if d.sampled => d.sampled_update,
                Ty::STORAGE_IMAGE if general || d.vector_ops().is_some() => false,
                Ty::STORAGE_TEXEL_BUFFER if general => false,
                Ty::SAMPLED_IMAGE | Ty::SAMPLER | Ty::UNIFORM_TEXEL_BUFFER if d.vk_fast => false,
                Ty::INPUT_ATTACHMENT if d.input_attachments && s.stages == Stage::FRAGMENT => false,
                Ty::UNIFORM_BUFFER | Ty::UNIFORM_BUFFER_DYNAMIC => d.uniform_update,
                Ty::INLINE_UNIFORM_BLOCK if d.inline => d.inline_update,
                _ => return Err(UNSUPPORTED),
            };
            if s.late && (!late || !layout.update_pool) {
                return Err(UNSUPPORTED);
            }
            if s.count == 0 {
                continue;
            }
            if s.inline() {
                if s.count > 256 || !s.count.is_multiple_of(4) {
                    return Err(UNSUPPORTED);
                }
            } else if s.stored() {
                if s.count != 1 || !general && s.stages != Stage::COMPUTE {
                    return Err(UNSUPPORTED);
                }
            } else if s.separate_tex() {
                if s.count != 1 || s.stages.is_empty() {
                    return Err(UNSUPPORTED);
                }
                if s.ty == Ty::SAMPLER && !b.p_immutable_samplers.is_null() {
                    return Err(UNSUPPORTED);
                }
            } else if s.combined() {
                let draws = Stage::VERTEX | Stage::FRAGMENT;
                if s.count != 1 || !general && !s.stages.intersects(draws) {
                    return Err(UNSUPPORTED);
                }
            } else if s.storage()
                && (s.count != 1 || !general && !s.stages.contains(Stage::COMPUTE))
            {
                return Err(UNSUPPORTED);
            }
        }
        // The first compilers know a single buffer or texture and only that.
        let used = || {
            layout
                .slots
                .iter()
                .zip(bindings)
                .filter(|(s, _)| s.count != 0)
        };
        let textures = used().filter(|(s, _)| s.combined()).count();
        let buffers = used().filter(|(s, _)| s.storage()).count();
        let mut primary = used().filter(|(s, _)| s.combined() || s.storage());
        layout.sampled = textures != 0;
        if textures + buffers > 1 {
            let known = general
                || d.vk_fast && textures <= 16 && buffers <= 4 && (textures == 0 || buffers == 0);
            if !known
                || primary.any(|(s, b)| s.late || s.combined() && !b.p_immutable_samplers.is_null())
            {
                return Err(UNSUPPORTED);
            }
        } else if let Some((s, b)) = primary.next() {
            layout.binding = Some(s.name);
            layout.late = s.late;
            if s.combined() && !b.p_immutable_samplers.is_null() {
                layout.sampler = items(b.p_immutable_samplers, 1)?[0];
                layout.immutable = Some(sampling::Sampler::immutable(device, layout.sampler)?);
            }
        }
        let slots = &mut layout.slots;
        slots.sort_unstable_by_key(|s| s.name);
        if slots.windows(2).any(|pair| pair[0].name == pair[1].name) {
            return Err(INVALID);
        }
        if slots.iter().any(|s| s.late) && slots.iter().any(|s| s.dynamic()) {
            return Err(UNSUPPORTED);
        }
        validate_layouts(d, std::iter::once(&layout))?;
        let mut next_delta = 0;
        for s in &mut layout.slots {
            if s.count == 0 {
                continue;
            }
            if s.inline() {
                s.first = layout.words;
                layout.words += s.count / 4;
            } else {
                s.first = layout.values;
                layout.values += s.count;
                if s.dynamic() {
                    s.dynamic_index = next_delta;
                    next_delta += s.count as u8;
                }
            }
        }
        layout.charge = pool::charge(&layout)?;
        Ok(layout)
    }
}
