//! Descriptor metadata is stored in canonical binding order. Number gaps cost
//! no space. Inline data is counted in bytes at the API, in words internally.
use super::*;
use vk::ShaderStageFlags as Stage;
const STATIC: usize = 12;
pub(super) const DYNAMIC: usize = 8;
const INLINE: usize = 4;
const MAX_BINDINGS: usize = 1 + STATIC + DYNAMIC + INLINE + 16;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Slot {
    pub name: u32,
    pub ty: Ty,
    stages: Stage,
    pub count: u16,
    pub late: bool,
    pub first: u8,
    pub dynamic_index: u8,
}
impl Slot {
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
    pub fn range(self) -> std::ops::Range<usize> {
        let first = usize::from(self.first);
        let len = usize::from(self.count) / (if self.inline() { 4 } else { 1 });
        first..first + len
    }
}

#[derive(Clone, Copy, Eq)]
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
    slots: [Slot; MAX_BINDINGS],
    len: u8,
    pub(super) charge: pool::Counts,
    pub(super) values: u8,
    pub(super) words: u16,
}
impl PartialEq for Layout {
    fn eq(&self, other: &Self) -> bool {
        self.device == other.device
            && self.binding == other.binding
            && self.late == other.late
            && self.sampled == other.sampled
            && self.update_pool == other.update_pool
            && self.sampler == other.sampler
            && self.immutable == other.immutable
            && self.len == other.len
            && self.charge == other.charge
            && self.values == other.values
            && self.words == other.words
            && self.slots() == other.slots()
    }
}
impl Default for Layout {
    fn default() -> Self {
        Self {
            device: Default::default(),
            binding: None,
            late: false,
            sampled: false,
            update_pool: false,
            sampler: Default::default(),
            immutable: None,
            slots: [Slot::default(); MAX_BINDINGS],
            len: 0,
            charge: Default::default(),
            values: 0,
            words: 0,
        }
    }
}
impl Object for vk::DescriptorSetLayout {
    type Data = Arc<Layout>;
}
impl Layout {
    pub(in crate::device) fn immutable_sampler(&self) -> bool {
        self.immutable.is_some()
    }
    pub(super) fn slots(&self) -> &[Slot] {
        &self.slots[..usize::from(self.len)]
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

pub(in crate::device) fn validate_layouts(sets: &[Layout]) -> Result {
    let vk_fast = sets
        .first()
        .and_then(|l| unsafe { l.device.get().ok() })
        .is_some_and(|d| d.vk_fast);
    let max_storage_images = if vk_fast { 4 } else { 1 };
    let (mut fixed, mut dynamic, mut inline) = (0, 0, 0);
    let mut per_stage = [0usize; 32];
    let mut inputs = 0;
    let mut storage_images = 0;
    for &s in sets.iter().flat_map(Layout::slots) {
        if s.count == 0 {
            continue;
        }
        if s.ty == Ty::INPUT_ATTACHMENT {
            inputs += u32::from(s.count);
            if inputs > g31_abi::vk::MAX_INPUT_ATTACHMENTS {
                return Err(UNSUPPORTED);
            }
        } else if s.ty == Ty::STORAGE_IMAGE {
            storage_images += usize::from(s.count);
            if storage_images > max_storage_images {
                return Err(UNSUPPORTED);
            }
        } else if s.inline() {
            inline += 1;
        } else if s.uniform() {
            let n = usize::from(s.count);
            if s.dynamic() {
                dynamic += n;
            } else {
                fixed += n;
            }
            let mut bits = s.stages.as_raw();
            while bits != 0 {
                let stage = &mut per_stage[bits.trailing_zeros() as usize];
                *stage += n;
                if *stage > STATIC {
                    return Err(UNSUPPORTED);
                }
                bits &= bits - 1;
            }
        }
        if fixed > STATIC || dynamic > DYNAMIC || inline > INLINE {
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
            len: info.binding_count as u8,
            ..Default::default()
        };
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
        let mut combined_samplers = 0usize;
        let mut storage_buffers = 0usize;
        for (s, b) in layout
            .slots
            .iter_mut()
            .zip(items(info.p_bindings, info.binding_count)?)
        {
            s.name = b.binding;
            s.ty = b.descriptor_type;
            s.stages = b.stage_flags;
            s.count = b.descriptor_count.try_into().map_err(|_| UNSUPPORTED)?;
            let late = match s.ty {
                Ty::STORAGE_BUFFER | Ty::STORAGE_BUFFER_DYNAMIC => d.update_after_bind,
                Ty::COMBINED_IMAGE_SAMPLER if d.sampled => d.sampled_update,
                Ty::STORAGE_IMAGE if d.vector_ops().is_some() => false,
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
            } else if s.ty == Ty::STORAGE_IMAGE {
                if s.count != 1 || s.stages != Stage::COMPUTE {
                    return Err(UNSUPPORTED);
                }
            } else if s.separate_tex() {
                if s.count != 1 || s.stages.is_empty() {
                    return Err(UNSUPPORTED);
                }
                if s.ty == Ty::SAMPLER && !b.p_immutable_samplers.is_null() {
                    return Err(UNSUPPORTED);
                }
            } else if s.ty == Ty::COMBINED_IMAGE_SAMPLER {
                let draws = Stage::VERTEX | Stage::FRAGMENT;
                if s.count != 1 || !s.stages.intersects(draws) || storage_buffers != 0 {
                    return Err(UNSUPPORTED);
                }
                combined_samplers += 1;
                if combined_samplers == 1 {
                    if layout.binding.replace(b.binding).is_some() {
                        return Err(UNSUPPORTED);
                    }
                    layout.late = s.late;
                    layout.sampled = true;
                    if !b.p_immutable_samplers.is_null() {
                        layout.sampler = items(b.p_immutable_samplers, 1)?[0];
                        layout.immutable =
                            Some(sampling::Sampler::immutable(device, layout.sampler)?);
                    }
                } else {
                    if !d.vk_fast
                        || combined_samplers > 16
                        || s.late
                        || layout.late
                        || !layout.sampled
                        || layout.immutable.is_some()
                        || !b.p_immutable_samplers.is_null()
                    {
                        return Err(UNSUPPORTED);
                    }
                    layout.binding = None;
                }
            } else if !s.uniform() {
                if s.count != 1 || combined_samplers != 0 || !s.stages.contains(Stage::COMPUTE) {
                    return Err(UNSUPPORTED);
                }
                storage_buffers += 1;
                if storage_buffers == 1 {
                    if layout.binding.replace(b.binding).is_some() {
                        return Err(UNSUPPORTED);
                    }
                    layout.late = s.late;
                    layout.sampled = false;
                } else {
                    if !d.vk_fast || storage_buffers > 4 || s.late || layout.late || layout.sampled
                    {
                        return Err(UNSUPPORTED);
                    }
                    layout.binding = None;
                }
            }
        }
        let slots = &mut layout.slots[..usize::from(layout.len)];
        slots.sort_unstable_by_key(|s| s.name);
        if slots.windows(2).any(|pair| pair[0].name == pair[1].name) {
            return Err(INVALID);
        }
        if slots.iter().any(|s| s.late) && slots.iter().any(|s| s.dynamic()) {
            return Err(UNSUPPORTED);
        }
        validate_layouts(std::slice::from_ref(&layout))?;
        let mut next_delta = 0;
        for s in &mut layout.slots[..usize::from(layout.len)] {
            if s.count == 0 {
                continue;
            }
            if s.inline() {
                // At most four 64-word blocks. The last start is <=255.
                s.first = layout.words as u8;
                layout.words += s.count / 4;
            } else {
                s.first = layout.values;
                layout.values += s.count as u8;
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
