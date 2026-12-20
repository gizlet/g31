//! Resolve the complete 2D grid on every replay. Only a typed compiler
//! token can calculate the storage span. No shader data or SSBO contents
//! are inspected for that proof.
use super::*;
use g31_abi::{VECTOR_IMAGE, VECTOR_UNIFORM, VectorDispatch, VectorInfo};

pub(super) fn pipeline(
    program: Arc<cache::Executable>,
    info: VectorInfo,
    ops: &'static g31_abi::Compute,
    layout: Arc<PipelineLayout>,
) -> Result<Pipeline> {
    let set = info.storage[0] as usize;
    if layout
        .sets
        .get(set)
        .is_none_or(|s| s.sampled || s.binding != Some(info.storage[1]))
    {
        return Err(INVALID);
    }
    let mut uniforms = Vec::new();
    let mut buffer_words = 0;
    if info.flags & VECTOR_UNIFORM != 0 {
        let [set, binding] = info.uniform;
        let slot = layout.sets.get(set as usize).ok_or(INVALID)?;
        slot.uniform(binding, vk::ShaderStageFlags::COMPUTE, 0, 16)?;
        if slot.descriptor(binding).ok_or(INVALID)?.0 != vk::DescriptorType::INLINE_UNIFORM_BLOCK {
            buffer_words = 4;
        }
        uniforms.try_reserve_exact(4).map_err(|_| OOM)?;
        for offset in [0, 4, 8, 12] {
            uniforms.push(g31_abi::UniformWord {
                set,
                binding,
                offset,
            });
        }
    }
    if info.flags & VECTOR_IMAGE != 0 {
        let [set, binding] = info.image;
        let slot = layout
            .sets
            .get(set as usize)
            .and_then(|s| s.descriptor(binding))
            .ok_or(INVALID)?;
        if slot
            != (
                vk::DescriptorType::STORAGE_IMAGE,
                1,
                vk::ShaderStageFlags::COMPUTE,
            )
        {
            return Err(INVALID);
        }
    }
    Ok(Pipeline::Compute(Arc::new(Kernel {
        program,
        ops,
        layout,
        set,
        bytes: 0,
        uniforms,
        buffer_words,
        local_x: info.local[0],
        indexed: true,
    })))
}
impl Kernel {
    pub(in crate::device) fn vector(&self) -> bool {
        matches!(self.program.profile, cache::Profile::Vector(..))
    }
    pub(super) fn image_slot(&self) -> Option<[u32; 2]> {
        if let cache::Profile::Vector(info, _) = self.program.profile
            && info.flags & VECTOR_IMAGE != 0
        {
            Some(info.image)
        } else {
            None
        }
    }
    pub(super) fn required_xy(&self, x: u32, y: u32) -> std::result::Result<u64, Error> {
        let cache::Profile::Vector(_, ops) = self.program.profile else {
            return if y == 1 {
                self.required(x)
            } else {
                Err(Error::InvalidRange)
            };
        };
        if !(1..=65535).contains(&x) || !(1..=512).contains(&y) {
            return Err(Error::InvalidRange);
        }
        // SAFETY: this program is owned by the table which compiled it.
        let bytes = unsafe { (ops.vector_storage_bytes)(self.program.raw, x, y) };
        if bytes == 0 || !bytes.is_multiple_of(16) {
            return Err(Error::InvalidRange);
        }
        Ok(bytes)
    }
}
impl Recorded {
    pub(super) fn image(&self) -> Result<Option<Arc<image::Binding>>> {
        let Some([set, binding]) = self.kernel.image_slot() else {
            return Ok(None);
        };
        let (_, bound) = self
            .inputs
            .iter()
            .find(|(i, _)| *i == set as usize)
            .ok_or(INVALID)?;
        let image = bound.storage_image(&self.kernel.layout, set as usize, binding)?;
        let cache::Profile::Vector(info, _) = self.kernel.program.profile else {
            return Err(INVALID);
        };
        if [self.groups_x, self.groups_y]
            .into_iter()
            .zip(info.local)
            .zip(image.size)
            .any(|((groups, local), extent)| groups.checked_mul(local).is_none_or(|n| n > extent))
        {
            return Err(INVALID);
        }
        Ok(Some(image))
    }
}
impl Invocation {
    pub(super) fn start_vector(
        &self,
        render: &crate::queue::Render,
        constants: &[u8],
    ) -> std::result::Result<g31_abi::Handle, Error> {
        let cache::Profile::Vector(info, ops) = self.kernel.program.profile else {
            return Err(Error::InvalidRange);
        };
        if self.indirect.is_some()
            || self.kernel.required_xy(self.groups_x, self.groups_y)? > self.output.range
            || !self.output.offset.is_multiple_of(16)
            || self.storage_image.is_some() != (info.flags & VECTOR_IMAGE != 0)
            || constants.len()
                != if info.flags & VECTOR_UNIFORM != 0 {
                    16
                } else {
                    0
                }
        {
            return Err(Error::InvalidRange);
        }
        // SAFETY: use the matching process-lifetime table on the render file.
        if !unsafe { render.api.compute_vector() }.is_some_and(|t| ptr::eq(t, ops)) {
            return Err(Error::ForeignFile);
        }
        let mut dispatch = VectorDispatch {
            storage: self.output.memory.bo,
            offset: self.output.offset,
            range: self.output.range,
            groups: [self.groups_x, self.groups_y],
            word_count: (constants.len() / 4) as u32,
            ..Default::default()
        };
        for (out, word) in dispatch.words.iter_mut().zip(constants.as_chunks::<4>().0) {
            *out = u32::from_le_bytes(*word);
        }
        if let Some(i) = &self.storage_image {
            dispatch.image = i.backing.memory.bo;
            dispatch.image_offset = i.backing.offset;
            dispatch.size = i.size;
            dispatch.stride = u32::try_from(i.stride).map_err(|_| Error::InvalidRange)?;
        }
        // SAFETY: this invocation pins every resolved allocation and the
        // compiled token until the returned GPU fence owns the submission.
        let fence =
            unsafe { (ops.submit_vector)(render.device, self.kernel.program.raw, &dispatch) };
        if fence.is_null() {
            return Err(Error::DeviceLost);
        }
        Ok(fence)
    }
}

#[cfg(test)]
mod tests;
