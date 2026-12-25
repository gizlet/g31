//! Resolve uniform sources at the point defined by their ownership.
//! Descriptor bytes are copied on admission. A buffer's address is pinned
//! at admission and its contents are read after preceding work retires.
use super::*;
use binding::Uniform;
use g31_abi::{UniformWord, Uniforms};
#[cfg(test)]
mod tests;

pub(super) fn reflect(
    d: &Logical,
    raw: g31_abi::Handle,
    layout: &PipelineLayout,
    push: usize,
) -> Result<Vec<UniformWord>> {
    let Some(ops) = d.uniform_ops else {
        return Ok(Vec::new());
    };
    if let Some(render) = &d.queue.backend.render
        && let Some(table) = unsafe { render.api.compute_robust() }
    {
        // The shader's entire declared block must fit the device limit.
        // Its active word offsets are checked against the descriptor later.
        for index in 0..=4096 {
            let mut block = g31_abi::UniformBlock::default();
            match unsafe { (table.uniform_block)(raw, index, &mut block) } {
                0 => break,
                1 if index < 4096 && block.bytes > 0 => (),
                _ => return Err(INVALID),
            }
            let inline = layout
                .sets
                .get(block.set as usize)
                .and_then(|set| set.descriptor(block.binding))
                .is_some_and(|(ty, _, _)| ty == vk::DescriptorType::INLINE_UNIFORM_BLOCK);
            if u64::from(block.bytes) > binding::UNIFORM_RANGE || inline && block.bytes > 256 {
                return Err(INVALID);
            }
        }
    }
    let mut inputs = Uniforms::default();
    // SAFETY: the pipeline owns the live core token and this output.
    if !unsafe { (ops.uniforms)(raw, &mut inputs) } {
        return Err(INVALID);
    }
    let words = inputs.words.get(..inputs.count as usize).ok_or(INVALID)?;
    if push + 4 * words.len() > MAX_PUSH {
        return Err(UNSUPPORTED);
    }
    for word in words {
        if !word.offset.is_multiple_of(4) {
            return Err(INVALID);
        }
        let set = layout.sets.get(word.set as usize).ok_or(INVALID)?;
        set.uniform(word.binding, vk::ShaderStageFlags::COMPUTE, word.offset, 4)?;
    }
    let mut owned = Vec::new();
    owned.try_reserve_exact(words.len()).map_err(|_| OOM)?;
    owned.extend_from_slice(words);
    Ok(owned)
}

impl Kernel {
    pub(in crate::device) fn capture_uniforms(
        &self,
        sets: &[Option<Bound>],
    ) -> Result<Vec<(usize, Bound)>> {
        let mut captured = Vec::new();
        let mut mask = 0u32;
        if let Some([set, _]) = self.image_slot() {
            mask |= 1u32.checked_shl(set).ok_or(INVALID)?;
        }
        for input in &self.uniforms {
            mask |= 1u32.checked_shl(input.set).ok_or(INVALID)?;
        }
        captured
            .try_reserve_exact(mask.count_ones() as usize)
            .map_err(|_| OOM)?;
        while mask != 0 {
            let index = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let set = sets
                .get(index)
                .and_then(Option::as_ref)
                .filter(|b| b.valid_for(&self.layout, index))
                .ok_or(INVALID)?;
            captured.push((index, set.clone()));
        }
        Ok(captured)
    }
}
impl Recorded {
    fn read(&self, word: &UniformWord, admission: bool) -> Result<Option<Uniform>> {
        let set = word.set as usize;
        let (_, bound) = self
            .inputs
            .iter()
            .find(|(index, _)| *index == set)
            .ok_or(INVALID)?;
        bound.uniform(
            &self.kernel.layout,
            set,
            word.binding,
            word.offset,
            admission,
        )
    }
    pub(super) fn check_inputs(&self) -> Result {
        self.image()?;
        for word in &self.kernel.uniforms {
            self.read(word, false)?;
        }
        Ok(())
    }
    pub(crate) fn retained_bytes(&self) -> usize {
        // Bound both the recording and the largest submit-time snapshot,
        // including per-word allocation pins for the buffer-backed case.
        self.push.capacity()
            + self.push.len()
            + self.inputs.capacity() * size_of::<(usize, Bound)>()
            + self.kernel.uniforms.len() * 4
            + self.kernel.buffer_words * size_of::<(usize, View)>()
    }
    pub(super) fn inputs(&self) -> std::result::Result<Parameters, Error> {
        let mut push = Vec::new();
        let mut reads = Vec::new();
        reads
            .try_reserve_exact(self.kernel.buffer_words)
            .map_err(|_| Error::OutOfMemory)?;
        push.try_reserve_exact(self.push.len() + 4 * self.kernel.uniforms.len())
            .map_err(|_| Error::OutOfMemory)?;
        push.extend_from_slice(&self.push);
        for word in &self.kernel.uniforms {
            match self
                .read(word, true)
                .map_err(|e| {
                    if e == OOM {
                        Error::OutOfMemory
                    } else {
                        Error::StaleObject
                    }
                })?
                .ok_or(Error::StaleObject)?
            {
                Uniform::Inline(bytes) => push.extend_from_slice(&bytes),
                Uniform::Buffer(view)
                    if view.range == 4 && reads.len() < self.kernel.buffer_words =>
                {
                    reads.push((push.len(), view));
                    push.extend_from_slice(&[0; 4]);
                }
                _ => return Err(Error::InvalidRange),
            }
        }
        Ok(Parameters { push, reads })
    }
}
pub(super) struct Parameters {
    pub push: Vec<u8>,
    pub reads: Vec<(usize, View)>,
}

impl Invocation {
    pub(super) fn constants<'a>(
        &'a self,
        render: &crate::queue::Render,
        storage: &'a mut [u8; MAX_PUSH],
    ) -> std::result::Result<&'a [u8], Error> {
        if self.reads.is_empty() {
            return Ok(&self.push);
        }
        let data = storage
            .get_mut(..self.push.len())
            .ok_or(Error::InvalidRange)?;
        data.copy_from_slice(&self.push);
        // SAFETY: this is the root table of the checked render backend.
        let ops = unsafe { render.api.compute_uniforms() }.ok_or(Error::DeviceLost)?;
        for (at, source) in &self.reads {
            let mut value = 0;
            // SAFETY: the retained view pins this BO. Synchronization and
            // ownership were checked before the first worker-side read.
            if !unsafe {
                (ops.read_uniform)(render.device, source.memory.bo, source.offset, &mut value)
            } {
                return Err(Error::DeviceLost);
            }
            data[*at..*at + 4].copy_from_slice(&value.to_le_bytes());
        }
        Ok(data)
    }
}
