//! Per-link UBO assignments and the immutable gather plan for draw-time
//! input words. Reflecting a 16 KiB block never needs a 16 KiB push area.
use super::*;
use crate::gl::vertex;
use graphics::blocks::{Block, Uniform};

pub(in crate::gl) const PER_STAGE: usize = 12;
pub(super) const COMBINED: usize = 2 * PER_STAGE;

pub(super) struct Gather {
    block: usize,
    offsets: Vec<u32>,
    lanes: Vec<usize>,
}

impl Gather {
    pub(super) fn plan(program: &Program) -> Result<Vec<Self>> {
        let interface = program.blocks();
        let mut plan = Vec::new();
        plan.try_reserve_exact(interface.blocks.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        let mut assigned = 0;
        for (block, info) in interface.blocks.iter().enumerate() {
            let count = interface.words.iter().filter(|v| v.block == block).count();
            if count == 0 {
                continue;
            }
            let mut offsets = Vec::new();
            let mut lanes = Vec::new();
            offsets
                .try_reserve_exact(count)
                .map_err(|_| OUT_OF_MEMORY)?;
            lanes.try_reserve_exact(count).map_err(|_| OUT_OF_MEMORY)?;
            for (lane, word) in interface.words.iter().enumerate() {
                if word.block == block {
                    if !word.offset.is_multiple_of(4)
                        || word.offset.checked_add(4).is_none_or(|end| end > info.size)
                    {
                        return Err(INVALID_OPERATION);
                    }
                    offsets.push(word.offset);
                    lanes.push(lane);
                }
            }
            assigned += count;
            plan.push(Self {
                block,
                offsets,
                lanes,
            });
        }
        if assigned != interface.words.len() {
            return Err(INVALID_OPERATION);
        }
        Ok(plan)
    }

    pub(super) fn fill(
        &self,
        c: &Binding,
        program: &Program,
        bindings: &[u32],
        dst: &mut [f32],
    ) -> Result<()> {
        let info = &program.blocks().blocks[self.block];
        let bits =
            vertex::uniform_words(c, bindings[self.block], info.size as usize, &self.offsets)?;
        if bits.len() != self.lanes.len() {
            return Err(INVALID_OPERATION);
        }
        for (&index, word) in self.lanes.iter().zip(bits) {
            dst[index] = f32::from_bits(word);
        }
        Ok(())
    }
}

impl Link {
    pub(in crate::gl) fn blocks(&self) -> &[Block] {
        self.binary().map_or(&[], |p| p.blocks().blocks.as_slice())
    }

    pub(in crate::gl) fn member_base(&self) -> usize {
        self.binary().map_or(0, |p| {
            p.uniforms().len() + usize::from(p.sampler().is_some())
        })
    }

    pub(in crate::gl) fn member(&self, index: usize) -> Option<&Uniform> {
        self.binary()
            .ok()?
            .blocks()
            .uniforms
            .get(index.checked_sub(self.member_base())?)
    }

    pub(in crate::gl) fn block_binding(&self, index: usize) -> Result<u32> {
        let executable = self
            .executable
            .as_ref()
            .ok_or(INVALID_OPERATION)?
            .graphics()?;
        if index >= executable.program.blocks().blocks.len() {
            return Err(INVALID_VALUE);
        }
        Ok(lock(&executable.values).bindings[index])
    }

    pub(in crate::gl) fn assign(&self, index: u32, binding: u32, client: Client) -> Result<()> {
        if binding >= vertex::uniform_binding_limit(client) || index as usize >= self.blocks().len()
        {
            return Err(INVALID_VALUE);
        }
        let executable = self
            .executable
            .as_ref()
            .ok_or(INVALID_OPERATION)?
            .graphics()?;
        lock(&executable.values).bindings[index as usize] = binding;
        Ok(())
    }
}
