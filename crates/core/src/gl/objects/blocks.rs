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
        plan: &[Self],
        c: &Binding,
        program: &Program,
        bindings: &[u32],
        dst: &mut [f32],
    ) -> Result<()> {
        let mut requests = [vertex::UniformRead::default(); COMBINED];
        let active = requests.get_mut(..plan.len()).ok_or(INVALID_OPERATION)?;
        for (req, input) in active.iter_mut().zip(plan) {
            *req = vertex::UniformRead {
                binding: bindings[input.block],
                size: program.blocks().blocks[input.block].size as usize,
                offsets: &input.offsets,
                lanes: &input.lanes,
            };
        }
        vertex::gather_uniforms(c, active, dst)
    }
}

impl Link {
    pub(in crate::gl) fn blocks(&self) -> &[Block] {
        self.binary().map_or(&[], |p| p.blocks().blocks.as_slice())
    }

    /// The members of blocks have numbers behind those of all other uniforms.
    pub(in crate::gl) fn member_base(&self) -> usize {
        self.binary().map_or(0, |p| {
            let images = crate::gl::interface::images(p).len();
            p.public_uniforms().len() + p.sampler_count() + images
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
            .linked()?;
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
            .linked()?;
        let mut values = lock(&executable.values);
        values.bindings[index as usize] = binding;
        values.changes = values.changes.wrapping_add(1);
        Ok(())
    }
}
