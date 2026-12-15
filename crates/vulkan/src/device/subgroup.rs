//! The G31 has a fixed four-thread compute warp. Size requests never
//! select a different machine program. Validate stage state on every
//! pipeline, then check the specialized workgroup even on a cache hit.
use super::*;
use vk::{PipelineShaderStageCreateFlags as Flags, ShaderStageFlags as Stage};

pub(crate) const SIZE: u32 = g31_abi::SUBGROUP_SIZE;
pub(crate) const MAX_LOCAL: u32 = 64;
pub(crate) const MAX_GROUPS: u32 = MAX_LOCAL / SIZE;

pub(super) struct Launch {
    full: bool,
}

impl Launch {
    /// The caller owns the complete, readable stage chain for this call.
    pub(super) unsafe fn stage(
        d: &Logical,
        stage: &vk::PipelineShaderStageCreateInfo<'_>,
    ) -> Result<Self> {
        let varying = Flags::ALLOW_VARYING_SUBGROUP_SIZE;
        let full = Flags::REQUIRE_FULL_SUBGROUPS;
        let compute = stage.stage == Stage::COMPUTE;
        if !(varying | full).contains(stage.flags)
            || stage.flags.contains(varying) && !d.size_control
            || stage.flags.contains(full) && !(compute && d.full_subgroups)
        {
            return Err(UNSUPPORTED);
        }
        let mut seen = false;
        unsafe {
            chain(stage.p_next, |kind, p| {
                if kind
                    != vk::StructureType::PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
                {
                    return Err(UNSUPPORTED);
                }
                if seen || stage.flags.contains(varying) {
                    return Err(INVALID);
                }
                seen = true;
                let required = (*p.cast::<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo>())
                    .required_subgroup_size;
                if !d.size_control || !compute || required != SIZE {
                    return Err(UNSUPPORTED);
                }
                Ok(())
            })?;
        }
        Ok(Self {
            full: stage.flags.contains(full),
        })
    }

    pub(super) fn check(&self, local: u32) -> Result {
        // Default, varying and explicitly required subgroup sizes all
        // have the same value. Partial final subgroups remain legal
        // when REQUIRE_FULL_SUBGROUPS is absent.
        if !(1..=SIZE * MAX_GROUPS).contains(&local) || self.full && !local.is_multiple_of(SIZE) {
            return Err(INVALID);
        }
        Ok(())
    }
}
