//! Validate the complete supported state before passing a pair of SPIR-V
//! modules across the driver ABI. Pipeline creation owns no input pointers.
use super::*;
use pipeline::creation::{self, Description, Request};
use vk::StructureType as Ty;

#[cfg(test)]
mod tests;

unsafe fn target(
    request: &Request<'_>,
    info: &vk::GraphicsPipelineCreateInfo<'_>,
) -> Result<(vk::Format, bool)> {
    let dynamic = info.render_pass == vk::RenderPass::null();
    if !dynamic {
        if info.subpass != 0 || request.rendering.is_some() {
            return Err(UNSUPPORTED);
        }
        // This fallback has no depth/stencil state. A failed general
        // pipeline must never lose its attachment tests on this path.
        if request.logical.vk_fast
            && unsafe { rendering::pass_vk_info(request.device, info.render_pass, info.subpass)? }
                .1
                .is_some()
        {
            return Err(UNSUPPORTED);
        }
        return Ok((
            unsafe { rendering::pass_format(request.device, info.render_pass)? },
            false,
        ));
    }
    if !request.logical.dynamic_rendering {
        return Err(UNSUPPORTED);
    }
    let r = request.rendering.as_ref().ok_or(INVALID)?;
    if r.view_mask != 0
        || r.color_attachment_count != 1
        || r.depth_attachment_format != vk::Format::UNDEFINED
        || r.stencil_attachment_format != vk::Format::UNDEFINED
    {
        return Err(UNSUPPORTED);
    }
    let f = unsafe { items(r.p_color_attachment_formats, 1)? }[0];
    if !image::formats(f)
        .linear_tiling_features
        .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
    {
        return Err(UNSUPPORTED);
    }
    Ok((f, true))
}

impl Description for vk::GraphicsPipelineCreateInfo<'_> {
    const STAGES: u32 = 2;
    fn parameters(&self) -> (vk::PipelineCreateFlags, *const c_void) {
        (self.flags, self.p_next)
    }
    unsafe fn build(&self, request: &mut Request<'_>) -> Result<pipeline::Pipeline> {
        if request.logical.vk_fast {
            // Keep existing four-sample color pipelines on the direct vertex
            // path, which also supports indirect draws, partial render areas
            // and standalone clears between draws. Depth and blend require
            // the general streamed pass.
            if !self.render_pass.is_null()
                && self.subpass == 0
                && unsafe { rendering::pass_samples(request.device, self.render_pass) }
                    .is_ok_and(|s| s == vk::SampleCountFlags::TYPE_4)
            {
                return match unsafe { compile(self, request) } {
                    Err(UNSUPPORTED) => unsafe { vk_fast::try_compile(self, request) },
                    result => result,
                };
            }
            if let Ok(p) = unsafe { vk_fast::try_compile(self, request) } {
                return Ok(p);
            }
        }
        unsafe { compile(self, request) }
    }
}

unsafe fn compile(
    info: &vk::GraphicsPipelineCreateInfo<'_>,
    request: &mut Request<'_>,
) -> Result<pipeline::Pipeline> {
    let device = request.device;
    let abi = table(
        request
            .logical
            .queue
            .backend
            .render
            .as_ref()
            .ok_or(UNSUPPORTED)?,
    )
    .ok_or(UNSUPPORTED)?;
    if info.s_type != Ty::GRAPHICS_PIPELINE_CREATE_INFO {
        return Err(INVALID);
    }
    if info.stage_count != 2 {
        return Err(UNSUPPORTED);
    }
    let (format, dynamic) = unsafe { target(request, info)? };
    let layout = unsafe { info.layout.get()? };
    if layout.device != device {
        return Err(INVALID);
    }
    // SAFETY: the application supplies each referenced descriptor and array
    // through the end of pipeline creation. Every count is checked first.
    unsafe {
        macro_rules! state {
            ($p:expr,$tag:ident) => {{
                let state = &items($p, 1)?[0];
                if state.s_type != Ty::$tag {
                    return Err(INVALID);
                }
                if !state.flags.is_empty() || !state.p_next.is_null() {
                    return Err(UNSUPPORTED);
                }
                state
            }};
        }
        let v = state!(
            info.p_vertex_input_state,
            PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO
        );
        if v.vertex_binding_description_count != 1 || v.vertex_attribute_description_count != 1 {
            return Err(UNSUPPORTED);
        }
        let b = items(v.p_vertex_binding_descriptions, 1)?[0];
        let a = items(v.p_vertex_attribute_descriptions, 1)?[0];
        if b.binding != 0
            || b.input_rate != vk::VertexInputRate::VERTEX
            || a.binding != 0
            || a.location != 0
            || a.format != vk::Format::R32G32_SFLOAT
            || a.offset > 2047
        {
            return Err(UNSUPPORTED);
        }
        let assembly = state!(
            info.p_input_assembly_state,
            PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO
        );
        if assembly.topology != vk::PrimitiveTopology::TRIANGLE_LIST
            || assembly.primitive_restart_enable != 0
        {
            return Err(UNSUPPORTED);
        }
        let raster = state!(
            info.p_rasterization_state,
            PIPELINE_RASTERIZATION_STATE_CREATE_INFO
        );
        if raster.depth_clamp_enable != 0
            || raster.rasterizer_discard_enable != 0
            || raster.polygon_mode != vk::PolygonMode::FILL
            || !raster.cull_mode.is_empty()
            || raster.depth_bias_enable != 0
            || raster.line_width != 1.0
        {
            return Err(UNSUPPORTED);
        }
        let samples = state!(
            info.p_multisample_state,
            PIPELINE_MULTISAMPLE_STATE_CREATE_INFO
        );
        let count = samples.rasterization_samples;
        if !matches!(
            count,
            vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4
        ) || samples.sample_shading_enable != 0
            || samples.alpha_to_coverage_enable > 1
            || (count == vk::SampleCountFlags::TYPE_1 && samples.alpha_to_coverage_enable != 0)
            || samples.alpha_to_one_enable != 0
        {
            return Err(UNSUPPORTED);
        }
        if !dynamic && rendering::pass_samples(device, info.render_pass)? != count {
            return Err(INVALID);
        }
        let mask = if samples.p_sample_mask.is_null() {
            u32::MAX
        } else {
            items(samples.p_sample_mask, 1)?[0]
        };
        let mask = mask & ((1 << count.as_raw()) - 1);
        // No depth/stencil attachment is permitted by either target path.
        // Vulkan ignores pDepthStencilState and pTessellationState here.
        let blend = state!(
            info.p_color_blend_state,
            PIPELINE_COLOR_BLEND_STATE_CREATE_INFO
        );
        if blend.logic_op_enable != 0 || blend.attachment_count != 1 {
            return Err(UNSUPPORTED);
        }
        let write = items(blend.p_attachments, 1)?[0];
        if write.blend_enable != 0 || write.color_write_mask != vk::ColorComponentFlags::RGBA {
            return Err(UNSUPPORTED);
        }
        let (mut dyn_view, mut dyn_scissor, mut dynamic_stride) = (false, false, false);
        if !info.p_dynamic_state.is_null() {
            let states = state!(info.p_dynamic_state, PIPELINE_DYNAMIC_STATE_CREATE_INFO);
            for value in items(states.p_dynamic_states, states.dynamic_state_count)? {
                match *value {
                    vk::DynamicState::VIEWPORT if !dyn_view => dyn_view = true,
                    vk::DynamicState::SCISSOR if !dyn_scissor => dyn_scissor = true,
                    vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE if !dynamic_stride => {
                        dynamic_stride = true
                    }
                    _ => return Err(UNSUPPORTED),
                }
            }
        }
        if !dynamic_stride && (b.stride > 2048 || !b.stride.is_multiple_of(4)) {
            return Err(UNSUPPORTED);
        }
        let view = state!(info.p_viewport_state, PIPELINE_VIEWPORT_STATE_CREATE_INFO);
        if view.viewport_count != 1 || view.scissor_count != 1 {
            return Err(UNSUPPORTED);
        }
        let viewport = if dyn_view {
            None
        } else {
            Some(viewport(&items(view.p_viewports, 1)?[0])?)
        };
        let scissor = if dyn_scissor {
            None
        } else {
            Some(scissor(&items(view.p_scissors, 1)?[0])?)
        };
        let mut stages = [None; 2];
        for stage in items(info.p_stages, 2)? {
            if stage.s_type != Ty::PIPELINE_SHADER_STAGE_CREATE_INFO || stage.p_name.is_null() {
                return Err(INVALID);
            }
            subgroup::Launch::stage(request.logical, stage)?;
            let i = match stage.stage {
                vk::ShaderStageFlags::VERTEX => 0,
                vk::ShaderStageFlags::FRAGMENT => 1,
                _ => return Err(UNSUPPORTED),
            };
            let module = stage.module.get()?;
            if module.device != device || stages[i].is_some() {
                return Err(INVALID);
            }
            if !pipeline::specializations::collect(&module.words, stage.p_specialization_info)?
                .is_empty()
            {
                return Err(UNSUPPORTED);
            }
            stages[i] = Some((&module.words, stage.p_name));
        }
        let [Some((v, vs)), Some((f, fs))] = stages else {
            return Err(INVALID);
        };
        let key = cache::Key::graphics(v, CStr::from_ptr(vs), f, CStr::from_ptr(fs))?;
        let program = request.executable(key)?;
        let (mut set, mut binding) = (0u32, 0u32);
        let sampled = match (abi.sampled_binding)(program.raw, &mut set, &mut binding) {
            0 => None,
            1 if layout
                .sets
                .get(set as usize)
                .is_some_and(|l| l.sampled && l.binding == Some(binding)) =>
            {
                Some(set as usize)
            }
            _ => return Err(INVALID),
        };
        Ok(pipeline::Pipeline::Graphics(Arc::new(Pipeline {
            device,
            program,
            layout: layout.clone(),
            sampled,
            format,
            samples: count,
            mask,
            alpha_to_coverage: samples.alpha_to_coverage_enable != 0,
            dynamic,
            stride: b.stride,
            dynamic_stride,
            offset: a.offset,
            viewport,
            scissor,
        })))
    }
}

pub(super) unsafe extern "system" fn create_graphics(
    device: vk::Device,
    cache: vk::PipelineCache,
    count: u32,
    infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Pipeline,
) -> vk::Result {
    unsafe { creation::batch(device, cache, count, infos, alloc, out) }
}
