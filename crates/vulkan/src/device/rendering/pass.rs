//! Normalize the two core render-pass APIs to one color attachment.
//! External dependencies are ordered by the single serial submission queue.
use super::*;

pub(in crate::device) struct Pass {
    pub(super) device: vk::Device,
    pub(super) format: F,
    initial: L,
    active: L,
    final_layout: L,
    usage: U,
    load: Load,
}
impl Object for vk::RenderPass {
    type Data = Arc<Pass>;
}

fn layout_usage(layout: L, sync2: bool) -> Result<U> {
    match layout {
        L::PRESENT_SRC_KHR => Ok(U::empty()),
        L::TRANSFER_SRC_OPTIMAL => Ok(U::TRANSFER_SRC),
        L::TRANSFER_DST_OPTIMAL => Ok(U::TRANSFER_DST),
        _ => {
            attachment_layout(layout, sync2)?;
            Ok(U::COLOR_ATTACHMENT)
        }
    }
}

impl Pass {
    fn new(
        d: vk::Device,
        sync2: bool,
        a: vk::AttachmentDescription,
        active: L,
    ) -> Result<Arc<Self>> {
        if !a.flags.is_empty() || a.samples != vk::SampleCountFlags::TYPE_1 {
            return Err(UNSUPPORTED);
        }
        color_format(a.format)?;
        load_store(a.load_op, a.store_op)?;
        attachment_layout(active, sync2)?;
        let mut usage = U::COLOR_ATTACHMENT | layout_usage(a.final_layout, sync2)?;
        match a.initial_layout {
            L::UNDEFINED if a.load_op == Load::LOAD => return Err(INVALID),
            L::UNDEFINED | L::PREINITIALIZED => (),
            other => usage |= layout_usage(other, sync2)?,
        }
        Ok(Arc::new(Self {
            device: d,
            format: a.format,
            initial: a.initial_layout,
            active,
            final_layout: a.final_layout,
            usage,
            load: a.load_op,
        }))
    }

    pub(super) fn check(&self, d: vk::Device, target: &image::Binding) -> Result {
        if target.acquired.is_none()
            && (self.initial == L::PRESENT_SRC_KHR || self.final_layout == L::PRESENT_SRC_KHR)
        {
            return Err(INVALID);
        }
        if self.device != d || self.format != target.format || !target.usage.contains(self.usage) {
            return Err(INVALID);
        }
        Ok(())
    }
}

fn dependency(dep: &vk::SubpassDependency, sync2: bool) -> Result {
    if !matches!(
        (dep.src_subpass, dep.dst_subpass),
        (vk::SUBPASS_EXTERNAL, 0) | (0, vk::SUBPASS_EXTERNAL)
    ) || !vk::DependencyFlags::BY_REGION.contains(dep.dependency_flags)
    {
        return Err(UNSUPPORTED);
    }
    for (stage, access) in [
        (dep.src_stage_mask, dep.src_access_mask),
        (dep.dst_stage_mask, dep.dst_access_mask),
    ] {
        if !sync2 && stage.is_empty() {
            return Err(INVALID);
        }
        sync::barrier_scope(
            vk::PipelineStageFlags2::from_raw(stage.as_raw().into()),
            vk::AccessFlags2::from_raw(access.as_raw().into()),
        )?;
    }
    Ok(())
}

fn subpass(
    flags: vk::SubpassDescriptionFlags,
    point: vk::PipelineBindPoint,
    inputs: u32,
    colors: u32,
    preserve: u32,
) -> Result {
    if !flags.is_empty()
        || point != vk::PipelineBindPoint::GRAPHICS
        || inputs != 0
        || colors != 1
        || preserve != 0
    {
        return Err(UNSUPPORTED);
    }
    Ok(())
}

pub(super) unsafe extern "system" fn create1(
    d: vk::Device,
    info: *const vk::RenderPassCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::RenderPass,
) -> vk::Result {
    // SAFETY: all arrays and their elements are borrowed from this call.
    // Normalization stores only scalar metadata with the handle.
    status(|| unsafe {
        prepare(d, out)?;
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::RENDER_PASS_CREATE_INFO {
            return Err(INVALID);
        }
        if !info.p_next.is_null()
            || !info.flags.is_empty()
            || info.attachment_count != 1
            || info.subpass_count != 1
        {
            return Err(UNSUPPORTED);
        }
        let sync2 = d.get()?.synchronization2;
        for dep in items(info.p_dependencies, info.dependency_count)? {
            dependency(dep, sync2)?;
        }
        let s = &items(info.p_subpasses, 1)?[0];
        subpass(
            s.flags,
            s.pipeline_bind_point,
            s.input_attachment_count,
            s.color_attachment_count,
            s.preserve_attachment_count,
        )?;
        for opt in [s.p_depth_stencil_attachment, s.p_resolve_attachments] {
            if !opt.is_null() && items(opt, 1)?[0].attachment != vk::ATTACHMENT_UNUSED {
                return Err(UNSUPPORTED);
            }
        }
        let color = items(s.p_color_attachments, 1)?[0];
        if color.attachment != 0 {
            return Err(INVALID);
        }
        let pass = Pass::new(d, sync2, items(info.p_attachments, 1)?[0], color.layout)?;
        create(out, alloc, pass)
    })
}

fn reference(r: &vk::AttachmentReference2<'_>) -> Result {
    if r.s_type != vk::StructureType::ATTACHMENT_REFERENCE_2 {
        return Err(INVALID);
    }
    if !r.p_next.is_null() {
        return Err(UNSUPPORTED);
    }
    Ok(())
}

pub(super) unsafe extern "system" fn create2(
    d: vk::Device,
    info: *const vk::RenderPassCreateInfo2<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::RenderPass,
) -> vk::Result {
    status(|| unsafe {
        prepare(d, out)?;
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::RENDER_PASS_CREATE_INFO_2 {
            return Err(INVALID);
        }
        if !info.p_next.is_null()
            || !info.flags.is_empty()
            || info.attachment_count != 1
            || info.subpass_count != 1
            || info.correlated_view_mask_count != 0
        {
            return Err(UNSUPPORTED);
        }
        let sync2 = d.get()?.synchronization2;
        for dep in items(info.p_dependencies, info.dependency_count)? {
            if dep.s_type != vk::StructureType::SUBPASS_DEPENDENCY_2 {
                return Err(INVALID);
            }
            if !dep.p_next.is_null() || dep.view_offset != 0 {
                return Err(UNSUPPORTED);
            }
            dependency(
                &vk::SubpassDependency {
                    src_subpass: dep.src_subpass,
                    dst_subpass: dep.dst_subpass,
                    src_stage_mask: dep.src_stage_mask,
                    dst_stage_mask: dep.dst_stage_mask,
                    src_access_mask: dep.src_access_mask,
                    dst_access_mask: dep.dst_access_mask,
                    dependency_flags: dep.dependency_flags,
                },
                sync2,
            )?;
        }
        let s = &items(info.p_subpasses, 1)?[0];
        if s.s_type != vk::StructureType::SUBPASS_DESCRIPTION_2 {
            return Err(INVALID);
        }
        if !s.p_next.is_null() || s.view_mask != 0 {
            return Err(UNSUPPORTED);
        }
        subpass(
            s.flags,
            s.pipeline_bind_point,
            s.input_attachment_count,
            s.color_attachment_count,
            s.preserve_attachment_count,
        )?;
        for opt in [s.p_depth_stencil_attachment, s.p_resolve_attachments] {
            if !opt.is_null() {
                let other = &items(opt, 1)?[0];
                reference(other)?;
                if other.attachment != vk::ATTACHMENT_UNUSED {
                    return Err(UNSUPPORTED);
                }
            }
        }
        let color = &items(s.p_color_attachments, 1)?[0];
        reference(color)?;
        if color.attachment != 0 {
            return Err(INVALID);
        }
        let a = &items(info.p_attachments, 1)?[0];
        if a.s_type != vk::StructureType::ATTACHMENT_DESCRIPTION_2 {
            return Err(INVALID);
        }
        if !a.p_next.is_null() {
            return Err(UNSUPPORTED);
        }
        let attachment = vk::AttachmentDescription {
            flags: a.flags,
            format: a.format,
            samples: a.samples,
            load_op: a.load_op,
            store_op: a.store_op,
            stencil_load_op: a.stencil_load_op,
            stencil_store_op: a.stencil_store_op,
            initial_layout: a.initial_layout,
            final_layout: a.final_layout,
        };
        create(out, alloc, Pass::new(d, sync2, attachment, color.layout)?)
    })
}

pub(super) unsafe extern "system" fn granularity(
    d: vk::Device,
    pass: vk::RenderPass,
    out: *mut vk::Extent2D,
) {
    // The G31 tile extent is a performance hint. Full-target edge tiles
    // can be incomplete on either axis.
    if !out.is_null() && out.is_aligned() && unsafe { pass_format(d, pass) }.is_ok() {
        unsafe {
            out.write(vk::Extent2D {
                width: 16,
                height: 16,
            })
        }
    }
}

pub(super) unsafe fn scope(
    d: vk::Device,
    info: *const vk::RenderPassBeginInfo<'_>,
    contents: vk::SubpassContents,
) -> Result<Scope> {
    let info = unsafe { &items(info, 1)?[0] };
    if info.s_type != vk::StructureType::RENDER_PASS_BEGIN_INFO {
        return Err(INVALID);
    }
    if !info.p_next.is_null() || contents != vk::SubpassContents::INLINE {
        return Err(UNSUPPORTED);
    }
    let pass = unsafe { info.render_pass.get()? };
    let fb = unsafe { info.framebuffer.get()? };
    if fb.device != d || fb.format != pass.format {
        return Err(INVALID);
    }
    let view = fb.view.upgrade().ok_or(INVALID)?;
    let target = view.binding(d)?;
    pass.check(d, &target)?;
    full_area(info.render_area, &target)?;
    let clear = if pass.load == Load::CLEAR {
        if info.clear_value_count == 0 {
            return Err(INVALID);
        }
        Some(clear_word(unsafe { items(info.p_clear_values, 1)?[0] })?)
    } else {
        None
    };
    Ok(Scope {
        target,
        clear,
        dynamic: false,
        initial: (pass.initial != L::UNDEFINED).then_some(pass.initial),
        active: pass.active,
        final_layout: Some(pass.final_layout),
        references: Target {
            view: fb.view.clone(),
            traditional: Some((Arc::downgrade(pass), Arc::downgrade(fb))),
        },
    })
}

pub(super) unsafe extern "system" fn begin(
    cmd: vk::CommandBuffer,
    info: *const vk::RenderPassBeginInfo<'_>,
    contents: vk::SubpassContents,
) {
    unsafe { command::begin_render(cmd, cmd.get().and_then(|c| scope(c.device, info, contents))) }
}
pub(super) unsafe extern "system" fn begin2(
    cmd: vk::CommandBuffer,
    info: *const vk::RenderPassBeginInfo<'_>,
    subpass: *const vk::SubpassBeginInfo<'_>,
) {
    unsafe {
        let parsed = cmd.get().and_then(|c| {
            let s = &items(subpass, 1)?[0];
            if s.s_type != vk::StructureType::SUBPASS_BEGIN_INFO || !s.p_next.is_null() {
                return Err(INVALID);
            }
            scope(c.device, info, s.contents)
        });
        command::begin_render(cmd, parsed)
    }
}
pub(super) unsafe extern "system" fn end(cmd: vk::CommandBuffer) {
    unsafe { command::end_render(cmd, false) }
}
pub(super) unsafe extern "system" fn end2(
    cmd: vk::CommandBuffer,
    subpass: *const vk::SubpassEndInfo<'_>,
) {
    unsafe {
        if !items(subpass, 1).is_ok_and(|s| {
            s[0].s_type == vk::StructureType::SUBPASS_END_INFO && s[0].p_next.is_null()
        }) {
            command::record_op(cmd, |_, _| Err(INVALID));
            return;
        }
        end(cmd);
    }
}
