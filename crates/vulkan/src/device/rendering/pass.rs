//! Normalize both render-pass APIs to one color attachment and an optional
//! single-sample resolve. Attachment numbers need not follow subpass order.
//! External dependencies are ordered by the single serial submission queue.
use super::*;

pub(in crate::device) struct Pass {
    pub(in crate::device) device: vk::Device,
    pub(super) color: Attachment,
    resolve: Option<Attachment>,
    pub(super) compatible: Arc<Compatibility>,
}

// Canonical for both create APIs. The current single subpass has one
// color slot and at most one same-format, single-sample resolve. The
// color index and count therefore fix all attachment descriptions'
// format/sample pairs. Layouts and load/store ops can vary at begin.
#[derive(PartialEq, Eq)]
pub(super) struct Compatibility {
    format: F,
    samples: Samples,
    color_index: usize,
    pub(super) count: u32,
    dependencies: Vec<[u32; 7]>,
}
pub(super) struct Attachment {
    index: usize,
    pub(super) description: vk::AttachmentDescription,
    active: L,
    usage: U,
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

impl Attachment {
    fn new(
        sync2: bool,
        descriptions: &[vk::AttachmentDescription],
        reference: vk::AttachmentReference,
    ) -> Result<Self> {
        let index = reference.attachment as usize;
        let a = *descriptions.get(index).ok_or(INVALID)?;
        let active = reference.layout;
        if !a.flags.is_empty() || !matches!(a.samples, Samples::TYPE_1 | Samples::TYPE_4) {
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
        Ok(Self {
            index,
            description: a,
            active,
            usage,
        })
    }

    fn binding(&self, fb: &Framebuffer, views: &framebuffer::Views) -> Result<Arc<image::Binding>> {
        let target = fb.binding(views, self.index)?;
        let a = self.description;
        if target.acquired.is_none()
            && (a.initial_layout == L::PRESENT_SRC_KHR || a.final_layout == L::PRESENT_SRC_KHR)
        {
            return Err(INVALID);
        }
        if a.format != target.format
            || a.samples != target.samples
            || !target.usage.contains(self.usage)
        {
            return Err(INVALID);
        }
        Ok(target)
    }

    fn initial(&self) -> Option<L> {
        let layout = self.description.initial_layout;
        (layout != L::UNDEFINED).then_some(layout)
    }
}

impl Pass {
    fn new(
        d: vk::Device,
        sync2: bool,
        descriptions: &[vk::AttachmentDescription],
        color: vk::AttachmentReference,
        resolve: Option<vk::AttachmentReference>,
        dependencies: Vec<[u32; 7]>,
    ) -> Result<Arc<Self>> {
        let color = Attachment::new(sync2, descriptions, color)?;
        let resolve = resolve
            .filter(|r| r.attachment != vk::ATTACHMENT_UNUSED)
            .map(|r| Attachment::new(sync2, descriptions, r))
            .transpose()?;
        if let Some(r) = &resolve
            && (color.index == r.index
                || color.description.samples != Samples::TYPE_4
                || r.description.samples != Samples::TYPE_1
                || color.description.format != r.description.format)
        {
            return Err(INVALID);
        }
        if descriptions.len() != 1 + usize::from(resolve.is_some()) {
            return Err(UNSUPPORTED);
        }
        Ok(Arc::new(Self {
            device: d,
            compatible: Arc::new(Compatibility {
                format: color.description.format,
                samples: color.description.samples,
                color_index: color.index,
                count: descriptions.len() as u32,
                dependencies,
            }),
            color,
            resolve,
        }))
    }

    pub(super) fn attachments(
        &self,
        d: vk::Device,
        fb: &Framebuffer,
        views: &framebuffer::Views,
    ) -> Result<(Arc<image::Binding>, Option<Arc<image::Binding>>)> {
        if self.device != d || fb.device != d || self.compatible != fb.compatible {
            return Err(INVALID);
        }
        let color = self.color.binding(fb, views)?;
        let resolve = self
            .resolve
            .as_ref()
            .map(|r| r.binding(fb, views))
            .transpose()?;
        if let Some(dst) = &resolve {
            resolve_pair(&color, dst)?;
        }
        Ok((color, resolve))
    }
}

fn dependency(dep: &vk::SubpassDependency, sync2: bool) -> Result<[u32; 7]> {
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
    Ok([
        dep.src_subpass,
        dep.dst_subpass,
        dep.src_stage_mask.as_raw(),
        dep.dst_stage_mask.as_raw(),
        dep.src_access_mask.as_raw(),
        dep.dst_access_mask.as_raw(),
        dep.dependency_flags.as_raw(),
    ])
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
            || !(1..=2).contains(&info.attachment_count)
            || info.subpass_count != 1
        {
            return Err(UNSUPPORTED);
        }
        let sync2 = d.get()?.synchronization2;
        let mut dependencies = Vec::new();
        dependencies
            .try_reserve_exact(info.dependency_count as usize)
            .map_err(|_| OOM)?;
        for dep in items(info.p_dependencies, info.dependency_count)? {
            dependencies.push(dependency(dep, sync2)?);
        }
        let s = &items(info.p_subpasses, 1)?[0];
        subpass(
            s.flags,
            s.pipeline_bind_point,
            s.input_attachment_count,
            s.color_attachment_count,
            s.preserve_attachment_count,
        )?;
        if !s.p_depth_stencil_attachment.is_null()
            && items(s.p_depth_stencil_attachment, 1)?[0].attachment != vk::ATTACHMENT_UNUSED
        {
            return Err(UNSUPPORTED);
        }
        let color = items(s.p_color_attachments, 1)?[0];
        let resolve = if s.p_resolve_attachments.is_null() {
            None
        } else {
            Some(items(s.p_resolve_attachments, 1)?[0])
        };
        let pass = Pass::new(
            d,
            sync2,
            items(info.p_attachments, info.attachment_count)?,
            color,
            resolve,
            dependencies,
        )?;
        create(out, alloc, pass)
    })
}

fn reference(r: &vk::AttachmentReference2<'_>) -> Result<vk::AttachmentReference> {
    if r.s_type != vk::StructureType::ATTACHMENT_REFERENCE_2 {
        return Err(INVALID);
    }
    if !r.p_next.is_null() {
        return Err(UNSUPPORTED);
    }
    Ok(vk::AttachmentReference {
        attachment: r.attachment,
        layout: r.layout,
    })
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
            || !(1..=2).contains(&info.attachment_count)
            || info.subpass_count != 1
            || info.correlated_view_mask_count != 0
        {
            return Err(UNSUPPORTED);
        }
        let sync2 = d.get()?.synchronization2;
        let mut dependencies = Vec::new();
        dependencies
            .try_reserve_exact(info.dependency_count as usize)
            .map_err(|_| OOM)?;
        for dep in items(info.p_dependencies, info.dependency_count)? {
            if dep.s_type != vk::StructureType::SUBPASS_DEPENDENCY_2 {
                return Err(INVALID);
            }
            if !dep.p_next.is_null() || dep.view_offset != 0 {
                return Err(UNSUPPORTED);
            }
            dependencies.push(dependency(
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
            )?);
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
        if !s.p_depth_stencil_attachment.is_null()
            && reference(&items(s.p_depth_stencil_attachment, 1)?[0])?.attachment
                != vk::ATTACHMENT_UNUSED
        {
            return Err(UNSUPPORTED);
        }
        let color = reference(&items(s.p_color_attachments, 1)?[0])?;
        let resolve = if s.p_resolve_attachments.is_null() {
            None
        } else {
            Some(reference(&items(s.p_resolve_attachments, 1)?[0])?)
        };
        let mut descriptions = [vk::AttachmentDescription::default(); 2];
        for (slot, a) in descriptions
            .iter_mut()
            .zip(items(info.p_attachments, info.attachment_count)?)
        {
            if a.s_type != vk::StructureType::ATTACHMENT_DESCRIPTION_2 {
                return Err(INVALID);
            }
            if !a.p_next.is_null() {
                return Err(UNSUPPORTED);
            }
            *slot = vk::AttachmentDescription {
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
        }
        create(
            out,
            alloc,
            Pass::new(
                d,
                sync2,
                &descriptions[..info.attachment_count as usize],
                color,
                resolve,
                dependencies,
            )?,
        )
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
    if contents != vk::SubpassContents::INLINE {
        return Err(UNSUPPORTED);
    }
    let pass = unsafe { info.render_pass.get()? };
    let fb = unsafe { info.framebuffer.get()? };
    let views = unsafe { fb.select(info.p_next)? };
    let (target, destination) = pass.attachments(d, fb, &views)?;
    let area = render_area(info.render_area, &target)?;
    let values = unsafe { items(info.p_clear_values, info.clear_value_count)? };
    let references = |a: &Attachment| Target {
        view: views[a.index].clone(),
        traditional: Some((Arc::downgrade(pass), Arc::downgrade(fb))),
    };
    let color = &pass.color;
    let clear = initial_color(color.description.load_op, || {
        values.get(color.index).copied().ok_or(INVALID)
    })?;
    let resolve = if let Some(r) = &pass.resolve {
        // Resolve overwrites the render area. There is no earlier
        // consumer, but CLEAR still requires a slot at this attachment index.
        if r.description.load_op == Load::CLEAR && r.index >= values.len() {
            return Err(INVALID);
        }
        Some(Resolve {
            image: destination.ok_or(INVALID)?,
            references: references(r),
            initial: r.initial(),
            active: r.active,
            final_layout: Some(r.description.final_layout),
        })
    } else {
        None
    };
    Ok(Scope {
        area,
        target,
        clear,
        dynamic: false,
        initial: color.initial(),
        active: color.active,
        final_layout: Some(color.description.final_layout),
        references: references(color),
        resolve,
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
