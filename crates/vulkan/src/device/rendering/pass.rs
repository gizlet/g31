//! Normalize both render-pass APIs. Each inline subpass becomes a native job.
use super::*;
mod sequence;
pub(in crate::device) use sequence::Slot;
use sequence::Subpass;

pub(in crate::device) struct Pass {
    pub(in crate::device) device: vk::Device,
    pub(super) subpasses: Vec<Subpass>,
    pub(super) compatible: Arc<Compatibility>,
}

#[derive(PartialEq, Eq)]
pub(super) struct Compatibility {
    pub(super) attachments: Vec<(F, Samples)>,
    subpasses: Vec<sequence::References>,
    dependencies: Vec<[u32; 7]>,
}
#[derive(Clone, Copy)]
pub(super) struct Attachment {
    index: usize,
    pub(super) description: vk::AttachmentDescription,
    active: L,
    usage: U,
    role: U,
}
impl Object for vk::RenderPass {
    type Data = Arc<Pass>;
}

fn layout_usage(layout: L, sync2: bool, vk_fast: bool) -> Result<U> {
    match layout {
        L::PRESENT_SRC_KHR | L::GENERAL => Ok(U::empty()),
        L::ATTACHMENT_OPTIMAL if sync2 => Ok(U::empty()),
        L::TRANSFER_SRC_OPTIMAL => Ok(U::TRANSFER_SRC),
        L::TRANSFER_DST_OPTIMAL => Ok(U::TRANSFER_DST),
        L::SHADER_READ_ONLY_OPTIMAL if vk_fast => Ok(U::SAMPLED),
        L::READ_ONLY_OPTIMAL if sync2 && vk_fast => Ok(U::SAMPLED),
        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL if vk_fast => Ok(U::DEPTH_STENCIL_ATTACHMENT),
        _ => {
            attachment_layout(layout, sync2)?;
            Ok(U::COLOR_ATTACHMENT)
        }
    }
}

impl Attachment {
    fn new(
        logical: &Logical,
        role: U,
        descriptions: &[vk::AttachmentDescription],
        reference: vk::AttachmentReference,
    ) -> Result<Self> {
        let sync2 = logical.synchronization2;
        let vk_fast = logical.vk_fast;
        let index = reference.attachment as usize;
        let mut a = *descriptions.get(index).ok_or(INVALID)?;
        let active = reference.layout;
        let is_depth = role == U::DEPTH_STENCIL_ATTACHMENT;
        if !a.flags.is_empty()
            || !matches!(a.samples, Samples::TYPE_1 | Samples::TYPE_4)
            || (is_depth && !vk_fast)
        {
            return Err(UNSUPPORTED);
        }
        if is_depth {
            depth_format_vk(logical, a.format)?;
            if a.format == F::D16_UNORM {
                if a.samples != Samples::TYPE_1 {
                    return Err(UNSUPPORTED);
                }
                // Vulkan ignores both stencil operations for depth-only formats.
                // Normalize before initial-layout and mixed-aspect validation.
                a.stencil_load_op = Load::DONT_CARE;
                a.stencil_store_op = Store::DONT_CARE;
            }
            load_store(a.load_op, a.store_op)?;
            load_store(a.stencil_load_op, a.stencil_store_op)?;
            if !matches!(active, L::GENERAL | L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                && !(sync2 && active == L::ATTACHMENT_OPTIMAL)
            {
                return Err(UNSUPPORTED);
            }
        } else if role == U::INPUT_ATTACHMENT {
            if !vk_fast
                || a.samples != Samples::TYPE_1
                || !(matches!(active, L::SHADER_READ_ONLY_OPTIMAL | L::GENERAL)
                    || sync2 && active == L::READ_ONLY_OPTIMAL)
            {
                return Err(UNSUPPORTED);
            }
            color_format_vk(a.format)?;
            load_store(a.load_op, a.store_op)?;
        } else {
            if vk_fast && a.samples == Samples::TYPE_1 {
                color_format_vk(a.format)?;
            } else {
                color_format(a.format)?;
            }
            load_store(a.load_op, a.store_op)?;
            attachment_layout(active, sync2)?;
        }
        let mut usage = role | layout_usage(a.final_layout, sync2, vk_fast)?;
        match a.initial_layout {
            L::UNDEFINED
                if a.load_op == Load::LOAD || (is_depth && a.stencil_load_op == Load::LOAD) =>
            {
                return Err(INVALID);
            }
            L::UNDEFINED | L::PREINITIALIZED => (),
            other => usage |= layout_usage(other, sync2, vk_fast)?,
        }
        Ok(Self {
            index,
            description: a,
            active,
            usage,
            role,
        })
    }

    fn binding(&self, fb: &Framebuffer, views: &framebuffer::Views) -> Result<Arc<image::Binding>> {
        let target = fb.binding_kind(views, self.index, self.role)?;
        let a = self.description;
        if target.acquired.is_none()
            && (a.initial_layout == L::PRESENT_SRC_KHR || a.final_layout == L::PRESENT_SRC_KHR)
        {
            return Err(INVALID);
        }
        let mut required = self.usage;
        // Read-only layouts accept either of the two image read usages.
        if target.usage.contains(U::INPUT_ATTACHMENT) {
            required &= !U::SAMPLED;
        }
        if a.format != target.format
            || a.samples != target.samples
            || !target.usage.contains(required)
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
    pub(super) fn validate_framebuffer(
        &self,
        fb: &Framebuffer,
        views: &framebuffer::Views,
    ) -> Result {
        if self.device != fb.device || self.compatible != fb.compatible {
            return Err(INVALID);
        }
        let mut bound: [Option<Arc<image::Binding>>; MAX_ATTACHMENTS] = Default::default();
        for subpass in &self.subpasses {
            for a in subpass.attachments() {
                let image = a.binding(fb, views)?;
                if bound[a.index].is_none() {
                    // MAY_ALIAS is not supported. Views of different images may
                    // still overlap if their memory was suballocated.
                    for other in bound.iter().flatten() {
                        if !Arc::ptr_eq(&image.backing.memory, &other.backing.memory) {
                            continue;
                        }
                        // Layered color and depth require separate BOs. A
                        // disjoint single-sample resolve may share the BO only
                        // if both ranges use linear storage.
                        if (image.samples == Samples::TYPE_4 || other.samples == Samples::TYPE_4)
                            && (image.afbc || other.afbc || image.samples == other.samples)
                        {
                            return Err(UNSUPPORTED);
                        }
                        if image.range().start < other.range().end
                            && other.range().start < image.range().end
                        {
                            return Err(INVALID);
                        }
                    }
                    bound[a.index] = Some(image);
                }
            }
        }
        Ok(())
    }
}

fn dependency(dep: &vk::SubpassDependency, sync2: bool, count: u32) -> Result<[u32; 7]> {
    let (src, dst) = (dep.src_subpass, dep.dst_subpass);
    if (src != vk::SUBPASS_EXTERNAL && src >= count)
        || (dst != vk::SUBPASS_EXTERNAL && dst >= count)
        || (src != vk::SUBPASS_EXTERNAL && src > dst)
    {
        return Err(INVALID);
    }
    // A self dependency needs in-pass memory barriers, outside this path.
    if src == dst || !vk::DependencyFlags::BY_REGION.contains(dep.dependency_flags) {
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
    logical: &Logical,
) -> Result {
    if colors == 0
        && !(logical.vk_fast
            && logical.queue.backend.render.as_ref().is_some_and(|r| {
                r.api.header.supports(
                    g31_abi::MAJOR,
                    g31_abi::MINOR,
                    g31_abi::API_BYTES,
                    g31_abi::GRAPHICS_VK_FEATURES | g31_abi::GRAPHICS_VK_DEPTH_ONLY,
                )
            }))
    {
        return Err(UNSUPPORTED);
    }
    let max_colors = if logical.vk_fast {
        g31_abi::vk::MAX_COLOR_ATTACHMENTS as u32
    } else {
        1
    };
    if !flags.is_empty()
        || point != vk::PipelineBindPoint::GRAPHICS
        || inputs > g31_abi::vk::MAX_INPUT_ATTACHMENTS
        || (!logical.input_attachments && (inputs != 0 || preserve != 0))
        || colors > max_colors
        || preserve > MAX_ATTACHMENTS as u32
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
        let logical = d.get()?;
        let sync2 = logical.synchronization2;
        let vk_fast = logical.vk_fast;
        let max_att = if vk_fast { MAX_ATTACHMENTS as u32 } else { 2 };
        if !info.p_next.is_null()
            || !info.flags.is_empty()
            || !(1..=max_att).contains(&info.attachment_count)
            || info.subpass_count == 0
            || info.subpass_count as usize > queue::MAX_OPS
            || (info.subpass_count > 1 && !logical.input_attachments)
        {
            return Err(UNSUPPORTED);
        }
        let mut dependencies = Vec::new();
        dependencies
            .try_reserve_exact(info.dependency_count as usize)
            .map_err(|_| OOM)?;
        for dep in items(info.p_dependencies, info.dependency_count)? {
            dependencies.push(dependency(dep, sync2, info.subpass_count)?);
        }
        let descriptions = items(info.p_attachments, info.attachment_count)?;
        let mut subpasses = Vec::new();
        subpasses
            .try_reserve_exact(info.subpass_count as usize)
            .map_err(|_| OOM)?;
        for s in items(info.p_subpasses, info.subpass_count)? {
            subpass(
                s.flags,
                s.pipeline_bind_point,
                s.input_attachment_count,
                s.color_attachment_count,
                s.preserve_attachment_count,
                logical,
            )?;
            let depth = if s.p_depth_stencil_attachment.is_null() {
                None
            } else {
                Some(items(s.p_depth_stencil_attachment, 1)?[0])
            };
            let resolves = if s.p_resolve_attachments.is_null() {
                &[][..]
            } else {
                items(s.p_resolve_attachments, s.color_attachment_count)?
            };
            subpasses.push(Subpass::new(
                logical,
                descriptions,
                items(s.p_color_attachments, s.color_attachment_count)?,
                resolves,
                depth,
                items(s.p_input_attachments, s.input_attachment_count)?,
                items(s.p_preserve_attachments, s.preserve_attachment_count)?,
            )?);
        }
        let pass = Pass::assemble(d, descriptions, subpasses, dependencies)?;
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
        let logical = d.get()?;
        let vk_fast = logical.vk_fast;
        let max_att = if vk_fast { MAX_ATTACHMENTS as u32 } else { 2 };
        if !info.p_next.is_null()
            || !info.flags.is_empty()
            || !(1..=max_att).contains(&info.attachment_count)
            || info.subpass_count == 0
            || info.subpass_count as usize > queue::MAX_OPS
            || (info.subpass_count > 1 && !logical.input_attachments)
            || info.correlated_view_mask_count != 0
        {
            return Err(UNSUPPORTED);
        }
        let sync2 = logical.synchronization2;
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
                info.subpass_count,
            )?);
        }
        let mut descriptions = [vk::AttachmentDescription::default(); MAX_ATTACHMENTS];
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
        let descriptions = &descriptions[..info.attachment_count as usize];
        let mut subpasses = Vec::new();
        subpasses
            .try_reserve_exact(info.subpass_count as usize)
            .map_err(|_| OOM)?;
        for s in items(info.p_subpasses, info.subpass_count)? {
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
                logical,
            )?;
            let depth = if s.p_depth_stencil_attachment.is_null() {
                None
            } else {
                Some(reference(&items(s.p_depth_stencil_attachment, 1)?[0])?)
            };
            let colors = items(s.p_color_attachments, s.color_attachment_count)?
                .iter()
                .map(reference)
                .collect::<Result<Vec<_>>>()?;
            let resolves = if s.p_resolve_attachments.is_null() {
                Vec::new()
            } else {
                items(s.p_resolve_attachments, s.color_attachment_count)?
                    .iter()
                    .map(reference)
                    .collect::<Result<Vec<_>>>()?
            };
            let inputs = items(s.p_input_attachments, s.input_attachment_count)?
                .iter()
                .map(|r| {
                    if r.attachment != vk::ATTACHMENT_UNUSED
                        && r.aspect_mask != vk::ImageAspectFlags::COLOR
                    {
                        return Err(UNSUPPORTED);
                    }
                    reference(r)
                })
                .collect::<Result<Vec<_>>>()?;
            subpasses.push(Subpass::new(
                logical,
                descriptions,
                &colors,
                &resolves,
                depth,
                &inputs,
                items(s.p_preserve_attachments, s.preserve_attachment_count)?,
            )?);
        }
        create(
            out,
            alloc,
            Pass::assemble(d, descriptions, subpasses, dependencies)?,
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
    if !out.is_null() && out.is_aligned() && unsafe { pass.get() }.is_ok_and(|p| p.device == d) {
        unsafe {
            out.write(vk::Extent2D {
                width: 16,
                height: 16,
            })
        }
    }
}

/// Whether draws come from this command buffer or from secondary ones, a pass
/// takes them all the same.
pub(in crate::device) fn known(contents: vk::SubpassContents) -> Result {
    match contents {
        vk::SubpassContents::INLINE | vk::SubpassContents::SECONDARY_COMMAND_BUFFERS => Ok(()),
        _ => Err(UNSUPPORTED),
    }
}

/// What a secondary command buffer that continues a pass knows of it.
pub(in crate::device) unsafe fn continued(
    d: vk::Device,
    info: *const vk::CommandBufferInheritanceInfo<'_>,
) -> Result<Inside> {
    let info = unsafe { &items(info, 1)?[0] };
    if info.s_type != vk::StructureType::COMMAND_BUFFER_INHERITANCE_INFO {
        return Err(INVALID);
    }
    if !info.p_next.is_null() {
        return Err(UNSUPPORTED);
    }
    let pass = unsafe { info.render_pass.get()? };
    if pass.device != d {
        return Err(INVALID);
    }
    let subpass = pass.subpasses.get(info.subpass as usize).ok_or(INVALID)?;
    if !subpass.vk_fast {
        return Err(UNSUPPORTED);
    }
    subpass.inside(pass.slot(info.subpass as usize)?)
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
    known(contents)?;
    let pass = unsafe { info.render_pass.get()? };
    let fb = unsafe { info.framebuffer.get()? };
    let views = unsafe { fb.select(info.p_next)? };
    if pass.device != d || fb.device != d || pass.compatible != fb.compatible {
        return Err(INVALID);
    }
    if matches!(fb.attachments, Attachments::Imageless(_)) {
        pass.validate_framebuffer(fb, &views)?;
    }
    let values = unsafe { items(info.p_clear_values, info.clear_value_count)? };
    let mut first = prepare_scope(pass, fb, &views, info.render_area, values, 0)?;
    first
        .remaining
        .try_reserve_exact(pass.subpasses.len() - 1)
        .map_err(|_| OOM)?;
    for index in 1..pass.subpasses.len() {
        first.remaining.push_back(prepare_scope(
            pass,
            fb,
            &views,
            info.render_area,
            values,
            index,
        )?);
    }
    Ok(first)
}

fn prepare_scope(
    render_pass: &Arc<Pass>,
    fb: &Arc<Framebuffer>,
    views: &framebuffer::Views,
    area: vk::Rect2D,
    values: &[vk::ClearValue],
    index: usize,
) -> Result<Scope> {
    let slot = render_pass.slot(index)?;
    let pass = &render_pass.subpasses[index];
    let primary = pass.primary()?;
    let target = primary.binding(fb, views)?;
    let area = render_area(area, &target)?;
    if (slot.split() || pass.colors.is_empty()) && area != [0, 0, target.size[0], target.size[1]] {
        return Err(UNSUPPORTED);
    }
    let references = |a: &Attachment| Target {
        view: views[a.index].clone(),
        traditional: Some((Arc::downgrade(render_pass), Arc::downgrade(fb))),
    };
    let clear = if primary.role == U::DEPTH_STENCIL_ATTACHMENT {
        None
    } else {
        initial_color(primary.description.load_op, || {
            values.get(primary.index).copied().ok_or(INVALID)
        })?
    };
    let resolve = if let Some(r) = &pass.resolve {
        if r.description.load_op == Load::CLEAR && r.index >= values.len() {
            return Err(INVALID);
        }
        let image = r.binding(fb, views)?;
        if image.afbc && area != [0, 0, target.size[0], target.size[1]] {
            // Partial resolves use a linear row copy after the GPU reduction.
            return Err(UNSUPPORTED);
        }
        resolve_pair(&target, &image)?;
        Some(Resolve {
            image,
            references: references(r),
            initial: r.initial(),
            active: r.active,
            final_layout: Some(r.description.final_layout),
        })
    } else {
        None
    };
    let mut extra_layouts = Vec::new();
    for att in pass
        .colors
        .iter()
        .chain(&pass.depth)
        .skip(1)
        .chain(pass.inputs.iter().flatten())
    {
        let image = att.binding(fb, views)?;
        extra_layouts.push(ExtraLayout {
            image,
            initial: att.initial(),
            active: att.active,
            final_layout: Some(att.description.final_layout),
        });
    }
    let vk_data = if pass.vk_fast {
        // Only full, discard-only multisample attachments can live in tile
        // memory for the whole pass. Record the original resolve as well so
        // admission and non-packed draws keep their ordinary fallback.
        let tile_resolve = resolve
            .as_ref()
            .filter(|r| {
                target.samples == Samples::TYPE_4
                    && area == [0, 0, target.size[0], target.size[1]]
                    && !slot.split()
                    && target.usage == (U::COLOR_ATTACHMENT | U::TRANSIENT_ATTACHMENT)
                    && primary.description.load_op != Load::LOAD
                    && primary.description.store_op == Store::DONT_CARE
                    && pass.resolve.as_ref().is_some_and(|a| {
                        a.description.load_op == Load::DONT_CARE
                            && a.description.store_op == Store::STORE
                    })
                    && !Arc::ptr_eq(&target.backing.memory, &r.image.backing.memory)
                    && pass.depth.as_ref().is_none_or(|z| {
                        let d = z.description;
                        d.load_op != Load::LOAD
                            && d.stencil_load_op != Load::LOAD
                            && d.store_op == Store::DONT_CARE
                            && d.stencil_store_op == Store::DONT_CARE
                            && extra_layouts.first().is_some_and(|e| {
                                e.image.usage
                                    == (U::DEPTH_STENCIL_ATTACHMENT | U::TRANSIENT_ATTACHMENT)
                                    && !Arc::ptr_eq(
                                        &e.image.backing.memory,
                                        &r.image.backing.memory,
                                    )
                            })
                    })
            })
            .map(|r| r.image.uid);
        let mut vk_colors = Vec::with_capacity(pass.colors.len());
        for att in &pass.colors {
            let load_op = match att.description.load_op {
                Load::CLEAR => g31_abi::vk::LOAD_OP_CLEAR,
                Load::DONT_CARE => g31_abi::vk::LOAD_OP_DONT_CARE,
                _ => g31_abi::vk::LOAD_OP_LOAD,
            };
            let clear = if att.description.load_op == Load::CLEAR {
                clear_words(values.get(att.index).copied().ok_or(INVALID)?)
            } else {
                [0; 4]
            };
            vk_colors.push(graphics::vk_fast::ColorTarget {
                target: references(att),
                tile_resolve,
                load_op,
                clear,
            });
        }
        let vk_depth = if let Some(att) = &pass.depth {
            let load_op = match att.description.load_op {
                Load::CLEAR => g31_abi::vk::LOAD_OP_CLEAR,
                Load::DONT_CARE => g31_abi::vk::LOAD_OP_DONT_CARE,
                _ => g31_abi::vk::LOAD_OP_LOAD,
            };
            let stencil_load_op = match att.description.stencil_load_op {
                Load::CLEAR => g31_abi::vk::LOAD_OP_CLEAR,
                Load::DONT_CARE => g31_abi::vk::LOAD_OP_DONT_CARE,
                _ => g31_abi::vk::LOAD_OP_LOAD,
            };
            let (clear_depth, clear_stencil) = if att.description.load_op == Load::CLEAR
                || att.description.stencil_load_op == Load::CLEAR
            {
                let cv = values.get(att.index).copied().ok_or(INVALID)?;
                // SAFETY: depth/stencil attachment uses `depth_stencil` member.
                let ds = unsafe { cv.depth_stencil };
                let z = if att.description.load_op == Load::CLEAR {
                    ds.depth
                } else {
                    1.0
                };
                if !(0.0..=1.0).contains(&z) {
                    return Err(INVALID);
                }
                let stencil = if att.description.stencil_load_op == Load::CLEAR {
                    ds.stencil as u8
                } else {
                    0
                };
                (z, stencil)
            } else {
                (1.0, 0)
            };
            Some(graphics::vk_fast::DepthTarget {
                target: references(att),
                load_op,
                stencil_load_op,
                clear_depth,
                clear_stencil,
            })
        } else {
            None
        };
        let inputs = pass
            .inputs
            .iter()
            .map(|a| a.as_ref().map(|att| (references(att), att.active)))
            .collect();
        let required = slot.split()
            || pass.colors.len() > 1
            || pass.depth.is_some()
            || matches!(
                primary.description.format,
                F::R16G16_SFLOAT
                    | F::R8_UNORM
                    | F::R8G8_UNORM
                    | F::R5G6B5_UNORM_PACK16
                    | F::R8G8B8A8_SRGB
            )
            || target.afbc;
        Some(graphics::vk_fast::ScopeData::new(
            pass.inside(slot)?,
            target.size,
            vk_colors,
            vk_depth,
            required,
            inputs,
        ))
    } else {
        None
    };
    Ok(Scope {
        area,
        target,
        clear,
        dynamic: false,
        initial: primary.initial(),
        active: primary.active,
        final_layout: Some(primary.description.final_layout),
        references: references(primary),
        resolve,
        extra_layouts,
        vk: vk_data,
        remaining: Default::default(),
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
pub(super) unsafe extern "system" fn next(cmd: vk::CommandBuffer, contents: vk::SubpassContents) {
    unsafe { command::next_subpass(cmd, contents) }
}

pub(super) unsafe extern "system" fn next2(
    cmd: vk::CommandBuffer,
    begin: *const vk::SubpassBeginInfo<'_>,
    end: *const vk::SubpassEndInfo<'_>,
) {
    unsafe {
        let (Ok(begin), Ok(end)) = (items(begin, 1), items(end, 1)) else {
            command::record_op(cmd, |_, _| Err(INVALID));
            return;
        };
        if begin[0].s_type != vk::StructureType::SUBPASS_BEGIN_INFO
            || !begin[0].p_next.is_null()
            || end[0].s_type != vk::StructureType::SUBPASS_END_INFO
            || !end[0].p_next.is_null()
        {
            command::record_op(cmd, |_, _| Err(INVALID));
            return;
        }
        next(cmd, begin[0].contents);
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
