//! Normalize both render-pass APIs to one color attachment and an optional
//! single-sample resolve. Attachment numbers need not follow subpass order.
//! External dependencies are ordered by the single serial submission queue.
use super::*;

pub(in crate::device) struct Pass {
    pub(in crate::device) device: vk::Device,
    pub(super) color: Attachment,
    pub(super) colors: Vec<Attachment>,
    resolve: Option<Attachment>,
    pub(super) depth: Option<Attachment>,
    pub(super) vk_fast: bool,
    pub(super) compatible: Arc<Compatibility>,
}

#[derive(PartialEq, Eq)]
pub(super) struct Compatibility {
    format: F,
    samples: Samples,
    color_index: usize,
    colors: Vec<(usize, F)>,
    depth: Option<(usize, F)>,
    pub(super) count: u32,
    dependencies: Vec<[u32; 7]>,
}
#[derive(Clone, Copy)]
pub(super) struct Attachment {
    index: usize,
    pub(super) description: vk::AttachmentDescription,
    active: L,
    usage: U,
    is_depth: bool,
}
impl Object for vk::RenderPass {
    type Data = Arc<Pass>;
}

fn layout_usage(layout: L, sync2: bool, vk_fast: bool) -> Result<U> {
    match layout {
        L::PRESENT_SRC_KHR => Ok(U::empty()),
        L::TRANSFER_SRC_OPTIMAL => Ok(U::TRANSFER_SRC),
        L::TRANSFER_DST_OPTIMAL => Ok(U::TRANSFER_DST),
        L::SHADER_READ_ONLY_OPTIMAL if vk_fast => Ok(U::SAMPLED),
        L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL if vk_fast => Ok(U::DEPTH_STENCIL_ATTACHMENT),
        _ => {
            attachment_layout(layout, sync2)?;
            Ok(U::COLOR_ATTACHMENT)
        }
    }
}

impl Attachment {
    fn new(
        sync2: bool,
        vk_fast: bool,
        is_depth: bool,
        descriptions: &[vk::AttachmentDescription],
        reference: vk::AttachmentReference,
    ) -> Result<Self> {
        let index = reference.attachment as usize;
        let a = *descriptions.get(index).ok_or(INVALID)?;
        let active = reference.layout;
        if !a.flags.is_empty()
            || !matches!(a.samples, Samples::TYPE_1 | Samples::TYPE_4)
            || (is_depth && a.samples != Samples::TYPE_1)
        {
            return Err(UNSUPPORTED);
        }
        let mut usage = if is_depth {
            depth_format_vk(a.format)?;
            load_store(a.load_op, a.store_op)?;
            load_store(a.stencil_load_op, a.stencil_store_op)?;
            if !matches!(active, L::GENERAL | L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                && !(sync2 && active == L::ATTACHMENT_OPTIMAL)
            {
                return Err(UNSUPPORTED);
            }
            U::DEPTH_STENCIL_ATTACHMENT
        } else {
            if vk_fast {
                color_format_vk(a.format)?;
            } else {
                color_format(a.format)?;
            }
            load_store(a.load_op, a.store_op)?;
            attachment_layout(active, sync2)?;
            U::COLOR_ATTACHMENT
        };
        usage |= layout_usage(a.final_layout, sync2, vk_fast)?;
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
            is_depth,
        })
    }

    fn binding(&self, fb: &Framebuffer, views: &framebuffer::Views) -> Result<Arc<image::Binding>> {
        let target = fb.binding_kind(views, self.index, self.is_depth)?;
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
    #[allow(clippy::too_many_arguments)]
    fn new(
        d: vk::Device,
        sync2: bool,
        vk_fast: bool,
        descriptions: &[vk::AttachmentDescription],
        color_refs: &[vk::AttachmentReference],
        resolve: Option<vk::AttachmentReference>,
        depth_ref: Option<vk::AttachmentReference>,
        dependencies: Vec<[u32; 7]>,
    ) -> Result<Arc<Self>> {
        if color_refs.is_empty() || (color_refs.len() > 1 && !vk_fast) || color_refs.len() > 8 {
            return Err(UNSUPPORTED);
        }
        let mut colors = Vec::with_capacity(color_refs.len());
        let mut used = 0u32;
        for &cref in color_refs {
            let att = Attachment::new(sync2, vk_fast, false, descriptions, cref)?;
            let bit = 1u32 << att.index;
            if used & bit != 0 {
                return Err(INVALID);
            }
            used |= bit;
            colors.push(att);
        }
        let color = colors[0];
        if colors
            .iter()
            .any(|c| c.description.samples != color.description.samples)
            || (colors.len() > 1 && color.description.samples != Samples::TYPE_1)
        {
            return Err(UNSUPPORTED);
        }
        let depth = depth_ref
            .filter(|r| r.attachment != vk::ATTACHMENT_UNUSED)
            .map(|r| {
                if !vk_fast || color.description.samples != Samples::TYPE_1 {
                    return Err(UNSUPPORTED);
                }
                let att = Attachment::new(sync2, vk_fast, true, descriptions, r)?;
                let bit = 1u32 << att.index;
                if used & bit != 0 {
                    return Err(INVALID);
                }
                used |= bit;
                Ok(att)
            })
            .transpose()?;
        let resolve = resolve
            .filter(|r| r.attachment != vk::ATTACHMENT_UNUSED)
            .map(|r| Attachment::new(sync2, vk_fast, false, descriptions, r))
            .transpose()?;
        if let Some(r) = &resolve
            && (used & (1u32 << r.index) != 0
                || colors.len() != 1
                || depth.is_some()
                || color.description.samples != Samples::TYPE_4
                || r.description.samples != Samples::TYPE_1
                || color.description.format != r.description.format)
        {
            return Err(INVALID);
        }
        if descriptions.len()
            != colors.len() + usize::from(resolve.is_some()) + usize::from(depth.is_some())
        {
            return Err(UNSUPPORTED);
        }
        let color_formats = colors
            .iter()
            .map(|c| (c.index, c.description.format))
            .collect();
        let depth_fmt = depth.map(|z| (z.index, z.description.format));
        Ok(Arc::new(Self {
            device: d,
            compatible: Arc::new(Compatibility {
                format: color.description.format,
                samples: color.description.samples,
                color_index: color.index,
                colors: color_formats,
                depth: depth_fmt,
                count: descriptions.len() as u32,
                dependencies,
            }),
            color,
            colors,
            resolve,
            depth,
            vk_fast,
        }))
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn attachments_all(
        &self,
        d: vk::Device,
        fb: &Framebuffer,
        views: &framebuffer::Views,
    ) -> Result<(
        Vec<Arc<image::Binding>>,
        Option<Arc<image::Binding>>,
        Option<Arc<image::Binding>>,
    )> {
        if self.device != d || fb.device != d || self.compatible != fb.compatible {
            return Err(INVALID);
        }
        let mut color_imgs = Vec::with_capacity(self.colors.len());
        for c in &self.colors {
            color_imgs.push(c.binding(fb, views)?);
        }
        let resolve = self
            .resolve
            .as_ref()
            .map(|r| r.binding(fb, views))
            .transpose()?;
        if let Some(dst) = &resolve {
            resolve_pair(&color_imgs[0], dst)?;
        }
        let depth = self
            .depth
            .as_ref()
            .map(|z| z.binding(fb, views))
            .transpose()?;
        Ok((color_imgs, resolve, depth))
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
    vk_fast: bool,
) -> Result {
    let max_colors = if vk_fast { 8 } else { 1 };
    if !flags.is_empty()
        || point != vk::PipelineBindPoint::GRAPHICS
        || inputs != 0
        || !(1..=max_colors).contains(&colors)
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
        let logical = d.get()?;
        let sync2 = logical.synchronization2;
        let vk_fast = logical.vk_fast;
        let max_att = if vk_fast { 8 } else { 2 };
        if !info.p_next.is_null()
            || !info.flags.is_empty()
            || !(1..=max_att).contains(&info.attachment_count)
            || info.subpass_count != 1
        {
            return Err(UNSUPPORTED);
        }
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
            vk_fast,
        )?;
        let depth = if s.p_depth_stencil_attachment.is_null() {
            None
        } else {
            let dr = items(s.p_depth_stencil_attachment, 1)?[0];
            if dr.attachment == vk::ATTACHMENT_UNUSED {
                None
            } else if vk_fast {
                Some(dr)
            } else {
                return Err(UNSUPPORTED);
            }
        };
        let colors = items(s.p_color_attachments, s.color_attachment_count)?;
        let resolve = if s.p_resolve_attachments.is_null() {
            None
        } else {
            Some(items(s.p_resolve_attachments, 1)?[0])
        };
        let pass = Pass::new(
            d,
            sync2,
            vk_fast,
            items(info.p_attachments, info.attachment_count)?,
            colors,
            resolve,
            depth,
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
            false,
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
                false,
                &descriptions[..info.attachment_count as usize],
                &[color],
                resolve,
                None,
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
    let (color_imgs, destination, depth_img) = pass.attachments_all(d, fb, &views)?;
    let target = color_imgs[0].clone();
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
    let mut extra_layouts = Vec::new();
    for (att, img) in pass.colors.iter().zip(&color_imgs).skip(1) {
        extra_layouts.push(ExtraLayout {
            image: img.clone(),
            initial: att.initial(),
            active: att.active,
            final_layout: Some(att.description.final_layout),
        });
    }
    if let (Some(att), Some(img)) = (&pass.depth, &depth_img) {
        extra_layouts.push(ExtraLayout {
            image: img.clone(),
            initial: att.initial(),
            active: att.active,
            final_layout: Some(att.description.final_layout),
        });
    }
    let vk_data =
        if pass.vk_fast && pass.resolve.is_none() && color.description.samples == Samples::TYPE_1 {
            let mut vk_colors = Vec::with_capacity(pass.colors.len());
            for att in &pass.colors {
                let load_op = match att.description.load_op {
                    Load::CLEAR => g31_abi::vk::LOAD_OP_CLEAR,
                    Load::DONT_CARE => g31_abi::vk::LOAD_OP_DONT_CARE,
                    _ => g31_abi::vk::LOAD_OP_LOAD,
                };
                let clear_rgba = if att.description.load_op == Load::CLEAR {
                    clear_word(values.get(att.index).copied().ok_or(INVALID)?)?.to_le_bytes()
                } else {
                    [0; 4]
                };
                vk_colors.push(graphics::vk_fast::ColorTarget {
                    target: references(att),
                    load_op,
                    clear_rgba,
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
                    (ds.depth, ds.stencil as u8)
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
            let required = pass.colors.len() > 1
                || pass.depth.is_some()
                || color.description.format == F::R16G16_SFLOAT
                || target.afbc;
            Some(graphics::vk_fast::ScopeData::new(
                target.size,
                vk_colors,
                vk_depth,
                required,
            ))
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
        extra_layouts,
        vk: vk_data,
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
