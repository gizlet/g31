//! Normalize both render-pass APIs. Each inline subpass becomes a native job.
use super::*;
mod sequence;
pub(in crate::device) use sequence::Slot;
use sequence::{Given, Subpass};

pub(in crate::device) struct Pass {
    pub(in crate::device) device: vk::Device,
    pub(super) subpasses: Vec<Subpass>,
    pub(super) compatible: Arc<Compatibility>,
}

pub(super) struct Compatibility {
    pub(super) attachments: Vec<(F, Samples)>,
    subpasses: Vec<sequence::References>,
}
#[derive(Clone, Copy)]
pub(super) struct Attachment {
    index: usize,
    pub(super) description: vk::AttachmentDescription,
    role: U,
}
impl Object for vk::RenderPass {
    type Data = Arc<Pass>;
}

impl Attachment {
    fn new(
        logical: &Logical,
        role: U,
        descriptions: &[vk::AttachmentDescription],
        reference: vk::AttachmentReference,
    ) -> Result<Self> {
        let vk_fast = logical.vk_fast;
        let index = reference.attachment as usize;
        let mut a = *descriptions.get(index).ok_or(INVALID)?;
        // Each subpass is a job that leaves everything in memory. So it makes no
        // difference that images share some.
        if !vk::AttachmentDescriptionFlags::MAY_ALIAS.contains(a.flags)
            || !matches!(a.samples, Samples::TYPE_1 | Samples::TYPE_4)
            || role != U::COLOR_ATTACHMENT && !vk_fast
        {
            return Err(UNSUPPORTED);
        }
        let is_depth = image::is_depth(a.format);
        match role {
            U::DEPTH_STENCIL_ATTACHMENT => depth_format_vk(logical, a.format)?,
            U::INPUT_ATTACHMENT if is_depth => depth_format_vk(logical, a.format)?,
            _ if vk_fast => color_format_vk(a.format)?,
            _ => color_format(a.format)?,
        }
        if is_depth {
            let one = a.samples == Samples::TYPE_1;
            if !one && !image::packs_depth(a.format) && logical.kernels.is_none() {
                return Err(UNSUPPORTED);
            }
            if !image::aspects(a.format).contains(vk::ImageAspectFlags::STENCIL) {
                // Vulkan ignores both stencil operations for depth-only formats.
                // Normalize before initial-layout and mixed-aspect validation.
                a.stencil_load_op = Load::DONT_CARE;
                a.stencil_store_op = Store::DONT_CARE;
            }
            load_store(a.stencil_load_op, a.stencil_store_op)?;
        }
        load_store(a.load_op, a.store_op)?;
        Ok(Self {
            index,
            description: a,
            role,
        })
    }

    fn samples(&self) -> Samples {
        self.description.samples
    }

    fn kind(&self) -> (F, Samples) {
        (self.description.format, self.samples())
    }

    fn binding(&self, fb: &Framebuffer, views: &Views) -> Result<Arc<image::Binding>> {
        let target = fb.image(views, self.index, self.role)?;
        if self.kind() != (target.format, target.samples) {
            return Err(INVALID);
        }
        Ok(target)
    }
}

impl Pass {
    pub(super) fn validate_framebuffer(&self, fb: &Framebuffer, views: &Views) -> Result {
        if self.device != fb.device || !self.compatible.fits(&fb.compatible) {
            return Err(INVALID);
        }
        for subpass in &self.subpasses {
            for a in subpass.attachments() {
                a.binding(fb, views)?;
            }
        }
        Ok(())
    }

    /// What the subpasses draw into.
    pub(super) fn images(
        &self,
        fb: &Framebuffer,
        views: &Views,
    ) -> impl Iterator<Item = Arc<image::Binding>> {
        let all = self.subpasses.iter().flat_map(Subpass::attachments);
        all.filter_map(move |a| a.binding(fb, views).ok())
    }
}

fn dependency(dep: &vk::SubpassDependency, sync2: bool, count: u32) -> Result {
    let (src, dst) = (dep.src_subpass, dep.dst_subpass);
    if (src != vk::SUBPASS_EXTERNAL && src >= count)
        || (dst != vk::SUBPASS_EXTERNAL && dst >= count)
        || (src != vk::SUBPASS_EXTERNAL && src > dst)
    {
        return Err(INVALID);
    }
    // One of a subpass on itself allows barriers inside. All others say what the core
    // finds out: it knows who has written to the memory that a pass reads.
    let stages = [dep.src_stage_mask, dep.dst_stage_mask];
    match !sync2 && stages.iter().any(|stage| stage.is_empty()) {
        true => Err(INVALID),
        false => Ok(()),
    }
}

fn subpass(
    flags: vk::SubpassDescriptionFlags,
    point: vk::PipelineBindPoint,
    inputs: u32,
    colors: u32,
    preserve: u32,
    logical: &Logical,
) -> Result {
    // A pass can also have no image at all.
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
        if !info.flags.is_empty()
            || info.attachment_count > max_att
            || info.subpass_count == 0
            || info.subpass_count as usize > queue::MAX_OPS
            || (info.subpass_count > 1 && !logical.input_attachments)
        {
            return Err(UNSUPPORTED);
        }
        for dep in items(info.p_dependencies, info.dependency_count)? {
            dependency(dep, sync2, info.subpass_count)?;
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
            let given = Given {
                colors: items(s.p_color_attachments, s.color_attachment_count)?,
                resolves,
                depth,
                inputs: items(s.p_input_attachments, s.input_attachment_count)?,
                preserve: items(s.p_preserve_attachments, s.preserve_attachment_count)?,
            };
            subpasses.push(Subpass::new(logical, descriptions, &given)?);
        }
        let pass = Pass::assemble(d, descriptions, subpasses)?;
        create(out, alloc, pass)
    })
}

fn reference(r: &vk::AttachmentReference2<'_>) -> Result<vk::AttachmentReference> {
    if r.s_type != vk::StructureType::ATTACHMENT_REFERENCE_2 {
        return Err(INVALID);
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
        if !info.flags.is_empty()
            || info.attachment_count > max_att
            || info.subpass_count == 0
            || info.subpass_count as usize > queue::MAX_OPS
            || (info.subpass_count > 1 && !logical.input_attachments)
            || info.correlated_view_mask_count != 0
        {
            return Err(UNSUPPORTED);
        }
        let sync2 = logical.synchronization2;
        for dep in items(info.p_dependencies, info.dependency_count)? {
            if dep.s_type != vk::StructureType::SUBPASS_DEPENDENCY_2 {
                return Err(INVALID);
            }
            if dep.view_offset != 0 {
                return Err(UNSUPPORTED);
            }
            let plain = vk::SubpassDependency {
                src_subpass: dep.src_subpass,
                dst_subpass: dep.dst_subpass,
                src_stage_mask: dep.src_stage_mask,
                dst_stage_mask: dep.dst_stage_mask,
                src_access_mask: dep.src_access_mask,
                dst_access_mask: dep.dst_access_mask,
                dependency_flags: dep.dependency_flags,
            };
            dependency(&plain, sync2, info.subpass_count)?;
        }
        let mut descriptions = [vk::AttachmentDescription::default(); MAX_ATTACHMENTS];
        for (slot, a) in descriptions
            .iter_mut()
            .zip(items(info.p_attachments, info.attachment_count)?)
        {
            if a.s_type != vk::StructureType::ATTACHMENT_DESCRIPTION_2 {
                return Err(INVALID);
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
            if s.view_mask != 0 {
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
            // The view of a descriptor says which aspect a shader reads.
            let inputs = items(s.p_input_attachments, s.input_attachment_count)?
                .iter()
                .map(reference)
                .collect::<Result<Vec<_>>>()?;
            let given = Given {
                colors: &colors,
                resolves: &resolves,
                depth,
                inputs: &inputs,
                preserve: items(s.p_preserve_attachments, s.preserve_attachment_count)?,
            };
            subpasses.push(Subpass::new(logical, descriptions, &given)?);
        }
        create(out, alloc, Pass::assemble(d, descriptions, subpasses)?)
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
    let pass = unsafe { info.render_pass.get()? };
    if pass.device != d {
        return Err(INVALID);
    }
    let subpass = pass.subpasses.get(info.subpass as usize).ok_or(INVALID)?;
    if !subpass.vk_fast {
        return Err(UNSUPPORTED);
    }
    Ok(subpass.inside(pass.slot(info.subpass as usize)?))
}

pub(super) unsafe fn scope(
    d: vk::Device,
    info: *const vk::RenderPassBeginInfo<'_>,
    contents: vk::SubpassContents,
) -> Result<Box<Scope>> {
    let info = unsafe { &items(info, 1)?[0] };
    if info.s_type != vk::StructureType::RENDER_PASS_BEGIN_INFO {
        return Err(INVALID);
    }
    known(contents)?;
    let pass = unsafe { info.render_pass.get()? };
    let fb = unsafe { info.framebuffer.get()? };
    let views = unsafe { fb.select(info.p_next)? };
    if pass.device != d || fb.device != d || !pass.compatible.fits(&fb.compatible) {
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
    views: &Views,
    area: vk::Rect2D,
    values: &[vk::ClearValue],
    index: usize,
) -> Result<Box<Scope>> {
    let slot = render_pass.slot(index)?;
    let pass = &render_pass.subpasses[index];
    let size = fb.size;
    let area = render_area(area, size)?;
    let whole = area == [0, 0, size[0], size[1]];
    let target = |a: &Attachment| Target {
        view: views[a.index].clone(),
        role: a.role,
        layer: 0,
        traditional: Some((Arc::downgrade(render_pass), Arc::downgrade(fb))),
    };
    let value = |a: &Attachment| values.get(a.index).copied().ok_or(INVALID);
    let image = |a: &Attachment| a.binding(fb, views);
    for input in pass.inputs.iter().flatten() {
        image(input)?;
    }
    let images = pass
        .colors
        .iter()
        .map(|c| c.as_ref().map(image).transpose());
    let images = images.collect::<Result<Vec<_>>>()?;
    let (mut resolves, mut blits, mut single) = (Vec::new(), Vec::new(), None);
    for (color, (from, to)) in images.iter().zip(pass.colors.iter().zip(&pass.resolves)) {
        let (Some(color), Some(from), Some(to)) = (color, from, to) else {
            continue;
        };
        if to.description.load_op == Load::CLEAR && to.index >= values.len() {
            return Err(INVALID);
        }
        let image = image(to)?;
        if !pass.vk_fast {
            if image.afbc() && !whole {
                // Partial resolves use a linear row copy after the GPU reduction.
                return Err(UNSUPPORTED);
            }
            resolve_pair(color, &image)?;
            resolves.push([target(from), target(to)]);
        }
        for layer in (0..fb.layers).filter(|_| pass.vk_fast) {
            let of = |a| target(a).at_layer(layer).resolve().map_err(error);
            let (from, to) = (of(from)?, of(to)?);
            blits.push(graphics::vk_fast::RecordedBlit::resolve_samples(
                &from, &to, area,
            ));
        }
        single = Some(image);
    }
    let depth = pass.depth.as_ref().map(image).transpose()?;
    let first = pass.first().zip(images.first().and_then(Option::as_ref));
    let clear = match first {
        Some((a, _)) => initial_color(a.description.load_op, || value(a))?,
        None => None,
    };
    let bound = Bound {
        pass,
        slot,
        fb,
        area,
        images: &images,
        depth: depth.as_deref(),
        single: single.as_deref(),
    };
    let vk = pass
        .vk_fast
        .then(|| bound.scope(target, value))
        .transpose()?;
    Ok(Box::new(Scope {
        area,
        size,
        samples: pass.samples,
        target: first.map(|(a, image)| (image.clone(), target(a))),
        clear,
        dynamic: false,
        resolves,
        blits,
        vk,
        remaining: Default::default(),
    }))
}

/// A subpass with the images that it draws into.
struct Bound<'a> {
    pass: &'a Subpass,
    slot: Slot,
    fb: &'a Framebuffer,
    area: [u32; 4],
    images: &'a [Option<Arc<image::Binding>>],
    depth: Option<&'a image::Binding>,
    /// Where the samples of the only color go, if it is a single one.
    single: Option<&'a image::Binding>,
}

impl Bound<'_> {
    /// The image for the colors if the samples need no memory. Only full, discard-only
    /// multisample attachments can live in tile memory for the whole pass. The original
    /// resolve is recorded as well, so that other draws keep their ordinary fallback.
    fn tile_resolve(&self) -> Option<u64> {
        let ([Some(color)], [Some(image)], [Some(to)], Some(single)) = (
            &self.pass.colors[..],
            self.images,
            &self.pass.resolves[..],
            self.single,
        ) else {
            return None;
        };
        let (from, into) = (color.description, to.description);
        let apart =
            |image: &image::Binding| !Arc::ptr_eq(&image.backing.memory, &single.backing.memory);
        let discards = |z: &Attachment, image: &image::Binding| {
            let a = z.description;
            a.load_op != Load::LOAD
                && a.stencil_load_op != Load::LOAD
                && a.store_op == Store::DONT_CARE
                && a.stencil_store_op == Store::DONT_CARE
                && image.usage == (U::DEPTH_STENCIL_ATTACHMENT | U::TRANSIENT_ATTACHMENT)
                && apart(image)
        };
        let fb = self.fb;
        let fits = self.pass.samples == Samples::TYPE_4
            && self.area == [0, 0, fb.size[0], fb.size[1]]
            && image.size == fb.size
            && fb.layers == 1
            && !self.slot.split()
            && image.usage == (U::COLOR_ATTACHMENT | U::TRANSIENT_ATTACHMENT)
            && from.load_op != Load::LOAD
            && from.store_op == Store::DONT_CARE
            && into.load_op == Load::DONT_CARE
            && into.store_op == Store::STORE
            && apart(image)
            && (self.pass.depth.as_ref().zip(self.depth)).is_none_or(|(z, d)| discards(z, d));
        fits.then_some(single.uid)
    }

    /// Whether the older paths cannot draw here. They know a single image with eight bits
    /// for each channel.
    fn is_general(&self) -> bool {
        match (&self.pass.colors[..], self.images) {
            ([Some(color)], [Some(image)]) => {
                self.slot.split()
                    || self.pass.depth.is_some()
                    || self.fb.layers != 1
                    || image.afbc()
                    || image.size != self.fb.size
                    || color_format(color.description.format).is_err()
            }
            _ => true,
        }
    }

    /// What the path for general draws needs.
    fn scope(
        self,
        target: impl Fn(&Attachment) -> Target,
        value: impl Fn(&Attachment) -> Result<vk::ClearValue>,
    ) -> Result<graphics::vk_fast::ScopeData> {
        use g31_abi::vk::{LOAD_OP_CLEAR, LOAD_OP_DONT_CARE, LOAD_OP_LOAD};
        let pass = self.pass;
        let load = |op| match op {
            Load::CLEAR => LOAD_OP_CLEAR,
            Load::DONT_CARE => LOAD_OP_DONT_CARE,
            _ => LOAD_OP_LOAD,
        };
        let color = |a: &Attachment| {
            let load_op = load(a.description.load_op);
            Ok(graphics::vk_fast::ColorTarget {
                target: target(a),
                load_op,
                clear: match load_op {
                    LOAD_OP_CLEAR => clear_words(value(a)?),
                    _ => [0; 4],
                },
            })
        };
        let colors = pass
            .colors
            .iter()
            .map(|a| a.as_ref().map(color).transpose());
        let depth = |a: &Attachment| {
            let load_op = load(a.description.load_op);
            let stencil_load_op = load(a.description.stencil_load_op);
            let (mut clear_depth, mut clear_stencil) = (1.0, 0);
            if [load_op, stencil_load_op].contains(&LOAD_OP_CLEAR) {
                // SAFETY: depth/stencil attachment uses `depth_stencil` member.
                let ds = unsafe { value(a)?.depth_stencil };
                if load_op == LOAD_OP_CLEAR {
                    clear_depth = ds.depth;
                }
                if !(0.0..=1.0).contains(&clear_depth) {
                    return Err(INVALID);
                }
                if stencil_load_op == LOAD_OP_CLEAR {
                    clear_stencil = ds.stencil as u8;
                }
            }
            Ok(graphics::vk_fast::DepthTarget {
                target: target(a),
                load_op,
                stencil_load_op,
                clear_depth,
                clear_stencil,
            })
        };
        Ok(graphics::vk_fast::ScopeData {
            colors: colors.collect::<Result<_>>()?,
            depth: pass.depth.as_ref().map(depth).transpose()?,
            inputs: pass
                .inputs
                .iter()
                .map(|a| a.as_ref().map(&target))
                .collect(),
            size: self.fb.size,
            layers: self.fb.layers,
            tile_resolve: self.tile_resolve(),
            required: self.is_general(),
            inside: pass.inside(self.slot),
        })
    }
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
            if s.s_type != vk::StructureType::SUBPASS_BEGIN_INFO {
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
            || end[0].s_type != vk::StructureType::SUBPASS_END_INFO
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
        if !items(subpass, 1).is_ok_and(|s| s[0].s_type == vk::StructureType::SUBPASS_END_INFO) {
            command::record_op(cmd, |_, _| Err(INVALID));
            return;
        }
        end(cmd);
    }
}
