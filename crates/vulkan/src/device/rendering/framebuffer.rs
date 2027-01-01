//! An imageless framebuffer owns only the creation contract. Every begin
//! captures its own view references, even across concurrent recordings.
use super::*;

pub(super) type Views = Arc<[Weak<View>]>;

pub(super) enum Attachments {
    Fixed(Views),
    Imageless(Vec<Spec>),
}

pub(super) struct Spec {
    usage: U,
    // Non-mutable images in this profile can have no explicit format
    // list or a single entry. A multi-entry framebuffer list cannot
    // match an explicit singleton, regardless of order.
    singleton: Option<F>,
}

impl Spec {
    unsafe fn parse(
        slot: &vk::FramebufferAttachmentImageInfo<'_>,
        size: [u32; 2],
        format: F,
    ) -> Result<Self> {
        if slot.s_type != vk::StructureType::FRAMEBUFFER_ATTACHMENT_IMAGE_INFO
            || !slot
                .usage
                .intersects(U::COLOR_ATTACHMENT | U::INPUT_ATTACHMENT | U::DEPTH_STENCIL_ATTACHMENT)
            || slot.layer_count == 0
            || slot.width < size[0]
            || slot.height < size[1]
        {
            return Err(INVALID);
        }
        // The current target and image paths only support complete
        // 2D surfaces, one array layer and empty image creation flags.
        if !slot.flags.is_empty() || slot.layer_count != 1 || [slot.width, slot.height] != size {
            return Err(UNSUPPORTED);
        }
        let formats = unsafe { items(slot.p_view_formats, slot.view_format_count)? };
        if formats.contains(&F::UNDEFINED) || !formats.contains(&format) {
            return Err(INVALID);
        }
        Ok(Self {
            usage: slot.usage,
            singleton: (formats.len() == 1).then_some(format),
        })
    }
}

// Each accepted chain has at most one known structure. The shared walker
// checks the common header alignment and bounds malformed linked lists.
unsafe fn node<'a, T: vk::TaggedStructure>(link: *const c_void) -> Result<Option<&'a T>> {
    let mut found = None;
    unsafe {
        chain(link, |kind, p| {
            if kind != T::STRUCTURE_TYPE {
                return Ok(());
            }
            if found.is_some() {
                return Err(INVALID);
            }
            found = Some(&items(p.cast::<T>(), 1)?[0]);
            Ok(())
        })?;
    }
    Ok(found)
}

unsafe fn views(p: *const vk::ImageView, count: u32) -> Result<Views> {
    let views = unsafe { items(p, count)? };
    let view = |view: &vk::ImageView| Ok(Arc::downgrade(unsafe { view.get()? }));
    views.iter().map(view).collect()
}

impl Framebuffer {
    pub(super) unsafe fn select(&self, link: *const c_void) -> Result<Views> {
        let begin = unsafe { node::<vk::RenderPassAttachmentBeginInfo<'_>>(link)? };
        match &self.attachments {
            Attachments::Fixed(bound) => {
                if begin.is_some_and(|b| b.attachment_count != 0) {
                    return Err(INVALID);
                }
                Ok(bound.clone())
            }
            Attachments::Imageless(specs) => {
                let b = begin.ok_or(INVALID)?;
                if b.attachment_count as usize != specs.len() {
                    return Err(INVALID);
                }
                unsafe { views(b.p_attachments, b.attachment_count) }
            }
        }
    }

    /// The image of an attachment that a subpass uses, with the first layer.
    pub(super) fn image(
        &self,
        selected: &Views,
        index: usize,
        role: U,
    ) -> Result<Arc<image::Binding>> {
        let view = selected.get(index).and_then(Weak::upgrade).ok_or(INVALID)?;
        let image = view.attachment(self.device, role, 0)?;
        if view.layer_count < self.layers || (0..2).any(|i| image.size[i] < self.size[i]) {
            return Err(INVALID);
        }
        // SAFETY: the framebuffer belongs to a device that is there.
        if image.size != self.size && !unsafe { self.device.get()? }.vk_fast {
            return Err(UNSUPPORTED);
        }
        if let Attachments::Imageless(specs) = &self.attachments {
            let slot = specs.get(index).ok_or(INVALID)?;
            // No VkImageViewUsageCreateInfo is accepted, so the whole
            // image usage is inherited. Matching only COLOR_ATTACHMENT
            // would incorrectly admit views with different effective usage.
            if image.usage != slot.usage
                || image
                    .view_format
                    .is_some_and(|fmt| slot.singleton != Some(fmt))
            {
                return Err(INVALID);
            }
        }
        Ok(image)
    }
}

pub(super) unsafe extern "system" fn create_framebuffer(
    d: vk::Device,
    info: *const vk::FramebufferCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Framebuffer,
) -> vk::Result {
    // SAFETY: the caller provides the typed create chain and arrays through
    // return. Only immutable metadata or weak view references escape.
    status(|| unsafe {
        prepare(d, out)?;
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::FRAMEBUFFER_CREATE_INFO
            || info.width == 0
            || info.height == 0
            || info.layers == 0
        {
            return Err(INVALID);
        }
        let flag = vk::FramebufferCreateFlags::IMAGELESS;
        if !flag.contains(info.flags)
            || info.layers > MAX_LAYERS
            || info.width > 16384
            || info.height > 16384
        {
            return Err(UNSUPPORTED);
        }
        let pass = info.render_pass.get()?;
        if pass.device != d || info.attachment_count as usize != pass.compatible.attachments.len() {
            return Err(INVALID);
        }
        let size = [info.width, info.height];
        let extra = node::<vk::FramebufferAttachmentsCreateInfo<'_>>(info.p_next)?;
        let attachments = if info.flags.contains(flag) {
            if !d.get()?.imageless {
                return Err(UNSUPPORTED);
            }
            let spec = extra.ok_or(INVALID)?;
            if spec.attachment_image_info_count != info.attachment_count {
                return Err(INVALID);
            }
            let entries = items(
                spec.p_attachment_image_infos,
                spec.attachment_image_info_count,
            )?;
            let mut slots = Vec::new();
            slots.try_reserve_exact(entries.len()).map_err(|_| OOM)?;
            for (entry, &(format, _)) in entries.iter().zip(&pass.compatible.attachments) {
                slots.push(Spec::parse(entry, size, format)?);
            }
            // pAttachments is ignored for IMAGELESS, including non-null values.
            Attachments::Imageless(slots)
        } else {
            Attachments::Fixed(views(info.p_attachments, info.attachment_count)?)
        };
        let fb = Framebuffer {
            device: d,
            size,
            layers: info.layers,
            compatible: pass.compatible.clone(),
            attachments,
        };
        if let Attachments::Fixed(bound) = &fb.attachments {
            pass.validate_framebuffer(&fb, bound)?;
            for image in pass.images(&fb, bound) {
                if image.size != fb.size {
                    image.keep_in_rows()?;
                }
            }
        }
        create(out, alloc, Arc::new(fb))
    })
}
