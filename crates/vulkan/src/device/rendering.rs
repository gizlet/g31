//! A single full-size, single-sample UNORM target on the diagnostic queue.
//! Render-pass objects and dynamic rendering share the same layout and load
//! contract. A recorded command pins its image only at queue admission.
use super::*;
use std::sync::Weak;
use vk::{
    AttachmentLoadOp as Load, AttachmentStoreOp as Store, Format as F, ImageLayout as L,
    ImageUsageFlags as U,
};

mod pass;
#[cfg(test)]
mod tests;
use pass::Pass;

fn color_format(format: F) -> Result {
    match format {
        F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM => Ok(()),
        _ => Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
    }
}

fn attachment_layout(layout: L, sync2: bool) -> Result {
    match layout {
        L::GENERAL | L::COLOR_ATTACHMENT_OPTIMAL => Ok(()),
        L::ATTACHMENT_OPTIMAL if sync2 => Ok(()),
        _ => Err(UNSUPPORTED),
    }
}

fn load_store(load: Load, store: Store) -> Result {
    if !matches!(load, Load::CLEAR | Load::LOAD) || store != Store::STORE {
        return Err(UNSUPPORTED);
    }
    Ok(())
}

fn clear_word(value: vk::ClearValue) -> Result<u32> {
    // SAFETY: both supported UNORM formats use the four float member.
    // Preserve logical RGBA; BGRA selection belongs to hardware writeback.
    let rgba = unsafe { value.color.float32 };
    if rgba.iter().any(|v| !v.is_finite()) {
        return Err(INVALID);
    }
    Ok(u32::from_le_bytes(
        rgba.map(|v| (v.clamp(0., 1.) * 255.).round_ties_even() as u8),
    ))
}

fn full_area(area: vk::Rect2D, target: &image::Binding) -> Result {
    if area.offset.x != 0
        || area.offset.y != 0
        || [area.extent.width, area.extent.height] != target.size
    {
        return Err(UNSUPPORTED);
    }
    Ok(())
}

unsafe fn prepare<H: Handle>(device: vk::Device, out: *mut H) -> Result {
    if out.is_null() || !out.is_aligned() {
        return Err(INVALID);
    }
    // SAFETY: the application supplies one writable handle.
    unsafe {
        out.write(H::from_raw(0));
        device.get()?.queue.check_live()
    }
}

pub(super) struct View {
    device: vk::Device,
    image: Weak<image::Binding>,
}
impl Object for vk::ImageView {
    type Data = Arc<View>;
}
impl View {
    fn binding(&self, device: vk::Device) -> Result<Arc<image::Binding>> {
        if device != self.device {
            return Err(INVALID);
        }
        self.image
            .upgrade()
            .filter(|i| i.backing.memory.live())
            .ok_or(INVALID)
    }
}

unsafe extern "system" fn create_view(
    d: vk::Device,
    info: *const vk::ImageViewCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::ImageView,
) -> vk::Result {
    status(|| unsafe {
        prepare(d, out)?;
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::IMAGE_VIEW_CREATE_INFO {
            return Err(INVALID);
        }
        if !info.flags.is_empty()
            || !info.p_next.is_null()
            || info.view_type != vk::ImageViewType::TYPE_2D
        {
            return Err(UNSUPPORTED);
        }
        let r = info.subresource_range;
        if r.aspect_mask != vk::ImageAspectFlags::COLOR
            || r.base_mip_level != 0
            || r.base_array_layer != 0
            || !matches!(r.level_count, 1 | vk::REMAINING_MIP_LEVELS)
            || !matches!(r.layer_count, 1 | vk::REMAINING_ARRAY_LAYERS)
        {
            return Err(INVALID);
        }
        use vk::ComponentSwizzle as C;
        let c = info.components;
        if !matches!(c.r, C::IDENTITY | C::R)
            || !matches!(c.g, C::IDENTITY | C::G)
            || !matches!(c.b, C::IDENTITY | C::B)
            || !matches!(c.a, C::IDENTITY | C::A)
        {
            return Err(UNSUPPORTED);
        }
        color_format(info.format)?;
        let target = info.image.get()?.binding(d, U::COLOR_ATTACHMENT)?;
        if info.format != target.format {
            return Err(INVALID);
        }
        create(
            out,
            alloc,
            Arc::new(View {
                device: d,
                image: Arc::downgrade(target),
            }),
        )
    })
}

pub(super) struct Framebuffer {
    device: vk::Device,
    format: F,
    view: Weak<View>,
}
impl Object for vk::Framebuffer {
    type Data = Arc<Framebuffer>;
}

unsafe extern "system" fn create_framebuffer(
    d: vk::Device,
    info: *const vk::FramebufferCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Framebuffer,
) -> vk::Result {
    status(|| unsafe {
        prepare(d, out)?;
        let info = &items(info, 1)?[0];
        if info.s_type != vk::StructureType::FRAMEBUFFER_CREATE_INFO {
            return Err(INVALID);
        }
        if !info.flags.is_empty()
            || !info.p_next.is_null()
            || info.attachment_count != 1
            || info.layers != 1
        {
            return Err(UNSUPPORTED);
        }
        let pass = info.render_pass.get()?;
        let view = items(info.p_attachments, 1)?[0].get()?;
        let target = view.binding(d)?;
        pass.check(d, &target)?;
        if [info.width, info.height] != target.size {
            return Err(UNSUPPORTED);
        }
        // The compatible render pass supplied at begin need not be the
        // original object used to create this framebuffer.
        create(
            out,
            alloc,
            Arc::new(Framebuffer {
                device: d,
                format: target.format,
                view: Arc::downgrade(view),
            }),
        )
    })
}

pub(super) unsafe fn pass_format(d: vk::Device, pass: vk::RenderPass) -> Result<F> {
    let pass = unsafe { pass.get()? };
    if pass.device != d {
        return Err(INVALID);
    }
    Ok(pass.format)
}

#[derive(Clone)]
pub(crate) struct Target {
    view: Weak<View>,
    traditional: Option<(Weak<Pass>, Weak<Framebuffer>)>,
}
impl Target {
    pub(crate) fn resolve(&self) -> std::result::Result<Arc<image::Binding>, Error> {
        if let Some((pass, fb)) = &self.traditional
            && (pass.strong_count() == 0 || fb.strong_count() == 0)
        {
            return Err(Error::StaleObject);
        }
        let view = self.view.upgrade().ok_or(Error::StaleObject)?;
        view.binding(view.device).map_err(|_| Error::StaleObject)
    }
}

pub(super) struct Scope {
    pub target: Arc<image::Binding>,
    pub clear: Option<u32>,
    pub dynamic: bool,
    pub final_layout: Option<L>,
    initial: Option<L>,
    active: L,
    references: Target,
}

impl Scope {
    pub fn capture(&self) -> Target {
        self.references.clone()
    }
    pub fn begin(&self, stream: &queue::Buffer) -> Result {
        stream
            .image_layout(
                &self.target,
                self.initial,
                (!self.dynamic).then_some(self.active),
            )
            .map_err(error)
    }
    pub fn end(&self, stream: &queue::Buffer) -> Result {
        stream
            .image_layout(&self.target, Some(self.active), self.final_layout)
            .map_err(error)
    }
}

unsafe fn dynamic_scope(
    cmd: vk::CommandBuffer,
    info: *const vk::RenderingInfo<'_>,
) -> Result<Scope> {
    let cmd = unsafe { cmd.get()? };
    let device = unsafe { cmd.device.get()? };
    if !cmd.dynamic_rendering || !device.dynamic_rendering {
        return Err(UNSUPPORTED);
    }
    let info = unsafe { &items(info, 1)?[0] };
    if info.s_type != vk::StructureType::RENDERING_INFO {
        return Err(INVALID);
    }
    if !info.flags.is_empty()
        || !info.p_next.is_null()
        || info.layer_count != 1
        || info.view_mask != 0
        || info.color_attachment_count != 1
    {
        return Err(UNSUPPORTED);
    }
    // A caller may pass preallocated depth and stencil descriptions with
    // null views. Only an actual attachment would require depth storage.
    for optional in [info.p_depth_attachment, info.p_stencil_attachment] {
        if !optional.is_null() {
            let extra = unsafe { &items(optional, 1)?[0] };
            if extra.s_type != vk::StructureType::RENDERING_ATTACHMENT_INFO {
                return Err(INVALID);
            }
            if !extra.p_next.is_null() || extra.image_view != vk::ImageView::null() {
                return Err(UNSUPPORTED);
            }
        }
    }
    let a = unsafe { &items(info.p_color_attachments, 1)?[0] };
    if a.s_type != vk::StructureType::RENDERING_ATTACHMENT_INFO {
        return Err(INVALID);
    }
    if !a.p_next.is_null() || !a.resolve_mode.is_empty() {
        return Err(UNSUPPORTED);
    }
    attachment_layout(a.image_layout, device.synchronization2)?;
    load_store(a.load_op, a.store_op)?;
    let view = unsafe { a.image_view.get()? };
    let target = view.binding(cmd.device)?;
    full_area(info.render_area, &target)?;
    let clear = (a.load_op == Load::CLEAR)
        .then(|| clear_word(a.clear_value))
        .transpose()?;
    Ok(Scope {
        target,
        clear,
        dynamic: true,
        final_layout: None,
        initial: Some(a.image_layout),
        active: a.image_layout,
        references: Target {
            view: Arc::downgrade(view),
            traditional: None,
        },
    })
}

unsafe extern "system" fn begin_dynamic(
    cmd: vk::CommandBuffer,
    info: *const vk::RenderingInfo<'_>,
) {
    unsafe { command::begin_render(cmd, dynamic_scope(cmd, info)) }
}
unsafe extern "system" fn end_dynamic(cmd: vk::CommandBuffer) {
    unsafe { command::end_render(cmd, true) }
}

pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCreateImageView" => entry!(create_view, vk::PFN_vkCreateImageView),
        b"vkDestroyImageView" => entry!(destroy::<vk::ImageView>, vk::PFN_vkDestroyImageView),
        b"vkCreateFramebuffer" => entry!(create_framebuffer, vk::PFN_vkCreateFramebuffer),
        b"vkDestroyFramebuffer" => entry!(destroy::<vk::Framebuffer>, vk::PFN_vkDestroyFramebuffer),
        b"vkCreateRenderPass" => entry!(pass::create1, vk::PFN_vkCreateRenderPass),
        b"vkCreateRenderPass2" => entry!(pass::create2, vk::PFN_vkCreateRenderPass2),
        b"vkDestroyRenderPass" => entry!(destroy::<vk::RenderPass>, vk::PFN_vkDestroyRenderPass),
        b"vkGetRenderAreaGranularity" => {
            entry!(pass::granularity, vk::PFN_vkGetRenderAreaGranularity)
        }
        b"vkCmdBeginRenderPass" => entry!(pass::begin, vk::PFN_vkCmdBeginRenderPass),
        b"vkCmdBeginRenderPass2" => entry!(pass::begin2, vk::PFN_vkCmdBeginRenderPass2),
        b"vkCmdEndRenderPass" => entry!(pass::end, vk::PFN_vkCmdEndRenderPass),
        b"vkCmdEndRenderPass2" => entry!(pass::end2, vk::PFN_vkCmdEndRenderPass2),
        b"vkCmdBeginRendering" => entry!(begin_dynamic, vk::PFN_vkCmdBeginRendering),
        b"vkCmdEndRendering" => entry!(end_dynamic, vk::PFN_vkCmdEndRendering),
        _ => None,
    }
}
