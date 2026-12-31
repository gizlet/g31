//! Traditional render passes with explicit subpasses and dynamic rendering.
//! Render-pass objects and dynamic rendering share the same layout and load
//! contract. A recorded command pins its image only at queue admission.
use super::*;
use std::sync::Weak;
use vk::{
    AttachmentLoadOp as Load, AttachmentStoreOp as Store, Format as F, ImageLayout as L,
    ImageUsageFlags as U, SampleCountFlags as Samples,
};

// Independent limits apply to color outputs, input slots and depth/stencil.
const MAX_ATTACHMENTS: usize =
    g31_abi::vk::MAX_COLOR_ATTACHMENTS + g31_abi::vk::MAX_INPUT_ATTACHMENTS as usize + 1;

mod clear;
mod framebuffer;
mod pass;
#[cfg(test)]
mod tests;
use framebuffer::{Attachments, create_framebuffer};
pub(super) use graphics::vk_fast::Inside;
use pass::Pass;
pub(super) use pass::{Slot, continued, known};

fn color_format(format: F) -> Result {
    match format {
        F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM => Ok(()),
        _ => Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
    }
}

fn color_format_vk(format: F) -> Result {
    match format {
        F::R8_UNORM
        | F::R8G8_UNORM
        | F::R5G6B5_UNORM_PACK16
        | F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::A8B8G8R8_UNORM_PACK32
        | F::R16G16_SFLOAT => Ok(()),
        _ => Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
    }
}

fn depth_format_vk(logical: &Logical, format: F) -> Result {
    match format {
        F::D16_UNORM if logical.d16_support() => Ok(()),
        F::D24_UNORM_S8_UINT => Ok(()),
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
    // STORE_OP_DONT_CARE permits retaining the contents. Keep every sample
    // until after the resolve, even if the application discards the source.
    if !matches!(load, Load::CLEAR | Load::LOAD | Load::DONT_CARE)
        || !matches!(store, Store::STORE | Store::DONT_CARE)
    {
        return Err(UNSUPPORTED);
    }
    Ok(())
}

fn initial_color(
    load: Load,
    value: impl FnOnce() -> Result<vk::ClearValue>,
) -> Result<Option<u32>> {
    match load {
        Load::LOAD => Ok(None),
        Load::CLEAR => Ok(Some(clear_word(value()?)?)),
        // Discard only the render area. A deterministic clear avoids
        // reading uninitialized samples inside that rectangle.
        Load::DONT_CARE => Ok(Some(0)),
        _ => Err(UNSUPPORTED),
    }
}

fn resolve_pair(src: &image::Binding, dst: &image::Binding) -> Result {
    if graphics::resolve_fits(src, dst, None) {
        Ok(())
    } else {
        Err(INVALID)
    }
}

/// All bits of a clear color. Its format says what they mean.
fn clear_words(value: vk::ClearValue) -> [u32; 4] {
    // SAFETY: every member of the color has the same four words.
    unsafe { value.color.uint32 }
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

fn render_area(area: vk::Rect2D, target: &image::Binding) -> Result<[u32; 4]> {
    let rect = graphics::scissor(&area)?;
    g31_abi::rect_fits(rect, target.size)
        .then_some(rect)
        .ok_or(INVALID)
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
    pub(super) first: u32,
    pub(super) count: u32,
    pub(super) view_type: vk::ImageViewType,
    pub(super) base_layer: u32,
    pub(super) layer_count: u32,
    pub(super) swizzle: [u8; 4],
    pub(super) is_depth: bool,
    pub(super) aspects: vk::ImageAspectFlags,
    pub(super) device: vk::Device,
    image: Weak<image::Binding>,
}
impl Object for vk::ImageView {
    type Data = Arc<View>;
}
impl View {
    pub(super) fn storage(&self, device: vk::Device) -> Result<Arc<image::Binding>> {
        let image = self.image.upgrade().filter(|i| i.live()).ok_or(INVALID)?;
        if self.device != device
            || self.is_depth
            || self.first != 0
            || self.count != 1
            || self.base_layer != 0
            || self.layer_count != 1
            || self.view_type != vk::ImageViewType::TYPE_2D
            || self.swizzle != [0, 1, 2, 3]
            || !image.usage.contains(U::STORAGE)
            || image.samples != Samples::TYPE_1
            || image.format != F::R8G8B8A8_UNORM
            || image.afbc
        {
            return Err(INVALID);
        }
        Ok(image)
    }
    pub(super) fn sample(&self, device: vk::Device) -> Result<Arc<image::Binding>> {
        let image = self.image.upgrade().filter(|i| i.live()).ok_or(INVALID)?;
        if self.device != device
            || self.is_depth
            || !image.usage.contains(U::SAMPLED)
            || image.samples != Samples::TYPE_1
            || !image::sampled(image.format)
        {
            return Err(INVALID);
        }
        Ok(image)
    }
    pub(super) fn sample_vk(&self, device: vk::Device) -> Result<Arc<image::Binding>> {
        let image = self.image.upgrade().filter(|i| i.live()).ok_or(INVALID)?;
        if self.device != device
            || (self.is_depth && self.aspects != vk::ImageAspectFlags::DEPTH)
            || !image.usage.contains(U::SAMPLED)
            || image.samples != Samples::TYPE_1
            || !image::sampled_vk(image.format)
        {
            return Err(INVALID);
        }
        Ok(image)
    }
    pub(super) fn input_attachment(&self, device: vk::Device) -> Result<Arc<image::Binding>> {
        let image = self.image.upgrade().filter(|i| i.live()).ok_or(INVALID)?;
        if self.device != device
            || self.is_depth
            || self.view_type != vk::ImageViewType::TYPE_2D
            || self.count != 1
            || self.layer_count != 1
            || self.swizzle != [0, 1, 2, 3]
            || image.samples != Samples::TYPE_1
            || !image.usage.contains(U::INPUT_ATTACHMENT)
        {
            return Err(INVALID);
        }
        color_format_vk(image.format)?;
        image.single(self.first, self.base_layer)
    }
    pub(super) fn binding(&self, device: vk::Device) -> Result<Arc<image::Binding>> {
        self.attachment(device, false, U::COLOR_ATTACHMENT)
    }
    pub(super) fn binding_depth(&self, device: vk::Device) -> Result<Arc<image::Binding>> {
        self.attachment(device, true, U::DEPTH_STENCIL_ATTACHMENT)
    }
    /// The level and the layer that a pass draws into.
    fn attachment(
        &self,
        device: vk::Device,
        is_depth: bool,
        usage: U,
    ) -> Result<Arc<image::Binding>> {
        if self.device != device
            || self.is_depth != is_depth
            || self.count != 1
            || self.layer_count != 1
        {
            return Err(INVALID);
        }
        let image = self.image.upgrade();
        let image = image.filter(|i| i.live() && i.usage.contains(usage));
        image.ok_or(INVALID)?.single(self.first, self.base_layer)
    }
}

fn map_swizzle(c: vk::ComponentSwizzle, lane: u8) -> Result<u8> {
    use vk::ComponentSwizzle as C;
    Ok(match c {
        C::IDENTITY => lane,
        C::ZERO => 4,
        C::ONE => 5,
        C::R => 0,
        C::G => 1,
        C::B => 2,
        C::A => 3,
        _ => return Err(UNSUPPORTED),
    })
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
        let vk_fast = d.get()?.vk_fast;
        let vt_ok = info.view_type == vk::ImageViewType::TYPE_2D
            || (vk_fast
                && matches!(
                    info.view_type,
                    vk::ImageViewType::TYPE_2D_ARRAY
                        | vk::ImageViewType::CUBE
                        | vk::ImageViewType::TYPE_3D
                ));
        if !info.flags.is_empty() || !info.p_next.is_null() || !vt_ok {
            return Err(UNSUPPORTED);
        }
        let target = info.image.get()?.binding(d, U::empty())?;
        if target.volume_depth.is_some() != (info.view_type == vk::ImageViewType::TYPE_3D) {
            return Err(INVALID);
        }
        let is_depth = vk_fast && matches!(info.format, F::D16_UNORM | F::D24_UNORM_S8_UINT);
        let r = info.subresource_range;
        let aspect_ok = if is_depth && info.format == F::D16_UNORM {
            r.aspect_mask == vk::ImageAspectFlags::DEPTH
        } else if is_depth {
            let ds = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            !r.aspect_mask.is_empty() && ds.contains(r.aspect_mask)
        } else {
            r.aspect_mask == vk::ImageAspectFlags::COLOR
        };
        let layer_rem = target
            .array_layers
            .checked_sub(r.base_array_layer)
            .ok_or(INVALID)?;
        let layer_count = if r.layer_count == vk::REMAINING_ARRAY_LAYERS {
            layer_rem
        } else {
            r.layer_count
        };
        let layer_ok = if vk_fast {
            layer_count > 0
                && layer_count <= layer_rem
                && (info.view_type != vk::ImageViewType::TYPE_2D || layer_count == 1)
                && (info.view_type != vk::ImageViewType::CUBE
                    || (target.cube_compatible && layer_count == 6))
        } else {
            r.base_array_layer == 0 && layer_count == 1
        };
        if !aspect_ok || !layer_ok {
            return Err(INVALID);
        }
        use vk::ComponentSwizzle as C;
        let c = info.components;
        let swizzle = if vk_fast {
            [
                map_swizzle(c.r, 0)?,
                map_swizzle(c.g, 1)?,
                map_swizzle(c.b, 2)?,
                map_swizzle(c.a, 3)?,
            ]
        } else {
            if !matches!(c.r, C::IDENTITY | C::R)
                || !matches!(c.g, C::IDENTITY | C::G)
                || !matches!(c.b, C::IDENTITY | C::B)
                || !matches!(c.a, C::IDENTITY | C::A)
            {
                return Err(UNSUPPORTED);
            }
            [0, 1, 2, 3]
        };
        let need_usage = if is_depth {
            U::DEPTH_STENCIL_ATTACHMENT | U::SAMPLED
        } else {
            U::SAMPLED | U::COLOR_ATTACHMENT | U::INPUT_ATTACHMENT | U::STORAGE
        };
        if info.format != target.format || !target.usage.intersects(need_usage) {
            return Err(INVALID);
        }
        if is_depth {
            if target.usage.contains(U::DEPTH_STENCIL_ATTACHMENT) {
                depth_format_vk(d.get()?, info.format)?;
            }
            if !matches!(
                info.view_type,
                vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY
            ) {
                return Err(UNSUPPORTED);
            }
        } else if !target.usage.contains(U::SAMPLED) {
            if vk_fast {
                color_format_vk(info.format)?;
            } else {
                color_format(info.format)?;
            }
        }
        let remaining = target
            .levels()
            .checked_sub(r.base_mip_level)
            .ok_or(INVALID)?;
        let count = if r.level_count == vk::REMAINING_MIP_LEVELS {
            remaining
        } else {
            r.level_count
        };
        if count == 0 || count > remaining {
            return Err(INVALID);
        }
        create(
            out,
            alloc,
            Arc::new(View {
                first: r.base_mip_level,
                count,
                view_type: info.view_type,
                base_layer: r.base_array_layer,
                layer_count,
                swizzle,
                is_depth,
                aspects: r.aspect_mask,
                device: d,
                image: Arc::downgrade(target),
            }),
        )
    })
}

pub(super) struct Framebuffer {
    pub(super) device: vk::Device,
    size: [u32; 2],
    compatible: Arc<pass::Compatibility>,
    attachments: Attachments,
}
impl Object for vk::Framebuffer {
    type Data = Arc<Framebuffer>;
}

pub(super) unsafe fn pass_format(d: vk::Device, pass: vk::RenderPass) -> Result<F> {
    let pass = unsafe { pass.get()? };
    if pass.device != d {
        return Err(INVALID);
    }
    // The legacy graphics pipeline always writes a color target.
    Ok(pass.subpasses[0]
        .colors
        .first()
        .ok_or(UNSUPPORTED)?
        .description
        .format)
}

pub(super) unsafe fn pass_samples(d: vk::Device, pass: vk::RenderPass) -> Result<Samples> {
    let pass = unsafe { pass.get()? };
    if pass.device != d {
        return Err(INVALID);
    }
    // The legacy graphics compiler has no subpass slot or input binding data.
    if pass.slot(0)?.split() {
        return Err(UNSUPPORTED);
    }
    Ok(pass.subpasses[0].primary()?.description.samples)
}

pub(super) unsafe fn pass_vk_info(
    d: vk::Device,
    pass: vk::RenderPass,
    index: u32,
) -> Result<(Vec<F>, Option<F>, Samples, Slot)> {
    let pass = unsafe { pass.get()? };
    if pass.device != d {
        return Err(INVALID);
    }
    let slot = pass.slot(index as usize)?;
    let pass = &pass.subpasses[index as usize];
    let colors = pass.colors.iter().map(|c| c.description.format).collect();
    let depth = pass.depth.as_ref().map(|z| z.description.format);
    Ok((colors, depth, pass.primary()?.description.samples, slot))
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
    pub(in crate::device) fn resolve_input(
        &self,
    ) -> std::result::Result<Arc<image::Binding>, Error> {
        let view = self.view.upgrade().ok_or(Error::StaleObject)?;
        view.input_attachment(view.device)
            .map_err(|_| Error::StaleObject)
    }
    pub(crate) fn resolve_depth(&self) -> std::result::Result<Arc<image::Binding>, Error> {
        if let Some((pass, fb)) = &self.traditional
            && (pass.strong_count() == 0 || fb.strong_count() == 0)
        {
            return Err(Error::StaleObject);
        }
        let view = self.view.upgrade().ok_or(Error::StaleObject)?;
        view.binding_depth(view.device)
            .map_err(|_| Error::StaleObject)
    }
}

pub(super) struct ExtraLayout {
    pub(super) image: Arc<image::Binding>,
    pub(super) initial: Option<L>,
    pub(super) active: L,
    pub(super) final_layout: Option<L>,
}

pub(super) struct Scope {
    pub area: [u32; 4],
    pub target: Arc<image::Binding>,
    pub clear: Option<u32>,
    pub dynamic: bool,
    pub final_layout: Option<L>,
    initial: Option<L>,
    active: L,
    references: Target,
    resolve: Option<Resolve>,
    pub(super) extra_layouts: Vec<ExtraLayout>,
    pub(super) vk: Option<graphics::vk_fast::ScopeData>,
    // Fully captured at begin, so vkCmdNextSubpass borrows no caller arrays.
    pub(super) remaining: std::collections::VecDeque<Scope>,
}

/// Where the commands of a pass go.
pub(super) enum Place<'a> {
    /// To the pass that this command buffer has begun.
    Pass(&'a mut Scope),
    /// To every pass that is like the one of which a secondary command buffer
    /// knows when it is recorded.
    Any(&'a mut Inside),
}
impl<'a> Place<'a> {
    /// With the part of the targets that can change.
    pub(super) fn open(self) -> Result<(&'a mut Inside, [u32; 4])> {
        const EVERYWHERE: [u32; 4] = [0, 0, i32::MAX as u32, i32::MAX as u32];
        match self {
            Self::Pass(scope) => {
                let vk = scope.vk.as_mut().ok_or(UNSUPPORTED)?;
                Ok((&mut vk.inside, scope.area))
            }
            Self::Any(inside) => Ok((inside, EVERYWHERE)),
        }
    }
}

struct Resolve {
    image: Arc<image::Binding>,
    references: Target,
    initial: Option<L>,
    active: L,
    final_layout: Option<L>,
}

impl Scope {
    fn partial(&self) -> bool {
        self.area != [0, 0, self.target.size[0], self.target.size[1]]
    }
    // In a partial pass the pending load must not be folded into a
    // full-target draw. Emit it independently, including on empty passes.
    pub(super) fn begin_load(&mut self, stream: &queue::Buffer, device: &super::Logical) -> Result {
        if !self.partial() {
            return Ok(());
        }
        if let Some(batch) = &mut self.vk
            && batch.partial_load(self.area)?
        {
            self.clear = None;
            return Ok(());
        }
        if let Some(word) = self.clear.take() {
            let Some(render) = device.queue.backend.render.as_ref() else {
                return Err(UNSUPPORTED);
            };
            // SAFETY: the render connection retains the root ABI table.
            if unsafe { render.api.graphics_clear() }.is_none() {
                return Err(UNSUPPORTED);
            }
            let op = g31_abi::AttachmentClear {
                rect: self.area,
                color: word.to_le_bytes(),
                samples: self.target.samples.as_raw(),
            };
            stream
                .graphics(graphics::Recorded::attachment_clear(self, op))
                .map_err(error)?;
        }
        Ok(())
    }
    pub(super) fn flush_load(&mut self, stream: &queue::Buffer) -> Result {
        if self.clear.is_some() {
            stream
                .graphics(graphics::Recorded::finish(self))
                .map_err(error)?;
            self.clear = None;
        }
        Ok(())
    }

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
            .map_err(error)?;
        if let Some(r) = &self.resolve {
            stream
                .image_layout(&r.image, r.initial, (!self.dynamic).then_some(r.active))
                .map_err(error)?;
        }
        for ex in &self.extra_layouts {
            stream
                .image_layout(&ex.image, ex.initial, (!self.dynamic).then_some(ex.active))
                .map_err(error)?;
        }
        Ok(())
    }
    pub fn end(&self, stream: &queue::Buffer) -> Result {
        if let Some(r) = &self.resolve {
            // command::end_render already emitted finish(), including the
            // deferred load-op clear of an otherwise empty render pass.
            stream
                .graphics(graphics::Recorded::resolve_color(
                    self.capture(),
                    r.references.clone(),
                    self.partial().then_some(self.area),
                ))
                .map_err(error)?;
            stream
                .image_layout(&r.image, Some(r.active), r.final_layout)
                .map_err(error)?;
        }
        for ex in &self.extra_layouts {
            stream
                .image_layout(&ex.image, Some(ex.active), ex.final_layout)
                .map_err(error)?;
        }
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
    if !a.p_next.is_null() {
        return Err(UNSUPPORTED);
    }
    attachment_layout(a.image_layout, device.synchronization2)?;
    load_store(a.load_op, a.store_op)?;
    let view = unsafe { a.image_view.get()? };
    let target = view.binding(cmd.device)?;
    let area = render_area(info.render_area, &target)?;
    if !matches!(target.samples, Samples::TYPE_1 | Samples::TYPE_4) {
        return Err(UNSUPPORTED);
    }
    let resolve = match a.resolve_mode {
        // The resolve view and layout are ignored for NONE.
        vk::ResolveModeFlags::NONE => None,
        vk::ResolveModeFlags::AVERAGE => {
            attachment_layout(a.resolve_image_layout, device.synchronization2)?;
            let view = unsafe { a.resolve_image_view.get()? };
            let image = view.binding(cmd.device)?;
            resolve_pair(&target, &image)?;
            Some(Resolve {
                image,
                references: Target {
                    view: Arc::downgrade(view),
                    traditional: None,
                },
                initial: Some(a.resolve_image_layout),
                active: a.resolve_image_layout,
                final_layout: None,
            })
        }
        _ => return Err(UNSUPPORTED),
    };
    let clear = initial_color(a.load_op, || Ok(a.clear_value))?;
    Ok(Scope {
        area,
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
        resolve,
        extra_layouts: Vec::new(),
        vk: None,
        remaining: Default::default(),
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
        b"vkCmdNextSubpass" => entry!(pass::next, vk::PFN_vkCmdNextSubpass),
        b"vkCmdNextSubpass2" => entry!(pass::next2, vk::PFN_vkCmdNextSubpass2),
        b"vkCmdEndRenderPass" => entry!(pass::end, vk::PFN_vkCmdEndRenderPass),
        b"vkCmdEndRenderPass2" => entry!(pass::end2, vk::PFN_vkCmdEndRenderPass2),
        b"vkCmdBeginRendering" => entry!(begin_dynamic, vk::PFN_vkCmdBeginRendering),
        b"vkCmdEndRendering" => entry!(end_dynamic, vk::PFN_vkCmdEndRendering),
        b"vkCmdClearAttachments" => entry!(clear::record, vk::PFN_vkCmdClearAttachments),
        _ => None,
    }
}
