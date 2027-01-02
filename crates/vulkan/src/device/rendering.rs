//! Traditional render passes with explicit subpasses and dynamic rendering.
//! Render-pass objects and dynamic rendering share the same layout and load
//! contract. A recorded command pins its image only at queue admission.
use super::*;
use std::sync::Weak;
use vk::{
    AttachmentLoadOp as Load, AttachmentStoreOp as Store, Format as F, ImageUsageFlags as U,
    SampleCountFlags as Samples,
};

/// Of a render pass. The subpasses can have different ones.
const MAX_ATTACHMENTS: usize = 64;
/// Of a framebuffer.
pub(crate) const MAX_LAYERS: u32 = 256;

mod clear;
mod framebuffer;
mod pass;
#[cfg(test)]
mod tests;
use framebuffer::{Attachments, Views, create_framebuffer};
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
    match image::drawn_vk(format) {
        true => Ok(()),
        false => Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
    }
}

fn depth_format_vk(logical: &Logical, format: F) -> Result {
    match format {
        F::D16_UNORM if logical.d16_support() => Ok(()),
        F::D32_SFLOAT if logical.kernels.is_some() => Ok(()),
        _ if image::packs_depth(format) => Ok(()),
        _ => Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED),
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
        Load::CLEAR => Ok(Some(clear_word(value()?))),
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

/// The color for targets with eight bits for a channel. All numbers are fine: integers can
/// look like none, and then this color is not used.
fn clear_word(value: vk::ClearValue) -> u32 {
    // SAFETY: every member of the color has the same four words.
    // Preserve logical RGBA; BGRA selection belongs to hardware writeback.
    let rgba = unsafe { value.color.float32 };
    u32::from_le_bytes(rgba.map(|v| (v.clamp(0., 1.) * 255.).round_ties_even() as u8))
}

fn render_area(area: vk::Rect2D, size: [u32; 2]) -> Result<[u32; 4]> {
    let rect = graphics::scissor(&area)?;
    let fits = g31_abi::rect_fits(rect, size);
    fits.then_some(rect).ok_or(INVALID)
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
            || image.afbc()
        {
            return Err(INVALID);
        }
        Ok(image)
    }
    /// For compute shaders that load single texels or store them.
    pub(super) fn stored(&self, device: vk::Device) -> Result<Arc<image::Binding>> {
        let image = self.image.upgrade().filter(|i| i.live()).ok_or(INVALID)?;
        if self.device != device
            || self.swizzle != [0, 1, 2, 3]
            || !image.usage.contains(U::STORAGE)
            || image.samples != Samples::TYPE_1
            || !image::stored(image.format)
            || image.afbc()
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
            || !self.has_one_aspect()
            || !image.usage.contains(U::SAMPLED)
            || !image::sampled_vk(image.format)
        {
            return Err(INVALID);
        }
        Ok(image)
    }
    /// Shaders read the depth or the stencil through a view, not both.
    fn has_one_aspect(&self) -> bool {
        self.aspects.as_raw().is_power_of_two()
    }
    pub(super) fn is_stencil(&self) -> bool {
        self.aspects == vk::ImageAspectFlags::STENCIL
    }
    /// What shaders read as an input attachment.
    pub(super) fn input_attachment(&self, device: vk::Device) -> Result<Arc<image::Binding>> {
        if !self.has_one_aspect() {
            return Err(INVALID);
        }
        self.attachment(device, U::INPUT_ATTACHMENT, 0)
    }
    /// The color that a pass draws into, which has a single layer.
    pub(super) fn binding(&self, device: vk::Device) -> Result<Arc<image::Binding>> {
        if self.layer_count != 1 {
            return Err(INVALID);
        }
        self.attachment(device, U::COLOR_ATTACHMENT, 0)
    }
    /// What a pass draws into or reads, by what it is for the pass. Layers count from the
    /// first one of the view.
    pub(super) fn attachment(
        &self,
        device: vk::Device,
        role: U,
        layer: u32,
    ) -> Result<Arc<image::Binding>> {
        let fits = match role {
            U::COLOR_ATTACHMENT => !self.is_depth,
            U::DEPTH_STENCIL_ATTACHMENT => self.is_depth,
            _ => true,
        };
        if self.device != device
            || !fits
            || self.count != 1
            || layer >= self.layer_count
            || self.swizzle != [0, 1, 2, 3]
        {
            return Err(INVALID);
        }
        let image = self.image.upgrade();
        let image = image.filter(|i| i.live() && i.usage.contains(role));
        let image = image.ok_or(INVALID)?;
        image.single(self.first, self.base_layer + layer)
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
        use vk::ImageViewType as V;
        let several = matches!(
            info.view_type,
            V::TYPE_1D | V::TYPE_1D_ARRAY | V::TYPE_2D_ARRAY | V::CUBE | V::CUBE_ARRAY | V::TYPE_3D
        );
        if !info.flags.is_empty() || !(info.view_type == V::TYPE_2D || vk_fast && several) {
            return Err(UNSUPPORTED);
        }
        let target = info.image.get()?.binding(d, U::empty())?;
        let target = match vk_fast {
            true => &target.in_format(info.format)?,
            false => target,
        };
        let fits = match info.view_type {
            V::TYPE_1D | V::TYPE_1D_ARRAY => target.line,
            V::TYPE_3D => target.volume_depth.is_some(),
            _ => target.volume_depth.is_none() && !target.line,
        };
        if !fits {
            return Err(INVALID);
        }
        let is_depth = vk_fast && image::is_depth(info.format);
        let r = info.subresource_range;
        let aspect_ok = if vk_fast {
            !r.aspect_mask.is_empty() && image::aspects(info.format).contains(r.aspect_mask)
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
                && match info.view_type {
                    V::TYPE_1D | V::TYPE_2D => layer_count == 1,
                    V::CUBE => target.cube_compatible && layer_count == 6,
                    V::CUBE_ARRAY => target.cube_compatible && layer_count.is_multiple_of(6),
                    _ => true,
                }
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
        } else if !target.usage.intersects(U::SAMPLED | U::STORAGE) {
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
    /// Draws go to the first one. Loads and clears concern all of them.
    layers: u32,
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
    let color = pass.subpasses[0].first().ok_or(UNSUPPORTED)?;
    Ok(color.description.format)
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
    Ok(pass.subpasses[0].samples)
}

/// What a pipeline has to know of a subpass.
pub(super) struct PassInfo {
    /// None for a slot that is empty.
    pub colors: Vec<Option<F>>,
    pub depth: Option<F>,
    /// None if there is no image at all.
    pub samples: Option<Samples>,
    pub slot: Slot,
}

pub(super) unsafe fn pass_vk_info(
    d: vk::Device,
    pass: vk::RenderPass,
    index: u32,
) -> Result<PassInfo> {
    let pass = unsafe { pass.get()? };
    if pass.device != d {
        return Err(INVALID);
    }
    let slot = pass.slot(index as usize)?;
    let pass = &pass.subpasses[index as usize];
    let format = |a: &pass::Attachment| a.description.format;
    let colors: Vec<_> = pass.colors.iter().map(|c| c.as_ref().map(format)).collect();
    let depth = pass.depth.as_ref().map(format);
    let nothing = depth.is_none() && colors.iter().all(Option::is_none);
    Ok(PassInfo {
        colors,
        depth,
        samples: (!nothing).then_some(pass.samples),
        slot,
    })
}

/// A layer of a view that a pass draws into or reads.
#[derive(Clone)]
pub(crate) struct Target {
    view: Weak<View>,
    /// One usage, which says how.
    role: U,
    layer: u32,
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
        let image = view.attachment(view.device, self.role, self.layer);
        image.map_err(|_| Error::StaleObject)
    }
    /// The same for another layer.
    pub(super) fn at_layer(&self, layer: u32) -> Self {
        Self {
            layer,
            ..self.clone()
        }
    }
}

pub(super) struct Scope {
    pub area: [u32; 4],
    pub size: [u32; 2],
    pub samples: Samples,
    /// The first color, if there is one. The older paths draw into it.
    pub target: Option<(Arc<image::Binding>, Target)>,
    pub clear: Option<u32>,
    pub dynamic: bool,
    /// Colors with several samples, and where these go at the end.
    resolves: Vec<[Target; 2]>,
    /// The same for the path for general draws.
    blits: Vec<graphics::vk_fast::RecordedBlit>,
    pub(super) vk: Option<graphics::vk_fast::ScopeData>,
    // Fully captured at begin, so vkCmdNextSubpass borrows no caller arrays.
    pub(super) remaining: std::collections::VecDeque<Box<Scope>>,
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
    /// What the pass has so far, if it is one for general draws.
    pub(super) fn list(&mut self) -> Option<&mut Inside> {
        match self {
            Self::Pass(scope) => scope.vk.as_mut().map(|vk| &mut vk.inside),
            Self::Any(inside) => Some(inside),
        }
    }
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

impl Scope {
    fn partial(&self) -> bool {
        self.area != [0, 0, self.size[0], self.size[1]]
    }
    /// The image of the first color.
    pub(super) fn image(&self) -> Result<&Arc<image::Binding>> {
        Ok(&self.target.as_ref().ok_or(UNSUPPORTED)?.0)
    }
    // In a partial pass the pending load must not be folded into a
    // full-target draw. Emit it independently, including on empty passes.
    pub(super) fn begin_load(&mut self, stream: &queue::Buffer, device: &super::Logical) -> Result {
        if !self.partial() {
            return Ok(());
        }
        if let Some(batch) = &mut self.vk {
            self.clear = None;
            return batch.partial_load(self.area);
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
                samples: self.samples.as_raw(),
            };
            let clear = graphics::Recorded::attachment_clear(self, op)?;
            stream.graphics(clear).map_err(error)?;
        }
        Ok(())
    }
    pub(super) fn flush_load(&mut self, stream: &queue::Buffer) -> Result {
        if self.clear.is_some() {
            stream
                .graphics(graphics::Recorded::finish(self)?)
                .map_err(error)?;
            self.clear = None;
        }
        Ok(())
    }

    pub fn capture(&self) -> Result<Target> {
        Ok(self.target.as_ref().ok_or(UNSUPPORTED)?.1.clone())
    }
    /// What comes behind the draws.
    pub fn end(&mut self, stream: &queue::Buffer) -> Result {
        let area = self.partial().then_some(self.area);
        for [from, to] in std::mem::take(&mut self.resolves) {
            let resolve = graphics::Recorded::resolve_color(from, to, area);
            stream.graphics(resolve).map_err(error)?;
        }
        for resolve in std::mem::take(&mut self.blits) {
            stream.vk_blit(resolve).map_err(error)?;
        }
        Ok(())
    }
}

unsafe fn dynamic_scope(
    cmd: vk::CommandBuffer,
    info: *const vk::RenderingInfo<'_>,
) -> Result<Box<Scope>> {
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
            if extra.image_view != vk::ImageView::null() {
                return Err(UNSUPPORTED);
            }
        }
    }
    let a = unsafe { &items(info.p_color_attachments, 1)?[0] };
    if a.s_type != vk::StructureType::RENDERING_ATTACHMENT_INFO {
        return Err(INVALID);
    }
    load_store(a.load_op, a.store_op)?;
    let view = unsafe { a.image_view.get()? };
    let target = view.binding(cmd.device)?;
    let area = render_area(info.render_area, target.size)?;
    if !matches!(target.samples, Samples::TYPE_1 | Samples::TYPE_4) {
        return Err(UNSUPPORTED);
    }
    let of = |view| Target {
        view: Arc::downgrade(view),
        role: U::COLOR_ATTACHMENT,
        layer: 0,
        traditional: None,
    };
    let resolves = match a.resolve_mode {
        // The resolve view and layout are ignored for NONE.
        vk::ResolveModeFlags::NONE => Vec::new(),
        vk::ResolveModeFlags::AVERAGE => {
            let to = unsafe { a.resolve_image_view.get()? };
            resolve_pair(&target, &*to.binding(cmd.device)?)?;
            vec![[of(view), of(to)]]
        }
        _ => return Err(UNSUPPORTED),
    };
    let clear = initial_color(a.load_op, || Ok(a.clear_value))?;
    Ok(Box::new(Scope {
        area,
        size: target.size,
        samples: target.samples,
        target: Some((target, of(view))),
        clear,
        dynamic: true,
        resolves,
        blits: Vec::new(),
        vk: None,
        remaining: Default::default(),
    }))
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
