//! General Vulkan graphics bridge over `g31_abi::GraphicsVk`.
//! Compiled programs, render-pass batching, texture caching, and async `fs_waits`
//! chaining all execute inside `g31-core` / `g31-linux`.
use super::*;
use crate::device::query::samples::{Active, Begun, Samples, Step, Uses};
use g31_abi::{
    GraphicsVk, GraphicsVkCount, GraphicsVkMark, GraphicsVkSteps, Handle as Token, vk as abi,
};
use g31_execution::Waker;
use std::{borrow::Cow, mem::MaybeUninit, ops::Range, sync::Weak};
use vk::StructureType as Ty;

mod arguments;
mod recorded;
mod resolved;
mod resources;
pub(in crate::device) use arguments::Numbers;
pub(super) use arguments::{Arguments, Place};
pub(crate) use recorded::RecordedPass;
pub(super) use recorded::record_draw;
pub(in crate::device) use recorded::{Changes, ColorTarget, DepthTarget, Inside, ScopeData};
pub(crate) use resolved::ResolvedPass;
pub(in crate::device) use resources::{Sets, Stored, Texture, is_input, used_sets};

pub(crate) struct Session {
    render: Arc<Render>,
    ops: &'static GraphicsVk,
    steps: &'static GraphicsVkSteps,
    raw: Token,
}

// SAFETY: `VkSession` internally synchronizes all mutable state behind a Mutex,
// and `render` keeps the underlying `Device` alive past `destroy_vk_session`.
unsafe impl Send for Session {}
unsafe impl Sync for Session {}

impl Session {
    pub(crate) fn new(render: Arc<Render>, ops: &'static GraphicsVk) -> Option<Arc<Self>> {
        if render.device.is_null() {
            return None;
        }
        // SAFETY: the core keeps its immutable tables for process life.
        let steps = unsafe { render.api.graphics_vk_steps() }?;
        // SAFETY: `render.device` is live and `ops` matches the negotiated table.
        let raw = unsafe { (ops.create_vk_session)(render.device) };
        if raw.is_null() {
            return None;
        }
        Some(Arc::new(Self {
            render,
            ops,
            steps,
            raw,
        }))
    }

    pub(crate) fn wait(&self) -> std::result::Result<(), Error> {
        let rc = unsafe { (self.ops.wait_vk_session)(self.raw) };
        if rc == 0 {
            Ok(())
        } else {
            Err(Error::DeviceLost)
        }
    }

    /// As long as the result lives, this thread sees to the end of its own jobs when it
    /// waits for the session.
    pub(crate) fn own_jobs(&self) -> OwnJobs {
        (self.steps.own_vk_jobs)(true);
        OwnJobs {
            end: self.steps.own_vk_jobs,
            here: std::marker::PhantomData,
        }
    }

    /// Until the result ends, small passes may wait for others, to go to the kernel together.
    pub(crate) fn collect(&self) -> std::result::Result<Collected<'_>, Error> {
        // SAFETY: the session is live.
        match unsafe { (self.steps.collect_vk_passes)(self.raw, true) } {
            0 => Ok(Collected(self)),
            _ => Err(Error::DeviceLost),
        }
    }

    /// Mark the end of all passes so far, or wait for it if the core has no
    /// marks to give.
    pub(crate) fn mark(self: &Arc<Self>) -> std::result::Result<Option<Mark>, Error> {
        // SAFETY: the core keeps its immutable table for process life, and
        // the session is live.
        if let Some(ops) = unsafe { self.render.api.graphics_vk_mark() } {
            let raw = unsafe { (ops.mark_vk_session)(self.raw) };
            if !raw.is_null() {
                return Ok(Some(Mark {
                    session: self.clone(),
                    ops,
                    raw,
                }));
            }
        }
        self.wait()?;
        Ok(None)
    }

    /// A new counter of samples.
    pub(crate) fn counter(&self) -> std::result::Result<Counter, Error> {
        // SAFETY: the core keeps its immutable table for process life, and
        // the session is live.
        let (ops, raw) = unsafe {
            let ops = self.render.api.graphics_vk_count();
            let ops = ops.ok_or(Error::InvalidSync)?;
            (ops, (ops.create_vk_counter)(self.raw))
        };
        if raw.is_null() {
            return Err(Error::OutOfMemory);
        }
        Ok(Counter {
            _render: self.render.clone(),
            ops,
            raw,
        })
    }

    /// Run dispatches one after the other, behind everything so far.
    pub(crate) fn dispatch(
        &self,
        dispatches: &[abi::DispatchDesc],
    ) -> std::result::Result<(), Error> {
        let ops = &self.steps.base;
        // SAFETY: the core borrows the descriptions, and what they name, for
        // this call only.
        match unsafe { (ops.dispatch_vk)(self.raw, dispatches.as_ptr(), dispatches.len() as u32) } {
            0 => Ok(()),
            _ => Err(Error::DeviceLost),
        }
    }

    /// Carry out transfers one after the other, behind everything so far.
    pub(crate) fn transfer(&self, transfers: &[abi::Transfer]) -> std::result::Result<(), Error> {
        let count = transfers.len() as u32;
        // SAFETY: the core borrows the descriptions, and what they name, for
        // this call only.
        match unsafe { (self.steps.transfer_vk)(self.raw, transfers.as_ptr(), count) } {
            0 => Ok(()),
            _ => Err(Error::DeviceLost),
        }
    }

    /// Copy out what some memory holds after everything so far.
    fn read(
        &self,
        memory: &memory::Allocation,
        offset: u64,
        out: &mut [u8],
    ) -> std::result::Result<(), Error> {
        let ops = &self.steps.base;
        // SAFETY: the session and the memory are live, and the core checks the
        // range.
        let status = unsafe {
            (ops.read_vk_buffer)(self.raw, memory.bo, offset, out.as_mut_ptr(), out.len())
        };
        match status {
            0 => Ok(()),
            _ => Err(Error::DeviceLost),
        }
    }

    /// Hand a pass to the core. True if it also takes care of the resolve that
    /// the pass names.
    fn submit(&self, pass: &abi::Steps) -> std::result::Result<bool, Error> {
        // SAFETY: the core borrows the description, and all that it names, for
        // this call only.
        match unsafe { (self.steps.submit_vk_steps)(self.raw, pass) } {
            0 => Ok(!pass.resolve.is_null()),
            g31_abi::VK_RESOLVE_LAYERED => Ok(false),
            _ => Err(Error::DeviceLost),
        }
    }

    /// Take back the compression of an image. What is in it stays.
    pub(crate) fn to_rows(&self, image: &image::Binding) -> std::result::Result<(), Error> {
        let rows = abi::Rows {
            bo: image.backing.memory.bo,
            format: image.format.as_raw() as u32,
            width: image.size[0],
            height: image.size[1],
            stride: image.stride as u32,
        };
        // Nothing has to be copied if nobody has written to the image.
        let session = match image.writes() {
            0 => ptr::null_mut(),
            _ => self.raw,
        };
        // SAFETY: the session and the memory of the image are live.
        match unsafe { (self.steps.image_to_rows)(session, &rows) } {
            0 => Ok(()),
            _ => Err(Error::DeviceLost),
        }
    }

    pub(crate) fn blit(&self, desc: &abi::BlitDesc) -> std::result::Result<(), Error> {
        let rc = unsafe { (self.ops.blit_vk_image)(self.raw, desc) };
        if rc == 0 {
            Ok(())
        } else {
            Err(Error::DeviceLost)
        }
    }

    fn mix(&self, desc: &abi::Mix) -> std::result::Result<(), Error> {
        // SAFETY: the session and the memory of both images are live.
        match unsafe { (self.steps.mix_vk_image)(self.raw, desc) } {
            0 => Ok(()),
            _ => Err(Error::DeviceLost),
        }
    }

    pub(crate) fn copy_image_buffer(
        &self,
        desc: &abi::ImageBufferCopy,
    ) -> std::result::Result<(), Error> {
        let rc = unsafe { (self.ops.copy_vk_image_buffer)(self.raw, desc) };
        if rc == 0 {
            Ok(())
        } else {
            Err(Error::DeviceLost)
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: sole owner, destroyed before `self.render` drops.
        unsafe { (self.ops.destroy_vk_session)(self.raw) };
    }
}

/// Counts the samples of the draws that name it.
pub(crate) struct Counter {
    _render: Arc<Render>,
    ops: &'static GraphicsVkCount,
    raw: Token,
}

// SAFETY: the core synchronizes a counter, and allows any thread.
unsafe impl Send for Counter {}
unsafe impl Sync for Counter {}

impl Samples for Counter {
    fn read(&self) -> std::result::Result<Option<u64>, Error> {
        let mut samples = 0;
        // SAFETY: the counter is live, and there is room for the number.
        match unsafe { (self.ops.read_vk_counter)(self.raw, &mut samples) } {
            0 => Ok(None),
            1 => Ok(Some(samples)),
            _ => Err(Error::DeviceLost),
        }
    }
}

impl Drop for Counter {
    fn drop(&mut self) {
        // SAFETY: the only reference.
        unsafe { (self.ops.destroy_vk_counter)(self.raw) };
    }
}

pub(crate) struct OwnJobs {
    end: extern "C" fn(bool),
    /// It belongs to its thread.
    here: std::marker::PhantomData<*const ()>,
}

impl Drop for OwnJobs {
    fn drop(&mut self) {
        (self.end)(false);
    }
}

/// Small passes that wait for others.
pub(crate) struct Collected<'a>(&'a Session);

impl Collected<'_> {
    /// Nothing waits any more.
    pub(crate) fn submit(self) -> std::result::Result<(), Error> {
        match std::mem::ManuallyDrop::new(self).end() {
            0 => Ok(()),
            _ => Err(Error::DeviceLost),
        }
    }

    fn end(&self) -> i32 {
        // SAFETY: the session is live, and each one ends once.
        unsafe { (self.0.steps.collect_vk_passes)(self.0.raw, false) }
    }
}

impl Drop for Collected<'_> {
    fn drop(&mut self) {
        // What went wrong before matters more.
        self.end();
    }
}

/// A place in the stream of passes. It outlives neither its session nor the
/// device of that.
pub(crate) struct Mark {
    session: Arc<Session>,
    ops: &'static GraphicsVkMark,
    raw: Token,
}

// SAFETY: a mark has a single owner, and the core allows any thread.
unsafe impl Send for Mark {}

impl Mark {
    /// Whether the GPU has got there. If not, the waker is called as soon as
    /// it makes sense to ask again.
    pub(crate) fn reached(&self, waker: &Waker) -> std::result::Result<bool, Error> {
        unsafe extern "C" fn wake(argument: *mut c_void) {
            // SAFETY: the box below, which a result of 0 hands over once.
            unsafe { Box::from_raw(argument.cast::<Waker>()) }.wake();
        }
        let argument = Box::into_raw(Box::new(waker.clone()));
        // SAFETY: both handles are live, and this is the only reference to
        // the mark that is in use.
        let result =
            unsafe { (self.ops.poll_vk_mark)(self.session.raw, self.raw, wake, argument.cast()) };
        if result != 0 {
            // SAFETY: the core has not taken it.
            drop(unsafe { Box::from_raw(argument) });
        }
        match result {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Error::DeviceLost),
        }
    }
}

impl Drop for Mark {
    fn drop(&mut self) {
        // SAFETY: the only reference.
        unsafe { (self.ops.destroy_vk_mark)(self.raw) };
    }
}

pub(in crate::device) struct Program {
    pub(in crate::device) ops: &'static GraphicsVk,
    pub(in crate::device) raw: Token,
    pub(in crate::device) info: abi::ProgramInfo,
    /// What the shaders read from memory themselves.
    pub(in crate::device) buffers: Vec<abi::KernelBuffer>,
}

unsafe impl Send for Program {}
unsafe impl Sync for Program {}

impl Drop for Program {
    fn drop(&mut self) {
        unsafe { (self.ops.destroy_vk_program)(self.raw) };
    }
}

#[derive(Clone, Copy)]
pub(super) struct BindingInfo {
    pub binding: u32,
    pub stride: u32,
    pub rate: u32,
    pub divisor: u32,
}

pub(crate) const INLINE_CLEAR_TOPOLOGY: u32 = 0x7FFF_0001;

/// Eight bits of each number of a color, for a core that takes no more.
fn clear_bytes(words: [u32; 4]) -> [u8; 4] {
    words.map(|v| (f32::from_bits(v).clamp(0., 1.) * 255.).round_ties_even() as u8)
}

#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(in crate::device) struct InlineClear {
    pub rect: [u32; 4],
    /// The attachment and all bits of its color.
    pub color: Option<(u32, [u32; 4])>,
    pub depth: Option<f32>,
    pub stencil: Option<u8>,
}

/// What a pipeline adds to the depth of its triangles: the constant factor, the
/// slope factor and the limit.
#[derive(Clone, Copy)]
enum Bias {
    None,
    Fixed([f32; 3]),
    Dynamic,
}

/// A fragment shader without effects, for pipelines that have none. Their depths and
/// stencils are written all the same.
#[rustfmt::skip]
const NOTHING: [u32; 32] = [
    0x0723_0203, 0x0001_0000, 0, 5, 0,
    2 << 16 | 17, 1,
    3 << 16 | 14, 0, 1,
    5 << 16 | 15, 4, 1, u32::from_le_bytes(*b"main"), 0,
    3 << 16 | 16, 1, 7,
    2 << 16 | 19, 2,
    3 << 16 | 33, 3, 2,
    5 << 16 | 54, 2, 1, 0, 3,
    2 << 16 | 248, 4,
    1 << 16 | 253,
    1 << 16 | 56,
];

pub(in crate::device) struct VkPipeline {
    pub(in crate::device) device: vk::Device,
    program: Arc<Program>,
    slot: rendering::Slot,
    layout: Arc<pipeline::PipelineLayout>,
    /// No triangle of it gets to the pixels.
    discards: bool,
    bindings: Vec<BindingInfo>,
    attrs: Vec<abi::VertexAttr>,
    topology: u32,
    primitive_restart: bool,
    cull_mode: u32,
    front_face: u32,
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
    depth_bias: Bias,
    /// Of lines, none if the command buffer has it.
    line_width: Option<f32>,
    stencil_test: bool,
    stencil: abi::StencilDesc,
    stencil_back: abi::StencilDesc,
    blends: Vec<abi::BlendDesc>,
    blend_constants: [f32; 4],
    dyn_blend_constants: bool,
    dyn_stencil_compare: bool,
    dyn_stencil_write: bool,
    dyn_stencil_reference: bool,
    static_viewport: Option<([f32; 4], [f32; 2])>,
    static_scissor: Option<[u32; 4]>,
    color_count: usize,
    has_depth: bool,
    samples: vk::SampleCountFlags,
    coverage: abi::Coverage4,
    /// The sets that the shaders read, one bit for each.
    sets: u32,
}

unsafe impl Send for VkPipeline {}
unsafe impl Sync for VkPipeline {}

pub(super) unsafe fn try_compile(
    info: &vk::GraphicsPipelineCreateInfo<'_>,
    request: &mut pipeline::creation::Request<'_>,
) -> Result<pipeline::Pipeline> {
    let render = request
        .logical
        .queue
        .backend
        .render
        .as_ref()
        .ok_or(UNSUPPORTED)?;
    let tables = Tables::of(render).ok_or(UNSUPPORTED)?;
    let device = request.device;
    if info.s_type != Ty::GRAPHICS_PIPELINE_CREATE_INFO || !matches!(info.stage_count, 1 | 2) {
        return Err(UNSUPPORTED);
    }
    if info.render_pass == vk::RenderPass::null() || request.rendering.is_some() {
        return Err(UNSUPPORTED);
    }
    let rendering::PassInfo {
        colors: color_formats,
        depth: depth_format,
        samples,
        slot,
    } = unsafe { rendering::pass_vk_info(device, info.render_pass, info.subpass)? };
    let layout = unsafe { info.layout.get()? };
    if layout.device != device {
        return Err(INVALID);
    }
    unsafe {
        let vi = &items(info.p_vertex_input_state, 1)?[0];
        if vi.s_type != Ty::PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO || !vi.flags.is_empty() {
            return Err(INVALID);
        }
        let mut divisors: Vec<(u32, u32)> = Vec::new();
        chain(vi.p_next, |kind, p| {
            if kind == Ty::PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT {
                let d = &*p.cast::<vk::PipelineVertexInputDivisorStateCreateInfoEXT<'_>>();
                for e in items(d.p_vertex_binding_divisors, d.vertex_binding_divisor_count)? {
                    divisors.push((e.binding, e.divisor.max(1)));
                }
            }
            Ok(())
        })?;
        if vi.vertex_binding_description_count as usize > abi::MAX_VERTEX_INPUTS
            || vi.vertex_attribute_description_count as usize > abi::MAX_VERTEX_INPUTS
        {
            return Err(UNSUPPORTED);
        }
        let mut bindings = Vec::new();
        for b in items(
            vi.p_vertex_binding_descriptions,
            vi.vertex_binding_description_count,
        )? {
            let rate = match b.input_rate {
                vk::VertexInputRate::VERTEX => 0,
                vk::VertexInputRate::INSTANCE => 1,
                _ => return Err(UNSUPPORTED),
            };
            let divisor = divisors
                .iter()
                .find(|&&(bind, _)| bind == b.binding)
                .map_or(1, |&(_, div)| div);
            bindings.push(BindingInfo {
                binding: b.binding,
                stride: b.stride,
                rate,
                divisor,
            });
        }
        let mut attrs = Vec::new();
        for a in items(
            vi.p_vertex_attribute_descriptions,
            vi.vertex_attribute_description_count,
        )? {
            attrs.push(abi::VertexAttr {
                location: a.location,
                binding: a.binding,
                format: a.format.as_raw() as u32,
                offset: a.offset,
            });
        }

        let ia = &items(info.p_input_assembly_state, 1)?[0];
        if ia.s_type != Ty::PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO {
            return Err(INVALID);
        }
        let topology = match ia.topology {
            vk::PrimitiveTopology::POINT_LIST => 0,
            vk::PrimitiveTopology::LINE_LIST => 1,
            vk::PrimitiveTopology::LINE_STRIP => 2,
            vk::PrimitiveTopology::TRIANGLE_LIST => 3,
            vk::PrimitiveTopology::TRIANGLE_STRIP => 4,
            vk::PrimitiveTopology::TRIANGLE_FAN => 5,
            _ => return Err(UNSUPPORTED),
        };
        let primitive_restart = ia.primitive_restart_enable != 0;

        let rs = &items(info.p_rasterization_state, 1)?[0];
        if rs.s_type != Ty::PIPELINE_RASTERIZATION_STATE_CREATE_INFO
            || rs.polygon_mode != vk::PolygonMode::FILL
            || rs.depth_clamp_enable != 0
        {
            return Err(UNSUPPORTED);
        }
        // The states behind the rasterizer can be anything then.
        let discards = rs.rasterizer_discard_enable != 0;
        let no_samples = vk::PipelineMultisampleStateCreateInfo::default();
        let one = vk::SampleCountFlags::TYPE_1;
        let no_samples = no_samples.rasterization_samples(samples.unwrap_or(one));
        let no_attachments =
            [vk::PipelineColorBlendAttachmentState::default(); abi::MAX_COLOR_ATTACHMENTS];
        let no_attachments = no_attachments.get(..color_formats.len()).ok_or(INVALID)?;
        let no_blends = vk::PipelineColorBlendStateCreateInfo::default();
        let no_blends = no_blends.attachments(no_attachments);
        let no_depths = vk::PipelineDepthStencilStateCreateInfo::default();
        let mut depth_bias = match rs.depth_bias_enable {
            0 => Bias::None,
            _ => Bias::Fixed([
                rs.depth_bias_constant_factor,
                rs.depth_bias_slope_factor,
                rs.depth_bias_clamp,
            ]),
        };
        let mut line_width = Some(rs.line_width);
        let cull_mode = rs.cull_mode.as_raw();
        let front_face = if rs.front_face == vk::FrontFace::CLOCKWISE {
            1
        } else {
            0
        };

        let ms = match discards {
            true => &no_samples,
            false => &items(info.p_multisample_state, 1)?[0],
        };
        if ms.s_type != Ty::PIPELINE_MULTISAMPLE_STATE_CREATE_INFO
            || !ms.flags.is_empty()
            || ms.sample_shading_enable != 0
            || ms.alpha_to_coverage_enable > 1
            || ms.alpha_to_one_enable != 0
        {
            return Err(UNSUPPORTED);
        }
        // Without any image the pipeline says how many samples there are.
        let rp_samples = samples.unwrap_or(ms.rasterization_samples);
        let known = match rp_samples {
            vk::SampleCountFlags::TYPE_1 => ms.alpha_to_coverage_enable == 0,
            vk::SampleCountFlags::TYPE_4 => msaa_support(render),
            _ => false,
        };
        if ms.rasterization_samples != rp_samples || !known {
            return Err(UNSUPPORTED);
        }
        let mask = if ms.p_sample_mask.is_null() {
            u32::MAX
        } else {
            items(ms.p_sample_mask, 1)?[0]
        };
        let coverage = abi::Coverage4 {
            mask: (mask & ((1 << rp_samples.as_raw()) - 1)) as u8,
            alpha_to_coverage: ms.alpha_to_coverage_enable as u8,
        };

        let (depth_test, depth_write, depth_compare, stencil_test, stencil, stencil_back) =
            if let Some(format) = depth_format {
                let ds = match discards {
                    true => &no_depths,
                    false => &items(info.p_depth_stencil_state, 1)?[0],
                };
                if ds.s_type != Ty::PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO
                    || !ds.flags.is_empty()
                    || ds.depth_bounds_test_enable != 0
                {
                    return Err(UNSUPPORTED);
                }
                // Without a stencil in the format every test of it passes.
                let has_stencil = format == vk::Format::D24_UNORM_S8_UINT;
                let mk_st = |f: vk::StencilOpState| abi::StencilDesc {
                    compare: f.compare_op.as_raw() as u32,
                    fail: f.fail_op.as_raw() as u32,
                    depth_fail: f.depth_fail_op.as_raw() as u32,
                    pass: f.pass_op.as_raw() as u32,
                    compare_mask: f.compare_mask as u8,
                    write_mask: f.write_mask as u8,
                    reference: f.reference as u8,
                    reserved: 0,
                };
                (
                    ds.depth_test_enable != 0,
                    ds.depth_write_enable != 0,
                    ds.depth_compare_op.as_raw() as u32,
                    ds.stencil_test_enable != 0 && has_stencil,
                    mk_st(ds.front),
                    mk_st(ds.back),
                )
            } else {
                (
                    false,
                    false,
                    1,
                    false,
                    abi::StencilDesc::default(),
                    abi::StencilDesc::default(),
                )
            };

        let cb = if discards || color_formats.is_empty() {
            &no_blends
        } else {
            &items(info.p_color_blend_state, 1)?[0]
        };
        if cb.s_type != Ty::PIPELINE_COLOR_BLEND_STATE_CREATE_INFO
            || cb.logic_op_enable != 0
            || cb.attachment_count as usize != color_formats.len()
        {
            return Err(UNSUPPORTED);
        }
        let mut blends = Vec::with_capacity(color_formats.len());
        for a in items(cb.p_attachments, cb.attachment_count)? {
            if a.blend_enable != 0
                && [
                    a.src_color_blend_factor,
                    a.dst_color_blend_factor,
                    a.src_alpha_blend_factor,
                    a.dst_alpha_blend_factor,
                ]
                .iter()
                .any(|&factor| {
                    matches!(
                        factor,
                        vk::BlendFactor::SRC1_COLOR
                            | vk::BlendFactor::ONE_MINUS_SRC1_COLOR
                            | vk::BlendFactor::SRC1_ALPHA
                            | vk::BlendFactor::ONE_MINUS_SRC1_ALPHA
                    )
                })
                && (!request.logical.dual_src_blend || cb.attachment_count != 1)
            {
                return Err(UNSUPPORTED);
            }
            blends.push(abi::BlendDesc {
                enable: u8::from(a.blend_enable != 0),
                src_rgb: a.src_color_blend_factor.as_raw() as u8,
                dst_rgb: a.dst_color_blend_factor.as_raw() as u8,
                op_rgb: a.color_blend_op.as_raw() as u8,
                src_a: a.src_alpha_blend_factor.as_raw() as u8,
                dst_a: a.dst_alpha_blend_factor.as_raw() as u8,
                op_a: a.alpha_blend_op.as_raw() as u8,
                mask: a.color_write_mask.as_raw() as u8 & 0xf,
            });
        }

        let (
            mut dyn_vp,
            mut dyn_sc,
            mut dyn_blend_constants,
            mut dyn_stencil_compare,
            mut dyn_stencil_write,
            mut dyn_stencil_reference,
        ) = (false, false, false, false, false, false);
        if !info.p_dynamic_state.is_null() {
            let ds = &items(info.p_dynamic_state, 1)?[0];
            for &s in items(ds.p_dynamic_states, ds.dynamic_state_count)? {
                match s {
                    vk::DynamicState::VIEWPORT => dyn_vp = true,
                    vk::DynamicState::SCISSOR => dyn_sc = true,
                    vk::DynamicState::BLEND_CONSTANTS => dyn_blend_constants = true,
                    vk::DynamicState::STENCIL_COMPARE_MASK => dyn_stencil_compare = true,
                    vk::DynamicState::STENCIL_WRITE_MASK => dyn_stencil_write = true,
                    vk::DynamicState::STENCIL_REFERENCE => dyn_stencil_reference = true,
                    vk::DynamicState::DEPTH_BIAS if rs.depth_bias_enable != 0 => {
                        depth_bias = Bias::Dynamic;
                    }
                    vk::DynamicState::LINE_WIDTH => line_width = None,
                    // There are no depth bounds.
                    vk::DynamicState::DEPTH_BIAS | vk::DynamicState::DEPTH_BOUNDS => {}
                    _ => return Err(UNSUPPORTED),
                }
            }
        }
        let (static_viewport, static_scissor) = if discards {
            (None, None)
        } else {
            let of = &items(info.p_viewport_state, 1)?[0];
            if of.viewport_count != 1 || of.scissor_count != 1 {
                return Err(UNSUPPORTED);
            }
            let viewport = match dyn_vp {
                true => None,
                false => {
                    let v = &items(of.p_viewports, 1)?[0];
                    Some(([v.x, v.y, v.width, v.height], [v.min_depth, v.max_depth]))
                }
            };
            let scissor = match dyn_sc {
                true => None,
                false => Some(scissor(&items(of.p_scissors, 1)?[0])?),
            };
            (viewport, scissor)
        };

        let mut stages = [None, None];
        for st in items(info.p_stages, info.stage_count)? {
            if st.s_type != Ty::PIPELINE_SHADER_STAGE_CREATE_INFO || st.p_name.is_null() {
                return Err(INVALID);
            }
            let idx = match st.stage {
                vk::ShaderStageFlags::VERTEX => 0,
                vk::ShaderStageFlags::FRAGMENT => 1,
                _ => return Err(UNSUPPORTED),
            };
            let module = st.module.get()?;
            if module.device != device || stages[idx].is_some() {
                return Err(INVALID);
            }
            let values =
                pipeline::specializations::collect(&module.words, st.p_specialization_info)?;
            stages[idx] = Some((&module.words[..], CStr::from_ptr(st.p_name), values));
        }
        let [vertex, fragment] = stages;
        let (words, name, values) = vertex.as_ref().ok_or(INVALID)?;
        let first = (*words, *name, &values[..]);
        let second = match &fragment {
            Some((words, name, values)) => (*words, *name, &values[..]),
            None => (&NOTHING[..], c"main", &[][..]),
        };
        let key = cache::VkFastKey::new(&[first, second])?;
        let (program, _) = request
            .logical
            .vk_fast_cache
            .get_or_compile(key, |k| k.compile(Some(tables), None))?;
        let cache::Compiled::Graphics(program) = program else {
            return Err(INVALID);
        };
        let pinfo = &program.info;
        for binding in pinfo
            .samplers
            .get(..pinfo.sampler_count as usize)
            .ok_or(INVALID)?
        {
            let descriptor = layout
                .sets
                .get(binding.img_set as usize)
                .and_then(|s| s.descriptor(binding.img_binding));
            if is_input(binding) {
                if !request.logical.input_attachments
                    || binding.has_sampler != 0
                    || !slot.accepts(binding.smp_binding)
                    || descriptor.is_none_or(|(ty, _, stages)| {
                        ty != vk::DescriptorType::INPUT_ATTACHMENT
                            || stages != vk::ShaderStageFlags::FRAGMENT
                    })
                {
                    return Err(INVALID);
                }
            } else if let Some((ty, ..)) = descriptor {
                let texels = ty == vk::DescriptorType::UNIFORM_TEXEL_BUFFER;
                if ty == vk::DescriptorType::INPUT_ATTACHMENT
                    || texels != (binding.kind == abi::KIND_TEXEL_BUFFER)
                {
                    return Err(INVALID);
                }
            }
        }
        let ubos = &pinfo.ubos[..pinfo.ubo_count as usize];
        let ubos = ubos.iter().map(|u| u.set).filter(|&s| s != abi::PUSH_SET);
        let ubos = ubos.chain(program.buffers.iter().map(|b| b.set));
        let samplers = &pinfo.samplers[..pinfo.sampler_count as usize];
        Ok(pipeline::Pipeline::VkGraphics(Arc::new(VkPipeline {
            device,
            sets: used_sets(ubos, samplers)?,
            program,
            slot,
            layout: layout.clone(),
            discards,
            bindings,
            attrs,
            topology,
            primitive_restart,
            cull_mode,
            front_face,
            depth_test,
            depth_write,
            depth_compare,
            depth_bias,
            line_width,
            stencil_test,
            stencil,
            stencil_back,
            blends,
            blend_constants: cb.blend_constants,
            dyn_blend_constants,
            dyn_stencil_compare,
            dyn_stencil_write,
            dyn_stencil_reference,
            static_viewport,
            static_scissor,
            color_count: color_formats.len(),
            has_depth: depth_format.is_some(),
            samples: rp_samples,
            coverage,
        })))
    }
}

/// Inline-first small list storing up to `N` non-`Copy` values without heap
/// allocation, spilling transparently to `Vec<T>` when capacity exceeds `N`.
pub(crate) enum SmallList<T, const N: usize> {
    Inline([Option<T>; N], usize),
    Heap(Vec<T>),
}

impl<T, const N: usize> SmallList<T, N> {
    fn with_capacity(cap: usize) -> Self {
        if cap <= N {
            Self::Inline(std::array::from_fn(|_| None), 0)
        } else {
            Self::Heap(Vec::with_capacity(cap))
        }
    }
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline(_, n) => *n,
            Self::Heap(v) => v.len(),
        }
    }
    #[inline]
    fn push(&mut self, val: T) {
        match self {
            Self::Inline(arr, n) if *n < N => {
                arr[*n] = Some(val);
                *n += 1;
            }
            Self::Inline(arr, n) => {
                let mut v = Vec::with_capacity(*n + 1);
                for slot in arr.iter_mut().take(*n) {
                    if let Some(x) = slot.take() {
                        v.push(x);
                    }
                }
                v.push(val);
                *self = Self::Heap(v);
            }
            Self::Heap(v) => v.push(val),
        }
    }
    #[inline]
    fn get(&self, i: usize) -> Option<&T> {
        match self {
            Self::Inline(arr, _) => arr.get(i).and_then(Option::as_ref),
            Self::Heap(v) => v.get(i),
        }
    }
    #[inline]
    fn first(&self) -> Option<&T> {
        self.get(0)
    }
    #[inline]
    fn iter(&self) -> SmallListIter<'_, T, N> {
        SmallListIter { list: self, idx: 0 }
    }
    fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> {
        let (few, many) = match self {
            Self::Inline(arr, _) => (arr.as_mut_slice(), &mut [][..]),
            Self::Heap(v) => (&mut [][..], v.as_mut_slice()),
        };
        few.iter_mut().flatten().chain(many)
    }
}

pub(crate) struct SmallListIter<'a, T, const N: usize> {
    list: &'a SmallList<T, N>,
    idx: usize,
}

impl<'a, T, const N: usize> Iterator for SmallListIter<'a, T, N> {
    type Item = &'a T;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let i = self.idx;
        match self.list {
            SmallList::Inline(arr, n) if i < *n => {
                self.idx = i + 1;
                arr[i].as_ref()
            }
            SmallList::Heap(v) if i < v.len() => {
                self.idx = i + 1;
                Some(&v[i])
            }
            _ => None,
        }
    }
}

impl<'a, T, const N: usize> IntoIterator for &'a SmallList<T, N> {
    type Item = &'a T;
    type IntoIter = SmallListIter<'a, T, N>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// A vector on the stack as long as `N` elements are enough.
enum InlineVec<E: Copy, const N: usize> {
    Stack([MaybeUninit<E>; N], usize),
    Heap(Vec<E>),
}
impl<E: Copy, const N: usize> InlineVec<E, N> {
    fn with_cap(cap: usize) -> Self {
        if cap <= N {
            Self::Stack([MaybeUninit::uninit(); N], 0)
        } else {
            Self::Heap(Vec::with_capacity(cap))
        }
    }
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Stack(_, n) => *n,
            Self::Heap(v) => v.len(),
        }
    }
    #[inline]
    fn push(&mut self, val: E) {
        match self {
            Self::Stack(buf, n) => {
                buf[*n].write(val);
                *n += 1;
            }
            Self::Heap(v) => v.push(val),
        }
    }
    #[inline]
    fn as_slice(&self) -> &[E] {
        match self {
            Self::Stack(buf, n) => {
                // SAFETY: `0..*n` elements were initialized via `push`.
                unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<E>(), *n) }
            }
            Self::Heap(v) => v.as_slice(),
        }
    }
}

fn overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

/// What a clear outside of a pass writes.
#[derive(Clone, Copy)]
pub(in crate::device) enum ClearTo {
    /// The format to draw in, and all bits of the color.
    Color(vk::Format, [u32; 4]),
    /// None leaves a part of the texels as it is.
    Depth {
        depth: Option<f32>,
        stencil: Option<u8>,
    },
}

/// A clear of a level of a layer.
pub(crate) struct Clear<I> {
    image: I,
    size: [u32; 2],
    offset: u64,
    stride: u32,
    to: ClearTo,
}
pub(crate) type RecordedClear = Clear<Weak<image::Binding>>;
pub(crate) type ResolvedClear = Clear<Arc<image::Binding>>;

impl RecordedClear {
    pub(in crate::device) fn new(
        image: &Arc<image::Binding>,
        level: image::Level,
        layer: u32,
        to: ClearTo,
    ) -> Self {
        Self {
            image: Arc::downgrade(image),
            size: level.size,
            offset: image.backing.offset + image.offset_of(level, layer),
            stride: level.stride as u32,
            to,
        }
    }

    pub(crate) fn resolve(&self) -> std::result::Result<ResolvedClear, Error> {
        let image = self.image.upgrade().filter(|i| i.live());
        Ok(Clear {
            image: image.ok_or(Error::StaleObject)?,
            size: self.size,
            offset: self.offset,
            stride: self.stride,
            to: self.to,
        })
    }
}

impl ResolvedClear {
    pub(crate) fn access(&self) -> Access {
        let id = Arc::as_ptr(&self.image.backing.memory) as u64;
        let (stage, mode) = match self.to {
            ClearTo::Color(..) => (Stage::ColorOutput, Mode::Write),
            ClearTo::Depth { .. } => (Stage::DepthStencil, Mode::ReadWrite),
        };
        let samples = self.image.samples.as_raw();
        let bytes = u64::from(self.stride) * u64::from(self.size[1]) * u64::from(samples);
        Access {
            allocation: id,
            reservation: id,
            bytes: self.offset..self.offset + bytes,
            image: None,
            stage,
            mode,
            owner: Some(0),
        }
    }

    pub(crate) fn belongs_to(&self, render: &Arc<Render>) -> bool {
        let owner = self.image.backing.memory.render.as_ref();
        owner.is_some_and(|r| Arc::ptr_eq(r, render))
    }

    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        let of = |clear: &Self| clear.access().bytes;
        Arc::ptr_eq(&self.image.backing.memory, &other.image.backing.memory)
            && overlap(&of(self), &of(other))
    }

    /// Hand the pass to `submit`, which has it only for the call.
    fn with_pass<T>(&self, submit: impl FnOnce(&abi::PassDesc) -> T) -> T {
        let bo = self.image.backing.memory.bo;
        let mut colors = None;
        let mut depth = None;
        match self.to {
            ClearTo::Color(format, words) => {
                colors = Some(abi::ColorAttachment {
                    bo,
                    offset: self.offset,
                    width: self.size[0],
                    height: self.size[1],
                    stride: self.stride,
                    format: format.as_raw() as u32,
                    load_op: abi::LOAD_OP_CLEAR,
                    clear_rgba: clear_bytes(words),
                    image_uid: self.image.uid,
                });
            }
            ClearTo::Depth { depth: z, stencil } => {
                let op = |clears: bool| match clears {
                    true => abi::LOAD_OP_CLEAR,
                    false => abi::LOAD_OP_LOAD,
                };
                let format = self.image.format;
                let with_stencil = format == vk::Format::D24_UNORM_S8_UINT;
                depth = Some(abi::DepthAttachment {
                    bo,
                    offset: self.offset,
                    stride: self.stride,
                    load_op: op(z.is_some()),
                    stencil_load_op: match with_stencil {
                        true => op(stencil.is_some()),
                        false => abi::LOAD_OP_DONT_CARE,
                    },
                    clear_depth: z.unwrap_or(1.0),
                    clear_stencil: stencil.unwrap_or(0),
                    format: image::depth_code(format).unwrap_or(abi::DEPTH_D24S8),
                    reserved: [0; 2],
                });
            }
        }
        submit(&abi::PassDesc {
            submit_id: 0,
            width: self.size[0],
            height: self.size[1],
            color_count: u32::from(colors.is_some()),
            draw_count: 0,
            colors: colors.as_ref().map_or(ptr::null(), ptr::from_ref),
            depth: depth.as_ref().map_or(ptr::null(), ptr::from_ref),
            draws: ptr::null(),
        })
    }

    pub(crate) fn execute(&self, session: &Session) -> std::result::Result<(), Error> {
        let words = match self.to {
            ClearTo::Color(_, words) => Some(words),
            ClearTo::Depth { .. } => None,
        };
        // The masks of no draws say that the image has several samples.
        let several = self.image.samples != vk::SampleCountFlags::TYPE_1;
        let none: &[abi::Coverage4] = &[];
        self.with_pass(|pass| {
            session.submit(&abi::Steps {
                pass,
                colors: words.as_ref().map_or(ptr::null(), ptr::from_ref),
                coverage: if several { none.as_ptr() } else { ptr::null() },
                ..Default::default()
            })
        })?;
        self.image.blit_submitted();
        Ok(())
    }
}

/// What a blit takes for a pixel instead of a place in one layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Mix {
    /// A place in a volume, so many slices from its start.
    Slices(f32),
    /// All samples of a texel.
    Samples,
}

pub(crate) struct RecordedBlit {
    pub(crate) mix: Option<Mix>,
    pub(crate) src: Weak<image::Binding>,
    pub(crate) src_mip: u32,
    pub(crate) dst: Weak<image::Binding>,
    pub(crate) dst_mip: u32,
    pub(crate) src_rect: [i32; 4],
    pub(crate) dst_rect: [i32; 4],
    pub(crate) extra_rects: Vec<abi::BlitRect>,
    pub(crate) filter: u32,
}

pub(crate) struct ResolvedBlit {
    pub(crate) mix: Option<Mix>,
    pub(crate) src: Arc<image::Binding>,
    pub(crate) src_mip: u32,
    pub(crate) dst: Arc<image::Binding>,
    pub(crate) dst_mip: u32,
    pub(crate) src_rect: [i32; 4],
    pub(crate) dst_rect: [i32; 4],
    pub(crate) extra_rects: Vec<abi::BlitRect>,
    pub(crate) filter: u32,
}

impl RecordedBlit {
    /// The mean of the samples in a part of an image goes to the same place of another one.
    pub(in crate::device) fn resolve_samples(
        src: &Arc<image::Binding>,
        dst: &Arc<image::Binding>,
        [x, y, w, h]: [u32; 4],
    ) -> Self {
        let rect = [x, y, x + w, y + h].map(|n| n as i32);
        Self {
            mix: Some(Mix::Samples),
            src: Arc::downgrade(src),
            src_mip: 0,
            dst: Arc::downgrade(dst),
            dst_mip: 0,
            src_rect: rect,
            dst_rect: rect,
            extra_rects: Vec::new(),
            filter: 0,
        }
    }

    pub(crate) fn resolve(&self) -> std::result::Result<ResolvedBlit, Error> {
        let src = self
            .src
            .upgrade()
            .filter(|i| i.live())
            .ok_or(Error::StaleObject)?;
        let dst = self
            .dst
            .upgrade()
            .filter(|i| i.live())
            .ok_or(Error::StaleObject)?;
        Ok(ResolvedBlit {
            mix: self.mix,
            src,
            src_mip: self.src_mip,
            dst,
            dst_mip: self.dst_mip,
            src_rect: self.src_rect,
            dst_rect: self.dst_rect,
            extra_rects: self.extra_rects.clone(),
            filter: self.filter,
        })
    }
}

impl ResolvedBlit {
    pub(crate) fn try_merge(&mut self, next: &ResolvedBlit) -> bool {
        if !Arc::ptr_eq(&self.src, &next.src)
            || self.src_mip != next.src_mip
            || !Arc::ptr_eq(&self.dst, &next.dst)
            || self.dst_mip != next.dst_mip
            || self.filter != next.filter
            || self.mix.is_some()
            || next.mix.is_some()
            || (Arc::ptr_eq(&self.src, &self.dst) && self.src_mip == self.dst_mip)
            || self.extra_rects.len() + 1 + next.extra_rects.len() > 256
        {
            return false;
        }
        self.extra_rects.push(abi::BlitRect {
            src_rect: next.src_rect,
            dst_rect: next.dst_rect,
        });
        self.extra_rects.extend_from_slice(&next.extra_rects);
        true
    }

    pub(crate) fn belongs_to(&self, render: &Arc<Render>) -> bool {
        self.src
            .backing
            .memory
            .render
            .as_ref()
            .is_some_and(|r| Arc::ptr_eq(r, render))
            && self
                .dst
                .backing
                .memory
                .render
                .as_ref()
                .is_some_and(|r| Arc::ptr_eq(r, render))
    }

    pub(crate) fn execute(&self, session: &Session) -> std::result::Result<(), Error> {
        let sl = self
            .src
            .level(self.src_mip)
            .map_err(|_| Error::InvalidRange)?;
        let dl = self
            .dst
            .level(self.dst_mip)
            .map_err(|_| Error::InvalidRange)?;
        if let Some(mix) = self.mix {
            session.mix(&self.mixed(mix, sl, dl))?;
            self.dst.blit_submitted();
            return Ok(());
        }
        let desc = abi::BlitDesc {
            src_bo: self.src.backing.memory.bo,
            src_offset: self.src.backing.offset + sl.offset,
            src_width: sl.size[0],
            src_height: sl.size[1],
            src_stride: sl.stride as u32,
            src_format: self.src.format.as_raw() as u32,
            dst_bo: self.dst.backing.memory.bo,
            dst_offset: self.dst.backing.offset + dl.offset,
            dst_width: dl.size[0],
            dst_height: dl.size[1],
            dst_stride: dl.stride as u32,
            dst_format: self.dst.format.as_raw() as u32,
            src_rect: self.src_rect,
            dst_rect: self.dst_rect,
            filter: self.filter,
            extra_count: self.extra_rects.len() as u32,
            extra_rects: if self.extra_rects.is_empty() {
                std::ptr::null()
            } else {
                self.extra_rects.as_ptr()
            },
        };
        session.blit(&desc)?;
        self.dst.blit_submitted();
        Ok(())
    }

    fn mixed(&self, mix: Mix, from: image::Level, to: image::Level) -> abi::Mix {
        let (src, dst) = (self.src_rect, self.dst_rect);
        let scale = [0, 1].map(|i| (src[i + 2] - src[i]) as f32 / (dst[i + 2] - dst[i]) as f32);
        let start = [0, 1].map(|i| src[i] as f32 - dst[i] as f32 * scale[i]);
        let samples = self.src.samples.as_raw();
        let (how, slice, view_type, count) = match mix {
            Mix::Slices(at) => (abi::MIX_SLICES, at, abi::VIEW_TYPE_3D, from.depth),
            // The samples follow each other, as layers do.
            Mix::Samples => (abi::MIX_SAMPLES, 0., abi::VIEW_TYPE_2D_ARRAY, samples),
        };
        let offset = self.src.backing.offset + from.offset;
        let mut source = abi::BoundTexture {
            bo: self.src.backing.memory.bo,
            base_offset: offset,
            image_uid: self.src.uid,
            image_gen: self.src.writes(),
            width: from.size[0],
            height: from.size[1],
            mip_count: 1,
            layer_count: count,
            format: self.src.format.as_raw() as u32,
            view_type,
            is_render_target: u32::from(self.src.sample_in_place()),
            has_sampler: 1,
            layer_stride: match mix {
                Mix::Slices(_) => from.bytes,
                Mix::Samples => from.bytes / u64::from(samples),
            },
            sampler: sampling::Settings::blit(vk::Filter::LINEAR).describe(true),
            ..Default::default()
        };
        source.mip_offsets[0] = offset;
        source.mip_pitches[0] = from.stride as u32;
        abi::Mix {
            source,
            target: abi::ColorAttachment {
                bo: self.dst.backing.memory.bo,
                offset: self.dst.backing.offset + to.offset,
                width: to.size[0],
                height: to.size[1],
                stride: to.stride as u32,
                format: self.dst.format.as_raw() as u32,
                load_op: abi::LOAD_OP_LOAD,
                clear_rgba: [0; 4],
                image_uid: self.dst.uid,
            },
            rect: [
                dst[0].min(dst[2]),
                dst[1].min(dst[3]),
                dst[0].max(dst[2]),
                dst[1].max(dst[3]),
            ],
            scale,
            start: [start[0], start[1], slice],
            how,
        }
    }
}

pub(crate) struct RecordedCopy {
    pub(in crate::device) upload: bool,
    pub(in crate::device) bpp: u32,
    pub(in crate::device) buffer: Weak<memory::Backing>,
    pub(in crate::device) buffer_offset: u64,
    pub(in crate::device) buffer_row_pitch: u32,
    pub(in crate::device) image: Weak<image::Binding>,
    pub(in crate::device) image_offset: u64,
    pub(in crate::device) image_row_pitch: u32,
    pub(in crate::device) image_size: [u32; 2],
    pub(in crate::device) x: u32,
    pub(in crate::device) y: u32,
    pub(in crate::device) width: u32,
    pub(in crate::device) height: u32,
    pub(in crate::device) format: u32,
}

pub(crate) struct ResolvedCopy {
    upload: bool,
    bpp: u32,
    buffer: Arc<memory::Allocation>,
    buffer_offset: u64,
    buffer_row_pitch: u32,
    image: Arc<image::Binding>,
    image_offset: u64,
    image_row_pitch: u32,
    image_size: [u32; 2],
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    format: u32,
}

impl RecordedCopy {
    pub(crate) fn resolve(&self) -> std::result::Result<ResolvedCopy, Error> {
        let buf = self
            .buffer
            .upgrade()
            .filter(|b| b.memory.live())
            .ok_or(Error::StaleObject)?;
        let image = self
            .image
            .upgrade()
            .filter(|i| i.live())
            .ok_or(Error::StaleObject)?;
        Ok(ResolvedCopy {
            upload: self.upload,
            bpp: self.bpp,
            buffer: buf.memory.clone(),
            buffer_offset: self.buffer_offset,
            buffer_row_pitch: self.buffer_row_pitch,
            image,
            image_offset: self.image_offset,
            image_row_pitch: self.image_row_pitch,
            image_size: self.image_size,
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
            format: self.format,
        })
    }
}

impl ResolvedCopy {
    pub(crate) fn belongs_to(&self, render: &Arc<Render>) -> bool {
        self.buffer
            .render
            .as_ref()
            .is_some_and(|r| Arc::ptr_eq(r, render))
            && self
                .image
                .backing
                .memory
                .render
                .as_ref()
                .is_some_and(|r| Arc::ptr_eq(r, render))
    }

    pub(in crate::device) fn descriptor(&self) -> abi::ImageBufferCopy {
        abi::ImageBufferCopy {
            upload: u32::from(self.upload),
            bpp: self.bpp,
            buffer_bo: self.buffer.bo,
            buffer_offset: self.buffer_offset,
            buffer_row_pitch: self.buffer_row_pitch,
            image_row_pitch: self.image_row_pitch,
            image_bo: self.image.backing.memory.bo,
            image_offset: self.image_offset,
            image_width: self.image_size[0],
            image_height: self.image_size[1],
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
            format: self.format,
            reserved: 0,
        }
    }

    pub(crate) fn execute(&self, session: &Session) -> std::result::Result<(), Error> {
        session.copy_image_buffer(&self.descriptor())?;
        if self.upload {
            self.image.written();
        }
        Ok(())
    }
}
