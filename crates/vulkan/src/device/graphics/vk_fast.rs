//! General Vulkan graphics bridge over `g31_abi::GraphicsVk`.
//! Compiled programs, render-pass batching, texture caching, and async `fs_waits`
//! chaining all execute inside `g31-core` / `g31-linux`.
use super::*;
use crate::device::query::samples::{Active, Begun, Samples, Step, Uses};
use g31_abi::{GraphicsVk, GraphicsVkCount, GraphicsVkMark, Handle as Token, vk as abi};
use g31_execution::Waker;
use std::{borrow::Cow, mem::MaybeUninit, sync::Weak};
use vk::StructureType as Ty;

mod arguments;
pub(super) use arguments::{Arguments, Numbers, Place};

pub(crate) struct Session {
    render: Arc<Render>,
    ops: &'static GraphicsVk,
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
        // SAFETY: `render.device` is live and `ops` matches the negotiated table.
        let raw = unsafe { (ops.create_vk_session)(render.device) };
        if raw.is_null() {
            return None;
        }
        Some(Arc::new(Self { render, ops, raw }))
    }

    pub(crate) fn wait(&self) -> std::result::Result<(), Error> {
        let rc = unsafe { (self.ops.wait_vk_session)(self.raw) };
        if rc == 0 {
            Ok(())
        } else {
            Err(Error::DeviceLost)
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

    /// The colors that the attachments of the next pass start with.
    fn clear_to(&self, colors: &[[u32; 4]]) {
        // SAFETY: the core keeps its immutable table for process life, and
        // only borrows the colors.
        unsafe {
            if let Some(ops) = self.render.api.graphics_vk_clear_words() {
                (ops.set_vk_clear_words)(self.raw, colors.as_ptr(), colors.len() as u32);
            }
        }
    }

    /// `counters` has one entry for each draw if some of them count samples.
    fn submit_pass(
        &self,
        desc: &abi::PassDesc,
        coverage: Option<&[abi::Coverage4]>,
        resolve: Option<&image::Binding>,
        depth_clears: &[abi::DepthClear],
        counters: &[Token],
    ) -> std::result::Result<bool, Error> {
        let draws = desc.draw_count as usize;
        let rc = if !counters.is_empty() {
            if counters.len() != draws
                || coverage.is_some_and(|samples| samples.len() != draws)
                || resolve.is_some()
            {
                return Err(Error::InvalidRange);
            }
            // SAFETY: the callback only borrows the descriptors and arrays,
            // whose lengths are the ones that it expects.
            unsafe {
                let ops = self.render.api.graphics_vk_count();
                (ops.ok_or(Error::DeviceLost)?.submit_vk_counted_pass)(
                    self.raw,
                    desc,
                    coverage.map_or(ptr::null(), <[_]>::as_ptr),
                    depth_clears.as_ptr(),
                    depth_clears.len() as u32,
                    counters.as_ptr(),
                )
            }
        } else if !depth_clears.is_empty() {
            if coverage.is_some() || resolve.is_some() || depth_clears.len() > abi::MAX_DEPTH_CLEARS
            {
                return Err(Error::InvalidRange);
            }
            // SAFETY: the gated callback borrows this immutable command list
            // and all descriptor arrays only for the duration of this call.
            unsafe {
                let ops = self
                    .render
                    .api
                    .graphics_vk_depth_clear()
                    .ok_or(Error::DeviceLost)?;
                (ops.submit_vk_depth_clears)(
                    self.raw,
                    desc,
                    depth_clears.as_ptr(),
                    depth_clears.len() as u32,
                )
            }
        } else if let Some(samples) = coverage {
            if samples.len() != desc.draw_count as usize {
                return Err(Error::InvalidRange);
            }
            // SAFETY: the feature-gated tail borrows the same pass descriptor
            // and one captured sample mask per draw, including an empty pass.
            unsafe {
                if let Some(dst) = resolve
                    && let Some(ops) = self.render.api.graphics_vk_tile_resolve()
                {
                    let output = abi::ColorAttachment {
                        bo: dst.backing.memory.bo,
                        offset: dst.backing.offset,
                        width: dst.size[0],
                        height: dst.size[1],
                        stride: dst.stride as u32,
                        format: dst.format.as_raw() as u32,
                        load_op: abi::LOAD_OP_DONT_CARE,
                        clear_rgba: [0; 4],
                        image_uid: dst.uid,
                    };
                    return match (ops.submit_vk_tile_resolve4)(
                        self.raw,
                        desc,
                        samples.as_ptr(),
                        &output,
                    ) {
                        0 => Ok(true),
                        g31_abi::VK_RESOLVE_LAYERED => Ok(false),
                        _ => Err(Error::DeviceLost),
                    };
                }
                let ops = self
                    .render
                    .api
                    .graphics_vk_msaa()
                    .ok_or(Error::DeviceLost)?;
                (ops.submit_vk_pass_msaa4)(self.raw, desc, samples.as_ptr())
            }
        } else {
            unsafe { (self.ops.submit_vk_pass)(self.raw, desc) }
        };
        if rc == 0 {
            Ok(false)
        } else {
            Err(Error::DeviceLost)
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

/// What a pipeline adds to the depth of its triangles: the constant and the
/// slope factor.
#[derive(Clone, Copy)]
enum Bias {
    None,
    Fixed([f32; 2]),
    Dynamic,
}

pub(in crate::device) struct VkPipeline {
    pub(in crate::device) device: vk::Device,
    program: Arc<Program>,
    slot: rendering::Slot,
    layout: Arc<pipeline::PipelineLayout>,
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
    let ops = vk_table(render).ok_or(UNSUPPORTED)?;
    let device = request.device;
    if info.s_type != Ty::GRAPHICS_PIPELINE_CREATE_INFO || info.stage_count != 2 {
        return Err(UNSUPPORTED);
    }
    if info.render_pass == vk::RenderPass::null() || request.rendering.is_some() {
        return Err(UNSUPPORTED);
    }
    let (color_formats, depth_format, rp_samples, slot) =
        unsafe { rendering::pass_vk_info(device, info.render_pass, info.subpass)? };
    if color_formats.is_empty() && (depth_format.is_none() || info.p_depth_stencil_state.is_null())
    {
        return Err(INVALID);
    }
    if rp_samples != vk::SampleCountFlags::TYPE_1
        && !(rp_samples == vk::SampleCountFlags::TYPE_4
            && color_formats.len() == 1
            && msaa_support(render))
    {
        return Err(UNSUPPORTED);
    }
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
                Ok(())
            } else {
                Err(UNSUPPORTED)
            }
        })?;
        if vi.vertex_binding_description_count as usize > abi::MAX_VERTEX_BINDINGS
            || vi.vertex_attribute_description_count as usize > abi::MAX_VERTEX_ATTRS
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
            || rs.rasterizer_discard_enable != 0
            || rs.depth_clamp_enable != 0
        {
            return Err(UNSUPPORTED);
        }
        let mut depth_bias = match rs.depth_bias_enable {
            0 => Bias::None,
            _ => Bias::Fixed([rs.depth_bias_constant_factor, rs.depth_bias_slope_factor]),
        };
        let cull_mode = rs.cull_mode.as_raw();
        let front_face = if rs.front_face == vk::FrontFace::CLOCKWISE {
            1
        } else {
            0
        };

        let ms = &items(info.p_multisample_state, 1)?[0];
        if ms.s_type != Ty::PIPELINE_MULTISAMPLE_STATE_CREATE_INFO
            || !ms.flags.is_empty()
            || !ms.p_next.is_null()
            || ms.rasterization_samples != rp_samples
            || ms.sample_shading_enable != 0
            || ms.alpha_to_coverage_enable > 1
            || (rp_samples == vk::SampleCountFlags::TYPE_1 && ms.alpha_to_coverage_enable != 0)
            || ms.alpha_to_one_enable != 0
            || (depth_format.is_some() && info.p_depth_stencil_state.is_null())
        {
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
            if depth_format.is_some() && !info.p_depth_stencil_state.is_null() {
                let ds = &items(info.p_depth_stencil_state, 1)?[0];
                if ds.s_type != Ty::PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO
                    || !ds.flags.is_empty()
                    || !ds.p_next.is_null()
                    || ds.depth_bounds_test_enable != 0
                    || (depth_format == Some(vk::Format::D16_UNORM) && ds.stencil_test_enable != 0)
                {
                    return Err(UNSUPPORTED);
                }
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
                    ds.stencil_test_enable != 0,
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

        let empty_blend = vk::PipelineColorBlendStateCreateInfo::default();
        let cb = if color_formats.is_empty() && info.p_color_blend_state.is_null() {
            &empty_blend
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
                    // Lines are one pixel wide, and there are no depth bounds.
                    vk::DynamicState::DEPTH_BIAS
                    | vk::DynamicState::LINE_WIDTH
                    | vk::DynamicState::DEPTH_BOUNDS => {}
                    _ => return Err(UNSUPPORTED),
                }
            }
        }
        let vs_state = &items(info.p_viewport_state, 1)?[0];
        if vs_state.viewport_count != 1 || vs_state.scissor_count != 1 {
            return Err(UNSUPPORTED);
        }
        let static_viewport = if dyn_vp {
            None
        } else {
            let v = &items(vs_state.p_viewports, 1)?[0];
            Some(([v.x, v.y, v.width, v.height], [v.min_depth, v.max_depth]))
        };
        let static_scissor = if dyn_sc {
            None
        } else {
            Some(scissor(&items(vs_state.p_scissors, 1)?[0])?)
        };

        let mut stages = [None, None];
        for st in items(info.p_stages, 2)? {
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
            stages[idx] = Some((&module.words, st.p_name, values));
        }
        let [Some((vw, vn, vertex)), Some((fw, fn_, fragment))] = stages else {
            return Err(INVALID);
        };
        // The key holds the modules with the values of the application, so
        // other values make another program.
        let mut key = cache::VkFastKey::new(vw, CStr::from_ptr(vn), fw, CStr::from_ptr(fn_))?;
        pipeline::specializations::apply(&mut key.vs_words, &vertex)?;
        pipeline::specializations::apply(&mut key.fs_words, &fragment)?;
        let (program, _) = request.logical.vk_fast_cache.get_or_compile(key, |k| {
            let raw = (ops.compile_vk)(
                k.vs_words.as_ptr(),
                k.vs_words.len(),
                k.vs_entry.as_ptr(),
                k.fs_words.as_ptr(),
                k.fs_words.len(),
                k.fs_entry.as_ptr(),
            );
            if raw.is_null() {
                return Err(UNSUPPORTED);
            }
            let mut pinfo = abi::ProgramInfo::default();
            if !(ops.program_vk_info)(raw, &mut pinfo) {
                (ops.destroy_vk_program)(raw);
                return Err(UNSUPPORTED);
            }
            Ok(Arc::new(Program {
                ops,
                raw,
                info: pinfo,
            }))
        })?;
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
            if binding.kind == abi::KIND_INPUT_ATTACHMENT {
                if !request.logical.input_attachments
                    || binding.has_sampler != 0
                    || !slot.accepts(binding.smp_binding)
                    || descriptor
                        != Some((
                            vk::DescriptorType::INPUT_ATTACHMENT,
                            1,
                            vk::ShaderStageFlags::FRAGMENT,
                        ))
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
        Ok(pipeline::Pipeline::VkGraphics(Arc::new(VkPipeline {
            device,
            program,
            slot,
            layout: layout.clone(),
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

pub(in crate::device) struct ColorTarget {
    pub target: rendering::Target,
    pub tile_resolve: Option<u64>,
    pub load_op: u32,
    pub clear: [u32; 4],
}

pub(in crate::device) struct DepthTarget {
    pub target: rendering::Target,
    pub load_op: u32,
    pub stencil_load_op: u32,
    pub clear_depth: f32,
    pub clear_stencil: u8,
}

#[derive(Clone)]
struct RecordedVb {
    binding: Weak<memory::Backing>,
    offset: u64,
    end: u64,
}

#[derive(Clone)]
pub(super) struct RecordedDraw {
    pipeline: Weak<VkPipeline>,
    push: Option<Arc<[u8]>>,
    sets: [Option<binding::Bound>; pipeline::MAX_SETS],
    vbs: [Option<RecordedVb>; abi::MAX_VERTEX_BINDINGS],
    index: Option<(Weak<memory::Backing>, u64, u64, u32)>,
    viewport: ([f32; 4], [f32; 2]),
    scissor: [i32; 4],
    depth_bias: Option<[f32; 2]>,
    blend_constants: [f32; 4],
    stencil: abi::StencilDesc,
    stencil_back: abi::StencilDesc,
    arguments: Arguments<Weak<memory::Backing>>,
    query: Option<Arc<Begun>>,
}

pub(super) enum RecordedItem {
    Draw(Box<RecordedDraw>),
    Clear(InlineClear),
}

/// What a draw takes from the state of its command buffer.
struct Captured<'a> {
    pipeline: &'a Arc<VkPipeline>,
    push: Option<Arc<[u8]>>,
    sets: [Option<&'a binding::Bound>; pipeline::MAX_SETS],
    vbs: [Option<&'a Input>; abi::MAX_VERTEX_BINDINGS],
    index: Option<&'a (Input, u32)>,
    viewport: ([f32; 4], [f32; 2]),
    scissor: [i32; 4],
    depth_bias: Option<[f32; 2]>,
    blend_constants: [f32; 4],
    stencil: abi::StencilDesc,
    stencil_back: abi::StencilDesc,
    query: Option<&'a Arc<Begun>>,
}

impl Captured<'_> {
    /// Whether `draw` has been recorded with the same state.
    fn is_that_of(&self, draw: &RecordedDraw) -> bool {
        let push = |a: &Arc<[u8]>, b: &Arc<[u8]>| Arc::ptr_eq(a, b);
        let buffer = |a: &Input, b: &RecordedVb| {
            a.binding.ptr_eq(&b.binding) && (a.offset, a.end) == (b.offset, b.end)
        };
        let index = |(input, width): &(Input, u32), b: &(Weak<memory::Backing>, u64, u64, u32)| {
            input.binding.ptr_eq(&b.0) && (input.offset, input.end, *width) == (b.1, b.2, b.3)
        };
        std::ptr::eq(Arc::as_ptr(self.pipeline), draw.pipeline.as_ptr())
            && both(&self.push, &draw.push, push)
            && self.viewport == draw.viewport
            && self.scissor == draw.scissor
            && self.depth_bias == draw.depth_bias
            && self.blend_constants == draw.blend_constants
            && self.stencil == draw.stencil
            && self.stencil_back == draw.stencil_back
            && both(&self.query, &draw.query, |a, b| Arc::ptr_eq(a, b))
            && both(&self.index, &draw.index, |a, b| index(a, b))
            && (self.vbs.iter().zip(&draw.vbs)).all(|(a, b)| both(a, b, |a, b| buffer(a, b)))
            && (self.sets.iter().zip(&draw.sets)).all(|(a, b)| both(a, b, |a, b| a.same(b)))
    }

    fn draw(self, arguments: Arguments<Weak<memory::Backing>>) -> RecordedDraw {
        RecordedDraw {
            pipeline: Arc::downgrade(self.pipeline),
            push: self.push,
            sets: self.sets.map(Option::<&_>::cloned),
            vbs: self.vbs.map(|input| {
                input.map(|input| RecordedVb {
                    binding: input.binding.clone(),
                    offset: input.offset,
                    end: input.end,
                })
            }),
            index: self
                .index
                .map(|(input, width)| (input.binding.clone(), input.offset, input.end, *width)),
            viewport: self.viewport,
            scissor: self.scissor,
            depth_bias: self.depth_bias,
            blend_constants: self.blend_constants,
            stencil: self.stencil,
            stencil_back: self.stencil_back,
            arguments,
            query: self.query.cloned(),
        }
    }
}

/// Whether there is neither, or `same` says that they are.
fn both<A, B>(a: &Option<A>, b: &Option<B>, same: impl FnOnce(&A, &B) -> bool) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => same(a, b),
        _ => false,
    }
}

type Inputs = Vec<Option<(rendering::Target, vk::ImageLayout)>>;

/// What commands know of the pass that they are in, and what they leave there.
/// A secondary command buffer has this before there is any pass.
pub(in crate::device) struct Inside {
    pub(in crate::device) slot: rendering::Slot,
    samples: vk::SampleCountFlags,
    colors: usize,
    depth: Option<vk::Format>,
    depth_clears: Vec<abi::DepthClear>,
    draws: Vec<RecordedItem>,
    queries: Vec<Arc<Begun>>,
    pub(in crate::device) used: bool,
}

impl Inside {
    pub(in crate::device) fn new(
        slot: rendering::Slot,
        samples: vk::SampleCountFlags,
        colors: usize,
        depth: Option<vk::Format>,
    ) -> Self {
        Self {
            slot,
            samples,
            colors,
            depth,
            depth_clears: Vec::new(),
            draws: Vec::new(),
            queries: Vec::new(),
            used: false,
        }
    }

    /// Whether the pass of `other` has the same targets.
    fn like(&self, other: &Self) -> bool {
        self.slot == other.slot
            && (self.samples, self.colors, self.depth) == (other.samples, other.colors, other.depth)
    }

    /// Add what a secondary command buffer has recorded for such a pass. Only
    /// now is it known which part of the targets the pass draws to.
    pub(in crate::device) fn execute(&mut self, other: &Self, area: [u32; 4]) -> Result {
        if !self.like(other) {
            return Err(INVALID);
        }
        if other.draws.len() + self.draws.len() > queue::MAX_OPS
            || other.depth_clears.len() + self.depth_clears.len() > abi::MAX_DEPTH_CLEARS
        {
            return Err(OOM);
        }
        let within = |rect: [u32; 4]| {
            let inner = draw::intersection(rect, area) == rect;
            inner.then_some(()).ok_or(INVALID)
        };
        let mut clears = other.depth_clears.iter().peekable();
        for place in 0..=other.draws.len() {
            while let Some(clear) = clears.next_if(|c| c.before_draw as usize == place) {
                within(clear.rect)?;
                self.depth_clears.push(abi::DepthClear {
                    before_draw: self.draws.len() as u32,
                    ..*clear
                });
            }
            match other.draws.get(place) {
                Some(RecordedItem::Clear(clear)) => {
                    within(clear.rect)?;
                    self.draws.push(RecordedItem::Clear(*clear));
                }
                Some(RecordedItem::Draw(draw)) => {
                    let part = draw::intersection(draw.scissor.map(|v| v as u32), area);
                    if part[2] == 0 || part[3] == 0 {
                        continue;
                    }
                    let mut draw = draw.clone();
                    draw.scissor = part.map(|v| v as i32);
                    self.draws.push(RecordedItem::Draw(draw));
                }
                None => {}
            }
        }
        self.queries.extend(other.queries.iter().cloned());
        self.used |= other.used;
        Ok(())
    }

    /// The result of the query is there once this pass is done.
    pub(in crate::device) fn end_query(&mut self, query: Arc<Begun>) {
        self.used = true;
        self.queries.push(query);
    }

    /// Clear parts of a target that has 16 bits of depth and nothing else.
    pub(in crate::device) fn clear_depth(&mut self, rects: &[[u32; 4]], depth: f32) -> Result {
        if self.depth != Some(vk::Format::D16_UNORM) || self.samples != vk::SampleCountFlags::TYPE_1
        {
            return Err(UNSUPPORTED);
        }
        if rects.is_empty()
            || !(0.0..=1.0).contains(&depth)
            || rects.len() > abi::MAX_DEPTH_CLEARS - self.depth_clears.len()
        {
            return Err(INVALID);
        }
        let before_draw = u32::try_from(self.draws.len()).map_err(|_| INVALID)?;
        self.depth_clears
            .try_reserve(rects.len())
            .map_err(|_| OOM)?;
        self.depth_clears
            .extend(rects.iter().map(|&rect| abi::DepthClear {
                before_draw,
                rect,
                depth,
            }));
        self.used = true;
        Ok(())
    }

    pub(in crate::device) fn color_count(&self) -> usize {
        self.colors
    }

    pub(in crate::device) fn depth_format(&self) -> Option<vk::Format> {
        self.depth
    }

    pub(in crate::device) fn clear_inline(&mut self, clear: InlineClear) -> Result {
        if let Some((idx, _)) = clear.color
            && idx as usize >= self.colors
        {
            return Err(UNSUPPORTED);
        }
        if clear.depth.is_some() || clear.stencil.is_some() {
            let fmt = self.depth.ok_or(UNSUPPORTED)?;
            if clear.stencil.is_some() && fmt != vk::Format::D24_UNORM_S8_UINT {
                return Err(UNSUPPORTED);
            }
        }
        if let Some(z) = clear.depth
            && !(0.0..=1.0).contains(&z)
        {
            return Err(INVALID);
        }
        if self.draws.len() >= queue::MAX_OPS {
            return Err(OOM);
        }
        self.used = true;
        self.draws.push(RecordedItem::Clear(clear));
        Ok(())
    }

    /// What is in the pass if that is only clears of the first color, for a
    /// draw that cannot be in this list.
    pub(in crate::device) fn color_clears(
        &self,
        samples: u32,
    ) -> Option<Vec<g31_abi::AttachmentClear>> {
        let clear = |item: &RecordedItem| match item {
            RecordedItem::Clear(InlineClear {
                rect,
                color: Some((0, color)),
                depth: None,
                stencil: None,
            }) => Some(g31_abi::AttachmentClear {
                rect: *rect,
                color: clear_bytes(*color),
                samples,
            }),
            _ => None,
        };
        let nothing_else = self.depth_clears.is_empty() && self.queries.is_empty();
        nothing_else
            .then(|| self.draws.iter().map(clear).collect())
            .flatten()
    }

    /// Draws without a change of the state between them become one item.
    fn push_draw(&mut self, state: Captured<'_>, arguments: Arguments<Weak<memory::Backing>>) {
        self.used = true;
        let place = self.draws.len() as u32;
        let cleared = self.depth_clears.last().map(|c| c.before_draw) == Some(place);
        if let Arguments::Direct(numbers) = arguments
            && !cleared
            && let Some(RecordedItem::Draw(last)) = self.draws.last_mut()
            && state.is_that_of(last)
            && last.arguments.push(numbers)
        {
            return;
        }
        let draw = Box::new(state.draw(arguments));
        self.draws.push(RecordedItem::Draw(draw));
    }
}

pub(in crate::device) struct ScopeData {
    pub(in crate::device) inside: Inside,
    inputs: Inputs,
    size: [u32; 2],
    colors: Vec<ColorTarget>,
    depth: Option<DepthTarget>,
    pub required: bool,
}

impl ScopeData {
    pub(in crate::device) fn new(
        inside: Inside,
        size: [u32; 2],
        colors: Vec<ColorTarget>,
        depth: Option<DepthTarget>,
        required: bool,
        inputs: Inputs,
    ) -> Self {
        Self {
            inside,
            inputs,
            size,
            colors,
            depth,
            required,
        }
    }

    /// A native load op covers the whole framebuffer. A partial pass must
    /// keep untouched pixels, even when the application discards the area, and
    /// clears it with the first commands.
    pub(in crate::device) fn partial_load(&mut self, area: [u32; 4]) -> Result {
        let taken = |op: &mut u32| std::mem::replace(op, abi::LOAD_OP_LOAD) == abi::LOAD_OP_CLEAR;
        let colors: Vec<_> = self
            .colors
            .iter_mut()
            .zip(0..)
            .map(|(c, slot)| taken(&mut c.load_op).then_some((slot, c.clear)))
            .collect();
        let mut depth = None;
        let mut stencil = None;
        if let Some(d) = &mut self.depth {
            depth = taken(&mut d.load_op).then_some(d.clear_depth);
            stencil = taken(&mut d.stencil_load_op).then_some(d.clear_stencil);
        }
        if depth.is_some() && self.inside.depth_format() == Some(vk::Format::D16_UNORM) {
            self.inside
                .clear_depth(&[area], depth.unwrap_or_default())?;
            depth = None;
        }
        for color in colors.into_iter().flatten() {
            self.inside.clear_inline(InlineClear {
                rect: area,
                color: Some(color),
                depth: depth.take(),
                stencil: stencil.take(),
            })?;
        }
        if depth.is_some() || stencil.is_some() {
            self.inside.clear_inline(InlineClear {
                rect: area,
                color: None,
                depth,
                stencil,
            })?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(in crate::device) fn color_load(&self) -> u32 {
        self.colors[0].load_op
    }

    #[cfg(test)]
    pub(in crate::device) fn inline_clears(&self) -> Vec<InlineClear> {
        let clear = |item: &RecordedItem| match item {
            RecordedItem::Clear(clear) => Some(*clear),
            RecordedItem::Draw(_) => None,
        };
        self.inside.draws.iter().filter_map(clear).collect()
    }

    pub(in crate::device) fn should_emit(&self) -> bool {
        self.inside.used || self.required
    }

    pub(in crate::device) fn finish(self) -> RecordedPass {
        let inside = self.inside;
        RecordedPass {
            slot: inside.slot,
            inputs: self.inputs,
            size: self.size,
            samples: inside.samples,
            colors: self.colors,
            depth: self.depth,
            depth_clears: inside.depth_clears,
            draws: inside.draws,
            queries: inside.queries,
        }
    }
}

pub(super) fn record_draw(
    p: &Arc<VkPipeline>,
    state: &mut State,
    place: rendering::Place<'_>,
    arguments: Arguments<Weak<memory::Backing>>,
    indexed: bool,
) -> Result {
    let (inside, area) = place.open()?;
    if inside.slot != p.slot
        || inside.samples != p.samples
        || inside.colors != p.color_count
        || inside.depth.is_some() != p.has_depth
    {
        return Err(INVALID);
    }
    let viewport = p.static_viewport.or(state.vk_viewport).ok_or(INVALID)?;
    // Keep the application viewport and therefore the interpolation domain.
    // Only the effective scissor limits rasterization to the active region.
    let rect = draw::intersection(p.static_scissor.or(state.scissor).ok_or(INVALID)?, area);
    if rect[2] == 0 || rect[3] == 0 {
        return Ok(());
    }
    let scissor = rect.map(|v| v as i32);
    let pinfo = &p.program.info;
    let ubos = &pinfo.ubos[..pinfo.ubo_count as usize];
    let pushes = ubos.iter().any(|u| u.set == abi::PUSH_SET);
    let push = pushes.then(|| state.push.share(&p.layout));
    let state = &*state;
    let index = if indexed {
        Some(state.index.as_ref().ok_or(INVALID)?)
    } else {
        None
    };
    let mut vbs = [None; abi::MAX_VERTEX_BINDINGS];
    for bi in &p.bindings {
        let slot = bi.binding as usize;
        if slot < abi::MAX_VERTEX_BINDINGS {
            vbs[slot] = state.inputs[slot].as_ref();
        }
    }
    if p.coverage.mask == 0 {
        // The attachment load and resolve still run for an empty pass.
        return Ok(());
    }
    let mut set_mask = 0u32;
    for u in ubos {
        if (u.set as usize) < state.sets.len() {
            set_mask |= 1u32 << u.set;
        }
    }
    for s in &pinfo.samplers[..pinfo.sampler_count as usize] {
        if (s.img_set as usize) < state.sets.len() {
            set_mask |= 1u32 << s.img_set;
        }
        if s.has_sampler != 0 && (s.smp_set as usize) < state.sets.len() {
            set_mask |= 1u32 << s.smp_set;
        }
    }
    let sets = std::array::from_fn(|si| {
        let used = set_mask & (1u32 << si) != 0;
        state.sets[si].as_ref().filter(|_| used)
    });
    let depth_bias = match p.depth_bias {
        Bias::None => None,
        Bias::Fixed(factors) => Some(factors),
        Bias::Dynamic => Some(state.dyn_depth_bias.unwrap_or_default()),
    };
    let blend_constants = if p.dyn_blend_constants {
        state.dyn_blend_constants.unwrap_or(p.blend_constants)
    } else {
        p.blend_constants
    };
    let mut stencil = p.stencil;
    let mut stencil_back = p.stencil_back;
    if p.dyn_stencil_compare {
        if let Some(m) = state.dyn_stencil_compare_mask[0] {
            stencil.compare_mask = m;
        }
        if let Some(m) = state.dyn_stencil_compare_mask[1] {
            stencil_back.compare_mask = m;
        }
    }
    if p.dyn_stencil_write {
        if let Some(m) = state.dyn_stencil_write_mask[0] {
            stencil.write_mask = m;
        }
        if let Some(m) = state.dyn_stencil_write_mask[1] {
            stencil_back.write_mask = m;
        }
    }
    if p.dyn_stencil_reference {
        if let Some(r) = state.dyn_stencil_reference[0] {
            stencil.reference = r;
        }
        if let Some(r) = state.dyn_stencil_reference[1] {
            stencil_back.reference = r;
        }
    }
    let captured = Captured {
        pipeline: p,
        push,
        sets,
        vbs,
        index,
        viewport,
        scissor,
        depth_bias,
        blend_constants,
        stencil,
        stencil_back,
        query: state.query.as_ref().map(|Active { begun, .. }| begun),
    };
    inside.push_draw(captured, arguments);
    Ok(())
}

pub(crate) struct RecordedPass {
    slot: rendering::Slot,
    inputs: Inputs,
    size: [u32; 2],
    samples: vk::SampleCountFlags,
    colors: Vec<ColorTarget>,
    depth: Option<DepthTarget>,
    depth_clears: Vec<abi::DepthClear>,
    draws: Vec<RecordedItem>,
    /// Those that end in this pass.
    queries: Vec<Arc<Begun>>,
}

struct ResolvedUbo {
    set: u32,
    binding: u32,
    memory: Arc<memory::Allocation>,
    offset: u64,
    range: u64,
}

enum ResolvedTex {
    Image {
        image: Arc<image::Binding>,
        view: Arc<rendering::View>,
        layout: vk::ImageLayout,
        sampler: Option<sampling::Settings>,
    },
    Buffer(texels::Resolved),
}

impl ResolvedTex {
    fn memory(&self) -> &Arc<memory::Allocation> {
        match self {
            Self::Image { image, .. } => &image.backing.memory,
            Self::Buffer(texels) => &texels.memory,
        }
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
    fn first(&self) -> Option<&T> {
        match self {
            Self::Inline(arr, n) => (*n > 0).then(|| arr[0].as_ref()).flatten(),
            Self::Heap(v) => v.first(),
        }
    }
    #[inline]
    fn iter(&self) -> SmallListIter<'_, T, N> {
        SmallListIter { list: self, idx: 0 }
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

struct ResolvedDraw {
    pipeline: Arc<VkPipeline>,
    push: Option<Arc<[u8]>>,
    ubos: SmallList<ResolvedUbo, 2>,
    textures: SmallList<ResolvedTex, 2>,
    vbs: SmallList<(BindingInfo, Arc<memory::Allocation>, u64, u64), 2>,
    index: Option<(Arc<memory::Allocation>, u64, u64, u32)>,
    viewport: ([f32; 4], [f32; 2]),
    scissor: [i32; 4],
    depth_bias: Option<[f32; 2]>,
    blend_constants: [f32; 4],
    stencil: abi::StencilDesc,
    stencil_back: abi::StencilDesc,
    arguments: Arguments<Arc<memory::Allocation>>,
    counter: Option<Arc<Counter>>,
}

enum ResolvedItem {
    Draw(Box<ResolvedDraw>),
    Clear(InlineClear),
}

pub(crate) struct ResolvedPass {
    waits: (bool, bool),
    tile_resolve: Option<u64>,
    size: [u32; 2],
    samples: vk::SampleCountFlags,
    colors: SmallList<(Arc<image::Binding>, u32, [u32; 4]), 1>,
    depth: Option<(Arc<image::Binding>, u32, u32, f32, u8)>,
    depth_clears: Vec<abi::DepthClear>,
    draws: Vec<ResolvedItem>,
    queries: Vec<Step>,
}

impl RecordedPass {
    pub(crate) fn clear_count(&self) -> usize {
        self.depth_clears.len()
    }

    pub(crate) fn attachment_accesses(&self) -> std::result::Result<Vec<Access>, Error> {
        let mut accesses =
            Vec::with_capacity(self.colors.len() + usize::from(self.depth.is_some()));
        let mut add = |image: Arc<image::Binding>, stage, load| {
            let id = Arc::as_ptr(&image.backing.memory) as u64;
            accesses.push(Access {
                allocation: id,
                reservation: id,
                bytes: image.range(),
                image: None,
                stage,
                mode: if load { Mode::ReadWrite } else { Mode::Write },
                owner: Some(0),
            });
        };
        for c in &self.colors {
            add(
                c.target.resolve()?,
                Stage::ColorOutput,
                c.load_op == abi::LOAD_OP_LOAD,
            );
        }
        if let Some(d) = &self.depth {
            add(
                d.target.resolve_depth()?,
                Stage::DepthStencil,
                d.load_op == abi::LOAD_OP_LOAD || d.stencil_load_op == abi::LOAD_OP_LOAD,
            );
        }
        Ok(accesses)
    }

    /// What a submission needs. Without `uses` the draws count nothing.
    pub(crate) fn resolve(
        &self,
        mut uses: Option<&mut Uses>,
    ) -> std::result::Result<ResolvedPass, Error> {
        let mut colors = SmallList::with_capacity(self.colors.len());
        for c in &self.colors {
            colors.push((c.target.resolve()?, c.load_op, c.clear));
        }
        let depth = if let Some(d) = &self.depth {
            Some((
                d.target.resolve_depth()?,
                d.load_op,
                d.stencil_load_op,
                d.clear_depth,
                d.clear_stencil,
            ))
        } else {
            None
        };
        if colors
            .iter()
            .any(|(c, ..)| c.samples != self.samples || c.size != self.size)
            || depth
                .as_ref()
                .is_some_and(|(z, ..)| z.samples != self.samples || z.size != self.size)
        {
            return Err(Error::InvalidRange);
        }
        let inputs: Vec<Option<(Arc<image::Binding>, vk::ImageLayout)>> = if self.inputs.is_empty()
        {
            Vec::new()
        } else {
            self.inputs
                .iter()
                .map(|entry| {
                    entry
                        .as_ref()
                        .map(|(target, layout)| {
                            target.resolve_input().map(|image| (image, *layout))
                        })
                        .transpose()
                })
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        let mut read_mask = 0;
        let mut draws = Vec::with_capacity(self.draws.len());
        for item in &self.draws {
            let d = match item {
                RecordedItem::Clear(c) => {
                    draws.push(ResolvedItem::Clear(*c));
                    continue;
                }
                RecordedItem::Draw(d) => d.as_ref(),
            };
            let p = d.pipeline.upgrade().ok_or(Error::StaleObject)?;
            if p.samples != self.samples {
                return Err(Error::InvalidRange);
            }
            let pinfo = &p.program.info;
            let mut set_mask = 0u32;
            for u in &pinfo.ubos[..pinfo.ubo_count as usize] {
                if u.set == abi::PUSH_SET {
                    continue;
                }
                if (u.set as usize) >= d.sets.len() || (u.set as usize) >= 32 {
                    return Err(Error::StaleObject);
                }
                set_mask |= 1u32 << u.set;
            }
            for s in &pinfo.samplers[..pinfo.sampler_count as usize] {
                if (s.img_set as usize) >= d.sets.len() || (s.img_set as usize) >= 32 {
                    return Err(Error::StaleObject);
                }
                set_mask |= 1u32 << s.img_set;
                if s.has_sampler != 0 {
                    if (s.smp_set as usize) >= d.sets.len() || (s.smp_set as usize) >= 32 {
                        return Err(Error::StaleObject);
                    }
                    set_mask |= 1u32 << s.smp_set;
                }
            }
            let mut locked: [Option<binding::LockedBound<'_>>; crate::device::pipeline::MAX_SETS] =
                std::array::from_fn(|_| None);
            for (si, slot) in locked.iter_mut().enumerate() {
                if set_mask & (1u32 << si) != 0 {
                    let bound = d.sets[si].as_ref().ok_or(Error::StaleObject)?;
                    *slot = Some(
                        bound
                            .lock_for(&p.layout, si)
                            .map_err(|_| Error::StaleObject)?,
                    );
                }
            }
            let mut ubos = SmallList::with_capacity(pinfo.ubo_count as usize);
            for u in &pinfo.ubos[..pinfo.ubo_count as usize] {
                if u.set == abi::PUSH_SET {
                    continue;
                }
                let view = locked[u.set as usize]
                    .as_ref()
                    .unwrap()
                    .uniform_buffer(u.binding)
                    .map_err(|_| Error::StaleObject)?;
                ubos.push(ResolvedUbo {
                    set: u.set,
                    binding: u.binding,
                    memory: view.memory,
                    offset: view.offset,
                    range: view.range,
                });
            }
            let mut textures = SmallList::with_capacity(pinfo.sampler_count as usize);
            let mut last_smp: Option<(u32, u32, super::super::sampling::Settings)> = None;
            for s in &pinfo.samplers[..pinfo.sampler_count as usize] {
                let set = locked[s.img_set as usize].as_ref().unwrap();
                if s.kind == abi::KIND_TEXEL_BUFFER {
                    let texels = set.texels(s.img_binding, p.device);
                    let texels = texels.map_err(|_| Error::StaleObject)?;
                    textures.push(ResolvedTex::Buffer(texels));
                    continue;
                }
                let (view, layout) = set
                    .image_view(s.img_binding)
                    .map_err(|_| Error::StaleObject)?;
                let image = if s.kind == abi::KIND_INPUT_ATTACHMENT {
                    let (target, active) = inputs
                        .get(s.smp_binding as usize)
                        .and_then(Option::as_ref)
                        .ok_or(Error::StaleObject)?;
                    let image = view
                        .input_attachment(p.device)
                        .map_err(|_| Error::StaleObject)?;
                    if !Arc::ptr_eq(&image, target) || layout != *active {
                        return Err(Error::InvalidSync);
                    }
                    if d.arguments.may_draw() {
                        read_mask |= 1 << s.smp_binding;
                    }
                    image
                } else {
                    view.sample_vk(p.device).map_err(|_| Error::StaleObject)?
                };
                let sampler = if s.has_sampler != 0 {
                    if let Some((ps, pb, settings)) = last_smp
                        && ps == s.smp_set
                        && pb == s.smp_binding
                    {
                        Some(settings)
                    } else {
                        let settings = locked[s.smp_set as usize]
                            .as_ref()
                            .unwrap()
                            .sampler_settings(s.smp_binding, p.device)
                            .map_err(|_| Error::StaleObject)?;
                        last_smp = Some((s.smp_set, s.smp_binding, settings));
                        Some(settings)
                    }
                } else {
                    None
                };
                let (expected, compares) = match s.kind {
                    0 | abi::KIND_INPUT_ATTACHMENT => (vk::ImageViewType::TYPE_2D, false),
                    1 => (vk::ImageViewType::TYPE_2D_ARRAY, false),
                    2 => (vk::ImageViewType::CUBE, false),
                    3 => (vk::ImageViewType::TYPE_3D, false),
                    4 => (vk::ImageViewType::TYPE_2D, true),
                    6 => (vk::ImageViewType::TYPE_2D_ARRAY, true),
                    7 => (vk::ImageViewType::CUBE, true),
                    _ => return Err(Error::InvalidRange),
                };
                if view.view_type != expected
                    || (compares && !view.is_depth)
                    || compares != sampler.is_some_and(|s| s.compare.is_some())
                {
                    return Err(Error::InvalidRange);
                }
                textures.push(ResolvedTex::Image {
                    image,
                    view,
                    layout,
                    sampler,
                });
            }
            drop(locked);
            let mut vbs = SmallList::with_capacity(p.bindings.len());
            for &bi in &p.bindings {
                let rv = d
                    .vbs
                    .get(bi.binding as usize)
                    .and_then(Option::as_ref)
                    .ok_or(Error::StaleObject)?;
                let bk = rv
                    .binding
                    .upgrade()
                    .filter(|b| b.memory.live())
                    .ok_or(Error::StaleObject)?;
                vbs.push((bi, bk.memory.clone(), rv.offset, rv.end));
            }
            let index = if let Some((bk, off, end, w)) = &d.index {
                let bk = bk
                    .upgrade()
                    .filter(|b| b.memory.live())
                    .ok_or(Error::StaleObject)?;
                Some((bk.memory.clone(), *off, *end, *w))
            } else {
                None
            };
            draws.push(ResolvedItem::Draw(Box::new(ResolvedDraw {
                pipeline: p,
                push: d.push.clone(),
                ubos,
                textures,
                vbs,
                index,
                viewport: d.viewport,
                scissor: d.scissor,
                depth_bias: d.depth_bias,
                blend_constants: d.blend_constants,
                stencil: d.stencil,
                stencil_back: d.stencil_back,
                arguments: d.arguments.resolve()?,
                counter: match (&d.query, uses.as_deref_mut()) {
                    (Some(query), Some(uses)) => Some(uses.counter(query)?),
                    _ => None,
                },
            })));
        }
        let mut queries = Vec::new();
        for query in &self.queries {
            match uses.as_deref_mut() {
                Some(uses) => queries.push(uses.end(query)?),
                None if query.live() => (),
                None => return Err(Error::StaleObject),
            }
        }
        Ok(ResolvedPass {
            waits: self.slot.waits(read_mask),
            tile_resolve: self.colors.first().and_then(|c| c.tile_resolve),
            size: self.size,
            samples: self.samples,
            colors,
            depth,
            depth_clears: self.depth_clears.clone(),
            draws,
            queries,
        })
    }
}

impl ResolvedPass {
    pub(crate) fn draw_count(&self) -> usize {
        self.draws
            .iter()
            .map(|item| match item {
                ResolvedItem::Draw(d) => d.arguments.most(),
                ResolvedItem::Clear(_) => 1,
            })
            .sum()
    }

    /// The draws of the pass, each with the place of its item.
    fn plan(&self) -> std::result::Result<InlineVec<(u32, Numbers), 4>, Error> {
        let mut plan = InlineVec::with_cap(self.draw_count());
        for (i, item) in self.draws.iter().enumerate() {
            let i = i as u32;
            match item {
                ResolvedItem::Clear(_) => plan.push((i, Numbers::default())),
                ResolvedItem::Draw(d) => d
                    .arguments
                    .numbers(memory::Allocation::read, |numbers| plan.push((i, numbers)))?,
            }
        }
        Ok(plan)
    }

    /// The counter of each draw, or nothing at all if none has one.
    fn counters(&self, plan: &[(u32, Numbers)]) -> Vec<Token> {
        let counter = |item: u32| match &self.draws[item as usize] {
            ResolvedItem::Draw(d) => d.counter.as_ref(),
            ResolvedItem::Clear(_) => None,
        };
        if plan.iter().all(|&(item, _)| counter(item).is_none()) {
            return Vec::new();
        }
        let raw = |&(item, _): &(u32, Numbers)| counter(item).map_or(ptr::null_mut(), |c| c.raw);
        plan.iter().map(raw).collect()
    }

    /// The clears refer to the recorded items. An indirect one can stand for
    /// any number of draws.
    fn place_clears(&self, plan: &[(u32, Numbers)]) -> Cow<'_, [abi::DepthClear]> {
        let moved = !self.depth_clears.is_empty() && plan.len() != self.draws.len()
            || plan
                .iter()
                .enumerate()
                .any(|(i, &(item, _))| i as u32 != item);
        if !moved {
            return Cow::Borrowed(&self.depth_clears);
        }
        let place = |item: u32| plan.partition_point(|&(i, _)| i < item) as u32;
        self.depth_clears
            .iter()
            .map(|c| abi::DepthClear {
                before_draw: place(c.before_draw),
                ..*c
            })
            .collect()
    }

    #[cfg(test)]
    pub(in crate::device) fn depth_clears(&self) -> &[abi::DepthClear] {
        &self.depth_clears
    }

    /// Where the colors go, and their size.
    #[cfg(test)]
    pub(in crate::device) fn targets(&self) -> Vec<(u64, [u32; 2])> {
        let target = |(image, ..): &(Arc<image::Binding>, _, _)| (image.backing.offset, image.size);
        self.colors.iter().map(target).collect()
    }

    #[cfg(test)]
    pub(in crate::device) fn draws_of_items(&self) -> Vec<usize> {
        let plan = self.plan().unwrap();
        let draws = |item| plan.as_slice().iter().filter(|(i, _)| *i == item).count();
        (0..self.draws.len() as u32).map(draws).collect()
    }

    #[cfg(test)]
    pub(in crate::device) fn draw_rectangles(&self) -> Vec<([f32; 4], [i32; 4])> {
        self.draws
            .iter()
            .filter_map(|item| match item {
                ResolvedItem::Draw(d) => Some((d.viewport.0, d.scissor)),
                ResolvedItem::Clear(_) => None,
            })
            .collect()
    }

    pub(crate) fn sampled_parts(
        &self,
    ) -> impl Iterator<Item = (&Arc<image::Binding>, image::Parts, vk::ImageLayout)> {
        self.draws.iter().flat_map(|item| {
            let slice = match item {
                ResolvedItem::Draw(d) => Some(&d.textures),
                ResolvedItem::Clear(_) => None,
            };
            slice.into_iter().flat_map(|textures| {
                textures.iter().filter_map(|t| match t {
                    ResolvedTex::Image {
                        image,
                        view,
                        layout,
                        ..
                    } => {
                        let layers = view.base_layer..view.base_layer + view.layer_count;
                        let parts = image.parts_of(view.first..view.first + view.count, layers);
                        Some((image, parts, *layout))
                    }
                    ResolvedTex::Buffer(_) => None,
                })
            })
        })
    }

    pub(crate) fn belongs_to(&self, render: &Arc<Render>) -> bool {
        let ok =
            |m: &Arc<memory::Allocation>| m.render.as_ref().is_some_and(|r| Arc::ptr_eq(r, render));
        self.colors.iter().all(|(c, _, _)| ok(&c.backing.memory))
            && self
                .depth
                .as_ref()
                .is_none_or(|(z, ..)| ok(&z.backing.memory))
            && self.draws.iter().all(|item| match item {
                ResolvedItem::Clear(_) => true,
                ResolvedItem::Draw(d) => {
                    d.ubos.iter().all(|u| ok(&u.memory))
                        && d.arguments.memories().all(ok)
                        && d.textures.iter().all(|t| ok(t.memory()))
                        && d.vbs.iter().all(|(_, m, ..)| ok(m))
                        && d.index.as_ref().is_none_or(|(m, ..)| ok(m))
                }
            })
    }

    pub(in crate::device) fn tile_destination<'a>(
        &self,
        next: &'a Invocation,
    ) -> Option<&'a image::Binding> {
        let uid = self.tile_resolve?;
        if self.colors.len() != 1 {
            return None;
        }
        let (src, ..) = self.colors.first()?;
        let dst = &next.target;
        let aliases = |memory: &Arc<memory::Allocation>| Arc::ptr_eq(memory, &dst.backing.memory);
        if self.draws.is_empty()
            || self.draws.iter().any(|item| match item {
                // The core has to know that there is something to resolve.
                ResolvedItem::Draw(d) => d.arguments.is_indirect() || d.counter.is_some(),
                ResolvedItem::Clear(_) => true,
            })
            || next.region.is_some()
            || dst.uid != uid
            || !Arc::ptr_eq(next.resolve_src.as_ref()?, src)
            || !resolve_fits(src, dst, None)
            || aliases(&src.backing.memory)
            || self
                .depth
                .as_ref()
                .is_some_and(|(z, ..)| aliases(&z.backing.memory))
            || self.draws.iter().any(|item| match item {
                ResolvedItem::Clear(_) => false,
                ResolvedItem::Draw(d) => {
                    d.textures.iter().any(|t| aliases(t.memory()))
                        || d.ubos.iter().any(|u| aliases(&u.memory))
                        || d.vbs.iter().any(|(_, m, ..)| aliases(m))
                        || d.index.as_ref().is_some_and(|(m, ..)| aliases(m))
                }
            })
        {
            return None;
        }
        Some(dst)
    }

    /// True only on an acknowledged single-job write to the adjacent resolve.
    pub(crate) fn execute(
        &self,
        session: &Session,
        submit_id: u64,
        next: Option<&Invocation>,
    ) -> std::result::Result<bool, Error> {
        let dst = next.and_then(|r| self.tile_destination(r));
        if self.waits.0 {
            session.wait()?;
        }
        let plan = self.plan()?;
        let clears = self.place_clears(plan.as_slice());
        let counters = self.counters(plan.as_slice());
        let resolved = self.with_plan(plan.as_slice(), submit_id, |desc, coverage| {
            if self.colors.iter().any(|c| c.1 == abi::LOAD_OP_CLEAR) {
                let mut colors = [[0; 4]; abi::MAX_COLOR_ATTACHMENTS];
                for (color, (_, _, words)) in colors.iter_mut().zip(self.colors.iter()) {
                    *color = *words;
                }
                session.clear_to(&colors);
            }
            session.submit_pass(desc, coverage, dst, &clears, &counters)
        })?;
        for query in &self.queries {
            query.run()?;
        }
        if self.waits.1 {
            session.wait()?;
        }
        if let Some((img, ..)) = &self.depth {
            img.written();
        }
        for (img, _, _) in &self.colors {
            img.written();
        }
        if resolved {
            dst.ok_or(Error::DeviceLost)?.written();
        }
        Ok(resolved)
    }

    #[cfg(test)]
    pub(in crate::device) fn with_pass_desc<T>(
        &self,
        submit_id: u64,
        submit: impl FnOnce(&abi::PassDesc, Option<&[abi::Coverage4]>) -> std::result::Result<T, Error>,
    ) -> std::result::Result<T, Error> {
        self.with_plan(self.plan()?.as_slice(), submit_id, submit)
    }

    /// All referenced arrays live until the synchronous ABI callback returns.
    fn with_plan<T>(
        &self,
        plan: &[(u32, Numbers)],
        submit_id: u64,
        submit: impl FnOnce(&abi::PassDesc, Option<&[abi::Coverage4]>) -> std::result::Result<T, Error>,
    ) -> std::result::Result<T, Error> {
        let mut color_descs: InlineVec<abi::ColorAttachment, 2> =
            InlineVec::with_cap(self.colors.len());
        for (img, load_op, clear) in self.colors.iter() {
            color_descs.push(abi::ColorAttachment {
                bo: img.backing.memory.bo,
                offset: img.backing.offset,
                width: img.size[0],
                height: img.size[1],
                stride: img.stride as u32,
                format: img.format.as_raw() as u32,
                load_op: *load_op,
                clear_rgba: clear_bytes(*clear),
                image_uid: img.uid,
            });
        }
        let depth_desc = if let Some((img, load, stencil_load, clear, stencil)) = &self.depth {
            // Partial passes request LOAD on every bound aspect. D16 has
            // no stencil aspect, including when a later subpass resumes it.
            let (format, stencil_load_op, clear_stencil) = match img.format {
                vk::Format::D16_UNORM
                    if img.samples == vk::SampleCountFlags::TYPE_1 && !img.afbc =>
                {
                    (abi::DEPTH_D16, abi::LOAD_OP_DONT_CARE, 0)
                }
                vk::Format::D24_UNORM_S8_UINT => (abi::DEPTH_D24S8, *stencil_load, *stencil),
                _ => return Err(Error::InvalidRange),
            };
            Some(abi::DepthAttachment {
                bo: img.backing.memory.bo,
                offset: img.backing.offset,
                stride: img.stride as u32,
                load_op: *load,
                stencil_load_op,
                clear_depth: *clear,
                clear_stencil,
                format,
                reserved: [0; 2],
            })
        } else {
            None
        };
        let total_ubos: usize = self
            .draws
            .iter()
            .map(|item| match item {
                ResolvedItem::Draw(d) => d.ubos.len() + usize::from(d.push.is_some()),
                ResolvedItem::Clear(_) => 0,
            })
            .sum();
        let total_texs: usize = self
            .draws
            .iter()
            .map(|item| match item {
                ResolvedItem::Draw(d) => d.textures.len(),
                ResolvedItem::Clear(_) => 0,
            })
            .sum();
        let mut all_ubos: InlineVec<abi::BoundUbo, 8> = InlineVec::with_cap(total_ubos);
        let mut all_texs: InlineVec<abi::BoundTexture, 8> = InlineVec::with_cap(total_texs);
        let mut ranges: InlineVec<(usize, usize, usize, usize), 4> =
            InlineVec::with_cap(self.draws.len());
        for item in self.draws.iter() {
            let d = match item {
                ResolvedItem::Clear(_) => {
                    ranges.push((0, 0, 0, 0));
                    continue;
                }
                ResolvedItem::Draw(d) => d.as_ref(),
            };
            let u0 = all_ubos.len();
            for u in d.ubos.iter() {
                all_ubos.push(abi::BoundUbo {
                    set: u.set,
                    binding: u.binding,
                    bo: u.memory.bo,
                    offset: u.offset,
                    range: u.range,
                });
            }
            if let Some(push) = &d.push {
                all_ubos.push(abi::BoundUbo {
                    set: abi::PUSH_SET,
                    binding: 0,
                    bo: push.as_ptr().cast_mut().cast(),
                    offset: 0,
                    range: push.len() as u64,
                });
            }
            let u1 = all_ubos.len();
            let t0 = all_texs.len();
            for t in d.textures.iter() {
                let (image, view, sampler) = match t {
                    ResolvedTex::Image {
                        image,
                        view,
                        sampler,
                        ..
                    } => (image, view, sampler),
                    ResolvedTex::Buffer(texels) => {
                        all_texs.push(texels.describe());
                        continue;
                    }
                };
                let mut mip_offsets = [0u64; abi::MAX_MIPS];
                let mut mip_pitches = [0u32; abi::MAX_MIPS];
                let cnt = (view.count as usize).min(abi::MAX_MIPS);
                let base_lvl = image.level(view.first).map_err(|_| Error::InvalidRange)?;
                let base_size = base_lvl.size;
                // A single layer is a plain image that starts further on. The
                // GPU can read it where it is.
                let (base_layer, skip) = match view.layer_count {
                    1 => (0, u64::from(view.base_layer) * image.layer_stride),
                    _ => (view.base_layer, 0),
                };
                let start = image.backing.offset + skip;
                if cnt > 0 {
                    mip_offsets[0] = start + base_lvl.offset;
                    mip_pitches[0] = base_lvl.stride as u32;
                }
                for i in 1..cnt {
                    let lvl = image
                        .level(view.first + i as u32)
                        .map_err(|_| Error::InvalidRange)?;
                    mip_offsets[i] = start + lvl.offset;
                    mip_pitches[i] = lvl.stride as u32;
                }
                let (has_sampler, sampler) = match sampler {
                    Some(s) => (
                        1u32,
                        abi::SamplerDesc {
                            min_filter: s.min.as_raw() as u32,
                            mag_filter: s.mag.as_raw() as u32,
                            mipmap_mode: s.mip.as_raw() as u32,
                            address_u: u32::from(s.wrap[0]),
                            address_v: s.wrap[1],
                            address_w: if image.volume_depth.is_some() {
                                s.wrap[2]
                            } else {
                                0
                            },
                            compare_enable: u8::from(s.compare.is_some()),
                            compare_op: s.compare.unwrap_or(0),
                            border_color: s.border.as_raw() as u32,
                            min_lod: f32::from_bits(s.min_lod),
                            max_lod: f32::from_bits(s.max_lod),
                            mip_lod_bias: f32::from_bits(s.bias),
                        },
                    ),
                    None => (0u32, abi::SamplerDesc::default()),
                };
                all_texs.push(abi::BoundTexture {
                    bo: image.backing.memory.bo,
                    base_offset: mip_offsets[0],
                    image_uid: image.uid,
                    image_gen: image.writes(),
                    width: base_size[0],
                    height: base_size[1],
                    mip_count: cnt as u32,
                    base_layer,
                    layer_count: image.volume_depth.unwrap_or(view.layer_count),
                    format: image.format.as_raw() as u32,
                    view_type: view.view_type.as_raw() as u32,
                    is_render_target: u32::from(image.sample_in_place()),
                    swizzle: view.swizzle,
                    has_sampler,
                    layer_stride: image.layer_stride,
                    mip_offsets,
                    mip_pitches,
                    sampler,
                });
            }
            let t1 = all_texs.len();
            ranges.push((u0, u1 - u0, t0, t1 - t0));
        }
        let ubos_slice = all_ubos.as_slice();
        let texs_slice = all_texs.as_slice();
        let mut draw_descs: InlineVec<abi::DrawDesc, 4> = InlineVec::with_cap(plan.len());
        let mut last = u32::MAX;
        for &(i, numbers) in plan {
            if i == last
                && let Some(&draw) = draw_descs.as_slice().last()
            {
                draw_descs.push(abi::DrawDesc {
                    count: numbers.count,
                    instances: numbers.instances,
                    first: numbers.first,
                    vertex_offset: numbers.vertex_offset,
                    first_instance: numbers.first_instance,
                    ..draw
                });
                continue;
            }
            last = i;
            let (u0, un, t0, tn) = ranges.as_slice()[i as usize];
            let d = match &self.draws[i as usize] {
                ResolvedItem::Clear(c) => {
                    let mut blends = [abi::BlendDesc::default(); abi::MAX_COLOR_ATTACHMENTS];
                    let words = c.color.map_or([0; 4], |(_, words)| words);
                    let blend_count = if let Some((idx, _)) = c.color {
                        let rgba = clear_bytes(words);
                        blends[0] = abi::BlendDesc {
                            enable: abi::CLEAR_WORDS,
                            src_rgb: rgba[0],
                            dst_rgb: rgba[1],
                            op_rgb: rgba[2],
                            src_a: rgba[3],
                            dst_a: idx as u8,
                            op_a: 0,
                            mask: 0xf,
                        };
                        1
                    } else {
                        0
                    };
                    draw_descs.push(abi::DrawDesc {
                        program: ptr::null_mut(),
                        ubos: ptr::null(),
                        ubo_count: 0,
                        texture_count: 0,
                        textures: ptr::null(),
                        vb_count: 0,
                        attr_count: 0,
                        vbs: [abi::BoundVb::default(); abi::MAX_VERTEX_BINDINGS],
                        attrs: [abi::VertexAttr::default(); abi::MAX_VERTEX_ATTRS],
                        ib_bo: ptr::null_mut(),
                        ib_offset: 0,
                        ib_end: 0,
                        index_width: 0,
                        topology: INLINE_CLEAR_TOPOLOGY,
                        primitive_restart: 0,
                        count: 0,
                        instances: 0,
                        first: 0,
                        vertex_offset: 0,
                        first_instance: 0,
                        viewport: [0.0; 4],
                        depth_range: [c.depth.unwrap_or(1.0), 1.0],
                        scissor: c.rect.map(|v| v as i32),
                        cull_mode: 0,
                        front_face: 0,
                        depth_test: 0,
                        depth_write: u32::from(c.depth.is_some()),
                        depth_compare: 0,
                        depth_bias_enable: 0,
                        depth_bias: [0.; 2],
                        stencil_test: u32::from(c.stencil.is_some()),
                        stencil: abi::StencilDesc {
                            reference: c.stencil.unwrap_or(0),
                            write_mask: 0xff,
                            ..abi::StencilDesc::default()
                        },
                        stencil_back: abi::StencilDesc::default(),
                        blend_count,
                        blends,
                        blend_constants: words.map(f32::from_bits),
                    });
                    continue;
                }
                ResolvedItem::Draw(d) => d.as_ref(),
            };
            let p = &d.pipeline;
            let mut vbs = [abi::BoundVb::default(); abi::MAX_VERTEX_BINDINGS];
            for (i, (bi, mem, off, end)) in d.vbs.iter().enumerate() {
                vbs[i] = abi::BoundVb {
                    binding: bi.binding,
                    stride: bi.stride,
                    rate: bi.rate,
                    divisor: bi.divisor,
                    bo: mem.bo,
                    offset: *off,
                    end: *end,
                };
            }
            let mut attrs = [abi::VertexAttr::default(); abi::MAX_VERTEX_ATTRS];
            for (i, &a) in p.attrs.iter().enumerate() {
                attrs[i] = a;
            }
            let mut blends = [abi::BlendDesc::default(); abi::MAX_COLOR_ATTACHMENTS];
            for (i, &b) in p.blends.iter().enumerate() {
                blends[i] = b;
            }
            let (ib_bo, ib_offset, ib_end, index_width) = match &d.index {
                Some((mem, off, end, w)) => (mem.bo, *off, *end, *w),
                None => (ptr::null_mut(), 0, 0, 0),
            };
            draw_descs.push(abi::DrawDesc {
                program: p.program.raw,
                ubos: if un == 0 {
                    ptr::null()
                } else {
                    unsafe { ubos_slice.as_ptr().add(u0) }
                },
                ubo_count: un as u32,
                texture_count: tn as u32,
                textures: if tn == 0 {
                    ptr::null()
                } else {
                    unsafe { texs_slice.as_ptr().add(t0) }
                },
                vb_count: d.vbs.len() as u32,
                attr_count: p.attrs.len() as u32,
                vbs,
                attrs,
                ib_bo,
                ib_offset,
                ib_end,
                index_width,
                topology: p.topology,
                primitive_restart: u32::from(p.primitive_restart),
                count: numbers.count,
                instances: numbers.instances,
                first: numbers.first,
                vertex_offset: numbers.vertex_offset,
                first_instance: numbers.first_instance,
                viewport: d.viewport.0,
                depth_range: d.viewport.1,
                scissor: d.scissor,
                cull_mode: p.cull_mode,
                front_face: p.front_face,
                depth_test: u32::from(p.depth_test),
                depth_write: u32::from(p.depth_write),
                depth_compare: p.depth_compare,
                depth_bias_enable: u32::from(d.depth_bias.is_some()),
                depth_bias: d.depth_bias.unwrap_or_default(),
                stencil_test: u32::from(p.stencil_test),
                stencil: d.stencil,
                stencil_back: d.stencil_back,
                blend_count: p.blends.len() as u32,
                blends,
                blend_constants: d.blend_constants,
            });
        }
        let colors_slice = color_descs.as_slice();
        let draws_slice = draw_descs.as_slice();
        let pass_desc = abi::PassDesc {
            submit_id,
            width: self.size[0],
            height: self.size[1],
            color_count: colors_slice.len() as u32,
            draw_count: draws_slice.len() as u32,
            colors: if colors_slice.is_empty() {
                ptr::null()
            } else {
                colors_slice.as_ptr()
            },
            depth: depth_desc.as_ref().map_or(ptr::null(), ptr::from_ref),
            draws: if draws_slice.is_empty() {
                ptr::null()
            } else {
                draws_slice.as_ptr()
            },
        };
        let coverage = (self.samples == vk::SampleCountFlags::TYPE_4).then(|| {
            plan.iter()
                .map(|&(i, _)| match &self.draws[i as usize] {
                    ResolvedItem::Draw(d) => d.pipeline.coverage,
                    ResolvedItem::Clear(_) => abi::Coverage4 {
                        mask: 0xf,
                        alpha_to_coverage: 0,
                    },
                })
                .collect::<Vec<_>>()
        });
        submit(&pass_desc, coverage.as_deref())
    }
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
            offset: image.backing.offset + level.offset + u64::from(layer) * image.layer_stride,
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
        let bytes = u64::from(self.stride) * u64::from(self.size[1]);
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
                let packed = self.image.format == vk::Format::D24_UNORM_S8_UINT;
                depth = Some(abi::DepthAttachment {
                    bo,
                    offset: self.offset,
                    stride: self.stride,
                    load_op: op(z.is_some()),
                    stencil_load_op: match packed {
                        true => op(stencil.is_some()),
                        false => abi::LOAD_OP_DONT_CARE,
                    },
                    clear_depth: z.unwrap_or(1.0),
                    clear_stencil: stencil.unwrap_or(0),
                    format: match packed {
                        true => abi::DEPTH_D24S8,
                        false => abi::DEPTH_D16,
                    },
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
        if let ClearTo::Color(_, words) = self.to {
            session.clear_to(&[words]);
        }
        self.with_pass(|desc| session.submit_pass(desc, None, None, &[], &[]))?;
        self.image.blit_submitted();
        Ok(())
    }
}

pub(crate) struct RecordedBlit {
    pub(crate) src: Weak<image::Binding>,
    pub(crate) src_mip: u32,
    pub(crate) src_layout: vk::ImageLayout,
    pub(crate) dst: Weak<image::Binding>,
    pub(crate) dst_mip: u32,
    pub(crate) src_rect: [i32; 4],
    pub(crate) dst_rect: [i32; 4],
    pub(crate) extra_rects: Vec<abi::BlitRect>,
    pub(crate) filter: u32,
}

pub(crate) struct ResolvedBlit {
    pub(crate) src: Arc<image::Binding>,
    pub(crate) src_mip: u32,
    pub(crate) src_layout: vk::ImageLayout,
    pub(crate) dst: Arc<image::Binding>,
    pub(crate) dst_mip: u32,
    pub(crate) src_rect: [i32; 4],
    pub(crate) dst_rect: [i32; 4],
    pub(crate) extra_rects: Vec<abi::BlitRect>,
    pub(crate) filter: u32,
}

impl RecordedBlit {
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
            src,
            src_mip: self.src_mip,
            src_layout: self.src_layout,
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
