//! The Vulkan vertex and fragment stages go to the core as SPIR-V. Every
//! draw snapshots its dynamic state, buffer offsets and attachment identity.
//! Only accepted submissions hold strong references to device allocations.
mod blit;
mod compile;
mod robust;
use super::*;
use crate::queue::Render;
use g31_abi::{Graphics, GraphicsDraw, GraphicsRegion, GraphicsTarget, Handle as Token};
use g31_execution::{Access, Mode, Stage};
use robust::Fetch;
pub(crate) use robust::VertexScratch;
use std::sync::Weak;

pub(crate) fn table(render: &Render) -> Option<&'static Graphics> {
    let api = render.api;
    if !api.header.supports(
        g31_abi::MAJOR,
        g31_abi::MINOR,
        g31_abi::API_BYTES,
        g31_abi::GRAPHICS_TABLE_FEATURES,
    ) {
        return None;
    }
    // SAFETY: a matching core retains its immutable ABI for process life.
    unsafe { (api.graphics)().as_ref() }
}

// A recorder's device token has no native Device behind it.
#[cfg(test)]
pub(crate) unsafe extern "C" fn fixture_gpu_revision(_: Token) -> u32 {
    0
}

#[test]
fn older_graphics_table_is_rejected_without_accessing_the_subtable() {
    use std::sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
    };
    static OLD: OnceLock<g31_abi::Api> = OnceLock::new();
    static CALLED: AtomicBool = AtomicBool::new(false);
    extern "C" fn old_graphics() -> *const Graphics {
        CALLED.store(true, Ordering::Relaxed);
        ptr::null()
    }
    let api = OLD.get_or_init(|| {
        // SAFETY: copy the static root callbacks. No render file is
        // opened and the core permits closing a null handle.
        let mut old = unsafe {
            ptr::read(
                g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::GRAPHICS_TABLE_FEATURES)
                    .unwrap(),
            )
        };
        old.header.features &= !g31_abi::GRAPHICS_REVISION;
        old.graphics = old_graphics;
        old
    });
    assert!(
        table(&Render {
            api,
            device: ptr::null_mut()
        })
        .is_none()
    );
    assert!(!CALLED.load(Ordering::Relaxed));
}

pub(super) struct Pipeline {
    pub(super) device: vk::Device,
    program: Arc<cache::Executable>,
    layout: Arc<pipeline::PipelineLayout>,
    sampled: Option<usize>,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    mask: u32,
    alpha_to_coverage: bool,
    dynamic: bool,
    stride: u32,
    offset: u32,
    viewport: Option<[u32; 2]>,
    scissor: Option<[u32; 2]>,
}

#[derive(Default)]
pub(super) struct State {
    pipeline: Weak<Pipeline>,
    pub(super) sets: [Option<binding::Bound>; pipeline::MAX_SETS],
    input: Option<Input>,
    viewport: Option<[u32; 2]>,
    scissor: Option<[u32; 2]>,
}
impl State {
    pub(super) fn bind(&mut self, pipeline: &Arc<Pipeline>) {
        self.pipeline = Arc::downgrade(pipeline);
        if pipeline.viewport.is_some() {
            self.viewport = None
        }
        if pipeline.scissor.is_some() {
            self.scissor = None
        }
    }
}
struct Input {
    binding: Weak<memory::Backing>,
    offset: u64,
    end: u64,
}
struct Vertices<M, P> {
    fetch: Fetch,
    parameters: Option<g31_abi::DrawValues>,
    buffer: M,
    pipeline: P,
    offset: u64,
    count: u32,
}
// Render-pass attachments depend on views, but explicit resolve commands
// refer directly to images. Neither kind pins its allocation until admission.
enum Reference {
    Attachment(rendering::Target),
    Image(Weak<image::Binding>),
}
impl Reference {
    fn resolve(&self) -> std::result::Result<Arc<image::Binding>, Error> {
        match self {
            Self::Attachment(t) => t.resolve(),
            Self::Image(i) => i.upgrade().filter(|b| b.live()).ok_or(Error::StaleObject),
        }
    }
}
enum Texture {
    Set(binding::Bound),
    Blit {
        source: Weak<image::Binding>,
        mip: u32,
        layout: vk::ImageLayout,
        filter: vk::Filter,
        region: g31_abi::GraphicsBlit,
    },
}
pub(crate) struct Recorded {
    texture: Option<Texture>,
    target_mip: u32,
    target: Reference,
    resolve_src: Option<Reference>,
    region: Option<GraphicsRegion>,
    clear: Option<u32>,
    vertices: Option<Vertices<Weak<memory::Backing>, Weak<Pipeline>>>,
}
pub(crate) struct Invocation {
    sample: Option<sampling::Resolved>,
    blit: Option<g31_abi::GraphicsBlit>,
    level: image::Level,
    target: Arc<image::Binding>,
    resolve_src: Option<Arc<image::Binding>>,
    region: Option<GraphicsRegion>,
    clear: Option<u32>,
    vertices: Option<Vertices<Arc<memory::Allocation>, Arc<Pipeline>>>,
}
/// Check the same suballocation and format contract at recording and
/// admission. A full resolve uses views. A transfer may use distinct
/// image dimensions but has to fit at both independent origins.
pub(super) fn resolve_fits(
    read: &image::Binding,
    target: &image::Binding,
    region: Option<GraphicsRegion>,
) -> bool {
    resolve_fits_mip(read, target, region, 0)
}
pub(super) fn resolve_fits_mip(
    read: &image::Binding,
    target: &image::Binding,
    region: Option<GraphicsRegion>,
    mip: u32,
) -> bool {
    let Ok(level) = target.level(mip) else {
        return false;
    };
    use vk::{ImageUsageFlags as Usage, SampleCountFlags as Samples};
    if read.samples != Samples::TYPE_4
        || target.samples != Samples::TYPE_1
        || read.format != target.format
    {
        return false;
    }
    if Arc::ptr_eq(&read.backing.memory, &target.backing.memory) {
        let a = read.range();
        let start = target.backing.offset + level.offset;
        let b = start..start + level.bytes;
        if a.start < b.end && b.start < a.end {
            return false;
        }
    }
    match region {
        None => {
            read.size == level.size
                && read.usage.contains(Usage::COLOR_ATTACHMENT)
                && target.usage.contains(Usage::COLOR_ATTACHMENT)
        }
        Some(r) => {
            read.usage.contains(Usage::TRANSFER_SRC)
                && target.usage.contains(Usage::TRANSFER_DST)
                && (0..2).all(|axis| {
                    r.extent[axis] != 0
                        && r.src[axis]
                            .checked_add(r.extent[axis])
                            .is_some_and(|end| end <= read.size[axis])
                        && r.dst[axis]
                            .checked_add(r.extent[axis])
                            .is_some_and(|end| end <= level.size[axis])
                })
        }
    }
}
impl Recorded {
    pub(super) fn finish(scope: &rendering::Scope) -> Self {
        Self {
            texture: None,
            target_mip: 0,
            target: Reference::Attachment(scope.capture()),
            resolve_src: None,
            region: None,
            clear: scope.clear,
            vertices: None,
        }
    }
    pub(super) fn resolve_color(source: rendering::Target, target: rendering::Target) -> Self {
        Self {
            texture: None,
            target_mip: 0,
            target: Reference::Attachment(target),
            resolve_src: Some(Reference::Attachment(source)),
            region: None,
            clear: None,
            vertices: None,
        }
    }
    pub(super) fn explicit_resolve_mip(
        source: &Arc<image::Binding>,
        target: &Arc<image::Binding>,
        region: GraphicsRegion,
        target_mip: u32,
    ) -> Self {
        Self {
            texture: None,
            target_mip,
            target: Reference::Image(Arc::downgrade(target)),
            resolve_src: Some(Reference::Image(Arc::downgrade(source))),
            region: Some(region),
            clear: None,
            vertices: None,
        }
    }
    pub(crate) fn resolve(&self) -> std::result::Result<Option<Invocation>, Error> {
        self.resolve_for(true)
    }
    pub(crate) fn resolve_for(
        &self,
        admission: bool,
    ) -> std::result::Result<Option<Invocation>, Error> {
        let target = self.target.resolve()?;
        let level = target
            .level(self.target_mip)
            .map_err(|_| Error::InvalidRange)?;
        if let Some(source) = &self.resolve_src {
            let read = source.resolve()?;
            if !resolve_fits_mip(&read, &target, self.region, self.target_mip) {
                return Err(Error::InvalidRange);
            }
            return Ok(Some(Invocation {
                sample: None,
                blit: None,
                level,
                target,
                resolve_src: Some(read),
                region: self.region,
                clear: None,
                vertices: None,
            }));
        }
        let vertices = match &self.vertices {
            Some(v) => {
                let binding = v
                    .buffer
                    .upgrade()
                    .filter(|b| b.memory.live())
                    .ok_or(Error::StaleObject)?;
                let pipeline = v.pipeline.upgrade().ok_or(Error::StaleObject)?;
                if Arc::ptr_eq(&binding.memory, &target.backing.memory)
                    && let Some(range) = v.range(pipeline.stride)
                {
                    // Only the bytes read by the draw (or boundary copy)
                    // must be disjoint from all planes of this target mip.
                    let dst = target.backing.offset + level.offset;
                    if range.start < dst + level.bytes && dst < range.end {
                        return Err(Error::InvalidRange);
                    }
                }
                Some(Vertices {
                    fetch: v.fetch,
                    parameters: v.parameters,
                    buffer: binding.memory.clone(),
                    pipeline,
                    offset: v.offset,
                    count: v.count,
                })
            }
            None if self.clear.is_none() && self.texture.is_none() => return Ok(None),
            None => None,
        };
        let (sample, blit) = match &self.texture {
            Some(Texture::Set(bound)) => {
                let p = &vertices.as_ref().ok_or(Error::InvalidRange)?.pipeline;
                let index = p.sampled.ok_or(Error::InvalidRange)?;
                if !admission && bound.late() {
                    if !bound.live(&p.layout, index) {
                        return Err(Error::StaleObject);
                    }
                    (None, None)
                } else {
                    let s = bound
                        .sampled(&p.layout, index)
                        .map_err(|_| Error::StaleObject)?;
                    (Some(s), None)
                }
            }
            Some(Texture::Blit {
                source,
                mip,
                layout,
                filter,
                region,
            }) => {
                let image = source
                    .upgrade()
                    .filter(|i| i.live())
                    .ok_or(Error::StaleObject)?;
                let sample = sampling::Resolved {
                    image,
                    first: *mip,
                    count: 1,
                    layout: *layout,
                    settings: sampling::Settings::blit(*filter),
                };
                (Some(sample), Some(*region))
            }
            None => (None, None),
        };
        if let Some(sample) = &sample {
            let start = target.backing.offset + level.offset;
            let end = start + level.bytes;
            let r = sample.range()?;
            if Arc::ptr_eq(&target.backing.memory, &sample.image.backing.memory)
                && r.start < end
                && start < r.end
            {
                return Err(Error::InvalidRange);
            }
        }
        Ok(Some(Invocation {
            sample,
            blit,
            level,
            target,
            resolve_src: None,
            region: None,
            vertices,
            clear: self.clear,
        }))
    }
}

impl Invocation {
    pub(crate) fn sampled_levels(
        &self,
    ) -> Option<(&Arc<image::Binding>, std::ops::Range<u32>, vk::ImageLayout)> {
        self.sample
            .as_ref()
            .map(|s| (&s.image, s.first..s.first + s.count, s.layout))
    }
    pub(crate) fn sampled_access(&self) -> std::result::Result<Option<Access>, Error> {
        let Some(s) = &self.sample else {
            return Ok(None);
        };
        let id = Arc::as_ptr(&s.image.backing.memory) as u64;
        Ok(Some(Access {
            allocation: id,
            reservation: id,
            bytes: s.range()?,
            image: None,
            stage: if self.blit.is_some() {
                Stage::Transfer
            } else {
                Stage::Fragment
            },
            mode: Mode::Read,
            owner: Some(0),
        }))
    }
    pub(crate) fn belongs_to(&self, render: &Arc<Render>) -> bool {
        let same = |memory: &memory::Allocation| {
            memory
                .render
                .as_ref()
                .is_some_and(|r| Arc::ptr_eq(r, render))
        };
        same(&self.target.backing.memory)
            && self
                .sample
                .as_ref()
                .is_none_or(|s| same(&s.image.backing.memory))
            && self.vertices.as_ref().is_none_or(|v| same(&v.buffer))
            && self
                .resolve_src
                .as_ref()
                .is_none_or(|r| same(&r.backing.memory))
    }
    pub(crate) fn accesses(&self) -> (Option<Access>, Access) {
        let access = |memory: &Arc<memory::Allocation>, bytes, stage, mode| {
            let id = Arc::as_ptr(memory) as u64;
            Access {
                allocation: id,
                reservation: id,
                bytes,
                image: None,
                stage,
                mode,
                owner: Some(0),
            }
        };
        let stage = if self.region.is_some() || self.blit.is_some() {
            Stage::Transfer
        } else {
            Stage::ColorOutput
        };
        let src = self
            .vertices
            .as_ref()
            .and_then(|v| {
                let range = v.range(v.pipeline.stride)?;
                Some(access(&v.buffer, range, Stage::Vertex, Mode::Read))
            })
            .or_else(|| {
                self.resolve_src
                    .as_ref()
                    .map(|r| access(&r.backing.memory, r.range(), stage, Mode::Read))
            });
        let b = &self.target.backing;
        let written = match self.region {
            Some(r) => {
                let start = b.offset
                    + self.level.offset
                    + u64::from(r.dst[1]) * self.level.stride
                    + u64::from(r.dst[0]) * 4;
                let len =
                    u64::from(r.extent[1] - 1) * self.level.stride + u64::from(r.extent[0]) * 4;
                start..start + len
            }
            None => b.offset + self.level.offset..b.offset + self.level.offset + self.level.bytes,
        };
        (
            src,
            access(
                &b.memory,
                written,
                stage,
                if self.clear.is_some() || self.resolve_src.is_some() {
                    Mode::Write
                } else {
                    Mode::ReadWrite
                },
            ),
        )
    }
    pub(crate) fn start(&self) -> std::result::Result<(&'static g31_abi::Api, Token), Error> {
        let image = &self.target;
        let device = image
            .backing
            .memory
            .render
            .as_ref()
            .ok_or(Error::DeviceLost)?;
        if !self.belongs_to(device) {
            return Err(Error::ForeignFile);
        }
        let ops = table(device).ok_or(Error::DeviceLost)?;
        let dst = GraphicsTarget {
            target: image.backing.memory.bo,
            target_offset: image.backing.offset + self.level.offset,
            row_pitch: self.level.stride as u32,
            width: self.level.size[0],
            height: self.level.size[1],
            bgra: u32::from(image.format == vk::Format::B8G8R8A8_UNORM),
        };
        if let Some(source) = &self.resolve_src {
            let desc = |i: &image::Binding| GraphicsTarget {
                target: i.backing.memory.bo,
                target_offset: i.backing.offset,
                row_pitch: i.stride as u32,
                width: i.size[0],
                height: i.size[1],
                bgra: u32::from(i.format == vk::Format::B8G8R8A8_UNORM),
            };
            // SAFETY: both checked image bindings are held from submission
            // through the final fence. The temporary records are copied now.
            let fence = unsafe {
                match &self.region {
                    Some(r) => (ops.resolve_region4)(device.device, &desc(source), &dst, r),
                    None => (ops.resolve4)(device.device, &desc(source), &dst),
                }
            };
            return if fence.is_null() {
                Err(Error::DeviceLost)
            } else {
                Ok((device.api, fence))
            };
        }
        let clear = self.clear.map(u32::to_le_bytes);
        let mut info = GraphicsDraw {
            vertices: ptr::null_mut(),
            vertex_offset: 0,
            vertex_stride: 0,
            vertex_count: 0,
            target: image.backing.memory.bo,
            target_offset: dst.target_offset,
            row_pitch: dst.row_pitch,
            width: dst.width,
            height: dst.height,
            bgra: dst.bgra,
            clear: clear.as_ref().map_or(ptr::null(), |v| v.as_ptr()),
        };
        let mut program = ptr::null_mut();
        if let Some(v) = &self.vertices {
            info.vertices = v.buffer.bo;
            info.vertex_count = v.count;
            info.vertex_offset = v.offset;
            info.vertex_stride = match v.fetch {
                Fetch::Direct => v.pipeline.stride,
                Fetch::Prepared => 8,
                Fetch::Boundary(_) => return Err(Error::InvalidRange),
            };
            program = v.pipeline.program.raw;
        }
        // SAFETY: handles and immutable program stay live through retirement.
        // The optional clear array is borrowed only for this call.
        let fence = unsafe {
            if let Some(values) = self.vertices.as_ref().and_then(|v| v.parameters.as_ref()) {
                let draw_ops = device.api.graphics_parameters().ok_or(Error::DeviceLost)?;
                let mut levels = [g31_abi::GraphicsMip::default(); 15];
                let sampling = self
                    .sample
                    .as_ref()
                    .map(|s| {
                        s.descriptor(
                            &mut levels,
                            values.samples,
                            values.sample_mask,
                            values.alpha_to_coverage,
                        )
                    })
                    .transpose()?;
                (draw_ops.submit_draw)(
                    device.device,
                    program,
                    &info,
                    values,
                    sampling.as_ref().map_or(ptr::null(), ptr::from_ref),
                )
            } else if let Some(source) = &self.sample {
                let mut levels = [g31_abi::GraphicsMip::default(); 15];
                let (mask, alpha) = self.vertices.as_ref().map_or((1, 0), |v| {
                    (v.pipeline.mask, u32::from(v.pipeline.alpha_to_coverage))
                });
                let s = source.descriptor(&mut levels, image.samples.as_raw(), mask, alpha)?;
                match &self.blit {
                    Some(region) => (ops.blit_sampled)(device.device, &s, &dst, region),
                    None => (ops.submit_sampled)(device.device, program, &info, &s),
                }
            } else if image.samples == vk::SampleCountFlags::TYPE_4 {
                let (mask, alpha) = self.vertices.as_ref().map_or((15, 0), |v| {
                    (v.pipeline.mask, u32::from(v.pipeline.alpha_to_coverage))
                });
                (ops.submit4)(device.device, program, &info, mask, alpha)
            } else {
                (ops.submit)(device.device, program, &info)
            }
        };
        if fence.is_null() {
            return Err(Error::DeviceLost);
        }
        Ok((device.api, fence))
    }
}

fn viewport(v: &vk::Viewport) -> Result<[u32; 2]> {
    if v.x != 0.
        || v.y != 0.
        || v.min_depth != 0.
        || v.max_depth != 1.
        || [v.width, v.height]
            .iter()
            .any(|x| !(1.0..=16384.0).contains(x) || x.fract() != 0.)
    {
        return Err(UNSUPPORTED);
    }
    Ok([v.width as u32, v.height as u32])
}
fn scissor(r: &vk::Rect2D) -> Result<[u32; 2]> {
    if r.offset.x != 0 || r.offset.y != 0 {
        return Err(UNSUPPORTED);
    }
    Ok([r.extent.width, r.extent.height])
}
unsafe extern "system" fn set_viewport(
    cmd: vk::CommandBuffer,
    first: u32,
    count: u32,
    values: *const vk::Viewport,
) {
    unsafe {
        command::record_graphics(cmd, |_, s, _| {
            if first != 0 || count != 1 {
                return Err(UNSUPPORTED);
            }
            s.viewport = Some(viewport(&items(values, 1)?[0])?);
            Ok(())
        })
    }
}
unsafe extern "system" fn set_scissor(
    cmd: vk::CommandBuffer,
    first: u32,
    count: u32,
    values: *const vk::Rect2D,
) {
    unsafe {
        command::record_graphics(cmd, |_, s, _| {
            if first != 0 || count != 1 {
                return Err(UNSUPPORTED);
            }
            s.scissor = Some(scissor(&items(values, 1)?[0])?);
            Ok(())
        })
    }
}
unsafe extern "system" fn bind(
    cmd: vk::CommandBuffer,
    first: u32,
    n: u32,
    buffers: *const vk::Buffer,
    offsets: *const u64,
) {
    unsafe {
        command::record_graphics(cmd, |_, state, _| {
            if first != 0 || n != 1 {
                return Err(UNSUPPORTED);
            }
            let buf = items(buffers, 1)?[0].get()?;
            let start = items(offsets, 1)?[0];
            let b = buf.backing(cmd.get()?.device, vk::BufferUsageFlags::VERTEX_BUFFER)?;
            if start >= buf.size {
                return Err(INVALID);
            }
            state.input = Some(Input {
                binding: Arc::downgrade(b),
                offset: b.offset + start,
                end: b.offset + buf.size,
            });
            Ok(())
        })
    }
}
unsafe extern "system" fn draw(
    cmd: vk::CommandBuffer,
    count: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) {
    unsafe {
        command::record_graphics(cmd, |stream, state, scope| {
            let scope = scope.ok_or(INVALID)?;
            let p = state.pipeline.upgrade().ok_or(INVALID)?;
            if p.dynamic != scope.dynamic
                || p.format != scope.target.format
                || p.samples != scope.target.samples
            {
                return Err(INVALID);
            }
            if p.viewport.or(state.viewport) != Some(scope.target.size)
                || p.scissor.or(state.scissor) != Some(scope.target.size)
            {
                return Err(UNSUPPORTED);
            }
            if instances == 0 || count < 3 {
                return Ok(());
            }
            let bound = p
                .sampled
                .map(|idx| {
                    state
                        .sets
                        .get(idx)
                        .and_then(Option::as_ref)
                        .filter(|bound| bound.valid_for(&p.layout, idx))
                        .cloned()
                        .ok_or(INVALID)
                })
                .transpose()?;
            let input = state.input.as_ref().ok_or(INVALID)?;
            let count = count / 3 * 3;
            let stride = u64::from(p.stride);
            let start = input.offset + u64::from(p.offset) + u64::from(first) * stride;
            let (count, tail) = robust::split(start, input.end, p.stride, count, p.layout.robust)?;
            // The simple vertex shader has no side effects. If no sample is
            // writable the load clear still belongs to the scope's next draw.
            if p.mask == 0 {
                return Ok(());
            }
            // Each preserved sample needs two internal restore triangles.
            let per_batch = 3 * (1024 - 2 * p.samples.as_raw());
            let batches = count.div_ceil(per_batch) + u32::from(tail.is_some());
            if u64::from(batches) * u64::from(instances) > queue::MAX_OPS as u64 {
                return Err(OOM);
            }
            // Capture the logical command once, before splitting it into
            // physical batches or replacing an incomplete final triangle.
            let parameters = matches!(p.program.profile, cache::Profile::DrawParameters).then_some(
                g31_abi::DrawValues {
                    base_vertex: first,
                    base_instance: first_instance,
                    draw_index: 0,
                    samples: p.samples.as_raw(),
                    sample_mask: p.mask,
                    alpha_to_coverage: p.alpha_to_coverage.into(),
                },
            );
            let mut emit = |at, n, fetch| {
                let vertices = Vertices {
                    fetch,
                    parameters,
                    buffer: input.binding.clone(),
                    pipeline: state.pipeline.clone(),
                    offset: at,
                    count: n,
                };
                stream
                    .graphics(Recorded {
                        texture: bound.clone().map(Texture::Set),
                        target_mip: 0,
                        target: Reference::Attachment(scope.capture()),
                        resolve_src: None,
                        region: None,
                        clear: scope.clear.take(),
                        vertices: Some(vertices),
                    })
                    .map_err(error)
            };
            // The current pipeline has per-vertex input only. Each
            // instance replays the same geometry and original BaseInstance.
            for _ in 0..instances {
                let mut at = start;
                let mut left = count;
                while left > 0 {
                    let n = left.min(per_batch);
                    emit(at, n, Fetch::Direct)?;
                    at += u64::from(n) * stride;
                    left -= n;
                }
                if let Some(n) = tail {
                    emit(at, 3, Fetch::Boundary(n))?;
                }
            }
            Ok(())
        })
    }
}
pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    if let Some(ptr) = blit::lookup(name) {
        return Some(ptr);
    }
    match name {
        b"vkCreateGraphicsPipelines" => {
            entry!(compile::create_graphics, vk::PFN_vkCreateGraphicsPipelines)
        }
        b"vkCmdBindVertexBuffers" => entry!(bind, vk::PFN_vkCmdBindVertexBuffers),
        b"vkCmdSetViewport" => entry!(set_viewport, vk::PFN_vkCmdSetViewport),
        b"vkCmdSetScissor" => entry!(set_scissor, vk::PFN_vkCmdSetScissor),
        b"vkCmdDraw" => entry!(draw, vk::PFN_vkCmdDraw),
        _ => None,
    }
}
