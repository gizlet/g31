//! The Vulkan vertex and fragment stages go to the core as SPIR-V. Every
//! draw snapshots its dynamic state, buffer offsets and attachment identity.
//! Only accepted submissions hold strong references to device allocations.
mod blit;
mod compile;
mod draw;
mod indexed;
mod indirect;
pub(crate) use indexed::Gather;
mod robust;
pub(crate) mod vk_fast;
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

pub(crate) fn msaa_support(render: &Render) -> bool {
    // SAFETY: the root table is immutable and the accessor checks the entire
    // Vulkan prefix and the new feature before touching the appended callback.
    unsafe { render.api.graphics_vk_msaa().is_some() }
}

pub(crate) fn volume_support(render: &Render) -> bool {
    render.api.header.supports(
        g31_abi::MAJOR,
        g31_abi::MINOR,
        g31_abi::API_BYTES,
        g31_abi::GRAPHICS_VK_FEATURES | g31_abi::GRAPHICS_VK_VOLUME,
    )
}

/// Advertise D16 attachments only with the complete native depth callback.
pub(crate) fn d16_support(render: &Render) -> bool {
    // SAFETY: the immutable root accessor validates every required prefix.
    !render.device.is_null() && unsafe { render.api.graphics_vk_depth_clear().is_some() }
}

/// Whether draws can count the samples that pass.
pub(crate) fn counts_samples(render: &Render) -> bool {
    // SAFETY: the immutable root accessor validates every required prefix.
    !render.device.is_null() && unsafe { render.api.graphics_vk_count().is_some() }
}

pub(crate) fn input_attachments(render: &Render) -> bool {
    vk_table(render).is_some()
        && render.api.header.supports(
            g31_abi::MAJOR,
            g31_abi::MINOR,
            g31_abi::API_BYTES,
            g31_abi::GRAPHICS_VK_INPUT,
        )
}

/// General compute shaders.
pub(crate) fn kernels(render: &Render) -> Option<&'static g31_abi::GraphicsVkKernels> {
    if render.device.is_null() {
        return None;
    }
    // SAFETY: as for `vk_table`.
    unsafe { render.api.graphics_vk_kernels() }
}

/// What the core has for images with compressed depths.
pub(crate) fn steps_table(render: &Render) -> Option<&'static g31_abi::GraphicsVkSteps> {
    // SAFETY: as for `vk_table`.
    unsafe { render.api.graphics_vk_steps() }
}

/// What the core needs for memory that the CPU reads through its caches, if there is such memory.
pub(crate) fn cached_memory(render: &Render) -> Option<&'static g31_abi::GraphicsVkSteps> {
    if render.device.is_null() {
        return None;
    }
    // SAFETY: as for `vk_table`, and the device is live.
    unsafe {
        let steps = render.api.graphics_vk_steps()?;
        (steps.has_cached_memory)(render.device).then_some(steps)
    }
}

/// The general shaders and passes, which need everything up to the newest table.
pub(crate) fn vk_table(render: &Render) -> Option<&'static g31_abi::GraphicsVk> {
    if render.device.is_null() {
        return None;
    }
    // SAFETY: a matching core retains its immutable ABI for process life.
    unsafe {
        render.api.graphics_vk_steps()?;
        render.api.graphics_vk()
    }
}

/// The functions of the core for general passes.
#[derive(Clone, Copy)]
pub(crate) struct Tables {
    pub vk: &'static g31_abi::GraphicsVk,
    pub steps: &'static g31_abi::GraphicsVkSteps,
}

impl Tables {
    pub fn of(render: &Render) -> Option<Self> {
        Some(Self {
            vk: vk_table(render)?,
            // SAFETY: as for `vk_table`.
            steps: unsafe { render.api.graphics_vk_steps() }?,
        })
    }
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
    dynamic_stride: bool,
    offset: u32,
    viewport: Option<[u32; 2]>,
    scissor: Option<[u32; 4]>,
}

/// The push constants of the graphics stages.
pub(super) struct Push {
    bytes: [u8; Self::ROOM],
    /// How often they have changed.
    changes: u64,
}

impl Default for Push {
    fn default() -> Self {
        Self {
            bytes: [0; Self::ROOM],
            changes: 0,
        }
    }
}

impl Push {
    /// Shaders read whole vectors.
    const VECTOR: usize = 16;
    const ROOM: usize = pipeline::MAX_PUSH.next_multiple_of(Self::VECTOR);

    pub(super) fn write(&mut self, start: usize, values: &[u8]) {
        let bytes = &mut self.bytes[start..start + values.len()];
        if *bytes != *values {
            bytes.copy_from_slice(values);
            self.changes += 1;
        }
    }

    fn clear(&mut self) {
        if std::mem::take(&mut self.changes) != 0 {
            self.bytes = [0; Self::ROOM];
        }
    }

    /// How many bytes from the start the shaders can read with this layout.
    fn reach(layout: &pipeline::PipelineLayout) -> usize {
        let words = 64 - layout.graphics_push.leading_zeros() as usize;
        (4 * words).next_multiple_of(Self::VECTOR)
    }

    fn bytes(&self, count: usize) -> &[u8] {
        &self.bytes[..count]
    }

    fn changes(&self) -> u64 {
        self.changes
    }
}

#[derive(Default)]
pub(super) struct State {
    pub(super) push: Push,
    /// What else has changed how often.
    pub(super) changes: vk_fast::Changes,
    pipeline: Weak<Pipeline>,
    pub(super) vk_pipeline: Weak<vk_fast::VkPipeline>,
    pub(super) sets: [Option<binding::Bound>; pipeline::MAX_SETS],
    input: Option<Input>,
    pub(super) inputs: [Option<Input>; g31_abi::vk::MAX_VERTEX_INPUTS],
    dynamic_stride: Option<u32>,
    index: Option<(Input, u32)>,
    viewport: Option<[u32; 2]>,
    pub(super) vk_viewport: Option<([f32; 4], [f32; 2])>,
    scissor: Option<[u32; 4]>,
    pub(super) dyn_blend_constants: Option<[f32; 4]>,
    /// The constant factor, the slope factor and the limit.
    pub(super) dyn_depth_bias: Option<[f32; 3]>,
    pub(super) dyn_line_width: Option<f32>,
    pub(super) dyn_stencil_compare_mask: [Option<u8>; 2],
    pub(super) dyn_stencil_write_mask: [Option<u8>; 2],
    pub(super) dyn_stencil_reference: [Option<u8>; 2],
    /// The query that counts the samples of the next draws.
    pub(super) query: Option<query::samples::Active>,
}
impl State {
    /// Forget everything.
    pub(super) fn clear(&mut self) {
        let Self {
            push,
            changes,
            pipeline,
            vk_pipeline,
            sets,
            input,
            inputs,
            dynamic_stride,
            index,
            viewport,
            vk_viewport,
            scissor,
            dyn_blend_constants,
            dyn_depth_bias,
            dyn_line_width,
            dyn_stencil_compare_mask,
            dyn_stencil_write_mask,
            dyn_stencil_reference,
            query,
        } = self;
        push.clear();
        *changes = vk_fast::Changes::default();
        (*pipeline, *vk_pipeline) = (Weak::new(), Weak::new());
        sets.iter_mut().for_each(|set| *set = None);
        inputs.iter_mut().for_each(|input| *input = None);
        (*input, *index, *query) = (None, None, None);
        (*dynamic_stride, *viewport, *vk_viewport, *scissor) = (None, None, None, None);
        (*dyn_blend_constants, *dyn_depth_bias, *dyn_line_width) = (None, None, None);
        (*dyn_stencil_compare_mask, *dyn_stencil_write_mask) = ([None; 2], [None; 2]);
        *dyn_stencil_reference = [None; 2];
    }

    pub(super) fn bind(&mut self, pipeline: &Arc<Pipeline>) {
        self.pipeline = Arc::downgrade(pipeline);
        self.vk_pipeline = Weak::new();
        if !pipeline.dynamic_stride {
            self.dynamic_stride = None;
        }
        if pipeline.viewport.is_some() {
            self.viewport = None
        }
        if pipeline.scissor.is_some() {
            self.scissor = None
        }
    }

    pub(super) fn bind_vk(&mut self, pipeline: &Arc<vk_fast::VkPipeline>) {
        // Programs often bind the same one again.
        if !std::ptr::eq(self.vk_pipeline.as_ptr(), Arc::as_ptr(pipeline)) {
            self.changes.state += 1;
            self.vk_pipeline = Arc::downgrade(pipeline);
            self.pipeline = Weak::new();
        }
    }

    fn stride(&self, pipeline: &Pipeline) -> Result<u32> {
        match (pipeline.dynamic_stride, self.dynamic_stride) {
            (false, None) => Ok(pipeline.stride),
            (true, Some(value)) => {
                // The profile fetches a single R32G32_SFLOAT attribute.
                // VUID-vkCmdBindVertexBuffers2-pStrides-06209 permits zero.
                if value != 0 && value < pipeline.offset + 8 {
                    return Err(INVALID);
                }
                if !value.is_multiple_of(4) {
                    return Err(UNSUPPORTED);
                }
                Ok(value)
            }
            // A dynamic pipeline needs a setter. A static pipeline must
            // be rebound after the corresponding setter (draw 08608).
            _ => Err(INVALID),
        }
    }
}
pub(super) struct Input {
    binding: Weak<memory::Backing>,
    offset: u64,
    end: u64,
}
impl Input {
    /// Whether it is this part of a buffer.
    fn is(&self, binding: *const memory::Backing, offset: u64, end: u64) -> bool {
        std::ptr::eq(self.binding.as_ptr(), binding) && (self.offset, self.end) == (offset, end)
    }
}
struct Vertices<M, P> {
    indices: Option<indexed::Source<M>>,
    indirect: Option<Box<indirect::Batch<M>>>,
    fetch: Fetch,
    parameters: Option<g31_abi::DrawValues>,
    stride: u32,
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
        filter: vk::Filter,
        region: g31_abi::GraphicsBlit,
    },
}
#[derive(Clone, Copy)]
enum Region {
    Resolve(GraphicsRegion),
    // Distinct usage and access scopes from vkCmdResolveImage.
    AttachmentResolve(GraphicsRegion),
    Scissor([u32; 4]),
    Clear(g31_abi::AttachmentClear),
}

pub(crate) struct Recorded {
    texture: Option<Texture>,
    target_mip: u32,
    target: Reference,
    resolve_src: Option<Reference>,
    region: Option<Region>,
    clear: Option<u32>,
    vertices: Option<Vertices<Weak<memory::Backing>, Weak<Pipeline>>>,
}
pub(crate) struct Invocation {
    sample: Option<sampling::Resolved>,
    blit: Option<g31_abi::GraphicsBlit>,
    level: image::Level,
    target: Arc<image::Binding>,
    resolve_src: Option<Arc<image::Binding>>,
    region: Option<Region>,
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
        || read.afbc()
        || (target.afbc()
            && region.is_some_and(|r| r.extent != read.size || r.extent != level.size))
    {
        return false;
    }
    if Arc::ptr_eq(&read.backing.memory, &target.backing.memory) {
        if target.afbc() {
            // AFBC storage layout belongs to the whole underlying BO.
            return false;
        }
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
    pub(super) fn attachment_clear(
        scope: &rendering::Scope,
        clear: g31_abi::AttachmentClear,
    ) -> Result<Self> {
        Ok(Self {
            region: Some(Region::Clear(clear)),
            ..Self::finish(scope)?
        })
    }

    pub(super) fn finish(scope: &rendering::Scope) -> Result<Self> {
        Ok(Self {
            texture: None,
            target_mip: 0,
            target: Reference::Attachment(scope.capture()?),
            resolve_src: None,
            region: None,
            clear: scope.clear,
            vertices: None,
        })
    }
    pub(super) fn resolve_color(
        source: rendering::Target,
        target: rendering::Target,
        area: Option<[u32; 4]>,
    ) -> Self {
        Self {
            texture: None,
            target_mip: 0,
            target: Reference::Attachment(target),
            resolve_src: Some(Reference::Attachment(source)),
            region: area.map(|[x, y, w, h]| {
                Region::AttachmentResolve(GraphicsRegion {
                    src: [x, y],
                    dst: [x, y],
                    extent: [w, h],
                })
            }),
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
            region: Some(Region::Resolve(region)),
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
            let region = match self.region {
                Some(Region::Resolve(r)) => Some(r),
                Some(Region::AttachmentResolve(r))
                    if self.target_mip == 0
                        && !target.afbc()
                        && r.src == r.dst
                        && g31_abi::rect_fits(
                            [r.src[0], r.src[1], r.extent[0], r.extent[1]],
                            level.size,
                        ) =>
                {
                    None
                }
                None => None,
                _ => return Err(Error::InvalidRange),
            };
            if !resolve_fits_mip(&read, &target, region, self.target_mip) {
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
        if let Some(Region::Clear(op)) = self.region
            && (op.samples != target.samples.as_raw() || !op.fits(level.size))
        {
            return Err(Error::InvalidRange);
        }
        if let Some(Region::Scissor(rect)) = self.region
            && (!g31_abi::rect_fits(rect, level.size)
                || self.vertices.as_ref().is_none_or(|v| v.indirect.is_some()))
        {
            return Err(Error::InvalidRange);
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
                    && let Some(range) = v.range()
                {
                    // Only the bytes read by the draw (or boundary copy)
                    // must be disjoint from all planes of this target mip.
                    let dst = target.backing.offset + level.offset;
                    if range.start < dst + level.bytes && dst < range.end {
                        return Err(Error::InvalidRange);
                    }
                }
                Some(Vertices {
                    indices: v
                        .indices
                        .as_ref()
                        .map(|s| s.resolve(&target, level))
                        .transpose()?,
                    indirect: v
                        .indirect
                        .as_deref()
                        .map(|batch| batch.resolve(&target, level))
                        .transpose()?,
                    fetch: v.fetch,
                    parameters: v.parameters,
                    stride: v.stride,
                    buffer: binding.memory.clone(),
                    pipeline,
                    offset: v.offset,
                    count: v.count,
                })
            }
            None if self.clear.is_none() && self.texture.is_none() && self.region.is_none() => {
                return Ok(None);
            }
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
            region: self.region,
            vertices,
            clear: self.clear,
        }))
    }
}

impl Invocation {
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
            && self.vertices.as_ref().is_none_or(|v| {
                same(&v.buffer) && v.indirect.as_ref().is_none_or(|i| i.belongs_to(render))
            })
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
        let stage = if matches!(self.region, Some(Region::Resolve(_))) || self.blit.is_some() {
            Stage::Transfer
        } else {
            Stage::ColorOutput
        };
        let src = self
            .vertices
            .as_ref()
            .and_then(|v| {
                let range = v.range()?;
                Some(access(&v.buffer, range, Stage::Vertex, Mode::Read))
            })
            .or_else(|| {
                self.resolve_src
                    .as_ref()
                    .map(|r| access(&r.backing.memory, r.range(), stage, Mode::Read))
            });
        let b = &self.target.backing;
        let written = match self.region {
            _ if self.target.afbc() => self.target.range(),
            Some(Region::Resolve(r) | Region::AttachmentResolve(r)) => {
                let start = b.offset
                    + self.level.offset
                    + u64::from(r.dst[1]) * self.level.stride
                    + u64::from(r.dst[0]) * 4;
                let len =
                    u64::from(r.extent[1] - 1) * self.level.stride + u64::from(r.extent[0]) * 4;
                start..start + len
            }
            // A scissored clear restores and writes back the complete image.
            _ => b.offset + self.level.offset..b.offset + self.level.offset + self.level.bytes,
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
        if let Some(Region::Clear(op)) = self.region {
            // SAFETY: the checked table outlives the invocation. The
            // captured target remains pinned until the returned fence.
            let fence = unsafe {
                let table = device.api.graphics_clear().ok_or(Error::DeviceLost)?;
                (table.clear_attachment)(device.device, &dst, &op)
            };
            return if fence.is_null() {
                Err(Error::DeviceLost)
            } else {
                Ok((device.api, fence))
            };
        }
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
                    Some(Region::Resolve(r) | Region::AttachmentResolve(r)) => {
                        (ops.resolve_region4)(device.device, &desc(source), &dst, r)
                    }
                    Some(Region::Clear(_) | Region::Scissor(_)) => return Err(Error::InvalidRange),
                    None => (ops.resolve4)(device.device, &desc(source), &dst),
                }
            };
            return if fence.is_null() {
                Err(Error::DeviceLost)
            } else {
                // Invalidate cached sampled views when a resolve ring wraps.
                image.written();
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
            if v.indices.is_some() {
                return Err(Error::InvalidRange);
            }
            info.vertices = v.buffer.bo;
            info.vertex_count = v.count;
            info.vertex_offset = v.offset;
            info.vertex_stride = match v.fetch {
                Fetch::Direct => v.stride,
                Fetch::Prepared => 8,
                Fetch::Boundary(_) => return Err(Error::InvalidRange),
            };
            program = v.pipeline.program.raw;
        }
        // SAFETY: handles and immutable program stay live through retirement.
        // The optional clear array is borrowed only for this call.
        let fence = unsafe {
            if let Some(v) = self.vertices.as_ref()
                && let Some(batch) = v.indirect.as_ref()
            {
                let cmd = batch.command(&v.pipeline);
                if let Some((count_buffer, count_offset)) = batch.counter() {
                    let ops = device.api.graphics_count().ok_or(Error::DeviceLost)?;
                    let request = g31_abi::CountDraw {
                        base: cmd,
                        count_buffer,
                        count_offset,
                    };
                    (ops.submit_count)(device.device, program, &info, &request, ptr::null())
                } else {
                    let ops = device.api.graphics_indirect().ok_or(Error::DeviceLost)?;
                    (ops.submit_indirect)(device.device, program, &info, &cmd, ptr::null())
                }
            } else if let Some(Region::Scissor(rect)) = self.region {
                let pipeline = &self.vertices.as_ref().ok_or(Error::InvalidRange)?.pipeline;
                let ops = device.api.graphics_scissor().ok_or(Error::DeviceLost)?;
                let values = self.vertices.as_ref().and_then(|v| v.parameters).unwrap_or(
                    g31_abi::DrawValues {
                        samples: image.samples.as_raw(),
                        sample_mask: pipeline.mask,
                        alpha_to_coverage: pipeline.alpha_to_coverage.into(),
                        ..Default::default()
                    },
                );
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
                let clip = g31_abi::ScissoredDraw { values, rect };
                (ops.submit_scissored)(
                    device.device,
                    program,
                    &info,
                    &clip,
                    sampling.as_ref().map_or(ptr::null(), ptr::from_ref),
                )
            } else if let Some(values) = self.vertices.as_ref().and_then(|v| v.parameters.as_ref())
            {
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
pub(super) fn scissor(r: &vk::Rect2D) -> Result<[u32; 4]> {
    let rect = [
        u32::try_from(r.offset.x).map_err(|_| INVALID)?,
        u32::try_from(r.offset.y).map_err(|_| INVALID)?,
        r.extent.width,
        r.extent.height,
    ];
    if (0..2).any(|i| rect[i + 2] > i32::MAX as u32 - rect[i]) {
        return Err(INVALID);
    }
    Ok(rect)
}
unsafe extern "system" fn set_viewport(
    cmd: vk::CommandBuffer,
    first: u32,
    count: u32,
    values: *const vk::Viewport,
) {
    unsafe {
        command::record_draw(cmd, |_, s, _| {
            if first != 0 || count != 1 {
                return Err(UNSUPPORTED);
            }
            let v = &items(values, 1)?[0];
            if cmd.get()?.device.get()?.vk_fast {
                if !v.x.is_finite()
                    || !v.y.is_finite()
                    || !v.width.is_finite()
                    || !v.height.is_finite()
                    || v.width <= 0.0
                    || v.height <= 0.0
                    || !(0.0..=1.0).contains(&v.min_depth)
                    || !(0.0..=1.0).contains(&v.max_depth)
                {
                    return Err(UNSUPPORTED);
                }
                let new = ([v.x, v.y, v.width, v.height], [v.min_depth, v.max_depth]);
                s.changes.number(&mut s.vk_viewport, Some(new));
                s.viewport = viewport(v).ok();
            } else {
                s.viewport = Some(viewport(v)?);
            }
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
        command::record_draw(cmd, |_, s, _| {
            if first != 0 || count != 1 {
                return Err(UNSUPPORTED);
            }
            let new = scissor(&items(values, 1)?[0])?;
            s.changes.number(&mut s.scissor, Some(new));
            Ok(())
        })
    }
}
unsafe extern "system" fn set_blend_constants(cmd: vk::CommandBuffer, constants: *const [f32; 4]) {
    unsafe {
        command::record_draw(cmd, |_, s, _| {
            let new = items(constants, 1)?[0];
            s.changes.number(&mut s.dyn_blend_constants, Some(new));
            Ok(())
        })
    }
}
unsafe extern "system" fn set_depth_bias(
    cmd: vk::CommandBuffer,
    constant: f32,
    clamp: f32,
    slope: f32,
) {
    unsafe {
        command::record_draw(cmd, |_, s, _| {
            let new = [constant, slope, clamp];
            s.changes.number(&mut s.dyn_depth_bias, Some(new));
            Ok(())
        })
    }
}
unsafe extern "system" fn set_line_width(cmd: vk::CommandBuffer, width: f32) {
    unsafe {
        command::record_draw(cmd, |_, s, _| {
            s.changes.number(&mut s.dyn_line_width, Some(width));
            Ok(())
        })
    }
}
/// No pipeline can ask for that test.
unsafe extern "system" fn set_depth_bounds(cmd: vk::CommandBuffer, _: f32, _: f32) {
    unsafe { command::record_draw(cmd, |_, _, _| Ok(())) }
}
fn apply_stencil_face(
    changes: &mut vk_fast::Changes,
    old: &mut [Option<u8>; 2],
    face: vk::StencilFaceFlags,
    value: u32,
) -> Result {
    let sides = [vk::StencilFaceFlags::FRONT, vk::StencilFaceFlags::BACK];
    if face.is_empty() || !(sides[0] | sides[1]).contains(face) {
        return Err(INVALID);
    }
    for (old, side) in old.iter_mut().zip(sides) {
        if face.contains(side) {
            changes.number(old, Some(value as u8));
        }
    }
    Ok(())
}
unsafe extern "system" fn set_stencil_compare_mask(
    cmd: vk::CommandBuffer,
    face: vk::StencilFaceFlags,
    compare_mask: u32,
) {
    unsafe {
        command::record_draw(cmd, |_, s, _| {
            let old = &mut s.dyn_stencil_compare_mask;
            apply_stencil_face(&mut s.changes, old, face, compare_mask)
        })
    }
}
unsafe extern "system" fn set_stencil_write_mask(
    cmd: vk::CommandBuffer,
    face: vk::StencilFaceFlags,
    write_mask: u32,
) {
    unsafe {
        command::record_draw(cmd, |_, s, _| {
            let old = &mut s.dyn_stencil_write_mask;
            apply_stencil_face(&mut s.changes, old, face, write_mask)
        })
    }
}
unsafe extern "system" fn set_stencil_reference(
    cmd: vk::CommandBuffer,
    face: vk::StencilFaceFlags,
    reference: u32,
) {
    unsafe {
        command::record_draw(cmd, |_, s, _| {
            let old = &mut s.dyn_stencil_reference;
            apply_stencil_face(&mut s.changes, old, face, reference)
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
    unsafe { bind2(cmd, first, n, buffers, offsets, ptr::null(), ptr::null()) }
}

// The binding and optional dynamic stride have independent lifetimes.
// All input arrays are borrowed only through this recording call.
unsafe extern "system" fn bind2(
    cmd: vk::CommandBuffer,
    first: u32,
    n: u32,
    buffers: *const vk::Buffer,
    offsets: *const u64,
    sizes: *const u64,
    strides: *const u64,
) {
    unsafe {
        command::record_draw(cmd, |_, state, _| {
            let vk_fast = cmd.get()?.device.get()?.vk_fast;
            if !vk_fast && (first != 0 || n > 1) {
                return Err(UNSUPPORTED);
            }
            if vk_fast
                && first
                    .checked_add(n)
                    .is_none_or(|e| e as usize > g31_abi::vk::MAX_VERTEX_INPUTS)
            {
                return Err(UNSUPPORTED);
            }
            if n == 0 {
                return if sizes.is_null() && strides.is_null() {
                    Ok(())
                } else {
                    Err(INVALID)
                };
            }
            let bufs = items(buffers, n)?;
            let offs = items(offsets, n)?;
            let szs = if sizes.is_null() {
                None
            } else {
                Some(items(sizes, n)?)
            };
            let strs = if strides.is_null() {
                None
            } else {
                Some(items(strides, n)?)
            };
            let device = cmd.get()?.device;
            for i in 0..n as usize {
                let slot = first as usize + i;
                let buf = bufs[i].get()?;
                let start = offs[i];
                let backing = buf.backing(device, vk::BufferUsageFlags::VERTEX_BUFFER)?;
                if start >= buf.size {
                    return Err(INVALID);
                }
                let size = szs.map_or(vk::WHOLE_SIZE, |s| s[i]);
                let available = buf.size - start;
                let bytes = if size == vk::WHOLE_SIZE {
                    available
                } else if size <= available {
                    size
                } else {
                    return Err(INVALID);
                };
                let offset = backing.offset.checked_add(start).ok_or(INVALID)?;
                let end = offset.checked_add(bytes).ok_or(INVALID)?;
                if let Some(st) = strs {
                    let stride = st[i];
                    if stride > 2048 {
                        return Err(INVALID);
                    }
                    if slot == 0 {
                        state.dynamic_stride = Some(stride as u32);
                    }
                }
                // Programs often bind the same buffer again.
                let old = state.inputs.get(slot).and_then(Option::as_ref);
                if old.is_some_and(|old| old.is(Arc::as_ptr(backing), offset, end)) {
                    continue;
                }
                state.changes.state += 1;
                let inp = Input {
                    binding: Arc::downgrade(backing),
                    offset,
                    end,
                };
                if slot == 0 {
                    state.input = Some(Input {
                        binding: inp.binding.clone(),
                        offset: inp.offset,
                        end: inp.end,
                    });
                }
                if slot < g31_abi::vk::MAX_VERTEX_INPUTS {
                    state.inputs[slot] = Some(inp);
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
        b"vkCmdBindVertexBuffers2" => entry!(bind2, vk::PFN_vkCmdBindVertexBuffers2),
        b"vkCmdSetViewport" => entry!(set_viewport, vk::PFN_vkCmdSetViewport),
        b"vkCmdSetScissor" => entry!(set_scissor, vk::PFN_vkCmdSetScissor),
        b"vkCmdSetBlendConstants" => {
            entry!(set_blend_constants, vk::PFN_vkCmdSetBlendConstants)
        }
        b"vkCmdSetDepthBias" => entry!(set_depth_bias, vk::PFN_vkCmdSetDepthBias),
        b"vkCmdSetLineWidth" => entry!(set_line_width, vk::PFN_vkCmdSetLineWidth),
        b"vkCmdSetDepthBounds" => entry!(set_depth_bounds, vk::PFN_vkCmdSetDepthBounds),
        b"vkCmdSetStencilCompareMask" => {
            entry!(set_stencil_compare_mask, vk::PFN_vkCmdSetStencilCompareMask)
        }
        b"vkCmdSetStencilWriteMask" => {
            entry!(set_stencil_write_mask, vk::PFN_vkCmdSetStencilWriteMask)
        }
        b"vkCmdSetStencilReference" => {
            entry!(set_stencil_reference, vk::PFN_vkCmdSetStencilReference)
        }
        b"vkCmdDraw" => entry!(draw::draw, vk::PFN_vkCmdDraw),
        b"vkCmdDrawIndirectCount" => {
            entry!(indirect::counted::<false>, vk::PFN_vkCmdDrawIndirectCount)
        }
        b"vkCmdDrawIndexedIndirectCount" => entry!(
            indirect::counted::<true>,
            vk::PFN_vkCmdDrawIndexedIndirectCount
        ),
        b"vkCmdDrawIndirect" => entry!(indirect::record::<false>, vk::PFN_vkCmdDrawIndirect),
        b"vkCmdDrawIndexedIndirect" => {
            entry!(indirect::record::<true>, vk::PFN_vkCmdDrawIndexedIndirect)
        }
        b"vkCmdBindIndexBuffer" => entry!(indexed::bind, vk::PFN_vkCmdBindIndexBuffer),
        b"vkCmdDrawIndexed" => entry!(draw::draw_indexed, vk::PFN_vkCmdDrawIndexed),
        _ => None,
    }
}
