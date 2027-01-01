//! Linear transfer images use the same BO allocations as buffers. Row pitch
//! and binding alignment are explicit. A subresource offset is relative to
//! the start of the image, never the start of its DeviceMemory.
//! Optimal color and depth attachments are opaque to the application. Each 4x
//! image reserves four full, independently padded G31 sample planes.
//! Single-sample optimal images are stored in mip order with a 64-byte
//! pitch per block row, including at least one block in the final levels. A
//! volume has all slices of a level together, an array all levels of a layer.
use super::{
    memory::{Allocation, Backing},
    *,
};
use std::sync::{
    OnceLock, Weak,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
static NEXT_IMAGE_UID: AtomicU64 = AtomicU64::new(1);
use vk::{Format as F, ImageLayout as Layout, ImageUsageFlags as Usage};

const ALIGNMENT: u64 = 64;
pub(crate) const MAX_DIMENSION: u32 = 16384;
/// The same for each side of a volume.
pub(crate) const MAX_DEPTH: u32 = 2048;
pub(crate) const MAX_LAYERS: u32 = 256;
/// Smaller images are not worth the work with a compressed one, as in OpenGL.
const SMALLEST_COMPRESSED: u32 = 64;
const FORMATS: [F; 4] = [
    F::R8G8B8A8_UNORM,
    F::B8G8R8A8_UNORM,
    F::R8G8B8A8_UINT,
    F::R8G8B8A8_SINT,
];
const BAD_FORMAT: vk::Result = vk::Result::ERROR_FORMAT_NOT_SUPPORTED;

mod format;
pub(in crate::device) mod pack;
pub(super) use format::{Block, aspects, depth_code, is_compatible, packs_depth};
pub(crate) use format::{
    ImageCaps, drawn_vk, formats, formats_vk, is_depth, properties, properties_vk, sampled,
    sampled_vk, stored,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Level {
    pub(crate) size: [u32; 2],
    /// The slices of a volume. They follow each other.
    pub(crate) depth: u32,
    /// Byte offset relative to VkImage. The memory binding is independent.
    pub(crate) offset: u64,
    pub(crate) stride: u64,
    /// One slice, with all samples.
    pub(crate) bytes: u64,
}

impl Level {
    fn new(
        size: [u32; 2],
        depth: u32,
        offset: u64,
        block: Block,
        samples: vk::SampleCountFlags,
    ) -> Self {
        // Creation bounds the dimensions to MAX_DIMENSION, samples to 1/4
        // and the number of levels to 15. All products fit in 64 bits.
        let stride = block.row_bytes(size[0]).next_multiple_of(ALIGNMENT);
        let rows = size[1].div_ceil(block.height);
        let bytes = stride * u64::from(rows) * u64::from(samples.as_raw());
        Self {
            size,
            depth,
            offset,
            stride,
            bytes,
        }
    }
    /// The end of the last slice.
    fn end(self) -> u64 {
        self.offset + self.bytes * u64::from(self.depth)
    }
    fn next(self, block: Block) -> Self {
        Self::new(
            self.size.map(|n| (n / 2).max(1)),
            (self.depth / 2).max(1),
            self.end(),
            block,
            vk::SampleCountFlags::TYPE_1,
        )
    }
}

pub(crate) struct Binding {
    // A queued invocation can retain storage after image destruction.
    // Existing work stays pinned, but its Arc is not a new live VkImage.
    live: AtomicBool,
    pub(crate) samples: vk::SampleCountFlags,
    pub(crate) usage: Usage,
    pub(crate) backing: Arc<Backing>,
    chain: Vec<Level>,
    /// The image that this is a part of, or that has the same texels in another format.
    whole: Option<Weak<Binding>>,
    others: Mutex<Vec<(Other, Arc<Binding>)>>,
    pub(crate) size: [u32; 2],
    pub(crate) stride: u64,
    pub(crate) format: F,
    pub(super) view_format: Option<F>,
    pub(crate) uid: u64,
    generation: AtomicU64,
    blit_destination: AtomicBool,
    /// The program can change the texels at any time, without a command.
    mapped: bool,
    pub(crate) array_layers: u32,
    /// Some(1) remains a 3D image and cannot acquire a 2D view.
    pub(crate) volume_depth: Option<u32>,
    /// It has one dimension.
    pub(crate) line: bool,
    pub(crate) layer_stride: u64,
    pub(crate) cube_compatible: bool,
    pub(crate) vk_fast: bool,
    afbc: AtomicBool,
    pub(crate) total_bytes: u64,
}

/// What of an image is an image of its own.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Other {
    /// A level of a layer or slice.
    Part(u32),
    /// All of it in another format.
    Format(F),
    /// One of several samples.
    Sample(u32),
}

impl Binding {
    /// Whether the GPU keeps the pixels compressed, all of them together.
    pub(crate) fn afbc(&self) -> bool {
        self.afbc.load(Ordering::Acquire)
    }

    /// Passes over a part of a compressed image cannot be, so it has rows from now on.
    pub(super) fn keep_in_rows(self: &Arc<Self>, queue: &crate::queue::Queue) -> Result {
        if self.afbc.swap(false, Ordering::AcqRel) {
            queue.to_rows(self.clone()).map_err(error)?;
        }
        Ok(())
    }

    /// Mark actual GPU writes at execution, after the submission callback
    /// succeeded. TRANSFER_DST also covers one-time buffer uploads which
    /// benefit from the static tiled texture cache. Keep these distinct.
    pub(super) fn blit_submitted(&self) {
        self.written();
        self.blit_destination.store(true, Ordering::Release);
        if let Some(whole) = self.whole() {
            whole.blit_destination.store(true, Ordering::Release);
        }
    }

    /// Whoever samples the image has to look at it again.
    pub(crate) fn written(&self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        if let Some(whole) = self.whole() {
            whole.generation.fetch_add(1, Ordering::AcqRel);
        }
    }

    fn whole(&self) -> Option<Arc<Self>> {
        self.whole.as_ref().and_then(Weak::upgrade)
    }

    /// How often the image has been written, at least.
    pub(crate) fn writes(&self) -> u64 {
        let whole = self
            .whole()
            .map_or(0, |w| w.generation.load(Ordering::Acquire));
        self.generation.load(Ordering::Acquire) + whole
    }

    /// The image and its level for a command that knows no layers.
    pub(crate) fn plane(self: &Arc<Self>, level: u32, layer: u32) -> Result<(Arc<Self>, u32)> {
        if self.array_layers == 1 && layer == 0 {
            return Ok((self.clone(), level));
        }
        Ok((self.single(level, layer)?, 0))
    }

    /// How many layers or slices a level has.
    pub(crate) fn layers_at(&self, level: Level) -> u32 {
        match self.volume_depth {
            Some(_) => level.depth,
            None => self.array_layers,
        }
    }

    /// The first byte of a layer or slice of a level, in the image.
    pub(crate) fn offset_of(&self, level: Level, layer: u32) -> u64 {
        let apart = match self.volume_depth {
            Some(_) => level.bytes,
            None => self.layer_stride,
        };
        level.offset + u64::from(layer) * apart
    }

    fn other(&self, which: Other, make: impl FnOnce() -> Result<Arc<Self>>) -> Result<Arc<Self>> {
        let mut others = self.others.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, other)) = others.iter().find(|(old, _)| *old == which) {
            return Ok(other.clone());
        }
        let other = make()?;
        others.try_reserve(1).map_err(|_| OOM)?;
        others.push((which, other.clone()));
        Ok(other)
    }

    /// The image that all its parts and formats tell about a change.
    fn root(self: &Arc<Self>) -> Weak<Self> {
        self.whole.clone().unwrap_or_else(|| Arc::downgrade(self))
    }

    /// The image with texels of another format that are as large.
    pub(super) fn in_format(self: &Arc<Self>, format: F) -> Result<Arc<Self>> {
        if format == self.format {
            return Ok(self.clone());
        }
        if !is_compatible(self.format, format) {
            return Err(INVALID);
        }
        self.other(Other::Format(format), || {
            Ok(Arc::new(Self {
                live: AtomicBool::new(true),
                backing: self.backing.clone(),
                chain: self.chain.clone(),
                whole: Some(self.root()),
                others: Mutex::default(),
                format,
                uid: NEXT_IMAGE_UID.fetch_add(1, Ordering::Relaxed),
                generation: AtomicU64::new(0),
                blit_destination: AtomicBool::new(false),
                afbc: AtomicBool::new(false),
                ..**self
            }))
        })
    }

    /// One of the samples of an image with a single layer, as an image of its own.
    pub(crate) fn sample(self: &Arc<Self>, index: u32) -> Result<Arc<Self>> {
        let all = self.samples.as_raw();
        if index >= all || self.parts() != 1 {
            return Err(INVALID);
        }
        if all == 1 {
            return Ok(self.clone());
        }
        let plane = self.chain[0].bytes / u64::from(all);
        self.other(Other::Sample(index), || {
            Ok(Arc::new(Self {
                live: AtomicBool::new(true),
                samples: vk::SampleCountFlags::TYPE_1,
                backing: self.backing.at(u64::from(index) * plane),
                chain: vec![Level {
                    bytes: plane,
                    ..self.chain[0]
                }],
                whole: Some(self.root()),
                others: Mutex::default(),
                uid: NEXT_IMAGE_UID.fetch_add(1, Ordering::Relaxed),
                generation: AtomicU64::new(0),
                blit_destination: AtomicBool::new(false),
                afbc: AtomicBool::new(false),
                total_bytes: plane,
                ..**self
            }))
        })
    }

    /// One level of one layer or slice, as an image of its own.
    pub(crate) fn single(self: &Arc<Self>, level: u32, layer: u32) -> Result<Arc<Self>> {
        let place = self.level(level)?;
        if layer >= self.layers_at(place) {
            return Err(INVALID);
        }
        if self.parts() == 1 {
            return Ok(self.clone());
        }
        self.other(Other::Part(layer * self.levels() + level), || {
            Ok(Arc::new(Self {
                live: AtomicBool::new(true),
                backing: self.backing.at(self.offset_of(place, layer)),
                chain: vec![Level {
                    depth: 1,
                    offset: 0,
                    ..place
                }],
                whole: Some(self.root()),
                others: Mutex::default(),
                size: place.size,
                stride: place.stride,
                uid: NEXT_IMAGE_UID.fetch_add(1, Ordering::Relaxed),
                generation: AtomicU64::new(0),
                blit_destination: AtomicBool::new(false),
                array_layers: 1,
                volume_depth: None,
                layer_stride: 0,
                cube_compatible: false,
                afbc: AtomicBool::new(false),
                total_bytes: place.bytes,
                ..**self
            }))
        })
    }

    /// Let the core sample compatible live planes and include their reservation
    /// in both the fragment wait set and the resulting fence. It still checks
    /// view type, format, offset and mip/layer counts before using this path.
    /// A copy of all other texels can stay until a command changes them.
    pub(super) fn sample_in_place(&self) -> bool {
        let drawn = self.usage.intersects(
            Usage::STORAGE
                | Usage::COLOR_ATTACHMENT
                | Usage::DEPTH_STENCIL_ATTACHMENT
                | Usage::INPUT_ATTACHMENT,
        );
        let of_blit = |image: &Self| image.blit_destination.load(Ordering::Acquire);
        drawn || self.mapped || of_blit(self) || (self.whole()).is_some_and(|whole| of_blit(&whole))
    }
    pub(crate) fn live(&self) -> bool {
        let live = self.live.load(Ordering::Acquire) && self.backing.memory.live();
        live && (self.whole.is_none() || self.whole().is_some_and(|whole| whole.live()))
    }
    pub(crate) fn levels(&self) -> u32 {
        self.chain.len() as u32
    }
    pub(crate) fn parts(&self) -> u32 {
        self.levels() * self.volume_depth.unwrap_or(self.array_layers)
    }
    pub(crate) fn level(&self, mip: u32) -> Result<Level> {
        self.chain.get(mip as usize).copied().ok_or(INVALID)
    }
    pub(crate) fn range(&self) -> std::ops::Range<u64> {
        let start = self.backing.offset;
        start..start + self.total_bytes
    }
}

pub(super) struct Image {
    samples: vk::SampleCountFlags,
    tiling: vk::ImageTiling,
    pub(super) device: vk::Device,
    format: F,
    view_format: Option<F>,
    usage: Usage,
    size: [u32; 2],
    stride: u64,
    bytes: u64,
    mip_levels: u32,
    array_layers: u32,
    volume_depth: Option<u32>,
    line: bool,
    layer_stride: u64,
    cube_compatible: bool,
    vk_fast: bool,
    afbc: bool,
    /// The bytes of a texel if it is a compressed depth without any stencil beside it, as in
    /// shadow maps. Else zero.
    depths: u32,
    /// The types of memory that it can have.
    types: u32,
    bound: OnceLock<Arc<Binding>>,
}

impl Object for vk::Image {
    type Data = Image;
}
impl Drop for Image {
    fn drop(&mut self) {
        if let Some(binding) = self.bound.get() {
            binding.live.store(false, Ordering::Release);
        }
    }
}

impl Image {
    pub(super) fn presentation(
        device: vk::Device,
        usage: Usage,
        frame: crate::wsi::Frame,
        stride: u32,
        allocation: Arc<Allocation>,
    ) -> Result<Self> {
        let image = Self {
            samples: vk::SampleCountFlags::TYPE_1,
            tiling: vk::ImageTiling::LINEAR,
            device,
            format: frame.format,
            view_format: None,
            usage,
            size: frame.size,
            stride: u64::from(stride),
            mip_levels: 1,
            array_layers: 1,
            volume_depth: None,
            line: false,
            layer_stride: 0,
            cube_compatible: false,
            vk_fast: false,
            afbc: false,
            depths: 0,
            types: 1,
            bytes: u64::from(stride) * u64::from(frame.size[1]),
            bound: OnceLock::new(),
        };
        let binding = Arc::new(Binding {
            live: AtomicBool::new(true),
            samples: image.samples,
            usage,
            format: frame.format,
            view_format: image.view_format,
            uid: NEXT_IMAGE_UID.fetch_add(1, Ordering::Relaxed),
            generation: AtomicU64::new(0),
            blit_destination: AtomicBool::new(false),
            mapped: false,
            array_layers: 1,
            volume_depth: None,
            line: false,
            layer_stride: 0,
            cube_compatible: false,
            vk_fast: false,
            afbc: AtomicBool::new(false),
            total_bytes: image.bytes,
            size: frame.size,
            stride: image.stride,
            backing: Backing::bind(device, &allocation, 0, image.requirements())?,
            chain: vec![Level {
                size: frame.size,
                depth: 1,
                offset: 0,
                stride: image.stride,
                bytes: image.bytes,
            }],
            whole: None,
            others: Mutex::default(),
        });
        image.bound.set(binding).map_err(|_| INVALID)?;
        Ok(image)
    }
    pub(super) fn binding(&self, device: vk::Device, usage: Usage) -> Result<&Arc<Binding>> {
        let binding = self.bound.get().ok_or(INVALID)?;
        if self.device != device || !self.usage.contains(usage) || !binding.live() {
            return Err(INVALID);
        }
        Ok(binding)
    }

    pub(super) fn requirements(&self) -> vk::MemoryRequirements {
        vk::MemoryRequirements {
            size: self.bytes,
            alignment: ALIGNMENT,
            memory_type_bits: self.types,
        }
    }

    pub(super) fn prefers_dedicated(&self) -> bool {
        self.vk_fast
            && self.tiling == vk::ImageTiling::OPTIMAL
            && self
                .usage
                .intersects(Usage::COLOR_ATTACHMENT | Usage::DEPTH_STENCIL_ATTACHMENT)
    }

    fn prepare(
        &self,
        device: vk::Device,
        memory: &Arc<Allocation>,
        offset: u64,
    ) -> Result<Arc<Binding>> {
        if self.device != device || self.bound.get().is_some() {
            return Err(INVALID);
        }
        let block = if self.vk_fast {
            Block::of_vk(self.format)?
        } else {
            Block::of(self.format)?
        };
        let depth = self.volume_depth.unwrap_or(1);
        let mut level = Level::new(self.size, depth, 0, block, self.samples);
        let mut chain = Vec::new();
        chain
            .try_reserve_exact(self.mip_levels as usize)
            .map_err(|_| OOM)?;
        chain.push(level);
        for _ in 1..self.mip_levels {
            level = level.next(block);
            chain.push(level);
        }
        let backing = Backing::bind(device, memory, offset, self.requirements())?;
        // Only enable BO-wide AFBC when this image exclusively owns the BO
        // (dedicated or single-image allocation), never on a shared VMA pool.
        let mut afbc_active = false;
        if self.afbc
            && offset == 0
            && memory.size <= self.bytes.saturating_add(4096)
            && let Some(render) = memory.render.as_ref()
            && let Some(ops) = graphics::vk_table(render)
        {
            let is_depth = u32::from(packs_depth(self.format));
            // SAFETY: BO is freshly bound at offset 0 with size >= afbc_bytes.
            if unsafe { (ops.mark_image_afbc)(memory.bo, self.size[0], self.size[1], is_depth) }
                == 0
            {
                afbc_active = true;
            }
        } else if self.depths != 0
            && offset == 0
            && memory.size <= self.bytes.saturating_add(4096)
            && let Some(render) = memory.render.as_ref()
            && let Some(steps) = graphics::steps_table(render)
        {
            let [width, height] = self.size;
            // SAFETY: as above. Nothing else knows about the memory yet.
            afbc_active =
                unsafe { (steps.mark_compressed_depths)(memory.bo, width, height, self.depths) };
        }
        Ok(Arc::new(Binding {
            live: AtomicBool::new(true),
            samples: self.samples,
            usage: self.usage,
            backing,
            chain,
            whole: None,
            others: Mutex::default(),
            size: self.size,
            stride: self.stride,
            format: self.format,
            view_format: self.view_format,
            uid: NEXT_IMAGE_UID.fetch_add(1, Ordering::Relaxed),
            generation: AtomicU64::new(0),
            blit_destination: AtomicBool::new(false),
            mapped: self.tiling == vk::ImageTiling::LINEAR,
            array_layers: self.array_layers,
            volume_depth: self.volume_depth,
            line: self.line,
            layer_stride: self.layer_stride,
            cube_compatible: self.cube_compatible,
            vk_fast: self.vk_fast,
            afbc: afbc_active.into(),
            total_bytes: self.bytes,
        }))
    }
}

/// For non-mutable images Vulkan permits zero or one view format.
/// Save the explicit format by value for imageless attachment matching.
/// SAFETY: each input record and its format array must be readable for this call.
pub(crate) unsafe fn view_format(format: F, next: *const c_void) -> Result<Option<F>> {
    let mut seen = false;
    let mut view = None;
    unsafe {
        chain(next, |kind, p| {
            if kind != vk::StructureType::IMAGE_FORMAT_LIST_CREATE_INFO {
                return Ok(());
            }
            if seen {
                return Err(INVALID);
            }
            seen = true;
            let list = &*p.cast::<vk::ImageFormatListCreateInfo>();
            match list.view_format_count {
                0 => (),
                1 => {
                    let f = items(list.p_view_formats, 1)?[0];
                    if f != format {
                        return Err(BAD_FORMAT);
                    }
                    view = Some(f);
                }
                _ => return Err(BAD_FORMAT),
            }
            Ok(())
        })?;
    }
    Ok(view)
}

impl Image {
    /// Derive one immutable layout for both vkCreateImage and the
    /// maintenance4 pre-creation queries. Mip state is allocated at bind.
    pub(super) unsafe fn describe(
        device: vk::Device,
        info: &vk::ImageCreateInfo<'_>,
    ) -> Result<Self> {
        if info.s_type != vk::StructureType::IMAGE_CREATE_INFO {
            return Err(INVALID);
        }
        let view_format = match info.flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT) {
            true => None,
            false => unsafe { view_format(info.format, info.p_next)? },
        };
        let d = unsafe { device.get()? };
        let vk_fast = d.vk_fast;
        let max_layers = if vk_fast && info.tiling == vk::ImageTiling::OPTIMAL {
            MAX_LAYERS
        } else {
            1
        };
        if info.sharing_mode != vk::SharingMode::EXCLUSIVE
            || !matches!(
                info.initial_layout,
                Layout::PREINITIALIZED | Layout::UNDEFINED
            )
            || info.mip_levels == 0
            || info.mip_levels > 1 && info.samples != vk::SampleCountFlags::TYPE_1
            || info.array_layers == 0
            || info.array_layers > max_layers
            || !matches!(
                info.samples,
                vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4
            )
        {
            return Err(UNSUPPORTED);
        }
        if !d.sampled
            && (!FORMATS.contains(&info.format)
                || info.usage.contains(Usage::SAMPLED)
                || info.mip_levels > 1)
        {
            return Err(BAD_FORMAT);
        }
        if d.queue.backend.render.as_ref().is_some_and(|r| {
            !r.api.header.supports(
                g31_abi::MAJOR,
                g31_abi::MINOR,
                g31_abi::API_BYTES,
                g31_abi::BUFFER_TRANSFER,
            )
        }) {
            return Err(BAD_FORMAT);
        }
        if info.tiling == vk::ImageTiling::OPTIMAL
            && (info.initial_layout != Layout::UNDEFINED
                || d.queue
                    .backend
                    .render
                    .as_ref()
                    .is_some_and(|r| graphics::table(r).is_none()))
        {
            return Err(BAD_FORMAT);
        }
        if info.usage.contains(Usage::INPUT_ATTACHMENT) && !d.input_attachments {
            return Err(BAD_FORMAT);
        }
        let limits = if vk_fast {
            properties_vk(
                info.format,
                info.image_type,
                info.tiling,
                info.usage,
                info.flags,
                d.max_buffer_size,
                ImageCaps {
                    volume: d.volume_support(),
                    d16: d.d16_support(),
                    vector: d.vector_ops().is_some(),
                    msaa: d.msaa_support(),
                    kernels: d.kernels.is_some(),
                },
            )?
        } else {
            properties(
                info.format,
                info.image_type,
                info.tiling,
                info.usage,
                info.flags,
                d.max_buffer_size,
            )?
        };
        let vk::Extent3D {
            width,
            height,
            depth,
        } = info.extent;
        let cube_compatible = info.flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE);
        if !limits.sample_counts.contains(info.samples)
            || info.mip_levels > limits.max_mip_levels
            || info.array_layers > limits.max_array_layers
            || !(1..=limits.max_extent.depth).contains(&depth)
            || !(1..=limits.max_extent.width).contains(&width)
            || !(1..=limits.max_extent.height).contains(&height)
            || (cube_compatible && (width != height || info.array_layers < 6))
        {
            return Err(BAD_FORMAT);
        }
        if info.mip_levels > width.max(height).max(depth).ilog2() + 1 {
            return Err(BAD_FORMAT);
        }
        let block = if vk_fast {
            Block::of_vk(info.format)?
        } else {
            Block::of(info.format)?
        };
        let volume_depth = (info.image_type == vk::ImageType::TYPE_3D).then_some(depth);
        let base = Level::new([width, height], depth, 0, block, info.samples);
        let last = (1..info.mip_levels).fold(base, |level, _| level.next(block));
        // The levels of a layer, or those of a volume with all their slices.
        let one = last.end();
        let layer_stride = if info.array_layers > 1 { one } else { 0 };
        let mut bytes = one
            .checked_mul(info.array_layers.into())
            .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
        // Lookups read texels in groups of four rows, which can go beyond the
        // last row of blocks with five, six or ten rows of texels.
        if !block.height.is_multiple_of(4) && block.height > 1 {
            bytes += last.stride;
        }
        let mut afbc = false;
        let single = vk_fast
            && width.min(height) >= SMALLEST_COMPRESSED
            && info.tiling == vk::ImageTiling::OPTIMAL
            && info.samples == vk::SampleCountFlags::TYPE_1
            && info.mip_levels == 1
            && info.array_layers == 1
            && info.image_type == vk::ImageType::TYPE_2D
            && info.flags.is_empty();
        // Nothing but passes and lookups knows compressed depths without a stencil.
        let others = !(Usage::DEPTH_STENCIL_ATTACHMENT | Usage::SAMPLED | Usage::INPUT_ATTACHMENT);
        let mut depths = match info.format {
            F::D16_UNORM => 2,
            F::D32_SFLOAT => 4,
            _ => 0,
        };
        let passes = info.usage.contains(Usage::DEPTH_STENCIL_ATTACHMENT);
        if !single || !passes || info.usage.intersects(others) {
            depths = 0;
        }
        if depths != 0 {
            let steps = (d.queue.backend.render.as_ref()).and_then(|r| graphics::steps_table(r));
            // SAFETY: the function only computes a number.
            let all = steps.map_or(0, |s| unsafe {
                (s.compressed_depths)(width, height, depths)
            });
            bytes = bytes.max(all.into());
            depths = if all == 0 { 0 } else { depths };
        }
        if single
            && !info.usage.contains(Usage::STORAGE)
            && info
                .usage
                .intersects(Usage::COLOR_ATTACHMENT | Usage::DEPTH_STENCIL_ATTACHMENT)
            && (matches!(
                info.format,
                F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM | F::A8B8G8R8_UNORM_PACK32
            ) || (packs_depth(info.format) && !info.usage.intersects(Usage::TRANSFER_SRC)))
            && let Some(render) = d.queue.backend.render.as_ref()
            && let Some(ops) = graphics::vk_table(render)
        {
            let ab = u64::from(unsafe { (ops.afbc_bytes)(width, height) });
            if ab != 0 {
                bytes = bytes.max(ab);
                afbc = true;
            }
        }
        if bytes > limits.max_resource_size {
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
        Ok(Self {
            samples: info.samples,
            tiling: info.tiling,
            device,
            format: info.format,
            view_format,
            usage: info.usage,
            size: [width, height],
            stride: base.stride,
            mip_levels: info.mip_levels,
            array_layers: info.array_layers,
            volume_depth,
            line: info.image_type == vk::ImageType::TYPE_1D,
            layer_stride,
            cube_compatible,
            vk_fast,
            afbc,
            depths,
            // The CPU has no use for the others.
            types: match info.tiling {
                vk::ImageTiling::LINEAR => super::memory::types(d),
                _ => 1,
            },
            bytes,
            bound: OnceLock::new(),
        })
    }
}

unsafe extern "system" fn create_image(
    device: vk::Device,
    info: *const vk::ImageCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Image,
) -> vk::Result {
    status(|| unsafe {
        if out.is_null() || !out.is_aligned() {
            return Err(INVALID);
        }
        out.write(vk::Image::null());
        let object = Image::describe(device, &items(info, 1)?[0])?;
        create(out, alloc, object)
    })
}

unsafe extern "system" fn bind(
    device: vk::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    offset: u64,
) -> vk::Result {
    status(|| unsafe {
        let object = image.get()?;
        let binding = object.prepare(device, memory.get()?, offset)?;
        object.bound.set(binding).map_err(|_| INVALID)
    })
}

unsafe extern "system" fn bind_many(
    device: vk::Device,
    count: u32,
    infos: *const vk::BindImageMemoryInfo<'_>,
) -> vk::Result {
    status(|| unsafe {
        if count == 0 {
            return Err(INVALID);
        }
        let infos = items(infos, count)?;
        let mut names = std::collections::HashSet::new();
        let mut pending = Vec::new();
        names.try_reserve(infos.len()).map_err(|_| OOM)?;
        pending.try_reserve_exact(infos.len()).map_err(|_| OOM)?;
        for info in infos {
            if info.s_type != vk::StructureType::BIND_IMAGE_MEMORY_INFO || !names.insert(info.image)
            {
                return Err(INVALID);
            }
            let image = info.image.get()?;
            pending.push((
                image,
                image.prepare(device, info.memory.get()?, info.memory_offset)?,
            ));
        }
        // The caller externally synchronizes every destination. Validate
        // all entries before installing any immutable binding.
        for (image, binding) in pending {
            image.bound.set(binding).map_err(|_| INVALID)?;
        }
        Ok(())
    })
}

unsafe extern "system" fn requirements(
    device: vk::Device,
    image: vk::Image,
    out: *mut vk::MemoryRequirements,
) {
    unsafe {
        if !out.is_null()
            && out.is_aligned()
            && let Ok(image) = image.get()
            && image.device == device
        {
            out.write(image.requirements());
        }
    }
}

unsafe extern "system" fn requirements2(
    device: vk::Device,
    info: *const vk::ImageMemoryRequirementsInfo2<'_>,
    out: *mut vk::MemoryRequirements2<'_>,
) {
    unsafe {
        if info.is_aligned()
            && let Some(info) = info.as_ref()
            && info.s_type == vk::StructureType::IMAGE_MEMORY_REQUIREMENTS_INFO_2
            && let Ok(image) = info.image.get()
            && image.device == device
        {
            memory::write_requirements_dedicated(
                out,
                image.requirements(),
                image.prefers_dedicated(),
            );
        }
    }
}

unsafe extern "system" fn layout(
    device: vk::Device,
    image: vk::Image,
    sub: *const vk::ImageSubresource,
    out: *mut vk::SubresourceLayout,
) {
    unsafe {
        if out.is_null() || !out.is_aligned() || !sub.is_aligned() {
            return;
        }
        if let (Some(sub), Ok(image)) = (sub.as_ref(), image.get())
            && image.device == device
            && image.tiling == vk::ImageTiling::LINEAR
            && sub.aspect_mask == vk::ImageAspectFlags::COLOR
            && sub.array_layer == 0
            && sub.mip_level == 0
        {
            out.write(vk::SubresourceLayout {
                offset: 0,
                size: image.bytes,
                row_pitch: image.stride,
                array_pitch: image.bytes,
                depth_pitch: image.bytes,
            });
        }
    }
}

pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCreateImage" => entry!(create_image, vk::PFN_vkCreateImage),
        b"vkDestroyImage" => entry!(destroy::<vk::Image>, vk::PFN_vkDestroyImage),
        b"vkGetImageMemoryRequirements" => {
            entry!(requirements, vk::PFN_vkGetImageMemoryRequirements)
        }
        b"vkGetImageMemoryRequirements2" => {
            entry!(requirements2, vk::PFN_vkGetImageMemoryRequirements2)
        }
        b"vkBindImageMemory" => entry!(bind, vk::PFN_vkBindImageMemory),
        b"vkBindImageMemory2" => entry!(bind_many, vk::PFN_vkBindImageMemory2),
        b"vkGetImageSubresourceLayout" => entry!(layout, vk::PFN_vkGetImageSubresourceLayout),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod sampling;

    fn device(max_bytes: u64) -> ash::Device {
        features(max_bytes, true)
    }
    fn features(max_bytes: u64, sampled: bool) -> ash::Device {
        // SAFETY: no hardware callbacks are made. The fixture exposes the
        // ordinary public functions through the driver's device PFN table.
        unsafe {
            let api = g31_abi::resolve(
                g31_core::g31_get_api_v1,
                g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
            )
            .unwrap();
            let mut logical = Logical::new(queue::host_fixture(), &*(api.compute)(), false, false);
            logical.sampled = sampled;
            logical.max_buffer_size = max_bytes;
            let d = vk::Device::new_handle(
                logical,
                Allocator::default(),
                vk::SystemAllocationScope::DEVICE,
            )
            .unwrap();
            ash::Device::load_with(
                |name| proc_addr(d, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
                d,
            )
        }
    }
    fn info() -> vk::ImageCreateInfo<'static> {
        vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(F::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: 17,
                height: 3,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::LINEAR)
            .usage(Usage::TRANSFER_SRC | Usage::TRANSFER_DST)
    }

    #[test]
    fn advertised_linear_formats_match_the_padded_subresource_and_allocation() {
        let api = device(4096);
        let color = vk::ImageSubresource::default().aspect_mask(vk::ImageAspectFlags::COLOR);
        unsafe {
            for format in FORMATS {
                let desc = info().format(format).initial_layout(Layout::PREINITIALIZED);
                let supported = formats(format);
                assert!(supported.buffer_features.is_empty());
                let mut flags =
                    vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
                if matches!(format, F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM) {
                    flags |= vk::FormatFeatureFlags::COLOR_ATTACHMENT
                        | vk::FormatFeatureFlags::BLIT_SRC
                        | vk::FormatFeatureFlags::BLIT_DST
                        | vk::FormatFeatureFlags::SAMPLED_IMAGE
                        | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
                }
                assert!(supported.linear_tiling_features == flags);
                assert!(
                    supported
                        .optimal_tiling_features
                        .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
                        == flags.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
                );
                let limits = properties(
                    format,
                    desc.image_type,
                    desc.tiling,
                    desc.usage,
                    desc.flags,
                    4096,
                )
                .unwrap();
                assert_eq!(
                    (
                        limits.max_resource_size,
                        limits.max_array_layers,
                        limits.max_mip_levels
                    ),
                    (4096, 1, 1)
                );
                let image = api.create_image(&desc, None).unwrap();
                assert!(
                    image
                        .get()
                        .unwrap()
                        .binding(api.handle(), Usage::empty())
                        .is_err()
                );
                let layout = api.get_image_subresource_layout(image, color);
                assert_eq!(
                    (layout.offset, layout.size, layout.row_pitch),
                    (0, 384, 128)
                );
                let req = api.get_image_memory_requirements(image);
                assert_eq!(
                    (req.alignment, req.size, req.memory_type_bits),
                    (64, 384, 1)
                );
                let mut dedicated = vk::MemoryDedicatedRequirements::default()
                    .requires_dedicated_allocation(true)
                    .prefers_dedicated_allocation(true);
                let mut out = vk::MemoryRequirements2::default().push_next(&mut dedicated);
                let input = vk::ImageMemoryRequirementsInfo2::default().image(image);
                api.get_image_memory_requirements2(&input, &mut out);
                assert_eq!(
                    (
                        out.memory_requirements.size,
                        out.memory_requirements.alignment
                    ),
                    (384, 64)
                );
                assert_eq!(
                    (
                        dedicated.requires_dedicated_allocation,
                        dedicated.prefers_dedicated_allocation
                    ),
                    (0, 0)
                );
                let memory = memory::fixture(448);
                for offset in [4, 128, u64::MAX - 63] {
                    assert!(api.bind_image_memory(image, memory, offset).is_err());
                }
                api.bind_image_memory(image, memory, 64).unwrap();
                assert!(api.bind_image_memory(image, memory, 0).is_err());
                let binding = image
                    .get()
                    .unwrap()
                    .binding(api.handle(), desc.usage)
                    .unwrap();
                assert_eq!(
                    (binding.backing.offset, binding.size, binding.stride),
                    (64, [17, 3], 128)
                );
                assert!(binding.format == format);
                let relative = api.get_image_subresource_layout(image, color);
                assert_eq!(relative.offset, 0);
                let weak = Arc::downgrade(binding);
                api.destroy_image(image, None);
                assert!(weak.upgrade().is_none());
                api.free_memory(memory, None);
            }
            api.destroy_device(None);
        }
    }

    #[test]
    fn optimal_color_reserves_every_padded_plane_and_rejects_linear_queries() {
        let api = device(4096);
        let optimal = info()
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(Usage::COLOR_ATTACHMENT)
            .samples(vk::SampleCountFlags::TYPE_4);
        // SAFETY: the host fixture supplies every handle, without a device file.
        unsafe {
            for format in [F::R8G8B8A8_UNORM, F::B8G8R8A8_UNORM] {
                for count in [vk::SampleCountFlags::TYPE_1, vk::SampleCountFlags::TYPE_4] {
                    let desc = optimal.format(format).samples(count);
                    let image = api.create_image(&desc, None).unwrap();
                    let req = api.get_image_memory_requirements(image);
                    let bytes = 128 * 3 * u64::from(count.as_raw());
                    assert_eq!((req.size, req.alignment), (bytes, 64));
                    let sub =
                        vk::ImageSubresource::default().aspect_mask(vk::ImageAspectFlags::COLOR);
                    let mut sentinel = vk::SubresourceLayout::default().row_pitch(0xa5a5);
                    layout(api.handle(), image, &sub, &mut sentinel);
                    assert_eq!(sentinel.row_pitch, 0xa5a5);
                    let too_short = memory::fixture(bytes + 63);
                    assert!(api.bind_image_memory(image, too_short, 64).is_err());
                    api.free_memory(too_short, None);
                    let exact = memory::fixture(bytes + 64);
                    api.bind_image_memory(image, exact, 64).unwrap();
                    let object = image.get().unwrap();
                    let backing = object
                        .binding(api.handle(), Usage::COLOR_ATTACHMENT)
                        .unwrap();
                    assert_eq!(backing.range(), 64..64 + bytes);
                    assert!(backing.samples == count);
                    assert!(object.binding(api.handle(), Usage::TRANSFER_SRC).is_err());
                    api.destroy_image(image, None);
                    api.free_memory(exact, None);
                }
            }
            for unsupported in [
                optimal.tiling(vk::ImageTiling::LINEAR),
                optimal.samples(vk::SampleCountFlags::TYPE_2),
                optimal.samples(vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4),
                optimal.samples(vk::SampleCountFlags::TYPE_8),
                optimal.format(F::R8G8B8A8_UINT),
                optimal.initial_layout(Layout::PREINITIALIZED),
                optimal.usage(Usage::TRANSIENT_ATTACHMENT),
                optimal.usage(
                    Usage::TRANSIENT_ATTACHMENT | Usage::COLOR_ATTACHMENT | Usage::TRANSFER_SRC,
                ),
                optimal.usage(Usage::STORAGE | Usage::COLOR_ATTACHMENT),
                optimal.extent(vk::Extent3D {
                    width: 17,
                    height: 9,
                    depth: 1,
                }),
            ] {
                assert!(api.create_image(&unsupported, None).is_err());
            }
            api.destroy_device(None);
        }
    }

    #[test]
    fn bad_batch_entries_cannot_partially_bind_or_cross_device_scope() {
        let api = device(4096);
        let other = device(4096);
        unsafe {
            let a = api
                .create_image(&info().usage(Usage::TRANSFER_SRC), None)
                .unwrap();
            let b = api
                .create_image(&info().usage(Usage::TRANSFER_DST), None)
                .unwrap();
            let mem = memory::fixture(768);
            let first = vk::BindImageMemoryInfo::default().image(a).memory(mem);
            let second = first.image(b).memory_offset(384);
            assert!(other.bind_image_memory(a, mem, 0).is_err());
            assert!(api.bind_image_memory2(&[]).is_err());
            for bad in [
                first,
                second.memory_offset(385),
                second.memory_offset(448),
                second.image(vk::Image::null()),
            ] {
                assert!(api.bind_image_memory2(&[first, bad]).is_err());
                assert!(
                    a.get()
                        .unwrap()
                        .binding(api.handle(), Usage::TRANSFER_SRC)
                        .is_err()
                );
            }
            api.bind_image_memory2(&[first, second]).unwrap();
            let src = a.get().unwrap();
            assert!(src.binding(other.handle(), Usage::TRANSFER_SRC).is_err());
            assert!(src.binding(api.handle(), Usage::TRANSFER_DST).is_err());
            let input = src.binding(api.handle(), Usage::TRANSFER_SRC).unwrap();
            let output = b
                .get()
                .unwrap()
                .binding(api.handle(), Usage::TRANSFER_DST)
                .unwrap();
            assert!(Arc::ptr_eq(&input.backing.memory, &output.backing.memory));
            assert_eq!(output.backing.offset, 384);
            let retained = Arc::downgrade(&input.backing.memory);
            api.free_memory(mem, None);
            assert!(src.binding(api.handle(), Usage::TRANSFER_SRC).is_err());
            api.destroy_image(a, None);
            api.destroy_image(b, None);
            assert!(retained.upgrade().is_none());
            api.destroy_device(None);
            other.destroy_device(None);
        }
    }

    #[test]
    fn unsupported_shapes_flags_formats_and_padded_products_fail_before_binding() {
        let api = device(320);
        let d = info().extent(vk::Extent3D {
            width: 16,
            height: 5,
            depth: 1,
        });
        for bad in [
            info(), // 17x3 requires 384 bytes after pitch alignment.
            d.format(F::R8_UNORM),
            d.mip_levels(2),
            d.array_layers(2),
            d.samples(vk::SampleCountFlags::TYPE_2),
            d.tiling(vk::ImageTiling::OPTIMAL).format(F::R8G8B8A8_UINT),
            d.image_type(vk::ImageType::TYPE_3D),
            d.initial_layout(Layout::GENERAL),
            d.usage(Usage::empty()),
            d.format(F::R8G8B8A8_UINT)
                .usage(Usage::TRANSFER_SRC | Usage::SAMPLED),
            d.flags(vk::ImageCreateFlags::SPARSE_BINDING),
            d.sharing_mode(vk::SharingMode::CONCURRENT),
            d.extent(vk::Extent3D {
                width: u32::MAX,
                height: 1,
                depth: 1,
            }),
            d.extent(vk::Extent3D {
                width: 16,
                height: 3,
                depth: 2,
            }),
            d.extent(vk::Extent3D {
                width: 0,
                height: 1,
                depth: 1,
            }),
        ] {
            assert!(unsafe { api.create_image(&bad, None) }.is_err());
        }
        assert!(formats(F::R8_UNORM).linear_tiling_features.is_empty());
        unsafe {
            let image = api
                .create_image(&d.usage(Usage::TRANSFER_SRC | Usage::SAMPLED), None)
                .unwrap();
            let bad = vk::ImageSubresource::default().aspect_mask(vk::ImageAspectFlags::DEPTH);
            let mut result = vk::SubresourceLayout::default().offset(u64::MAX);
            (api.fp_v1_0().get_image_subresource_layout)(api.handle(), image, &bad, &mut result);
            assert_eq!(result.offset, u64::MAX);
            api.destroy_image(image, None);
            api.destroy_device(None);
        }
    }
}
