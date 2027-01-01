//! What the shaders of a draw or a dispatch find through their descriptors at
//! its submission.
use super::*;
use crate::device::{
    binding::{Bound, LockedBound},
    pipeline::{MAX_SETS, PipelineLayout},
};

type Resolve<T> = std::result::Result<T, Error>;

/// One bit for each set that a shader reads.
pub(in crate::device) fn used_sets(
    buffers: impl Iterator<Item = u32>,
    samplers: &[abi::SamplerBinding],
) -> Result<u32> {
    let textures = samplers.iter().flat_map(|s| {
        let sampler = (s.has_sampler != 0).then_some(s.smp_set);
        std::iter::once(s.img_set).chain(sampler)
    });
    buffers.chain(textures).try_fold(0, |used, set| {
        let known = (set as usize) < MAX_SETS;
        known.then(|| used | 1 << set).ok_or(INVALID)
    })
}

/// Whether this is an image of the pass.
pub(in crate::device) fn is_input(s: &abi::SamplerBinding) -> bool {
    matches!(s.kind, abi::KIND_INPUT_ATTACHMENT | abi::KIND_INPUT_SAMPLES)
}

/// The sets of a command. They are locked, so that what they hold belongs
/// together.
pub(in crate::device) struct Sets<'a> {
    locked: [Option<LockedBound<'a>>; MAX_SETS],
    device: vk::Device,
    /// Textures often share a sampler.
    last: Option<(u32, u32, sampling::Settings)>,
}

impl<'a> Sets<'a> {
    /// `used` has one bit for each of them.
    pub(in crate::device) fn lock(
        used: u32,
        layout: &'a PipelineLayout,
        bound: impl Fn(usize) -> Option<&'a Bound>,
    ) -> Resolve<Self> {
        let mut sets = Self {
            locked: std::array::from_fn(|_| None),
            device: layout.device,
            last: None,
        };
        for (i, slot) in sets.locked.iter_mut().enumerate() {
            if used & 1 << i != 0 {
                let bound = bound(i).ok_or(Error::StaleObject)?;
                *slot = Some(bound.lock_for(layout, i).map_err(|_| Error::StaleObject)?);
            }
        }
        Ok(sets)
    }

    fn set(&self, index: u32) -> Resolve<&LockedBound<'a>> {
        let set = self.locked.get(index as usize).and_then(Option::as_ref);
        set.ok_or(Error::StaleObject)
    }

    pub(in crate::device) fn buffer(
        &self,
        set: u32,
        binding: u32,
        uniform: bool,
    ) -> Resolve<memory::View> {
        let set = self.set(set)?;
        let view = match uniform {
            true => set.uniform_buffer(binding),
            false => set.storage_buffer(binding),
        };
        view.map_err(|_| Error::StaleObject)
    }

    /// The texels for an image of a compute shader, which needs so many bytes for each.
    pub(in crate::device) fn stored(&self, of: &abi::KernelImage) -> Resolve<Stored> {
        let stale = |_| Error::StaleObject;
        let set = self.set(of.set)?;
        if of.buffer != 0 {
            let texels = set.texels(of.binding, self.device).map_err(stale)?;
            if texels.texel_bytes() != of.bytes {
                return Err(Error::InvalidRange);
            }
            return Ok(Stored {
                bound: texels.stored(),
                memory: texels.memory,
                image: None,
            });
        }
        let view = set.stored_view(of.binding).map_err(stale)?;
        let image = view.stored(self.device).map_err(stale)?;
        let fits = image::Block::of_vk(image.format).is_ok_and(|b| b.bytes == of.bytes.into());
        let level = image.level(view.first).ok().filter(|_| fits);
        let level = level.ok_or(Error::InvalidRange)?;
        let (layers, apart) = match image.volume_depth {
            Some(_) => (level.depth, level.bytes),
            None => (view.layer_count, image.layer_stride),
        };
        let narrow = |bytes: u64| u32::try_from(bytes).map_err(|_| Error::InvalidRange);
        let bound = abi::BoundImage {
            bo: image.backing.memory.bo,
            offset: image.backing.offset + image.offset_of(level, view.base_layer),
            bytes: u64::from(layers - 1) * apart + level.bytes,
            size: [level.size[0], level.size[1], layers],
            row: narrow(level.stride)?,
            layer: narrow(apart)?,
        };
        Ok(Stored {
            bound,
            memory: image.backing.memory.clone(),
            image: Some(image),
        })
    }

    /// `input` checks an input attachment and finds its image.
    pub(in crate::device) fn texture(
        &mut self,
        s: &abi::SamplerBinding,
        input: impl FnOnce(&rendering::View) -> Resolve<Arc<image::Binding>>,
    ) -> Resolve<Texture> {
        let stale = |_| Error::StaleObject;
        let set = self.set(s.img_set)?;
        if s.kind == abi::KIND_TEXEL_BUFFER {
            let texels = set.texels(s.img_binding, self.device).map_err(stale)?;
            return Ok(Texture::Buffer(texels));
        }
        let view = set.image_view(s.img_binding).map_err(stale)?;
        let image = match is_input(s) {
            true => input(&view)?,
            false => view.sample_vk(self.device).map_err(stale)?,
        };
        let sampler = match self.last {
            _ if s.has_sampler == 0 => None,
            Some((set, binding, settings)) if (set, binding) == (s.smp_set, s.smp_binding) => {
                Some(settings)
            }
            _ => {
                let settings = self
                    .set(s.smp_set)?
                    .sampler_settings(s.smp_binding, self.device)
                    .map_err(stale)?;
                self.last = Some((s.smp_set, s.smp_binding, settings));
                Some(settings)
            }
        };
        // An image with one dimension is a plain one with a single row.
        let shape = match view.view_type {
            vk::ImageViewType::TYPE_1D => vk::ImageViewType::TYPE_2D,
            vk::ImageViewType::TYPE_1D_ARRAY => vk::ImageViewType::TYPE_2D_ARRAY,
            shape => shape,
        };
        let (expected, compares) = match s.kind {
            0 | abi::KIND_INPUT_ATTACHMENT => (vk::ImageViewType::TYPE_2D, false),
            1 => (vk::ImageViewType::TYPE_2D_ARRAY, false),
            2 => (vk::ImageViewType::CUBE, false),
            3 => (vk::ImageViewType::TYPE_3D, false),
            4 => (vk::ImageViewType::TYPE_2D, true),
            6 => (vk::ImageViewType::TYPE_2D_ARRAY, true),
            7 => (vk::ImageViewType::CUBE, true),
            abi::KIND_SAMPLES | abi::KIND_INPUT_SAMPLES => (vk::ImageViewType::TYPE_2D, false),
            _ => return Err(Error::InvalidRange),
        };
        let samples = image.samples != vk::SampleCountFlags::TYPE_1;
        // Shaders can look at the first layer of an array, or at an image as the only layer
        // of one.
        let flat = [vk::ImageViewType::TYPE_2D, vk::ImageViewType::TYPE_2D_ARRAY];
        let single = expected == vk::ImageViewType::TYPE_2D;
        if shape != expected && !(flat.contains(&shape) && flat.contains(&expected))
            || samples != matches!(s.kind, abi::KIND_SAMPLES | abi::KIND_INPUT_SAMPLES)
            || (compares && (!view.is_depth || view.is_stencil()))
            || compares != sampler.is_some_and(|s| s.compare.is_some())
        {
            return Err(Error::InvalidRange);
        }
        Ok(Texture::Image {
            image,
            view,
            sampler,
            single,
        })
    }
}

/// Texels that a compute shader loads and stores one by one. It holds the memory.
pub(in crate::device) struct Stored {
    pub bound: abi::BoundImage,
    pub memory: Arc<memory::Allocation>,
    /// None for those of a buffer.
    image: Option<Arc<image::Binding>>,
}

// SAFETY: the address is that of a buffer object, which the memory keeps.
unsafe impl Send for Stored {}
unsafe impl Sync for Stored {}

impl Stored {
    /// A dispatch changes them. Those that sample the image have to look again.
    pub(in crate::device) fn written(&self) {
        if let Some(image) = &self.image {
            image.written();
        }
    }
}

/// A texture that a shader reads. It holds the memory.
pub(in crate::device) enum Texture {
    Image {
        image: Arc<image::Binding>,
        view: Arc<rendering::View>,
        sampler: Option<sampling::Settings>,
        /// The shader knows no layers.
        single: bool,
    },
    Buffer(texels::Resolved),
}

impl Texture {
    pub(in crate::device) fn memory(&self) -> &Arc<memory::Allocation> {
        match self {
            Self::Image { image, .. } => &image.backing.memory,
            Self::Buffer(texels) => &texels.memory,
        }
    }

    /// What of the memory belongs to the whole image or buffer.
    pub(super) fn range(&self) -> Range<u64> {
        match self {
            Self::Image { image, .. } => image.range(),
            Self::Buffer(texels) => texels.range(),
        }
    }

    pub(in crate::device) fn describe(&self) -> Resolve<abi::BoundTexture> {
        let (image, view, sampler, single) = match self {
            Self::Image {
                image,
                view,
                sampler,
                single,
            } => (image, view, sampler, *single),
            Self::Buffer(texels) => return Ok(texels.describe()),
        };
        let mut mip_offsets = [0u64; abi::MAX_MIPS];
        let mut mip_pitches = [0u32; abi::MAX_MIPS];
        let cnt = (view.count as usize).min(abi::MAX_MIPS);
        let base_lvl = image.level(view.first).map_err(|_| Error::InvalidRange)?;
        let base_size = base_lvl.size;
        // A single layer is a plain image that starts further on. The
        // GPU can read it where it is.
        let layers = if single { 1 } else { view.layer_count };
        let (base_layer, skip) = match layers {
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
        // The samples follow each other, as layers do.
        let samples = image.samples.as_raw();
        let (has_sampler, sampler) = match sampler {
            Some(s) => (
                1u32,
                abi::SamplerDesc {
                    min_filter: s.min.as_raw() as u32,
                    mag_filter: s.mag.as_raw() as u32,
                    mipmap_mode: s.mip.as_raw() as u32 | s.more,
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
        // The stencil is the last byte of a pixel.
        let (format, swizzle) = match view.is_stencil() {
            true => (
                vk::Format::R8G8B8A8_UINT,
                view.swizzle.map(|lane| match lane {
                    0 => 3,
                    1 | 2 => 4,
                    3 => 5,
                    constant => constant,
                }),
            ),
            false => (image.format, view.swizzle),
        };
        Ok(abi::BoundTexture {
            bo: image.backing.memory.bo,
            base_offset: mip_offsets[0],
            image_uid: image.uid,
            image_gen: image.writes(),
            width: base_size[0],
            height: base_size[1],
            mip_count: cnt as u32,
            base_layer,
            layer_count: match image.volume_depth {
                Some(_) => base_lvl.depth,
                None => layers * samples,
            },
            format: format.as_raw() as u32,
            view_type: match view.view_type {
                _ if samples != 1 => abi::VIEW_TYPE_2D_ARRAY,
                _ if single => abi::VIEW_TYPE_2D,
                vk::ImageViewType::TYPE_1D_ARRAY => abi::VIEW_TYPE_2D_ARRAY,
                other => other.as_raw() as u32,
            },
            is_render_target: u32::from(image.sample_in_place()),
            swizzle,
            has_sampler,
            layer_stride: match image.volume_depth {
                Some(_) => base_lvl.bytes,
                None if samples != 1 => base_lvl.bytes / u64::from(samples),
                None => image.layer_stride,
            },
            mip_offsets,
            mip_pitches,
            sampler,
        })
    }
}
