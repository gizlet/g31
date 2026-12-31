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

    /// `input` checks an input attachment and finds its image.
    pub(in crate::device) fn texture(
        &mut self,
        s: &abi::SamplerBinding,
        input: impl FnOnce(&rendering::View, vk::ImageLayout) -> Resolve<Arc<image::Binding>>,
    ) -> Resolve<Texture> {
        let stale = |_| Error::StaleObject;
        let set = self.set(s.img_set)?;
        if s.kind == abi::KIND_TEXEL_BUFFER {
            let texels = set.texels(s.img_binding, self.device).map_err(stale)?;
            return Ok(Texture::Buffer(texels));
        }
        let (view, layout) = set.image_view(s.img_binding).map_err(stale)?;
        let image = match s.kind {
            abi::KIND_INPUT_ATTACHMENT => input(&view, layout)?,
            _ => view.sample_vk(self.device).map_err(stale)?,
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
        Ok(Texture::Image {
            image,
            view,
            layout,
            sampler,
        })
    }
}

/// A texture that a shader reads. It holds the memory.
pub(in crate::device) enum Texture {
    Image {
        image: Arc<image::Binding>,
        view: Arc<rendering::View>,
        layout: vk::ImageLayout,
        sampler: Option<sampling::Settings>,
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

    /// The parts of an image, and the layout that they have to be in.
    pub(in crate::device) fn parts(
        &self,
    ) -> Option<(&Arc<image::Binding>, image::Parts, vk::ImageLayout)> {
        let Self::Image {
            image,
            view,
            layout,
            ..
        } = self
        else {
            return None;
        };
        let layers = view.base_layer..view.base_layer + view.layer_count;
        let parts = image.parts_of(view.first..view.first + view.count, layers);
        Some((image, parts, *layout))
    }

    pub(in crate::device) fn describe(&self) -> Resolve<abi::BoundTexture> {
        let (image, view, sampler) = match self {
            Self::Image {
                image,
                view,
                sampler,
                ..
            } => (image, view, sampler),
            Self::Buffer(texels) => return Ok(texels.describe()),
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
        Ok(abi::BoundTexture {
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
        })
    }
}
