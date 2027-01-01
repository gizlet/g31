//! Vulkan combined image samplers. Recording captures a descriptor-set
//! reference. Queue admission resolves its current image and copies the
//! complete sampler state without retaining any caller-owned pointers.
use super::*;

use std::sync::Weak;
use vk::{Filter, SamplerAddressMode as Wrap, SamplerMipmapMode as Mip};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Settings {
    pub min: Filter,
    pub mag: Filter,
    pub mip: Mip,
    // Validated VkSamplerAddressMode (0..=4) and VkCompareOp (0..=7).
    // These bytes also live in every queued graphics invocation.
    pub wrap: [u8; 3],
    pub compare: Option<u8>,
    pub border: vk::BorderColor,
    // Finite floats, stored as bits for layout-compatibility comparisons.
    pub bias: u32,
    pub min_lod: u32,
    pub max_lod: u32,
    /// The bits of `SamplerDesc::mipmap_mode` beside the mode. The older paths know none.
    pub more: u32,
}
impl Settings {
    pub fn blit(filter: Filter) -> Self {
        Self {
            min: filter,
            mag: filter,
            mip: Mip::NEAREST,
            wrap: [Wrap::CLAMP_TO_EDGE.as_raw() as u8; 3],
            compare: None,
            border: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            bias: 0,
            min_lod: 0,
            max_lod: 0,
            more: 0,
        }
    }
    /// For the core. Only volumes have a third coordinate.
    pub fn describe(&self, volume: bool) -> g31_abi::vk::SamplerDesc {
        g31_abi::vk::SamplerDesc {
            min_filter: self.min.as_raw() as u32,
            mag_filter: self.mag.as_raw() as u32,
            mipmap_mode: self.mip.as_raw() as u32 | self.more,
            address_u: u32::from(self.wrap[0]),
            address_v: self.wrap[1],
            address_w: if volume { self.wrap[2] } else { 0 },
            compare_enable: u8::from(self.compare.is_some()),
            compare_op: self.compare.unwrap_or(0),
            border_color: self.border.as_raw() as u32,
            min_lod: f32::from_bits(self.min_lod),
            max_lod: f32::from_bits(self.max_lod),
            mip_lod_bias: f32::from_bits(self.bias),
        }
    }
    /// `volume` if the core has textures with a depth, `modern` if it has all modes.
    fn from_info(s: &vk::SamplerCreateInfo<'_>, volume: bool, modern: bool) -> Result<Self> {
        use g31_abi::vk::{SAMPLER_ANISOTROPY, SAMPLER_IN_TEXELS};
        if s.s_type != vk::StructureType::SAMPLER_CREATE_INFO {
            return Err(INVALID);
        }
        let in_texels = s.unnormalized_coordinates != 0;
        let ratio = match s.anisotropy_enable {
            0 => 0,
            _ if (1.0..=16.).contains(&s.max_anisotropy) => s.max_anisotropy as u32,
            _ => return Err(INVALID),
        };
        let more = ratio << SAMPLER_ANISOTROPY | if in_texels { SAMPLER_IN_TEXELS } else { 0 };
        if !s.flags.is_empty()
            || more != 0 && !modern
            || (s.compare_enable != 0
                && (!volume
                    || s.compare_enable != vk::TRUE
                    || !(0..=7).contains(&s.compare_op.as_raw())))
            || ![s.mag_filter, s.min_filter]
                .into_iter()
                .all(|v| matches!(v, Filter::NEAREST | Filter::LINEAR))
            || !matches!(s.mipmap_mode, Mip::NEAREST | Mip::LINEAR)
            || ![s.address_mode_u, s.address_mode_v, s.address_mode_w]
                .into_iter()
                .all(|v| {
                    matches!(
                        v,
                        Wrap::REPEAT
                            | Wrap::MIRRORED_REPEAT
                            | Wrap::CLAMP_TO_EDGE
                            | Wrap::CLAMP_TO_BORDER
                    ) || modern && v == Wrap::MIRROR_CLAMP_TO_EDGE
                })
            || ![s.min_lod, s.max_lod, s.mip_lod_bias]
                .into_iter()
                .all(f32::is_finite)
            || s.min_lod > s.max_lod
            || s.mip_lod_bias.abs() > 16.
        {
            return Err(UNSUPPORTED);
        }
        let wrap = [
            s.address_mode_u,
            s.address_mode_v,
            // Images with coordinates in texels have no depth.
            if volume && !in_texels {
                s.address_mode_w
            } else {
                Wrap::CLAMP_TO_EDGE
            },
        ];
        let border = if wrap.contains(&Wrap::CLAMP_TO_BORDER) {
            match s.border_color.as_raw() {
                0..=5 => s.border_color,
                _ => return Err(UNSUPPORTED),
            }
        } else {
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK
        };
        Ok(Self {
            min: s.min_filter,
            mag: s.mag_filter,
            mip: s.mipmap_mode,
            wrap: wrap.map(|mode| mode.as_raw() as u8),
            compare: (s.compare_enable != 0).then_some(s.compare_op.as_raw() as u8),
            border,
            bias: s.mip_lod_bias.to_bits(),
            min_lod: s.min_lod.to_bits(),
            max_lod: s.max_lod.to_bits(),
            more,
        })
    }
}

pub(super) struct Sampler {
    pub(super) device: vk::Device,
    settings: Settings,
}
impl Object for vk::Sampler {
    type Data = Arc<Sampler>;
}
impl Sampler {
    pub(super) fn settings(&self, device: vk::Device) -> Result<Settings> {
        (self.device == device)
            .then_some(self.settings)
            .ok_or(INVALID)
    }
    pub unsafe fn immutable(device: vk::Device, sampler: vk::Sampler) -> Result<Settings> {
        unsafe { sampler.get()?.settings(device) }
    }
}

unsafe extern "system" fn create_sampler(
    d: vk::Device,
    info: *const vk::SamplerCreateInfo<'_>,
    alloc: Alloc<'_>,
    out: *mut vk::Sampler,
) -> vk::Result {
    status(|| unsafe {
        if out.is_null() || !out.is_aligned() {
            return Err(INVALID);
        }
        out.write(vk::Sampler::null());
        if !d.get()?.sampled {
            return Err(UNSUPPORTED);
        }
        let (info, logical) = (&items(info, 1)?[0], d.get()?);
        let settings = Settings::from_info(info, logical.volume_support(), logical.vk_fast)?;
        create(
            out,
            alloc,
            Arc::new(Sampler {
                device: d,
                settings,
            }),
        )
    })
}

#[derive(Clone)]
enum Source {
    Immutable(Settings),
    Dynamic(Weak<Sampler>),
}

#[derive(Clone)]
pub(super) struct Descriptor {
    pub device: vk::Device,
    view: Weak<rendering::View>,
    source: Source,
}

impl Descriptor {
    pub unsafe fn read(
        device: vk::Device,
        info: &vk::DescriptorImageInfo,
        immutable: Option<Settings>,
    ) -> Result<Self> {
        let logical = unsafe { device.get()? };
        let view = unsafe { info.image_view.get()? };
        if logical.vk_fast {
            view.sample_vk(device)?;
        } else {
            view.sample(device)?;
        }
        let source = if let Some(settings) = immutable {
            Source::Immutable(settings)
        } else {
            let sampler = unsafe { info.sampler.get()? };
            sampler.settings(device)?;
            Source::Dynamic(Arc::downgrade(sampler))
        };
        Ok(Self {
            device,
            view: Arc::downgrade(view),
            source,
        })
    }
    pub fn copy_for(mut self, immutable: Option<Settings>) -> Self {
        if let Some(s) = immutable {
            self.source = Source::Immutable(s);
        }
        self
    }
    pub fn view(&self) -> Result<Arc<rendering::View>> {
        self.view.upgrade().ok_or(INVALID)
    }
    pub fn sampler_settings(&self) -> Result<Settings> {
        match &self.source {
            Source::Immutable(s) => Ok(*s),
            Source::Dynamic(s) => s.upgrade().ok_or(INVALID)?.settings(self.device),
        }
    }
    pub fn resolve(&self) -> Result<Resolved> {
        let view = self.view.upgrade().ok_or(INVALID)?;
        let image = view.sample(self.device)?;
        let settings = match &self.source {
            Source::Immutable(s) => *s,
            Source::Dynamic(s) => s.upgrade().ok_or(INVALID)?.settings(self.device)?,
        };
        Ok(Resolved {
            image,
            settings,
            first: view.first,
            count: view.count,
        })
    }
}

pub(crate) struct Resolved {
    pub image: Arc<image::Binding>,
    pub(super) settings: Settings,
    pub first: u32,
    pub count: u32,
}

impl Resolved {
    pub fn range(&self) -> std::result::Result<std::ops::Range<u64>, Error> {
        let index = self
            .first
            .checked_add(self.count)
            .and_then(|end| end.checked_sub(1))
            .ok_or(Error::InvalidRange)?;
        let start = self
            .image
            .level(self.first)
            .map_err(|_| Error::InvalidRange)?;
        let last = self.image.level(index).map_err(|_| Error::InvalidRange)?;
        let at = self.image.backing.offset;
        Ok(at + start.offset..at + last.offset + last.bytes)
    }

    pub fn descriptor(
        &self,
        levels: &mut [g31_abi::GraphicsMip; 15],
        samples: u32,
        mask: u32,
        alpha: u32,
    ) -> std::result::Result<g31_abi::GraphicsSampling, Error> {
        let target = levels
            .get_mut(..self.count as usize)
            .filter(|s| !s.is_empty())
            .ok_or(Error::InvalidRange)?;
        for (i, slot) in target.iter_mut().enumerate() {
            let mip = self
                .image
                .level(self.first + i as u32)
                .map_err(|_| Error::InvalidRange)?;
            slot.offset = self.image.backing.offset + mip.offset;
            slot.row_pitch = mip.stride.try_into().map_err(|_| Error::InvalidRange)?;
            slot.reserved = 0;
        }
        let size = self
            .image
            .level(self.first)
            .map_err(|_| Error::InvalidRange)?
            .size;
        let s = self.settings;
        Ok(g31_abi::GraphicsSampling {
            source: self.image.backing.memory.bo,
            levels: target.as_ptr(),
            level_count: self.count,
            width: size[0],
            height: size[1],
            format: self.image.format.as_raw() as u32,
            min_filter: s.min.as_raw() as u32,
            mag_filter: s.mag.as_raw() as u32,
            mipmap_mode: s.mip.as_raw() as u32,
            address_mode_u: u32::from(s.wrap[0]),
            address_mode_v: u32::from(s.wrap[1]),
            border_color: s.border.as_raw() as u32,
            min_lod: f32::from_bits(s.min_lod),
            max_lod: f32::from_bits(s.max_lod),
            mip_lod_bias: f32::from_bits(s.bias),
            samples,
            sample_mask: mask,
            alpha_to_coverage: alpha,
        })
    }
}

pub(super) fn lookup(name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkCreateSampler" => entry!(create_sampler, vk::PFN_vkCreateSampler),
        b"vkDestroySampler" => entry!(destroy::<vk::Sampler>, vk::PFN_vkDestroySampler),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
