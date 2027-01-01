//! What the shaders of Vulkan sample: images and samplers of the application, as
//! descriptors for the GPU.
use super::*;
use crate::graphics::sampling::border;
use g31_linux::{Border, LinearMip, Placement};

/// Whether samplers can compare the texels.
fn has_depth(fmt: u32) -> bool {
    matches!(
        fmt,
        VK_FMT_D16_UNORM
            | VK_FMT_X8_D24_UNORM_PACK32
            | VK_FMT_D32_SFLOAT
            | VK_FMT_D24_UNORM_S8_UINT
    )
}

fn levels_for(size: [u32; 2]) -> u32 {
    size[0].max(size[1]).checked_ilog2().map_or(0, |n| n + 1)
}

/// How many of the four channels the texels of a format have.
fn channels(format: u32) -> usize {
    match format {
        9..=15 | 70..=76 | 98..=100 | 124..=130 | 139 | 140 | 153 | 154 => 1,
        1 | 16..=22 | 77..=83 | 101..=103 | 141 | 142 | 155 | 156 => 2,
        4 | 5 | 23..=36 | 84..=90 | 104..=106 | 122 | 123 | 131 | 132 | 143 | 144 | 147 | 148 => 3,
        _ => 4,
    }
}

/// What shaders find at a border: the channels that texels do not have are as they are
/// inside of the image.
fn border_of(format: u32, color: Border) -> Border {
    let missing = channels(format)..4;
    match color {
        Border::Float(mut color) => {
            missing.for_each(|i| color[i] = if i == 3 { 1. } else { 0. });
            Border::Float(color)
        }
        Border::Integer(mut color) => {
            missing.for_each(|i| color[i] = u32::from(i == 3));
            Border::Integer(color)
        }
    }
}

pub(super) fn map_sampler(
    tex: &abi::BoundTexture,
) -> io::Result<(Sampler, SamplerParams, SamplerKey)> {
    if tex.has_sampler == 0 {
        let has_mips = tex.mip_count > 1;
        let params = SamplerParams {
            swizzle: tex.swizzle,
            min_lod: if has_mips { 0.0 } else { -1000.0 },
            max_lod: if has_mips {
                tex.mip_count.saturating_sub(1) as f32
            } else {
                1000.0
            },
            ..SamplerParams::default()
        };
        let sampler = Sampler {
            min: Filter::Nearest,
            mag: Filter::Nearest,
            mip: has_mips.then_some(Filter::Nearest),
            wrap: [Wrap::Clamp; 2],
        };
        let key = SamplerKey {
            min: 0,
            mag: 0,
            mip: u8::from(has_mips),
            wu: 2,
            wv: 2,
            ww: 2,
            compare: None,
            border: 0,
            min_lod: params.min_lod.to_bits(),
            max_lod: params.max_lod.to_bits(),
            bias: params.bias.to_bits(),
            more: 0,
            swizzle: tex.swizzle,
        };
        return Ok((sampler, params, key));
    }
    let s = &tex.sampler;
    let filter = |v: u32| match v {
        0 => Ok(Filter::Nearest),
        1 => Ok(Filter::Linear),
        _ => Err(refused!()),
    };
    let wrap = |v: u32| match v {
        0 => Ok(Wrap::Repeat),
        1 => Ok(Wrap::Mirrored),
        2 => Ok(Wrap::Clamp),
        3 => Ok(Wrap::Border),
        4 => Ok(Wrap::MirroredOnce),
        _ => Err(refused!()),
    };
    let mode = s.mipmap_mode & 0xff;
    let more = s.mipmap_mode & !0xff;
    let in_texels = more & abi::SAMPLER_IN_TEXELS != 0;
    let anisotropy = more >> abi::SAMPLER_ANISOTROPY;
    if more & !(abi::SAMPLER_IN_TEXELS | 31 << abi::SAMPLER_ANISOTROPY) != 0
        || anisotropy > 16
        || in_texels && (tex.mip_count != 1 || tex.view_type != abi::VIEW_TYPE_2D)
    {
        return Err(refused!());
    }
    let border = border_of(tex.format, border(s.border_color).unwrap_or_default());
    let wrap_r = if tex.view_type == abi::VIEW_TYPE_3D {
        wrap(u32::from(s.address_w))?
    } else {
        Wrap::Clamp
    };
    // There is nothing to compare in an image that has no depths.
    let depths = tex.view_type != abi::VIEW_TYPE_3D && has_depth(tex.format);
    let compare = match s.compare_enable {
        0 => None,
        1 if s.compare_op <= 7 => depths.then_some(s.compare_op),
        _ => return Err(refused!()),
    };
    let wrap = [wrap(s.address_u)?, wrap(u32::from(s.address_v))?];
    let sampler = Sampler {
        min: filter(s.min_filter)?,
        mag: filter(s.mag_filter)?,
        mip: (tex.mip_count > 1).then_some(filter(mode)?),
        wrap,
    };
    let border = if wrap.contains(&Wrap::Border) || wrap_r == Wrap::Border {
        border
    } else {
        Border::default()
    };
    let params = SamplerParams {
        // They also say which of the filters a texture with one level gets.
        min_lod: s.min_lod,
        max_lod: s.max_lod,
        bias: s.mip_lod_bias,
        border,
        in_texels,
        max_anisotropy: anisotropy.max(1) as u8,
        wrap_r,
        compare: compare.map(|v| map_compare(u32::from(v))),
        swizzle: tex.swizzle,
        ..SamplerParams::default()
    };
    params.validate().map_err(|_| refused!())?;
    let key = SamplerKey {
        min: s.min_filter as u8,
        mag: s.mag_filter as u8,
        mip: if sampler.mip.is_some() {
            mode as u8 + 1
        } else {
            0
        },
        wu: s.address_u as u8,
        wv: s.address_v,
        ww: s.address_w,
        compare,
        border: s.border_color as u8,
        min_lod: s.min_lod.to_bits(),
        max_lod: s.max_lod.to_bits(),
        bias: s.mip_lod_bias.to_bits(),
        more,
        swizzle: tex.swizzle,
    };
    Ok((sampler, params, key))
}

fn tex_key(tex: &abi::BoundTexture, sampler: SamplerKey) -> TexKey {
    TexKey {
        image: TexImageKey {
            uid: tex.image_uid,
            generation: tex.image_gen,
            base_offset: tex.mip_offsets[0],
            width: tex.width,
            height: tex.height,
            mip_count: tex.mip_count,
            base_layer: tex.base_layer,
            layer_count: tex.layer_count,
            format: tex.format,
            view_type: tex.view_type,
        },
        sampler,
    }
}

/// The bytes of a texel that the CPU can turn into eight bits for each channel,
/// and whether these are encoded as sRGB.
fn tile_source(fmt: u32) -> Option<(usize, bool)> {
    Some(match fmt {
        VK_FMT_R8_UNORM => (1, false),
        VK_FMT_R8G8_UNORM | VK_FMT_R5G6B5_UNORM_PACK16 | VK_FMT_R4G4B4A4_UNORM_PACK16 => (2, false),
        VK_FMT_R8G8B8A8_UNORM | VK_FMT_A8B8G8R8_UNORM_PACK32 | VK_FMT_B8G8R8A8_UNORM => (4, false),
        VK_FMT_R8G8B8A8_SRGB | VK_FMT_A8B8G8R8_SRGB_PACK32 | VK_FMT_B8G8R8A8_SRGB => (4, true),
        _ => return None,
    })
}

fn convert_texels(fmt: u32, src: &[u8], w: usize, h: usize, pitch: usize) -> io::Result<Vec<u8>> {
    match fmt {
        VK_FMT_R8_UNORM => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let r = src[y * pitch + x];
                    let d = (y * w + x) * 4;
                    out[d] = r;
                    out[d + 3] = 255;
                }
            }
            Ok(out)
        }
        VK_FMT_R8G8_UNORM => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let s = y * pitch + x * 2;
                    let d = (y * w + x) * 4;
                    out[d] = src[s];
                    out[d + 1] = src[s + 1];
                    out[d + 3] = 255;
                }
            }
            Ok(out)
        }
        VK_FMT_R5G6B5_UNORM_PACK16 => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let s = y * pitch + x * 2;
                    let v = u16::from_le_bytes([src[s], src[s + 1]]);
                    let r = ((v >> 11) & 0x1f) as u8;
                    let g = ((v >> 5) & 0x3f) as u8;
                    let b = (v & 0x1f) as u8;
                    let d = (y * w + x) * 4;
                    out[d] = (r << 3) | (r >> 2);
                    out[d + 1] = (g << 2) | (g >> 4);
                    out[d + 2] = (b << 3) | (b >> 2);
                    out[d + 3] = 255;
                }
            }
            Ok(out)
        }
        VK_FMT_R4G4B4A4_UNORM_PACK16 => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let s = y * pitch + x * 2;
                    let v = u16::from_le_bytes([src[s], src[s + 1]]);
                    let r = ((v >> 12) & 0xf) as u8;
                    let g = ((v >> 8) & 0xf) as u8;
                    let b = ((v >> 4) & 0xf) as u8;
                    let a = (v & 0xf) as u8;
                    let d = (y * w + x) * 4;
                    out[d] = r * 17;
                    out[d + 1] = g * 17;
                    out[d + 2] = b * 17;
                    out[d + 3] = a * 17;
                }
            }
            Ok(out)
        }
        VK_FMT_B8G8R8A8_UNORM | VK_FMT_B8G8R8A8_SRGB => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let s = y * pitch + x * 4;
                    let d = (y * w + x) * 4;
                    out[d] = src[s + 2];
                    out[d + 1] = src[s + 1];
                    out[d + 2] = src[s];
                    out[d + 3] = src[s + 3];
                }
            }
            Ok(out)
        }
        VK_FMT_R8G8B8A8_UNORM
        | VK_FMT_A8B8G8R8_UNORM_PACK32
        | VK_FMT_R8G8B8A8_SRGB
        | VK_FMT_A8B8G8R8_SRGB_PACK32 => {
            let row = w * 4;
            if pitch == row && src.len() >= row * h {
                Ok(src[..row * h].to_vec())
            } else {
                let mut out = vec![0u8; row * h];
                for y in 0..h {
                    out[y * row..y * row + row].copy_from_slice(&src[y * pitch..y * pitch + row]);
                }
                Ok(out)
            }
        }
        _ => Err(unsupported!()),
    }
}

/// How the GPU reads the texels of an image, and whether it decodes sRGB.
pub(super) fn texture_format(fmt: u32) -> Option<(TextureFormat, bool)> {
    use TextureFormat as F;
    Some(match fmt {
        VK_FMT_R8G8B8A8_SRGB | VK_FMT_A8B8G8R8_SRGB_PACK32 => (F::Rgba8, true),
        VK_FMT_B8G8R8A8_SRGB => (F::Bgra8, true),
        VK_FMT_R4G4B4A4_UNORM_PACK16 => (F::Rgba4444, false),
        VK_FMT_B4G4R4A4_UNORM_PACK16 => (F::Bgra4444, false),
        VK_FMT_R5G6B5_UNORM_PACK16 => (F::Rgb565, false),
        VK_FMT_A1R5G5B5_UNORM_PACK16 => (F::Bgr5A1, false),
        VK_FMT_E5B9G9R9_UFLOAT_PACK32 => (F::Rgb9E5Float, false),
        VK_FMT_D16_UNORM => (F::Z16, false),
        VK_FMT_X8_D24_UNORM_PACK32 | VK_FMT_D24_UNORM_S8_UINT => (F::Z24X8, false),
        VK_FMT_D32_SFLOAT => (F::Z32, false),
        _ => match g31_blocks::vulkan_format(fmt) {
            Some((format @ F::Block(_), srgb)) => (format, srgb),
            _ => (buffer_format(fmt)?, false),
        },
    })
}

/// The name of a format whose planes can be compressed in a render target.
fn plane_format(fmt: u32) -> Option<u32> {
    Some(u32::from_le_bytes(match fmt {
        VK_FMT_R8_UNORM => *b"R8  ",
        VK_FMT_R8G8_UNORM => *b"GR88",
        VK_FMT_R5G6B5_UNORM_PACK16 => *b"RG16",
        VK_FMT_R8G8B8A8_UNORM | VK_FMT_A8B8G8R8_UNORM_PACK32 => *b"AB24",
        VK_FMT_R8G8B8A8_SRGB => *b"SB24",
        VK_FMT_B8G8R8A8_UNORM => *b"AR24",
        VK_FMT_R16G16_SFLOAT => *b"RF16",
        VK_FMT_D16_UNORM => *b"Z16 ",
        VK_FMT_X8_D24_UNORM_PACK32 | VK_FMT_D24_UNORM_S8_UINT => *b"Z24X",
        VK_FMT_D32_SFLOAT => *b"Z32F",
        _ => return None,
    }))
}

/// How a blit reads the words of a plane that can be compressed. Those of depths with a
/// stencil are four bytes for it, so that a copy has both.
pub(super) fn words_of_plane(fmt: u32, compressed: bool) -> Option<u32> {
    match fmt {
        VK_FMT_X8_D24_UNORM_PACK32 | VK_FMT_D24_UNORM_S8_UINT => {
            plane_format(VK_FMT_R8G8B8A8_UNORM)
        }
        VK_FMT_D16_UNORM | VK_FMT_D32_SFLOAT if !compressed => None,
        _ => plane_format(fmt),
    }
}

/// The same for rows of texels.
pub(super) fn words_of_texels(fmt: u32) -> Option<(TextureFormat, bool)> {
    match fmt {
        VK_FMT_D24_UNORM_S8_UINT | VK_FMT_X8_D24_UNORM_PACK32 => {
            Some((TextureFormat::Rgba8, false))
        }
        _ => texture_format(fmt),
    }
}

/// How a buffer keeps texels of this format.
fn buffer_format(fmt: u32) -> Option<TextureFormat> {
    use TextureFormat as F;
    use g31_linux::TexelFormat as T;
    Some(match fmt {
        VK_FMT_R8_UNORM => F::R8Unorm,
        VK_FMT_R8_SNORM => F::R8Snorm,
        VK_FMT_R8_UINT => F::Texel(T::R8Uint),
        VK_FMT_R8_SINT => F::Texel(T::R8Sint),
        VK_FMT_R8G8_UNORM => F::Rg8Unorm,
        VK_FMT_R8G8_SNORM => F::Rg8Snorm,
        VK_FMT_R8G8_UINT => F::Texel(T::Rg8Uint),
        VK_FMT_R8G8_SINT => F::Texel(T::Rg8Sint),
        VK_FMT_R8G8B8A8_UNORM | VK_FMT_A8B8G8R8_UNORM_PACK32 => F::Rgba8,
        VK_FMT_R8G8B8A8_SNORM | VK_FMT_A8B8G8R8_SNORM_PACK32 => F::Rgba8Snorm,
        VK_FMT_R8G8B8A8_UINT | VK_FMT_A8B8G8R8_UINT_PACK32 => F::Texel(T::Rgba8Uint),
        VK_FMT_R8G8B8A8_SINT | VK_FMT_A8B8G8R8_SINT_PACK32 => F::Texel(T::Rgba8Sint),
        VK_FMT_B8G8R8A8_UNORM => F::Bgra8,
        VK_FMT_A2B10G10R10_UNORM_PACK32 => F::Rgb10A2Unorm,
        VK_FMT_A2B10G10R10_UINT_PACK32 => F::Rgb10A2Uint,
        VK_FMT_R16_UNORM => F::R16Unorm,
        VK_FMT_R16_SNORM => F::R16Snorm,
        VK_FMT_R16_UINT => F::Texel(T::R16Uint),
        VK_FMT_R16_SINT => F::Texel(T::R16Sint),
        VK_FMT_R16_SFLOAT => F::R16Float,
        VK_FMT_R16G16_UNORM => F::Rg16Unorm,
        VK_FMT_R16G16_SNORM => F::Rg16Snorm,
        VK_FMT_R16G16_UINT => F::Texel(T::Rg16Uint),
        VK_FMT_R16G16_SINT => F::Texel(T::Rg16Sint),
        VK_FMT_R16G16_SFLOAT => F::Rg16Float,
        VK_FMT_R16G16B16A16_UNORM => F::Rgba16Unorm,
        VK_FMT_R16G16B16A16_SNORM => F::Rgba16Snorm,
        VK_FMT_R16G16B16A16_UINT => F::Texel(T::Rgba16Uint),
        VK_FMT_R16G16B16A16_SINT => F::Texel(T::Rgba16Sint),
        VK_FMT_R16G16B16A16_SFLOAT => F::Rgba16Float,
        VK_FMT_R32_UINT => F::Texel(T::R32Uint),
        VK_FMT_R32_SINT => F::Texel(T::R32Sint),
        VK_FMT_R32_SFLOAT => F::R32Float,
        VK_FMT_R32G32_UINT => F::Texel(T::Rg32Uint),
        VK_FMT_R32G32_SINT => F::Texel(T::Rg32Sint),
        VK_FMT_R32G32_SFLOAT => F::Rg32Float,
        VK_FMT_R32G32B32A32_UINT => F::Texel(T::Rgba32Uint),
        VK_FMT_R32G32B32A32_SINT => F::Texel(T::Rgba32Sint),
        VK_FMT_R32G32B32A32_SFLOAT => F::Rgba32Float,
        VK_FMT_B10G11R11_UFLOAT_PACK32 => F::R11fG11fB10f,
        _ => return None,
    })
}

/// The images of a view with more than one of them.
fn layers_of(tex: &abi::BoundTexture) -> io::Result<Option<Layers>> {
    let count = u16::try_from(tex.layer_count).map_err(|_| refused!())?;
    Ok(match (tex.view_type, count) {
        (_, 0) => return Err(refused!()),
        (abi::VIEW_TYPE_3D, _) => Some(Layers::Volume(count)),
        (abi::VIEW_TYPE_CUBE, 6) => Some(Layers::Cube),
        (abi::VIEW_TYPE_CUBE_ARRAY, _) if count.is_multiple_of(6) => Some(Layers::Cubes(count / 6)),
        (abi::VIEW_TYPE_2D_ARRAY, 1) | (abi::VIEW_TYPE_2D, 1) => None,
        (abi::VIEW_TYPE_2D_ARRAY, _) => Some(Layers::Array(count)),
        _ => return Err(refused!()),
    })
}

/// Where the images of a view are. The slices of a volume follow each other, the
/// images of an array have all their levels together.
fn placement(tex: &abi::BoundTexture) -> io::Result<(Placement, usize)> {
    let count = tex.mip_count as usize;
    if !(1..=abi::MAX_MIPS).contains(&count) {
        return Err(refused!());
    }
    let first = u64::from(tex.base_layer).checked_mul(tex.layer_stride);
    let first = first.ok_or_else(|| refused!())?;
    let mut levels = [LinearMip::default(); abi::MAX_MIPS];
    for (i, level) in levels[..count].iter_mut().enumerate() {
        let offset = tex.mip_offsets[i].checked_add(first);
        let offset = offset.and_then(|at| u32::try_from(at).ok());
        *level = LinearMip {
            offset: offset.ok_or_else(|| refused!())?,
            row_pitch: tex.mip_pitches[i],
        };
    }
    let image = match tex.view_type {
        abi::VIEW_TYPE_3D => 0,
        _ => u32::try_from(tex.layer_stride).map_err(|_| refused!())?,
    };
    Ok((Placement { levels, image }, count))
}

/// Read what the commands so far have put into an image. A fresh upload is
/// still where it came from, with no need to wait for the copy.
fn read_texels(st: &mut SessionState, bo: &Buffer, off: u64, dst: &mut [u8]) -> io::Result<()> {
    if let Some((source, at)) = st.staged_source(bo, off, dst.len() as u64)
        && source.read_owned(at, dst, &st.active_writes).is_ok()
    {
        return Ok(());
    }
    let res = bo.mapping().reservation;
    if st.has_fence(res) || st.active_writes.iter().any(|w| w.owns(bo)) {
        st.settle(bo)?;
    }
    st.read_bo(bo, off, dst)
}

/// A view of the texels where the application has them. The GPU sees all that
/// the commands before have written, and nobody makes a copy.
fn in_place(
    device: &Device,
    st: &mut SessionState,
    tex: &abi::BoundTexture,
    bo: &Buffer,
    (sampler, params, key): (Sampler, SamplerParams, SamplerKey),
) -> io::Result<SampledImage> {
    let (placement, count) = placement(tex)?;
    let first = placement.levels[0];
    let key = RtViewKey {
        bo_gen: bo.generation(),
        offset: first.offset,
        width: tex.width,
        height: tex.height,
        stride: first.row_pitch,
        mip_count: tex.mip_count,
        view_type: tex.view_type,
        layer_count: tex.layer_count,
        layer_stride: placement.image,
        format: tex.format,
        layout: bo.storage_layout(),
        sampler: key,
    };
    let tick = st.next_tick();
    if let Some(known) = st.rt_view_cache.get_mut(&key) {
        known.last_used = tick;
        return Ok(known.view.clone());
    }
    let size = [tex.width, tex.height];
    let layers = match tex.view_type {
        abi::VIEW_TYPE_BUFFER => None,
        _ => layers_of(tex)?,
    };
    let plane = match tex.format {
        // The words of depths with a stencil, for a lookup that finds the latter.
        VK_FMT_R8G8B8A8_UINT if bo.is_afbc() => {
            Some(g31_linux::raw_fourcc(g31_linux::RawFormat::Rgba8Uint))
        }
        format => plane_format(format),
    };
    let plane = plane.filter(|_| {
        // Only these can be compressed.
        count == 1 && layers.is_none() && tex.view_type != abi::VIEW_TYPE_BUFFER
    });
    let view = if let Some(plane) = plane {
        let view = device.sample_linear_with_sampler(
            bo,
            first.offset,
            size,
            first.row_pitch,
            plane,
            sampler,
        )?;
        match params == SamplerParams::default() {
            true => view,
            false => device.resample(&view, sampler, params)?,
        }
    } else if bo.is_afbc() {
        return Err(refused!());
    } else {
        let format = texture_format(tex.format).ok_or_else(|| unsupported!())?;
        match layers {
            Some(layers) => device
                .sample_placed(bo, size, layers, count, &placement, format, sampler, params)?,
            None => {
                let levels = &placement.levels[..count];
                device.sample_mips(bo, size, levels, format.0, format.1, sampler, params)?
            }
        }
    };
    st.insert_rt_view(key, view.clone());
    Ok(view)
}

/// For how many passes each image has been the same. Many applications fill every level
/// with a command of its own and never change the image again. Others show a picture once.
#[derive(Default)]
pub(super) struct Settling {
    pass: u64,
    images: FastMap<u64, Settled>,
    /// The bytes of texels that the current pass has copied into tiles.
    copied: usize,
}

struct Settled {
    generation: u64,
    /// The last pass that has read the image.
    pass: u64,
    passes: u32,
}

impl Settling {
    /// An image that stays the same for so many passes seems to be complete.
    const PASSES: u32 = 4;
    const MOST: usize = 4096;
    /// After so many passes without it nobody seems to need an image.
    const IDLE: u64 = 256;
    /// The CPU copies images into tiles, which takes it some milliseconds for a megabyte.
    /// A pass with many new ones leaves the rest of them to those that follow.
    const ROOM: usize = 1 << 20;

    pub fn next_pass(&mut self) {
        self.pass += 1;
        self.copied = 0;
    }

    /// Whether the current pass can copy so many bytes. One image can have more.
    fn has_room(&mut self, bytes: usize) -> bool {
        let room = self.copied == 0 || self.copied + bytes <= Self::ROOM;
        if room {
            self.copied += bytes;
        }
        room
    }

    /// Whether nothing seems to change the texels any more.
    fn is_complete(&mut self, tex: &abi::BoundTexture) -> bool {
        if self.images.len() >= Self::MOST && !self.images.contains_key(&tex.image_uid) {
            let pass = self.pass;
            self.images
                .retain(|_, image| image.pass + Self::IDLE >= pass);
            if self.images.len() >= Self::MOST {
                self.images.clear();
            }
        }
        let start = Settled {
            generation: tex.image_gen,
            pass: self.pass,
            passes: 1,
        };
        let image = self.images.entry(tex.image_uid).or_insert(start);
        if image.generation != tex.image_gen {
            (image.generation, image.passes) = (tex.image_gen, 1);
        } else if image.pass != self.pass {
            image.passes = image.passes.saturating_add(1);
        }
        image.pass = self.pass;
        image.passes >= Self::PASSES
    }
}

/// Whether the texels of an image can have a copy in tiles that is worth it. The GPU
/// reads tiles faster from most directions.
fn fits_tiles(tex: &abi::BoundTexture) -> bool {
    let size = [tex.width, tex.height];
    tex.is_render_target == 0
        && !matches!(tex.view_type, abi::VIEW_TYPE_3D | abi::VIEW_TYPE_BUFFER)
        && tile_source(tex.format).is_some()
        && size.iter().all(|&n| n >= 32)
        && (tex.mip_count == 1 || tex.mip_count == levels_for(size))
}

/// What is known about the compressed copy of an image.
enum Found {
    Copy(Box<(SampledImage, Arc<TextureCharge>)>),
    /// There may be one later.
    Later,
    Never,
}

/// Look for the compressed copy of an image that seems to be complete, or ask for it.
fn find_smaller(
    device: &Device,
    budget: &Arc<AtomicUsize>,
    st: &mut SessionState,
    (tex, key): (&abi::BoundTexture, &TexImageKey),
    bo: &Buffer,
) -> io::Result<Found> {
    if let Some(known) = st.smaller.get(key) {
        let Some(copy) = known else {
            return Ok(Found::Never);
        };
        let found = match copy.get() {
            None => return Ok(Found::Later),
            Some(None) => Found::Never,
            Some(Some(copy)) => Found::Copy(Box::new(copy.clone())),
        };
        // The cache of textures keeps it from now on.
        st.smaller.remove(key);
        if matches!(found, Found::Never) {
            st.smaller.insert(*key, None);
        }
        return Ok(found);
    }
    let single = tex.view_type == abi::VIEW_TYPE_2D && tex.layer_count == 1 && tex.mip_count == 1;
    let four = matches!(tile_source(tex.format), Some((4, _)));
    let size = [tex.width, tex.height];
    let copy = if single && four && !bo.is_afbc() {
        let (placement, _) = placement(tex)?;
        let (format, srgb) = texture_format(tex.format).ok_or_else(|| unsupported!())?;
        let (sampler, params) = (Sampler::NEAREST, SamplerParams::default());
        let levels = &placement.levels[..1];
        let image = device.sample_mips(bo, size, levels, format, srgb, sampler, params)?;
        Smaller::of(device, &image, size, budget, TEX_BUDGET_BYTES)
    } else {
        None
    };
    let found = match copy {
        Some(_) => Found::Later,
        None => Found::Never,
    };
    if st.smaller.len() >= Settling::MOST {
        st.smaller.clear();
    }
    // Nobody asks for the older texels of the image again.
    st.smaller
        .retain(|old, _| old.uid != key.uid || old.generation == key.generation);
    st.smaller.insert(*key, copy);
    Ok(found)
}

/// A copy of the texels in tiles, or nothing if there is no room for it.
fn in_tiles(
    device: &Device,
    budget: &Arc<AtomicUsize>,
    st: &mut SessionState,
    tex: &abi::BoundTexture,
    bo: &Buffer,
    (sampler, params): (Sampler, SamplerParams),
) -> io::Result<Option<(SampledImage, Arc<TextureCharge>)>> {
    let (bpp, srgb) = tile_source(tex.format).ok_or_else(|| unsupported!())?;
    let (layers, (placement, levels)) = (layers_of(tex)?, placement(tex)?);
    let size = [tex.width, tex.height];
    let images = layers.map_or(1, |_| tex.layer_count as usize);
    // The smallest packing would be known only later, but this is close.
    let most = match layers {
        None => utiled_texture_bytes(size, levels, g31_linux::Packing::RGBA8)?,
        Some(layers) => {
            let texels = Texels::Tiles(g31_linux::Packing::RGBA8);
            Device::image_bytes(size, layers, levels, texels)?
        }
    };
    let page = device.info().page_size;
    if TextureCharge::reserve(budget, TEX_BUDGET_BYTES, most, page).is_err() {
        return Ok(None);
    }
    let mut all = Vec::with_capacity(images * levels);
    let mut rows = Vec::new();
    for image in 0..images {
        for (i, level) in placement.levels[..levels].iter().enumerate() {
            let [w, h] = size.map(|n| (n >> i).max(1) as usize);
            let pitch = level.row_pitch as usize;
            if pitch < w * bpp {
                return Err(refused!());
            }
            let at = u64::from(level.offset) + image as u64 * u64::from(placement.image);
            rows.resize(pitch * h, 0);
            read_texels(st, bo, at, &mut rows)?;
            all.push(convert_texels(tex.format, &rows, w, h, pitch)?);
        }
    }
    let refs: Vec<&[u8]> = all.iter().map(Vec::as_slice).collect();
    let border = sampler.wrap.contains(&Wrap::Border);
    let packing = if srgb || border {
        g31_linux::Packing::RGBA8
    } else {
        g31_linux::Packing::smallest(&refs)
    };
    let bytes = match layers {
        None => utiled_texture_bytes(size, levels, packing)?,
        Some(layers) => Device::image_bytes(size, layers, levels, Texels::Tiles(packing))?,
    };
    let Ok(charge) = TextureCharge::reserve(budget, TEX_BUDGET_BYTES, bytes, page) else {
        return Ok(None);
    };
    let view = match layers {
        None => device.upload_utiled(size, &refs, packing, sampler, params, srgb, &charge)?,
        Some(layers) => device.upload_images(
            size,
            layers,
            levels,
            Texels::Tiles(packing),
            |image, level| Ok(refs[image * levels + level]),
            sampler,
            params,
            srgb,
        )?,
    };
    Ok(Some((view, charge)))
}

/// The view of a texture, its key, and the reservation of its memory if the GPU
/// reads the texels there.
fn resolve_single_texture(
    device: &Device,
    budget: &Arc<AtomicUsize>,
    st: &mut SessionState,
    tex: &abi::BoundTexture,
) -> io::Result<(SampledImage, TexKey, Option<u64>)> {
    if tex.bo.is_null() || !tex.bo.cast::<Buffer>().is_aligned() {
        return Err(refused!());
    }
    // SAFETY: caller keeps BO handle live across the FFI call.
    let bo = unsafe { &*tex.bo.cast::<Buffer>() };
    let (sampler, params, skey) = map_sampler(tex)?;
    let key = tex_key(tex, skey);
    if fits_tiles(tex) && st.settling.is_complete(tex) {
        let tick = st.next_tick();
        if let Some(known) = st.tex_cache.get_mut(&key) {
            known.last_used = tick;
            return Ok((known.view.clone(), key, None));
        }
        // The same image with another sampler shares the texels, for which the
        // first view has paid.
        let base = st.tex_base_cache.get(&key.image);
        if let Some(base) = base.filter(|v| v.serves(sampler)).cloned() {
            let view = device.resample(&base, sampler, params)?;
            st.insert_tex(key, view.clone(), None);
            return Ok((view, key, None));
        }
        let bytes = 4 * tex.width as usize * tex.height as usize * tex.layer_count as usize;
        let copy = match find_smaller(device, budget, st, (tex, &key.image), bo)? {
            Found::Copy(copy) => {
                let (image, charge) = *copy;
                let view = device.resample(&image, sampler, params)?;
                st.tex_base_cache.insert(key.image, image);
                Some((view, charge))
            }
            Found::Never if st.settling.has_room(bytes) => {
                in_tiles(device, budget, st, tex, bo, (sampler, params))?
            }
            _ => None,
        };
        if let Some((view, charge)) = copy {
            // Nobody asks for the older texels of the image again.
            let current = |k: &TexImageKey| k.uid != tex.image_uid || k.generation == tex.image_gen;
            st.tex_cache.retain(|k, _| current(&k.image));
            st.tex_base_cache.retain(|k, _| current(k));
            st.insert_tex(key, view.clone(), Some(charge));
            return Ok((view, key, None));
        }
    }
    let view = in_place(device, st, tex, bo, (sampler, params, skey))?;
    Ok((view, key, Some(bo.mapping().reservation)))
}

fn combine_cached_multi_view(
    device: &Device,
    st: &mut SessionState,
    refs: &[&SampledImage],
) -> io::Result<SampledImage> {
    if refs.len() == 1 {
        return Ok(refs[0].clone());
    }
    if refs.len() <= 8 {
        let mut gens = [0u64; 8];
        for (i, v) in refs.iter().enumerate() {
            gens[i] = v.descriptor_generation();
        }
        let len = refs.len() as u8;
        if let Some(pos) = st
            .multi_view_cache
            .iter()
            .position(|e| e.len == len && e.gens[..refs.len()] == gens[..refs.len()])
        {
            if pos != 0 {
                st.multi_view_cache[..=pos].rotate_right(1);
            }
            return Ok(st.multi_view_cache[0].view.clone());
        }
        let combined = device.sample_multi(refs)?;
        if st.multi_view_cache.len() >= 64 {
            st.multi_view_cache.pop();
        }
        st.multi_view_cache.insert(
            0,
            CachedMultiView {
                gens,
                len,
                view: combined.clone(),
            },
        );
        return Ok(combined);
    }
    device.sample_multi(refs)
}

pub(super) fn resolve_draw_texture(
    device: &Device,
    budget: &Arc<AtomicUsize>,
    st: &mut SessionState,
    textures: &[abi::BoundTexture],
    sampled_rt_res: &mut Vec<(u64, Handle)>,
    sampler_map: Option<&[usize]>,
) -> io::Result<Option<SampledImage>> {
    if let Some(slots) = sampler_map {
        // Resolve every original resource before compacting the sampler table.
        // Even inactive views retain the original RAW/WAR reservation fences.
        if textures.len() <= 8 && slots.len() <= 8 {
            let mut views_buf: [Option<SampledImage>; 8] = std::array::from_fn(|_| None);
            for (idx, t) in textures.iter().enumerate() {
                let (view, _, rt) = resolve_single_texture(device, budget, st, t)?;
                if let Some(res) = rt {
                    sampled_rt_res.push((res, t.bo));
                }
                views_buf[idx] = Some(view);
            }
            if slots.is_empty() {
                return Ok(None);
            }
            if slots.len() == 1 {
                let v = views_buf
                    .get_mut(slots[0])
                    .and_then(Option::take)
                    .ok_or_else(|| refused!())?;
                return Ok(Some(v));
            }
            let mut refs_buf = [std::mem::MaybeUninit::<&SampledImage>::uninit(); 8];
            for (out_i, &src_i) in slots.iter().enumerate() {
                let v = views_buf
                    .get(src_i)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| refused!())?;
                refs_buf[out_i].write(v);
            }
            // SAFETY: `0..slots.len()` initialized above.
            let refs: &[&SampledImage] = unsafe {
                std::slice::from_raw_parts(refs_buf.as_ptr().cast::<&SampledImage>(), slots.len())
            };
            return combine_cached_multi_view(device, st, refs).map(Some);
        }
        let mut views = Vec::with_capacity(textures.len());
        for t in textures {
            let (view, _, rt) = resolve_single_texture(device, budget, st, t)?;
            if let Some(res) = rt {
                sampled_rt_res.push((res, t.bo));
            }
            views.push(view);
        }
        if slots.is_empty() {
            return Ok(None);
        }
        let selected = slots
            .iter()
            .map(|&i| views.get(i).ok_or(io::ErrorKind::InvalidInput))
            .collect::<Result<Vec<_>, _>>()?;
        return combine_cached_multi_view(device, st, &selected).map(Some);
    }
    if textures.is_empty() {
        return Ok(None);
    }
    if textures.len() == 1 {
        let (view, _, rt) = resolve_single_texture(device, budget, st, &textures[0])?;
        if let Some(r) = rt {
            sampled_rt_res.push((r, textures[0].bo));
        }
        return Ok(Some(view));
    }
    if textures.len() <= 8 {
        let mut keys_buf = [std::mem::MaybeUninit::<TexKey>::uninit(); 8];
        if textures
            .iter()
            .all(|t| t.is_render_target == 0 && st.settling.is_complete(t))
        {
            let mut keys_ok = true;
            for (idx, t) in textures.iter().enumerate() {
                if let Ok((_, _, skey)) = map_sampler(t) {
                    keys_buf[idx].write(tex_key(t, skey));
                } else {
                    keys_ok = false;
                    break;
                }
            }
            if keys_ok {
                // SAFETY: all `textures.len()` entries were initialized above and `TexKey: Copy`.
                let keys_slice: &[TexKey] = unsafe {
                    std::slice::from_raw_parts(keys_buf.as_ptr().cast::<TexKey>(), textures.len())
                };
                if let Some(pos) = st
                    .multi_tex_cache
                    .iter()
                    .position(|e| e.keys.as_slice() == keys_slice)
                {
                    if pos != 0 {
                        st.multi_tex_cache[..=pos].rotate_right(1);
                    }
                    return Ok(Some(st.multi_tex_cache[0].view.clone()));
                }
            }
        }
        let mut views_buf: [Option<SampledImage>; 8] = std::array::from_fn(|_| None);
        let mut all_static = true;
        for (idx, t) in textures.iter().enumerate() {
            let (v, k, rt) = resolve_single_texture(device, budget, st, t)?;
            if let Some(r) = rt {
                sampled_rt_res.push((r, t.bo));
                all_static = false;
            }
            views_buf[idx] = Some(v);
            keys_buf[idx].write(k);
        }
        // SAFETY: `0..textures.len()` were initialized in the loop above and `TexKey: Copy`.
        let keys_slice: &[TexKey] = unsafe {
            std::slice::from_raw_parts(keys_buf.as_ptr().cast::<TexKey>(), textures.len())
        };
        if all_static
            && let Some(pos) = st
                .multi_tex_cache
                .iter()
                .position(|e| e.keys.as_slice() == keys_slice)
        {
            if pos != 0 {
                st.multi_tex_cache[..=pos].rotate_right(1);
            }
            return Ok(Some(st.multi_tex_cache[0].view.clone()));
        }
        let mut refs_buf = [std::mem::MaybeUninit::<&SampledImage>::uninit(); 8];
        for idx in 0..textures.len() {
            refs_buf[idx].write(views_buf[idx].as_ref().unwrap());
        }
        // SAFETY: `0..textures.len()` initialized above.
        let refs: &[&SampledImage] = unsafe {
            std::slice::from_raw_parts(refs_buf.as_ptr().cast::<&SampledImage>(), textures.len())
        };
        let combined = combine_cached_multi_view(device, st, refs)?;
        if all_static {
            if st.multi_tex_cache.len() >= MULTI_TEX_CACHE_CAP {
                st.multi_tex_cache.pop();
            }
            st.multi_tex_cache.insert(
                0,
                CachedMultiTex {
                    keys: keys_slice.to_vec(),
                    view: combined.clone(),
                },
            );
        }
        return Ok(Some(combined));
    }
    let mut views = Vec::with_capacity(textures.len());
    let mut keys = Vec::with_capacity(textures.len());
    let mut all_static = true;
    for t in textures {
        let (v, k, rt) = resolve_single_texture(device, budget, st, t)?;
        if let Some(r) = rt {
            sampled_rt_res.push((r, t.bo));
            all_static = false;
        }
        views.push(v);
        keys.push(k);
    }
    if all_static && let Some(pos) = st.multi_tex_cache.iter().position(|e| e.keys == keys) {
        if pos != 0 {
            st.multi_tex_cache[..=pos].rotate_right(1);
        }
        return Ok(Some(st.multi_tex_cache[0].view.clone()));
    }
    let refs: Vec<&SampledImage> = views.iter().collect();
    let combined = device.sample_multi(&refs)?;
    if all_static {
        if st.multi_tex_cache.len() >= MULTI_TEX_CACHE_CAP {
            st.multi_tex_cache.pop();
        }
        st.multi_tex_cache.insert(
            0,
            CachedMultiTex {
                keys,
                view: combined.clone(),
            },
        );
    }
    Ok(Some(combined))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn texture() -> abi::BoundTexture {
        let mut t = abi::BoundTexture {
            width: 17,
            height: 9,
            mip_count: 2,
            base_layer: 1,
            layer_count: 1,
            layer_stride: 512,
            ..Default::default()
        };
        t.mip_offsets[..2].copy_from_slice(&[64, 448]);
        t.mip_pitches[..2].copy_from_slice(&[128, 64]);
        t
    }

    #[test]
    fn compressed_mips_keep_padding_and_check_the_full_source_span() {
        let mut t = texture();
        for token in [147, 148, 151, 152, 157, 158, 183, 184] {
            let (format, _) = texture_format(token).unwrap();
            let (Placement { levels, image }, n) = placement(&t).unwrap();
            assert_eq!((n, levels[0].offset, levels[1].offset), (2, 576, 960));
            assert_eq!(image, 512);
            assert!(g31_linux::validate_mips([17, 9], &levels[..n], format, 1024).is_ok());
            assert!(g31_linux::validate_mips([17, 9], &levels[..n], format, 1023).is_err());
        }
        t.mip_count = 0;
        assert!(placement(&t).is_err());
        t.mip_count = 1;
        t.layer_stride = u64::MAX;
        assert!(placement(&t).is_err());
        t.layer_stride = u64::from(u32::MAX);
        assert!(placement(&t).is_err());
    }

    #[test]
    fn views_have_the_images_of_their_type() {
        let of = |view_type, layer_count| {
            layers_of(&abi::BoundTexture {
                view_type,
                layer_count,
                ..texture()
            })
        };
        assert_eq!(of(abi::VIEW_TYPE_2D, 1).unwrap(), None);
        assert_eq!(of(abi::VIEW_TYPE_2D_ARRAY, 1).unwrap(), None);
        assert_eq!(
            of(abi::VIEW_TYPE_2D_ARRAY, 7).unwrap(),
            Some(Layers::Array(7))
        );
        assert_eq!(of(abi::VIEW_TYPE_CUBE, 6).unwrap(), Some(Layers::Cube));
        assert_eq!(of(abi::VIEW_TYPE_3D, 1).unwrap(), Some(Layers::Volume(1)));
        for (view, count) in [
            (abi::VIEW_TYPE_2D, 2),
            (abi::VIEW_TYPE_2D, 0),
            (abi::VIEW_TYPE_CUBE, 5),
            (abi::VIEW_TYPE_2D_ARRAY, 1 << 16),
            (0, 1),
        ] {
            assert!(of(view, count).is_err());
        }
        // The slices of a volume need no distance.
        let mut volume = texture();
        volume.view_type = abi::VIEW_TYPE_3D;
        volume.base_layer = 0;
        assert_eq!(placement(&volume).unwrap().0.image, 0);
    }

    #[test]
    fn only_texels_that_nobody_changes_get_tiles() {
        let still = abi::BoundTexture {
            width: 64,
            height: 32,
            mip_count: 7,
            layer_count: 1,
            format: VK_FMT_B8G8R8A8_SRGB,
            image_gen: 1,
            ..Default::default()
        };
        assert!(fits_tiles(&still));
        type Change = fn(&mut abi::BoundTexture);
        let changes: [Change; 6] = [
            |t| t.is_render_target = 1,
            |t| t.width = 31,
            |t| t.mip_count = 3,
            |t| t.view_type = abi::VIEW_TYPE_3D,
            |t| t.format = VK_FMT_R16G16B16A16_SFLOAT,
            |t| t.format = VK_FMT_R8G8B8A8_UINT,
        ];
        for change in changes {
            let mut other = still;
            change(&mut other);
            assert!(!fits_tiles(&other));
        }
        let mut one = still;
        one.mip_count = 1;
        assert!(fits_tiles(&one));

        // The image has to stay the same for some passes, however often each of them
        // reads it.
        let mut settling = Settling::default();
        assert!(!settling.is_complete(&still));
        let mut filled = abi::BoundTexture {
            image_uid: 5,
            image_gen: 7,
            ..still
        };
        let passes = |settling: &mut Settling, filled: &abi::BoundTexture| {
            (0..8).position(|_| {
                settling.next_pass();
                settling.is_complete(filled);
                settling.is_complete(filled)
            })
        };
        assert_eq!(passes(&mut settling, &filled), Some(3));
        assert_eq!(passes(&mut settling, &filled), Some(0));
        filled.image_gen = 8;
        assert_eq!(passes(&mut settling, &filled), Some(3));

        // One large image, or several small ones in one pass.
        assert!(settling.has_room(Settling::ROOM * 3));
        assert!(!settling.has_room(1));
        settling.next_pass();
        assert!(settling.has_room(Settling::ROOM / 2) && settling.has_room(Settling::ROOM / 2));
        assert!(!settling.has_room(1));
    }

    #[test]
    fn images_that_nobody_reads_any_more_make_room() {
        let mut settling = Settling::default();
        let image = |image_uid| abi::BoundTexture {
            image_uid,
            image_gen: 1,
            ..Default::default()
        };
        for number in 0..Settling::MOST as u64 {
            settling.is_complete(&image(number));
        }
        for _ in 0..=Settling::IDLE {
            settling.next_pass();
            settling.is_complete(&image(7));
        }
        settling.is_complete(&image(1 << 40));
        assert_eq!(settling.images.len(), 2);
        assert!(settling.is_complete(&image(7)));
    }

    #[test]
    fn every_format_has_the_size_of_its_texels() {
        use TextureFormat as F;
        for (vulkan, bytes) in [
            (VK_FMT_R8_SNORM, 1),
            (VK_FMT_R8G8_UINT, 2),
            (VK_FMT_B4G4R4A4_UNORM_PACK16, 2),
            (VK_FMT_A1R5G5B5_UNORM_PACK16, 2),
            (VK_FMT_A8B8G8R8_SRGB_PACK32, 4),
            (VK_FMT_B8G8R8A8_SRGB, 4),
            (VK_FMT_A2B10G10R10_UINT_PACK32, 4),
            (VK_FMT_B10G11R11_UFLOAT_PACK32, 4),
            (VK_FMT_E5B9G9R9_UFLOAT_PACK32, 4),
            (VK_FMT_R16G16B16A16_SINT, 8),
            (VK_FMT_R32G32_SFLOAT, 8),
            (VK_FMT_R32G32B32A32_UINT, 16),
            (VK_FMT_D16_UNORM, 2),
            (VK_FMT_X8_D24_UNORM_PACK32, 4),
            (VK_FMT_D32_SFLOAT, 4),
            (147, 8),
            (184, 16),
        ] {
            let (format, srgb) = texture_format(vulkan).unwrap();
            assert_eq!(format.block_bytes(), bytes, "{vulkan}");
            assert_eq!(srgb, matches!(vulkan, 50 | 57 | 184), "{vulkan}");
        }
        assert_eq!(texture_format(VK_FMT_R8G8B8_UNORM), None);
        // The ones that the CPU converts mean the same for the GPU.
        for vulkan in [9, 16, 4, 2, 37, 43, 44, 50, 51, 57] {
            let (bytes, srgb) = tile_source(vulkan).unwrap();
            let (format, same) = texture_format(vulkan).unwrap();
            assert_eq!((format.block_bytes(), same), (bytes as u32, srgb));
            assert!(format != F::Rgba8 || bytes == 4);
        }
    }

    #[test]
    fn volume_wrap_and_compare_samplers_have_distinct_cache_keys() {
        let mut texture = abi::BoundTexture {
            format: VK_FMT_R8G8B8A8_UNORM,
            view_type: abi::VIEW_TYPE_3D,
            has_sampler: 1,
            sampler: abi::SamplerDesc {
                min_filter: 1,
                mag_filter: 1,
                address_w: 0,
                ..Default::default()
            },
            ..Default::default()
        };
        let (_, p, repeat) = map_sampler(&texture).unwrap();
        assert_eq!(p.wrap_r, Wrap::Repeat);
        texture.sampler.address_w = 2;
        let (_, p, clamp) = map_sampler(&texture).unwrap();
        assert_eq!(p.wrap_r, Wrap::Clamp);
        assert!(repeat != clamp);
        texture.sampler.compare_enable = 1;
        texture.sampler.compare_op = 3;
        assert_eq!(map_sampler(&texture).unwrap().1.compare, None);
        texture.view_type = abi::VIEW_TYPE_2D;
        assert_eq!(map_sampler(&texture).unwrap().1.compare, None);
        for fmt in [VK_FMT_D16_UNORM, VK_FMT_D24_UNORM_S8_UINT] {
            texture.format = fmt;
            texture.sampler.compare_op = 3;
            let (sampler, p, le) = map_sampler(&texture).unwrap();
            assert_eq!(sampler.min, Filter::Linear);
            assert_eq!(p.compare, Some(Compare::LessEqual));
            texture.sampler.compare_op = 6;
            let (_, p, ge) = map_sampler(&texture).unwrap();
            assert_eq!(p.compare, Some(Compare::GreaterEqual));
            assert!(le != ge);
        }
    }

    #[test]
    fn samplers_count_texels_and_look_along_slopes() {
        let mut texture = abi::BoundTexture {
            format: VK_FMT_R8G8B8A8_UNORM,
            view_type: abi::VIEW_TYPE_2D,
            mip_count: 1,
            has_sampler: 1,
            ..Default::default()
        };
        let (_, params, plain) = map_sampler(&texture).unwrap();
        assert!(!params.in_texels && params.max_anisotropy == 1);
        texture.sampler.mipmap_mode = abi::SAMPLER_IN_TEXELS;
        let (_, params, in_texels) = map_sampler(&texture).unwrap();
        assert!(params.in_texels && params.max_anisotropy == 1);
        assert!(plain != in_texels);
        texture.mip_count = 3;
        assert!(map_sampler(&texture).is_err());
        texture.sampler.mipmap_mode = 1 | 8 << abi::SAMPLER_ANISOTROPY;
        texture.sampler.address_u = 4;
        let (sampler, params, _) = map_sampler(&texture).unwrap();
        assert!(!params.in_texels && params.max_anisotropy == 8);
        assert_eq!(sampler.mip, Some(Filter::Linear));
        assert_eq!(sampler.wrap, [Wrap::MirroredOnce, Wrap::Repeat]);
        for bad in [1 << 9, 17 << abi::SAMPLER_ANISOTROPY, 2, 1 << 31] {
            texture.sampler.mipmap_mode = bad;
            assert!(map_sampler(&texture).is_err(), "{bad:#x}");
        }
    }
}
