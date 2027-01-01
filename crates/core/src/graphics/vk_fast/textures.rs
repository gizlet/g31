//! What the shaders of Vulkan sample: images and samplers of the application, as
//! descriptors for the GPU.
use super::*;

fn levels_for(size: [u32; 2]) -> u32 {
    size[0].max(size[1]).checked_ilog2().map_or(0, |n| n + 1)
}

pub(super) fn map_sampler(tex: &abi::BoundTexture) -> io::Result<(Sampler, SamplerParams, SamplerKey)> {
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
        _ => Err(refused!()),
    };
    let border = match s.border_color {
        0 => [0.0; 4],
        2 => [0.0, 0.0, 0.0, 1.0],
        4 => [1.0; 4],
        _ => [0.0; 4],
    };
    let wrap_r = if tex.view_type == abi::VIEW_TYPE_3D {
        wrap(u32::from(s.address_w))?
    } else {
        Wrap::Clamp
    };
    let compare = match s.compare_enable {
        0 => None,
        1 if s.compare_op <= 7
            && tex.view_type != abi::VIEW_TYPE_3D
            && matches!(tex.format, VK_FMT_D16_UNORM | VK_FMT_D24_UNORM_S8_UINT) =>
        {
            Some(s.compare_op)
        }
        _ => return Err(refused!()),
    };
    let wrap = [wrap(s.address_u)?, wrap(u32::from(s.address_v))?];
    let sampler = Sampler {
        min: filter(s.min_filter)?,
        mag: filter(s.mag_filter)?,
        mip: (tex.mip_count > 1).then_some(filter(s.mipmap_mode)?),
        wrap,
    };
    let (min_lod, max_lod, bias) = if sampler.mip.is_some() {
        (s.min_lod, s.max_lod, s.mip_lod_bias)
    } else {
        (-1000.0, 1000.0, 0.0)
    };
    let border = if wrap.contains(&Wrap::Border) || wrap_r == Wrap::Border {
        border
    } else {
        [0.0; 4]
    };
    let params = SamplerParams {
        min_lod,
        max_lod,
        bias,
        border,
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
            s.mipmap_mode as u8 + 1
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
        swizzle: tex.swizzle,
    };
    Ok((sampler, params, key))
}

pub(super) fn format_src_bpp(fmt: u32) -> io::Result<usize> {
    match fmt {
        VK_FMT_R8_UNORM => Ok(1),
        VK_FMT_R8G8_UNORM | VK_FMT_R5G6B5_UNORM_PACK16 | VK_FMT_R4G4B4A4_UNORM_PACK16 => Ok(2),
        VK_FMT_R8G8B8A8_UNORM
        | VK_FMT_A8B8G8R8_UNORM_PACK32
        | VK_FMT_R8G8B8A8_SRGB
        | VK_FMT_B8G8R8A8_UNORM
        | VK_FMT_R16G16_SFLOAT => Ok(4),
        VK_FMT_R16G16B16A16_SFLOAT => Ok(8),
        _ => Err(unsupported!()),
    }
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
        VK_FMT_B8G8R8A8_UNORM => {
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
        | VK_FMT_R16G16_SFLOAT
        | VK_FMT_R16G16B16A16_SFLOAT => {
            let bpp = format_src_bpp(fmt)?;
            let row = w * bpp;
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

fn direct_linear_format(fmt: u32) -> Option<(TextureFormat, bool)> {
    match fmt {
        VK_FMT_R8_UNORM => Some((TextureFormat::R8Unorm, false)),
        VK_FMT_R8G8_UNORM => Some((TextureFormat::Rg8Unorm, false)),
        VK_FMT_R5G6B5_UNORM_PACK16 => Some((TextureFormat::Rgb565, false)),
        VK_FMT_R4G4B4A4_UNORM_PACK16 => Some((TextureFormat::Rgba4444, false)),
        VK_FMT_R8G8B8A8_UNORM | VK_FMT_A8B8G8R8_UNORM_PACK32 => Some((TextureFormat::Rgba8, false)),
        VK_FMT_B8G8R8A8_UNORM => Some((TextureFormat::Bgra8, false)),
        VK_FMT_R8G8B8A8_SRGB => Some((TextureFormat::Rgba8, true)),
        VK_FMT_R16G16_SFLOAT => Some((TextureFormat::Rg16Float, false)),
        VK_FMT_R16G16B16A16_SFLOAT => Some((TextureFormat::Rgba16Float, false)),
        _ => None,
    }
}

pub(super) fn target_tex_format(fmt: u32) -> io::Result<(TextureFormat, bool)> {
    match fmt {
        VK_FMT_R8_UNORM
        | VK_FMT_R8G8_UNORM
        | VK_FMT_R5G6B5_UNORM_PACK16
        | VK_FMT_R4G4B4A4_UNORM_PACK16
        | VK_FMT_R8G8B8A8_UNORM
        | VK_FMT_A8B8G8R8_UNORM_PACK32
        | VK_FMT_B8G8R8A8_UNORM => Ok((TextureFormat::Rgba8, false)),
        VK_FMT_R8G8B8A8_SRGB => Ok((TextureFormat::Rgba8, true)),
        VK_FMT_R16G16_SFLOAT => Ok((TextureFormat::Rg16Float, false)),
        VK_FMT_R16G16B16A16_SFLOAT => Ok((TextureFormat::Rgba16Float, false)),
        _ => Err(unsupported!()),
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
        VK_FMT_R16G16B16A16_UNORM => F::Texel(T::Rgba16Unorm),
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

/// The Vulkan image already contains aligned block rows. Point the v7
/// descriptor at those same rows, including a possible nonzero base layer.
/// The image binding supplied the base mip offset but not the layer offset.
fn block_mips(
    tex: &abi::BoundTexture,
) -> io::Result<([g31_linux::LinearMip; abi::MAX_MIPS], usize)> {
    let count = tex.mip_count as usize;
    if tex.view_type != abi::VIEW_TYPE_2D
        || tex.layer_count != 1
        || !(1..=abi::MAX_MIPS).contains(&count)
    {
        return Err(unsupported!());
    }
    let layer = u64::from(tex.base_layer)
        .checked_mul(tex.layer_stride)
        .ok_or_else(|| refused!())?;
    let mut levels = [g31_linux::LinearMip::default(); abi::MAX_MIPS];
    for (i, level) in levels[..count].iter_mut().enumerate() {
        level.offset = tex.mip_offsets[i]
            .checked_add(layer)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| refused!())?;
        level.row_pitch = tex.mip_pitches[i];
    }
    Ok((levels, count))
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

/// Whether the GPU reads the texels of such an image where they are.
pub(super) fn samples_blocks(tex: &abi::BoundTexture) -> bool {
    matches!(
        g31_blocks::vulkan_format(tex.format),
        Some((TextureFormat::Block(_), _))
    )
}

/// Texels in a buffer, which the GPU reads where they are.
fn sample_row(
    device: &Device,
    st: &mut SessionState,
    tex: &abi::BoundTexture,
    bo: &Buffer,
    format: TextureFormat,
    (sampler, params, key): (Sampler, SamplerParams, SamplerKey),
) -> io::Result<SampledImage> {
    let offset = u32::try_from(tex.mip_offsets[0]).map_err(|_| refused!())?;
    let key = RtViewKey {
        bo_gen: bo.generation(),
        offset,
        width: tex.width,
        height: tex.height,
        stride: tex.mip_pitches[0],
        mip_count: 1,
        format: tex.format,
        layout: bo.storage_layout(),
        sampler: key,
    };
    st.cache_tick = st.cache_tick.wrapping_add(1);
    if let Some(known) = st.rt_view_cache.get_mut(&key) {
        known.last_used = st.cache_tick;
        return Ok(known.view.clone());
    }
    let row = g31_linux::LinearMip {
        offset,
        row_pitch: tex.mip_pitches[0],
    };
    let size = [tex.width, tex.height];
    let view = device.sample_mips(bo, size, &[row], format, false, sampler, params)?;
    st.insert_rt_view(key, view.clone());
    Ok(view)
}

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
    let ikey = TexImageKey {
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
    };
    let key = TexKey {
        image: ikey,
        sampler: skey,
    };
    if tex.view_type == abi::VIEW_TYPE_BUFFER {
        let format = buffer_format(tex.format).ok_or_else(|| unsupported!())?;
        let view = sample_row(device, st, tex, bo, format, (sampler, params, skey))?;
        return Ok((view, key, Some(bo.mapping().reservation)));
    }
    let rt_direct = (tex.is_render_target != 0
        || matches!(tex.format, VK_FMT_D16_UNORM | VK_FMT_D24_UNORM_S8_UINT))
        && (tex.view_type == abi::VIEW_TYPE_2D
            || (tex.view_type == abi::VIEW_TYPE_2D_ARRAY && tex.layer_count == 1))
        && tex.mip_count == 1
        && tex.layer_count == 1
        && tex.base_layer == 0
        && matches!(
            tex.format,
            VK_FMT_R8_UNORM
                | VK_FMT_R8G8_UNORM
                | VK_FMT_R5G6B5_UNORM_PACK16
                | VK_FMT_R8G8B8A8_UNORM
                | VK_FMT_A8B8G8R8_UNORM_PACK32
                | VK_FMT_B8G8R8A8_UNORM
                | VK_FMT_R8G8B8A8_SRGB
                | VK_FMT_R16G16_SFLOAT
                | VK_FMT_D16_UNORM
                | VK_FMT_D24_UNORM_S8_UINT
        );
    if rt_direct {
        let offset = u32::try_from(tex.mip_offsets[0]).map_err(|_| refused!())?;
        let rt_key = RtViewKey {
            bo_gen: bo.generation(),
            offset,
            width: tex.width,
            height: tex.height,
            stride: tex.mip_pitches[0],
            mip_count: 1,
            format: tex.format,
            layout: bo.storage_layout(),
            sampler: skey,
        };
        let next_tick = st.cache_tick.wrapping_add(1);
        if let Some(e) = st.rt_view_cache.get_mut(&rt_key) {
            e.last_used = next_tick;
            let view = e.view.clone();
            st.cache_tick = next_tick;
            return Ok((view, key, Some(bo.mapping().reservation)));
        }
        let fourcc = match tex.format {
            VK_FMT_R8_UNORM => u32::from_le_bytes(*b"R8  "),
            VK_FMT_R8G8_UNORM => u32::from_le_bytes(*b"GR88"),
            VK_FMT_R5G6B5_UNORM_PACK16 => u32::from_le_bytes(*b"RG16"),
            VK_FMT_R8G8B8A8_SRGB => u32::from_le_bytes(*b"SB24"),
            VK_FMT_B8G8R8A8_UNORM => u32::from_le_bytes(*b"AR24"),
            VK_FMT_R16G16_SFLOAT => u32::from_le_bytes(*b"RF16"),
            VK_FMT_D16_UNORM => u32::from_le_bytes(*b"Z16 "),
            VK_FMT_D24_UNORM_S8_UINT => u32::from_le_bytes(*b"Z24X"),
            _ => u32::from_le_bytes(*b"AB24"),
        };
        let mut view = device.sample_linear_with_sampler(
            bo,
            offset,
            [tex.width, tex.height],
            tex.mip_pitches[0],
            fourcc,
            sampler,
        )?;
        if params != SamplerParams::default() {
            view = device.resample(&view, sampler, params)?;
        }
        st.insert_rt_view(rt_key, view.clone());
        return Ok((view, key, Some(bo.mapping().reservation)));
    }
    // Zero-copy direct GPU sampling for multi-mip render targets (e.g.
    // mipmapped FBOs) and dynamically re-uploaded linear textures (`image_gen > 1`),
    // avoiding GPU->CPU readback, conversion, and u-tiled re-upload every frame.
    // Static textures (`image_gen <= 1 && is_render_target == 0`) keep the
    // u-tiled upload cache for maximum repeated L2 sampling bandwidth.
    let linear_direct = (tex.is_render_target != 0 || tex.image_gen > 1)
        && !bo.is_afbc()
        && (tex.view_type == abi::VIEW_TYPE_2D
            || (tex.view_type == abi::VIEW_TYPE_2D_ARRAY && tex.layer_count == 1))
        && tex.layer_count == 1
        && tex.base_layer == 0
        && (1..=abi::MAX_MIPS as u32).contains(&tex.mip_count);
    if linear_direct && let Some((fmt, srgb)) = direct_linear_format(tex.format) {
        let count = tex.mip_count as usize;
        if let Ok(offset) = u32::try_from(tex.mip_offsets[0]) {
            let rt_key = RtViewKey {
                bo_gen: bo.generation(),
                offset,
                width: tex.width,
                height: tex.height,
                stride: tex.mip_pitches[0],
                mip_count: tex.mip_count,
                format: tex.format,
                layout: bo.storage_layout(),
                sampler: skey,
            };
            let next_tick = st.cache_tick.wrapping_add(1);
            if let Some(e) = st.rt_view_cache.get_mut(&rt_key) {
                e.last_used = next_tick;
                let view = e.view.clone();
                st.cache_tick = next_tick;
                return Ok((view, key, Some(bo.mapping().reservation)));
            }
            let mut levels = [g31_linux::LinearMip::default(); abi::MAX_MIPS];
            let mut ok = true;
            for i in 0..count {
                if let Ok(off) = u32::try_from(tex.mip_offsets[i]) {
                    levels[i] = g31_linux::LinearMip {
                        offset: off,
                        row_pitch: tex.mip_pitches[i],
                    };
                } else {
                    ok = false;
                    break;
                }
            }
            if ok
                && let Ok(view) = device.sample_mips(
                    bo,
                    [tex.width, tex.height],
                    &levels[..count],
                    fmt,
                    srgb,
                    sampler,
                    params,
                )
            {
                st.insert_rt_view(rt_key, view.clone());
                return Ok((view, key, Some(bo.mapping().reservation)));
            }
        }
    }
    // Check exact cache hit.
    let next_tick = st.cache_tick.wrapping_add(1);
    if let Some(e) = st.tex_cache.get_mut(&key) {
        e.last_used = next_tick;
        let view = e.view.clone();
        st.cache_tick = next_tick;
        return Ok((view, key, None));
    }
    // Check same-image hit with different sampler (resample shares texel BO,
    // which already carries `base_view`'s texture charge).
    let base = st.tex_base_cache.get(&ikey);
    if let Some(base_view) = base.filter(|v| v.serves(sampler)).cloned() {
        let view = device.resample(&base_view, sampler, params)?;
        st.insert_tex(key, view.clone(), None);
        return Ok((view, key, None));
    }
    let (view, charge) = if let Some((format @ TextureFormat::Block(_), srgb)) =
        g31_blocks::vulkan_format(tex.format)
    {
        // The GPU reads the blocks in place, behind the fences of the image.
        let (levels, count) = block_mips(tex)?;
        let view = device.sample_mips(
            bo,
            [tex.width, tex.height],
            &levels[..count],
            format,
            srgb,
            sampler,
            params,
        )?;
        (view, None)
    } else if matches!(
        tex.view_type,
        abi::VIEW_TYPE_2D_ARRAY | abi::VIEW_TYPE_CUBE | abi::VIEW_TYPE_3D
    ) {
        let (fmt, srgb) = target_tex_format(tex.format)?;
        let count = u16::try_from(tex.layer_count).map_err(|_| refused!())?;
        let layers = match tex.view_type {
            abi::VIEW_TYPE_3D => Layers::Volume(count),
            abi::VIEW_TYPE_CUBE if count == 6 => Layers::Cube,
            abi::VIEW_TYPE_CUBE => return Err(refused!()),
            _ => Layers::Array(count),
        };
        let volume = tex.view_type == abi::VIEW_TYPE_3D;
        let levels = tex.mip_count as usize;
        if count == 0
            || !(1..=abi::MAX_MIPS).contains(&levels)
            || volume && (tex.base_layer != 0 || levels != 1)
        {
            return Err(refused!());
        }
        let mut owned = Vec::with_capacity(usize::from(count) * levels);
        let mut rows = Vec::new();
        for layer in 0..count {
            for level in 0..levels {
                let [w, h] = [tex.width, tex.height].map(|n| (n >> level).max(1) as usize);
                let pitch = tex.mip_pitches[level] as usize;
                let bytes = pitch.checked_mul(h).ok_or_else(|| refused!())?;
                let least = w.checked_mul(format_src_bpp(tex.format)?);
                let fits = tex.width != 0 && tex.height != 0 && least.is_some_and(|n| pitch >= n);
                if !fits || volume && tex.layer_stride != bytes as u64 {
                    return Err(refused!());
                }
                let at = u64::from(tex.base_layer)
                    .checked_add(layer.into())
                    .and_then(|layer| layer.checked_mul(tex.layer_stride))
                    .and_then(|at| at.checked_add(tex.mip_offsets[level]))
                    .filter(|at| {
                        let end = at.checked_add(bytes as u64);
                        end.is_some_and(|end| end <= bo.mapping().size)
                    })
                    .ok_or_else(|| refused!())?;
                rows.resize(bytes, 0u8);
                read_texels(st, bo, at, &mut rows)?;
                owned.push(convert_texels(tex.format, &rows, w, h, pitch)?);
            }
        }
        let img = device.upload_images(
            [tex.width, tex.height],
            layers,
            levels,
            Texels::Rows(fmt),
            |image, level| Ok(&owned[image * levels + level]),
            sampler,
            params,
            srgb,
        )?;
        (img, None)
    } else {
        let (fmt, srgb) = target_tex_format(tex.format)?;
        let mips = tex.mip_count as usize;
        if !(1..=abi::MAX_MIPS).contains(&mips) {
            return Err(refused!());
        }
        let mut owned = Vec::with_capacity(mips);
        for m in 0..mips {
            let w = (tex.width >> m).max(1) as usize;
            let h = (tex.height >> m).max(1) as usize;
            let pitch = tex.mip_pitches[m] as usize;
            let plane_bytes = pitch * h;
            let off = tex.mip_offsets[m] + u64::from(tex.base_layer) * tex.layer_stride;
            let mut plane_buf = vec![0u8; plane_bytes];
            read_texels(st, bo, off, &mut plane_buf)?;
            owned.push(convert_texels(tex.format, &plane_buf, w, h, pitch)?);
        }
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let use_utiled = fmt == TextureFormat::Rgba8
            && tex.width >= 32
            && tex.height >= 32
            && (tex.mip_count == 1 || tex.mip_count == levels_for([tex.width, tex.height]));
        let border = sampler.wrap.contains(&g31_linux::Wrap::Border);
        let packing = if use_utiled && !srgb && !border {
            g31_linux::Packing::smallest(&refs)
        } else {
            g31_linux::Packing::RGBA8
        };
        if use_utiled
            && let Ok(bytes) = utiled_texture_bytes([tex.width, tex.height], mips, packing)
            && let Ok(charge) =
                TextureCharge::reserve(budget, TEX_BUDGET_BYTES, bytes, device.info().page_size)
            && let Ok(img) = device.upload_utiled(
                [tex.width, tex.height],
                &refs,
                packing,
                sampler,
                params,
                srgb,
                &charge,
            )
        {
            (img, Some(charge))
        } else {
            let img = device.upload_levels_with_format(
                [tex.width, tex.height],
                &refs,
                sampler,
                params,
                fmt,
                srgb,
            )?;
            (img, None)
        }
    };
    // Evict stale generations for the same `uid`.
    st.tex_cache
        .retain(|k, _| k.image.uid != tex.image_uid || k.image.generation == tex.image_gen);
    st.tex_base_cache
        .retain(|k, _| k.uid != tex.image_uid || k.generation == tex.image_gen);
    st.insert_tex(key, view.clone(), charge);
    Ok((view, key, None))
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
            .all(|t| t.is_render_target == 0 && t.image_gen <= 1)
        {
            let mut keys_ok = true;
            for (idx, t) in textures.iter().enumerate() {
                if let Ok((_, _, skey)) = map_sampler(t) {
                    keys_buf[idx].write(TexKey {
                        image: TexImageKey {
                            uid: t.image_uid,
                            generation: t.image_gen,
                            base_offset: t.mip_offsets[0],
                            width: t.width,
                            height: t.height,
                            mip_count: t.mip_count,
                            base_layer: t.base_layer,
                            layer_count: t.layer_count,
                            format: t.format,
                            view_type: t.view_type,
                        },
                        sampler: skey,
                    });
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
    #[test]
    fn compressed_mips_keep_padding_and_check_the_full_source_span() {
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
        for token in [147, 148, 151, 152, 157, 158, 183, 184] {
            let (format, _) = g31_blocks::vulkan_format(token).unwrap();
            let (levels, n) = block_mips(&t).unwrap();
            assert_eq!((n, levels[0].offset, levels[1].offset), (2, 576, 960));
            assert!(g31_linux::validate_mips([17, 9], &levels[..n], format, 1024).is_ok());
            assert!(g31_linux::validate_mips([17, 9], &levels[..n], format, 1023).is_err());
        }
        t.mip_count = 0;
        assert!(block_mips(&t).is_err());
        t.mip_count = 1;
        t.layer_stride = u64::MAX;
        assert!(block_mips(&t).is_err());
        t.layer_stride = u64::from(u32::MAX);
        assert!(block_mips(&t).is_err());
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
        assert!(map_sampler(&texture).is_err());
        texture.view_type = abi::VIEW_TYPE_2D;
        assert!(map_sampler(&texture).is_err());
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
}
