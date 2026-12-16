//! A recorded buffer sampler has a single immutable source. Reuse a live
//! source only after checking the bytes and format. A weak entry on the GL
//! store cannot extend the packet, CPU budget or GPU allocation lifetime.
use super::*;
use g31_linux::TexelFormat;
use std::sync::Weak;

#[derive(Default)]
pub(in crate::gl) struct TexelCache(Weak<Level>);

fn binding(c: &Binding, unit: i32) -> Result<(View, Format, TexelFormat)> {
    if !(0..UNITS as i32).contains(&unit) {
        return Err(INVALID_OPERATION);
    }
    let state = lock(c.textures.buffer(unit as usize))
        .buffer
        .clone()
        .ok_or(INVALID_OPERATION)?;
    let view = state.view.ok_or(INVALID_OPERATION)?;
    let format = state.format.ok_or(INVALID_OPERATION)?;
    // Attachment validated the profile's exact set of legal formats.
    // Integer views require a matching signed or unsigned shader.
    let texels = match format.token {
        R8 => TexelFormat::R8Unorm,
        RG8 => TexelFormat::Rg8Unorm,
        RGBA8 => TexelFormat::Rgba8Unorm,
        0x822a => TexelFormat::R16Unorm,
        0x822c => TexelFormat::Rg16Unorm,
        0x805b => TexelFormat::Rgba16Unorm,
        0x822d => TexelFormat::R16Float,
        0x822f => TexelFormat::Rg16Float,
        0x881a => TexelFormat::Rgba16Float,
        0x822e => TexelFormat::R32Float,
        0x8230 => TexelFormat::Rg32Float,
        0x8815 => TexelFormat::Rgb32Float,
        0x8814 => TexelFormat::Rgba32Float,
        _ => return Err(INVALID_OPERATION),
    };
    debug_assert_eq!(texels.stride() as usize, format.stride());
    Ok((view, format, texels))
}

pub(in crate::gl) fn texel_extent(c: &Binding, unit: i32) -> Result<u32> {
    let (view, format, _) = binding(c, unit)?;
    view.store
        .texel_extent(c, view.range, format.stride(), TEXELS)
}

pub(in crate::gl) fn capture_texels(c: &Binding, unit: i32) -> Result<Sample> {
    let (view, format, texels) = binding(c, unit)?;
    let budget = lock(&c.objects).textures.budget.clone();
    let stride = format.stride();
    let (mut level, pending) =
        view.store
            .capture_texels(c, view.range, stride, TEXELS, |src, cache| {
                if let Some(hit) = cache.as_ref().and_then(|cache| cache.0.upgrade())
                    && hit.internal == format.token
                    && let Source::Owned(data) = &hit.source
                    && data.bytes == src
                {
                    return Ok(hit);
                }
                let mut pixels = Pixels::allocate(&budget, src.len())?;
                pixels.bytes.copy_from_slice(src);
                let level = Arc::new(Level::new(
                    [(src.len() / stride) as u32, 1],
                    format.token,
                    Source::Owned(pixels),
                ));
                if let Some(cache) = cache {
                    cache.0 = Arc::downgrade(&level);
                }
                Ok(level)
            })?;
    if let Some(pending) = pending {
        // Producers are waited after releasing the store. A pending view
        // never went into the cache, so its private bytes are still unique.
        let level = Arc::get_mut(&mut level).ok_or(INVALID_OPERATION)?;
        let Source::Owned(pixels) = &mut level.source else {
            return Err(INVALID_OPERATION);
        };
        pending.resolve(c, &mut pixels.bytes)?;
    }
    Ok(Sample {
        level,
        texels: Some(texels),
        chain: None,
        sampler: Sampler::NEAREST,
        params: SamplerParams::default(),
    })
}
