//! A recorded buffer sampler has a single immutable source. Reuse a live
//! source only after checking the bytes and format. A weak entry on the GL
//! store cannot extend the packet, CPU budget or GPU allocation lifetime.
use super::*;
use g31_linux::{TexelClass, TexelFormat};
use std::sync::Weak;

#[derive(Default)]
pub(in crate::gl) struct TexelCache(Weak<Level>);

fn binding(c: &Binding, unit: i32, class: TexelClass) -> Result<(View, Format, TexelFormat)> {
    if !(0..UNITS as i32).contains(&unit) {
        return Err(INVALID_OPERATION);
    }
    let state = lock(c.textures.buffer(unit as usize))
        .buffer
        .clone()
        .ok_or(INVALID_OPERATION)?;
    let view = state.view.ok_or(INVALID_OPERATION)?;
    let format = state.format.ok_or(INVALID_OPERATION)?;
    // A size-only query requires the same legal view as a sampled draw.
    // Validate the declared class before any allocation or producer read.
    let expected = match format.kind {
        INT => TexelClass::Sint,
        UINT => TexelClass::Uint,
        FLOAT | UNORM => TexelClass::Float,
        _ => return Err(INVALID_OPERATION),
    };
    if class != expected
        || view
            .range
            .is_some_and(|(at, _)| !at.is_multiple_of(ALIGNMENT))
    {
        return Err(INVALID_OPERATION);
    }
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
        0x8231 => TexelFormat::R8Sint,
        0x8232 => TexelFormat::R8Uint,
        0x8233 => TexelFormat::R16Sint,
        0x8234 => TexelFormat::R16Uint,
        0x8235 => TexelFormat::R32Sint,
        0x8236 => TexelFormat::R32Uint,
        0x8237 => TexelFormat::Rg8Sint,
        0x8238 => TexelFormat::Rg8Uint,
        0x8239 => TexelFormat::Rg16Sint,
        0x823a => TexelFormat::Rg16Uint,
        0x823b => TexelFormat::Rg32Sint,
        0x823c => TexelFormat::Rg32Uint,
        0x8d8e => TexelFormat::Rgba8Sint,
        0x8d7c => TexelFormat::Rgba8Uint,
        0x8d88 => TexelFormat::Rgba16Sint,
        0x8d76 => TexelFormat::Rgba16Uint,
        0x8d82 => TexelFormat::Rgba32Sint,
        0x8d70 => TexelFormat::Rgba32Uint,
        0x8d83 => TexelFormat::Rgb32Sint,
        0x8d71 => TexelFormat::Rgb32Uint,
        _ => return Err(INVALID_OPERATION),
    };
    if texels.class() != class || texels.stride() as usize != format.stride() {
        return Err(INVALID_OPERATION);
    }
    Ok((view, format, texels))
}

pub(in crate::gl) fn texel_extent(c: &Binding, unit: i32, class: TexelClass) -> Result<u32> {
    let (view, format, _) = binding(c, unit, class)?;
    view.store
        .texel_extent(c, view.range, format.stride(), TEXELS)
}

pub(in crate::gl) fn capture_texels(c: &Binding, unit: i32, class: TexelClass) -> Result<Sample> {
    let (view, format, texels) = binding(c, unit, class)?;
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
    Ok(Sample::from_inner(SampleInner {
        level,
        utiled: false,
        texels: Some(texels),
        row: false,
        chain: None,
        stack: None,
        stencil: false,
        sampler: Sampler::NEAREST,
        params: SamplerParams::default(),
        cached_host: None,
        settled: Default::default(),
    }))
}
