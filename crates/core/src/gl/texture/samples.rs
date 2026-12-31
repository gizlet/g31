//! Textures with several samples for each texel. Passes draw them through a
//! framebuffer, like a renderbuffer, and shaders read single samples of them.
//! They have one level and no contents of the application.
use super::super::framebuffer::{Multisampled, invalidate_completeness};
use super::*;

pub(in crate::gl) const TARGET: u32 = 0x9100;

impl Units {
    pub(super) fn samples_unit(&self, i: usize) -> &Slot {
        self.multisampled[i]
            .as_ref()
            .unwrap_or(&self.default_multisampled)
    }

    /// The texture that a `sampler2DMS` reads.
    pub(super) fn capture_samples(&self, unit: i32, texels: TexelClass) -> Result<Sample> {
        let unit = usize::try_from(unit).ok().filter(|&unit| unit < UNITS);
        let texture = lock(self.samples_unit(unit.ok_or(INVALID_OPERATION)?));
        let Some(level) = texture.level.clone() else {
            drop(texture);
            let kind = g31_compiler::graphics::SamplerKind::Tex2DMS;
            return self.missing(kind, texels, None);
        };
        let stencil = texture.shows_stencil(&level);
        let depths = Depths::of(level.internal);
        let mut inner = plain_sample(level, false);
        inner.stencil = stencil;
        inner.params.swizzle = match depths {
            Some(depths) => depths.channels(stencil, texture.params.swizzle),
            None => texture.params.swizzle,
        };
        Ok(Sample::from_inner(inner))
    }
}

/// The image of a texture for a framebuffer.
pub(in crate::gl) fn attached(slot: &Slot, level: i32) -> Result<Multisampled> {
    let texture = lock(slot);
    let image = texture.samples.clone().ok_or(INVALID_OPERATION)?;
    if level != 0 {
        return Err(INVALID_VALUE);
    }
    Ok(image)
}

fn define(target: u32, samples: i32, format: u32, [w, h]: [i32; 2], immutable: bool) {
    // Passes may still draw the former image.
    if !super::super::framebuffer::leave_attachments() {
        return;
    }
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if target != TARGET {
            return Err(INVALID_ENUM);
        }
        let format = kept_as(c.client, format);
        if samples < 1 || immutable && (w < 1 || h < 1) {
            return Err(INVALID_VALUE);
        }
        let size = extent(w, h)?;
        if !Multisampled::takes(format) {
            return Err(INVALID_ENUM);
        }
        if samples > 4 {
            return Err(INVALID_OPERATION);
        }
        let mut texture = lock(c.textures.samples_unit(c.textures.active));
        let image = match &texture.samples {
            Some(image) if texture.name != 0 && !texture.immutable => image.clone(),
            _ => return Err(INVALID_OPERATION),
        };
        let plane = image.define(c.frames.device.as_ref(), size, format)?;
        texture.level = plane.map(|plane| {
            // Shaders can read it, so passes have to store all of it.
            plane.initialized.set_sampled();
            Arc::new(Level::new(size, format, Source::Rendered(plane)))
        });
        texture.immutable = immutable;
        texture.touch();
        drop(texture);
        let slot = c.textures.samples_unit(c.textures.active);
        bump_slot_mutation(Arc::as_ptr(slot) as usize);
        invalidate_completeness();
        Ok(())
    })
}

/// The samples of an image are in the same places in all pixels, whatever the
/// last argument says.
pub(super) extern "C" fn storage(
    target: u32,
    samples: i32,
    format: u32,
    w: i32,
    h: i32,
    _fixed: u8,
) {
    define(target, samples, format, [w, h], true)
}
pub(super) extern "C" fn image(target: u32, samples: i32, format: u32, w: i32, h: i32, _fixed: u8) {
    define(target, samples, format, [w, h], false)
}

/// `glTexParameter` for such a texture, which has no use for a sampler.
pub(super) fn takes_parameter(p: u32, value: Value) -> Result<()> {
    match p {
        BASE_LEVEL if !matches!(value, Value::Integer(0)) => Err(INVALID_OPERATION),
        // Levels, the order of the channels, and depth or stencil.
        BASE_LEVEL | MAX_LEVEL | 0x8e42..=0x8e46 | 0x90ea => Ok(()),
        _ => Err(INVALID_ENUM),
    }
}
