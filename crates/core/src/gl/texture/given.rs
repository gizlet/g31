//! The texels of a level as a program would give them to it, for copies between images
//! that keep all bits.
use super::*;

const MULTISAMPLE: u32 = samples::TARGET;

/// The images of a texture that a copy is about.
pub(in crate::gl) struct Images {
    pub slots: Vec<Slot>,
    pub size: [u32; 2],
    pub format: u32,
    pub samples: u32,
}

/// `count` layers, sides or slices of a level from `z` on. `changes` says that the copy
/// writes them.
pub(in crate::gl) fn images(
    slot: &Slot,
    target: u32,
    level: i32,
    [z, count]: [i32; 2],
    changes: bool,
) -> Result<Images> {
    let mut texture = lock(slot);
    let known = matches!(
        target,
        TARGET | TEXTURE_2D_ARRAY | TEXTURE_3D | TEXTURE_CUBE_MAP | MULTISAMPLE
    );
    if !known || texture.target != target {
        return Err(INVALID_ENUM);
    }
    if !texture.is_complete() {
        return Err(INVALID_OPERATION);
    }
    if !(0..=14).contains(&level) || z < 0 || count < 0 {
        return Err(INVALID_VALUE);
    }
    let depth = match target {
        TARGET | MULTISAMPLE => 1,
        TEXTURE_CUBE_MAP => 6,
        _ => texture.depth(level as usize),
    };
    let [z, count] = [z, count].map(|n| n as usize);
    if z + count > depth {
        return Err(INVALID_VALUE);
    }
    let mut slots = match target {
        TARGET | MULTISAMPLE => vec![slot.clone()],
        TEXTURE_CUBE_MAP => texture.sides().to_vec(),
        _ => texture.layers_up_to(depth),
    };
    let one = match slots.first() {
        Some(first) if Arc::ptr_eq(first, slot) => texture.at(level as usize).cloned(),
        Some(first) => lock(first).at(level as usize).cloned(),
        None => None,
    };
    let one = one.ok_or(INVALID_VALUE)?;
    if changes && texture.images.is_some() {
        // Draws that are done leave the images to this change.
        texture.stack = None;
        bump_slot_mutation(Arc::as_ptr(slot) as usize);
    }
    slots.truncate(z + count);
    slots.drain(..z);
    Ok(Images {
        slots,
        size: one.size,
        format: one.internal,
        samples: match &one.source {
            Source::Rendered(plane) => plane.samples,
            _ => 0,
        },
    })
}

/// Whether passes can draw into a level.
pub(in crate::gl) fn takes_passes(slot: &Slot, level: i32) -> bool {
    let texture = lock(slot);
    texture.at(level as usize).is_some_and(|l| l.drawable())
}

/// Whether the texels of a level are in the memory of the CPU.
pub(in crate::gl) fn is_on_host(slot: &Slot, level: i32) -> bool {
    let texture = lock(slot);
    let source = texture.at(level as usize).map(|l| &l.source);
    matches!(source, Some(Source::Owned(_) | Source::Blocks(_)))
}

/// The texels in a block of this format, and the bytes that it or a single texel
/// has as a program gives it.
pub(in crate::gl) fn block(internal: u32) -> ([u32; 2], usize) {
    match blocks::spec(internal) {
        Some(spec) => (spec.format.dimensions(), spec.format.block_bytes() as usize),
        None => ([1; 2], texel(internal)),
    }
}

fn texel(internal: u32) -> usize {
    client_bytes(internal).unwrap_or(components(internal) as usize)
}

/// The client format and type of texels that a level of this format keeps as they are.
fn client(internal: u32) -> Result<(u32, u32)> {
    Ok(match internal {
        RED | R8 => (RED, U8),
        RG | RG8 => (RG, U8),
        SR8 => (RED, U8),
        SRG8 => (RG, U8),
        // Host memory has eight bits for the channels of the packed ones, too.
        RGB | RGB8 | SRGB8 | RGB565 => (RGB, U8),
        RGBA | RGBA8 | SRGB8_ALPHA8 | RGBA4 | RGB5_A1 => (RGBA, U8),
        ALPHA | LUMINANCE | LUMINANCE_ALPHA => (internal, U8),
        RG16F => (RG, HALF_FLOAT),
        RGBA16F => (RGBA, HALF_FLOAT),
        _ => return raw_layout(internal).ok_or(INVALID_OPERATION),
    })
}

/// A new texture with one level, to go between host memory and an image that only
/// passes read and write.
pub(in crate::gl) fn between(c: &mut Binding, size: [u32; 2], internal: u32) -> Result<Slot> {
    let budget = lock(&c.objects).textures.budget.clone();
    let pixels = Pixels::level(&budget, size, internal)?;
    let level = Level::new(size, internal, Source::Owned(pixels));
    Ok(Arc::new(Mutex::new(Texture {
        target: TARGET,
        plane_budget: Some(budget),
        level: Some(Arc::new(level)),
        ..Default::default()
    })))
}

/// The rows of a part of a level without gaps between them. The place and the size of
/// blocks are in texels as well.
pub(in crate::gl) fn read(
    slot: &Slot,
    level: i32,
    at: [u32; 2],
    size: [u32; 2],
) -> Result<Vec<u8>> {
    let image = {
        let texture = lock(slot);
        let image = texture.at(level as usize).ok_or(INVALID_VALUE)?;
        texture.materialize(image)?
    };
    let (Source::Owned(pixels) | Source::Blocks(pixels)) = &image.source else {
        return Err(INVALID_OPERATION);
    };
    let ([bw, bh], bytes) = block(image.internal);
    let stored = match image.source {
        Source::Blocks(_) => bytes,
        _ => native_bpp(image.internal).unwrap_or(4),
    };
    let pitch = image.size[0].div_ceil(bw) as usize * stored;
    let [w, h] = [size[0].div_ceil(bw), size[1].div_ceil(bh)].map(|n| n as usize);
    let start = (at[1] / bh) as usize * pitch + (at[0] / bw) as usize * stored;
    let mut out = Vec::new();
    out.try_reserve_exact(w * h * bytes)
        .map_err(|_| OUT_OF_MEMORY)?;
    for y in 0..h {
        let row = pixels.bytes.get(start + y * pitch..);
        let row = row.and_then(|row| row.get(..w * stored));
        let row = row.ok_or(INVALID_OPERATION)?;
        match image.internal {
            _ if stored == bytes => out.extend_from_slice(row),
            _ if let Some(floats) = Floats::of(image.internal) => {
                let size = bytes / floats.known().len();
                let parts = |texel| floats.known().iter().map(move |i| part(texel, *i, size));
                out.extend(row.chunks_exact(stored).flat_map(parts).flatten());
            }
            ALPHA => out.extend(row.as_chunks::<4>().0.iter().map(|t| t[3])),
            LUMINANCE_ALPHA => out.extend(row.as_chunks::<4>().0.iter().flat_map(|t| [t[0], t[3]])),
            // A channel that the program does not know comes last.
            _ => out.extend(row.chunks_exact(stored).flat_map(|t| &t[..bytes])),
        }
    }
    Ok(out)
}

/// One of the numbers of a texel that have this size.
fn part(texel: &[u8], i: usize, size: usize) -> &[u8] {
    &texel[i * size..(i + 1) * size]
}

/// The opposite of `read`.
pub(in crate::gl) fn write(
    c: &mut Binding,
    slot: &Slot,
    level: i32,
    at: [u32; 2],
    size: [u32; 2],
    texels: &[u8],
) -> Result<()> {
    let (_, internal) = info(slot, level).ok_or(INVALID_VALUE)?;
    if blocks::spec(internal).is_some() {
        let patch = blocks::Patch::new(TARGET, level, internal, at, size);
        return patch.apply_to(c, slot, texels);
    }
    let (format, ty) = client(internal)?;
    let unpack = Unpack {
        alignment: 1,
        ..Default::default()
    };
    let rows = match is_extended_format(internal) {
        true => unpack.raw_rows(size, internal, format, ty)?,
        false => unpack.rows(size, format, ty)?,
    };
    let saved = upload::Input::Saved(texels, false);
    upload::patch(c, slot, level, at, size, rows, saved)
}

/// Whether a copy of all bits between two formats is allowed: they are the same, have
/// texels of one size and no block or word with several channels, are encodings of the
/// same kind of blocks, or one has blocks as large as the texels of the other.
pub(in crate::gl) fn are_alike(a: u32, b: u32) -> bool {
    if a == b {
        return true;
    }
    // The formats that belong to no class are only like themselves.
    let class = |format| match format {
        R8 | RG8 | RGB8 | SRGB8 | RGBA8 | SRGB8_ALPHA8 | SR8 | SRG8 => {
            Some(components(format) as usize)
        }
        _ if Floats::of(format).is_some_and(|floats| floats.spread().is_some()) => None,
        _ => client_bytes(format),
    };
    let large = |blocks: blocks::Spec, texels| {
        let bytes = blocks.format.block_bytes() as usize;
        class(texels) == Some(bytes)
    };
    match (blocks::spec(a), blocks::spec(b)) {
        (Some(a), Some(b)) => a.kind() == b.kind(),
        (Some(blocks), None) => large(blocks, b),
        (None, Some(blocks)) => large(blocks, a),
        (None, None) => class(a).is_some() && class(a) == class(b),
    }
}
