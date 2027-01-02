//! Uploads embedded in compatibility display lists own unpacked pixels,
//! not a pointer, a buffer offset or a texture name. Replay resolves the
//! current binding. Immutable definitions share bytes until first write.
use super::super::{framebuffer, legacy, vertex};
use super::*;

thread_local! {
    static SMALL_TEX_SCRATCH: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

pub(in crate::gl) struct Upload(Command);
enum Command {
    Blocks(blocks::Patch, Pixels),
    Define {
        target: u32,
        i: i32,
        image: Arc<Level>,
    },
    Patch {
        target: u32,
        i: i32,
        at: [u32; 2],
        size: [u32; 2],
        data: Pixels,
        signed: bool,
        /// `data` holds RGBA16F texels instead of RGBA8.
        half_float: bool,
    },
}

impl Upload {
    pub(super) fn define(target: u32, i: i32, image: Arc<Level>) -> Self {
        Self(Command::Define { target, i, image })
    }
    pub(super) fn compressed(patch: blocks::Patch, data: Pixels) -> Self {
        Self(Command::Blocks(patch, data))
    }
    pub fn byte_len(&self) -> usize {
        match &self.0 {
            Command::Define { image, .. } => match &image.source {
                Source::Owned(p) | Source::Blocks(p) => p.bytes.len(),
                _ => 0,
            },
            Command::Patch { data, .. } | Command::Blocks(_, data) => data.bytes.len(),
        }
    }
    pub fn apply(&self, c: &mut Binding) -> Result<()> {
        match &self.0 {
            Command::Blocks(patch, data) => patch.apply(c, &data.bytes),
            Command::Define { target, i, image } => {
                let slot = c.textures.image_target(*target)?.clone();
                if lock(&slot).immutable {
                    return Err(INVALID_OPERATION);
                }
                framebuffer::before_orphan(c, &slot, Some(*i))?;
                let mut tex = lock(&slot);
                if tex.immutable {
                    return Err(INVALID_OPERATION);
                }
                let old_level = tex
                    .at_mut_for_slot(*i, Arc::as_ptr(&slot) as usize)?
                    .replace(image.clone());
                let old_cached = tex.cached_sample.take();
                let old_chain = tex.touch();
                let old_spare = if *i == 0 {
                    tex.dynamic_spare.take()
                } else {
                    None
                };
                drop(tex);
                if let Some(old) = old_spare {
                    retire_level(old);
                }
                if let Some(old) = old_level {
                    let large = match &old.source {
                        Source::Owned(p) | Source::Blocks(p) => p.bytes.len() > 65_536,
                        _ => false,
                    };
                    if large {
                        TEX_DELETE_EPOCH.fetch_add(1, Ordering::Release);
                    }
                    retire_level(old);
                }
                if let Some((_, _, _, _, _, old)) = old_cached {
                    retire_sample(old);
                }
                drop(old_chain);
                framebuffer::invalidate_completeness();
                Ok(())
            }
            Command::Patch {
                target,
                i,
                at,
                size,
                data,
                signed,
                half_float,
            } => {
                let ty = if *half_float { HALF_FLOAT } else { U8 };
                let rows = Unpack::default().rows(*size, RGBA, ty)?;
                let input = Input::Saved(&data.bytes, *signed);
                let slot = c.textures.image_target(*target)?.clone();
                patch(c, &slot, *i, *at, *size, rows, input)
            }
        }
    }
}

pub(super) enum Input<'a> {
    Client(*const c_void, bool),
    Saved(&'a [u8], bool),
}
impl Input<'_> {
    fn access<T>(
        &self,
        c: &Binding,
        bytes: usize,
        f: impl FnOnce(*const c_void) -> Result<T>,
    ) -> Result<T> {
        match self {
            Self::Client(src, _) => vertex::unpack(c, src.expose_provenance(), bytes, f),
            Self::Saved(data, _) if bytes <= data.len() => f(data.as_ptr().cast()),
            _ => Err(INVALID_OPERATION),
        }
    }
}
/// Storage for a new level, all zeros. Passes in flight keep the levels that
/// they sample, so it can take their end to make room.
pub(super) fn new_level(
    c: &mut Binding,
    budget: &Arc<AtomicUsize>,
    size: [u32; 2],
    internal: u32,
) -> Result<Pixels> {
    let mut pixels = match Pixels::level(budget, size, internal) {
        Err(OUT_OF_MEMORY) if vertex::handoff::pending(c) => {
            vertex::handoff::join(c)?;
            Pixels::level(budget, size, internal)
        }
        result => result,
    }
    .map_err(|_| legacy::upload_oom(c))?;
    pixels.written = false;
    Ok(pixels)
}
/// Whether an offset in a buffer is none that numbers of this type can have.
pub(super) fn misplaced(c: &Binding, ty: u32, src: *const c_void) -> bool {
    let size = match ty {
        BYTE | U8 => 1,
        SHORT | U16 | HALF_FLOAT => 2,
        UNSIGNED_SHORT_4_4_4_4 | UNSIGNED_SHORT_5_5_5_1 | UNSIGNED_SHORT_5_6_5 => 2,
        FLOAT_32_UNSIGNED_INT_24_8_REV => 8,
        _ => 4,
    };
    vertex::has_unpack(c) && !src.addr().is_multiple_of(size)
}

/// What texels of the client make of a level.
#[derive(Clone, Copy)]
pub(super) struct Definition {
    pub internal: u32,
    /// Blocks that the driver makes of them.
    pub rgtc: Option<blocks::Spec>,
    pub depth: bool,
    /// Texels that stay as they are.
    raw: bool,
    half: bool,
}

/// Whether texels with this layout have the channels of a format of colors, normalized
/// or half floats.
fn has_channels_of(internal: u32, format: u32) -> bool {
    matches!(
        (internal, format),
        (RGBA | RGBA8 | RGBA4 | RGB5_A1 | SRGB8_ALPHA8, RGBA | BGRA)
            | (RGB | RGB8 | RGB565 | SRGB8, RGB)
            | (RED | R8 | SR8, RED)
            | (RG | RG8 | SRG8 | RG16F, RG)
            | (RGBA16F, RGBA)
    )
}

/// Whether such texels can change a part of a level. Only desktop OpenGL converts
/// between colors with different channels.
fn can_change(client: Client, internal: u32, rows: &Rows) -> bool {
    if rows.raw.is_some() {
        return true;
    }
    if legacy_color(internal) || legacy_color(rows.format) {
        return internal == rows.format;
    }
    client == Client::Desktop || has_channels_of(internal, rows.format)
}

impl Definition {
    /// Whether these texels fit to the format.
    pub fn new(c: &Binding, asked: u32, format: u32, ty: u32, src: *const c_void) -> Result<Self> {
        if !known_texels(c.client, format, ty) {
            return Err(INVALID_ENUM);
        }
        let internal = kept_as(c.client, asked);
        if matches!(asked, BGRA | BGRA8) && internal != asked && format != BGRA {
            return Err(INVALID_OPERATION);
        }
        // Without a size, or only as what the driver makes of it.
        let ten = (format, ty) == (RGB, UNSIGNED_INT_2_10_10_10_REV);
        if ten && internal != RGB {
            return Err(INVALID_OPERATION);
        }
        let rgtc = blocks::supported(c.client, internal).filter(|_| c.client == Client::Desktop);
        // Integers do not become colors, nor the other way round.
        if integers::are_in(format) != Integers::of(internal).is_some() || misplaced(c, ty, src) {
            return Err(INVALID_OPERATION);
        }
        let is_half = half_float_bpp(internal).is_some();
        let is_ext = is_extended_format(internal);
        let legacy = !is_ext && (legacy_color(internal) || legacy_color(format));
        if legacy && (c.client != Client::Es || internal != format) {
            return Err(INVALID_OPERATION);
        }
        let is_depth = depths::takes(internal, format, ty);
        // Raw formats have their own table.
        if !is_ext && !is_depth && is_half != matches!(ty, HALF_FLOAT | FLOAT) {
            return Err(INVALID_OPERATION);
        }
        if is_depth_format(internal) && !is_depth {
            return Err(INVALID_OPERATION);
        }
        let ext_accepted = raw_client_bpp(internal, format, ty).is_some();
        if is_ext && !ext_accepted {
            return Err(INVALID_OPERATION);
        }
        let accepted = legacy
            || rgtc.is_some()
            || is_depth
            || ext_accepted
            || has_channels_of(internal, format);
        if !accepted
            && !(c.client == Client::Desktop
                && matches!(
                    internal,
                    RGB | RGBA | RED | RG | R8 | RG8 | RGB8 | RGBA8 | SRGB8 | SRGB8_ALPHA8
                ))
        {
            return Err(INVALID_OPERATION);
        }
        Ok(Self {
            internal,
            rgtc,
            depth: is_depth,
            raw: is_ext,
            half: is_half,
        })
    }

    pub fn rows(self, unpack: Unpack, size: [u32; 2], format: u32, ty: u32) -> Result<Rows> {
        if self.depth {
            unpack.depth_rows(size, format, ty)
        } else if self.raw {
            unpack.raw_rows(size, self.internal, format, ty)
        } else {
            unpack.rows(size, format, ty)
        }
    }

    /// SAFETY: the same as for `Rows::copy`.
    pub unsafe fn copy(
        self,
        rows: &Rows,
        source: *const c_void,
        size: [u32; 2],
        ty: u32,
        out: &mut [u8],
    ) {
        // SAFETY: the caller provides the rows.
        unsafe {
            if let Some(depths) = Depths::of(self.internal) {
                rows.copy_depth(source, size, ty, depths, out);
            } else {
                rows.copy(
                    source,
                    size,
                    out,
                    [0; 2],
                    size[0],
                    components(self.internal),
                );
            }
        }
    }
}

pub(super) unsafe extern "C" fn image(
    target: u32,
    level: i32,
    internal: i32,
    w: i32,
    h: i32,
    border: i32,
    format: u32,
    ty: u32,
    src: *const c_void,
) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let slot = c.textures.image_target(target)?.clone();
        if !(0..=14).contains(&level) || border != 0 || w > 16384 >> level || h > 16384 >> level {
            return Err(INVALID_VALUE);
        }
        let [internal, format, ty] = asked::level(c.client, internal as u32, format, ty);
        let Definition {
            internal,
            rgtc,
            depth: is_depth,
            raw: is_ext,
            half: is_half,
        } = Definition::new(c, internal, format, ty, src)?;
        let size = extent(w, h)?;
        if is_face(target) && w != h {
            return Err(INVALID_VALUE);
        }
        let budget = lock(&c.objects).textures.budget.clone();
        let record = legacy::recording_upload(c);
        if !record && lock(&slot).immutable {
            return Err(INVALID_OPERATION);
        }
        // Fast path for small (<= 64 KiB) host 2D uploads (such as dynamic
        // 1024x1 RGB565 CLUT palettes): unpack into thread-local scratch and
        // preserve the existing Level + GPU BO if the texels are byte-identical.
        let small_len = (size[0] as usize)
            .checked_mul(size[1] as usize)
            .and_then(|px| px.checked_mul(4));
        if !record
            && !is_depth
            && rgtc.is_none()
            && !is_half
            && !is_ext
            && let Some(pixel_len) = small_len
            && pixel_len > 0
            && pixel_len <= 65_536
        {
            let rows = c.textures.unpack.rows(size, format, ty)?;
            let slot_arc = slot.clone();
            let has_matching_owned = {
                let tex = lock(&slot_arc);
                if tex.immutable {
                    return Err(INVALID_OPERATION);
                }
                tex.at(level as usize).is_some_and(|existing| {
                    existing.size == size
                        && existing.internal == internal
                        && matches!(&existing.source, Source::Owned(old) if old.written)
                })
            };
            if has_matching_owned {
                let mut unpacked_non_null = false;
                let same_existing =
                    SMALL_TEX_SCRATCH.with_borrow_mut(|scratch| -> Result<bool> {
                        if scratch.len() < pixel_len {
                            scratch.resize(pixel_len, 0);
                        }
                        vertex::unpack(c, src.expose_provenance(), rows.span, |source| {
                            if !source.is_null() {
                                unpacked_non_null = true;
                                // SAFETY: `vertex::unpack` validates PBO bounds or passes
                                // the application's validated row layout.
                                unsafe {
                                    rows.copy(
                                        source,
                                        size,
                                        &mut scratch[..pixel_len],
                                        [0; 2],
                                        size[0],
                                        components(internal),
                                    );
                                }
                            }
                            Ok(())
                        })?;
                        if !unpacked_non_null {
                            return Ok(false);
                        }
                        framebuffer::before_orphan(c, &slot_arc, Some(level))?;
                        let tex = lock(&slot_arc);
                        if tex.immutable {
                            return Err(INVALID_OPERATION);
                        }
                        Ok(tex.at(level as usize).is_some_and(|existing| {
                            existing.size == size
                                && existing.internal == internal
                                && matches!(
                                    &existing.source,
                                    Source::Owned(old)
                                        if old.written && old.bytes == scratch[..pixel_len]
                                )
                        }))
                    })?;
                if same_existing {
                    return Ok(());
                }
                let mut bytes = new_level(c, &budget, size, internal)?;
                if unpacked_non_null {
                    bytes.written = true;
                    SMALL_TEX_SCRATCH.with_borrow(|scratch| {
                        bytes.bytes.copy_from_slice(&scratch[..pixel_len]);
                    });
                    bytes.bytes.came_as(rows.packed);
                } else {
                    bytes.make_opaque(internal);
                    framebuffer::before_orphan(c, &slot_arc, Some(level))?;
                }
                let image = Arc::new(Level::new(size, internal, Source::Owned(bytes)));
                let mut tex = lock(&slot_arc);
                if tex.immutable {
                    return Err(INVALID_OPERATION);
                }
                let old_level = tex
                    .at_mut_for_slot(level, Arc::as_ptr(&slot_arc) as usize)?
                    .replace(image);
                let old_cached = tex.cached_sample.take();
                let old_chain = tex.touch();
                let old_spare = if level == 0 {
                    tex.dynamic_spare.take()
                } else {
                    None
                };
                drop(tex);
                if let Some(old) = old_level {
                    retire_level(old);
                }
                if let Some(old) = old_spare {
                    retire_level(old);
                }
                if let Some((_, _, _, _, _, old)) = old_cached {
                    retire_sample(old);
                }
                drop(old_chain);
                framebuffer::invalidate_completeness();
                return Ok(());
            }
        }
        let mut bytes = new_level(c, &budget, size, internal)?;
        if let Some(depths) = Depths::of(internal) {
            let rows = c.textures.unpack.depth_rows(size, format, ty)?;
            vertex::unpack(c, src.expose_provenance(), rows.span, |source| {
                if !source.is_null() {
                    bytes.written = true;
                    // SAFETY: the helper checks a bound unpack buffer, otherwise
                    // the application supplies the validated row layout.
                    unsafe { rows.copy_depth(source, size, ty, depths, &mut bytes.bytes) };
                }
                Ok(())
            })?;
        } else {
            let signed = rgtc.is_some() && ty == 0x1400;
            let unpack = c.textures.unpack;
            let rows = if is_ext {
                unpack.raw_rows(size, internal, format, ty)?
            } else {
                unpack.rows(size, format, if signed { U8 } else { ty })?
            };
            vertex::unpack(c, src.expose_provenance(), rows.span, |source| {
                if !source.is_null() {
                    bytes.written = true;
                    // SAFETY: the helper checks a bound unpack buffer, otherwise
                    // the application supplies the validated row layout.
                    unsafe {
                        rows.copy(
                            source,
                            size,
                            &mut bytes.bytes,
                            [0; 2],
                            size[0],
                            components(internal),
                        );
                    }
                    bytes.bytes.came_as(rows.packed);
                }
                Ok(())
            })?;
        }
        if !bytes.written {
            bytes.make_opaque(internal);
        }
        let signed = rgtc.is_some() && ty == 0x1400;
        let source = if let Some(spec) = rgtc {
            Source::Blocks(
                blocks::rgtc::encode(&mut bytes, spec, size, signed).map_err(|code| {
                    if code == OUT_OF_MEMORY {
                        legacy::upload_oom(c)
                    } else {
                        code
                    }
                })?,
            )
        } else {
            Source::Owned(bytes)
        };
        let upload = Upload(Command::Define {
            target,
            i: level,
            image: Arc::new(Level::new(size, internal, source)),
        });
        if record {
            legacy::upload(c, Arc::new(upload))
        } else {
            upload.apply(c)
        }
    })
}
pub(super) unsafe extern "C" fn sub(
    target: u32,
    level: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    format: u32,
    ty: u32,
    src: *const c_void,
) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if !(0..=14).contains(&level) || x < 0 || y < 0 {
            return Err(INVALID_VALUE);
        }
        let size = extent(w, h)?;
        let at = [x as u32, y as u32];
        let [format, ty] = asked::texels(c.client, format, ty);
        if !known_texels(c.client, format, ty) {
            return Err(INVALID_ENUM);
        }
        if misplaced(c, ty, src) {
            return Err(INVALID_OPERATION);
        }
        if matches!(format, DEPTH_COMPONENT | DEPTH_STENCIL) && !legacy::recording_upload(c) {
            let rows = c.textures.unpack.depth_rows(size, format, ty)?;
            let slot = c.textures.image_target(target)?.clone();
            return depth_sub(c, &slot, level, at, size, rows, ty, src);
        }
        if legacy_color(format) && c.client != Client::Es {
            return Err(INVALID_ENUM);
        }
        let recording = legacy::recording_upload(c);
        // A list looks its level up at replay, so it can only record texels
        // that convert to whatever format the level has by then.
        let raw = lock(c.textures.image_target(target)?)
            .at(level as usize)
            .map(|old| old.internal)
            .filter(|&internal| !recording && is_extended_format(internal));
        if let Some(internal) = raw {
            let rows = c.textures.unpack.raw_rows(size, internal, format, ty)?;
            let slot = c.textures.image_target(target)?.clone();
            let input = Input::Client(src, false);
            return patch(c, &slot, level, at, size, rows, input);
        }
        if integers::are_in(format) {
            return Err(INVALID_OPERATION);
        }
        let signed = ty == 0x1400 && c.client == Client::Desktop;
        let rows = c
            .textures
            .unpack
            .rows(size, format, if signed { U8 } else { ty })?;
        if recording {
            let budget = lock(&c.objects).textures.budget.clone();
            let kept = if rows.half_float { RGBA16F } else { RGBA8 };
            let mut data = Pixels::level(&budget, size, kept).map_err(|_| legacy::upload_oom(c))?;
            vertex::unpack(c, src.expose_provenance(), rows.span, |source| {
                if source.is_null() && !size.contains(&0) {
                    return Err(INVALID_VALUE);
                }
                // SAFETY: client bytes are captured with the unpack state
                // active during list compilation, before any name changes.
                unsafe {
                    rows.copy(source, size, &mut data.bytes, [0; 2], size[0], 4);
                }
                Ok(())
            })?;
            return legacy::upload(
                c,
                Arc::new(Upload(Command::Patch {
                    target,
                    i: level,
                    at,
                    size,
                    data,
                    signed,
                    half_float: rows.half_float,
                })),
            );
        }
        let slot = c.textures.image_target(target)?.clone();
        let input = Input::Client(src, signed);
        patch(c, &slot, level, at, size, rows, input)
    })
}

/// TexSubImage of a depth or depth-stencil level. The client rows are
/// converted exactly as TexImage converts them and the level counts as written. Host storage is patched in place; a level that
/// already became a GPU depth plane is patched in that plane, or replaced
/// by a linear one when the plane is AFBC or still referenced by a draw.
#[allow(clippy::too_many_arguments)]
pub(super) fn depth_sub(
    c: &mut Binding,
    slot: &Slot,
    level: i32,
    at: [u32; 2],
    size: [u32; 2],
    rows: Rows,
    ty: u32,
    src: *const c_void,
) -> Result<()> {
    let internal = {
        let tex = lock(slot);
        let old = tex.at(level as usize).ok_or(INVALID_OPERATION)?;
        if !depths::takes(old.internal, rows.format, ty) {
            return Err(INVALID_OPERATION);
        }
        if (0..2).any(|i| {
            at[i]
                .checked_add(size[i])
                .is_none_or(|end| end > old.size[i])
        }) {
            return Err(INVALID_VALUE);
        }
        old.internal
    };
    if size.contains(&0) {
        return Ok(());
    }
    let depths = Depths::of(internal).ok_or(INVALID_OPERATION)?;
    framebuffer::before_update(c, slot, level)?;
    let budget = lock(&c.objects).textures.budget.clone();
    let mut data = Pixels::level(&budget, size, internal)?;
    vertex::unpack(c, src.expose_provenance(), rows.span, |source| {
        if source.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: the helper checks a bound unpack buffer, otherwise the
        // application supplies the validated depth row layout.
        unsafe { rows.copy_depth(source, size, ty, depths, &mut data.bytes) };
        Ok(())
    })?;
    let bytes = depths.bytes();
    let row = bytes * size[0] as usize;
    let mut tex = lock(slot);
    let old = tex
        .at_mut_for_slot(level, Arc::as_ptr(slot) as usize)?
        .as_mut()
        .ok_or(INVALID_OPERATION)?;
    let full = old.size;
    let stencil = matches!(old.internal, DEPTH_STENCIL | D24S8 | D32FS8);
    if let Source::Owned(store) = &old.source {
        if Arc::strong_count(old) > 1 {
            let mut replacement = blank(&store.budget, full, old.internal)?;
            replacement.bytes.copy_from_slice(&store.bytes);
            replacement.written = store.written;
            *old = Arc::new(Level::new(full, old.internal, Source::Owned(replacement)));
        }
        let unique = Arc::get_mut(old).ok_or(INVALID_OPERATION)?;
        *lock(&unique.gpu) = Cache::default();
        let Source::Owned(store) = &mut unique.source else {
            return Err(INVALID_OPERATION);
        };
        store.written = true;
        for (y, from) in data.bytes.chunks_exact(row).enumerate() {
            let to = bytes * ((at[1] as usize + y) * full[0] as usize + at[0] as usize);
            store.bytes[to..to + row].copy_from_slice(from);
        }
        tex.touch();
        return Ok(());
    }
    let Source::Rendered(plane) = &old.source else {
        return Err(INVALID_OPERATION);
    };
    let previous = old.clone();
    let plane = plane.clone();
    let partial = size != full;
    // Contents outside the patch. A materialized plane holds real data, a
    // uniform clear is reproduced, anything else is still undefined.
    let uniform = (!plane.initialized.is_materialized())
        .then(|| plane.initialized.uniform_clear())
        .flatten();
    let publish = |p: &Plane| {
        p.initialized.set_materialized();
        if stencil {
            p.initialized.set_stencil_dirty(true);
        }
    };
    let all = || vec![0; bytes * full[0] as usize * full[1] as usize];
    let fill = |p: &Plane, clear: (f32, u8)| {
        let mut all = all();
        depths.fill(clear, &mut all);
        p.write_linear_rect([0, 0], full, &all)
    };
    // The slot and the local pin are the only references: no draw holds
    // this generation, so the CPU may write the linear plane directly.
    if !plane.buffer.is_afbc() && Arc::strong_count(&previous) == 2 && plane.buffer.is_image_idle()
    {
        if partial && let Some(clear) = uniform {
            fill(&plane, clear)?;
        }
        plane.write_linear_rect(at, size, &data.bytes)?;
        publish(&plane);
        tex.touch();
        return Ok(());
    }
    drop(tex);
    let device = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
    let replacement = Plane::depths(device, full, 0, depths, true)?;
    if partial {
        if plane.initialized.is_materialized() {
            // Every producer has completed (before_update joined them). A
            // compressed depth plane is decoded by a raw RGBA8 copy, which
            // reproduces its Z24X8 words exactly.
            let source = plane.linear_view()?;
            let mut all = all();
            for (y, row) in all.chunks_exact_mut(bytes * full[0] as usize).enumerate() {
                source.read_linear(
                    u64::from(source.offset) + y as u64 * u64::from(source.stride),
                    row,
                )?;
            }
            replacement.write_linear_rect([0, 0], full, &all)?;
        } else if let Some(clear) = uniform {
            fill(&replacement, clear)?;
        }
    }
    replacement.write_linear_rect(at, size, &data.bytes)?;
    publish(&replacement);
    let mut tex = lock(slot);
    let dest = tex.at_mut(level)?;
    if dest.as_ref().is_none_or(|v| !Arc::ptr_eq(v, &previous)) {
        return Err(INVALID_OPERATION);
    }
    *dest = Some(Arc::new(Level::new(
        full,
        previous.internal,
        Source::Rendered(replacement),
    )));
    tex.touch();
    drop(tex);
    framebuffer::invalidate_completeness();
    Ok(())
}

/// From this size on, a texture that changes between draws stays in memory
/// of the GPU, and small changes are written there.
const LARGE: usize = 64 << 10;

/// Formats that draws can write as they are stored.
fn patchable(internal: u32) -> bool {
    legacy_color(internal) || matches!(internal, R8 | RG8 | RGB565 | RGB | RGB8 | RGBA | RGBA8)
}

/// Get hold of a level that is about to change in part, so that the rest of it
/// can stay as it is. Draws that are done leave it in the caches of this
/// context. Returns whether others need it as it is and will do so again: draws
/// that wait to be submitted, or the GPU time after time.
fn let_go(c: &mut Binding, slot: &Slot, level: i32) -> Result<bool> {
    /// Making all of such a texture again takes longer than most passes.
    const HUGE: usize = 1 << 20;
    /// A program can wait that often without losing time for its frames.
    const OFTEN: std::time::Duration = std::time::Duration::from_millis(250);
    let free = |level: &Arc<Level>| {
        let gpu = lock(&level.gpu);
        let images = gpu.images();
        Arc::strong_count(level) == 1 && (images.is_empty() || SampledImage::is_free(&images))
    };
    let mut tex = lock(slot);
    let bytes = match tex.at(level as usize).map(|l| &l.source) {
        Some(Source::Owned(pixels)) => pixels.bytes.len(),
        _ => return Ok(false),
    };
    if bytes < LARGE || tex.at(level as usize).is_none_or(free) {
        return Ok(false);
    }
    tex.cached_sample = None;
    tex.touch();
    c.textures.forget_samples(slot);
    let Some(shared) = tex.at(level as usize).filter(|l| !free(l)).cloned() else {
        return Ok(false);
    };
    drop(tex);
    if vertex::handoff::any_recorded(c, |sample| sample.uses(&shared)) {
        return Ok(true);
    }
    drop(shared);
    if bytes < HUGE || !vertex::handoff::pending(c) {
        return Ok(false);
    }
    vertex::handoff::ready(c, false)?;
    let mut tex = lock(slot);
    if tex.at(level as usize).is_none_or(free) {
        return Ok(false);
    }
    let now = std::time::Instant::now();
    let last = tex.waited.replace(now);
    drop(tex);
    if last.is_some_and(|last| now.duration_since(last) < OFTEN) {
        return Ok(true);
    }
    vertex::handoff::join(c).map(|()| false)
}

/// Move the only level of a texture to memory that later changes can be drawn
/// into, see `patch_by_draw`. A draw copies it, while others keep what they had.
fn move_by_draw(c: &mut Binding, slot: &Slot, level: i32) -> Result<bool> {
    if cfg!(any(test, debug_assertions)) || level != 0 {
        return Ok(false);
    }
    let Some(sample) = blit_sample(slot, level, false, c.textures.utiled) else {
        return Ok(false);
    };
    let Some(device) = c.frames.device.clone() else {
        return Ok(false);
    };
    let (old, plane) = {
        let tex = lock(slot);
        let Some(old) = tex.at(0).cloned() else {
            return Ok(false);
        };
        let Source::Owned(pixels) = &old.source else {
            return Ok(false);
        };
        if tex.higher[0].is_some() || !patchable(old.internal) {
            return Ok(false);
        }
        match Plane::texture_to_fill(&device, old.size, old.internal, &pixels.budget) {
            Ok(plane) => (old.clone(), plane),
            Err(_) => return Ok(false),
        }
    };
    let Source::Owned(pixels) = &old.source else {
        return Ok(false);
    };
    let id = plane.buffer.mapping().reservation;
    if !framebuffer::prepare_patch(c, slot, level, id)? {
        return Ok(false);
    }
    let replace = |new: Arc<Level>| {
        let mut tex = lock(slot);
        tex.plane_budget = Some(pixels.budget.clone());
        tex.level = Some(new);
        tex.cached_sample = None;
        tex.touch();
        drop(tex);
        bump_slot_mutation(Arc::as_ptr(slot) as usize);
        framebuffer::invalidate_completeness();
    };
    let source = Source::Rendered(plane);
    replace(Arc::new(Level::new(old.size, old.internal, source)));
    let copied = framebuffer::record_patch(c, slot, level, sample, [0; 2], old.size);
    if copied.is_err() {
        replace(old.clone());
    }
    copied.map(|()| true)
}

/// Write a part of a texture that the GPU still reads. Instead of waiting for
/// that, record a draw into the texture, behind the passes that read it.
/// Returns false if the caller has to write the texels.
fn patch_by_draw(
    c: &mut Binding,
    slot: &Slot,
    level: i32,
    at: [u32; 2],
    size: [u32; 2],
    rows: &Rows,
    input: &Input<'_>,
) -> Result<bool> {
    let plain = matches!(input, Input::Saved(_, false) | Input::Client(_, false))
        && !rows.half_float
        && rows.raw.is_none();
    if cfg!(any(test, debug_assertions)) || !plain || size.contains(&0) {
        return Ok(false);
    }
    let (internal, id) = {
        let tex = lock(slot);
        let Some(old) = tex.at(level as usize) else {
            return Ok(false);
        };
        let Source::Rendered(plane) = &old.source else {
            return Ok(false);
        };
        let inside = |i: usize| {
            at[i]
                .checked_add(size[i])
                .is_some_and(|end| end <= old.size[i])
        };
        if !patchable(old.internal)
            || !can_change(c.client, old.internal, rows)
            || plane.samples != 0
            || plane.format == framebuffer::RGBA4_FOURCC
            || size == old.size
            || !inside(0)
            || !inside(1)
        {
            return Ok(false);
        }
        let id = plane.buffer.mapping().reservation;
        if plane.buffer.is_image_idle()
            && !vertex::handoff::has_live_reference(c, id)
            && !framebuffer::is_copy_target(c, slot, level)
        {
            return Ok(false);
        }
        (old.internal, id)
    };
    if !framebuffer::prepare_patch(c, slot, level, id)? {
        return Ok(false);
    }
    let budget = lock(&c.objects).textures.budget.clone();
    let mut data = Pixels::level(&budget, size, internal)?;
    input.access(c, rows.span, |source| {
        if source.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: the checked unpack span is live through this call.
        unsafe {
            rows.copy(
                source,
                size,
                &mut data.bytes,
                [0; 2],
                size[0],
                components(internal),
            );
        }
        Ok(())
    })?;
    let texels = Arc::new(Level::new(size, internal, Source::Owned(data)));
    let sample = Sample::from_inner(plain_sample(texels, false));
    framebuffer::record_patch(c, slot, level, sample, at, size)?;
    lock(slot).touch();
    bump_slot_mutation(Arc::as_ptr(slot) as usize);
    Ok(true)
}

pub(super) fn patch(
    c: &mut Binding,
    slot: &Slot,
    level: i32,
    at: [u32; 2],
    size: [u32; 2],
    rows: Rows,
    input: Input<'_>,
) -> Result<()> {
    match patch_level(c, slot, level, at, size, &rows, &input) {
        // Passes in flight keep what they sample, also if it has been replaced.
        Err(OUT_OF_MEMORY) if vertex::handoff::pending(c) => {
            vertex::handoff::join(c)?;
            patch_level(c, slot, level, at, size, &rows, &input)
        }
        result => result,
    }
}

fn patch_level(
    c: &mut Binding,
    slot: &Slot,
    level: i32,
    at: [u32; 2],
    size: [u32; 2],
    rows: &Rows,
    input: &Input<'_>,
) -> Result<()> {
    if patch_by_draw(c, slot, level, at, size, rows, input)? {
        return Ok(());
    }
    framebuffer::before_update(c, slot, level)?;
    let budget = lock(&c.objects).textures.budget.clone();
    let drawn = lock(slot).has_been_drawn(level as usize);
    let whole = info(slot, level).is_none_or(|(full, _)| full == size);
    if !whole
        && let_go(c, slot, level)?
        && move_by_draw(c, slot, level)?
        && patch_by_draw(c, slot, level, at, size, rows, input)?
    {
        return Ok(());
    }
    let mut tex = lock(slot);
    let old = tex
        .at_mut_for_slot(level, Arc::as_ptr(slot) as usize)?
        .as_mut()
        .ok_or(INVALID_OPERATION)?;
    let raw_matches = match rows.raw {
        Some(internal) => internal == old.internal,
        // R16F also takes the half floats that a display list converted.
        None => !is_extended_format(old.internal) || rows.half_float,
    };
    if !raw_matches
        || is_depth_format(old.internal)
        || half_float_bpp(old.internal).is_some() != rows.half_float
        || !can_change(c.client, old.internal, rows)
    {
        return Err(INVALID_OPERATION);
    }
    let signed = match input {
        Input::Saved(_, s) | Input::Client(_, s) => *s,
    };
    if old.block().is_some() {
        if c.client != Client::Desktop {
            return Err(INVALID_OPERATION);
        }
        blocks::rgtc::validate(old.size, at, size)?;
        let mut data = Pixels::new(&budget, size)?;
        input.access(c, rows.span, |src| {
            if src.is_null() && !size.contains(&0) {
                return Err(INVALID_VALUE);
            }
            // SAFETY: the captured source or checked unpack span is live.
            unsafe { rows.copy(src, size, &mut data.bytes, [0; 2], size[0], 4) };
            Ok(())
        })?;
        blocks::rgtc::update(old, at, size, data, signed)?;
        tex.touch();
        return Ok(());
    }
    if signed {
        return Err(INVALID_ENUM);
    }
    let full = old.size;
    if (0..2).any(|i| at[i].checked_add(size[i]).is_none_or(|end| end > full[i])) {
        return Err(INVALID_VALUE);
    }
    if size.contains(&0) {
        return Ok(());
    }
    let channels = old.channels();
    if matches!(old.source, Source::Rendered(_)) {
        // Pin the generation (and an idle ping-pong spare if available) while
        // releasing the texture lock before accessing client/PBO memory.
        let previous = old.clone();
        let spare_candidate = if level == 0 && size == full {
            tex.dynamic_spare.as_ref().and_then(|s| {
                (s.size == full
                    && s.internal == previous.internal
                    && matches!(
                        &s.source,
                        Source::Rendered(sp)
                            if !sp.buffer.is_afbc() && sp.buffer.is_image_idle()
                    ))
                .then(|| s.clone())
            })
        } else {
            None
        };
        drop(tex);
        // Passes in flight may still read the plane. Waiting for them takes
        // less than a copy of all its texels, which comes after them as well.
        if size != full
            && let Source::Rendered(existing) = &previous.source
            && !existing.buffer.is_afbc()
        {
            let id = existing.buffer.mapping().reservation;
            if !vertex::handoff::is_recorded(c, id) {
                vertex::handoff::settle_image(c, id)?;
            }
        }
        let prev_in_place = match &previous.source {
            Source::Rendered(existing) => {
                !existing.buffer.is_afbc()
                    && existing.buffer.is_image_idle()
                    && !vertex::handoff::has_live_reference(
                        c,
                        existing.buffer.mapping().reservation,
                    )
            }
            _ => false,
        };
        let spare_ready = if !prev_in_place {
            spare_candidate.filter(|s| {
                matches!(
                    &s.source,
                    Source::Rendered(sp)
                        if !vertex::handoff::has_live_reference(c, sp.buffer.mapping().reservation)
                )
            })
        } else {
            None
        };
        let target_plane = if prev_in_place {
            match &previous.source {
                Source::Rendered(p) => Some((p, false)),
                _ => None,
            }
        } else if let Some(ref s) = spare_ready {
            match &s.source {
                Source::Rendered(p) => Some((p, true)),
                _ => None,
            }
        } else {
            None
        };
        // Zero-alloc direct upload into an idle in-place or ping-pong spare linear
        // GPU plane: direct client-pointer copy for tight R8/RG8/RGBA8 and raw
        // texels, and thread-local scratch unpack for RGB565/RGBA4/general formats.
        let as_stored = |bpp| {
            let width = size[0] as usize * bpp;
            rows.raw.is_some() && rows.convert.is_none() && rows.row_bytes == width
        };
        if let Some((dst_plane, using_spare)) = target_plane
            && (!rows.half_float || as_stored(dst_plane.bpp()))
        {
            let bpp = dst_plane.bpp();
            let direct_tight = rows.pitch == rows.row_bytes
                && (as_stored(bpp)
                    || (rows.packed.is_none()
                        && ((bpp == 1
                            && rows.format == RED
                            && rows.row_bytes == size[0] as usize)
                            || (bpp == 2
                                && dst_plane.format == framebuffer::RG8_FOURCC
                                && rows.format == RG
                                && rows.row_bytes == size[0] as usize * 2)
                            || (bpp == 4
                                && rows.format == RGBA
                                && channels == 4
                                && rows.row_bytes == size[0] as usize * 4)))
                    || (bpp == 2
                        && dst_plane.format == framebuffer::RGB565_FOURCC
                        && rows.packed == Some(UNSIGNED_SHORT_5_6_5)
                        && rows.row_bytes == size[0] as usize * 2)
                    || (bpp == 2
                        && dst_plane.format == framebuffer::RGBA4_FOURCC
                        && rows.packed == Some(UNSIGNED_SHORT_4_4_4_4)
                        && rows.row_bytes == size[0] as usize * 2));
            let write_res = if direct_tight {
                input.access(c, rows.span, |source| {
                    if source.is_null() {
                        return Err(INVALID_VALUE);
                    }
                    let total = rows.row_bytes * (size[1] as usize);
                    // SAFETY: caller's unpacked byte span was validated by `rows`.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(source.cast::<u8>().add(rows.start), total)
                    };
                    dst_plane.write_linear_rect(at, size, bytes)
                })
            } else if bpp == 4 && (size[0] as usize) * (size[1] as usize) * 4 <= 256 * 1024 {
                let pixel_len = (size[0] as usize) * (size[1] as usize) * 4;
                SMALL_TEX_SCRATCH.with_borrow_mut(|scratch| {
                    if scratch.len() < pixel_len {
                        scratch.resize(pixel_len, 0);
                    }
                    input.access(c, rows.span, |source| {
                        if source.is_null() {
                            return Err(INVALID_VALUE);
                        }
                        // SAFETY: caller's unpacked byte span was validated by `rows`.
                        unsafe {
                            rows.copy(
                                source,
                                size,
                                &mut scratch[..pixel_len],
                                [0; 2],
                                size[0],
                                channels,
                            );
                        }
                        Ok(())
                    })?;
                    dst_plane.write_linear_rect(at, size, &scratch[..pixel_len])
                })
            } else {
                Err(INVALID_OPERATION)
            };
            if write_res.is_ok() {
                let mut tex = lock(slot);
                let cur_ok = tex
                    .at(level as usize)
                    .is_some_and(|cur| Arc::ptr_eq(cur, &previous));
                if cur_ok {
                    if using_spare {
                        let spare = spare_ready.unwrap();
                        tex.dynamic_spare = Some(previous);
                        *tex.at_mut_for_slot(level, Arc::as_ptr(slot) as usize)? = Some(spare);
                        tex.cached_sample = None;
                    }
                    tex.touch();
                    return Ok(());
                }
            }
        }
        let mut data = Pixels::level(&budget, size, previous.internal)?;
        input.access(c, rows.span, |source| {
            if source.is_null() {
                return Err(INVALID_VALUE);
            }
            // SAFETY: capture all rows before starting a framebuffer
            // copy. The unpack buffer lock is released before the wait.
            unsafe { rows.copy(source, size, &mut data.bytes, [0; 2], size[0], channels) };
            Ok(())
        })?;
        let device = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
        let update =
            |p: &Plane| p.write_linear_rect(at, size, &texels::pack(p.format, &data.bytes));
        let live_ref = match &previous.source {
            Source::Rendered(existing) => {
                vertex::handoff::has_live_reference(c, existing.buffer.mapping().reservation)
            }
            _ => true,
        };
        let mut tex = lock(slot);
        let current = tex.at(level as usize).ok_or(INVALID_OPERATION)?;
        if !Arc::ptr_eq(current, &previous) {
            return Err(INVALID_OPERATION);
        }
        // In-place update when the linear BO is idle and no pending or detached
        // pass references it (even if `cached_sample` / `sample_mru` holds an Arc).
        let can_in_place = match &previous.source {
            Source::Rendered(existing) => {
                !existing.buffer.is_afbc() && existing.buffer.is_image_idle() && !live_ref
            }
            _ => false,
        };
        if can_in_place {
            let Source::Rendered(existing) = &previous.source else {
                unreachable!()
            };
            update(existing)?;
            tex.touch();
            return Ok(());
        }
        drop(tex);
        // An RGBA4 level that was a render target sits in an RGBA8 plane. The
        // GPU can only move its old texels into another one of those.
        let layout = match &previous.source {
            Source::Rendered(p)
                if previous.internal == RGBA4 && p.format != framebuffer::RGBA4_FOURCC =>
            {
                RGBA8
            }
            _ => previous.internal,
        };
        let replacement = Plane::texture_to_fill(device, full, layout, &budget)?;
        if size != full {
            copy::seed(device, &previous, &replacement)?;
        }
        update(&replacement)?;
        let mut tex = lock(slot);
        let dest = tex.at_mut_for_slot(level, Arc::as_ptr(slot) as usize)?;
        if dest.as_ref().is_none_or(|v| !Arc::ptr_eq(v, &previous)) {
            return Err(INVALID_OPERATION);
        }
        *dest = Some(Arc::new(Level::new(
            full,
            previous.internal,
            Source::Rendered(replacement),
        )));
        if level == 0 && size == full && tex.higher[0].is_none() {
            tex.dynamic_spare = Some(previous);
        }
        tex.cached_sample = None;
        tex.touch();
        drop(tex);
        framebuffer::invalidate_completeness();
        return Ok(());
    }
    let mut in_place = false;
    input.access(c, rows.span, |source| {
        let Source::Owned(store) = &old.source else {
            return Err(INVALID_OPERATION);
        };
        if source.is_null() {
            return Err(INVALID_VALUE);
        }
        if Arc::strong_count(old) > 1 {
            // All of it gets new texels here.
            let mut replacement = Pixels::level(&store.budget, full, old.internal)?;
            if size != full {
                replacement.bytes.copy_from_slice(&store.bytes);
            }
            *old = Arc::new(Level::new(full, old.internal, Source::Owned(replacement)));
        }
        let unique = Arc::get_mut(old).ok_or(INVALID_OPERATION)?;
        let Source::Owned(store) = &mut unique.source else {
            return Err(INVALID_OPERATION);
        };
        store.written = true;
        // SAFETY: the destination rectangle is inside the allocation and the source uses the checked unpack layout.
        unsafe {
            rows.copy(source, size, &mut store.bytes, at, full[0], channels);
        }
        if size == full {
            store.bytes.came_as(rows.packed);
        }
        let mut gpu = lock(&unique.gpu);
        in_place = !whole && gpu.change(&store.bytes, at, size);
        if !in_place {
            *gpu = Cache::default();
        }
        Ok(())
    })?;
    // Only a change after a draw tells that the texture keeps changing. Many
    // are filled piece by piece before the first draw.
    if drawn && !in_place {
        tex.sub_updates = tex.sub_updates.saturating_add(1);
    }
    let promote_dynamic = tex.sub_updates >= 2
        && tex.place == Place::Alone
        && level == 0
        && tex.higher[0].is_none()
        && tex.level.as_ref().is_some_and(|l| {
            let large = matches!(&l.source, Source::Owned(p) if p.bytes.len() >= LARGE);
            match l.internal {
                R8 | RG8 | RGB565 | RGBA4 | RGBA | RGBA8 => size == full || large,
                RGB | RGB8 | ALPHA | LUMINANCE | LUMINANCE_ALPHA => large,
                internal => raw_target(internal).is_some() && (size == full || large),
            }
        })
        && c.frames.device.is_some();
    if promote_dynamic
        && let Some(device) = c.frames.device.as_ref()
        && let Some(lvl) = tex.level.clone()
        && let Source::Owned(store) = &lvl.source
        && let Ok(plane) = Plane::texture_to_fill(device, full, lvl.internal, &store.budget)
    {
        let ok = plane
            .write_linear_rect([0, 0], full, &texels::pack(plane.format, &store.bytes))
            .is_ok();
        if ok {
            tex.plane_budget = Some(store.budget.clone());
            tex.level = Some(Arc::new(Level::new(
                full,
                lvl.internal,
                Source::Rendered(plane),
            )));
            tex.cached_sample = None;
            bump_slot_mutation(Arc::as_ptr(slot) as usize);
        }
    }
    tex.touch();
    Ok(())
}

impl Unpack {
    /// The rows of several images behind each other. Returns those of the first
    /// one, how far it is from one to the next, and where the last one ends.
    pub(super) fn slices(
        self,
        rows: Rows,
        size: [u32; 2],
        depth: usize,
    ) -> Result<(Rows, usize, usize)> {
        if size.contains(&0) || depth == 0 {
            return Ok((rows, 0, 0));
        }
        let height = if self.image_height == 0 {
            size[1] as usize
        } else {
            self.image_height
        };
        let pitch = rows.pitch.checked_mul(height).ok_or(INVALID_VALUE)?;
        let skip = pitch.checked_mul(self.skip_images).ok_or(INVALID_VALUE)?;
        let total = pitch
            .checked_mul(depth - 1)
            .and_then(|v| v.checked_add(skip))
            .and_then(|v| v.checked_add(rows.span))
            .filter(|&v| v <= isize::MAX as usize)
            .ok_or(INVALID_VALUE)?;
        Ok((rows.behind(skip), pitch, total))
    }
}
