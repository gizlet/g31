//! Uploads embedded in compatibility display lists own unpacked pixels,
//! not a pointer, a buffer offset or a texture name. Replay resolves the
//! current binding. Immutable definitions share bytes until first write.
use super::super::{framebuffer, legacy, vertex};
use super::*;

pub(in crate::gl) struct Upload(Command);
enum Command {
    Blocks(blocks::Patch, Pixels),
    Define {
        i: i32,
        image: Arc<Level>,
    },
    Patch {
        i: i32,
        at: [u32; 2],
        size: [u32; 2],
        data: Pixels,
        signed: bool,
    },
}

impl Upload {
    pub(super) fn define(i: i32, image: Arc<Level>) -> Self {
        Self(Command::Define { i, image })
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
        let slot = c.textures.active(TARGET)?.clone();
        match &self.0 {
            Command::Blocks(patch, data) => patch.apply(c, &data.bytes),
            Command::Define { i, image } => {
                if lock(&slot).immutable {
                    return Err(INVALID_OPERATION);
                }
                framebuffer::before_update(c, &slot, *i)?;
                let mut tex = lock(&slot);
                if tex.immutable {
                    return Err(INVALID_OPERATION);
                }
                *tex.at_mut(*i)? = Some(image.clone());
                tex.chain = None;
                Ok(())
            }
            Command::Patch {
                i,
                at,
                size,
                data,
                signed,
            } => {
                let rows = Unpack::default().rows(*size, RGBA, U8)?;
                patch(c, *i, *at, *size, rows, Input::Saved(&data.bytes, *signed))
            }
        }
    }
}

enum Input<'a> {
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
        let slot = c.textures.active(target)?;
        if !(0..=14).contains(&level) || border != 0 || w > 16384 >> level || h > 16384 >> level {
            return Err(INVALID_VALUE);
        }
        let internal = internal as u32;
        let rgtc = blocks::supported(c.client, internal).filter(|_| c.client == Client::Desktop);
        if (matches!(format, RED_INTEGER | RGBA_INTEGER) || word_type(internal).is_some())
            && (c.client != Client::Es
                || word_type(internal) != Some(ty)
                || format != RED_INTEGER
                || vertex::has_unpack(c) && !src.addr().is_multiple_of(4))
        {
            return Err(INVALID_OPERATION);
        }
        let legacy = legacy_color(internal) || legacy_color(format);
        if legacy && (c.client != Client::Es || internal != format) {
            return Err(INVALID_OPERATION);
        }
        let accepted = legacy
            || rgtc.is_some()
            || word_type(internal).is_some()
            || matches!(
                (internal, format),
                (RGBA | RGBA8 | SRGB8_ALPHA8, RGBA | BGRA)
                    | (RGB | RGB8 | SRGB8, RGB)
                    | (RED | R8, RED)
                    | (RG | RG8, RG)
            );
        if !accepted
            && !(c.client == Client::Desktop
                && matches!(
                    internal,
                    RGB | RGBA | RED | RG | R8 | RG8 | RGB8 | RGBA8 | SRGB8 | SRGB8_ALPHA8
                ))
        {
            return Err(INVALID_OPERATION);
        }
        let size = extent(w, h)?;
        let signed = rgtc.is_some() && ty == 0x1400;
        let rows = c
            .textures
            .unpack
            .rows(size, format, if signed { U8 } else { ty })?;
        let budget = lock(&c.objects).textures.budget.clone();
        let record = legacy::recording_upload(c);
        if !record && lock(slot).immutable {
            return Err(INVALID_OPERATION);
        }
        let mut bytes = blank(&budget, size, internal).map_err(|_| legacy::upload_oom(c))?;
        vertex::unpack(c, src.expose_provenance(), rows.span, |source| {
            if !source.is_null() {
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
            }
            Ok(())
        })?;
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
        if matches!(format, RED_INTEGER | RGBA_INTEGER)
            && (c.client != Client::Es
                || format != RED_INTEGER
                || !matches!(ty, INT | UINT)
                || vertex::has_unpack(c) && !src.addr().is_multiple_of(4))
        {
            return Err(INVALID_OPERATION);
        }
        if legacy_color(format) && c.client != Client::Es {
            return Err(INVALID_ENUM);
        }
        let signed = ty == 0x1400 && c.client == Client::Desktop;
        let rows = c
            .textures
            .unpack
            .rows(size, format, if signed { U8 } else { ty })?;
        c.textures.active(target)?;
        if legacy::recording_upload(c) {
            let budget = lock(&c.objects).textures.budget.clone();
            let mut data = Pixels::new(&budget, size).map_err(|_| legacy::upload_oom(c))?;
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
                    i: level,
                    at,
                    size,
                    data,
                    signed,
                })),
            );
        }
        patch(c, level, at, size, rows, Input::Client(src, signed))
    })
}

fn patch(
    c: &mut Binding,
    level: i32,
    at: [u32; 2],
    size: [u32; 2],
    rows: Rows,
    input: Input<'_>,
) -> Result<()> {
    let slot = c.textures.active(TARGET)?.clone();
    framebuffer::before_update(c, &slot, level)?;
    let budget = lock(&c.objects).textures.budget.clone();
    let mut tex = lock(&slot);
    let old = tex.at_mut(level)?.as_mut().ok_or(INVALID_OPERATION)?;
    if word_type(old.internal) != rows.integer
        || (legacy_color(old.internal) || legacy_color(rows.format)) && old.internal != rows.format
    {
        return Err(INVALID_OPERATION);
    }
    let signed = match input {
        Input::Saved(_, s) | Input::Client(_, s) => s,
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
        tex.chain = None;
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
        // Pin the generation but release its name lock before capturing
        // an unpack buffer or waiting on a GPU-produced region.
        let previous = old.clone();
        drop(tex);
        let mut data = Pixels::new(&budget, size)?;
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
        let update = |p: &Plane| {
            let offset =
                u64::from(p.offset) + u64::from(at[1]) * u64::from(p.stride) + u64::from(at[0]) * 4;
            p.buffer
                .write_rows(offset, p.stride, size[0] * 4, &data.bytes)
                .map_err(|_| INVALID_OPERATION)
        };
        let mut tex = lock(&slot);
        let current = tex.at(level as usize).ok_or(INVALID_OPERATION)?;
        if !Arc::ptr_eq(current, &previous) {
            return Err(INVALID_OPERATION);
        }
        // The slot and our local pin are the only two references. No draw
        // can capture a new one under the slot lock during this one write.
        if Arc::strong_count(&previous) == 2 {
            let Source::Rendered(existing) = &previous.source else {
                unreachable!()
            };
            update(existing)?;
            tex.chain = None;
            return Ok(());
        }
        drop(tex);
        let replacement = Plane::texture(device, full, &budget)?;
        if size != full {
            if word_type(previous.internal).is_some() {
                image::seed_word(device, &previous, &replacement)?;
            } else {
                copy::seed(device, &previous, &replacement)?;
            }
        }
        update(&replacement)?;
        let mut tex = lock(&slot);
        let dest = tex.at_mut(level)?;
        if dest.as_ref().is_none_or(|v| !Arc::ptr_eq(v, &previous)) {
            return Err(INVALID_OPERATION);
        }
        *dest = Some(Arc::new(Level::new(
            full,
            previous.internal,
            Source::Rendered(replacement),
        )));
        tex.chain = None;
        return Ok(());
    }
    input.access(c, rows.span, |source| {
        let Source::Owned(store) = &old.source else {
            return Err(INVALID_OPERATION);
        };
        if source.is_null() {
            return Err(INVALID_VALUE);
        }
        if Arc::strong_count(old) > 1 {
            let mut replacement = Pixels::new(&store.budget, full)?;
            if size != full {
                replacement.bytes.copy_from_slice(&store.bytes);
            }
            *old = Arc::new(Level::new(full, old.internal, Source::Owned(replacement)));
        }
        let unique = Arc::get_mut(old).ok_or(INVALID_OPERATION)?;
        *lock(&unique.gpu) = Cache::default();
        let Source::Owned(store) = &mut unique.source else {
            return Err(INVALID_OPERATION);
        };
        // SAFETY: the destination rectangle is inside the allocation and the source uses the checked unpack layout.
        unsafe {
            rows.copy(source, size, &mut store.bytes, at, full[0], channels);
        }
        Ok(())
    })?;
    tex.chain = None;
    Ok(())
}
