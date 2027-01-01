//! The application's compressed level is immutable while referenced by
//! a draw or display list. Device-specific materialization happens later.
use super::super::{framebuffer, legacy, vertex};
use super::*;
use g31_linux::BlockFormat;
pub(super) mod gpu;
pub(super) mod rgtc;

const DIMENSIONS: [[u8; 2]; 14] = [
    [4, 4],
    [5, 4],
    [5, 5],
    [6, 5],
    [6, 6],
    [8, 5],
    [8, 6],
    [8, 8],
    [10, 5],
    [10, 6],
    [10, 8],
    [10, 10],
    [12, 10],
    [12, 12],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Spec {
    pub format: BlockFormat,
    pub srgb: bool,
}
impl Spec {
    pub fn channels(self) -> u32 {
        use BlockFormat::*;
        match self.format {
            Bc4 | Bc4Snorm | EacR11 | EacR11Snorm => 1,
            Bc5 | Bc5Snorm | EacRg11 | EacRg11Snorm => 2,
            Etc2Rgb8 | Bc1Rgb | Bc6hUfloat | Bc6hSfloat => 3,
            _ => 4,
        }
    }
    pub fn signed(self) -> bool {
        use BlockFormat::*;
        matches!(
            self.format,
            Bc4Snorm | Bc5Snorm | EacR11Snorm | EacRg11Snorm
        )
    }
    /// Its blocks without the encoding of their numbers.
    pub fn kind(self) -> BlockFormat {
        use BlockFormat::*;
        match self.format {
            Bc4Snorm => Bc4,
            Bc5Snorm => Bc5,
            EacR11Snorm => EacR11,
            EacRg11Snorm => EacRg11,
            Bc6hSfloat => Bc6hUfloat,
            other => other,
        }
    }
    pub fn bits(self, channel: u32) -> i32 {
        use BlockFormat::*;
        if channel >= self.channels() {
            return 0;
        }
        match self.format {
            EacR11 | EacR11Snorm | EacRg11 | EacRg11Snorm => 11,
            Bc6hUfloat | Bc6hSfloat => 16,
            Etc2Rgb8A1 | Bc1Rgba if channel == 3 => 1,
            _ => 8,
        }
    }
    pub fn bytes(self, size: [u32; 2]) -> Result<usize> {
        if size.contains(&0) {
            return Ok(0);
        }
        self.format.level_bytes(size).map_err(|_| INVALID_VALUE)
    }
}

const DXT1_RGB: u32 = 0x83f0;
const DXT1_RGBA: u32 = 0x83f1;
const DXT3_RGBA: u32 = 0x83f2;
const DXT5_RGBA: u32 = 0x83f3;
const ETC1_RGB8: u32 = 0x8d64;
/// One and two channels, without a sign and with one.
const RGTC: std::ops::RangeInclusive<u32> = 0x8dbb..=0x8dbe;
const SRGB_DXT1: u32 = 0x8c4c;
const SRGB_DXT5: u32 = 0x8c4f;
const RGBA_BPTC: u32 = 0x8e8c;
const RGB_BPTC_UFLOAT: u32 = 0x8e8f;

pub(super) fn spec(token: u32) -> Option<Spec> {
    use BlockFormat::*;
    let format = match token {
        DXT1_RGB => Bc1Rgb,
        DXT1_RGBA => Bc1Rgba,
        DXT3_RGBA => Bc2Rgba,
        DXT5_RGBA => Bc3Rgba,
        SRGB_DXT1 => Bc1Rgb,
        0x8c4d => Bc1Rgba,
        0x8c4e => Bc2Rgba,
        SRGB_DXT5 => Bc3Rgba,
        RGBA_BPTC | 0x8e8d => Bc7,
        0x8e8e => Bc6hSfloat,
        RGB_BPTC_UFLOAT => Bc6hUfloat,
        0x8dbb => Bc4,
        0x8dbc => Bc4Snorm,
        0x8dbd => Bc5,
        0x8dbe => Bc5Snorm,
        0x9270 => EacR11,
        0x9271 => EacR11Snorm,
        0x9272 => EacRg11,
        0x9273 => EacRg11Snorm,
        ETC1_RGB8 | 0x9274 | 0x9275 => Etc2Rgb8,
        0x9276 | 0x9277 => Etc2Rgb8A1,
        0x9278 | 0x9279 => Etc2Rgba8,
        0x93b0..=0x93bd | 0x93d0..=0x93dd => {
            let [width, height] = DIMENSIONS[(token & 15) as usize];
            Astc { width, height }
        }
        _ => return None,
    };
    Some(Spec {
        format,
        srgb: matches!(
            token,
            0x9275 | 0x9277 | 0x9279 | 0x93d0..=0x93dd | SRGB_DXT1..=SRGB_DXT5 | 0x8e8d
        ),
    })
}

/// Supported block-compressed formats per client profile. Native hardware
/// sampling vs lossless host decode is selected per device at upload time.
pub(super) fn formats(client: Client) -> impl Iterator<Item = u32> {
    (DXT1_RGB..=DXT5_RGBA)
        .chain(SRGB_DXT1..=SRGB_DXT5)
        .chain(RGTC)
        .chain(std::iter::once(ETC1_RGB8))
        .chain(0x9270..=0x9279)
        .chain(0x93b0..=0x93bd)
        .chain(0x93d0..=0x93dd)
        .filter(move |&token| is_allowed(client, token))
}
/// Desktop OpenGL has only those of its version 3.0.
fn is_allowed(client: Client, token: u32) -> bool {
    client == Client::Es || RGTC.contains(&token)
}
pub(super) fn supported(client: Client, token: u32) -> Option<Spec> {
    spec(token).filter(|_| is_allowed(client, token))
}

fn storage(c: &mut Binding, len: usize) -> Result<Pixels> {
    let budget = lock(&c.objects).textures.budget.clone();
    Pixels::allocate(&budget, len).map_err(|_| legacy::upload_oom(c))
}
fn bytes(spec: Spec, size: [u32; 2], given: i32) -> Result<usize> {
    let need = spec.bytes(size)?;
    if usize::try_from(given).ok() != Some(need) {
        return Err(INVALID_VALUE);
    }
    Ok(need)
}

// Pixel-buffer offset zero is valid while bound. After resolving a PBO
// it is a real host address. Reject stray offsets and address wrap before
// accessing client memory, as in the vertex and readback paths.
fn client_range(addr: usize, len: usize) -> Result<()> {
    if addr < 65536 || addr.checked_add(len).is_none() {
        return Err(INVALID_OPERATION);
    }
    Ok(())
}

/// The blocks of so many images behind each other. `given` is what the client
/// says about their size.
pub(super) fn read(
    c: &mut Binding,
    spec: Spec,
    size: [u32; 2],
    count: usize,
    given: i32,
    src: *const c_void,
    required: bool,
) -> Result<Vec<Pixels>> {
    let one = spec.bytes(size)?;
    let all = one.checked_mul(count).ok_or(INVALID_VALUE)?;
    if usize::try_from(given).ok() != Some(all) {
        return Err(INVALID_VALUE);
    }
    let mut images = Vec::with_capacity(count);
    for _ in 0..count {
        images.push(storage(c, one)?);
    }
    vertex::unpack(c, src.expose_provenance(), all, |p| {
        if all == 0 || p.is_null() && !required {
            return Ok(());
        }
        if p.is_null() {
            return Err(INVALID_VALUE);
        }
        client_range(p.addr(), all)?;
        for (i, image) in images.iter_mut().enumerate() {
            // SAFETY: the caller keeps as many bytes readable through the
            // return, or unpack provides a locked, bounds-checked buffer.
            unsafe {
                let from = p.cast::<u8>().add(i * one);
                std::ptr::copy_nonoverlapping(from, image.bytes.as_mut_ptr(), one);
            }
        }
        Ok(())
    })?;
    Ok(images)
}

pub(super) unsafe extern "C" fn image(
    target: u32,
    i: i32,
    internal: u32,
    w: i32,
    h: i32,
    border: i32,
    n: i32,
    src: *const c_void,
) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let slot = c.textures.image_target(target)?;
        let spec = supported(c.client, internal).ok_or(INVALID_ENUM)?;
        if !(0..=14).contains(&i) || border != 0 || w > 16384 >> i || h > 16384 >> i {
            return Err(INVALID_VALUE);
        }
        let size = extent(w, h)?;
        if is_face(target) && w != h {
            return Err(INVALID_VALUE);
        }
        let len = bytes(spec, size, n)?;
        let recording = legacy::recording_upload(c);
        if !recording && lock(slot).immutable {
            return Err(INVALID_OPERATION);
        }
        let mut store = storage(c, len)?;
        vertex::unpack(c, src.expose_provenance(), len, |p| {
            if len > 0 && !p.is_null() {
                client_range(p.addr(), len)?;
                // SAFETY: unpack validated the PBO interval or the caller
                // supplies imageSize readable bytes. Ignore pixel row skips.
                unsafe {
                    std::ptr::copy_nonoverlapping(p.cast::<u8>(), store.bytes.as_mut_ptr(), len);
                }
            }
            Ok(())
        })?;
        let level = Arc::new(Level::new(size, internal, Source::Blocks(store)));
        let upload = Upload::define(target, i, level);
        if recording {
            legacy::upload(c, Arc::new(upload))
        } else {
            upload.apply(c)
        }
    })
}

#[derive(Clone, Copy)]
pub(super) struct Patch {
    target: u32,
    i: i32,
    internal: u32,
    at: [u32; 2],
    size: [u32; 2],
}
impl Patch {
    pub fn new(target: u32, i: i32, internal: u32, at: [u32; 2], size: [u32; 2]) -> Self {
        Self {
            target,
            i,
            internal,
            at,
            size,
        }
    }
    pub fn validate(self, image: &Level, spec: Spec) -> Result<()> {
        if image.internal != self.internal || !matches!(image.source, Source::Blocks(_)) {
            return Err(INVALID_OPERATION);
        }
        for (axis, unit) in spec.format.dimensions().into_iter().enumerate() {
            let end = self.at[axis]
                .checked_add(self.size[axis])
                .filter(|&n| n <= image.size[axis])
                .ok_or(INVALID_VALUE)?;
            if !self.at[axis].is_multiple_of(unit)
                || !self.size[axis].is_multiple_of(unit) && end != image.size[axis]
            {
                return Err(INVALID_OPERATION);
            }
        }
        Ok(())
    }
    pub fn apply(self, c: &mut Binding, data: &[u8]) -> Result<()> {
        let slot = c.textures.image_target(self.target)?.clone();
        self.apply_to(c, &slot, data)
    }
    pub fn apply_to(self, c: &mut Binding, slot: &Slot, data: &[u8]) -> Result<()> {
        let spec = supported(c.client, self.internal).ok_or(INVALID_ENUM)?;
        framebuffer::before_update(c, slot, self.i)?;
        let mut tex = lock(slot);
        let old = tex.at(self.i as usize).ok_or(INVALID_OPERATION)?;
        self.validate(old, spec)?;
        if data.len() != spec.bytes(self.size)? {
            return Err(INVALID_VALUE);
        }
        if data.is_empty() {
            return Ok(());
        }
        tex.touch();
        self.replace(tex.at_mut(self.i)?.as_mut().ok_or(INVALID_OPERATION)?, data)
    }
    fn replace(self, level: &mut Arc<Level>, data: &[u8]) -> Result<()> {
        let spec = level.block().ok_or(INVALID_OPERATION)?;
        self.validate(level, spec)?;
        if data.len() != spec.bytes(self.size)? {
            return Err(INVALID_VALUE);
        }
        if data.is_empty() {
            return Ok(());
        }
        let full = level.size;
        let [bw, bh] = spec.format.dimensions();
        let block = spec.format.block_bytes() as usize;
        let pitch = full[0].div_ceil(bw) as usize * block;
        let line = self.size[0].div_ceil(bw) as usize * block;
        let first = (self.at[1] / bh) as usize * pitch + (self.at[0] / bw) as usize * block;
        // A queued draw can still own the old mip chain and upload cache.
        if Arc::get_mut(level).is_none() {
            let Source::Blocks(old) = &level.source else {
                return Err(INVALID_OPERATION);
            };
            let mut copy = Pixels::allocate(&old.budget, old.bytes.len())?;
            copy.bytes.copy_from_slice(&old.bytes);
            *level = Arc::new(Level::new(full, self.internal, Source::Blocks(copy)));
        }
        let current = Arc::get_mut(level).ok_or(INVALID_OPERATION)?;
        let Source::Blocks(raw) = &mut current.source else {
            return Err(INVALID_OPERATION);
        };
        for (row, src) in data.chunks_exact(line).enumerate() {
            let start = first + pitch * row;
            raw.bytes[start..start + line].copy_from_slice(src);
        }
        current.gpu = Mutex::default();
        Ok(())
    }
}

pub(super) unsafe extern "C" fn sub(
    target: u32,
    i: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    internal: u32,
    n: i32,
    src: *const c_void,
) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let slot = c.textures.image_target(target)?;
        if !(0..=14).contains(&i) || x < 0 || y < 0 {
            return Err(INVALID_VALUE);
        }
        let fmt = supported(c.client, internal).ok_or(INVALID_ENUM)?;
        let size = extent(w, h)?;
        let patch = Patch::new(target, i, internal, [x as u32, y as u32], size);
        let recording = legacy::recording_upload(c);
        if !recording {
            let texture = lock(slot);
            patch.validate(texture.at(i as usize).ok_or(INVALID_OPERATION)?, fmt)?;
        }
        let len = bytes(fmt, size, n)?;
        let mut data = storage(c, len)?;
        vertex::unpack(c, src.expose_provenance(), len, |p| {
            if len != 0 {
                if p.is_null() {
                    return Err(INVALID_VALUE);
                }
                client_range(p.addr(), len)?;
                // SAFETY: caller keeps the client range readable through
                // return, or unpack provides a locked, bounds-checked PBO.
                unsafe {
                    std::ptr::copy_nonoverlapping(p.cast::<u8>(), data.bytes.as_mut_ptr(), len);
                }
            }
            Ok(())
        })?;
        if recording {
            legacy::upload(c, Arc::new(Upload::compressed(patch, data)))
        } else {
            patch.apply(c, &data.bytes)
        }
    })
}

pub(super) unsafe extern "C" fn readback(target: u32, index: i32, dst: *mut c_void) {
    current(|c| {
        if c.client != Client::Desktop || c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let slot = c.textures.image_target(target)?;
        if !(0..=14).contains(&index) {
            return Err(INVALID_VALUE);
        }
        let image = lock(slot)
            .at(index as usize)
            .cloned()
            .ok_or(INVALID_OPERATION)?;
        let Source::Blocks(raw) = &image.source else {
            return Err(INVALID_OPERATION);
        };
        let len = raw.bytes.len();
        vertex::with_pack(c, |buffer| {
            if let Some(out) = buffer {
                let offset = dst.expose_provenance();
                let end = offset.checked_add(len).ok_or(INVALID_OPERATION)?;
                out.get_mut(offset..end)
                    .ok_or(INVALID_OPERATION)?
                    .copy_from_slice(&raw.bytes);
            } else if len > 0 {
                if dst.is_null() {
                    return Err(INVALID_VALUE);
                }
                client_range(dst.addr(), len)?;
                // SAFETY: the GL caller supplies the queried image byte count.
                unsafe {
                    std::ptr::copy_nonoverlapping(raw.bytes.as_ptr(), dst.cast::<u8>(), len);
                }
            }
            Ok(())
        })
    })
}
