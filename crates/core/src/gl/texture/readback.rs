//! Desktop glGetTexImage selects an absolute image level independently of
//! the sampler and its base/max window. Read sRGB values in storage space.
use super::*;
mod compressed;
use g31_abi::pixel::{Request, Source as Layout};

pub(super) unsafe extern "C" fn get_image(
    target: u32,
    index: i32,
    format: u32,
    ty: u32,
    data: *mut c_void,
) {
    if !synchronize() {
        return;
    }
    current(|c| {
        if c.client != Client::Desktop || c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let texture = c.textures.active(target)?;
        if !(0..=14).contains(&index) {
            return Err(INVALID_VALUE);
        }
        // Pin the exact image generation and release the texture lock before
        // acquiring any pack buffer or waiting for a producer.
        let level = lock(texture).at(index as usize).cloned();
        // GetCompressedTexImage returns the original bytes. This call
        // requests normalized channels and obeys the ordinary pack state.
        let level = level.as_deref();
        let size = level.map_or([0, 0], |l| l.size);
        let request = Request {
            rect: [0, 0, size[0] as i32, size[1] as i32],
            format,
            ty,
            data,
        };
        if let Some(image) = level.filter(|l| l.block().is_some()) {
            // SAFETY: the caller owns the requested client or buffer span.
            return unsafe { compressed::read(c, request, image) };
        }
        // SAFETY: the caller owns the requested client or buffer span.
        unsafe { read_level(c, request, level) }
    })
}

/// Reading an uploaded texture through a framebuffer must not replace
/// its pixels with a render target, discard mip state or consume a GPU BO.
pub(in crate::gl) unsafe fn attachment(
    c: &Binding,
    request: Request,
    tex: &Slot,
    level: i32,
) -> Result<()> {
    let image = lock(tex).at(level as usize).cloned().ok_or(0x506u32)?;
    if !image.color_attachment() {
        return Err(0x506);
    }
    // SAFETY: the FBO read already validated its target and supplies the
    // same caller-owned storage contract as a texture read.
    unsafe { read_level(c, request, Some(&image)) }
}
unsafe fn read_level(c: &Binding, request: Request, level: Option<&Level>) -> Result<()> {
    let size = level.map_or([0, 0], |l| l.size);
    let plane = match level.map(|v| &v.source) {
        Some(Source::External(image)) => Some(Plane::imported(image)?),
        Some(Source::Rendered(p)) => Some(p.clone()),
        _ => None,
    };
    let _pin = plane
        .as_ref()
        .map(|p| p.buffer.image_read())
        .transpose()
        .map_err(|_| INVALID_OPERATION)?;
    let dev = super::super::framebuffer::pooled_device(c);
    let (view, rect) = match plane.as_ref() {
        Some(p) => {
            let (v, r) = p.read_rect(dev.as_ref(), request.rect)?;
            (Some(v), r)
        }
        None => (None, request.rect),
    };
    let request = Request { rect, ..request };
    let src_bpp = level.as_ref().map_or(4, |l| {
        if view.is_some() {
            plane_bpp(l.internal)
        } else {
            native_bpp(l.internal).unwrap_or(4)
        }
    });
    let layout = Layout {
        size: view.as_ref().map_or(size, |v| v.size()),
        top_down: false,
        offset: view.as_ref().map_or(0, |v| v.offset()),
        stride: view
            .as_ref()
            .map_or(size[0] * src_bpp as u32, |v| v.stride()),
        bgra: view.as_ref().is_some_and(|v| v.bgra()),
        opaque: level
            .as_ref()
            .is_some_and(|l| word_type(l.internal).is_none() && l.channels() < 4),
    };
    let fetch = |at: u64, row: &mut [u8]| {
        if let Some(v) = &view {
            if src_bpp == 1 {
                let n = row.len() / 4;
                let mut raw = vec![0u8; n];
                v.read_linear(at, &mut raw)?;
                for (r, out) in raw.into_iter().zip(row.as_chunks_mut::<4>().0) {
                    *out = [r, 0, 0, 255];
                }
                return Ok(());
            }
            if src_bpp == 2 && matches!(level.map(|l| l.internal), Some(RG8)) {
                let n = row.len() / 4;
                let mut raw = vec![0u8; n * 2];
                v.read_linear(at, &mut raw)?;
                for (rg, out) in raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(row.as_chunks_mut::<4>().0)
                {
                    *out = [rg[0], rg[1], 0, 255];
                }
                return Ok(());
            }
            return v.read_linear(at, row);
        }
        let Some(Source::Owned(pixels)) = level.as_ref().map(|v| &v.source) else {
            return Err(INVALID_OPERATION);
        };
        let at = usize::try_from(at).map_err(|_| INVALID_OPERATION)?;
        let src = pixels
            .bytes
            .get(at..)
            .and_then(|b| b.get(..row.len()))
            .ok_or(INVALID_OPERATION)?;
        row.copy_from_slice(src);
        Ok(())
    };
    // SAFETY: GL supplies the selected output layout or a pack buffer
    // offset. The same checked staging path is used by framebuffer reads.
    if let Some(ty) = level.and_then(|l| word_type(l.internal)) {
        if matches!(request.ty, INT | UINT) && request.ty != ty {
            return Err(INVALID_OPERATION);
        }
        // SAFETY: a retained integer level always stores one raw word per
        // pixel. The common pack code validates all rows and PBO limits.
        return super::super::vertex::with_pack(c, |dst| unsafe {
            g31_abi::pixel::read_word_locked(c.pack, request, layout, dst, fetch)
        });
    }
    if let Some(bytes) = view.as_ref().and_then(|v| v.contiguous_bytes())
        && unsafe { super::super::pack::read_contiguous_rgba8(c, request, layout, bytes)? }
    {
        return Ok(());
    }
    unsafe { super::super::pack::read(c, request, layout, fetch) }
}

/// Materialize only the color rows used by the selected mip base. The
/// caller pins the plane for the duration of this conversion.
#[cfg(test)]
pub(super) fn copy_plane(
    budget: &Arc<AtomicUsize>,
    size: [u32; 2],
    stride: u32,
    offset: u32,
    bgra: bool,
    opaque: bool,
    fetch: impl FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<Pixels> {
    copy_plane_fourcc(budget, size, stride, offset, 4, 0, bgra, opaque, fetch)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn copy_plane_fourcc(
    budget: &Arc<AtomicUsize>,
    size: [u32; 2],
    stride: u32,
    offset: u32,
    src_bpp: usize,
    fourcc: u32,
    bgra: bool,
    opaque: bool,
    mut fetch: impl FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<Pixels> {
    let raw_row_len = (size[0] as usize)
        .checked_mul(src_bpp)
        .filter(|n| *n > 0 && *n <= stride as usize)
        .ok_or(INVALID_OPERATION)?;
    if size[1] == 0 {
        return Err(INVALID_OPERATION);
    }
    let dst_bpp = if src_bpp == 8 { 8 } else { 4 };
    let dst_len = (size[0] as usize)
        .checked_mul(size[1] as usize)
        .and_then(|v| v.checked_mul(dst_bpp))
        .ok_or(OUT_OF_MEMORY)?;
    let mut pixels = Pixels::allocate(budget, dst_len)?;
    if src_bpp == dst_bpp {
        for (i, row) in pixels.bytes.chunks_exact_mut(raw_row_len).enumerate() {
            fetch(u64::from(offset) + i as u64 * u64::from(stride), row)?;
            if src_bpp == 4 && (bgra || opaque) {
                for pixel in row.as_chunks_mut::<4>().0 {
                    if bgra {
                        pixel.swap(0, 2);
                    }
                    if opaque {
                        pixel[3] = 255;
                    }
                }
            }
        }
        return Ok(pixels);
    }
    let mut raw = vec![0u8; raw_row_len];
    let dst_row_len = (size[0] as usize) * 4;
    for (i, row) in pixels.bytes.chunks_exact_mut(dst_row_len).enumerate() {
        fetch(u64::from(offset) + i as u64 * u64::from(stride), &mut raw)?;
        match src_bpp {
            1 => {
                for (&r, pixel) in raw.iter().zip(row.as_chunks_mut::<4>().0) {
                    *pixel = [r, 0, 0, 255];
                }
            }
            2 if fourcc == super::super::framebuffer::RGB565_FOURCC => {
                for (&p, pixel) in raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(row.as_chunks_mut::<4>().0)
                {
                    let v = u16::from_le_bytes(p);
                    let r = ((v >> 11) & 0x1f) as u8;
                    let g = ((v >> 5) & 0x3f) as u8;
                    let b = (v & 0x1f) as u8;
                    *pixel = [
                        (r << 3) | (r >> 2),
                        (g << 2) | (g >> 4),
                        (b << 3) | (b >> 2),
                        255,
                    ];
                }
            }
            2 if fourcc == super::super::framebuffer::RGBA4_FOURCC => {
                for (&p, pixel) in raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(row.as_chunks_mut::<4>().0)
                {
                    let v = u16::from_le_bytes(p);
                    let r = ((v >> 12) & 0xf) as u8;
                    let g = ((v >> 8) & 0xf) as u8;
                    let b = ((v >> 4) & 0xf) as u8;
                    let a = (v & 0xf) as u8;
                    *pixel = [r * 17, g * 17, b * 17, a * 17];
                }
            }
            2 => {
                for (rg, pixel) in raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(row.as_chunks_mut::<4>().0)
                {
                    *pixel = [rg[0], rg[1], 0, 255];
                }
            }
            _ => return Err(INVALID_OPERATION),
        }
    }
    Ok(pixels)
}

#[test]
fn padded_render_target_reads_only_pixels_and_releases_failed_shadows() {
    let budget = Arc::new(AtomicUsize::new(0));
    let mut calls = Vec::new();
    let pixels = copy_plane(&budget, [3, 2], 64, 128, true, true, |at, out| {
        calls.push((at, out.len()));
        for (i, p) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *p = [at as u8, 2, i as u8, 0];
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(calls, [(128, 12), (192, 12)]);
    assert_eq!(pixels.bytes[..4], [0, 2, 128, 255]);
    assert_eq!(pixels.bytes[20..], [2, 2, 192, 255]);
    drop(pixels);
    let failed = copy_plane(&budget, [3, 2], 64, 64, false, false, |offset, row| {
        if offset > 64 {
            return Err(INVALID_OPERATION);
        }
        row.fill(1);
        Ok(())
    });
    assert!(matches!(failed, Err(INVALID_OPERATION)));
    assert_eq!(budget.load(Ordering::Acquire), 0);
}
