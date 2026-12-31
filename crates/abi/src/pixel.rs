//! Shared readback layout for EGL, GLX and GL framebuffer objects. All state
//! lives in the current GL context. The caller's row provider is borrowed
//! for one synchronous core call.
use crate::{GlApi, Handle};
use std::{ffi::CStr, ptr};

type Result<T> = std::result::Result<T, u32>;
const ENUM: u32 = 0x500;
const VALUE: u32 = 0x501;
const OP: u32 = 0x502;
const OOM: u32 = 0x505;

/// The provider fills exactly len bytes of a private staging row and
/// returns a GL error or zero. It must not enter the current GL context.
pub type Fetch = unsafe extern "C" fn(Handle, u64, *mut u8, usize) -> u32;

#[derive(Clone, Copy)]
pub struct Pack {
    pub row_length: i32,
    pub skip_rows: i32,
    pub skip_pixels: i32,
    pub alignment: i32,
}
impl Default for Pack {
    fn default() -> Self {
        Self {
            row_length: 0,
            skip_rows: 0,
            skip_pixels: 0,
            alignment: 4,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Source {
    pub size: [u32; 2],
    pub offset: u64,
    pub stride: u32,
    pub top_down: bool,
    pub bgra: bool,
    pub opaque: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Request {
    pub rect: [i32; 4],
    pub format: u32,
    pub ty: u32,
    pub data: Handle,
}

fn channels(format: u32, ty: u32, es: bool) -> Result<&'static [usize]> {
    let order = color_channels(format, es);
    if matches!(order, Err(ENUM)) {
        return Err(ENUM);
    }
    if ty != 0x1401 {
        return Err(
            if matches!(ty,0x1400..=0x1406|0x140b|0x8033..=0x8036|0x8363..=0x8368|0x8c3b|0x8c3e) {
                OP
            } else {
                ENUM
            },
        );
    }
    order
}
fn color_channels(format: u32, es: bool) -> Result<&'static [usize]> {
    match format {
        0x1908 => Ok(&[0, 1, 2, 3]),
        0x80e1 => Ok(&[2, 1, 0, 3]),
        0x1907 if !es => Ok(&[0, 1, 2]),
        0x80e0 if !es => Ok(&[2, 1, 0]),
        0x8227 if !es => Ok(&[0, 1]),
        0x1903 if !es => Ok(&[0]),
        0x1904 if !es => Ok(&[1]),
        0x1905 if !es => Ok(&[2]),
        0x1901..=0x1903 | 0x1907 | 0x8227 | 0x8228 | 0x84f9 | 0x8d94 | 0x8d98 | 0x8d99 => Err(OP),
        // Alpha and luminance, which only textures can have.
        0x1906 | 0x1909 | 0x190a if es => Err(OP),
        _ => Err(ENUM),
    }
}

/// Bytes of a number and of a whole texel. Some types pack a texel into one
/// number. None if `format` and `ty` do not go together.
fn texel_bytes(format: u32, ty: u32) -> Option<[usize; 2]> {
    let channels = match format {
        0x1903..=0x1905 | 0x8d94 => 1,
        0x8227 | 0x8228 => 2,
        0x1907 | 0x80e0 | 0x8d98 => 3,
        0x1908 | 0x80e1 | 0x8d99 => 4,
        _ => return None,
    };
    let number = match (ty, channels) {
        (0x1400 | 0x1401, _) => 1,
        (0x1402 | 0x1403 | 0x140b, _) => 2,
        (0x1404..=0x1406, _) => 4,
        (0x8368, 4) | (0x8c3b, 3) => return Some([4, 4]),
        _ => return None,
    };
    Some([number, channels * number])
}

/// A texture read of normalized components converted by the caller.
/// Each field is measured in bytes except the ordered channel indices.
pub struct NormalizedRows {
    pub channels: &'static [usize],
    pub scalar: usize,
    pub stride: usize,
    pub start: usize,
    pub required: usize,
}
/// Compute a complete destination span before exposing a PBO or client
/// pointer. Framebuffer reads retain their own stricter type checks.
pub fn normalized_rows(pack: Pack, request: Request) -> Result<NormalizedRows> {
    let scalar = match request.ty {
        0x1400 | 0x1401 => 1,
        0x1402 | 0x1403 | 0x140b => 2,
        0x1404..=0x1406 => 4,
        _ => return Err(OP),
    };
    let layout = Layout::with_bytes(
        pack,
        Request {
            ty: 0x1401,
            ..request
        },
        false,
        scalar,
    )?;
    Ok(NormalizedRows {
        channels: layout.channels,
        scalar,
        stride: layout.stride,
        start: layout.start,
        required: layout.required,
    })
}

struct Layout {
    pixel: usize,
    channels: &'static [usize],
    stride: usize,
    start: usize,
    required: usize,
}

impl Layout {
    fn new(pack: Pack, request: Request, es: bool) -> Result<Self> {
        Self::with_bytes(pack, request, es, 1)
    }
    /// For texels of any type, which the caller makes.
    fn raw(pack: Pack, request: Request) -> Result<Self> {
        let Some([_, pixel]) = texel_bytes(request.format, request.ty) else {
            let known = channels(request.format, request.ty, true);
            return Err(if known == Err(ENUM) { ENUM } else { OP });
        };
        Self::sized(pack, request.rect, pixel, &[])
    }
    fn with_bytes(pack: Pack, request: Request, es: bool, scalar: usize) -> Result<Self> {
        let channels = channels(request.format, request.ty, es);
        let pixel = scalar * channels.map_or(1, <[usize]>::len);
        let mut layout = Self::sized(pack, request.rect, pixel, &[])?;
        layout.channels = channels?;
        Ok(layout)
    }
    fn sized(pack: Pack, rect: [i32; 4], pixel: usize, channels: &'static [usize]) -> Result<Self> {
        let [_, _, width, height] = rect;
        if width < 0
            || height < 0
            || !matches!(pack.alignment, 1 | 2 | 4 | 8)
            || pack.row_length < 0
            || pack.skip_rows < 0
            || pack.skip_pixels < 0
        {
            return Err(VALUE);
        }
        let (w, h) = (width as usize, height as usize);
        if w == 0 || h == 0 {
            return Ok(Self {
                channels,
                pixel,
                stride: 0,
                start: 0,
                required: 0,
            });
        }
        let row = if pack.row_length == 0 {
            w
        } else {
            pack.row_length as usize
        };
        let stride = row
            .checked_mul(pixel)
            .and_then(|n| n.checked_next_multiple_of(pack.alignment as usize))
            .ok_or(OP)?;
        let skip = (pack.skip_pixels as usize).checked_mul(pixel).ok_or(OP)?;
        let start = (pack.skip_rows as usize)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(skip))
            .ok_or(OP)?;
        // Only the last row's active pixels contribute to the minimum span.
        let required = span(start, stride, w, h, pixel)?;
        Ok(Self {
            channels,
            pixel,
            stride,
            start,
            required,
        })
    }
    /// Where the rows go to, for a layout that has some.
    fn start_of(&self, request: Request, buffer: Option<&mut [u8]>) -> Result<*mut u8> {
        let base = request.data.addr();
        let end = base.checked_add(self.required).ok_or(OP)?;
        match buffer {
            Some(bytes) => Ok(bytes.get_mut(base..end).ok_or(OP)?.as_mut_ptr()),
            None if base < 65536 => Err(OP),
            None => Ok(request.data.cast()),
        }
    }
    fn clip(&self, rect: [i32; 4], size: [u32; 2]) -> Result<Option<Region>> {
        if self.required == 0 {
            return Ok(None);
        }
        let axis = |origin: i32, n: i32, bound: u32| {
            let a = i64::from(origin);
            let first = a.max(0);
            let end = (a + i64::from(n)).min(i64::from(bound));
            (
                first as u32,
                (end - first).max(0) as usize,
                (first - a) as usize,
            )
        };
        let (x, w, left) = axis(rect[0], rect[2], size[0]);
        let (y, h, bottom) = axis(rect[1], rect[3], size[1]);
        if w == 0 || h == 0 {
            return Ok(None);
        }
        let start = self
            .start
            .checked_add(bottom.checked_mul(self.stride).ok_or(OP)?)
            .and_then(|n| n.checked_add(left.checked_mul(self.pixel)?))
            .ok_or(OP)?;
        let end = span(start, self.stride, w, h, self.pixel)?;
        if end > self.required {
            return Err(OP);
        }
        Ok(Some(Region {
            x,
            y,
            w,
            h,
            start,
            bytes: end - start,
        }))
    }
}
fn span(start: usize, stride: usize, w: usize, h: usize, pixel: usize) -> Result<usize> {
    (h - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(start))
        .and_then(|n| n.checked_add(w.checked_mul(pixel)?))
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or(OP)
}

fn zeros(bytes: usize) -> Result<Vec<u8>> {
    let mut zeros = Vec::new();
    zeros.try_reserve_exact(bytes).map_err(|_| OOM)?;
    zeros.resize(bytes, 0);
    Ok(zeros)
}

struct Region {
    x: u32,
    y: u32,
    w: usize,
    h: usize,
    start: usize,
    bytes: usize,
}

impl Source {
    /// Whether the rows have room for all texels of so many bytes.
    fn holds(&self, texel: usize) -> bool {
        let stride = u64::from(self.stride);
        stride >= u64::from(self.size[0]) * texel as u64
            && self
                .offset
                .checked_add(u64::from(self.size[1]) * stride)
                .is_some()
    }
    /// Where the texel is, with y from the bottom to the top.
    fn at(&self, x: u32, y: u32, texel: usize) -> u64 {
        let y = if self.top_down {
            self.size[1] - 1 - y
        } else {
            y
        };
        self.offset + u64::from(y) * u64::from(self.stride) + u64::from(x) * texel as u64
    }
}

impl Region {
    fn stage(
        &self,
        layout: &Layout,
        src: Source,
        mut fetch: impl FnMut(u64, &mut [u8]) -> Result<()>,
    ) -> Result<Vec<u8>> {
        if !src.holds(4) {
            return Err(OP);
        }
        let pitch = self.w.checked_mul(4).ok_or(OOM)?;
        let mut staging = zeros(pitch.checked_mul(self.h).ok_or(OOM)?)?;
        for (j, row) in staging.chunks_exact_mut(pitch).enumerate() {
            fetch(src.at(self.x, self.y + j as u32, 4), row)?;
            // Compact in place. The output consumes at most four bytes,
            // so earlier converted pixels can never overwrite later inputs.
            let mut next = 0;
            for i in 0..self.w {
                let mut rgba = *row[i * 4..].first_chunk::<4>().unwrap();
                if src.bgra {
                    rgba.swap(0, 2);
                }
                if src.opaque {
                    rgba[3] = 255;
                }
                for &lane in layout.channels {
                    row[next] = rgba[lane];
                    next += 1;
                }
            }
        }
        Ok(staging)
    }
    fn rows(&self, layout: &Layout, staging: &[u8], mut write: impl FnMut(usize, &[u8])) {
        let width = self.w * layout.channels.len();
        if width == self.w * 4 && width == layout.stride {
            debug_assert_eq!(self.bytes, staging.len());
            write(0, staging);
            return;
        }
        for (j, row) in staging.chunks_exact(self.w * 4).enumerate() {
            write(j * layout.stride, &row[..width]);
        }
    }
    /// # Safety
    /// dst starts at the first clipped pixel with at least self.bytes
    /// writable bytes. Only the surviving pixels are touched.
    unsafe fn write(&self, layout: &Layout, staging: &[u8], dst: *mut u8) {
        self.rows(layout, staging, |offset, row| {
            // SAFETY: clip and span checked each row before the first write.
            unsafe { ptr::copy_nonoverlapping(row.as_ptr(), dst.add(offset), row.len()) }
        });
    }
}

unsafe fn proc(api: &GlApi, name: &CStr) -> Result<*const std::ffi::c_void> {
    let f = unsafe { (api.get_proc)(name.as_ptr()) };
    if f.is_null() { Err(OP) } else { Ok(f) }
}

unsafe fn context(api: &GlApi) -> Result<Pack> {
    // SAFETY: the negotiated core owns each process-lifetime GL function.
    let query = unsafe {
        std::mem::transmute::<*const std::ffi::c_void, unsafe extern "C" fn(u32, *mut i32)>(proc(
            api,
            c"glGetIntegerv",
        )?)
    };
    let get = |name| {
        let mut value = -1;
        unsafe { query(name, &mut value) }
        value
    };
    Ok(Pack {
        alignment: get(0x0d05),
        row_length: get(0x0d02),
        skip_rows: get(0x0d03),
        skip_pixels: get(0x0d04),
    })
}

/// # Safety
/// The core owns the optional destination store under its buffer lock. If
/// absent, request.data must be a writable client span per the pack state.
pub unsafe fn read_locked(
    pack: Pack,
    request: Request,
    es: bool,
    src: Source,
    destination: Option<&mut [u8]>,
    fetch: impl FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<()> {
    let layout = Layout::new(pack, request, es)?;
    // SAFETY: forwarding the validated normalized framebuffer layout.
    unsafe { read_layout(layout, request, src, destination, fetch) }
}

/// Read texels that the caller makes. `fetch` finds a row of them with so many
/// bytes each, and `convert` writes that row as the request describes it.
///
/// # Safety
/// Without a PBO, `request.data` must be writable up to the end of the last row
/// that the pack state describes.
pub unsafe fn read_raw_locked(
    pack: Pack,
    request: Request,
    src: Source,
    stored: usize,
    destination: Option<&mut [u8]>,
    mut fetch: impl FnMut(u64, &mut [u8]) -> Result<()>,
    convert: impl Fn(&[u8], &mut [u8]),
) -> Result<()> {
    let layout = Layout::raw(pack, request)?;
    let [number, _] = texel_bytes(request.format, request.ty).ok_or(OP)?;
    let apart = destination.is_some() && !request.data.addr().is_multiple_of(number);
    if src.bgra || src.opaque || apart || !src.holds(stored) {
        return Err(OP);
    }
    if layout.required == 0 {
        return Ok(());
    }
    let dst = layout.start_of(request, destination)?;
    let Some(region) = layout.clip(request.rect, src.size)? else {
        return Ok(());
    };
    // Nothing is written before all rows have arrived.
    let width = region.w * layout.pixel;
    let mut rows = zeros(width.checked_mul(region.h).ok_or(OOM)?)?;
    let mut row = zeros(region.w.checked_mul(stored).ok_or(OOM)?)?;
    for (j, out) in rows.chunks_exact_mut(width).enumerate() {
        fetch(src.at(region.x, region.y + j as u32, stored), &mut row)?;
        convert(&row, out);
    }
    for (j, row) in rows.chunks_exact(width).enumerate() {
        // SAFETY: `clip` has checked that the span of the layout, which the
        // caller provides, has all of these rows.
        unsafe {
            let to = dst.add(region.start + j * layout.stride);
            ptr::copy_nonoverlapping(row.as_ptr(), to, width);
        }
    }
    Ok(())
}

unsafe fn read_layout(
    layout: Layout,
    request: Request,
    src: Source,
    destination: Option<&mut [u8]>,
    fetch: impl FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<()> {
    if layout.required == 0 {
        return Ok(());
    }
    let dst = layout.start_of(request, destination)?;
    let Some(region) = layout.clip(request.rect, src.size)? else {
        return Ok(());
    };
    let staging = region.stage(&layout, src, fetch)?;
    // SAFETY: the client contract or the checked PBO range covers every
    // clipped row. No slice is formed over uninitialized client memory.
    unsafe { region.write(&layout, &staging, dst.add(region.start)) }
    Ok(())
}

/// # Safety
/// api is a live core table for this thread's GL context. Without a pixel
/// pack buffer the caller owns a writable span described by the pack state.
/// With one bound the same argument is a byte offset, including zero.
pub unsafe fn read<F>(
    api: &GlApi,
    request: Request,
    _es: bool,
    src: Source,
    mut fetch: F,
) -> Result<()>
where
    F: FnMut(u64, &mut [u8]) -> Result<()>,
{
    unsafe extern "C" fn row<F>(context: Handle, at: u64, data: *mut u8, len: usize) -> u32
    where
        F: FnMut(u64, &mut [u8]) -> Result<()>,
    {
        if context.is_null()
            || !context.cast::<F>().is_aligned()
            || data.is_null()
            || len > isize::MAX as usize
        {
            return OP;
        }
        // SAFETY: the negotiated entry invokes row synchronously with the
        // original exclusive callback and an initialized writable row.
        let f = unsafe { &mut *context.cast::<F>() };
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, len) };
        f(at, bytes).err().unwrap_or(0)
    }
    // The locked context determines which formats its client accepts. The
    // vendor cannot override its profile or the pixel buffer binding.
    let context = ptr::from_mut(&mut fetch).cast();
    let error = unsafe { (api.read_pixels)(request, src, context, row::<F>) };
    if error == 0 { Ok(()) } else { Err(error) }
}

/// # Safety
/// api provides the negotiated GL context table on the calling thread.
pub unsafe fn check_limit(api: &GlApi, request: Request, es: bool, capacity: i32) -> Result<()> {
    let capacity = usize::try_from(capacity).map_err(|_| VALUE)?;
    let pack = unsafe { context(api)? };
    // glReadnPixels checks the entire requested destination before
    // resolving the FBO. The attachment still validates the format.
    let integers = matches!(request.format, 0x8d94 | 0x8228 | 0x8d98 | 0x8d99);
    let layout = if es && (integers || request.ty != 0x1401) {
        Layout::raw(pack, request)?
    } else {
        Layout::new(pack, request, es)?
    };
    if layout.required > capacity {
        return Err(OP);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLANE: Source = Source {
        size: [3, 2],
        stride: 16,
        offset: 5,
        top_down: false,
        bgra: false,
        opaque: false,
    };
    const REQUEST: Request = Request {
        rect: [0, 0, 3, 2],
        format: 0x1908,
        ty: 0x1401,
        data: ptr::null_mut(),
    };
    const GUARD: u8 = 0xd7;

    fn pattern(at: u64, row: &mut [u8]) -> Result<()> {
        let pos = at - PLANE.offset;
        let x = (pos % 16 / 4) as u8;
        let y = (pos / 16) as u8;
        for (i, p) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            p.copy_from_slice(&[x + i as u8, y, 0x80 + y, 0x40]);
        }
        Ok(())
    }

    #[test]
    fn clipping_keeps_the_original_raster_position_and_row_pitch() {
        let pack = Pack {
            row_length: 5,
            alignment: 8,
            skip_pixels: 1,
            skip_rows: 1,
        };
        let src = Source {
            top_down: true,
            bgra: true,
            opaque: true,
            ..PLANE
        };
        let mut dst = [GUARD; 124];
        let request = Request {
            rect: [-1, -1, 5, 4],
            data: dst[2..].as_mut_ptr().cast(),
            ..REQUEST
        };
        let layout = Layout::new(pack, request, true).unwrap();
        assert_eq!(
            (layout.stride, layout.start, layout.required),
            (24, 28, 120)
        );
        // SAFETY: 120 writable bytes bracketed by two external guards.
        unsafe {
            read_locked(pack, request, true, src, None, pattern).unwrap();
        }
        let mut expected = [GUARD; 124];
        for j in 0..2 {
            for x in 0..3 {
                let at = 2 + 28 + (j + 1) * 24 + (x + 1) * 4;
                let y = 1 - j as u8;
                expected[at..at + 4].copy_from_slice(&[0x80 + y, y, x as u8, 255]);
            }
        }
        assert_eq!(dst, expected);
    }

    #[test]
    fn rgb_alignment_and_last_row_are_exact_for_client_and_buffer_bytes() {
        for (alignment, stride) in [(1, 9), (2, 10), (4, 12), (8, 16)] {
            let pack = Pack {
                alignment,
                ..Default::default()
            };
            let mut dst = [GUARD; 32];
            let request = Request {
                format: 0x1907,
                data: std::ptr::without_provenance_mut(3),
                ..REQUEST
            };
            let end = 3 + stride + 9;
            unsafe {
                assert_eq!(
                    read_locked(
                        pack,
                        request,
                        false,
                        PLANE,
                        Some(&mut dst[..end - 1]),
                        pattern
                    ),
                    Err(OP)
                );
                assert_eq!(dst, [GUARD; 32]);
                read_locked(pack, request, false, PLANE, Some(&mut dst[..end]), pattern).unwrap();
            }
            let mut expected = [GUARD; 32];
            expected[3..12].copy_from_slice(&[0, 0, 128, 1, 0, 128, 2, 0, 128]);
            expected[3 + stride..end].copy_from_slice(&[0, 1, 129, 1, 1, 129, 2, 1, 129]);
            assert_eq!(dst, expected);
        }
    }

    #[test]
    fn source_and_output_channel_orders_are_independent() {
        for (format, bgra, expected) in [
            (0x1908, false, &[2, 1, 129, 64][..]),
            (0x80e1, false, &[129, 1, 2, 64]),
            (0x1908, true, &[129, 1, 2, 64]),
            (0x80e1, true, &[2, 1, 129, 64]),
            (0x80e0, false, &[129, 1, 2]),
            (0x8227, false, &[2, 1]),
            (0x1903, true, &[129]),
        ] {
            let mut dst = [GUARD; 16];
            let req = Request {
                rect: [2, 1, 3, 3],
                format,
                ..REQUEST
            };
            let pack = Pack {
                row_length: 1,
                alignment: 1,
                ..Default::default()
            };
            let region = Layout::new(pack, req, false).unwrap();
            let mut full = vec![GUARD; region.required];
            unsafe {
                read_locked(
                    pack,
                    req,
                    false,
                    Source { bgra, ..PLANE },
                    Some(&mut full),
                    pattern,
                )
                .unwrap();
            }
            dst[..expected.len()].copy_from_slice(expected);
            assert_eq!(&full[..expected.len()], &dst[..expected.len()]);
            assert!(full[expected.len()..].iter().all(|&v| v == GUARD));
        }
    }

    #[test]
    fn invalid_inputs_and_a_failed_second_transfer_publish_nothing() {
        let mut dst = [GUARD; 32];
        let extreme = Pack {
            row_length: i32::MAX,
            skip_rows: i32::MAX,
            skip_pixels: i32::MAX,
            alignment: 8,
        };
        for (pack, req, err) in [
            (extreme, REQUEST, OP),
            (
                Pack::default(),
                Request {
                    rect: [0, 0, 0, -1],
                    ..REQUEST
                },
                VALUE,
            ),
            (
                Pack {
                    alignment: 3,
                    ..Default::default()
                },
                REQUEST,
                VALUE,
            ),
            (
                Pack::default(),
                Request {
                    format: 0xdead,
                    ..REQUEST
                },
                ENUM,
            ),
            (
                Pack::default(),
                Request {
                    ty: 0x1406,
                    ..REQUEST
                },
                OP,
            ),
            (
                Pack::default(),
                Request {
                    data: ptr::without_provenance_mut(usize::MAX - 1),
                    ..REQUEST
                },
                OP,
            ),
        ] {
            let result = unsafe {
                read_locked(
                    pack,
                    req,
                    true,
                    PLANE,
                    Some(&mut dst),
                    |_, _| unreachable!(),
                )
            };
            assert_eq!(result, Err(err));
        }
        let result = unsafe {
            read_locked(
                Pack::default(),
                REQUEST,
                true,
                PLANE,
                Some(&mut dst),
                |at, row| {
                    if at != 5 {
                        return Err(OP);
                    }
                    row.fill(0x44);
                    Ok(())
                },
            )
        };
        assert_eq!(result, Err(OP));
        for rect in [
            [i32::MIN, 0, 1, 1],
            [i32::MAX, 0, 1, 1],
            [0, 0, 0, 5],
            [0, 0, 5, 0],
        ] {
            let req = Request { rect, ..REQUEST };
            unsafe {
                read_locked(
                    Pack::default(),
                    req,
                    true,
                    PLANE,
                    Some(&mut dst),
                    |_, _| unreachable!(),
                )
                .unwrap();
            }
        }
        assert_eq!(dst, [GUARD; 32]);
    }
}

#[cfg(test)]
mod raw;
