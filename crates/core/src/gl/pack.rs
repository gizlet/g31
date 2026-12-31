//! Pixel pack state is specific to the current GL context.
use super::objects::{Binding, Client, INVALID_OPERATION, INVALID_VALUE, Result};
use super::texture::{Floats, Integers};
pub(super) use g31_abi::pixel::Pack;
use g31_abi::pixel::{Request, Source};

const INVALID_ENUM: u32 = 0x500;

pub(super) fn set(c: &mut Binding, name: u32, value: i32) -> Result<()> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    match name {
        0x0d02 if value >= 0 => c.pack.row_length = value,
        0x0d03 if value >= 0 => c.pack.skip_rows = value,
        0x0d04 if value >= 0 => c.pack.skip_pixels = value,
        0x0d05 if matches!(value, 1 | 2 | 4 | 8) => c.pack.alignment = value,
        0x0d02..=0x0d05 => return Err(INVALID_VALUE),
        _ => return Err(INVALID_ENUM),
    }
    Ok(())
}
pub(super) fn get(c: &Binding, name: u32) -> Result<i32> {
    if matches!(name, 0x8b9a | 0x8b9b) {
        c.frames.require_read()?;
        if let Some((format, ty)) = c.frames.read_layout() {
            return Ok(if name == 0x8b9a { ty } else { format } as i32);
        }
    }
    match name {
        0x0d02 => Ok(c.pack.row_length),
        0x0d03 => Ok(c.pack.skip_rows),
        0x0d04 => Ok(c.pack.skip_pixels),
        0x0d05 => Ok(c.pack.alignment),
        0x8b9a => Ok(0x1401),
        0x8b9b => Ok(0x1908),
        _ => Err(INVALID_ENUM),
    }
}

/// GL_RGBA and GL_UNSIGNED_INT_2_10_10_10_REV.
pub(super) const TEN_BITS: (u32, u32) = (0x1908, 0x8368);

/// Whether a program gets the texels of an image as they are, or all bits of
/// their numbers. Otherwise they become colors of eight bits.
pub(super) fn wants_raw(c: &Binding, internal: u32, request: Request) -> bool {
    let Request { format, ty, .. } = request;
    Integers::of(internal).is_some()
        || internal == super::texture::RGB10_A2 && (format, ty) == TEN_BITS
        || Floats::of(internal).is_some_and(|floats| floats.read_as(c.client, format, ty))
}

/// Read texels that are no colors of eight bits: integers, floats, or words that
/// the program asks for as they are.
///
/// # Safety
/// The same as for `read`.
pub(super) unsafe fn read_raw(
    c: &Binding,
    request: Request,
    src: Source,
    internal: u32,
    fetch: impl FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<()> {
    let Request { format, ty, .. } = request;
    let integers = Integers::of(internal);
    if c.legacy.in_begin() || integers.is_some_and(|i| !i.read_as(format, ty)) {
        return Err(INVALID_OPERATION);
    }
    let floats = Floats::of(internal);
    let texel = match (integers, floats) {
        (Some(integers), _) => integers.texture.block_bytes() as usize,
        (_, Some(floats)) => floats.bytes(),
        _ => 4,
    };
    let convert = |row: &[u8], out: &mut [u8]| match (integers, floats) {
        (Some(integers), _) => integers.unpack(row, format, ty, out),
        (_, Some(floats)) => floats.unpack(row, format, ty, out),
        _ => out.copy_from_slice(row),
    };
    super::vertex::with_pack(c, |dst| unsafe {
        g31_abi::pixel::read_raw_locked(c.pack, request, src, texel, dst, fetch, convert)
    })
}

/// Direct zero-staging fast path for default-pack client-memory `RGBA8`
/// readbacks from an already-materialized contiguous byte buffer (e.g. CPU
/// AFBC decode or `linearize_rect`). Falls back (`Ok(false)`) whenever PBOs,
/// custom pack skips/strides, clipping, BGRA swizzle, opaque alpha fill, or
/// format conversion apply so `g31_abi::pixel::read_locked` owns all edge cases.
///
/// # Safety
/// Same client destination span contract as `read`.
pub(super) unsafe fn read_contiguous_rgba8(
    c: &Binding,
    request: Request,
    src: Source,
    bytes: &[u8],
) -> Result<bool> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    if super::vertex::has_pack_buffer(c)
        || request.format != 0x1908
        || request.ty != 0x1401
        || c.pack.row_length != 0
        || c.pack.skip_rows != 0
        || c.pack.skip_pixels != 0
        || src.top_down
        || src.bgra
        || src.opaque
        || src.offset != 0
    {
        return Ok(false);
    }
    let [x, y, w, h] = request.rect;
    if x != 0 || y != 0 || w <= 0 || h <= 0 {
        return Ok(false);
    }
    let (w, h) = (w as usize, h as usize);
    if w != src.size[0] as usize || h != src.size[1] as usize {
        return Ok(false);
    }
    let Some(row_bytes) = w.checked_mul(4) else {
        return Ok(false);
    };
    let align = c.pack.alignment as usize;
    if align == 0 || !row_bytes.is_multiple_of(align) {
        return Ok(false);
    }
    let src_stride = src.stride as usize;
    if src_stride < row_bytes {
        return Ok(false);
    }
    let Some(dst_bytes) = row_bytes.checked_mul(h) else {
        return Ok(false);
    };
    let Some(src_end) = (h - 1)
        .checked_mul(src_stride)
        .and_then(|o| o.checked_add(row_bytes))
    else {
        return Ok(false);
    };
    if bytes.len() < src_end {
        return Ok(false);
    }
    let base = request.data.addr();
    if base < 65536 || base.checked_add(dst_bytes).is_none() {
        return Err(INVALID_OPERATION);
    }
    let dst = request.data.cast::<u8>();
    if src_stride == row_bytes {
        // SAFETY: validated non-null client span of at least `dst_bytes` writable bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, dst_bytes) };
    } else {
        for j in 0..h {
            // SAFETY: each row lies within `bytes[..src_end]` and `dst[..dst_bytes]`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr().add(j * src_stride),
                    dst.add(j * row_bytes),
                    row_bytes,
                );
            }
        }
    }
    Ok(true)
}

/// # Safety
/// When no pack buffer is bound, request.data must be writable through
/// the end of the requested last row, including all configured skips.
pub(super) unsafe fn read(
    c: &Binding,
    request: Request,
    src: Source,
    fetch: impl FnMut(u64, &mut [u8]) -> Result<()>,
) -> Result<()> {
    if c.legacy.in_begin() {
        return Err(INVALID_OPERATION);
    }
    super::vertex::with_pack(c, |dst| unsafe {
        g31_abi::pixel::read_locked(c.pack, request, c.client == Client::Es, src, dst, fetch)
    })
}

/// # Safety
/// The vendor pins the source plane and callback through return. The
/// callback may read the source BO but must not re-enter the GL context.
pub(super) unsafe extern "C" fn read_pixels(
    request: Request,
    src: Source,
    opaque: g31_abi::Handle,
    fetch: g31_abi::pixel::Fetch,
) -> u32 {
    super::dispatch::current(|c| {
        if !c.frames.read_color() {
            return Ok(Some(INVALID_OPERATION));
        }
        // SAFETY: each callback gets one exclusive initialized staging
        // slice. The whole transfer completes before the context unlocks.
        let result = unsafe {
            read(c, request, src, |offset, row| {
                let err = fetch(opaque, offset, row.as_mut_ptr(), row.len());
                if err == 0 { Ok(()) } else { Err(err) }
            })
        };
        Ok(Some(result.err().unwrap_or(0)))
    })
    .unwrap_or(INVALID_OPERATION)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gl::{
        dispatch::{current, table},
        vertex,
    };
    use g31_abi::{Handle, pixel};
    use std::{ffi::c_void, ptr};

    const PACK: u32 = 0x88eb;
    const UNPACK: u32 = 0x88ec;
    const SOURCE: Source = Source {
        size: [2, 2],
        stride: 8,
        offset: 4,
        top_down: true,
        bgra: true,
        opaque: true,
    };
    const REQUEST: Request = Request {
        rect: [0, 0, 2, 2],
        format: 0x1908,
        ty: 0x1401,
        data: ptr::null_mut(),
    };

    macro_rules! gl {
        ($api:ident,$name:literal,$sig:ty) => {{
            let p = ($api.get_proc)($name.as_ptr());
            assert!(!p.is_null());
            std::mem::transmute::<*const c_void, $sig>(p)
        }};
    }

    fn rows(at: u64, dst: &mut [u8]) -> Result<()> {
        let y = match at {
            4 => 2,
            12 => 1,
            _ => panic!("unexpected row {at}"),
        };
        dst.copy_from_slice(&[3, y, 1, 0, 6, y, 4, 0]);
        Ok(())
    }

    #[test]
    fn pack_defaults_rejections_and_unshared_context_state() {
        // SAFETY: public CPU context entry points and one writable GLint.
        unsafe {
            let gl = &*table();
            let a = (gl.create)(0x30a0, ptr::null_mut());
            let b = (gl.create)(0x30a0, a);
            assert!((gl.bind)(a));
            let set = gl!(gl, c"glPixelStorei", extern "C" fn(u32, i32));
            let integer = gl!(gl, c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
            let err = gl!(gl, c"glGetError", extern "C" fn() -> u32);
            let value = |p| {
                let mut v = [-1, -1];
                integer(p, v.as_mut_ptr());
                assert_eq!(v[1], -1);
                v[0]
            };
            for (p, initial, new) in [
                (0x0d02, 0, 7),
                (0x0d03, 0, 1),
                (0x0d04, 0, 2),
                (0x0d05, 4, 8),
            ] {
                assert_eq!(value(p), initial);
                set(p, new);
                set(p, if p == 0x0d05 { 3 } else { -1 });
                assert_eq!(err(), INVALID_VALUE);
                assert_eq!(value(p), new);
                assert!((gl.bind)(b));
                assert_eq!(value(p), initial);
                assert!((gl.bind)(a));
                assert_eq!(value(p), new);
            }
            assert_eq!(value(0x0cf5), 4);
            assert_eq!(value(0x8b9a), 0x1401);
            assert_eq!(value(0x8b9b), 0x1908);
            assert_eq!(err(), 0);
            assert!((gl.unbind)(a));
            (gl.destroy)(a);
            (gl.destroy)(b);
        }
    }

    #[test]
    fn failed_vendor_row_is_atomic_and_the_bound_profile_selects_output_channels() {
        // SAFETY: the output spans cover the two 8-byte rows. The synchronous
        // ABI thunk only reads these bytes and never re-enters GL.
        unsafe {
            let api = &*table();
            for profile in [0x30a0, 0x30a2] {
                let ctx = (api.create)(profile, ptr::null_mut());
                assert!((api.bind)(ctx));
                let mut dst = [0xacu8; 16];
                let es = profile == 0x30a0;
                let req = Request {
                    data: dst.as_mut_ptr().cast(),
                    ..REQUEST
                };
                let mut transfers = 0;
                let failed = pixel::read(api, req, es, SOURCE, |offset, out| {
                    transfers += 1;
                    if transfers == 2 {
                        Err(0x507)
                    } else {
                        rows(offset, out)
                    }
                });
                assert_eq!((failed, transfers, dst), (Err(0x507), 2, [0xac; 16]));
                let bgra = Request {
                    format: 0x80e1,
                    ..req
                };
                pixel::read(api, bgra, es, SOURCE, rows).unwrap();
                let turned = [3, 1, 1, 255, 6, 1, 4, 255, 3, 2, 1, 255, 6, 2, 4, 255];
                assert_eq!(dst, turned);
                // Only desktop profiles have the order without alpha.
                let bgr = Request {
                    format: 0x80e0,
                    ..req
                };
                let result = pixel::read(api, bgr, es, SOURCE, rows);
                assert_eq!(result.err(), es.then_some(INVALID_ENUM));
                assert_eq!(dst == turned, es);
                assert!((api.unbind)(ctx));
                (api.destroy)(ctx);
            }
        }
    }

    #[test]
    fn vendor_and_core_paths_share_pack_buffer_bounds_and_unmodified_gaps() {
        // SAFETY: the real dispatch table owns the context and PBO. Only
        // the input row bytes are supplied by this layout fixture.
        unsafe {
            let gl = &*table();
            let c = (gl.create)(0x30a0, ptr::null_mut());
            assert!((gl.bind)(c));
            let pixel_store = gl!(gl, c"glPixelStorei", extern "C" fn(u32, i32));
            let generate = gl!(gl, c"glGenBuffers", unsafe extern "C" fn(i32, *mut u32));
            let bind = gl!(gl, c"glBindBuffer", extern "C" fn(u32, u32));
            let data = gl!(
                gl,
                c"glBufferData",
                unsafe extern "C" fn(u32, isize, *const c_void, u32)
            );
            let delete = gl!(
                gl,
                c"glDeleteBuffers",
                unsafe extern "C" fn(i32, *const u32)
            );
            let map = gl!(
                gl,
                c"glMapBufferRange",
                extern "C" fn(u32, isize, isize, u32) -> Handle
            );
            let unmap = gl!(gl, c"glUnmapBuffer", extern "C" fn(u32) -> u8);
            let error = gl!(gl, c"glGetError", extern "C" fn() -> u32);
            pixel_store(0x0d02, 3);
            pixel_store(0x0d05, 8);
            let mut name = 0;
            generate(1, &mut name);
            bind(PACK, name);
            bind(UNPACK, name);
            let original = [0xbau8; 28];
            let mut expected = original;
            expected[4..12].copy_from_slice(&[1, 1, 3, 255, 4, 1, 6, 255]);
            expected[20..28].copy_from_slice(&[1, 2, 3, 255, 4, 2, 6, 255]);
            let q = Request {
                data: ptr::without_provenance_mut(4),
                ..REQUEST
            };
            assert_eq!(pixel::check_limit(gl, q, true, 23), Err(INVALID_OPERATION));
            assert_eq!(pixel::check_limit(gl, q, true, -1), Err(INVALID_VALUE));
            assert_eq!(pixel::check_limit(gl, q, true, 24), Ok(()));
            for vendor in [true, false] {
                data(PACK, 28, original.as_ptr().cast(), 0x88e8);
                if vendor {
                    pixel::read(gl, q, true, SOURCE, rows).unwrap();
                } else {
                    current(|c| read(c, q, SOURCE, rows));
                }
                assert_eq!(error(), 0);
                let bad = Request {
                    data: ptr::without_provenance_mut(5),
                    ..q
                };
                assert_eq!(
                    pixel::read(gl, bad, true, SOURCE, |_, _| unreachable!()),
                    Err(INVALID_OPERATION)
                );
                current(|c| read(c, bad, SOURCE, |_, _| unreachable!()));
                assert_eq!(error(), INVALID_OPERATION);
                let mapped = map(PACK, 0, 28, 1).cast::<u8>();
                assert!(!mapped.is_null());
                assert_eq!(
                    pixel::read(gl, q, true, SOURCE, |_, _| unreachable!()),
                    Err(INVALID_OPERATION)
                );
                current(|c| {
                    assert_eq!(
                        read(c, q, SOURCE, |_, _| unreachable!()),
                        Err(INVALID_OPERATION)
                    );
                    assert_eq!(
                        vertex::unpack::<()>(c, 0, 8, |_| unreachable!()),
                        Err(INVALID_OPERATION)
                    );
                    Ok(())
                });
                assert_eq!(std::slice::from_raw_parts(mapped, 28), &expected);
                assert_eq!(unmap(UNPACK), 1);
                current(|c| {
                    assert_eq!(
                        vertex::unpack::<()>(c, usize::MAX - 3, 8, |_| unreachable!()),
                        Err(INVALID_OPERATION)
                    );
                    assert_eq!(
                        vertex::unpack::<()>(c, 21, 8, |_| unreachable!()),
                        Err(INVALID_OPERATION)
                    );
                    vertex::unpack(c, 4, 24, |src| {
                        assert_eq!(
                            std::slice::from_raw_parts(src.cast::<u8>(), 24),
                            &expected[4..]
                        );
                        Ok(())
                    })
                });
            }
            // Zero as a PBO offset must reach the first byte of the store.
            pixel::read(gl, REQUEST, true, SOURCE, rows).unwrap();
            current(|c| {
                vertex::unpack(c, 0, 8, |p| {
                    assert_eq!(
                        std::slice::from_raw_parts(p.cast::<u8>(), 8),
                        &expected[4..12]
                    );
                    Ok(())
                })
            });
            delete(1, &name);
            current(|c| {
                assert_eq!(vertex::integer(c, 0x88ed), Ok(0));
                assert_eq!(vertex::integer(c, 0x88ef), Ok(0));
                let user = original.as_ptr().cast::<c_void>();
                vertex::unpack(c, user.expose_provenance(), 28, |p| {
                    assert_eq!(p, user);
                    Ok(())
                })
            });
            assert_eq!(error(), 0);
            assert!((gl.unbind)(c));
            (gl.destroy)(c);
        }
    }

    #[test]
    fn read_contiguous_rgba8_copies_tight_and_padded_and_declines_non_default() {
        unsafe {
            let gl = &*table();
            let ctx = (gl.create)(0x30a0, ptr::null_mut());
            assert!((gl.bind)(ctx));
            let tight = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
            let mut out = [0u8; 16];
            let req = Request {
                rect: [0, 0, 2, 2],
                format: 0x1908,
                ty: 0x1401,
                data: out.as_mut_ptr().cast(),
            };
            let src_tight = Source {
                size: [2, 2],
                stride: 8,
                offset: 0,
                top_down: false,
                bgra: false,
                opaque: false,
            };
            assert!(current(|c| read_contiguous_rgba8(
                c, req, src_tight, &tight
            )));
            assert_eq!(out, tight);

            let mut padded = [0xeeu8; 32];
            padded[0..8].copy_from_slice(&tight[0..8]);
            padded[16..24].copy_from_slice(&tight[8..16]);
            out.fill(0);
            let src_padded = Source {
                stride: 16,
                ..src_tight
            };
            assert!(current(|c| read_contiguous_rgba8(
                c, req, src_padded, &padded
            )));
            assert_eq!(out, tight);

            let src_bgra = Source {
                bgra: true,
                ..src_tight
            };
            assert!(!current(|c| read_contiguous_rgba8(
                c, req, src_bgra, &tight
            )));
            let req_partial = Request {
                rect: [0, 0, 1, 2],
                ..req
            };
            assert!(!current(|c| read_contiguous_rgba8(
                c,
                req_partial,
                src_tight,
                &tight
            )));

            assert!((gl.unbind)(ctx));
            (gl.destroy)(ctx);
        }
    }
}
