//! Host levels keep normalized colors as RGBA8, but a render plane can have
//! a narrower layout or half floats. Uploads and reads convert here.
use super::super::framebuffer::{R8_FOURCC, RG8_FOURCC, RGB565_FOURCC, RGBA4_FOURCC};
use super::*;
use g31_abi::pixel::Source as Layout;
use std::borrow::Cow;

/// The bytes that a plane of format `fourcc` stores for these host texels.
pub(super) fn pack(fourcc: u32, texels: &[u8]) -> Cow<'_, [u8]> {
    fn narrow<const N: usize>(texels: &[u8], texel: impl Fn([u8; 4]) -> [u8; N]) -> Vec<u8> {
        let texels = texels.as_chunks::<4>().0;
        let mut out = Vec::with_capacity(texels.len() * N);
        for &rgba in texels {
            out.extend_from_slice(&texel(rgba));
        }
        out
    }
    // The nearest value that fits in this many bits.
    fn scale(value: u8, bits: u32) -> u16 {
        (u16::from(value) * ((1 << bits) - 1) + 127) / 255
    }
    Cow::Owned(match fourcc {
        R8_FOURCC => narrow(texels, |[r, ..]| [r]),
        RG8_FOURCC => narrow(texels, |[r, g, ..]| [r, g]),
        RGB565_FOURCC => narrow(texels, |[r, g, b, _]| {
            ((scale(r, 5) << 11) | (scale(g, 6) << 5) | scale(b, 5)).to_le_bytes()
        }),
        RGBA4_FOURCC => narrow(texels, |[r, g, b, a]| {
            ((scale(r, 4) << 12) | (scale(g, 4) << 8) | (scale(b, 4) << 4) | scale(a, 4))
                .to_le_bytes()
        }),
        _ => return Cow::Borrowed(texels),
    })
}

/// Bytes per texel of an image stored as `internal`.
pub(super) fn bytes(internal: u32) -> usize {
    match internal {
        R8 => 1,
        RG8 | RGB565 | RGBA4 => 2,
        _ => half_float_bpp(internal).unwrap_or(4),
    }
}

/// Convert stored texels to RGBA8. `internal` names the format of the
/// storage, which is RGBA8 for most host levels.
pub(super) fn unpack(internal: u32, stored: &[u8], rgba: &mut [u8]) {
    fn widen<const N: usize>(stored: &[u8], rgba: &mut [u8], color: impl Fn([u8; N]) -> [u8; 4]) {
        let texels = stored.as_chunks::<N>().0;
        for (&texel, out) in texels.iter().zip(rgba.as_chunks_mut::<4>().0) {
            *out = color(texel);
        }
    }
    match internal {
        R8 => widen(stored, rgba, |[r]| [r, 0, 0, 255]),
        RG8 => widen(stored, rgba, |[r, g]| [r, g, 0, 255]),
        RGB565 => widen(stored, rgba, |bits| {
            let v = u16::from_le_bytes(bits);
            let [r, g, b] = [v >> 11, (v >> 5) & 63, v & 31].map(|c| c as u8);
            [
                (r << 3) | (r >> 2),
                (g << 2) | (g >> 4),
                (b << 3) | (b >> 2),
                255,
            ]
        }),
        RGBA4 => widen(stored, rgba, |bits| {
            let v = u16::from_le_bytes(bits);
            [v >> 12, (v >> 8) & 15, (v >> 4) & 15, v & 15].map(|c| c as u8 * 17)
        }),
        _ if native_bpp(internal).is_some() => copy::convert(stored, internal, rgba, RGBA8),
        _ => rgba.copy_from_slice(stored),
    }
}

/// The shared pack code steps four bytes per texel. Describe an image stored
/// as `internal` that way and convert each row that it asks for.
pub(in crate::gl) fn rgba8_rows(
    internal: u32,
    image: Layout,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<()>,
) -> (Layout, impl FnMut(u64, &mut [u8]) -> Result<()>) {
    let bpp = bytes(internal);
    let direct = bpp == 4 && native_bpp(internal).is_none();
    let view = if direct {
        image
    } else {
        Layout {
            offset: 0,
            stride: image.size[0] * 4,
            ..image
        }
    };
    let mut stored = Vec::new();
    let rows = move |at: u64, rgba: &mut [u8]| {
        if direct {
            return read(at, rgba);
        }
        let pitch = u64::from(view.stride);
        let (x, y) = (at % pitch / 4, at / pitch);
        stored.resize(rgba.len() / 4 * bpp, 0);
        read(
            image.offset + y * u64::from(image.stride) + x * bpp as u64,
            &mut stored,
        )?;
        unpack(internal, &stored, rgba);
        Ok(())
    };
    (view, rows)
}

#[test]
fn stored_texels_convert_back_to_rgba8() {
    let texels = [
        [255, 0, 0, 255],
        [0, 255, 0, 0],
        [0, 0, 255, 136],
        [136, 68, 34, 255],
    ];
    let back = |fourcc| {
        let internal = super::super::framebuffer::gl_for_fourcc(fourcc);
        let stored = pack(fourcc, texels.as_flattened());
        assert_eq!(stored.len(), texels.len() * bytes(internal));
        let mut rgba = [[0; 4]; 4];
        unpack(internal, &stored, rgba.as_flattened_mut());
        rgba
    };
    assert_eq!(back(R8_FOURCC), texels.map(|[r, ..]| [r, 0, 0, 255]));
    assert_eq!(back(RG8_FOURCC), texels.map(|[r, g, ..]| [r, g, 0, 255]));
    assert_eq!(back(RGBA4_FOURCC), texels);
    let [red, green, blue, _] = texels.map(|[r, g, b, _]| [r, g, b, 255]);
    assert_eq!(back(RGB565_FOURCC), [red, green, blue, [140, 69, 33, 255]]);
}

#[test]
fn images_of_every_texel_size_read_back_the_requested_rectangle() {
    const SIZE: [usize; 2] = [20, 3];
    const OFFSET: usize = 128;
    for (internal, top_down) in [
        (R8, false),
        (R8, true),
        (RG8, false),
        (RG16F, true),
        (RGBA16F, false),
        (RGBA8, true),
    ] {
        let green = |y: usize| if internal == R8 { 0 } else { y as u8 * 100 };
        let color = |x: usize, y: usize| [x as u8 * 12, green(y), 0, 255];
        let bpp = bytes(internal);
        // A pitch below four bytes per texel for the narrow formats.
        let pitch = (SIZE[0] * bpp).next_multiple_of(64);
        let mut image = vec![0xee; OFFSET + pitch * SIZE[1]];
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                let texel = &mut image[OFFSET + y * pitch + x * bpp..][..bpp];
                if half_float_bpp(internal).is_some() {
                    for (half, c) in texel.as_chunks_mut::<2>().0.iter_mut().zip(color(x, y)) {
                        *half = f32_to_f16(f32::from(c) / 255.0).to_le_bytes();
                    }
                } else {
                    texel.copy_from_slice(&color(x, y)[..bpp]);
                }
            }
        }
        let layout = Layout {
            size: SIZE.map(|n| n as u32),
            offset: OFFSET as u64,
            stride: pitch as u32,
            top_down,
            bgra: false,
            opaque: false,
        };
        let (layout, rows) = rgba8_rows(internal, layout, |at, row| {
            row.copy_from_slice(&image[at as usize..][..row.len()]);
            Ok(())
        });
        // The last two columns lie outside the image and stay as they are.
        let mut out = [[[7u8; 4]; 4]; 2];
        let request = g31_abi::pixel::Request {
            rect: [18, 1, 4, 2],
            format: RGBA,
            ty: U8,
            data: out.as_mut_ptr().cast(),
        };
        // SAFETY: `out` holds the four by two RGBA8 texels of the request.
        let read = unsafe {
            g31_abi::pixel::read_locked(Default::default(), request, false, layout, None, rows)
        };
        assert_eq!(read, Ok(()), "{internal:#x}");
        for (j, row) in out.into_iter().enumerate() {
            let y = if top_down { 1 - j } else { 1 + j };
            let expected = [color(18, y), color(19, y), [7; 4], [7; 4]];
            assert_eq!(row, expected, "{internal:#x} row {j}");
        }
    }
}

#[test]
fn host_texels_keep_their_color_in_every_plane_layout() {
    let texels = [
        [255, 0, 0, 255],
        [0, 255, 0, 0],
        [0, 0, 255, 128],
        [128, 64, 32, 255],
    ];
    let packed = |fourcc| pack(fourcc, texels.as_flattened()).into_owned();
    let words = |v: [u16; 4]| v.map(u16::to_le_bytes).as_flattened().to_vec();
    assert_eq!(packed(R8_FOURCC), [255, 0, 0, 128]);
    assert_eq!(packed(RG8_FOURCC), [255, 0, 0, 255, 0, 0, 128, 64]);
    assert_eq!(
        packed(RGB565_FOURCC),
        words([0xf800, 0x07e0, 0x001f, 0x8204])
    );
    assert_eq!(
        packed(RGBA4_FOURCC),
        words([0xf00f, 0x0f00, 0x00f8, 0x842f])
    );
    // Wider planes store the host bytes as they are.
    for fourcc in [b"AB24", b"XB24", b"SB24", b"AB30", b"RF16", b"AB4H"] {
        let bytes = pack(u32::from_le_bytes(*fourcc), texels.as_flattened());
        assert!(matches!(bytes, Cow::Borrowed(b) if b == texels.as_flattened()));
    }
}
