//! GetTexImage of a desktop RGTC level. Keep signed values intact until
//! the final scalar conversion, using at most four rows of staging memory.
use super::*;
use crate::gl::vertex;
use g31_abi::pixel::normalized_rows;

fn half(unit: f32) -> u16 {
    // Only [-1,1] is reachable. Round to the nearest even binary16.
    let bits = unit.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let e = (bits >> 23 & 255) as i32 - 127;
    if e < -25 {
        return sign;
    }
    let mantissa = bits & 0x7fffff;
    let (v, shift) = if e >= -14 {
        (mantissa | (((e + 15) as u32) << 23), 13)
    } else {
        (mantissa | 0x800000, (-e - 1) as u32)
    };
    let retained = v >> shift;
    let mid = 1 << (shift - 1);
    sign | ((v + mid - 1 + (retained & 1)) >> shift) as u16
}

fn scalar(ty: u32, value: i32, max: i32) -> [u8; 4] {
    let unit = || value as f32 / max as f32;
    match ty {
        0x1406 => unit().to_ne_bytes(),
        0x140b => {
            let [x, y] = half(unit()).to_ne_bytes();
            [x, y, 0, 0]
        }
        _ => {
            let signed = ty & 1 == 0;
            let width = match ty {
                0x1400 | 0x1401 => 8,
                0x1402 | 0x1403 => 16,
                _ => 32,
            };
            let peak = (1i64 << (width - u32::from(signed))) - 1;
            let value = i64::from(if signed { value } else { value.max(0) });
            let max = i64::from(max);
            let rounded = (value.abs() * peak + max / 2) / max;
            ((value.signum() * rounded) as u32).to_le_bytes()
        }
    }
}

pub(super) unsafe fn read(c: &Binding, request: Request, image: &Level) -> Result<()> {
    let spec = image.block().ok_or(INVALID_OPERATION)?;
    let Source::Blocks(source) = &image.source else {
        return Err(INVALID_OPERATION);
    };
    let [width, height] = image.size;
    let channels = spec.channels() as usize;
    if channels > 2 || source.bytes.len() != spec.bytes(image.size)? {
        return Err(INVALID_OPERATION);
    }
    let layout = normalized_rows(c.pack, request)?;
    if layout.required == 0 {
        return Ok(());
    }
    let row = width as usize * channels * 2;
    let band = width.div_ceil(4) as usize * spec.format.block_bytes() as usize;
    let max = if spec.signed() { 32767 } else { 65535 };
    vertex::with_pack(c, |buffer| {
        let base = request.data.addr();
        let end = base.checked_add(layout.required).ok_or(INVALID_OPERATION)?;
        let dst = if let Some(buffer) = buffer {
            if !base.is_multiple_of(layout.scalar) {
                return Err(INVALID_OPERATION);
            }
            buffer
                .get_mut(base..end)
                .ok_or(INVALID_OPERATION)?
                .as_mut_ptr()
        } else {
            if base < 65536 {
                return Err(INVALID_OPERATION);
            }
            request.data.cast()
        };
        let mut scratch = Pixels::allocate(&source.budget, row * height.min(4) as usize)?;
        let pixel = layout.scalar * layout.channels.len();
        for (block, src) in source.bytes.chunks_exact(band).enumerate() {
            let first = 4 * block;
            let rows = 4.min(height as usize - first);
            let plane = &mut scratch.bytes[..row * rows];
            g31_blocks::decode(spec.format, false, [width, rows as u32], src, plane)
                .map_err(|_| INVALID_OPERATION)?;
            for (y, decoded) in plane.chunks_exact(row).enumerate() {
                let begin = layout.start + (first + y) * layout.stride;
                for (x, texel) in decoded.chunks_exact(2 * channels).enumerate() {
                    let mut rgba = [0, 0, 0, max];
                    for (v, t) in rgba.iter_mut().zip(texel.as_chunks::<2>().0) {
                        *v = if spec.signed() {
                            i32::from(i16::from_le_bytes(*t))
                        } else {
                            i32::from(u16::from_le_bytes(*t))
                        };
                    }
                    for (j, &channel) in layout.channels.iter().enumerate() {
                        let data = scalar(request.ty, rgba[channel], max);
                        let at = begin + x * pixel + j * layout.scalar;
                        // SAFETY: the checked final active row fits the PBO,
                        // or GL's client contract covers the same range.
                        // Use a byte copy to support unaligned client arrays.
                        unsafe {
                            std::ptr::copy_nonoverlapping(data.as_ptr(), dst.add(at), layout.scalar)
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn signed_values_reach_integer_and_float_packing_without_eight_bit_clipping() {
    for s in [-32767, -16384, -1, 0, 1, 16384, 32767] {
        assert_eq!(
            i16::from_le_bytes(scalar(0x1402, s, 32767)[..2].try_into().unwrap()),
            s as i16
        );
        assert_eq!(
            f32::from_ne_bytes(scalar(0x1406, s, 32767)),
            s as f32 / 32767.
        );
    }
    for (v, bits) in [
        (0., 0),
        (1., 0x3c00),
        (-1., 0xbc00),
        (0.5, 0x3800),
        (2f32.powi(-15), 512),
        (2f32.powi(-24), 1),
        (2f32.powi(-25), 0),
    ] {
        assert_eq!(half(v), bits);
    }
}
