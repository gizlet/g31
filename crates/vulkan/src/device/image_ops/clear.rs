//! Clears of images outside of passes. The GPU does it with a pass that has no
//! draws if it can. That does not wait for the commands before, and such an
//! image can be compressed. Other images get their texels like a buffer.
use super::*;
use crate::device::graphics::vk_fast::{ClearTo, RecordedClear};

/// Eight bits for each channel, in the order of their names.
fn unorm8(format: vk::Format, v: [f32; 4]) -> [u8; 4] {
    let mut c = v.map(|x| x.clamp(0., 1.));
    if matches!(
        format,
        vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
    ) {
        for c in &mut c[..3] {
            *c = if *c <= 0.0031308 {
                12.92 * *c
            } else {
                1.055 * c.powf(1. / 2.4) - 0.055
            };
        }
    }
    c.map(|x| (x * 255.).round_ties_even() as u8)
}

fn half(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let magnitude = f32::from_bits(bits & 0x7fff_ffff);
    let value = if v.is_nan() {
        0x7e00
    } else if magnitude >= 65520.0 {
        0x7c00
    } else if magnitude < 6.103_515_6e-5 {
        // Below the smallest normal number.
        (magnitude * 16_777_216.0).round_ties_even() as u16
    } else {
        // The exponent has another bias. Rounding may carry into it.
        let bits = magnitude.to_bits() - (112 << 23);
        let rest = bits & 0x1fff;
        let up = rest > 0x1000 || rest == 0x1000 && bits >> 13 & 1 != 0;
        (bits >> 13) as u16 + u16::from(up)
    };
    (sign | value).to_le_bytes()
}

/// Texels that fill eight bytes, and the bytes of one.
fn texels(format: vk::Format, v: vk::ClearColorValue) -> Result<([u8; 8], u64)> {
    use vk::Format as F;
    // SAFETY: all variants consist of four words. The kind of numbers in the
    // format says which one the application has filled in.
    let (floats, ints, uints) = unsafe { (v.float32, v.int32, v.uint32) };
    let scaled = |i: usize, most: f32| (floats[i].clamp(0., 1.) * most).round_ties_even() as u16;
    let mut out = [0; 8];
    let bytes = match format {
        F::R8_UNORM => {
            out[0] = unorm8(format, floats)[0];
            1
        }
        F::R8G8_UNORM => {
            out[..2].copy_from_slice(&unorm8(format, floats)[..2]);
            2
        }
        F::R5G6B5_UNORM_PACK16 => {
            let packed = scaled(0, 31.) << 11 | scaled(1, 63.) << 5 | scaled(2, 31.);
            out[..2].copy_from_slice(&packed.to_le_bytes());
            2
        }
        F::R4G4B4A4_UNORM_PACK16 => {
            let packed = (0..4).fold(0, |all, i| all << 4 | scaled(i, 15.));
            out[..2].copy_from_slice(&packed.to_le_bytes());
            2
        }
        F::R8G8B8A8_UINT => {
            out[..4].copy_from_slice(&uints.map(|c| c.min(255) as u8));
            4
        }
        F::R8G8B8A8_SINT => {
            out[..4].copy_from_slice(&ints.map(|c| c.clamp(-128, 127) as u8));
            4
        }
        F::R8G8B8A8_UNORM | F::A8B8G8R8_UNORM_PACK32 | F::R8G8B8A8_SRGB => {
            out[..4].copy_from_slice(&unorm8(format, floats));
            4
        }
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => {
            let [r, g, b, a] = unorm8(format, floats);
            out[..4].copy_from_slice(&[b, g, r, a]);
            4
        }
        F::R16G16_SFLOAT | F::R16G16B16A16_SFLOAT => {
            for (out, v) in out.as_chunks_mut::<2>().0.iter_mut().zip(floats) {
                *out = half(v);
            }
            if format == F::R16G16_SFLOAT { 4 } else { 8 }
        }
        _ => return Err(UNSUPPORTED),
    };
    for i in bytes..8 {
        out[i] = out[i - bytes];
    }
    Ok((out, bytes as u64))
}

/// A format of the same texels that a pass clears to exactly these bytes.
fn drawn_as(image: &Binding) -> Option<vk::Format> {
    use vk::Format as F;
    if !image.vk_fast
        || image.samples != vk::SampleCountFlags::TYPE_1
        || image.volume_depth.is_some()
    {
        return None;
    }
    match image.format {
        F::R8_UNORM
        | F::R8G8_UNORM
        | F::R5G6B5_UNORM_PACK16
        | F::R8G8B8A8_UNORM
        | F::B8G8R8A8_UNORM
        | F::A8B8G8R8_UNORM_PACK32 => Some(image.format),
        // The bytes are encoded already.
        F::R8G8B8A8_SRGB => Some(F::R8G8B8A8_UNORM),
        F::B8G8R8A8_SRGB => Some(F::B8G8R8A8_UNORM),
        _ => None,
    }
}

/// The levels, as a mask, and the layers of a range.
fn parts(image: &Binding, r: vk::ImageSubresourceRange) -> Result<(u32, std::ops::Range<u32>)> {
    let mips = range(image, r)?;
    let end = match r.layer_count {
        vk::REMAINING_ARRAY_LAYERS => image.array_layers,
        count => r.base_array_layer + count,
    };
    Ok((mips, r.base_array_layer..end))
}

pub(super) unsafe extern "system" fn color(
    cmd: vk::CommandBuffer,
    image: vk::Image,
    layout: L,
    value: *const vk::ClearColorValue,
    n: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            if n == 0 || n as usize > queue::MAX_OPS {
                return Err(INVALID);
            }
            let dst = require(cmd.get()?.device, image.get()?, layout, U::TRANSFER_DST)?;
            let ranges = items(ranges, n)?;
            let mut mask = 0;
            for r in ranges {
                mask |= range(dst, *r)?;
            }
            let value = items(value, 1)?[0];
            // VkCmdClearColorImage does not accept a compressed format.
            let (texels, bpp) = texels(dst.format, value)?;
            expect_layout(stream, dst, mask, layout)?;
            for r in ranges {
                let (mips, layers) = parts(dst, *r)?;
                for (mip, layer) in selected(mips).flat_map(|m| layers.clone().map(move |l| (m, l)))
                {
                    if let Some(format) = drawn_as(dst) {
                        let to = ClearTo::Color(format, unorm8(dst.format, value.float32));
                        let clear = RecordedClear::new(dst, dst.level(mip)?, layer, to);
                        stream.vk_clear(clear).map_err(error)?;
                    } else {
                        fill_level(stream, dst, mip, layer, texels, bpp)?;
                    }
                }
            }
            Ok(())
        })
    }
}

fn fill_level(
    stream: &queue::Buffer,
    dst: &Arc<Binding>,
    mip: u32,
    layer: u32,
    texels: [u8; 8],
    bpp: u64,
) -> Result {
    let level = dst.level(mip)?;
    let bytes = bpp * u64::from(level.size[0]);
    let rows = u64::from(level.size[1])
        * u64::from(dst.samples.as_raw())
        * u64::from(dst.volume_depth.unwrap_or(1));
    let offset = dst.backing.offset + level.offset + u64::from(layer) * dst.layer_stride;
    if bytes == level.stride && (bytes * rows).is_multiple_of(4) {
        transfer::fill_span(
            stream,
            &dst.backing,
            offset,
            bytes * rows,
            texels,
            Some(dst),
        )
    } else if bytes.is_multiple_of(4) {
        if rows >= queue::MAX_OPS as u64 {
            return Err(OOM);
        }
        for y in 0..rows {
            transfer::fill_span(
                stream,
                &dst.backing,
                offset + y * level.stride,
                bytes,
                texels,
                (y + 1 == rows).then_some(dst),
            )?;
        }
        Ok(())
    } else {
        // Rows that are no multiple of four bytes are filled with their padding.
        let bytes = level.stride * rows;
        transfer::fill_span(stream, &dst.backing, offset, bytes, texels, Some(dst))
    }
}

pub(super) unsafe extern "system" fn depth_stencil(
    cmd: vk::CommandBuffer,
    image: vk::Image,
    layout: L,
    value: *const vk::ClearDepthStencilValue,
    n: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    unsafe {
        command::record_op(cmd, |stream, _| {
            if n == 0 || n as usize > queue::MAX_OPS {
                return Err(INVALID);
            }
            let dst = require(cmd.get()?.device, image.get()?, layout, U::TRANSFER_DST)?;
            let value = items(value, 1)?[0];
            if !matches!(
                dst.format,
                vk::Format::D16_UNORM | vk::Format::D24_UNORM_S8_UINT
            ) || !(0.0..=1.0).contains(&value.depth)
            {
                return Err(INVALID);
            }
            // The driver has no such images with more samples.
            if !dst.vk_fast || dst.samples != vk::SampleCountFlags::TYPE_1 {
                return Err(UNSUPPORTED);
            }
            let ranges = items(ranges, n)?;
            let mut mask = 0;
            for r in ranges {
                mask |= range(dst, *r)?;
            }
            expect_layout(stream, dst, mask, layout)?;
            for r in ranges {
                let (mips, layers) = parts(dst, *r)?;
                let has = |aspect| r.aspect_mask.contains(aspect);
                let to = ClearTo::Depth {
                    depth: has(vk::ImageAspectFlags::DEPTH).then_some(value.depth),
                    stencil: has(vk::ImageAspectFlags::STENCIL).then_some(value.stencil as u8),
                };
                for (mip, layer) in selected(mips).flat_map(|m| layers.clone().map(move |l| (m, l)))
                {
                    let clear = RecordedClear::new(dst, dst.level(mip)?, layer, to);
                    stream.vk_clear(clear).map_err(error)?;
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::Format as F;

    #[test]
    fn texels_repeat_and_have_the_layout_of_their_format() {
        let value = vk::ClearColorValue {
            float32: [1.0, 0.5, 0.25, 0.0],
        };
        for (format, bytes, texel) in [
            (F::R8_UNORM, 1, &[255][..]),
            (F::R8G8_UNORM, 2, &[255, 128]),
            (F::R5G6B5_UNORM_PACK16, 2, &[8, 0b1111_1100]),
            (F::R4G4B4A4_UNORM_PACK16, 2, &[0x40, 0xf8]),
            (F::R8G8B8A8_UNORM, 4, &[255, 128, 64, 0]),
            (F::B8G8R8A8_UNORM, 4, &[64, 128, 255, 0]),
            (F::R8G8B8A8_SRGB, 4, &[255, 188, 137, 0]),
            (F::R16G16_SFLOAT, 4, &[0, 0x3c, 0, 0x38]),
            (
                F::R16G16B16A16_SFLOAT,
                8,
                &[0, 0x3c, 0, 0x38, 0, 0x34, 0, 0],
            ),
        ] {
            let expected: Vec<u8> = texel.iter().copied().cycle().take(8).collect();
            let (all, size) = texels(format, value).unwrap();
            assert_eq!(
                (&all[..], size),
                (&expected[..], bytes),
                "{}",
                format.as_raw()
            );
        }
        assert!(texels(F::ETC2_R8G8B8_UNORM_BLOCK, value).is_err());
    }

    #[test]
    fn halves_round_to_the_nearest_even_number() {
        for (v, bits) in [
            (0.0, 0),
            (-0.0, 0x8000),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (65504.0, 0x7bff),
            (65519.0, 0x7bff),
            (65520.0, 0x7c00),
            (f32::NEG_INFINITY, 0xfc00),
            // Halfway between two numbers, once below and once above an even one.
            (1.0 + 1.0 / 2048.0, 0x3c00),
            (1.0 + 3.0 / 2048.0, 0x3c02),
            // The largest number below 2 that still rounds up to it.
            (2.0 - 1.0 / 2048.0, 0x4000),
            (6.103_515_6e-5, 0x0400),
            (5.960_464_5e-8, 1),
            (2.980_232_2e-8, 0),
        ] {
            assert_eq!(u16::from_le_bytes(half(v)), bits, "{v}");
        }
    }
}
