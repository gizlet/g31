//! Compressed copies of textures. The GPU reads large pictures from them with a part of the
//! memory traffic, which matters most where it shows them smaller than they are.
use super::*;
use crate::{ColorAttachment, ColorLoad, Fence, TextureCharge};
use std::sync::Arc;

/// The pixels in both directions that a header stands for.
const BLOCK: u32 = 16;
/// Headers lie in tiles of eight by eight, in the order of a Z.
const TILE: u32 = 8;
const HEADER_BYTES: usize = 16;

impl Device {
    /// Whether the texels can have a compressed copy: one image with a single level and four
    /// channels of eight bits.
    pub fn can_compress(&self, image: &SampledImage) -> bool {
        let info = &image.info;
        let plain = match info.source {
            TextureSource::UTiled(_, packing) => packing == Packing::RGBA8,
            TextureSource::Plane(plane) => plane.layout == crate::StorageLayout::Linear,
            TextureSource::Mips(..) => true,
            _ => false,
        };
        plain
            && info.levels == 1
            && image.second.is_none()
            && self.info().has_afbc()
            && matches!(info.format(), Ok(Format::Rgba8 | Format::Bgra8))
            && afbc_texture_bytes(info.size, 1).is_ok()
    }

    /// Have the GPU write the texels of `image` into a compressed one, which has the same ones
    /// for shaders. It is ready when the fence says so. The jobs that have written the texels
    /// are with the kernel already.
    pub fn compress(
        &self,
        image: &SampledImage,
        charge: &Arc<TextureCharge>,
    ) -> io::Result<(SampledImage, Fence)> {
        image.validate(self)?;
        if !self.can_compress(image) {
            return Err(crate::unsupported("no texture that can be compressed"));
        }
        let size = image.info.size;
        let bytes = afbc_texture_bytes(size, 1)?;
        let mut buffer = self.allocate(bytes, MemoryKind::Data)?;
        buffer.set_storage_layout(crate::StorageLayout::AfbcColor);
        buffer.charge_texture(charge, None)?;
        let info = TextureInfo {
            mapping: buffer.mapping(),
            size,
            levels: 1,
            clamped: false,
            srgb: image.info.srgb,
            sampler: Sampler::NEAREST,
            params: SamplerParams::default(),
            source: TextureSource::Afbc(None),
        };
        buffer.write(
            0,
            &info.descriptor_with_features(self.info().texture_features)?,
        )?;
        // The bytes as they are, and not the colors that they encode.
        let source = image.source.as_ref().unwrap_or(&image.buffer).clone();
        let raw = TextureInfo {
            srgb: false,
            ..image.info.rebound(
                image.info.mapping,
                Sampler::NEAREST,
                SamplerParams::default(),
            )
        };
        let device = self.linear_device();
        // Another context may still have the image to itself, although nobody writes to it any
        // more. The kernel runs this pass behind the jobs that have done so.
        let raw = device.view_of(raw, source, image.info.shared())?;
        let stride = (size[0] * 4).next_multiple_of(64);
        let corners = [[0., 0.], [2., 0.], [0., 2.]];
        let op = crate::RenderOp::Draw(RasterDraw {
            extra: None,
            occlusion: None,
            draw: BatchDraw {
                program: super::super::pass::copy_uv_shader()?,
                uniforms: &[],
                triangle: Triangle {
                    size,
                    stride,
                    clear: ClearColor::default(),
                    points: corners.map(|corner: [f32; 2]| corner.map(|v| 2. * v - 1.)),
                    color: [0; 4],
                },
            },
            state: RasterState {
                uv: Some(corners),
                ..Default::default()
            },
            texture: Some(&raw),
        });
        let target = ColorAttachment {
            buffer: &buffer,
            size,
            stride,
            bgra: false,
        };
        let offset = sampled::AFBC_PIXELS as u32;
        let load = ColorLoad::Clear(ClearColor::default());
        let fence = device.render_pass_at(target, offset, load, &[op], None, &[])?;
        let copy = SampledImage::new(ImageView {
            buffer,
            info,
            second: None,
            source: None,
            attachment_load: false,
        });
        Ok((copy, fence))
    }
}

impl SampledImage {
    /// How much of the texels is left in an image that `Device::compress` has made, from 0 to 1.
    /// A part of a large image stands for all of it.
    pub fn compressed_share(&self) -> io::Result<f32> {
        const MOST: u32 = 16;
        let layout = g31_bifrost::afbc_tiled_layout(self.info.size, 4).map_err(io::Error::other)?;
        let blocks = self.info.size.map(|n| n.div_ceil(BLOCK));
        let columns = layout.row_stride / TILE;
        let tiles = columns * blocks[1].div_ceil(TILE);
        let step = tiles.div_ceil(MOST);
        let (mut left, mut count) = (0, 0);
        for tile in (0..tiles).step_by(step as usize) {
            let mut headers = [0; (TILE * TILE) as usize * HEADER_BYTES];
            let at = sampled::AFBC_PIXELS as u64 + u64::from(tile) * headers.len() as u64;
            self.buffer.read(at, &mut headers)?;
            for (i, header) in headers.as_chunks::<HEADER_BYTES>().0.iter().enumerate() {
                let [x, y] = place(i as u32);
                if tile % columns * TILE + x < blocks[0] && tile / columns * TILE + y < blocks[1] {
                    left += block_bytes(header);
                    count += 1;
                }
            }
        }
        Ok(left as f32 / (count * BLOCK * BLOCK * 4) as f32)
    }
}

/// Where the block of a header is in its tile.
fn place(header: u32) -> [u32; 2] {
    let every_second = |bits: u32| bits & 1 | bits >> 1 & 2 | bits >> 2 & 4;
    [every_second(header), every_second(header >> 1)]
}

/// The memory behind a header. Blocks of one color have none.
fn block_bytes(header: &[u8; HEADER_BYTES]) -> u32 {
    let bits = u128::from_le_bytes(*header);
    if bits & !(0xffff_ffff << 64) == 0 {
        return 0;
    }
    let parts = (0..16).map(|i| (bits >> (32 + 6 * i)) as u32 & 63);
    // A part that has all of its bytes says so with a one.
    parts.map(|bytes| if bytes == 1 { 64 } else { bytes }).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_tell_what_is_left() {
        let header = |body: u32, parts: [u32; 16]| {
            let parts = parts.into_iter().enumerate();
            let bits = parts.fold(u128::from(body), |bits, (i, bytes)| {
                bits | u128::from(bytes) << (32 + 6 * i)
            });
            bits.to_le_bytes()
        };
        assert_eq!(block_bytes(&header(4096, [1; 16])), 1024);
        let mut parts = [0; 16];
        (parts[0], parts[3], parts[15]) = (22, 1, 63);
        assert_eq!(block_bytes(&header(4096, parts)), 22 + 64 + 63);
        let mut plain = [0; 16];
        plain[8..12].copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(block_bytes(&plain), 0);
    }

    #[test]
    fn headers_follow_a_z() {
        let places: Vec<_> = (0..6).map(place).collect();
        assert_eq!(places, [[0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [3, 0]]);
        assert_eq!(place(63), [7, 7]);
        assert_eq!(place(0b10_0110), [2, 5]);
    }
}
