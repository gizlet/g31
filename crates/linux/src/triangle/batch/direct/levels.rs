//! The levels of a texture behind the first one, made by the GPU.
//!
//! Each of them is a fragment job whose tiles start with a picture of the level in front of it.
//! That takes neither vertices nor the tiler, and the kernel gets all levels at once.
use super::*;
use crate::submit::{
    chain,
    order::{Use, Uses},
};
use crate::triangle::raster::{known_format, target_fourcc};
use crate::{ColorLoad, Filter, MrtColor, Sampler, SamplerParams, TargetFormat, Wrap};
use g31_bifrost::texture::{HEAD_BYTES, SURFACE_BYTES, Texture2D};
use g31_bifrost::{PRE_FRAME_BYTES, Surface, chain as jobs};

/// Where a level is in the memory of its texture.
#[derive(Clone, Copy, Debug)]
pub(in crate::triangle) struct Level {
    pub size: [u32; 2],
    pub offset: u32,
    pub stride: u32,
}

/// Room for the jobs of a level and all that belongs to them.
const LEVEL_BYTES: usize = PRE_FRAME_BYTES + CLEAR_BYTES + 3 * 64 + 256;

/// With the centers of its texels on the corners of twice as many, this is their average.
const SAMPLER: Sampler = Sampler {
    min: Filter::Linear,
    mag: Filter::Linear,
    wrap: [Wrap::Clamp; 2],
    ..Sampler::NEAREST
};

impl Device {
    /// Fill all of these levels but the first one. `buffer` has nothing else that somebody
    /// uses, and the layout of its images.
    pub(in crate::triangle) fn make_levels(
        &self,
        buffer: &Buffer,
        format: TargetFormat,
        levels: &[Level],
    ) -> io::Result<Fence> {
        let shader = encode::picture_shader()?;
        let mut supply = Shared::new(self);
        let code = supply.code(encode::PICTURE, &shader.bytes)?;
        let to = &mut block(&mut supply, levels.len() * LEVEL_BYTES)?;
        let first = self.encode_levels(to, code, buffer, format, levels)?;
        supply.end(to.used());
        let mut uses = Uses::default();
        uses.add([buffer.clone()], Use::FRAGMENT_WRITE);
        uses.keep(supply.kept);
        let jobs = chain::Jobs {
            vertex: 0,
            fragment: first,
            uses,
            samples: Default::default(),
        };
        self.submit_pass(jobs, [&[], &[]], false)
    }

    /// Write the jobs. Returns the address of the first one. `code` is where the shader is.
    fn encode_levels(
        &self,
        to: &mut Memory<'_>,
        code: u64,
        buffer: &Buffer,
        format: TargetFormat,
        levels: &[Level],
    ) -> io::Result<u64> {
        let shader = encode::picture_shader()?;
        let (format_of_texture, srgb) = known_format(target_fourcc(format, false))?;
        let mut first = 0;
        let mut last: Option<(crate::memory::Later, u16)> = None;
        for (above, level) in levels.iter().zip(&levels[1..]) {
            let surface = Surface {
                gpu: buffer.gpu_va() + u64::from(above.offset),
                bytes: u64::from(above.stride) * u64::from(above.size[1].next_multiple_of(16)),
                layout: buffer.storage_layout().to_bifrost(above.stride),
            };
            let picture_of = Texture2D {
                size: above.size,
                format: format_of_texture,
                srgb,
                mips: &[surface],
            };
            let (out, texture) = to.fill(HEAD_BYTES + SURFACE_BYTES, 64);
            let features = self.info().texture_features;
            let all = picture_of
                .encode_with_features(texture, SAMPLER, SamplerParams::default(), features)
                .map_err(io::Error::other)?;
            out.copy_from_slice(&all[..HEAD_BYTES + SURFACE_BYTES]);
            let sampler = texture + HEAD_BYTES as u64 / 2;
            let mut draw = [0; PRE_FRAME_BYTES];
            let picture = to.leave(PRE_FRAME_BYTES, 64);
            g31_bifrost::encode_pre_frame_color(
                &mut draw,
                picture.gpu,
                level.size,
                code,
                shader.wait_6,
                shader.wait_7,
                texture,
                sampler,
                format,
            )
            .map_err(io::Error::other)?;
            let colors = [Some(MrtColor {
                target: ColorAttachment {
                    buffer,
                    size: level.size,
                    stride: level.stride,
                    bgra: false,
                },
                opaque: false,
                format,
                offset: level.offset.into(),
                load: ColorLoad::Clear(Default::default()),
            })];
            let targets = DrawTargets {
                size: level.size,
                colors: &colors,
                ..DrawTargets::default()
            };
            let frame = Frame::new(self, &targets)?;
            let mut bytes = [0; frame::MAX_BYTES];
            let bytes = &mut bytes[..frame.bytes()];
            let place = to.leave(bytes.len(), 64);
            frame.encode(place.gpu, picture.gpu, None, bytes)?;
            g31_bifrost::leave_out_tiler(bytes).map_err(io::Error::other)?;
            g31_bifrost::draw_by_frame(bytes, picture.gpu).map_err(io::Error::other)?;
            // The texture unit can have texels from before the last job.
            let after = match last {
                None => {
                    first = place.gpu;
                    0
                }
                Some((before, number)) => {
                    let flush = jobs::encode_texture_flush(number + 1, number, place.gpu);
                    let flush = to.put(&flush, 64);
                    // SAFETY: the supply has the memory, and the GPU no job yet.
                    unsafe { before.from(jobs::NEXT_JOB, 8).write(&flush.to_le_bytes()) };
                    number + 1
                }
            };
            let numbers = jobs::fragment_numbers(after + 1, after);
            bytes[jobs::JOB_NUMBERS..][..8].copy_from_slice(&numbers);
            // SAFETY: as above.
            unsafe {
                picture.write(&draw);
                place.write(bytes);
            }
            last = Some((place, after + 1));
        }
        match first {
            0 => Err(invalid("a texture with a single level")),
            first => Ok(first),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::submit::faults::fixture;
    use crate::{MemoryKind, StorageLayout};
    use g31_bifrost::{JobHeader, JobType};

    /// Each level is drawn from the one before, with the texture unit forgetting in between.
    #[test]
    fn levels_follow_each_other_in_one_chain() {
        let device = fixture();
        let buffer = Buffer::batch_fixture(&device, 3, MemoryKind::Data, 1 << 20);
        buffer.set_storage_layout(StorageLayout::UTiled);
        let formats = [
            (TargetFormat::Rgba8, 4),
            (TargetFormat::Srgb8Alpha8, 4),
            (TargetFormat::R8, 1),
            (TargetFormat::Rg8, 2),
            (TargetFormat::Rgb565, 2),
            (TargetFormat::Bgr5A1, 2),
        ];
        for (format, texel) in formats {
            let mut offset = 512;
            let levels: Vec<Level> = [
                [128, 32],
                [64, 16],
                [32, 8],
                [16, 4],
                [8, 2],
                [4, 1],
                [2, 1],
            ]
            .into_iter()
            .chain([[1, 1]])
            .map(|size: [u32; 2]| {
                let stride = (16 * texel * size[0].div_ceil(16)).next_multiple_of(64);
                let level = Level {
                    size,
                    offset,
                    stride,
                };
                offset += stride * size[1].next_multiple_of(16);
                level
            })
            .collect();
            let mut bytes = vec![0; levels.len() * LEVEL_BYTES];
            let start = 0x0800_0000;
            let to = &mut Memory::new(&mut bytes, start);
            let first = device
                .encode_levels(to, 0x0900_0000, &buffer, format, &levels)
                .unwrap_or_else(|e| panic!("{format:?}: {e}"));
            let (mut next, mut number, mut frames) = (first, 1, 0);
            while next != 0 {
                let job = JobHeader::decode(&bytes[(next - start) as usize..]).unwrap();
                let kind = match number % 2 {
                    1 => JobType::Fragment,
                    _ => JobType::CacheFlush,
                };
                assert_eq!((job.kind, job.index), (kind, number));
                assert_eq!(job.dependencies, [number - 1, 0]);
                frames += number % 2;
                (next, number) = (job.next, number + 1);
            }
            assert_eq!(usize::from(frames), levels.len() - 1);
        }
    }
}
