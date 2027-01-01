//! An explicit hardware-only texture probe. The texture descriptor,
//! sampler, surface entry and texels reside in one immutable input BO.
use super::{Device, MemoryKind, Program, ShaderStage, Triangle, invalid, probe};
use crate::BatchDraw;
use g31_bifrost::{
    JobHeader, Layout, Surface,
    texture::{Format, Sampler, TEXTURE_BYTES, Texture2D},
    triangle::{GEOMETRY_BYTES, StoreOrder, TILER_JOB},
};
use std::{io, time::Duration};

pub(super) const PIXELS: usize = 320;
/// Payload offset for U-tiled RGBA8 textures (matches header+surface end `PIXELS`).
pub(super) const UTILED_PIXELS: usize = PIXELS;
/// 4 KiB-aligned payload offset required by AFBC tiled textures.
pub(super) const AFBC_PIXELS: usize = 4096;
pub(super) const BYTES: usize = PIXELS + 512;

pub(super) fn descriptor(gpu: u64) -> io::Result<[u8; TEXTURE_BYTES]> {
    Texture2D {
        size: [8, 8],
        format: Format::Rgba8,
        srgb: false,
        mips: &[Surface {
            gpu: gpu
                .checked_add(PIXELS as u64)
                .ok_or_else(|| invalid("texture address overflow"))?,
            bytes: 512,
            layout: Layout::Linear { pitch: 64 },
        }],
    }
    .encode(gpu, Sampler::NEAREST)
    .map_err(io::Error::other)
}

pub(super) fn program() -> io::Result<Program> {
    let mut vs = super::compile_shader(
        ShaderStage::Vertex,
        include_str!("../../../compiler/tests/shaders/sampled.vert"),
    )
    .map_err(io::Error::other)?;
    let mut fs = g31_compiler::graphics::compile_sampled_fragment(include_str!(
        "../../../compiler/tests/shaders/sampled.frag"
    ))
    .map_err(io::Error::other)?;
    if !super::batch::strict_audit() {
        vs.enable_fast_opt();
        fs.enable_fast_opt();
    }
    super::link(&vs, &fs).map_err(io::Error::other)
}

pub(super) fn quad(p: &Program) -> [BatchDraw<'_>; 2] {
    let draws = [
        [[-1., -1.], [1., -1.], [-1., 1.]],
        [[1., -1.], [1., 1.], [-1., 1.]],
    ];
    draws.map(|points| BatchDraw {
        triangle: Triangle {
            points,
            ..super::INPUT
        },
        program: p,
        uniforms: &[],
    })
}

fn pixel(x: usize, y: usize) -> [u8; 4] {
    [
        (x * 29 + 15) as u8,
        (y * 27 + 11) as u8,
        ((x ^ y) * 31 + 3) as u8,
        255,
    ]
}

fn input_image(base: u64) -> io::Result<[u8; BYTES]> {
    let mut b = [0x5b; BYTES];
    b[..TEXTURE_BYTES].copy_from_slice(&descriptor(base)?);
    for y in 0..8 {
        for x in 0..8 {
            let at = PIXELS + 64 * y + 4 * x;
            b[at..at + 4].copy_from_slice(&pixel(x, y));
        }
    }
    Ok(b)
}

fn verify(output: &[u8]) -> io::Result<u32> {
    if output.len() != 64 * 64 * 4 + 64 || output[64 * 64 * 4..] != [0xfe; 64] {
        return Err(invalid("invalid texture probe image length or guard"));
    }
    for (i, texel) in output[..64 * 64 * 4].as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = (i % 64, i / 64);
        let expected = pixel(x / 8, y / 8);
        if *texel != expected {
            return Err(io::Error::other(format!(
                "texture sample ({x},{y}) got {texel:?}, expected {expected:?}"
            )));
        }
    }
    Ok(4096)
}

impl Device {
    /// Draw two triangles covering a 64×64 surface, sampling an 8×8
    /// RGBA8 source with a deliberately padded pitch. Check all 4,096
    /// nearest samples, the unchanged source, and all five job statuses.
    pub fn probe_texture(&self, timeout: Duration) -> io::Result<u32> {
        let program = program()?;
        let src = self.allocate(BYTES as u32, MemoryKind::Data)?;
        let input = input_image(src.gpu_va())?;
        src.write(0, &input)?;
        let mut output = [0xfe; 64 * 64 * 4 + 64];
        let dst = self.allocate(output.len() as u32, MemoryKind::Data)?;
        dst.write(0, &output)?;
        let submitted =
            self.submit_batch(&quad(&program), &dst, &[], StoreOrder::Rgba, Some(&src))?;
        submitted.finish.wait(timeout)?;
        probe::completed(&submitted.fragment)?;
        for i in 0..2 {
            for at in [0, TILER_JOB] {
                let mut header = [0; 32];
                submitted
                    .geometry
                    .read((i * GEOMETRY_BYTES + at) as u64, &mut header)?;
                if JobHeader::decode(&header)
                    .map_err(io::Error::other)?
                    .exception_status
                    != 1
                {
                    return Err(invalid("texture geometry did not complete"));
                }
            }
        }
        let mut copy = [0; BYTES];
        src.read(0, &mut copy)?;
        if copy != input {
            return Err(invalid("sampling altered source or texture descriptors"));
        }
        dst.read(0, &mut output)?;
        verify(&output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sample_centers_and_nontrivial_pitch() {
        let input = input_image(0x2000000).unwrap();
        let mut b = [0xfe; 64 * 64 * 4 + 64];
        for y in 0..64 {
            for x in 0..64 {
                let uv = |i: usize| ((i as f32 + 0.5) / 64.0 * 8.0).floor() as usize;
                let src = PIXELS + 64 * uv(y) + 4 * uv(x);
                let dst = (64 * y + x) * 4;
                b[dst..dst + 4].copy_from_slice(&input[src..src + 4]);
            }
        }
        assert_eq!(verify(&b).unwrap(), 4096);
        b[32] ^= 1;
        assert!(verify(&b).is_err());
    }
}
