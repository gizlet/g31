//! End-to-end mixed-state probe. Every submission has a distinct writable
//! heap. One fragment pass covers four ordered pairs of triangles.
use super::{
    Device, MemoryKind, Program, ShaderStage, compile_shader, invalid, link, probe, sampled,
};
use crate::{
    BlendMode, Compare, DepthStencil, DepthTest, RasterDraw, RasterState, StencilOp, StencilTest,
};
use g31_bifrost::{
    JobHeader,
    triangle::{GEOMETRY_BYTES, TILER_JOB},
};
use std::{io, time::Duration};

const WIDTH: usize = 64;
const FRAME: usize = WIDTH * WIDTH * 4;
const LAST: [u8; 4] = [31, 133, 228, 255];
const BLACK_ALPHA: [f32; 6] = [0., 0., 0., 0., 0., 0.5];

fn programs() -> io::Result<(Program, Program)> {
    let vs = g31_compiler::graphics::compile_uv_vertex(include_str!(
        "../../../compiler/tests/shaders/ui-depth.vert"
    ))
    .map_err(io::Error::other)?;
    let fs = g31_compiler::graphics::compile_sampled_fragment(include_str!(
        "../../../compiler/tests/shaders/sampled.frag"
    ))
    .map_err(io::Error::other)?;
    let textured = link(&vs, &fs).map_err(io::Error::other)?;
    let vs = compile_shader(
        ShaderStage::Vertex,
        include_str!("../../../compiler/tests/shaders/flat.vert"),
    )
    .map_err(io::Error::other)?;
    let fs = compile_shader(
        ShaderStage::Fragment,
        include_str!("../../../compiler/tests/shaders/flat.frag"),
    )
    .map_err(io::Error::other)?;
    Ok((textured, link(&vs, &fs).map_err(io::Error::other)?))
}

fn state(layer: usize) -> RasterState {
    let mut s = RasterState {
        stencil: Some(StencilTest {
            compare: Compare::Equal,
            reference: 0x41,
            compare_mask: 255,
            write_mask: 255,
            fail: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::Keep,
        }),
        ..Default::default()
    };
    match layer {
        0 => {
            s.viewport = Some([8, 8, 48, 48]);
            s.scissor = Some([12, 8, 40, 48]);
            s.depth = Some(DepthTest {
                compare: Compare::Less,
                write: true,
            });
            let test = s.stencil.as_mut().unwrap();
            test.compare = Compare::Always;
            test.pass = StencilOp::Replace;
        }
        1 => {
            s.scissor = Some([14, 16, 34, 29]);
            s.depth = Some(DepthTest {
                compare: Compare::Greater,
                write: false,
            });
            s.blend = BlendMode::SrcOver;
        }
        2 => {
            // Intentionally fail depth and increment stencil in a subrectangle.
            s.scissor = Some([16, 20, 24, 16]);
            s.depth = Some(DepthTest {
                compare: Compare::Less,
                write: true,
            });
            s.stencil.as_mut().unwrap().depth_fail = StencilOp::IncrementClamp;
        }
        _ => {
            s.viewport = Some([20, 20, 16, 16]);
            s.stencil.as_mut().unwrap().reference = 0x42;
        }
    }
    s
}

fn source_image() -> [u8; 64 + 64 * 8] {
    let mut b = [0xa3; 64 + 64 * 8];
    for y in 0..8 {
        for x in 0..8 {
            let base = 64 + y * 64 + x * 4;
            // AR24 bytes B,G,R,A. Padding and a nonzero plane offset
            // independently detect stride and base-address mistakes.
            b[base..base + 4].copy_from_slice(&[100, 12 + 10 * y as u8, 16 + 10 * x as u8, 255]);
        }
    }
    b
}

fn verify(color: &[u8], zs: &[u8]) -> io::Result<u32> {
    if [color, zs]
        .iter()
        .any(|b| b.len() != FRAME + 64 || b[FRAME..] != [0xb3; 64])
    {
        return Err(invalid("raster attachment size or overrun guard mismatch"));
    }
    for y in 0..WIDTH {
        for x in 0..WIDTH {
            let mut expected = super::INPUT.clear.to_unorm();
            let mut depth_stencil = [255, 255, 255, 3];
            if (12..52).contains(&x) && (8..56).contains(&y) {
                // The U axis is reversed and each 8x8 texel covers 6x6 pixels.
                let col = 7 - (x - 8) / 6;
                let row = (y - 8) / 6;
                expected = [16 + 10 * col as u8, 12 + 10 * row as u8, 100, 255];
                depth_stencil = [0, 0, 0, 0x41];
                if (14..48).contains(&x) && (16..45).contains(&y) {
                    for c in &mut expected[..3] {
                        *c /= 2;
                    }
                }
                if (16..40).contains(&x) && (20..36).contains(&y) {
                    depth_stencil[3] = 0x42;
                    if (20..36).contains(&x) {
                        expected = LAST;
                    }
                }
            }
            let offset = (y * WIDTH + x) * 4;
            for (name, b, reference) in [("RGBA8", color, expected), ("D24S8", zs, depth_stencil)] {
                let value = &b[offset..offset + 4];
                if value != reference {
                    return Err(io::Error::other(format!(
                        "{name} at ({x},{y}) got {value:?}, expected {reference:?}"
                    )));
                }
            }
        }
    }
    Ok((WIDTH * WIDTH) as u32)
}

impl Device {
    /// Exercise a direct sampled AR24 plane, an uploaded texture, explicit
    /// UVs, viewport and scissor, alpha blending, depth and stencil in one
    /// pass. Verify all color and D24S8 bytes and the immutable input plane.
    pub fn probe_raster(&self, timeout: Duration) -> io::Result<u32> {
        let (tex, solid) = programs()?;
        let source = source_image();
        let raw = self.allocate(source.len() as u32, MemoryKind::Data)?;
        raw.write(0, &source)?;
        let first =
            self.sample_linear(&raw, 64, [8, 8], 64, u32::from_le_bytes(*b"AR24"), false)?;
        let last = self.upload_rgba8([1, 1], &LAST, true)?;
        let textured = sampled::quad(&tex);
        let solid = sampled::quad(&solid);
        let draws: [RasterDraw<'_>; 8] = std::array::from_fn(|i| {
            let layer = i / 2;
            let mut state = state(layer);
            let texture = match layer {
                0 => Some(&first),
                3 => Some(&last),
                _ => None,
            };
            let mut draw = if texture.is_some() {
                textured[i % 2]
            } else {
                solid[i % 2]
            };
            if texture.is_some() {
                state.uv = Some(
                    draw.triangle
                        .points
                        .map(|[x, y]| [(1. - x) * 0.5, (1. + y) * 0.5]),
                );
            } else {
                draw.uniforms = &BLACK_ALPHA;
            }
            RasterDraw {
                extra: None,
                occlusion: None,
                draw,
                state,
                texture,
            }
        });
        let dst = self.allocate((FRAME + 64) as u32, MemoryKind::Data)?;
        let depth = self.allocate((FRAME + 64) as u32, MemoryKind::Data)?;
        let mut color = [0xb3; FRAME + 64];
        let mut zs = [0xb3; FRAME + 64];
        dst.write(0, &color)?;
        depth.write(0, &zs)?;
        let attachment = DepthStencil {
            format: crate::DepthFormat::D24S8,
            offset: 0,
            buffer: &depth,
            stride: 256,
            clear_depth: 1.,
            clear_stencil: 3,
        };
        let submitted = self.submit_raster(&draws, &dst, false, Some(attachment), &[])?;
        submitted.finish.wait(timeout)?;
        probe::completed(&submitted.fragment)?;
        let mut header = [0; 32];
        for i in 0..draws.len() {
            for job in [0, TILER_JOB] {
                submitted
                    .geometry
                    .read((i * GEOMETRY_BYTES + job) as u64, &mut header)?;
                if JobHeader::decode(&header)
                    .map_err(io::Error::other)?
                    .exception_status
                    != 1
                {
                    return Err(invalid("mixed draw geometry did not complete"));
                }
            }
        }
        let mut after = [0; 64 + 64 * 8];
        raw.read(0, &mut after)?;
        if after != source {
            return Err(invalid("direct sampled input changed"));
        }
        dst.read(0, &mut color)?;
        depth.read(0, &mut zs)?;
        verify(&color, &zs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_shader_interface_and_per_draw_masks() {
        let (tex, solid) = programs().unwrap();
        assert_eq!(tex.uv_attribute(), Some("vertexTexCoord"));
        assert_eq!(tex.sampler(), Some("source"));
        assert_eq!(solid.sampler(), None);
        assert_eq!(solid.uniform_words(), BLACK_ALPHA.len());
        for layer in 0..4 {
            let s = state(layer);
            assert!(s.apply(&mut [0; GEOMETRY_BYTES], [64; 2], true).is_ok());
            assert!(s.apply(&mut [0; GEOMETRY_BYTES], [64; 2], false).is_err());
        }
    }
    #[test]
    fn independent_layer_replay_rejects_omitted_or_wrong_writes() {
        let mut color = [0xb3; FRAME + 64];
        let mut zs = [0xb3; FRAME + 64];
        let source = source_image();
        for i in 0..4096 {
            let x = i % 64;
            let y = i / 64;
            let mut rgba = super::super::INPUT.clear.to_unorm();
            let mut packed = 0x03ff_ffffu32;
            for layer in 0..4 {
                let raster = state(layer);
                let [vx, vy, w, h] = raster.viewport.unwrap_or([0, 0, 64, 64]);
                let x = x as i32;
                let y = y as i32;
                if x < vx || x >= vx + w || y < vy || y >= vy + h {
                    continue;
                }
                if let Some([l, t, w, h]) = raster.scissor
                    && (x < l || x >= l + w || y < t || y >= t + h)
                {
                    continue;
                }
                let stencil = raster.stencil.unwrap();
                if stencil.compare == Compare::Equal && u32::from(stencil.reference) != packed >> 24
                {
                    continue;
                }
                match layer {
                    0 => {
                        let u = 1. - (x - vx) as f32 / w as f32 - 0.5 / w as f32;
                        let v = ((y - vy) as f32 + 0.5) / h as f32;
                        let pos = 64 + (8. * u) as usize * 4 + (8. * v) as usize * 64;
                        rgba = source[pos..pos + 4].try_into().unwrap();
                        rgba.swap(0, 2);
                        packed = u32::from(stencil.reference) << 24;
                    }
                    1 => {
                        for c in &mut rgba[..3] {
                            *c = (f32::from(*c) * (1. - BLACK_ALPHA[5])) as u8;
                        }
                    }
                    2 => packed += 1 << 24,
                    _ => rgba = LAST,
                }
            }
            color[4 * i..4 * i + 4].copy_from_slice(&rgba);
            zs[4 * i..4 * i + 4].copy_from_slice(&packed.to_le_bytes());
        }
        assert_eq!(verify(&color, &zs).unwrap(), 4096);
        for (x, y) in [(0, 0), (13, 9), (18, 23), (21, 24), (46, 36)] {
            let at = 4 * (64 * y + x);
            color[at] ^= 1;
            assert!(verify(&color, &zs).is_err());
            color[at] ^= 1;
            zs[at + 3] ^= 1;
            assert!(verify(&color, &zs).is_err());
            zs[at + 3] ^= 1;
        }
        color[FRAME] = 0;
        assert!(verify(&color, &zs).is_err());
    }
}
