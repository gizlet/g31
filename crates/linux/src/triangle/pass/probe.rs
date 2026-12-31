//! Exercise rendering to an odd-sized image, zero-copy sampling into a
//! second target and reloading that target on the GPU for a later edit.
use super::*;
use std::time::Duration;

const W: usize = 37;
const H: usize = 23;
const PITCH: usize = 192;
const LEN: usize = PITCH * H;
const PREFIX_A: u32 = 128;
const PREFIX_B: u32 = 192;
const STORAGE: usize = PREFIX_B as usize + LEN + 64;
const BASE: [u8; 4] = [7, 26, 53, 172];
const BOX: [u8; 4] = [29, 88, 113, 240];
const RED_BLUE: [u8; 4] = [211, 24, 197, 35];
const GREEN_ALPHA: [u8; 4] = [32, 162, 44, 225];
const EDGE: [u8; 4] = [0, 0, 37, 0];

fn mask(color: [u8; 4], bits: u8, rect: [i32; 4]) -> RectClear {
    RectClear {
        color: color.into(),
        color_mask: bits,
        scissor: Some(rect),
        ..Default::default()
    }
}

fn verify(a: &[u8], b: &[u8], zs: &[u8]) -> io::Result<u32> {
    for data in [a, b, zs] {
        if data.len() != LEN + 64 || data[LEN..] != [0xc7; 64] {
            return Err(invalid("pass boundary overrun"));
        }
    }
    for y in 0..H {
        for x in 0..W {
            let mut original = BASE;
            if (3..27).contains(&x) && (2..18).contains(&y) {
                original = BOX;
            }
            if (9..20).contains(&x) && (8..15).contains(&y) {
                original[0] = RED_BLUE[0];
                original[2] = RED_BLUE[2];
            }
            let mut edited = original;
            let mut depth = [255, 255, 255, 0xab];
            if (17..31).contains(&x) && (6..17).contains(&y) {
                edited[1] = GREEN_ALPHA[1];
                edited[3] = GREEN_ALPHA[3];
                depth = [0, 0, 0, 0xa5];
            }
            if x < 3 && y < 4 {
                edited[2] = EDGE[2];
            }
            edited.swap(0, 2);
            let pos = y * PITCH + x * 4;
            for (label, bytes, expected) in [
                ("original", a, original),
                ("reloaded", b, edited),
                ("D24S8", zs, depth),
            ] {
                let observed = &bytes[pos..pos + 4];
                if observed != expected {
                    return Err(io::Error::other(format!(
                        "{label} pixel ({x},{y}) got {observed:?}, expected {expected:?}"
                    )));
                }
            }
        }
    }
    Ok((W * H) as u32)
}

fn visible(image: &[u8; STORAGE], offset: u32) -> io::Result<&[u8]> {
    let start = offset as usize;
    let end = start + LEN;
    if end + 64 > STORAGE
        || image[..start]
            .iter()
            .chain(&image[end..])
            .any(|&b| b != 0xc7)
    {
        return Err(invalid("render pass overwrote an adjacent subresource"));
    }
    Ok(&image[start..end + 64])
}

impl Device {
    /// No intervening CPU pixel access. The first GPU completion fences
    /// the source texture, and the second fences the GPU-only snapshot.
    pub fn probe_render_pass(&self, timeout: Duration) -> io::Result<u32> {
        let allocate = || -> io::Result<Buffer> {
            let b = self.allocate(STORAGE as u32, MemoryKind::Data)?;
            b.write(0, &[0xc7; STORAGE])?;
            Ok(b)
        };
        let a = allocate()?;
        let b = allocate()?;
        let z = allocate()?;
        let src = ColorAttachment {
            buffer: &a,
            size: [W as u32, H as u32],
            stride: PITCH as u32,
            bgra: false,
        };
        let dst = ColorAttachment {
            buffer: &b,
            bgra: true,
            ..src
        };
        let first = self.render_pass_at(
            src,
            PREFIX_A,
            ColorLoad::Clear(BASE.into()),
            &[
                RenderOp::Clear(mask(BOX, 15, [3, 2, 24, 16])),
                RenderOp::Clear(mask(RED_BLUE, 5, [9, 8, 11, 7])),
            ],
            None,
            &[],
        )?;
        let middle = RectClear {
            depth: Some(0.),
            stencil: Some((0x65, 15)),
            ..mask(GREEN_ALPHA, 10, [17, 6, 14, 11])
        };
        let attachment = DepthStencil {
            format: crate::DepthFormat::D24S8,
            offset: 0,
            buffer: &z,
            stride: PITCH as u32,
            clear_depth: 1.,
            clear_stencil: 0xab,
        };
        let second = self.render_pass_at(
            dst,
            PREFIX_B,
            ColorLoad::FromAt(src, PREFIX_A),
            &[RenderOp::Clear(middle)],
            Some(attachment),
            &[&first],
        )?;
        let end = self.render_pass_keep_depth(
            dst,
            PREFIX_B,
            ColorLoad::Keep,
            &[RenderOp::Clear(mask(EDGE, 4, [-2, -1, 5, 5]))],
            attachment,
            &[&second],
        )?;
        end.wait(timeout)?;
        let read = |bo: &Buffer| -> io::Result<[u8; STORAGE]> {
            let mut pixels = [0; STORAGE];
            bo.read(0, &mut pixels)?;
            Ok(pixels)
        };
        verify(
            visible(&read(&a)?, PREFIX_A)?,
            visible(&read(&b)?, PREFIX_B)?,
            visible(&read(&z)?, 0)?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn late_zs_shader_decodes_both_views_before_export() {
        let program = g31_compiler::graphics::depth_restore().unwrap();
        assert!(program.restores_depth());
        assert_eq!(program.target(), None);
        assert_eq!(
            program.push(ShaderStage::Fragment, [37, 23], &[]).unwrap(),
            [255f32.to_bits(), 0]
        );
        let fs = &program.code()[program.fragment_entry()..];
        let words = |i: usize| -> [u32; 4] {
            std::array::from_fn(|n| {
                let at = 16 * i + 4 * n;
                u32::from_le_bytes(fs[at..at + 4].try_into().unwrap())
            })
        };
        for (i, opcode, sr, message, next, wait) in [
            (0, 0x50304, 8, 1, 3, 1),
            (1, 0x58008, 0, 3, 3, 1),
            (2, 0x5a048, 4, 3, 0, 1),
            (3, 0x3d964, 0, 0, 0, 0),
            (4, 0x3d964, 0, 0, 0, 0),
            (5, 0x3c988, 0, 0, 13, 64),
            (6, 0xc8f41, 60, 13, 12, 1),
            (7, 0xd7e88, 60, 12, 0, 0),
        ] {
            let [a, _, c, d] = words(i);
            assert_eq!((a & 7) << 17 | (c >> 2) & 0x1ffff, opcode);
            assert_eq!(
                ((d >> 5) & 63, (d >> 22) & 31, d >> 27, (d >> 11) & 255),
                (sr, message, next, wait)
            );
        }
        assert!(fs[128..].iter().all(|x| *x == 0));
        for stencil in 0..=255 {
            assert_eq!(
                ((stencil as f32 / 255.) * 255.).round_ties_even() as u32,
                stencil
            );
        }
        let mut b = [0; g31_bifrost::triangle::GEOMETRY_BYTES];
        RasterState::depth_restore()
            .apply(&mut b, [37, 23], true)
            .unwrap();
        RasterState::apply_depth_restore(&mut b);
        assert_eq!(
            u32::from_le_bytes(b[528..532].try_into().unwrap()),
            0x11e0_2300
        );
        assert_eq!(
            u32::from_le_bytes(b[544..548].try_into().unwrap()),
            0x3f18_ffff
        );
    }

    #[test]
    fn adjacent_subresources_are_guarded_on_both_sides() {
        for offset in [PREFIX_A, PREFIX_B] {
            let mut data = [0xc7; STORAGE];
            let start = offset as usize;
            data[start..start + LEN].fill(8);
            assert_eq!(visible(&data, offset).unwrap()[0], 8);
            for bad in [0, start - 1, start + LEN, STORAGE - 1] {
                data[bad] ^= 1;
                assert!(visible(&data, offset).is_err());
                data[bad] ^= 1;
            }
        }
    }
    #[test]
    fn validate_odd_pitch_and_clear_contract() {
        assert_eq!(footprint([37, 23], 192).unwrap(), 4416);
        for (dims, pitch) in [
            ([37, 23], 148),
            ([48, 23], 128),
            ([0, 1], 64),
            ([16385, 1], 65536),
            ([10, 16384], 0xfffe0000),
        ] {
            assert!(footprint(dims, pitch).is_err());
        }
        let clear = RectClear {
            depth: Some(0.125),
            stencil: Some((14, 127)),
            ..mask(BOX, 5, [-10, 2, 22, 8])
        };
        let state = clear.state(true).unwrap();
        assert_eq!(state.color_mask, 5);
        assert_eq!(state.depth_range, [0.125; 2]);
        assert_eq!(state.blend, crate::BlendMode::Replace);
        // The blend unit cannot leave out channels of half floats.
        let half_floats = RectClear {
            half_floats: 1,
            ..clear
        };
        let by_shader = crate::BlendMode::Arithmetic(crate::Arithmetic::REPLACE);
        assert_eq!(half_floats.state(true).unwrap().blend, by_shader);
        assert_eq!(half_floats.blend(0, 15), crate::BlendMode::Replace);
        assert_eq!(half_floats.blend(1, 5), crate::BlendMode::Replace);
        assert!(!clear_shader().unwrap().fragment_config().fp16_blend);
        assert_eq!(state.stencil.unwrap().pass, StencilOp::Replace);
        assert_eq!(state.stencil.unwrap().write_mask, 127);
        assert_eq!(state.depth.unwrap().compare, Compare::Always);
        assert!(clear.state(false).is_err());
        for bad in [
            RectClear {
                depth: Some(f32::NAN),
                ..clear
            },
            RectClear {
                color_mask: 16,
                ..clear
            },
            RectClear {
                scissor: Some([0, 0, -1, 8]),
                ..clear
            },
        ] {
            assert!(bad.state(true).is_err());
        }
        assert_eq!(clear_shader().unwrap().uniform_words(), 4);
        assert!(copy_shader().unwrap().sampler().is_some());
        let draws = vec![RenderOp::Clear(clear); MAX_BATCH_DRAWS / 2];
        assert_eq!(pass_count(&draws, false, true).unwrap(), MAX_BATCH_DRAWS);
        assert!(pass_count(&draws, true, true).is_err());
    }

    #[test]
    fn independent_mask_replay_detects_lost_untouched_pixels() {
        let mut a = [0xc7; LEN + 64];
        let mut b = a;
        let mut zs = a;
        for y in 0..H {
            for x in 0..W {
                let at = y * PITCH + x * 4;
                let mut pixel = BASE;
                let mut depth = 0xabff_ffffu32;
                let commands = [
                    mask(BOX, 15, [3, 2, 24, 16]),
                    mask(RED_BLUE, 5, [9, 8, 11, 7]),
                    RectClear {
                        depth: Some(0.),
                        stencil: Some((0x65, 15)),
                        ..mask(GREEN_ALPHA, 10, [17, 6, 14, 11])
                    },
                    mask(EDGE, 4, [-2, -1, 5, 5]),
                ];
                for (i, c) in commands.iter().enumerate() {
                    let [l, t, w, h] = c.scissor.unwrap();
                    if (l..l + w).contains(&(x as i32)) && (t..t + h).contains(&(y as i32)) {
                        for (lane, channel) in pixel.iter_mut().enumerate() {
                            if c.color_mask & (1 << lane) != 0 {
                                *channel = c.color.to_unorm()[lane];
                            }
                        }
                        if c.depth.is_some() {
                            depth &= 0xff00_0000;
                        }
                        if let Some((reference, mask)) = c.stencil {
                            depth = (depth & !(u32::from(mask) << 24))
                                | (u32::from(reference & mask) << 24);
                        }
                    }
                    if i == 1 {
                        a[at..at + 4].copy_from_slice(&pixel);
                    }
                }
                pixel.swap(0, 2);
                b[at..at + 4].copy_from_slice(&pixel);
                zs[at..at + 4].copy_from_slice(&depth.to_le_bytes());
            }
        }
        assert_eq!(verify(&a, &b, &zs).unwrap(), 851);
        for offset in [0, 6 * PITCH + 18 * 4, 16 * PITCH + 29 * 4, LEN - 48, LEN] {
            b[offset] ^= 1;
            assert!(verify(&a, &b, &zs).is_err());
            b[offset] ^= 1;
            zs[offset] ^= 1;
            assert!(verify(&a, &b, &zs).is_err());
            zs[offset] ^= 1;
        }
    }
}
