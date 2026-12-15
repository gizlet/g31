//! JS0 multisample readback across four partial U-tiles, a layered linear
//! BGRA target and D32. 17x17 deliberately crosses both tile edges.
use super::{Device, MemoryKind, Stage, invalid, probe};
use g31_bifrost::{ClearPass, Color, Depth, Layout, MAX_CLEAR_BYTES, Samples, Surface, Target};
use g31_execution::{Address, AddressSpace, Chain};
use std::{io, time::Duration};

const SIZE: [u32; 2] = [17, 17];
const TILED: Layout = Layout::UTiled { pitch: 128 };
const ROWS: Layout = Layout::Linear { pitch: 128 };
const TILED_RGBA: [u8; 4] = [23, 109, 201, 231];
const LINEAR_BGRA: [u8; 4] = [239, 11, 157, 255];
const DEPTH: f32 = 0.5;
const TILED_BYTES: usize = 4096;
const LINEAR_PLANE: usize = 128 * 17;
const LAYERED_BYTES: usize = LINEAR_PLANE * 4;
const GUARD: [u8; 64] = [0xb7; 64];

fn check_plane(
    layout: Layout,
    pixels: &[u8],
    expected: [u8; 4],
    label: &str,
    layer: usize,
) -> io::Result<()> {
    for y in 0..SIZE[1] {
        for x in 0..SIZE[0] {
            let offset = layout.offset(SIZE, 4, [x, y]).map_err(io::Error::other)? as usize;
            if pixels.get(offset..offset + 4) != Some(expected.as_slice()) {
                return Err(io::Error::other(format!(
                    "G31 {label} sample {layer} failed at ({x},{y}), expected {expected:?}"
                )));
            }
        }
    }
    Ok(())
}

fn packet(job_gpu: u64, outputs: [u64; 3]) -> io::Result<[u8; MAX_CLEAR_BYTES]> {
    let linear = |gpu| Surface {
        gpu,
        bytes: LAYERED_BYTES as u64,
        layout: ROWS,
    };
    let pass = ClearPass {
        extent: SIZE,
        samples: Samples::Four,
        colors: &[
            Target {
                surface: Surface {
                    gpu: outputs[0],
                    bytes: TILED_BYTES as u64,
                    layout: TILED,
                },
                clear: Color::Rgba8(TILED_RGBA),
                resolve: true,
            },
            Target {
                surface: linear(outputs[1]),
                clear: Color::Bgra8([
                    LINEAR_BGRA[2],
                    LINEAR_BGRA[1],
                    LINEAR_BGRA[0],
                    LINEAR_BGRA[3],
                ]),
                resolve: false,
            },
        ],
        depth: Some((linear(outputs[2]), Depth::D32(DEPTH))),
    };
    let mut image = [0; MAX_CLEAR_BYTES];
    let n = pass.encode(job_gpu, &mut image).map_err(io::Error::other)?;
    if n != 640 {
        return Err(invalid("unexpected G31 MRT descriptor layout"));
    }
    Ok(image)
}

impl Device {
    /// A successful result requires every visible texel in each sample,
    /// the depth buffer, three trailing sentinels and a completed JS0 job.
    pub fn probe_tiled(&self, timeout: Duration) -> io::Result<[u8; 4]> {
        let job = self.allocate(MAX_CLEAR_BYTES as u32, MemoryKind::Data)?;
        let alloc = |bytes: usize| self.allocate((bytes + GUARD.len()) as u32, MemoryKind::Data);
        let tiled = alloc(TILED_BYTES)?;
        let color = alloc(LAYERED_BYTES)?;
        let depth = alloc(LAYERED_BYTES)?;
        let targets = [&tiled, &color, &depth];
        let lengths = [TILED_BYTES, LAYERED_BYTES, LAYERED_BYTES];
        let image = packet(job.gpu_va(), targets.map(|b| b.gpu_va()))?;
        let address = |at: usize| u64::from_le_bytes(image[at..at + 8].try_into().unwrap());
        let mut space = AddressSpace::new(self.id());
        let cmd = space.insert(job.mapping()).map_err(io::Error::other)?;
        let root = Address::new(cmd, 0, 64);
        let frame = Address::new(cmd, 64, 320);
        let mut chain = Chain::new(root);
        chain.reference(root, frame, address(40) & !63);
        chain.reference(frame, Address::new(cmd, 384, 256), address(80));
        let mut readback = [GUARD[0]; LAYERED_BYTES + GUARD.len()];
        for (i, field) in [288, 352, 208].into_iter().enumerate() {
            let bo = space
                .insert(targets[i].mapping())
                .map_err(io::Error::other)?;
            chain.reference(
                frame,
                Address::new(bo, 0, lengths[i] as u64),
                address(field),
            );
            targets[i].write(0, &readback[..lengths[i] + GUARD.len()])?;
        }
        let checked = space.check(&chain).map_err(io::Error::other)?;
        job.write(0, &image)?;
        self.submit(
            &checked,
            &[&job, &tiled, &color, &depth],
            &[],
            Stage::Fragment,
        )?
        .wait(timeout)?;
        probe::completed(&job)?;
        let mut observed = [0; 4];
        for (i, target) in targets.iter().enumerate() {
            let n = lengths[i];
            target.read(0, &mut readback[..n + GUARD.len()])?;
            if readback[n..n + GUARD.len()] != GUARD {
                return Err(invalid("G31 MRT write overrun"));
            }
            if i == 0 {
                check_plane(TILED, &readback[..n], TILED_RGBA, "resolve", 0)?;
                observed.copy_from_slice(&readback[..4]);
            } else {
                let (expected, label) = if i == 1 {
                    (LINEAR_BGRA, "BGRA")
                } else {
                    (DEPTH.to_le_bytes(), "depth")
                };
                for (sample, plane) in readback[..n]
                    .as_chunks::<LINEAR_PLANE>()
                    .0
                    .iter()
                    .enumerate()
                {
                    check_plane(ROWS, plane, expected, label, sample)?;
                }
            }
        }
        Ok(observed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn descriptors_include_all_render_targets() {
        let image = packet(0x2000000, [0x3000000, 0x4000000, 0x5000000]).unwrap();
        let word = |at: usize| u32::from_le_bytes(image[at..at + 4].try_into().unwrap());
        assert_eq!(word(40), 0x0200_0047);
        assert_eq!(word(80), 0x0200_0180);
        assert_eq!(word(108), 0x0408_0e92);
        assert_eq!(word(204), 0x72e);
        assert_eq!(word(208), 0x5000000);
        assert_eq!(word(288), 0x3000000);
        assert_eq!(word(352), 0x4000000);
        assert_eq!(word(360), 128);
        assert_eq!(word(364), LINEAR_PLANE as u32);
    }
    #[test]
    fn reject_wrong_texel_in_partial_tile() {
        let mut data = [TILED_RGBA; TILED_BYTES / 4];
        check_plane(TILED, data.as_flattened(), TILED_RGBA, "resolve", 0).unwrap();
        data[768][3] ^= 1;
        let err = check_plane(TILED, data.as_flattened(), TILED_RGBA, "resolve", 0).unwrap_err();
        assert!(err.to_string().contains("(16,16)"));
    }
}
