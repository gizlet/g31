//! CPU decoder for small sub-rectangles of Bifrost v7 16x16 AFBC-Tiled
//! (8x8 Morton-tiled headers, non-split, YTR) 32-bit RGBA8/BGRA8 planes.
//!
//! Eliminates the GPU `linearize_rect` round-trip for small `glReadPixels`
//! requests (such as 8x8 sync stamps and 1x1 pixel probes) while preserving
//! full `Buffer::read` (`ImageRead` + `WAIT_BO` + cache invalidation) semantics.
//! Any unsupported encoding or geometry falls back cleanly to `linearize_rect`.

use g31_linux::{Buffer, StorageLayout, afbc_tiled_layout};
use std::io;

/// Maximum number of 16x16 superblocks decoded on CPU before deferring to GPU
/// `linearize_rect` (4 covers any rect up to 17x17 regardless of alignment).
const MAX_CPU_SUPERBLOCKS: u32 = 4;

/// Arm AFBC 4x4 subblock Hilbert traversal inside a 16x16 superblock.
const HILBERT_4X4: [(usize, usize); 16] = [
    (1, 1),
    (0, 1),
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (3, 1),
    (2, 1),
    (2, 2),
    (3, 2),
    (3, 3),
    (2, 3),
    (1, 3),
    (0, 3),
    (0, 2),
    (1, 2),
];

/// Reverse lookup: `(by * 4 + bx) -> Hilbert index (0..16)`.
const HILBERT_INV: [usize; 16] = [
    2, 3, 4, 5, // by = 0: bx = 0,1,2,3
    1, 0, 7, 6, // by = 1
    14, 15, 8, 9, // by = 2
    13, 12, 11, 10, // by = 3
];

/// Channel bit widths under YTR (`Y=8, V=9, U=9, A=8`).
const YTR_WIDTHS: [u8; 4] = [8, 9, 9, 8];

/// Attempt to CPU-decode clipped rectangle `[rx, ry, rw, rh]` from an AFBC
/// color plane.
///
/// - Returns `Ok(Some((bytes, stride)))` on exact decode (`stride = rw * 4`).
/// - Returns `Ok(None)` when the plane/rect/block should fall back to GPU
///   `linearize_rect`.
/// - Returns `Err(io::Error)` on BO read / `WAIT_BO` failure so device
///   loss or faults are never silently masked.
pub(crate) fn try_read_rect(
    buffer: &Buffer,
    offset: u32,
    size: [u32; 2],
    rect: [u32; 4],
) -> io::Result<Option<(Vec<u8>, u32)>> {
    if offset != 0 || buffer.storage_layout() != StorageLayout::AfbcColor {
        return Ok(None);
    }
    try_read_rect_with(size, buffer.size(), rect, |at, dst| buffer.read(at, dst))
}

fn try_read_rect_with(
    size: [u32; 2],
    bo_bytes: u64,
    rect: [u32; 4],
    mut read_bytes: impl FnMut(u64, &mut [u8]) -> io::Result<()>,
) -> io::Result<Option<(Vec<u8>, u32)>> {
    let [rx, ry, rw, rh] = rect;
    if rw == 0
        || rh == 0
        || rx.checked_add(rw).is_none_or(|e| e > size[0])
        || ry.checked_add(rh).is_none_or(|e| e > size[1])
    {
        return Ok(None);
    }
    let sx0 = rx / 16;
    let sx1 = (rx + rw - 1) / 16;
    let sy0 = ry / 16;
    let sy1 = (ry + rh - 1) / 16;
    let sb_count = (sx1 - sx0 + 1).saturating_mul(sy1 - sy0 + 1);
    if sb_count > MAX_CPU_SUPERBLOCKS {
        return Ok(None);
    }
    let Ok(layout) = afbc_tiled_layout(size, 4) else {
        return Ok(None);
    };
    if u64::from(layout.total_bytes) > bo_bytes {
        return Ok(None);
    }
    let Some(stride) = rw.checked_mul(4) else {
        return Ok(None);
    };
    let Some(total_out) = (stride as usize).checked_mul(rh as usize) else {
        return Ok(None);
    };
    let mut out = vec![0u8; total_out];
    let mut sb_pixels = [[0u8; 4]; 256];
    let tiles_x = layout.row_stride / 8;

    for sy in sy0..=sy1 {
        let py_lo = (sy * 16).max(ry);
        let py_hi = ((sy + 1) * 16).min(ry + rh);
        let by_lo = ((py_lo - sy * 16) / 4) as usize;
        let by_hi = ((py_hi - 1 - sy * 16) / 4) as usize;
        for sx in sx0..=sx1 {
            let px_lo = (sx * 16).max(rx);
            let px_hi = ((sx + 1) * 16).min(rx + rw);
            let bx_lo = ((px_lo - sx * 16) / 4) as usize;
            let bx_hi = ((px_hi - 1 - sx * 16) / 4) as usize;

            let mut max_sub = 0usize;
            for by in by_lo..=by_hi {
                for bx in bx_lo..=bx_hi {
                    max_sub = max_sub.max(HILBERT_INV[by * 4 + bx]);
                }
            }

            let hdr_off = tiled_header_offset(sx, sy, tiles_x);
            let mut hdr = [0u8; 16];
            read_bytes(hdr_off, &mut hdr)?;
            if !decode_superblock(
                &hdr,
                layout.body_offset,
                bo_bytes,
                max_sub,
                &mut read_bytes,
                &mut sb_pixels,
            )? {
                return Ok(None);
            }

            for y in py_lo..py_hi {
                let ly = (y - sy * 16) as usize;
                let dst_row = ((y - ry) as usize) * (stride as usize);
                for x in px_lo..px_hi {
                    let lx = (x - sx * 16) as usize;
                    let dst = dst_row + ((x - rx) as usize) * 4;
                    out[dst..dst + 4].copy_from_slice(&sb_pixels[ly * 16 + lx]);
                }
            }
        }
    }
    Ok(Some((out, stride)))
}

#[inline]
fn tiled_header_offset(sx: u32, sy: u32, tiles_x: u32) -> u64 {
    let tx = sx / 8;
    let ty = sy / 8;
    let lx = sx & 7;
    let ly = sy & 7;
    let morton = (lx & 1)
        | ((ly & 1) << 1)
        | (((lx >> 1) & 1) << 2)
        | (((ly >> 1) & 1) << 3)
        | (((lx >> 2) & 1) << 4)
        | (((ly >> 2) & 1) << 5);
    u64::from((ty * tiles_x + tx) * 64 + morton) * 16
}

fn decode_superblock(
    hdr: &[u8; 16],
    body_offset: u32,
    bo_bytes: u64,
    max_sub: usize,
    read_bytes: &mut impl FnMut(u64, &mut [u8]) -> io::Result<()>,
    out: &mut [[u8; 4]; 256],
) -> io::Result<bool> {
    let w0 = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let w1 = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let w2 = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    let w3 = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);

    // AFBC 1.2 solid-color superblock: w0 == 0, w1 == 0, w3 == 0, color in w2.
    if w0 == 0 && w1 == 0 && w3 == 0 {
        out.fill(w2.to_le_bytes());
        return Ok(true);
    }
    if w0 < body_offset {
        return Ok(false);
    }

    let bits96 = u128::from(w1) | (u128::from(w2) << 32) | (u128::from(w3) << 64);
    let mut sizes = [0usize; 16];
    for (i, slot) in sizes.iter_mut().enumerate() {
        *slot = ((bits96 >> (i * 6)) & 0x3f) as usize;
    }
    if sizes[0] == 0 {
        return Ok(false);
    }

    // Only fetch payload bytes up through the last Hilbert subblock needed.
    let mut needed = 0usize;
    for &s in &sizes[..=max_sub] {
        // Defer raw uncompressed (s == 1) until hardware-verified.
        if s == 1 {
            return Ok(false);
        }
        needed += s;
    }
    if needed > 1024 || u64::from(w0).saturating_add(needed as u64) > bo_bytes {
        return Ok(false);
    }

    let mut body = [0u8; 1024];
    read_bytes(u64::from(w0), &mut body[..needed])?;

    let mut off = 0usize;
    let mut prev = [[0u8; 4]; 16];
    for (i, &s) in sizes[..=max_sub].iter().enumerate() {
        let dec = if s == 0 {
            prev
        } else {
            let Some(block) = decode_compressed_subblock_ytr(&body[off..off + s]) else {
                return Ok(false);
            };
            off += s;
            block
        };
        prev = dec;
        let (bx, by) = HILBERT_4X4[i];
        for py in 0..4 {
            let row = (by * 4 + py) * 16 + bx * 4;
            out[row..row + 4].copy_from_slice(&dec[py * 4..py * 4 + 4]);
        }
    }
    Ok(true)
}

#[inline]
fn quad_bits(w: u8) -> usize {
    match w {
        0 => 0,
        1 => 4,
        _ => 2 + 3 * usize::from(w),
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn read(&mut self, n: u8) -> u32 {
        let n = usize::from(n);
        if n == 0 {
            return 0;
        }
        let mut out = 0u32;
        let mut rem = n;
        let mut shift = 0usize;
        while rem > 0 {
            let byte_idx = self.pos >> 3;
            let bit_idx = self.pos & 7;
            let take = rem.min(8 - bit_idx);
            let mask = ((1u32 << take) - 1) as u8;
            let bits = (self.data[byte_idx] >> bit_idx) & mask;
            out |= u32::from(bits) << shift;
            self.pos += take;
            shift += take;
            rem -= take;
        }
        out
    }

    #[inline]
    fn read_quad(&mut self, w: u8) -> [u32; 4] {
        if w == 0 {
            return [0; 4];
        }
        if w == 1 {
            let b = self.read(4);
            return [b & 1, (b >> 1) & 1, (b >> 2) & 1, (b >> 3) & 1];
        }
        let zidx = self.read(2) as usize;
        let mut slots = [0usize; 3];
        let mut k = 0usize;
        for i in 0..4 {
            if i != zidx {
                slots[k] = i;
                k += 1;
            }
        }
        let mut out = [0u32; 4];
        for bit in 0..w {
            let plane = self.read(3);
            out[slots[0]] |= (plane & 1) << bit;
            out[slots[1]] |= ((plane >> 1) & 1) << bit;
            out[slots[2]] |= ((plane >> 2) & 1) << bit;
        }
        out
    }
}

fn decode_compressed_subblock_ytr(raw: &[u8]) -> Option<[[u8; 4]; 16]> {
    if raw.len() < 2 {
        return None;
    }
    let mut br = BitReader::new(raw);
    let mut bc3 = [0u8; 4];
    for c in &mut bc3 {
        *c = br.read(4) as u8;
    }
    for (c, &b3) in bc3.iter().enumerate() {
        let max_b = YTR_WIDTHS[c];
        // Allow 0..=max_b (hierarchical), 15 (constant min), and 14 on alpha (constant 255).
        let ok = b3 <= max_b || b3 == 15 || (c == 3 && b3 == 14);
        if !ok {
            return None;
        }
    }

    // Check header fits before reading bc2.
    let bc2_bytes = bc3.iter().filter(|&&b| b < 14).count();
    if raw.len() < 2 + bc2_bytes {
        return None;
    }

    let mut bc2 = [[0u8; 4]; 4];
    let mut bl = [[0u8; 4]; 4];
    let mut total_bits = 16usize;
    for c in 0..4 {
        let b3 = bc3[c];
        if b3 < 14 {
            total_bits += 8 + usize::from(YTR_WIDTHS[c]) + quad_bits(b3);
            for q in 0..4 {
                let code = br.read(2) as u8;
                bc2[c][q] = code;
                let w = match code {
                    0 => b3,
                    1 => b3 + 1,
                    2 => b3.saturating_sub(2),
                    3 => b3.saturating_sub(1),
                    _ => unreachable!(),
                };
                if w > YTR_WIDTHS[c] {
                    return None;
                }
                bl[c][q] = w;
                total_bits += quad_bits(w);
            }
        } else if b3 == 15 {
            total_bits += usize::from(YTR_WIDTHS[c]);
        }
    }

    // Exact byte-length invariant guarantees we never mis-parse an unknown mode.
    if total_bits.div_ceil(8) != raw.len() {
        return None;
    }

    let mut min3 = [0u32; 4];
    for c in 0..4 {
        min3[c] = if bc3[c] == 14 {
            255
        } else {
            br.read(YTR_WIDTHS[c])
        };
    }

    let mut min2 = [[0u32; 4]; 4];
    for c in 0..4 {
        if bc3[c] < 14 {
            let ds = br.read_quad(bc3[c]);
            for q in 0..4 {
                min2[c][q] = min3[c] + ds[q];
            }
        } else {
            min2[c] = [min3[c]; 4];
        }
    }

    let mut ch = [[0u32; 16]; 4];
    for c in 0..4 {
        if bc3[c] >= 14 {
            ch[c].fill(min3[c]);
        }
    }
    for q in 0..4 {
        let qx = (q & 1) * 2;
        let qy = (q >> 1) * 2;
        for c in 0..4 {
            if bc3[c] >= 14 {
                continue;
            }
            let ds = br.read_quad(bl[c][q]);
            let base = min2[c][q];
            for (p, &d) in ds.iter().enumerate() {
                let px = qx + (p & 1);
                let py = qy + (p >> 1);
                ch[c][py * 4 + px] = base + d;
            }
        }
    }
    debug_assert_eq!(br.pos, total_bits);

    let mut out = [[0u8; 4]; 16];
    for i in 0..16 {
        let y = ch[0][i] as i32;
        let v = ch[1][i] as i32 - 256;
        let u = ch[2][i] as i32 - 256;
        let a = ch[3][i] as u8;
        let g = (y - ((u + v) >> 2)) as u8;
        let r = (v + i32::from(g)) as u8;
        let b = (u + i32::from(g)) as u8;
        out[i] = [r, g, b, a];
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_header_offset_matches_8x8_morton_order() {
        assert_eq!(tiled_header_offset(0, 0, 5), 0);
        assert_eq!(tiled_header_offset(1, 0, 5), 16);
        assert_eq!(tiled_header_offset(0, 1, 5), 32);
        assert_eq!(tiled_header_offset(1, 1, 5), 48);
        assert_eq!(tiled_header_offset(8, 0, 5), 64 * 16);
        assert_eq!(tiled_header_offset(0, 8, 5), 5 * 64 * 16);
        // Real hardware spot check: SB(5,6) in 640x480 (tiles_x=5) is hdr 57.
        assert_eq!(tiled_header_offset(5, 6, 5), 57 * 16);
    }

    #[test]
    fn decodes_solid_color_and_hardware_stamp_superblocks() {
        let layout = afbc_tiled_layout([640, 480], 4).unwrap();
        let mut bo = vec![0u8; layout.total_bytes as usize];
        // SB(0,0): real Mali-G31 8x8 stamp (59,174,53,255) + sky (104,138,170,255)
        let w0 = layout.body_offset;
        bo[0..4].copy_from_slice(&w0.to_le_bytes());
        bo[4..8].copy_from_slice(&0x0600_0006u32.to_le_bytes());
        bo[w0 as usize..w0 as usize + 12].copy_from_slice(&[
            0xff, 0xef, 0x73, 0x8d, 0x0e, 0x01, 0xff, 0xef, 0x89, 0xde, 0x40, 0x02,
        ]);
        // SB(1,0): solid sky (104,138,170,255) = 0xffaa8a68 in w2
        let h1 = tiled_header_offset(1, 0, layout.row_stride / 8) as usize;
        bo[h1 + 8..h1 + 12].copy_from_slice(&0xffaa_8a68u32.to_le_bytes());

        // 8x8 stamp readback at (0,0)
        let (bytes, stride) =
            try_read_rect_with([640, 480], bo.len() as u64, [0, 0, 8, 8], |at, dst| {
                dst.copy_from_slice(&bo[at as usize..at as usize + dst.len()]);
                Ok(())
            })
            .unwrap()
            .unwrap();
        assert_eq!(stride, 32);
        for &px in bytes.as_chunks::<4>().0 {
            assert_eq!(px, [59, 174, 53, 255]);
        }

        // Cross-superblock 4x2 rect [14, 0, 4, 2] straddling SB(0,0) and SB(1,0)
        let (cross, cstride) =
            try_read_rect_with([640, 480], bo.len() as u64, [14, 0, 4, 2], |at, dst| {
                dst.copy_from_slice(&bo[at as usize..at as usize + dst.len()]);
                Ok(())
            })
            .unwrap()
            .unwrap();
        assert_eq!(cstride, 16);
        for &px in cross.as_chunks::<4>().0 {
            assert_eq!(px, [104, 138, 170, 255]);
        }
    }

    #[test]
    fn decodes_real_hardware_hierarchical_subblocks_bit_exact() {
        // Real Mali-G31 SB(5,6) i=0 (s=44, bc3=(6,7,6,14), 2-color vertical edge)
        let raw_i0: [u8; 44] = [
            0x76, 0xe6, 0x88, 0x99, 0x88, 0x66, 0xde, 0xe0, 0xd1, 0x02, 0x28, 0x00, 0x00, 0x00,
            0x00, 0x68, 0x69, 0x01, 0x34, 0x60, 0xc0, 0x30, 0x00, 0xa0, 0x05, 0x00, 0x00, 0x00,
            0x00, 0x00, 0xb4, 0x00, 0x1a, 0x30, 0x60, 0x18, 0x00, 0xd0, 0x02, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ];
        let dec = decode_compressed_subblock_ytr(&raw_i0).unwrap();
        let tri = [204, 74, 58, 255];
        let sky = [104, 138, 170, 255];
        for py in 0..4 {
            assert_eq!(dec[py * 4], tri);
            assert_eq!(dec[py * 4 + 1], sky);
            assert_eq!(dec[py * 4 + 2], sky);
            assert_eq!(dec[py * 4 + 3], sky);
        }

        // Real Mali-G31 SB(5,6) i=1 (s=7, bc3=(15,1,15,14), 1-bit min2 only)
        let raw_i1: [u8; 7] = [0x1f, 0xef, 0xff, 0x66, 0x81, 0xe1, 0x29];
        let dec1 = decode_compressed_subblock_ytr(&raw_i1).unwrap();
        assert_eq!(dec1[0], [203, 74, 58, 255]);
        assert_eq!(dec1[2], [204, 74, 58, 255]);
    }

    #[test]
    fn falls_back_safely_on_unsupported_modes_and_propagates_io_errors() {
        let layout = afbc_tiled_layout([640, 480], 4).unwrap();
        let mut bo = vec![0u8; layout.total_bytes as usize];
        let w0 = layout.body_offset;
        // Uncompressed subblock (s == 1) -> Ok(None) fallback
        bo[0..4].copy_from_slice(&w0.to_le_bytes());
        bo[4..8].copy_from_slice(&1u32.to_le_bytes());
        let res = try_read_rect_with([640, 480], bo.len() as u64, [0, 0, 8, 8], |at, dst| {
            dst.copy_from_slice(&bo[at as usize..at as usize + dst.len()]);
            Ok(())
        })
        .unwrap();
        assert!(res.is_none());

        // Large rect (> 4 superblocks) -> Ok(None) fallback
        let large = try_read_rect_with([640, 480], bo.len() as u64, [0, 0, 64, 64], |_, _| {
            panic!("large rect must not read BO");
        })
        .unwrap();
        assert!(large.is_none());

        // BO read error -> Err(io::Error), never silently swallowed
        let err = try_read_rect_with([640, 480], bo.len() as u64, [0, 0, 8, 8], |_, _| {
            Err(io::Error::other("read failed"))
        });
        assert!(err.is_err());
    }

    #[test]
    fn decodes_non_16_multiple_edge_superblocks() {
        for size in [[240, 136], [120, 68]] {
            let layout = afbc_tiled_layout(size, 4).unwrap();
            let mut bo = vec![0u8; layout.total_bytes as usize];
            let tiles_x = layout.row_stride / 8;
            let sx = (size[0] - 1) / 16;
            let sy = (size[1] - 1) / 16;
            let want_edge = [31u8, 127, 211, 255];
            let want_prev = [91u8, 43, 180, 255];
            for y in sy.saturating_sub(1)..=sy {
                let color = if y == sy { want_edge } else { want_prev };
                let hdr_off = tiled_header_offset(sx, y, tiles_x) as usize;
                bo[hdr_off + 8..hdr_off + 12].copy_from_slice(&color);
            }
            // Read an 8x8 rect ending at the exact non-16-aligned bottom-right corner.
            let rect = [size[0] - 8, size[1] - 8, 8, 8];
            let (bytes, stride) = try_read_rect_with(size, bo.len() as u64, rect, |at, dst| {
                dst.copy_from_slice(&bo[at as usize..at as usize + dst.len()]);
                Ok(())
            })
            .unwrap()
            .unwrap();
            assert_eq!(stride, 32);
            for dy in 0..8u32 {
                let want = if (rect[1] + dy) / 16 == sy {
                    want_edge
                } else {
                    want_prev
                };
                for dx in 0..8u32 {
                    let off = (dy * stride + dx * 4) as usize;
                    assert_eq!(&bytes[off..off + 4], &want);
                }
            }
        }
    }
}
