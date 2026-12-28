//! Desktop pixel uploads into RGTC images. Raw block uploads never take
//! this conversion path. A subimage re-encodes only the affected blocks.
use super::*;

fn convert(data: &mut Pixels, spec: Spec, signed: bool) {
    if spec.signed() == signed {
        return;
    }
    for pixel in data.bytes.as_chunks_mut::<4>().0 {
        for v in &mut pixel[..spec.channels() as usize] {
            *v = if signed {
                ((u32::from((*v as i8).max(0) as u8) * 255 + 63) / 127) as u8
            } else {
                ((u32::from(*v) * 127 + 127) / 255) as u8
            };
        }
    }
}
pub(in crate::gl::texture) fn encode(
    data: &mut Pixels,
    spec: Spec,
    size: [u32; 2],
    signed: bool,
) -> Result<Pixels> {
    convert(data, spec, signed);
    let mut raw = Pixels::allocate(&data.budget, spec.bytes(size)?)?;
    if !raw.bytes.is_empty() {
        g31_blocks::encode_rgtc(spec.format, size, &data.bytes, &mut raw.bytes)
            .map_err(|_| INVALID_OPERATION)?;
    }
    Ok(raw)
}
pub(in crate::gl::texture) fn validate(full: [u32; 2], at: [u32; 2], size: [u32; 2]) -> Result<()> {
    for i in 0..2 {
        let end = at[i]
            .checked_add(size[i])
            .filter(|&n| n <= full[i])
            .ok_or(INVALID_VALUE)?;
        if !at[i].is_multiple_of(4)
            || (at != [0, 0] && !size[i].is_multiple_of(4) && end != full[i])
        {
            return Err(INVALID_OPERATION);
        }
    }
    Ok(())
}
type Texel = [i32; 2];

/// A checked view of tightly packed 4x4 BC4/BC5 blocks. Keep UNORM16
/// and SNORM16 values through filtering, including negative channels.
struct Image<'a> {
    data: &'a Pixels,
    spec: Spec,
    size: [usize; 2],
    columns: usize,
    block_bytes: usize,
}
impl<'a> Image<'a> {
    fn new(level: &'a Level) -> Result<Self> {
        let Source::Blocks(data) = &level.source else {
            return Err(INVALID_OPERATION);
        };
        let spec = level.block().ok_or(INVALID_OPERATION)?;
        if !matches!(
            spec.format,
            BlockFormat::Bc4 | BlockFormat::Bc4Snorm | BlockFormat::Bc5 | BlockFormat::Bc5Snorm
        ) || level.size.iter().any(|n| !(1..=16384).contains(n))
            || data.bytes.len() != spec.bytes(level.size)?
        {
            return Err(INVALID_OPERATION);
        }
        let size = level.size.map(|n| n as usize);
        Ok(Self {
            data,
            spec,
            size,
            columns: size[0].div_ceil(4),
            block_bytes: spec.format.block_bytes() as usize,
        })
    }

    fn decode(&self, bx: usize, by: usize) -> Result<[Texel; 16]> {
        let start = (by * self.columns + bx) * self.block_bytes;
        let src = self
            .data
            .bytes
            .get(start..start + self.block_bytes)
            .ok_or(INVALID_OPERATION)?;
        let channels = self.spec.channels() as usize;
        let mut raw = [0u8; 64];
        let dst = &mut raw[..32 * channels];
        g31_blocks::decode(self.spec.format, false, [4, 4], src, dst)
            .map_err(|_| INVALID_OPERATION)?;
        let mut texels = [[0; 2]; 16];
        for (v, p) in texels.iter_mut().zip(dst.chunks_exact(channels * 2)) {
            for (c, &word) in v.iter_mut().zip(p.as_chunks::<2>().0) {
                *c = if self.spec.signed() {
                    i16::from_le_bytes(word).into()
                } else {
                    u16::from_le_bytes(word).into()
                };
            }
        }
        Ok(texels)
    }

    /// Quantize only once, after area weighting. The largest numerator
    /// is at most 16384² × 65535 × 255, well within a signed 64-bit word.
    fn byte(&self, sum: i64, area: i64) -> u8 {
        let (range, scale) = if self.spec.signed() {
            (32767, 127)
        } else {
            (65535, 255)
        };
        let denom = range * area;
        (sum.signum() * ((sum.abs() * scale + denom / 2) / denom)) as u8
    }

    /// The only heap allocation here is the final, budgeted block stream.
    fn encode_tiles(
        &self,
        size: [u32; 2],
        mut produce: impl FnMut([usize; 2], &mut [u8; 64]) -> Result<()>,
    ) -> Result<Pixels> {
        let mut raw = Pixels::allocate(&self.data.budget, self.spec.bytes(size)?)?;
        let cols = (size[0] as usize).div_ceil(4);
        for (i, target) in raw.bytes.chunks_exact_mut(self.block_bytes).enumerate() {
            let mut rgba = [0u8; 64];
            produce([i % cols * 4, i / cols * 4], &mut rgba)?;
            g31_blocks::encode_rgtc(self.spec.format, [4, 4], &rgba, target)
                .map_err(|_| INVALID_OPERATION)?;
        }
        Ok(raw)
    }

    /// A 4x4 destination tile covers at most 9x9 source texels. For odd
    /// widths W=2N+1, floor(x*W/N)=2x for every output x<N, with one
    /// extra source column at the far end. The same applies vertically.
    fn mip_tile(&self, [x, y]: [usize; 2], next: [usize; 2], out: &mut [u8; 64]) -> Result<()> {
        let [w, h] = self.size;
        let [nw, nh] = next;
        let mut window = [[[0; 2]; 9]; 9];
        let cols = (w - 2 * x).min(8 + w % 2);
        let rows = (h - 2 * y).min(8 + h % 2);
        for by in 0..rows.div_ceil(4) {
            for bx in 0..cols.div_ceil(4) {
                let tile = self.decode(x / 2 + bx, y / 2 + by)?;
                let count = (cols - bx * 4).min(4);
                for row in 0..(rows - by * 4).min(4) {
                    window[by * 4 + row][bx * 4..bx * 4 + count]
                        .copy_from_slice(&tile[row * 4..row * 4 + count]);
                }
            }
        }
        for (i, pixel) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            // Replicate the last valid texel at a partial output block.
            let x0 = (x + i % 4).min(nw - 1) * w;
            let y0 = (y + i / 4).min(nh - 1) * h;
            let mut sum = [0i64; 2];
            for iy in y0 / nh..(y0 + h).div_ceil(nh) {
                let wy = (y0 + h).min((iy + 1) * nh) - y0.max(iy * nh);
                for ix in x0 / nw..(x0 + w).div_ceil(nw) {
                    let wx = (x0 + w).min((ix + 1) * nw) - x0.max(ix * nw);
                    let value = window[iy - 2 * y][ix - 2 * x];
                    for c in 0..2 {
                        sum[c] += i64::from(value[c]) * (wx * wy) as i64;
                    }
                }
            }
            for c in 0..2 {
                pixel[c] = self.byte(sum[c], (w * h) as i64);
            }
        }
        Ok(())
    }
}

pub(in crate::gl::texture) fn update(
    old: &mut Arc<Level>,
    at: [u32; 2],
    size: [u32; 2],
    mut data: Pixels,
    signed: bool,
) -> Result<()> {
    validate(old.size, at, size)?;
    if size.contains(&0) {
        return Ok(());
    }
    let image = Image::new(old)?;
    let [w, h] = size.map(|n| n as usize);
    if data.bytes.len() != 4 * w * h {
        return Err(INVALID_VALUE);
    }
    let region = std::array::from_fn(|i| size[i].next_multiple_of(4).min(old.size[i] - at[i]));
    let compressed = if region == size {
        encode(&mut data, image.spec, size, signed)?
    } else {
        convert(&mut data, image.spec, signed);
        let [rw, rh] = region.map(|n| n as usize);
        image.encode_tiles(region, |[x, y], tile| {
            // Only a partially replaced block needs an old value. No
            // whole-level decode or enlarged uncompressed image is needed.
            let partial = (x + 4).min(rw) > w || (y + 4).min(rh) > h;
            let previous = partial
                .then(|| image.decode((at[0] as usize + x) / 4, (at[1] as usize + y) / 4))
                .transpose()?;
            for (i, pixel) in tile.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let px = (x + i % 4).min(rw - 1);
                let py = (y + i / 4).min(rh - 1);
                if px < w && py < h {
                    let start = 4 * (py * w + px);
                    pixel.copy_from_slice(&data.bytes[start..start + 4]);
                } else {
                    let v = previous.as_ref().ok_or(INVALID_OPERATION)?[(py - y) * 4 + px - x];
                    for c in 0..2 {
                        pixel[c] = image.byte(v[c].into(), 1);
                    }
                }
            }
            Ok(())
        })?
    };
    drop(data);
    Patch {
        target: TARGET,
        i: 0,
        internal: old.internal,
        at,
        size: region,
    }
    .replace(old, &compressed.bytes)
}

pub(in crate::gl::texture) fn mip(source: &Level) -> Result<Arc<Level>> {
    let image = Image::new(source)?;
    let next = mip_extent(source.size, 1);
    let raw = image.encode_tiles(next, |at, out| {
        image.mip_tile(at, next.map(|n| n as usize), out)
    })?;
    Ok(Arc::new(Level::new(
        next,
        source.internal,
        Source::Blocks(raw),
    )))
}

#[cfg(test)]
mod tests;
