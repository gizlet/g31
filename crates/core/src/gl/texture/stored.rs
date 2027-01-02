//! The texels of a level in the memory of the program.
//!
//! Those of a level that glGenerateMipmap makes come into being once somebody asks for them.
//! Often nobody does, as the GPU makes the levels of large textures itself.
use super::*;
use std::ops::{Deref, DerefMut};
use std::sync::OnceLock;

pub(super) struct Stored {
    made: OnceLock<Vec<u8>>,
    /// The level above, as long as there is nothing else.
    above: Mutex<Option<Arc<Level>>>,
    bytes: usize,
    /// The type that all of them had in the memory of the program, if it is one with all channels
    /// in a word.
    packed: Option<u32>,
}

impl Stored {
    /// The averages of what `level` has, which are so many bytes.
    pub fn below(level: &Arc<Level>, bytes: usize) -> Self {
        Self {
            made: OnceLock::new(),
            above: Mutex::new(Some(level.clone())),
            bytes,
            packed: None,
        }
    }

    /// The level of whose texels they are the averages, if nobody has asked for them yet.
    pub fn above(&self) -> Option<Arc<Level>> {
        match self.made.get() {
            Some(_) => None,
            None => lock(&self.above).clone(),
        }
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    /// All of them have just come from texels of this type, if it is such a one.
    pub fn came_as(&mut self, packed: Option<u32>) {
        self.packed = packed;
    }

    /// The type that they came as, if nothing else has changed them.
    pub fn packed(&self) -> Option<u32> {
        self.packed
    }

    fn made(&self) -> &[u8] {
        self.made.get_or_init(|| {
            let above = lock(&self.above).take();
            above.map_or_else(Vec::new, |level| averages(&level))
        })
    }
}

impl From<Vec<u8>> for Stored {
    fn from(made: Vec<u8>) -> Self {
        Self {
            bytes: made.len(),
            made: made.into(),
            above: Mutex::new(None),
            packed: None,
        }
    }
}

impl Deref for Stored {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.made()
    }
}

impl DerefMut for Stored {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.made();
        self.packed = None;
        self.made.get_mut().map_or(&mut [], Vec::as_mut_slice)
    }
}

impl<T: AsRef<[u8]> + ?Sized> PartialEq<T> for Stored {
    fn eq(&self, other: &T) -> bool {
        **self == *other.as_ref()
    }
}

#[cfg(test)]
impl std::fmt::Debug for Stored {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (**self).fmt(f)
    }
}

/// The RGBA8 texels of the next level, in linear light. Each of them is the average of the part
/// of the picture that it covers.
fn averages(level: &Level) -> Vec<u8> {
    let Source::Owned(pixels) = &level.source else {
        return Vec::new();
    };
    let pixels = &pixels.bytes[..];
    let [w, h] = level.size.map(|n| n as usize);
    let [nw, nh] = mip_extent(level.size, 1).map(|n| n as usize);
    let mut out = vec![0; 4 * nw * nh];
    let transfer = level.srgb().then(|| &*srgb::DECODE);
    let texels = out.as_chunks_mut::<4>().0;
    if w == nw * 2 && h == nh * 2 {
        let rows = texels.chunks_exact_mut(nw).zip(pixels.chunks_exact(8 * w));
        for (out, rows) in rows {
            let (above, below) = rows.split_at(4 * w);
            match transfer {
                Some(linear) => srgb::halve(linear, above, below, out),
                None => convert::halve(above, below, out.as_flattened_mut()),
            }
        }
    } else {
        let total = (w * h) as u64;
        for (at, texel) in texels.iter_mut().enumerate() {
            let (x0, y0) = (at % nw * w, at / nw * h);
            let (x1, y1) = (x0 + w, y0 + h);
            let mut sum = [0u64; 4];
            for py in y0 / nh..y1.div_ceil(nh) {
                let wy = y1.min((py + 1) * nh) - y0.max(py * nh);
                for px in x0 / nw..x1.div_ceil(nw) {
                    let wx = x1.min((px + 1) * nw) - x0.max(px * nw);
                    let from = (py * w + px) * 4;
                    for (channel, sum) in sum.iter_mut().enumerate() {
                        let value = pixels[from + channel];
                        let linear = match transfer {
                            Some(linear) if channel < 3 => linear[value as usize],
                            _ => u32::from(value),
                        };
                        *sum += u64::from(linear) * (wy * wx) as u64;
                    }
                }
            }
            for (channel, (to, sum)) in texel.iter_mut().zip(sum).enumerate() {
                *to = match transfer {
                    Some(_) if channel < 3 => srgb::encode(sum, total),
                    _ => ((sum + total / 2) / total) as u8,
                };
            }
        }
    }
    convert::round(level.internal, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level(internal: u32, size: [u32; 2]) -> Arc<Level> {
        let budget = Arc::default();
        let mut pixels = Pixels::new(&budget, size).unwrap();
        for (i, byte) in pixels.bytes.iter_mut().enumerate() {
            *byte = (i as u32).wrapping_mul(0x9e37_79b9).rotate_left(9) as u8;
        }
        Arc::new(Level::new(size, internal, Source::Owned(pixels)))
    }

    fn texels(level: &Level) -> &Stored {
        match &level.source {
            Source::Owned(pixels) => &pixels.bytes,
            _ => unreachable!(),
        }
    }

    /// Nobody has asked for them, so that the GPU can make them as well.
    #[test]
    fn levels_come_into_being_when_somebody_looks_at_them() {
        let base = level(RGBA8, [16, 8]);
        let next = shrink(&base).unwrap();
        let last = shrink(&next).unwrap();
        let above = |level: &Level| texels(level).above();
        assert!(above(&base).is_none());
        assert!(Arc::ptr_eq(&above(&next).unwrap(), &base));
        assert!(Arc::ptr_eq(&above(&last).unwrap(), &next));
        assert_eq!(
            [&next, &last].map(|l| texels(l).len()),
            [8 * 4 * 4, 4 * 2 * 4]
        );
        assert!(above(&next).is_some());
        // One look makes all that are between.
        let found = texels(&last)[0];
        assert!(above(&next).is_none() && above(&last).is_none());
        let of = |level: &Level, x: usize, y: usize| {
            u32::from(texels(level)[4 * (y * level.size[0] as usize + x)])
        };
        let average = |level: &Level, x: usize, y: usize| {
            let four = [(0, 0), (1, 0), (0, 1), (1, 1)];
            let sum: u32 = four.iter().map(|(u, v)| of(level, x + u, y + v)).sum();
            (sum + 2) / 4
        };
        assert_eq!(u32::from(found), average(&next, 0, 0));
        assert_eq!(of(&next, 7, 3), average(&base, 14, 6));
    }

    #[test]
    fn a_change_is_no_longer_of_the_type_before() {
        let mut texels = Stored::from(vec![0; 16]);
        texels.came_as(Some(UNSIGNED_SHORT_5_6_5));
        assert_eq!(
            (texels.packed(), texels[3]),
            (Some(UNSIGNED_SHORT_5_6_5), 0)
        );
        texels[3] = 9;
        assert_eq!((texels.packed(), texels[3]), (None, 9));
    }

    /// Each texel has the share of the picture that it covers, in linear light.
    #[test]
    fn all_shapes_have_averages() {
        for internal in [RGBA8, SRGB8_ALPHA8] {
            for size in [[7, 1], [1, 6], [5, 3], [2, 2], [12, 1]] {
                let base = level(internal, size);
                let next = shrink(&base).unwrap();
                let [w, h] = size.map(f64::from);
                let [nw, nh] = next.size.map(f64::from);
                let light = |v: u8, k: usize| match k {
                    0..3 if internal == SRGB8_ALPHA8 => f64::from(srgb::DECODE[usize::from(v)]),
                    _ => f64::from(v),
                };
                for (at, found) in texels(&next).as_chunks::<4>().0.iter().enumerate() {
                    let [x, y] = [at % next.size[0] as usize, at / next.size[0] as usize];
                    for (k, &found) in found.iter().enumerate() {
                        let (mut sum, mut area) = (0., 0.);
                        for (i, texel) in texels(&base).as_chunks::<4>().0.iter().enumerate() {
                            let [u, v] = [i % size[0] as usize, i / size[0] as usize];
                            let part = |at: usize, n: f64, from: usize, all: f64| {
                                let (from, at) = (from as f64, at as f64);
                                let end = ((from + 1.) / all).min((at + 1.) / n);
                                (end - (from / all).max(at / n)).max(0.)
                            };
                            let share = part(x, nw, u, w) * part(y, nh, v, h);
                            sum += share * light(texel[k], k);
                            area += share;
                        }
                        let near = [found.saturating_sub(1), found.saturating_add(1)];
                        let [low, high] = near.map(|v| light(v, k));
                        let mean = sum / area;
                        assert!(
                            (low..=high).contains(&mean) || found == 255 && mean > low,
                            "{internal:x} {size:?}: texel {at}, channel {k}"
                        );
                    }
                }
            }
        }
    }

    /// The GPU gets them in the format that the program has asked for.
    #[test]
    fn levels_have_only_colors_of_their_format() {
        for (internal, packing) in [(RGB565, Packing::RGB565), (RGB5_A1, Packing::RGB5A1)] {
            let base = level(internal, [32, 32]);
            let next = shrink(&base).unwrap();
            let opaque: Vec<u8> = texels(&next)
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|&[r, g, b, a]| [r, g, b, if internal == RGB565 { 255 } else { a }])
                .collect();
            assert!(packing.fits(&opaque), "{internal:x}");
            assert!(!packing.fits(texels(&base)));
        }
    }
}
