//! G31 v7 tile and sample layout. These calculations concern tile memory
//! only; they do not establish support for any particular API format.
use crate::Error;

pub const MAX_COLORS: usize = 8;
pub const TILE_PLANE_BYTES: u32 = 8192;

/// Native sample patterns used by this backend. Bifrost does not have a
/// programmable rotated 2x pattern. Never silently round sample counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Samples {
    One = 1,
    Four = 4,
    Eight = 8,
    Sixteen = 16,
}

impl TryFrom<u32> for Samples {
    type Error = Error;
    fn try_from(value: u32) -> Result<Self, Error> {
        match value {
            1 => Ok(Self::One),
            4 => Ok(Self::Four),
            8 => Ok(Self::Eight),
            16 => Ok(Self::Sixteen),
            _ => Err(Error::InvalidSamples),
        }
    }
}

impl Samples {
    pub const fn pattern(self) -> u32 {
        match self {
            Self::One => 0,
            Self::Four => 2,
            Self::Eight => 3,
            Self::Sixteen => 4,
        }
    }

    const fn positions(self) -> &'static [(u32, u32)] {
        // Standard locations in 1/16 px units, measured from the corner.
        match self {
            Self::One => &[(8, 8)],
            Self::Four => &[(6, 2), (14, 6), (2, 10), (10, 14)],
            Self::Eight => &[
                (9, 5),
                (7, 11),
                (13, 9),
                (5, 3),
                (3, 13),
                (1, 7),
                (11, 15),
                (15, 1),
            ],
            Self::Sixteen => &[
                (9, 9),
                (7, 5),
                (5, 10),
                (12, 7),
                (3, 6),
                (10, 13),
                (13, 11),
                (11, 3),
                (6, 14),
                (8, 1),
                (4, 2),
                (2, 12),
                (0, 8),
                (15, 4),
                (14, 15),
                (1, 0),
            ],
        }
    }

    const fn build_locations(positions: &[(u32, u32)]) -> [u8; 256] {
        let mut lut = [0u8; 256];
        let mut i = 0;
        while i < positions.len() {
            let (x, y) = positions[i];
            let v = ((x << 4) | (y << 20)).to_le_bytes();
            let off = i * 4;
            lut[off] = v[0];
            lut[off + 1] = v[1];
            lut[off + 2] = v[2];
            lut[off + 3] = v[3];
            i += 1;
        }
        let c = 0x0080_0080u32.to_le_bytes();
        lut[128] = c[0];
        lut[129] = c[1];
        lut[130] = c[2];
        lut[131] = c[3];
        lut
    }

    /// Physical sample location in the pixel, measured from the storage
    /// origin. A top-down window system must invert Y for GL queries.
    pub fn position(self, index: u32) -> Option<[f32; 2]> {
        self.positions()
            .get(index as usize)
            .map(|&(x, y)| [x as f32 / 16., y as f32 / 16.])
    }

    /// Precomputed 8.8 fixed-point sample location table.
    pub const fn locations_ref(self) -> &'static [u8; 256] {
        const ONE: [u8; 256] = Samples::build_locations(Samples::One.positions());
        const FOUR: [u8; 256] = Samples::build_locations(Samples::Four.positions());
        const EIGHT: [u8; 256] = Samples::build_locations(Samples::Eight.positions());
        const SIXTEEN: [u8; 256] = Samples::build_locations(Samples::Sixteen.positions());
        match self {
            Self::One => &ONE,
            Self::Four => &FOUR,
            Self::Eight => &EIGHT,
            Self::Sixteen => &SIXTEEN,
        }
    }

    /// 8.8 fixed-point coordinates in pixel space. Index 32 stores the
    /// origin used for centroid/offset calculations. The same table can
    /// be bound by a shader implementing gl_SamplePosition.
    pub fn locations(self) -> [u8; 256] {
        *self.locations_ref()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileLayout {
    pub width: u32,
    pub height: u32,
    pub color_bytes: u32,
    pub depth_bytes: u32,
    /// Byte offset in tile storage for each render target. Only entries
    /// corresponding to input slots have meaning.
    pub offset: [u32; MAX_COLORS],
    pub pipelined: bool,
}

impl TileLayout {
    /// Each entry is the hardware's internal bytes/sample, zero for a hole.
    /// Blendable normalized colors use 4, including packed RGB565. Raw
    /// formats are rounded up individually to a power of two.
    pub fn select(internal: &[u8], samples: Samples) -> Result<Self, Error> {
        if internal.len() > MAX_COLORS
            || internal
                .iter()
                .any(|n| !matches!(n, 0 | 1 | 2 | 4 | 8 | 16))
        {
            return Err(Error::InvalidTarget);
        }
        let samples = samples as u32;
        let color_per_pixel = internal.iter().map(|&n| u32::from(n)).sum::<u32>() * samples;
        let pitch = if color_per_pixel == 0 {
            0
        } else {
            color_per_pixel.next_power_of_two()
        };
        for budget in [TILE_PLANE_BYTES / 2, TILE_PLANE_BYTES] {
            for (width, height) in [(16, 16), (16, 8), (8, 8), (8, 4), (4, 4)] {
                let area = width * height;
                // Depth and stencil always consume one 32-bit depth slot
                // per sample even for a pass without a Z attachment.
                let depth_bytes = area * 4 * samples;
                let color_bytes = (area * color_per_pixel).next_multiple_of(1024);
                if area * pitch > budget || color_bytes > budget || depth_bytes > budget {
                    continue;
                }
                let mut offset = [0; MAX_COLORS];
                let mut cursor = 0;
                for (i, &bytes) in internal.iter().enumerate() {
                    offset[i] = cursor;
                    cursor += u32::from(bytes) * area * samples;
                }
                return Ok(Self {
                    width,
                    height,
                    color_bytes,
                    depth_bytes,
                    offset,
                    pipelined: budget < TILE_PLANE_BYTES,
                });
            }
        }
        Err(Error::TileOverflow)
    }

    pub(crate) fn fb_word(&self, rt_count: u32, samples: Samples) -> u32 {
        // Minus-180-out/0-in for 16x edge samples; opposite otherwise.
        let tie = if samples == Samples::Sixteen { 3 } else { 2 };
        (samples as u32).ilog2()
            | samples.pattern() << 3
            | tie << 6
            | (self.width * self.height).ilog2() << 9
            | (rt_count - 1) << 19
            | (self.color_bytes / 1024) << 24
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn const_locations_ref_matches_sample_positions() {
        for samples in [
            Samples::One,
            Samples::Four,
            Samples::Eight,
            Samples::Sixteen,
        ] {
            let mut expected = [0u8; 256];
            for (i, &(x, y)) in samples.positions().iter().enumerate() {
                crate::word(&mut expected, i * 4, (x << 4) | (y << 20));
            }
            crate::word(&mut expected, 128, 0x0080_0080);
            assert_eq!(samples.locations_ref(), &expected);
            assert_eq!(samples.locations(), expected);
        }
    }
}
