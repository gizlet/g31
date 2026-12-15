//! OpenGL ES 3.2 §15.1.5, tables 15.3 and 15.4. These equations consume
//! premultiplied colors. The intersection term in r4..6 already includes
//! both alpha factors. Keeping it in that domain avoids dividing by zero
//! at transparent pixels and preserves exact black and white endpoints.
use super::{ADD, Error, FMA_NOP, MUL, NEXT, SAT, Shader, ports};
use crate::blend::Advanced;

const SRC_A: u8 = 3;
const DST_A: u8 = 11;

impl Shader {
    fn product(&mut self, dst: u8, x: u8, y: u8) -> Result<(), Error> {
        self.fma(dst, &[x, y], MUL, None)
    }
    fn scale(&mut self, dst: u8, x: u8, k: f32) -> Result<(), Error> {
        self.fma(dst, &[x], MUL | (4 << 3), Some(k.to_bits()))
    }
    fn offset(&mut self, dst: u8, x: u8, k: f32) -> Result<(), Error> {
        self.fma(dst, &[x], ADD | (4 << 3), Some(k.to_bits()))
    }
    fn sum(&mut self, dst: u8, x: u8, y: u8) -> Result<(), Error> {
        self.fma(dst, &[x, y], ADD, None)
    }
    fn difference(&mut self, dst: u8, x: u8, y: u8) -> Result<(), Error> {
        self.fma(dst, &[x, y], ADD | (1 << 8), None)
    }
    fn min(&mut self, dst: u8, x: u8, y: u8) -> Result<(), Error> {
        self.add(dst, &[x, y], 0x10000)
    }
    fn max(&mut self, dst: u8, x: u8, y: u8) -> Result<(), Error> {
        self.add(dst, &[x, y], 0)
    }

    /// FRCP.f32 / FRSQ.f32. Floor the divisor at 2^-80, well below any
    /// nonzero RGBA8 coverage or distinguishable normalized color. This
    /// keeps the zero-numerator limit finite even on an unselected branch.
    fn inverse(&mut self, dst: u8, x: u8, sqrt: bool) -> Result<(), Error> {
        let (regs, arg) = ports(dst, &[x], true)?;
        self.emit(regs, FMA_NOP, arg | (4 << 3), NEXT, Some(0x1780_0000))?;
        self.add(dst, &[dst], if sqrt { 0x66100 } else { 0x66000 })
    }

    fn positive(&mut self, dst: u8, test: u8, yes: u8, no: u8) -> Result<(), Error> {
        // CSEL.f32.gt test, #0, yes, no. The fixed zero is FMA selector
        // 3, leaving port 2 available for the final alternative.
        let (regs, sel) = ports(dst, &[test, yes, no], false)?;
        let op = 0x2e1000 | (sel & 7) | (3 << 3) | ((sel & !7) << 3);
        self.emit(regs, op, super::ADD_NOP, NEXT, None)
    }

    /// In premultiplied coordinates, overlay can be written without a
    /// divide or a branch. Swap source and destination for hard light.
    fn overlay(&mut self, out: u8, p: u8, q: u8, a: u8, b: u8) -> Result<(), Error> {
        self.sum(12, q, q)?;
        self.min(13, 12, b)?;
        self.product(13, p, 13)?;
        self.difference(12, 12, b)?;
        self.literal(14, 0)?;
        self.max(12, 12, 14)?;
        self.difference(14, a, p)?;
        self.product(12, 12, 14)?;
        self.sum(out, 12, 13)
    }

    fn soft_light(&mut self, out: u8, p: u8, q: u8) -> Result<(), Error> {
        // d = q / Ad. For the light branch use the cubic correction up
        // through d = 1/4 and sqrt(d) - d thereafter.
        self.product(12, 6, q)?;
        self.scale(13, 12, 16.)?;
        self.offset(13, 13, -12.)?;
        self.product(13, 13, 12)?;
        self.offset(13, 13, 3.)?;
        self.product(13, 13, 12)?;
        self.inverse(14, 12, true)?;
        self.product(14, 14, 12)?;
        self.difference(14, 14, 12)?;
        self.offset(15, 12, -0.25)?;
        self.positive(7, 15, 14, 13)?;
        // The dark branch uses d(1-d). Both branches then add the same
        // signed multiple of the chosen correction to As*q.
        self.complement(14, 12)?;
        self.product(14, 14, 12)?;
        self.sum(15, p, p)?;
        self.difference(15, 15, SRC_A)?;
        self.positive(13, 15, 7, 14)?;
        self.product(13, 13, 15)?;
        self.product(13, 13, DST_A)?;
        self.product(12, q, SRC_A)?;
        self.sum(out, 12, 13)
    }

    fn component(&mut self, equation: Advanced, lane: u8) -> Result<(), Error> {
        use Advanced::*;
        let (p, q, out) = (lane, lane + 8, lane + 4);
        match equation {
            Multiply => self.product(out, p, q),
            Overlay => self.overlay(out, p, q, SRC_A, DST_A),
            HardLight => self.overlay(out, q, p, DST_A, SRC_A),
            SoftLight => self.soft_light(out, p, q),
            ColorDodge | ColorBurn => {
                // Dodge ratio As*q / (Ad*(As-p)). Burn uses the same
                // ratio with both colors complemented. Taking differences
                // before division keeps q=Ad exact in the Cs=0 burn case.
                if equation == ColorDodge {
                    self.mov(12, q)?;
                    self.difference(13, SRC_A, p)?;
                } else {
                    self.difference(12, DST_A, q)?;
                    self.mov(13, p)?;
                }
                self.product(12, 12, SRC_A)?;
                self.product(13, 13, DST_A)?;
                self.inverse(13, 13, false)?;
                self.product(12, 12, 13)?;
                self.normalized(12)?;
                if equation == ColorBurn {
                    self.complement(12, 12)?;
                }
                self.product(13, SRC_A, DST_A)?;
                self.product(out, 12, 13)
            }
            Screen | Exclusion | Darken | Lighten | Difference => {
                self.product(12, p, DST_A)?;
                self.product(13, q, SRC_A)?;
                match equation {
                    Darken => self.min(out, 12, 13),
                    Lighten => self.max(out, 12, 13),
                    Difference => {
                        self.difference(14, 12, 13)?;
                        self.difference(15, 13, 12)?;
                        self.max(out, 14, 15)
                    }
                    _ => {
                        self.sum(12, 12, 13)?;
                        self.product(13, p, q)?;
                        if equation == Exclusion {
                            self.sum(13, 13, 13)?;
                        }
                        self.difference(out, 12, 13)
                    }
                }
            }
            _ => Err(Error::InvalidTarget),
        }
    }

    // The three input lanes must be intact until all HSL outputs are
    // available. A masked input component can still affect other lanes.
    fn extrema(&mut self, base: u8) -> Result<(), Error> {
        self.min(12, base, base + 1)?;
        self.min(12, 12, base + 2)?;
        self.max(13, base, base + 1)?;
        self.max(13, 13, base + 2)
    }

    fn luminosity(&mut self, dst: u8, base: u8) -> Result<(), Error> {
        self.scale(dst, base, 0.30)?;
        self.scale(15, base + 1, 0.59)?;
        self.sum(dst, dst, 15)?;
        self.scale(15, base + 2, 0.11)?;
        self.sum(dst, dst, 15)
    }

    fn hsl(&mut self, equation: Advanced) -> Result<(), Error> {
        use Advanced::*;
        // r7 is the requested luminance scaled by overlap As*Ad.
        let light = if equation == HslLuminosity { 0 } else { 8 };
        self.luminosity(7, light)?;
        self.product(7, 7, 11 - light)?;
        let base = if matches!(equation, HslHue | HslColor) {
            0
        } else {
            8
        };
        let other = 8 - base;
        if matches!(equation, HslHue | HslSaturation) {
            // Work out saturation in the original domain. Computing
            // max-min after rescaling can collapse two adjacent floats.
            self.extrema(other)?;
            self.difference(14, 13, 12)?;
            self.product(14, 14, base + 3)?;
            self.extrema(base)?;
            self.difference(13, 13, 12)?;
            // Even an extremely dim color can supply a fully saturated
            // hue. Scale numerator and denominator by the same exact
            // power of two before applying the guarded reciprocal.
            const BOOST: f32 = f32::from_bits((127 + 80) << 23);
            self.scale(13, 13, BOOST)?;
            self.inverse(13, 13, false)?;
            self.product(14, 14, 13)?;
            for i in 0..3 {
                self.difference(4 + i, base + i, 12)?;
                self.scale(4 + i, 4 + i, BOOST)?;
                self.product(4 + i, 4 + i, 14)?;
            }
        } else {
            for i in 0..3 {
                self.product(4 + i, base + i, other + 3)?;
            }
        }
        // SetLum and ClipColor in the overlap domain. Center the color
        // around zero. Its most negative and most positive deviations
        // bound the scale that fits between 0 and As*Ad at luminance r7.
        self.luminosity(12, 4)?;
        for i in 4..7 {
            self.difference(i, i, 12)?;
        }
        self.extrema(4)?;
        self.literal(15, 0)?;
        self.difference(12, 15, 12)?;
        self.inverse(12, 12, false)?;
        self.product(12, 12, 7)?;
        self.normalized(12)?;
        self.product(14, SRC_A, DST_A)?;
        self.difference(14, 14, 7)?;
        self.inverse(13, 13, false)?;
        self.product(13, 13, 14)?;
        self.normalized(13)?;
        self.min(12, 12, 13)?;
        for i in 4..7 {
            self.product(i, i, 12)?;
            self.sum(i, i, 7)?;
        }
        Ok(())
    }

    pub(super) fn advanced(&mut self, equation: Advanced, mask: u8) -> Result<(), Error> {
        use Advanced::*;
        if mask & 7 != 0 {
            match equation {
                HslHue | HslSaturation | HslColor | HslLuminosity => self.hsl(equation)?,
                _ => {
                    if equation == SoftLight {
                        // Share 1/Ad across RGB. The last channel reuses
                        // r6 for its result only after reading it.
                        self.inverse(6, DST_A, false)?;
                    }
                    for lane in 0..3 {
                        if mask & (1 << lane) != 0 {
                            self.component(equation, lane)?;
                        }
                    }
                }
            }
        }
        self.complement(12, SRC_A)?;
        self.complement(13, DST_A)?;
        for lane in 0..4 {
            if mask & (1 << lane) == 0 {
                self.mov(lane, 8 + lane)?;
                continue;
            }
            // Add the two non-overlapping contributions. The alpha
            // channel uses the union of source and destination coverage.
            self.product(14, 8 + lane, 12)?;
            if lane != 3 {
                self.product(15, lane, 13)?;
                self.sum(lane, 15, 4 + lane)?;
            }
            self.fma(lane, &[lane, 14], ADD | SAT, None)?;
        }
        Ok(())
    }
}
