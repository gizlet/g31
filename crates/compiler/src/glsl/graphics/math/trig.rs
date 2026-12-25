use super::*;

impl Reader<'_> {
    /// Bifrost uses the low six bits of an FP32 word as a phase in
    /// multiples of pi/32. The bias gives 1/16 spacing in quarter turns.
    /// Keep both reductions fused to preserve small residuals, including
    /// negative angles on either side of a table boundary.
    pub(super) fn trig(&mut self, x: usize, cosine: bool, line: usize) -> Result<usize> {
        use Expr::*;
        // Reduce modulo a turn before adding the bias. Without this
        // step, large arguments can change the bias's exponent. Two
        // terms for 1/tau retain low bits around full turns. Round a
        // second time to keep even very large finite inputs bounded.
        let reciprocal = std::f64::consts::TAU.recip();
        let hi = reciprocal as f32;
        let negative = self.literal(-hi, line)?;
        let q = self.p.push(FMul(x, negative), line)?;
        let q = self.p.push(RoundEven(q), line)?;
        let lo = self.literal((reciprocal - f64::from(hi)) as f32, line)?;
        let hi = self.literal(hi, line)?;
        let phase = self.p.push(Fma(x, hi, q), line)?;
        let phase = self.p.push(Fma(x, lo, phase), line)?;
        let whole = self.p.push(RoundEven(phase), line)?;
        let phase = self.p.push(FSub(phase, whole), line)?;
        let four = self.literal(4., line)?;
        let turns = self.p.push(FMul(phase, four), line)?;
        let bias = self.literal(f32::from_bits(0x49400000), line)?;
        let index = self.p.push(FAdd(turns, bias), line)?;
        let coarse = self.p.push(FSub(index, bias), line)?;
        let fraction = self.p.push(FSub(turns, coarse), line)?;
        let scale = self.literal(std::f32::consts::FRAC_PI_2, line)?;
        let e = self.p.push(FMul(fraction, scale), line)?;
        let base = self.p.push(
            if cosine {
                CosTable(index)
            } else {
                SinTable(index)
            },
            line,
        )?;
        let slope = self.p.push(
            if cosine {
                SinTable(index)
            } else {
                CosTable(index)
            },
            line,
        )?;

        // Fourth-order correction for a residual of at most pi/64.
        let square = self.p.push(FMul(e, e), line)?;
        let sign = if cosine { -1. } else { 1. };
        let cubic = self.literal(-sign / 6., line)?;
        let linear = self.literal(sign, line)?;
        let odd = self.p.push(Fma(square, cubic, linear), line)?;
        let odd = self.p.push(FMul(odd, e), line)?;
        let fourth = self.literal(1. / 24., line)?;
        let second = self.literal(-0.5, line)?;
        let even = self.p.push(Fma(square, fourth, second), line)?;
        let even = self.p.push(FMul(even, square), line)?;
        let value = self.p.push(Fma(even, base, base), line)?;
        let out = self.p.push(Fma(odd, slope, value), line)?;
        self.trig_ops.push((out, x, cosine));
        Ok(out)
    }

    /// Exact integral exponents avoid a logarithm at zero and require at
    /// most ten multiplies for any accepted power.
    pub(super) fn integer_power(&mut self, mut x: usize, y: usize, line: usize) -> Result<usize> {
        let bad = error(line, "pow requires a literal integer exponent in 0..64");
        let Expr::Literal(Type::F32, bits) = self.p.nodes[y] else {
            return Err(bad);
        };
        let exponent = f32::from_bits(bits);
        if !(0.0..=64.0).contains(&exponent) || exponent.fract() != 0. {
            return Err(bad);
        }
        let mut n = exponent as u32;
        if n == 0 {
            return self.literal(1., line);
        }
        let mut acc = None;
        loop {
            if n & 1 != 0 {
                acc = Some(match acc {
                    Some(a) => self.p.push(Expr::FMul(a, x), line)?,
                    None => x,
                });
            }
            n >>= 1;
            if n == 0 {
                return acc.ok_or(bad);
            }
            x = self.p.push(Expr::FMul(x, x), line)?;
        }
    }
}
