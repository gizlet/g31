//! Reuse an exact signed remainder for small constant shifts of the same
//! dividend. Apply this only to the compiler's complete two-step lowering.
use super::super::buffer::corrected_const_scales;
use super::{Builder, Expr, Type};
use g31_bifrost::isa::FloatCmp;

impl Builder {
    fn existing(&self, e: Expr) -> Option<usize> {
        self.gvn.get(&self.canonical(e)).copied()
    }

    // Recognize both complete stages of the signed remainder emitted by
    // corrected_const_divmod. Require all conversions and constants exactly.
    fn residual_products(
        &self,
        x: usize,
        d: usize,
        estimate: f32,
        correction: f32,
    ) -> Option<(usize, usize)> {
        let product = |input, scale: f32| {
            let value = self.existing(Expr::IntegerToFloat {
                input,
                signed: true,
            })?;
            let k = self.existing(Expr::Literal(Type::F32, scale.to_bits()))?;
            let m = self.existing(Expr::FMul(value, k))?;
            let q = self.existing(Expr::FloatToInt {
                input: m,
                signed: true,
            })?;
            self.existing(Expr::IMul(q, d))
        };
        let r0 = self.existing(Expr::ISub(x, product(x, estimate)?))?;
        Some((r0, product(r0, correction)?))
    }

    fn positive_offset(&self, value: usize) -> Option<(usize, u32)> {
        let Expr::IAdd(a, b) = self.nodes[value] else {
            return None;
        };
        for (base, offset) in [(a, b), (b, a)] {
            if let Expr::Literal(Type::U32 | Type::I32, k) = self.nodes[offset] {
                return Some((base, k));
            }
        }
        // Addition associates modulo 2^32, so (x+k)+y and x+(y+k) both
        // have base x+y. Only refer to sums that are already available.
        for (left, right) in [(a, b), (b, a)] {
            if let Expr::IAdd(x, y) = self.nodes[left] {
                for (base, offset) in [(x, y), (y, x)] {
                    if let Expr::Literal(Type::U32 | Type::I32, k) = self.nodes[offset] {
                        let sum = self
                            .existing(Expr::IAdd(base, right))
                            .or_else(|| self.existing(Expr::IAdd(right, base)))?;
                        return Some((sum, k));
                    }
                }
            }
        }
        None
    }

    // Conservative bound on the magnitude of a signed 32-bit result. Bound
    // the walk even on shared expression graphs and reject unknown inputs.
    fn signed_magnitude(&self, node: usize, depth: u8) -> u64 {
        use g31_bifrost::isa::Bitwise;
        const LIMIT: u64 = 1 << 31;
        if depth == 0 {
            return LIMIT;
        }
        match self.nodes[node] {
            Expr::Literal(Type::U32 | Type::I32, w) => u64::from((w as i32).unsigned_abs()),
            Expr::IAdd(a, b) | Expr::ISub(a, b) => (self.signed_magnitude(a, depth - 1)
                + self.signed_magnitude(b, depth - 1))
            .min(LIMIT),
            Expr::Bitwise(Bitwise::AShr, _, count) => match self.nodes[count] {
                Expr::Literal(_, n @ 1..=31) => LIMIT >> n,
                _ => LIMIT,
            },
            Expr::FloatToInt {
                input,
                signed: true,
            } => {
                if let Expr::FMul(v, k) = self.nodes[input]
                    && matches!(self.nodes[v], Expr::IntegerToFloat { signed: true, .. })
                    && let Some(scale) = self.f32_val(k)
                    && scale.abs() <= 1.0
                    && scale.is_normal()
                {
                    // Signed i32-to-f32 fits [-2^31,2^31]. Multiplying a
                    // normal FP32 literal by a power of two yields an exact
                    // endpoint, so rounding the product cannot exceed it.
                    return (f64::from(scale.abs()) * LIMIT as f64).ceil() as u64;
                }
                LIMIT
            }
            _ => LIMIT,
        }
    }

    pub(super) fn shifted_rem(
        &mut self,
        r0: usize,
        product: usize,
        line: usize,
        uses: &[u32],
    ) -> Option<usize> {
        let Expr::IMul(q1, d) = self.nodes[product] else {
            return None;
        };
        // Keep the second product when q1 also contributes to a live quotient.
        if uses.get(q1).copied()? != 1 || self.nodes.len() + 9 >= self.max_nodes {
            return None;
        }
        let Expr::ISub(x, _) = self.nodes[r0] else {
            return None;
        };
        let Expr::Literal(Type::U32 | Type::I32, divisor) = self.nodes[d] else {
            return None;
        };
        let (base, k) = self.positive_offset(x)?;
        if k == 0 || k >= divisor {
            return None;
        }
        let [estimate, correction] = corrected_const_scales(divisor)?;
        if self.residual_products(x, d, estimate, correction)? != (r0, product) {
            return None;
        }
        let (base_r, base_p) = self.residual_products(base, d, estimate, correction)?;
        let rem = self.existing(Expr::ISub(base_r, base_p))?;
        if uses.get(rem).copied()? == 0 {
            return None;
        }
        if self.signed_magnitude(base, 4) + u64::from(k) >= (1u64 << 31) {
            return None;
        }
        // Let r = base % d. For base+k < 0 the result must be nonpositive:
        // subtract d exactly when r+k > 0. For nonnegative base+k, subtract
        // d when r+k >= d. Crossing zero is safe because -k <= base < 0
        // implies r == base. The proof above excludes signed wraparound.
        let minus_k = self.push(Expr::Literal(Type::U32, k.wrapping_neg()), line)?;
        let limit = self.push(Expr::Literal(Type::U32, divisor - 1 - k), line)?;
        let offset = self.push(Expr::Literal(Type::U32, k), line)?;
        let back = self.push(Expr::Literal(Type::U32, k.wrapping_sub(divisor)), line)?;
        let negative = self.push(Expr::FCompare(FloatCmp::SGt, minus_k, base), line)?;
        let high = self.push(
            Expr::FSelect {
                cond: negative,
                yes: minus_k,
                no: limit,
            },
            line,
        )?;
        let over = self.push(Expr::FCompare(FloatCmp::SGt, rem, high), line)?;
        let delta = self.push(
            Expr::FSelect {
                cond: over,
                yes: back,
                no: offset,
            },
            line,
        )?;
        self.push(Expr::IAdd(rem, delta), line)
    }
}
