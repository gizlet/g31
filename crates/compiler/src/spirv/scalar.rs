//! Lower the straight-line 32-bit integer and floating-point operations.
//! Integer arithmetic accepts equal bit widths with independent signedness.
//! Preserve the declared result type for subsequent loads, copies and stores.
use super::{Expr, Kind, Parser, Type, id, node, value};

impl Parser<'_> {
    fn integer(&mut self, n: u32, ty: Type) -> Option<usize> {
        let (source, i) = value(&self.ids, n)?;
        let Kind::Scalar(from) = id(&self.ids, source)? else {
            return None;
        };
        // Cancel inverse aliases here as well as in the back end. An
        // arbitrarily long sequence then stays constant-cost to inspect
        // at each access chain.
        if let Expr::ToSigned(original) | Expr::ToUnsigned(original) = self.nodes[i]
            && from != ty
        {
            return Some(original);
        }
        match (from, ty) {
            (Type::I32, Type::I32) | (Type::U32, Type::U32) => Some(i),
            (Type::I32, Type::U32) => self.push(Expr::ToUnsigned(i)),
            (Type::U32, Type::I32) => self.push(Expr::ToSigned(i)),
            _ => None,
        }
    }

    pub(super) fn scalar(&mut self, op: u16, result: u32, operands: &[u32]) -> Option<usize> {
        use Expr::*;
        use Type::*;
        let Kind::Scalar(ty) = id(&self.ids, result)? else {
            return None;
        };
        let e = match (op, ty, operands) {
            // OpBitcast is a bit-preserving integer alias, not an
            // arithmetic conversion or a general pointer reinterpretation.
            (124, I32 | U32, [v]) => return self.integer(*v, ty),
            (126, I32 | U32, [v]) => {
                let x = self.integer(*v, ty)?;
                let zero = self.push(Literal(ty, 0))?;
                if ty == I32 {
                    SSub(zero, x)
                } else {
                    ISub(zero, x)
                }
            }
            (128 | 130 | 132, I32 | U32, [x, y]) => {
                let i = self.integer(*x, ty)?;
                let j = self.integer(*y, ty)?;
                match (op, ty) {
                    (128, I32) => SAdd(i, j),
                    (130, I32) => SSub(i, j),
                    (132, I32) => SMul(i, j),
                    (128, U32) => IAdd(i, j),
                    (130, U32) => ISub(i, j),
                    (132, U32) => IMul(i, j),
                    _ => unreachable!(),
                }
            }
            (129 | 131 | 133, F32, [x, y]) => {
                let i = node(&self.ids, *x, result)?;
                let j = node(&self.ids, *y, result)?;
                match op {
                    129 => FAdd(i, j),
                    131 => FSub(i, j),
                    133 => FMul(i, j),
                    _ => unreachable!(),
                }
            }
            _ => return None,
        };
        self.push(e)
    }
}
