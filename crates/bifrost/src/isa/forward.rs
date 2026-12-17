//! Forward a scalar FP32 result from FMA to ADD inside a single tuple.
//! Mesa bi_pack.c encodes the final writes in the first tuple, which
//! forbids two register writes in a one-tuple clause. bi_schedule.c
//! permits an unmodified scalar source in FADD or FROUND to read T.
//! Table operations and cross-tuple passthrough are deliberately absent.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum First {
    Mul,
    Add,
    Sub,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Second {
    Even,
    AddLeft,
    AddRight,
    SubLeft,
    SubRight,
}

// Source bytes are either register numbers or 0x80 | push word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Forward {
    dst: u8,
    first: First,
    second: Second,
    sources: [u8; 3],
}

struct Step {
    op: Alu,
    dst: u8,
    push: Option<(u8, u8)>,
}

impl Step {
    fn decode(op: GraphicsOp) -> Option<Self> {
        let (dst, alu, push) = match op {
            GraphicsOp::Arithmetic { dst, op } => (dst, op, None),
            GraphicsOp::ArithmeticPush { dst, op, src, word } if word < 64 && src < 16 => {
                (dst, op, Some((src, word)))
            }
            _ => return None,
        };
        (dst < 16).then_some(Self { op: alu, dst, push })
    }

    fn binary(&self) -> Option<(First, u8, u8)> {
        let (kind, x, y) = match self.op {
            Alu::FMul(x, y) => (First::Mul, x, y),
            Alu::FAdd(x, y) => (First::Add, x, y),
            Alu::FSub(x, y) => (First::Sub, x, y),
            _ => return None,
        };
        if x >= 16 || y >= 16 || self.push.is_some_and(|(r, _)| x != r && y != r) {
            return None;
        }
        let src = |v| match self.push {
            Some((r, w)) if r == v => 0x80 | w,
            _ => v,
        };
        Some((kind, src(x), src(y)))
    }
}

impl GraphicsOp {
    /// Same last-use proof as forward_to. Use selector 4 for EC0.lo.
    /// There is no second FAU in the tuple. Do not contract the product.
    pub fn forward_literal_to(self, consumer: Self) -> Option<Self> {
        let Self::ArithmeticLiteral { dst, op, src, bits } = self else {
            return None;
        };
        let first = Self::ArithmeticPush {
            dst,
            op,
            src,
            word: 0,
        };
        let Self::Forward(pair) = first.forward_to(consumer)? else {
            return None;
        };
        pair.literal_product()
            .then_some(Self::ForwardLiteral { pair, bits })
    }

    /// The caller must prove this is the last read of the FMA result.
    /// No opcode is contracted and no operand is commuted.
    pub fn forward_to(self, consumer: Self) -> Option<Self> {
        let before = Step::decode(self)?;
        let after = Step::decode(consumer)?;
        let (first, x, y) = before.binary()?;
        let (second, z) = match after.op {
            Alu::RoundEven(r) if r == before.dst && after.push.is_none() => (Second::Even, 0),
            _ => {
                let (kind, l, r) = after.binary()?;
                let which = match (kind, l == before.dst, r == before.dst) {
                    (First::Add, true, false) => Second::AddLeft,
                    (First::Add, false, true) => Second::AddRight,
                    (First::Sub, true, false) => Second::SubLeft,
                    (First::Sub, false, true) => Second::SubRight,
                    _ => return None,
                };
                (which, if l == before.dst { r } else { l })
            }
        };
        let pair = Forward {
            dst: after.dst,
            first,
            second,
            sources: [x, y, z],
        };
        pair.encode(0).ok()?;
        Some(Self::Forward(pair))
    }
}

impl Forward {
    /// Each physical FAU read names a word in the linked push bank.
    /// This is not the set of register-file reads or the EC0 value.
    pub fn push_mask(self) -> u64 {
        self.sources
            .into_iter()
            .filter(|s| s & 0x80 != 0)
            .fold(0, |mask, v| mask | (1u64 << (v & 63)))
    }

    /// Rebind an EC0-backed product after its last-use and port checks.
    /// Only the literal source changes. No multiply/add contraction.
    pub fn with_product_word(mut self, word: u8) -> Option<Self> {
        if word >= 64 || !self.literal_product() {
            return None;
        }
        let which = self.sources.iter().position(|x| *x == 0x80)?;
        self.sources[which] |= word;
        self.encode(0).ok()?;
        Some(self)
    }

    pub(super) fn literal_product(self) -> bool {
        matches!(self.first, First::Mul)
            && matches!(self.second, Second::AddLeft | Second::AddRight)
            && matches!(
                self.sources,
                [0x80, 0..=15, 0..=15] | [0..=15, 0x80, 0..=15]
            )
    }

    pub(super) fn encode(self, header: u128) -> Result<[u8; 16], Error> {
        let n = if self.second == Second::Even { 2 } else { 3 };
        let mut reads = [0; 3];
        let mut count = 0;
        let mut fau = 0;
        for &v in &self.sources[..n] {
            if v < 16 {
                reads[count] = v;
                count += 1;
            } else {
                let pair = 0x80 | ((v & 63) >> 1);
                if fau != 0 && fau != pair {
                    return Err(Error::InvalidUniform);
                }
                fau = pair;
            }
        }
        // ADD is the only writer. The standard port allocator handles
        // duplicate reads and rejects a third distinct physical register.
        let (regs, mut selectors) = ports(self.dst, &reads[..count], true)?;
        let [x, y, z] = self.sources.map(|v| {
            if v < 16 {
                let s = selectors & 7;
                selectors >>= 3;
                s
            } else {
                4 + u32::from(v & 1)
            }
        });
        let fma = match self.first {
            First::Mul => 0x0400c0, // FMA(x,y,-0.0)
            First::Add => 0x2c0000,
            First::Sub => 0x2c0100,
        } | x
            | (y << 3);
        // In ADD, selector 3 reads this tuple's rounded FMA result.
        let add = match self.second {
            Second::Even => 0x3e828 | 3,
            Second::AddLeft => 0x20000 | 3 | (z << 3),
            Second::AddRight => 0x20000 | z | (3 << 3),
            Second::SubLeft => 0x20100 | 3 | (z << 3),
            Second::SubRight => 0x20100 | z | (3 << 3),
        };
        Ok(clause(regs | u128::from(fau), fma, add, header))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Alu::*;
    fn arithmetic(dst: u8, op: Alu) -> GraphicsOp {
        GraphicsOp::Arithmetic { dst, op }
    }
    fn push(dst: u8, op: Alu, src: u8, word: u8) -> GraphicsOp {
        GraphicsOp::ArithmeticPush { dst, op, src, word }
    }
    #[test]
    fn one_add_writer_with_two_halves_of_one_fau_pair() {
        for word in 0..64 {
            let first = push(10, FMul(15, 0), 0, word);
            for (op, left, neg) in [
                (FAdd(10, 3), true, false),
                (FAdd(3, 10), false, false),
                (FSub(10, 3), true, true),
                (FSub(3, 10), false, true),
            ] {
                let pair = first.forward_to(push(15, op, 3, word ^ 1)).unwrap();
                let b = u128::from_le_bytes(pair.encode(Some(GraphicsOp::AlphaTest)).unwrap());
                let get = |start: u32, n: u32| ((b >> start) & ((1 << n) - 1)) as u32;
                let (fma, add) = (get(43, 23), get(66, 17) | (get(0, 3) << 17));
                let sel = u32::from(word & 1) + 4;
                assert_eq!(get(8, 8), 0x80 + u32::from(word / 2));
                assert_eq!((get(16, 6), get(22, 6)), (15, 15));
                assert_eq!((get(28, 5), get(35, 4), get(39, 4)), (15, 13, 0));
                assert_eq!(fma, 0x0400c0 | (sel << 3));
                assert_eq!(add & !63, 0x20000 | (u32::from(neg) << 8));
                let selectors = if left { (3, sel ^ 1) } else { (sel ^ 1, 3) };
                assert_eq!((add & 7, (add >> 3) & 7), selectors);
                assert_eq!((get(118, 5), get(123, 5)), (0, 13));
            }
        }
    }

    #[test]
    fn forwarding_requires_legal_ports_and_an_actual_dependency() {
        let first = arithmetic(10, FSub(15, 0));
        for second in [
            arithmetic(0, FAdd(12, 10)), // three distinct physical inputs
            arithmetic(0, FAdd(1, 2)),   // independent result
            arithmetic(0, FAdd(10, 10)), // multiple reads
            arithmetic(16, RoundEven(10)),
            arithmetic(0, ReciprocalSqrt(10)),
            arithmetic(0, SinTable(10)),
            arithmetic(0, Fma(1, 2, 10)),
            push(0, FAdd(1, 10), 10, 0), // temp replaced by a uniform
            GraphicsOp::AlphaTest,
        ] {
            assert!(first.forward_to(second).is_none(), "{second:?}");
        }
        let one = push(10, FMul(0, 1), 1, 1);
        assert!(one.forward_to(push(2, FSub(10, 3), 3, 2)).is_none());
        assert!(one.forward_to(push(2, FSub(10, 3), 3, 64)).is_none());
        assert!(one.forward_to(push(2, FSub(10, 3), 5, 0)).is_none());
        let tuple = first.forward_to(arithmetic(5, FSub(0, 10))).unwrap();
        let b = u128::from_le_bytes(tuple.encode(Some(GraphicsOp::Blend)).unwrap());
        assert_eq!((b >> 39) & 15, 13);
        assert_eq!((b >> 43) & 0x7fffff, 0x2c0101);
        assert_eq!(((b >> 66) & 0x1ffff) | ((b & 7) << 17), 0x20118);
        assert!(tuple.forward_to(arithmetic(7, RoundEven(5))).is_none());
        assert!(one.forward_to(arithmetic(4, RoundEven(10))).is_some());
    }
}
