//! Functions of GLSL ES 3.10 for the bits of integers, for products and sums
//! of more than 32 bits, for the exponent of a float, and for four small
//! numbers in one word.
use super::*;
use g31_bifrost::isa::Bits;

/// The functions here, with the number of their arguments and how many further
/// results they have.
fn arguments(name: &str) -> Option<(usize, usize)> {
    Some(match name {
        "bitfieldReverse" | "bitCount" | "findLSB" | "findMSB" | "packUnorm4x8"
        | "packSnorm4x8" | "unpackUnorm4x8" | "unpackSnorm4x8" => (1, 0),
        "ldexp" => (2, 0),
        "bitfieldExtract" => (3, 0),
        "bitfieldInsert" => (4, 0),
        "frexp" => (1, 1),
        "uaddCarry" | "usubBorrow" => (2, 1),
        "umulExtended" | "imulExtended" => (2, 2),
        _ => return None,
    })
}

/// Some of the bits of a word.
#[derive(Clone, Copy)]
struct Field {
    offset: usize,
    count: usize,
}

impl<'a> Reader<'a> {
    /// Call one of the functions here, or return None without reading anything.
    pub(super) fn integer_builtin(&mut self, depth: usize) -> Result<Option<Value>> {
        let name = self.p.current();
        let next = self.p.tokens.get(self.p.at + 1);
        let Some((inputs, outputs)) = arguments(name.text)
            .filter(|_| self.language.es310() && next.is_some_and(|t| t.text == "("))
        else {
            return Ok(None);
        };
        self.p.take()?;
        let (args, targets) = self.call_arguments(inputs, outputs, depth, name.line)?;
        let (value, further) = self.integer_call(name.text, &args, name.line)?;
        for (target, value) in targets.iter().zip(further) {
            self.store(target, value, name.line)?;
        }
        Ok(Some(value))
    }

    /// The value of a function here and its further results.
    fn integer_call(
        &mut self,
        name: &str,
        args: &[Value],
        line: usize,
    ) -> Result<(Value, Vec<Value>)> {
        let wrong = error(line, "wrong argument type of a builtin function");
        if args.iter().any(|v| v.columns != 1 || v.array > 0) {
            return Err(wrong);
        }
        let a = args[0];
        let numbers = |v: Value, class: Class| v.class == class && v.len == a.len;
        let scalar = |v: Value| v.class == Class::Sint && v.len == 1;
        let fits = match name {
            "bitfieldExtract" => a.class.is_integer() && args[1..].iter().all(|&v| scalar(v)),
            "bitfieldInsert" => {
                a.class.is_integer()
                    && numbers(args[1], a.class)
                    && args[2..].iter().all(|&v| scalar(v))
            }
            "bitfieldReverse" | "bitCount" | "findLSB" | "findMSB" => a.class.is_integer(),
            "packUnorm4x8" | "packSnorm4x8" => a.class == Class::Float && a.len == 4,
            "unpackUnorm4x8" | "unpackSnorm4x8" => a.class == Class::Uint && a.len == 1,
            "frexp" => a.class == Class::Float,
            "ldexp" => a.class == Class::Float && numbers(args[1], Class::Sint),
            "imulExtended" => args.iter().all(|&v| numbers(v, Class::Sint)),
            _ => args.iter().all(|&v| numbers(v, Class::Uint)),
        };
        if !fits {
            return Err(wrong);
        }
        match name {
            "packUnorm4x8" | "packSnorm4x8" => {
                let mut word = self.word(0, line)?;
                for (i, &v) in (0..).zip(&a.idx[..4]) {
                    let byte = match name {
                        "packUnorm4x8" => self.pack_unorm(v, 8, line)?,
                        _ => self.pack_snorm(v, 8, line)?,
                    };
                    let shift = self.word(8 * i, line)?;
                    let byte = self.bitwise(Bitwise::Shl, byte, shift, line)?;
                    word = self.bitwise(Bitwise::Or, word, byte, line)?;
                }
                return Ok((unsigned(word), Vec::new()));
            }
            "unpackUnorm4x8" | "unpackSnorm4x8" => {
                let mut out = Value::floats(4, 1);
                for (i, v) in (0..).zip(&mut out.idx[..4]) {
                    *v = match name {
                        "unpackUnorm4x8" => self.unpack_unorm(a.idx[0], 8 * i, 8, line)?,
                        _ => self.unpack_snorm(a.idx[0], 8 * i, 8, line)?,
                    };
                }
                return Ok((out, Vec::new()));
            }
            _ => {}
        }
        // All others have a result for each component.
        let (first, further) = match name {
            "bitCount" | "findLSB" | "findMSB" => (Class::Sint, None),
            "frexp" => (Class::Float, Some(Class::Sint)),
            "uaddCarry" | "usubBorrow" => (Class::Uint, Some(Class::Uint)),
            "umulExtended" | "imulExtended" => (a.class, Some(a.class)),
            _ => (a.class, None),
        };
        let of = |class| Value { class, ..a };
        let mut value = of(first);
        let mut other = of(further.unwrap_or(first));
        for i in 0..a.len {
            let x = a.idx[i];
            let y = args.get(1).map_or(x, |v| v.component(i));
            (value.idx[i], other.idx[i]) = match name {
                "bitfieldExtract" | "bitfieldInsert" => {
                    let field = Field {
                        offset: args[args.len() - 2].idx[0],
                        count: args[args.len() - 1].idx[0],
                    };
                    let bits = match name {
                        "bitfieldInsert" => self.insert_bits(x, y, field, line)?,
                        _ => self.extract_bits(x, field, a.class == Class::Sint, line)?,
                    };
                    (bits, bits)
                }
                "frexp" => self.split_float(x, line)?,
                "ldexp" => (self.p.push(Expr::Scale(x, y), line)?, x),
                "uaddCarry" => {
                    let sum = self.whole(Expr::IAdd(x, y), line)?;
                    (sum, self.exceeds(x, sum, line)?)
                }
                "usubBorrow" => {
                    let difference = self.whole(Expr::ISub(x, y), line)?;
                    (difference, self.exceeds(y, x, line)?)
                }
                "umulExtended" | "imulExtended" => {
                    let low = self.whole(Expr::IMul(x, y), line)?;
                    let high = self.high_product(x, y, a.class == Class::Sint, line)?;
                    (high, low)
                }
                _ => {
                    let bits = self.count_bits(name, x, a.class == Class::Sint, line)?;
                    (bits, bits)
                }
            };
        }
        if a.len == 1 {
            value.idx = [value.idx[0]; MAX_LANES];
            other.idx = [other.idx[0]; MAX_LANES];
        }
        Ok(match name {
            // Without a value. The high half comes first.
            "umulExtended" | "imulExtended" => (Value::floats(0, 1), vec![value, other]),
            _ => (value, further.map(|_| other).into_iter().collect()),
        })
    }

    /// A node with its value, if that is known.
    fn whole(&mut self, e: Expr, line: usize) -> Result<usize> {
        let e = e.fold(&self.p.nodes);
        self.p.push(e, line)
    }

    fn bitwise(&mut self, op: Bitwise, a: usize, b: usize, line: usize) -> Result<usize> {
        self.whole(Expr::Bitwise(op, a, b), line)
    }

    /// 1 if `a > b`, both without a sign, else 0.
    fn exceeds(&mut self, a: usize, b: usize, line: usize) -> Result<usize> {
        let cond = self.p.push(Expr::FCompare(FloatCmp::UGt, a, b), line)?;
        let (yes, no) = (self.word(1, line)?, self.word(0, line)?);
        self.p.push(Expr::FSelect { cond, yes, no }, line)
    }

    fn count_bits(&mut self, name: &str, x: usize, signed: bool, line: usize) -> Result<usize> {
        let word = match name {
            "bitfieldReverse" => return self.whole(Expr::Bits(Bits::Reversed, x), line),
            "bitCount" => return self.whole(Expr::Bits(Bits::Ones, x), line),
            // Only the lowest one is left.
            "findLSB" => {
                let zero = self.word(0, line)?;
                let minus = self.whole(Expr::ISub(zero, x), line)?;
                self.bitwise(Bitwise::And, x, minus, line)?
            }
            // The highest bit that is not like the sign.
            _ if signed => {
                let shift = self.word(31, line)?;
                let sign = self.bitwise(Bitwise::AShr, x, shift, line)?;
                self.bitwise(Bitwise::Xor, x, sign, line)?
            }
            _ => x,
        };
        // There are 32 zeros above the first bit of 0, so this gives -1.
        let zeros = self.whole(Expr::Bits(Bits::LeadingZeros, word), line)?;
        let last = self.word(31, line)?;
        self.whole(Expr::ISub(last, zeros), line)
    }

    /// The lowest `count` bits.
    fn low_bits(&mut self, count: usize, line: usize) -> Result<usize> {
        if let Some(count) = self.eval_const_u32(count, 0) {
            let mask = 1u32.checked_shl(count).map_or(u32::MAX, |v| v - 1);
            return self.word(mask, line);
        }
        let (all, width) = (self.word(u32::MAX, line)?, self.word(32, line)?);
        let others = self.whole(Expr::ISub(width, count), line)?;
        let mask = self.bitwise(Bitwise::Shr, all, others, line)?;
        // A shift by 32 is none at all.
        let zero = self.word(0, line)?;
        let cond = self
            .p
            .push(Expr::FCompare(FloatCmp::IEq, count, zero), line)?;
        let choice = Expr::FSelect {
            cond,
            yes: zero,
            no: mask,
        };
        self.p.push(choice, line)
    }

    fn extract_bits(&mut self, x: usize, at: Field, signed: bool, line: usize) -> Result<usize> {
        let known = |r: &Self, node| r.eval_const_u32(node, 0);
        if let (Some(offset), Some(count)) = (known(self, at.offset), known(self, at.count))
            && let 1..=32 = count
            && offset <= 32 - count
        {
            // Move the bits to the upper end and then down.
            let (up, down) = (32 - count - offset, 32 - count);
            let shift = if signed { Bitwise::AShr } else { Bitwise::Shr };
            let (up, down) = (self.word(up, line)?, self.word(down, line)?);
            let x = self.bitwise(Bitwise::Shl, x, up, line)?;
            return self.bitwise(shift, x, down, line);
        }
        let mask = self.low_bits(at.count, line)?;
        let x = self.bitwise(Bitwise::Shr, x, at.offset, line)?;
        let x = self.bitwise(Bitwise::And, x, mask, line)?;
        if !signed {
            return Ok(x);
        }
        // Flip the sign and take its value away. No bits at all stay zero.
        let one = self.word(1, line)?;
        let last = self.whole(Expr::ISub(at.count, one), line)?;
        let sign = self.bitwise(Bitwise::Shl, one, last, line)?;
        let x = self.bitwise(Bitwise::Xor, x, sign, line)?;
        self.whole(Expr::ISub(x, sign), line)
    }

    fn insert_bits(&mut self, base: usize, x: usize, at: Field, line: usize) -> Result<usize> {
        let mask = self.low_bits(at.count, line)?;
        let mask = self.bitwise(Bitwise::Shl, mask, at.offset, line)?;
        let x = self.bitwise(Bitwise::Shl, x, at.offset, line)?;
        // Change what is different.
        let other = self.bitwise(Bitwise::Xor, base, x, line)?;
        let other = self.bitwise(Bitwise::And, other, mask, line)?;
        self.bitwise(Bitwise::Xor, base, other, line)
    }

    /// The upper 32 bits of a product, from products of halves.
    fn high_product(&mut self, x: usize, y: usize, signed: bool, line: usize) -> Result<usize> {
        let (half, low) = (self.word(16, line)?, self.word(0xffff, line)?);
        let mut halves = [[0; 2]; 2];
        for (out, v) in halves.iter_mut().zip([x, y]) {
            *out = [
                self.bitwise(Bitwise::And, v, low, line)?,
                self.bitwise(Bitwise::Shr, v, half, line)?,
            ];
        }
        let [[x_low, x_high], [y_low, y_high]] = halves;
        let first = self.whole(Expr::IMul(x_low, y_low), line)?;
        let mut carry = self.bitwise(Bitwise::Shr, first, half, line)?;
        let mut high = self.whole(Expr::IMul(x_high, y_high), line)?;
        // No sum here is larger than a word.
        for (a, b) in [(x_high, y_low), (x_low, y_high)] {
            let middle = self.whole(Expr::IMul(a, b), line)?;
            let sum = self.whole(Expr::IAdd(middle, carry), line)?;
            carry = self.bitwise(Bitwise::And, sum, low, line)?;
            let upper = self.bitwise(Bitwise::Shr, sum, half, line)?;
            high = self.whole(Expr::IAdd(high, upper), line)?;
        }
        if signed {
            // A negative factor counts 2^32 too much, as often as the other.
            let last = self.word(31, line)?;
            for (a, b) in [(x, y), (y, x)] {
                let sign = self.bitwise(Bitwise::AShr, a, last, line)?;
                let more = self.bitwise(Bitwise::And, sign, b, line)?;
                high = self.whole(Expr::ISub(high, more), line)?;
            }
        }
        Ok(high)
    }

    /// A float as a number from 0.5 to 1 and a power of two.
    fn split_float(&mut self, x: usize, line: usize) -> Result<(usize, usize)> {
        let (place, width) = (self.word(23, line)?, self.word(0xff, line)?);
        let exponent = self.bitwise(Bitwise::Shr, x, place, line)?;
        let exponent = self.bitwise(Bitwise::And, exponent, width, line)?;
        // Zero has neither. The GPU takes numbers that are too small for an
        // exponent for zero as well.
        let zero = self.word(0, line)?;
        let small = self
            .p
            .push(Expr::FCompare(FloatCmp::IEq, exponent, zero), line)?;
        let choose = |yes, no| Expr::FSelect {
            cond: small,
            yes,
            no,
        };
        let bias = self.word(126, line)?;
        let exponent = self.whole(Expr::ISub(exponent, bias), line)?;
        let exponent = self.p.push(choose(zero, exponent), line)?;
        let (others, half) = (self.word(0x807f_ffff, line)?, self.word(0x3f00_0000, line)?);
        let sign = self.word(0x8000_0000, line)?;
        let number = self.bitwise(Bitwise::And, x, others, line)?;
        let number = self.bitwise(Bitwise::Or, number, half, line)?;
        let nothing = self.bitwise(Bitwise::And, x, sign, line)?;
        Ok((self.p.push(choose(nothing, number), line)?, exponent))
    }
}

fn unsigned(node: usize) -> Value {
    Value {
        class: Class::Uint,
        ..Value::single(node)
    }
}
