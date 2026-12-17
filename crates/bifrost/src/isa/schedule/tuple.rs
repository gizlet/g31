//! Slot 2/3 writes are encoded by the following tuple. Logical
//! destinations include live bypasses that have no register write.
use super::{ADD_NOP, FMA_NOP};
pub(super) type Writes = [Option<u8>; 2];
pub(super) const EMPTY: Writes = [None; 2];
pub(super) fn mask(w: Writes) -> u16 {
    w.into_iter().flatten().fold(0, |m, x| m | 1 << x)
}

pub(super) fn writers(t: u128, first: bool) -> Option<Writes> {
    let r3 = (t >> 8 & 63) as u8;
    let r2 = (t >> 14 & 63) as u8;
    let mut mode = t >> 31 & 15;
    if mode == 0 {
        mode = t >> 27 & 15
    }
    if r2 >= 16 || r3 >= 16 {
        return None;
    }
    match (first, mode, r2 == r3) {
        (true, 9, true) | (false, 1, true) => Some([Some(r3), None]),
        (true, 13, true) | (false, 5, true) => Some([None, Some(r3)]),
        (false, 15, false) => Some([Some(r2), Some(r3)]),
        (false, 11, true) if r2 == 0 => Some(EMPTY), // IDLE=27
        (true, 3, _) | (false, 3, false) => Some([Some(r3), None]),
        (true, 6, _) | (false, 6, false) => Some([None, Some(r3)]),
        (false, 4, true) => Some(EMPTY), // R_I=20
        _ => None,
    }
}
#[derive(Clone, Copy)]
struct Op {
    raw: u32,
    regs: [Option<u8>; 3],
}
impl Op {
    const fn empty(raw: u32) -> Self {
        Self {
            raw,
            regs: [None; 3],
        }
    }
    fn reads(self, r: u8) -> bool {
        self.regs.contains(&Some(r))
    }
}
#[derive(Clone, Copy)]
pub(super) struct Tuple {
    f: Op,
    a: Op,
    pub(super) fau: u8,
    pub(super) wr: Writes,
}
impl Tuple {
    pub(super) const EMPTY: Self = Self {
        f: Op::empty(FMA_NOP),
        a: Op::empty(ADD_NOP),
        fau: 0,
        wr: EMPTY,
    };
    pub(super) fn reads(&self) -> u16 {
        self.f
            .regs
            .into_iter()
            .chain(self.a.regs)
            .flatten()
            .fold(0, |x, i| x | 1 << i)
    }
    pub(super) fn embedded(self) -> bool {
        (0x40..0x70).contains(&self.fau)
    }
    pub(super) fn literal_key(self) -> u8 {
        if self.embedded() {
            ((self.fau >> 4) - 4) * 2 + self.literal_lanes()
        } else {
            0
        }
    }
    // Embedded literals use the same 64-bit pair. Each reference to a
    // given scalar keeps the low nibble of EC0.lo, including EC0.hi.
    pub(super) fn select(&mut self, index: usize, lo: u32, high: bool) {
        self.fau = 0x40 | ((index as u8) << 4) | (lo & 15) as u8;
        let n = if matches!(self.f.raw & !63, 0x400c0 | 0x2c0000 | 0x2c0100) {
            2
        } else {
            3
        };
        for i in 0..n {
            let pos = 3 * i;
            if self.f.raw >> pos & 7 == 4 {
                self.f.raw |= u32::from(high) << pos;
            }
        }
    }
    pub(super) fn literal_lanes(self) -> u8 {
        if !self.embedded() {
            return 0;
        }
        let n = if matches!(self.f.raw & !63, 0x400c0 | 0x2c0000 | 0x2c0100) {
            2
        } else {
            3
        };
        (0..n).fold(0, |v, i| match self.f.raw >> (3 * i) & 7 {
            4 => v | 1,
            5 => v | 2,
            _ => v,
        })
    }
    // The pair number alone cannot distinguish its halves or their
    // order. Bind each actual source (absent, low, high, T) in two bits.
    // A plain pair zero still has at least one nonzero selector.
    pub(super) fn push_key(self) -> u16 {
        let lane = |x: u32| match x & 7 {
            4 => 1u16,
            5 => 2,
            _ => 0,
        };
        let (f, a) = (self.f.raw, self.a.raw);
        // Only ADD selector 3 reads the current FMA result. Keep its
        // position and the subtraction bit even without a push pair.
        let add = if matches!(a & !63, 0x20000 | 0x20100) {
            let src = |x: u32| if x & 7 == 3 { 3 } else { lane(x) };
            src(a) << 11 | src(a >> 3) << 13 | (((a >> 8) & 1) as u16) << 15
        } else if a == 0x3e82b {
            // Two T sources are illegal for a binary ADD. Reserve that
            // code for the unary FROUND(T).
            0b1111 << 11
        } else {
            0
        };
        if self.fau < 0x80 {
            return add;
        }
        let mut key = add | u16::from(self.fau & 31);
        if f != FMA_NOP {
            key |= lane(f) << 5 | lane(f >> 3) << 7;
            // FADD/SUB and FMUL use the third field for control bits.
            if matches!(f & !511, 0 | 0x20000) {
                key |= lane(f >> 6) << 9;
            }
        }
        key
    }

    pub(super) fn decode(
        t: u128,
        first: bool,
        prev: Writes,
        wr: Writes,
        pairs: u32,
    ) -> Option<Self> {
        let f = (t >> 35 & 0x7fffff) as u32;
        let a = (t >> 58) as u32;
        let nf = match f {
            FMA_NOP => 0,
            v if matches!(v & !63, 0x400c0 | 0x2c0000 | 0x2c0100) => 2,
            v if matches!(v & !511, 0 | 0x20000) => 3,
            _ => return None,
        };
        let na = match a {
            ADD_NOP if nf > 0 => 0,
            v if matches!(v & !7, 0x3e828 | 0x67a80 | 0x67a88) => 1,
            v if matches!(v & !63, 0x20000 | 0x20100) => 2,
            _ => return None,
        };
        let mut fau = 0;
        let mut stage = false;
        let mut decode = |raw: u32, len: usize, add: bool| {
            let mut op = Op::empty(raw);
            for (i, r) in op.regs[..len].iter_mut().enumerate() {
                let sel = raw >> (3 * i) & 7;
                let x = match sel {
                    0 => (t >> 20 & 31) as u8,
                    1 => (t >> 25 & 63) as u8,
                    2 if add || i == 2 => (t >> 14 & 63) as u8,
                    3 if add && nf != 0 && !stage && (na == 2 || a & !7 == 0x3e828) => {
                        stage = true;
                        continue;
                    }
                    4 | 5 if !add => {
                        fau = t as u8;
                        if !(0x40..0x70).contains(&fau)
                            && !(0x80..0x80 + pairs).contains(&u32::from(fau))
                        {
                            return None;
                        }
                        continue;
                    }
                    6 | 7 if !first => prev[(sel - 6) as usize]?,
                    _ => return None,
                };
                if x >= 16 {
                    return None;
                }
                *r = Some(x);
            }
            Some(op)
        };
        let f = decode(f, nf, false)?;
        let a = decode(a, na, true)?;
        match wr {
            [Some(_), None] if na == 0 => (),
            [None, Some(_)] if na != 0 && (nf == 0 || stage) => (),
            [Some(x), Some(y)] if x != y && nf != 0 && na != 0 && !a.reads(x) => (),
            _ => return None,
        }
        let op = Self { f, a, fau, wr };
        (op.encode(writers(t, first)?, prev, first)? == t).then_some(op)
    }

    pub(super) fn merge(self, other: Self) -> Option<Self> {
        let reverse = self.f.raw == FMA_NOP;
        let (f, mut g) = if reverse {
            (other, self)
        } else {
            (self, other)
        };
        if f.a.raw != ADD_NOP || g.fau != 0 {
            return None;
        }
        if g.f.raw != FMA_NOP {
            // Scalar FADD/SUB on register operands has an exact ADD-pipe
            // counterpart. Preserve source order, signs and separate rounding.
            if g.a.raw != ADD_NOP || !matches!(g.f.raw & !63, 0x2c0000 | 0x2c0100) {
                return None;
            }
            g.a = g.f;
            g.a.raw = 0x20000 | (g.f.raw & 0x13f);
            g.wr.swap(0, 1);
        }
        let x = f.wr[0]?;
        let y = g.wr[1]?;
        if x == y || reverse && f.f.reads(y) {
            return None;
        }
        if g.a.reads(x) {
            // Table operations cannot select this cycle's FMA. Round and
            // scalar ADD may consume it directly, with no contraction.
            if reverse || !matches!(g.a.raw & !63, 0x20000 | 0x20100) && g.a.raw & !7 != 0x3e828 {
                return None;
            }
            let mut stage = false;
            for (i, r) in g.a.regs.iter_mut().enumerate() {
                if *r == Some(x) {
                    if stage {
                        return None;
                    }
                    stage = true;
                    *r = None;
                    g.a.raw = g.a.raw & !(7 << (3 * i)) | 3 << (3 * i);
                }
            }
        }
        Some(Self {
            f: f.f,
            a: g.a,
            fau: f.fau,
            wr: [Some(x), Some(y)],
        })
    }
    pub(super) fn encode(self, old: Writes, prev: Writes, first: bool) -> Option<u128> {
        let pass = |r: u8| {
            if first {
                None
            } else {
                prev.iter().position(|&x| x == Some(r))
            }
        };
        let mut reads = [0; 3];
        let mut n = 0;
        for r in self.f.regs.into_iter().chain(self.a.regs).flatten() {
            if pass(r).is_none() && !reads[..n].contains(&r) {
                *reads.get_mut(n)? = r;
                n += 1;
            }
        }
        // Keep the first two FMA sources on ports 0/1 (ISA mask
        // 0xfb). Only the addend or an ADD source can use port 2.
        let (ctrl, r2, r3) = match (n, old) {
            (3, [Some(x), None]) if first || reads[2] != x => (3u128, reads[2], x),
            (3, [None, Some(y)]) if first || reads[2] != y => (6, reads[2], y),
            (3, [None, None]) if !first => (4, reads[2], reads[2]),
            (3, _) => return None,
            (_, [Some(x), Some(y)]) if !first && x != y => (15, x, y),
            (_, [Some(x), None]) => (if first { 9 } else { 1 }, x, x),
            (_, [None, Some(y)]) => (if first { 13 } else { 5 }, y, y),
            (_, [None, None]) if !first => (11, 0, 0),
            _ => return None,
        };
        reads[..n.min(2)].sort_unstable();
        let regs = match reads[..n.min(2)] {
            [] => (ctrl << 27) | (2 << 25),
            [r] => (ctrl << 27) | (u128::from(r) << 20),
            [r, s] => (ctrl << 31) | (u128::from(r) << 20) | (u128::from(s) << 25),
            _ => return None,
        };
        let fix = |op: Op| {
            let mut raw = op.raw;
            for (i, r) in op.regs.into_iter().enumerate() {
                if let Some(r) = r {
                    let k = if let Some(p) = pass(r) {
                        p + 6
                    } else {
                        reads[..n].iter().position(|&v| v == r)?
                    };
                    raw = (raw & !(7 << (3 * i))) | ((k as u32) << (3 * i));
                }
            }
            Some(u128::from(raw))
        };
        Some(
            regs | u128::from(r3) << 8
                | u128::from(r2) << 14
                | u128::from(self.fau)
                | fix(self.f)? << 35
                | fix(self.a)? << 58,
        )
    }
}
