//! Pack a bounded, side-effect-free run of v7 compute arithmetic. Only
//! this block uses the tuple scheduler. The enclosing compute emitter owns
//! all LOAD/STORE/BARRIER clauses, waits and successor-message fields.
use super::*;

#[derive(Default)]
pub(crate) struct Window(Vec<AluInst>);
impl Window {
    pub(crate) fn try_append(&mut self, op: GraphicsOp) -> bool {
        if self.0.len() >= 64 {
            return false;
        }
        let Some(Lowered::Alu(inst)) = lower_op(op) else {
            return false;
        };
        self.0.push(inst);
        true
    }
    pub(crate) fn try_append_bitwise_imm(
        &mut self,
        dst: u8,
        src: u8,
        op: Bitwise,
        imm: u32,
    ) -> bool {
        if self.0.len() >= 64 || !is_work_reg(dst) || !is_work_reg(src) {
            return false;
        }
        let z = Src::Reg(0);
        self.0.push(AluInst {
            dst,
            kind: AluKind::Bitwise(op),
            srcs: [Src::Reg(src), Src::Lit(imm), z, z],
            nsrcs: 2,
            clamp: 0,
            abs: 0,
        });
        true
    }
    pub(crate) fn try_append_add_push(&mut self, dst: u8, src: u8, word: u8) -> bool {
        if self.0.len() >= 64 || !is_work_reg(dst) || !is_work_reg(src) || word >= 64 {
            return false;
        }
        let z = Src::Reg(0);
        self.0.push(AluInst {
            dst,
            kind: AluKind::IAdd,
            srcs: [Src::Reg(src), Src::Push(word), z, z],
            nsrcs: 2,
            clamp: 0,
            abs: 0,
        });
        true
    }
    pub(crate) fn try_append_rem_step(&mut self, dst: u8, src: u8, n: u32) -> bool {
        if self.0.len() + 2 > 64 || !is_work_reg(dst) || !is_work_reg(src) {
            return false;
        }
        let z = Src::Reg(0);
        self.0.push(AluInst {
            dst: 1,
            kind: AluKind::ISub,
            srcs: [Src::Reg(src), Src::Lit(n), z, z],
            nsrcs: 2,
            clamp: 0,
            abs: 0,
        });
        self.0.push(AluInst {
            dst,
            kind: AluKind::USelectLt,
            srcs: [Src::Reg(src), Src::Lit(n), Src::Reg(1), z],
            nsrcs: 3,
            clamp: 0,
            abs: 0,
        });
        true
    }
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }
    // Separate component temporaries leave independent conversions for
    // the ADD pipe while the FMA pipe scales and packs neighboring lanes.
    // The terminal bytes have exactly the same round-to-even semantics as
    // the one-tuple sequence. Components are combined from alpha to red.
    pub(crate) fn rgba8(lanes: [u8; 4], clamped: [bool; 4]) -> Self {
        use Src::{Lit, Reg};
        let mut ops = Vec::with_capacity(19);
        let mut emit = |dst, kind, srcs: &[Src]| {
            let mut src = [Reg(0); 4];
            src[..srcs.len()].copy_from_slice(srcs);
            ops.push(AluInst {
                dst,
                kind,
                srcs: src,
                nsrcs: srcs.len() as u8,
                clamp: 0,
                abs: 0,
            });
        };
        for (dst, (&lane, done)) in (0u8..4).zip(lanes.iter().zip(clamped)) {
            if !done {
                emit(dst, AluKind::FMax, &[Reg(lane), Lit(0)]);
                emit(dst, AluKind::FMin, &[Reg(dst), Lit(1f32.to_bits())]);
            }
            emit(
                dst,
                AluKind::FMul,
                &[Reg(if done { lane } else { dst }), Lit(255f32.to_bits())],
            );
            emit(
                dst,
                AluKind::FloatToInt {
                    signed: false,
                    round: 0,
                },
                &[Reg(dst)],
            );
        }
        for (high, low) in [(3, 2), (4, 1), (4, 0)] {
            emit(
                4,
                AluKind::ShiftBitwise {
                    right: false,
                    op: ShiftBitOp::Or,
                },
                &[Reg(high), Reg(low), Lit(8)],
            );
        }
        Self(ops)
    }
    /// Replace the tail when the complete packed version saves bytes or reduces
    /// clause count at equal byte size. The final header is always at the start
    /// of its first quadword, independent of tuple and constant counts.
    pub(crate) fn pack(
        &mut self,
        code: &mut Vec<u8>,
        start: usize,
        live_out: u64,
        original_clauses: usize,
    ) -> Option<usize> {
        let mut alu = std::mem::take(&mut self.0);
        peephole_block(&mut alu, live_out);
        if alu.is_empty() {
            self.0 = alu;
            return None;
        }
        let block = Block {
            labels: Vec::new(),
            alu,
            tail: None,
            live_out,
            live_behind: live_out,
        };
        let mut clauses = Vec::new();
        let scheduled = schedule_block(&block, &mut clauses);
        self.0 = block.alu;
        self.0.clear();
        scheduled.ok()?;
        let original = code.len().checked_sub(start)?;
        let n_clauses = clauses.len();
        let mut candidate = Vec::with_capacity(original);
        let mut last = None;
        for c in clauses {
            let n = c.tuples.len();
            if !(1..=8).contains(&n) || c.msg.is_some() {
                return None;
            }
            let (words, count, remap) = c.consts.finalize(n);
            let mut tuples = [0; 8];
            for (i, t) in c.tuples.iter().enumerate() {
                let fau = match t.fau {
                    FauUse::None | FauUse::Zero => 0,
                    FauUse::Uniform(pair) => 0x80 + pair,
                    FauUse::ConstSlot(old) => {
                        let slot = remap[old];
                        CONST_FAU_BASE[slot] | (words[slot] as u8 & 15)
                    }
                    FauUse::Special(_) => return None,
                };
                let prev = &c.tuples[(i + n - 1) % n];
                tuples[i] = pack_tuple_bits(t, prev.phys_wr, i == 0, fau)?;
            }
            last = Some(start + candidate.len());
            emit_clause_bytes(
                &tuples[..n],
                3 << 11 | 1 << 16,
                &words,
                count,
                &mut candidate,
            );
            if candidate.len() > original {
                return None;
            }
        }
        if candidate.len() == original && n_clauses >= original_clauses {
            return None;
        }
        let last = last?;
        code.truncate(start);
        code.extend_from_slice(&candidate);
        Some(last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rgba8_keeps_unsigned_rounding_and_high_to_low_byte_order() {
        let mut w = Window::rgba8([12, 14, 14, 51], [true, false, false, true]);
        let count = |kind| w.0.iter().filter(|i| i.kind == kind).count();
        assert_eq!(count(AluKind::FMax), 2);
        assert_eq!(count(AluKind::FMin), 2);
        assert_eq!(count(AluKind::FMul), 4);
        assert_eq!(
            count(AluKind::FloatToInt {
                signed: false,
                round: 0
            }),
            4
        );
        for (op, (high, low)) in w.0.iter().rev().take(3).zip([(4, 0), (4, 1), (3, 2)]) {
            assert_eq!(op.dst, 4);
            assert_eq!(
                op.kind,
                AluKind::ShiftBitwise {
                    right: false,
                    op: ShiftBitOp::Or
                }
            );
            assert_eq!(op.srcs(), [Src::Reg(high), Src::Reg(low), Src::Lit(8)]);
        }
        let mut bytes = vec![0xa5; 400];
        let last = w.pack(&mut bytes, 16, 1 << 4, 20).unwrap();
        assert_eq!(&bytes[..16], &[0xa5; 16]);
        assert!(last >= 16 && last < bytes.len() && bytes.len() < 400);
    }
}
