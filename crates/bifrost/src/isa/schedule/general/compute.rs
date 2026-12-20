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
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }
    /// Replace the tail only when the complete packed version fits and
    /// saves at least one quadword. The final header is always at the start
    /// of its first quadword, independent of tuple and constant counts.
    pub(crate) fn pack(&mut self, code: &mut Vec<u8>, start: usize) -> Option<usize> {
        let block = Block {
            labels: Vec::new(),
            alu: std::mem::take(&mut self.0),
            tail: None,
            live_out: u64::MAX,
        };
        let mut clauses = Vec::new();
        let scheduled = schedule_block(&block, &mut clauses);
        self.0 = block.alu;
        self.0.clear();
        scheduled.ok()?;
        let original = code.len().checked_sub(start)?;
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
            if candidate.len() >= original {
                return None;
            }
        }
        let last = last?;
        code.truncate(start);
        code.extend_from_slice(&candidate);
        Some(last)
    }
}
