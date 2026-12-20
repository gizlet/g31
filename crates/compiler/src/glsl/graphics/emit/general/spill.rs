//! Last-resort register allocation for straight-line fragment SSA. A slot
//! holds an immutable 32-bit value until its last use, even across refills.
use super::{GenEmitter, Op, Result, Stage, TEMP_SENTINEL, error};
use crate::Expr;

pub(super) struct Spills {
    readers: Vec<Vec<usize>>,
    offsets: Vec<Option<u16>>,
    free: Vec<u16>,
    bytes: u32,
}

impl Spills {
    fn new(nodes: &[Expr]) -> Self {
        let mut readers = vec![Vec::new(); nodes.len()];
        for (i, node) in nodes.iter().enumerate() {
            for s in node.sources() {
                readers[s].push(i);
            }
        }
        Self {
            readers,
            offsets: vec![None; nodes.len()],
            free: Vec::new(),
            bytes: 0,
        }
    }

    // Remaining use counts include each repeated operand. Non-ALU users
    // (including exports) have no SSA index and may be kept in TL longer.
    fn next_use(&self, node: usize, remaining: u32) -> usize {
        let readers = &self.readers[node];
        readers
            .get(readers.len().saturating_sub(remaining as usize))
            .copied()
            .unwrap_or(usize::MAX)
    }

    pub(super) fn offset(&self, node: usize) -> Option<u16> {
        self.offsets[node]
    }

    fn assign(&mut self, node: usize, line: usize) -> Result<u16> {
        let offset = if let Some(slot) = self.free.pop() {
            slot
        } else {
            let slot = u16::try_from(self.bytes)
                .map_err(|_| error(line, "fragment spill offset exceeds TL limit"))?;
            self.bytes += 4;
            slot
        };
        self.offsets[node] = Some(offset);
        Ok(offset)
    }

    pub(super) fn release(&mut self, node: usize) {
        if let Some(offset) = self.offsets[node].take() {
            self.free.push(offset);
        }
    }
}

impl GenEmitter<'_> {
    pub(super) fn spill_reg(&mut self, pinned: u64, line: usize) -> Result<u8> {
        if !self.wide_regs {
            return Err(error(
                line,
                "register pressure exceeds 28-register general limit",
            ));
        }
        // Branch and loop emitters snapshot register ownership. They would
        // need path-specific spill maps and dominance checks at each merge.
        if self.shader.stage != Stage::Fragment
            || self.next_label != 0
            || !self.shader.general_loops.is_empty()
            || self.in_loop
        {
            return Err(error(
                line,
                "register pressure exceeds 60-register general limit",
            ));
        }
        let avoid = pinned | self.reserved_mask;
        let pool = self.pool();
        let spills = self
            .spills
            .get_or_insert_with(|| Spills::new(&self.shader.nodes));
        let (reg, node) = pool
            .iter()
            .filter_map(|&r| {
                let node = self.owner[usize::from(r)]?;
                (avoid & (1u64 << r) == 0 && node != TEMP_SENTINEL && self.rem_uses[node] != 0)
                    .then_some((r, node))
            })
            .max_by_key(|&(_, node)| {
                (
                    spills.next_use(node, self.rem_uses[node]),
                    spills.offset(node).is_some(),
                )
            })
            .ok_or(error(line, "all fragment registers pinned"))?;
        if spills.offset(node).is_none() {
            let offset = spills.assign(node, line)?;
            self.emit(Op::ThreadLocal {
                reg,
                offset,
                store: true,
            })?;
        }
        self.free_node(node);
        Ok(reg)
    }
}
