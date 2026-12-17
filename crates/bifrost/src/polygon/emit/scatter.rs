//! Raw-word subset of the single-lane emitter. No FP arithmetic or numeric
//! conversions. Each nonliteral SSA ID has a private spill word. Every load
//! waits for its predecessor, including stores to the scratch allocation.
use super::{
    ADD_NOP, Binary, Error, FMA_NOP, LOAD, MOV, NEXT, Op, STORE, clause, extended, full_ports,
};
use crate::scatter::{Node, Store};

// r0 and r1 hold the two low VA words. r2 is reserved for Binary::global.
// r3..5 hold operands, r6 the result, r7 and r8 the guarded addresses.
const CSEL_EQ: u32 = 0x2e3000;

impl Binary {
    fn base_word(&mut self, dst: u8) -> Result<(), Error> {
        let (r, _) = full_ports(dst, &[], false)?;
        self.push(&clause(
            r | (0x80 + u128::from(dst)),
            MOV | 4,
            ADD_NOP,
            NEXT,
        ))
    }

    fn raw_memory(&mut self, base: u8, word: u32, reg: u8, store: bool) -> Result<(), Error> {
        let msg = if store { STORE } else { LOAD };
        let h =
            NEXT | (u128::from(reg) << 18) | (1 << 24) | (msg << 35) | (u128::from(store) << 17);
        // Base 0 is the SSBO and base 1 is scratch. A selected address
        // uses r7 with the common high zero word from the SSBO VA.
        self.global(
            base,
            if base == 1 { 0x81 } else { 0x80 },
            word * 4,
            if store { 0x62c00 } else { 0x60c00 },
            h,
        )
    }

    fn operand(&mut self, nodes: &[Node], id: u32, dst: u8) -> Result<(), Error> {
        match nodes[id as usize] {
            Node::Literal(bits) => self.leaf(dst, Op::Literal(bits)),
            Node::Push(word) => self.leaf(dst, Op::Uniform(word as u8)),
            _ => self.raw_memory(1, id, dst, false),
        }
    }

    fn equal(&mut self) -> Result<(), Error> {
        let (r, s) = full_ports(6, &[3, 4], false)?;
        // Integer one in EC0.lo and integer zero from FMA selector 3.
        self.push(&extended(
            r,
            CSEL_EQ | s | (4 << 6) | (3 << 9),
            ADD_NOP,
            NEXT,
            1,
        ))
    }

    fn if_nonzero(&mut self, dst: u8, condition: u8, yes: u8, no: u8) -> Result<(), Error> {
        // CSEL.i32.eq condition, #0, no, yes. The comparison cannot use
        // port 2. The first source is allocated to port 0 or 1.
        let (r, s) = full_ports(dst, &[condition, no, yes], false)?;
        let op = CSEL_EQ | (s & 7) | (3 << 3) | ((s & !7) << 3);
        self.push(&clause(r, op, ADD_NOP, NEXT))
    }

    fn pointer(&mut self, dst: u8, base: u8, word: u32) -> Result<(), Error> {
        let (r, s) = full_ports(dst, &[base], true)?;
        self.push(&extended(
            r,
            FMA_NOP,
            0xbc620 | s,
            NEXT,
            u64::from(word) * 4,
        ))
    }
}

pub(crate) fn encode_scatter(nodes: &[Node], stores: &[Store]) -> Result<Vec<u8>, Error> {
    let mut bin = Binary::default();
    bin.base_word(0)?;
    bin.base_word(1)?;
    for (id, node) in nodes.iter().enumerate() {
        match *node {
            Node::Literal(_) | Node::Push(_) => continue,
            Node::Read(word) => bin.raw_memory(0, word, 6, false)?,
            Node::Equal(x, y) => {
                bin.operand(nodes, x, 3)?;
                bin.operand(nodes, y, 4)?;
                bin.equal()?;
            }
            Node::Select(c, yes, no) => {
                bin.operand(nodes, c, 3)?;
                bin.operand(nodes, yes, 4)?;
                bin.operand(nodes, no, 5)?;
                bin.if_nonzero(6, 3, 4, 5)?;
            }
        }
        bin.raw_memory(1, id as u32, 6, true)?;
    }
    for store in stores {
        bin.operand(nodes, store.value, 6)?;
        if let Some(guard) = store.guard {
            bin.operand(nodes, guard, 3)?;
            bin.pointer(7, 0, store.word)?;
            bin.pointer(8, 1, nodes.len() as u32)?;
            bin.if_nonzero(7, 3, 7, 8)?;
            bin.raw_memory(7, 0, 6, true)?;
        } else {
            bin.raw_memory(0, store.word, 6, true)?;
        }
    }
    bin.finish()
}
