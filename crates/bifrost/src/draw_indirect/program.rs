//! Fixed integer v7 programs. Only count mode, element width and live
//! VS parameter mask affect instructions. No addresses enter this cache.
use super::Plan;
use crate::isa::{self, ADD_NOP, Alu, FMA_NOP, PREFETCH_PADDING, clause, full_ports};
use std::sync::OnceLock;

pub(super) fn get(plan: Plan) -> &'static [u8] {
    static PROGRAMS: [OnceLock<Vec<u8>>; 28] = [const { OnceLock::new() }; 28];
    let dynamic = usize::from(plan.draw_slots[0].is_some())
        | (usize::from(plan.draw_slots[1].is_some()) << 1);
    // Keep the byte program separate from the non-indexed cache entry.
    let key = if plan.width == 1 {
        24 + dynamic
    } else {
        plan.width as usize / 2 * 4 + dynamic + 12 * usize::from(plan.counted)
    };
    PROGRAMS[key].get_or_init(|| program(plan.width, dynamic, plan.counted))
}

// All registers, selectors, message tags and FAU words are fixed below.
// Every nonterminal memory operation waits on slot zero before reuse.
const NEXT: u128 = (3 << 11) | (1 << 16);

#[derive(Default)]
struct Asm(Vec<u8>);
impl Asm {
    fn alu(&mut self, d: u8, v: Alu) {
        self.0.extend(isa::full_alu(d, v).unwrap());
    }
    fn mov(&mut self, d: u8, p: u8) {
        self.alu(d, Alu::Uniform(p - 2));
    }
    fn add(&mut self, d: u8, x: u8, y: u8) {
        self.alu(d, Alu::Add(x, y));
    }
    fn sub(&mut self, d: u8, x: u8, y: u8) {
        self.alu(d, Alu::Sub(x, y));
    }
    fn mul(&mut self, d: u8, x: u8, y: u8) {
        self.alu(d, Alu::Mul(x, y));
    }
    fn imm(&mut self, d: u8, x: u8, p: u8, mul: bool) {
        let (r, s) = full_ports(d, &[x], !mul).unwrap();
        let v = s | ((4 + u32::from(p & 1)) << 3);
        let reg = r | u128::from(128 + p / 2);
        self.0.extend(if mul {
            clause(reg, 0x73c0c0 | v, ADD_NOP, NEXT)
        } else {
            clause(reg, FMA_NOP, 0xbc600 | v, NEXT)
        });
    }
    fn addp(&mut self, d: u8, x: u8, p: u8) {
        self.imm(d, x, p, false)
    }
    fn mulp(&mut self, d: u8, x: u8, p: u8) {
        self.imm(d, x, p, true)
    }
    fn sel(&mut self, d: u8, x: u8, y: u8, yes: u8, no: u8, ge: bool) {
        let (r, s) = full_ports(d, &[x, y, yes], false).unwrap();
        let op = (if ge { 0x2e7000 } else { 0x2e6000 }) | s | ((4 + u32::from(no & 1)) << 9);
        self.0
            .extend(clause(r | u128::from(128 + no / 2), op, ADD_NOP, NEXT));
    }
    fn ge(&mut self, d: u8, x: u8, y: u8, yes: u8) {
        self.sel(d, x, y, yes, 1, true);
    }
    fn gt(&mut self, d: u8, x: u8, y: u8, yes: u8) {
        self.sel(d, x, y, yes, 1, false);
    }
    fn mem(&mut self, op: u32, stage: u8, lo: u8, pair: u8, last: bool) {
        let store = matches!(op, 0x62c00 | 0x62e00);
        let msg: u8 = if store { 6 } else { 5 };
        let at = self.0.len() - 1;
        self.0[at] |= msg << 3;
        let ports = (32 << 25) | u128::from(lo) << 20 | u128::from(128 + pair);
        let mut header = (u128::from(msg) << 35) | (u128::from(stage) << 18);
        if !last {
            header |= NEXT | 1 << 24 | u128::from(store) << 17;
        }
        self.0.extend(clause(ports, FMA_NOP, op | 0x68, header));
    }
    fn load(&mut self, d: u8, ptr: u8, pair: u8) {
        self.mem(0x60c00, d, ptr, pair, false);
    }
    fn store(&mut self, s: u8, ptr: u8, pair: u8) {
        self.mem(0x62c00, s, ptr, pair, false);
    }
}

fn program(width: u32, dynamic: usize, counted: bool) -> Vec<u8> {
    let indexed = width != 0;
    let mut a = Asm::default();
    a.alu(0, Alu::GlobalInvocationX);
    // The command address and stride are validated when constructing
    // a physical batch. Dynamic fields are loaded in the helper.
    a.mov(27, 2);
    if counted {
        // LOAD count first. Select the private zero command before any
        // application command LOAD, even when no draw inputs are live.
        a.mov(8, 40);
        a.load(9, 8, 20);
        a.mov(8, 39);
        a.sel(27, 9, 8, 27, 42, false);
    }
    let loads: &[u8] = if indexed {
        &[1, 2, 3, 4, 5]
    } else {
        &[1, 2, 3, 5]
    };
    for (i, dst) in loads.iter().enumerate() {
        if i != 0 {
            a.addp(27, 27, 16);
        }
        a.load(*dst, 27, 1);
    }
    a.mov(6, 3); // zero
    a.mov(7, 14); // one
    // Compensate for zero count or instance count before the private
    // capacity checks. Any nonempty over-budget command fails closed.
    a.mov(8, 28);
    a.ge(11, 8, 1, 7);
    a.mov(8, 29);
    a.ge(11, 8, 2, 11);
    a.mov(8, 15);
    a.gt(9, 8, 1, 7);
    a.add(11, 11, 9);
    a.ge(9, 6, 2, 7);
    a.add(11, 11, 9);
    a.gt(11, 11, 6, 7);
    a.mov(8, 30);
    a.ge(11, 8, 5, 11);
    if indexed {
        a.mov(8, 31);
        a.ge(11, 8, 3, 11);
        a.sub(9, 8, 3);
        a.ge(11, 9, 1, 11);
    }
    // r12 is the global draw-relative first lane of this triangle.
    // A single common enable covers all three vertices, even at a tail.
    a.mulp(12, 0, 15);
    a.addp(12, 12, 26);
    a.addp(8, 12, 15);
    a.ge(10, 1, 8, 11);
    a.mov(8, 27);
    a.gt(10, 2, 8, 10);
    a.addp(13, if indexed { 4 } else { 3 }, 32);
    a.mov(14, 33);
    a.mov(15, 34);
    // Unroll three vertices per invocation. No duplicate header writes,
    // no active count stored in CPU-patched uniforms.
    a.mov(25, 3);
    a.mulp(24, 0, 18);
    a.addp(24, 24, 0);
    for i in 0..3 {
        if indexed {
            a.add(16, 3, 12);
            a.mulp(16, 16, 25);
            a.addp(16, 16, 4);
            a.sel(16, 10, 7, 16, 6, true); // select safe VA BEFORE LOAD
            // LOAD.i8.w0.zext selects the word destination (0x63400)
            // and sets the unsigned extension bit (9). A byte binding
            // need not have room for a wider or aligned fetch.
            let op = match width {
                1 => 0x63600,
                2 => 0x63200,
                4 => 0x60c00,
                _ => unreachable!(),
            };
            a.mem(op, 17, 16, 3, false);
            a.add(18, 17, 13);
            // Shifted, signed base a. Negative a spans unsigned
            // [2^31+bias,2^32). A negative mathematical result is
            // necessarily >=2^31 as u32, beyond any vertex capacity.
            a.ge(19, 18, 17, 7);
            a.ge(20, 13, 14, 7);
            a.add(19, 19, 20);
        } else {
            // Both firstVertex+bias and the lane addition must not wrap.
            a.add(18, 13, 12);
            a.ge(19, 13, 3, 7);
            a.ge(19, 18, 13, 19);
        }
        a.gt(19, 15, 18, 19);
        a.addp(19, 19, 35); // stride zero and the fixed attribute fits
        a.gt(19, 10, 6, 19);
        a.mulp(21, 18, 36);
        a.addp(21, 21, 8);
        a.sel(21, 19, 7, 21, 6, true); // always before either component load
        a.load(22, 21, 3);
        a.addp(21, 21, 16);
        a.load(23, 21, 3);
        a.mem(0x62e00, 22, 24, 0, false);
        a.ge(20, 6, 19, 7);
        a.add(25, 25, 20);
        if i < 2 {
            a.add(12, 12, 7);
            a.addp(24, 24, 17);
        }
    }
    // Inactive lanes have no vertex faults. Robust missing components
    // are replaced by zero. A bad ordinary fetch blocks this triangle.
    a.mul(25, 25, 10);
    a.mulp(25, 25, 37);
    a.sub(26, 7, 11);
    a.add(26, 26, 25);
    a.ge(10, 6, 26, 10);
    // One initialized status per physical slot. Active=0, NULL=1,
    // invalid command or an actual unprotected fault=3,5,7.
    a.add(26, 26, 26);
    a.sub(25, 7, 10);
    a.add(26, 26, 25);
    a.mulp(27, 0, 16);
    a.addp(27, 27, 12);
    a.store(26, 27, 6);
    // Geometry addresses and job indices depend exclusively on a bounded
    // dispatch ID. Only the two job type fields select NULL vs active.
    a.mulp(14, 0, 19);
    a.addp(14, 14, 10);
    // r14 addresses the VS type word. The two live draw inputs, if
    // present, start at VS_PUSH + 24. Only issue stores for declared
    // words. A sole BaseInstance uses slot 6. DrawIndex is immutable.
    if dynamic != 0 {
        a.addp(27, 14, 38);
        let base = if indexed { 4 } else { 3 };
        match dynamic {
            1 => a.store(base, 27, 5),
            2 => a.store(5, 27, 5),
            3 => {
                a.add(28, base, 6);
                a.add(29, 5, 6);
                a.mem(0x62e00, 28, 27, 5, false);
            }
            _ => unreachable!(),
        }
    }
    a.mulp(15, 0, 21);
    a.addp(15, 15, 22);
    a.mulp(8, 10, 17);
    a.add(8, 8, 15);
    a.store(8, 14, 5);
    a.addp(14, 14, 20);
    a.addp(15, 15, 23);
    a.mulp(8, 10, 24);
    a.add(8, 8, 15);
    a.mem(0x62c00, 8, 14, 5, true);
    a.0.extend([0; PREFETCH_PADDING]);
    a.0
}
