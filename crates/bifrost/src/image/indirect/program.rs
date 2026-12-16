//! A single v7 lane. No float conversion of the command or invocation
//! words. The maximal image rectangle can require 26 packed bits.
use super::Error;
use crate::isa::{ADD_NOP, FMA_NOP, PREFETCH_PADDING, clause, full_ports};
use std::sync::OnceLock;

const NEXT: u128 = 3 << 11 | 1 << 16;
const LOAD: u32 = 0x60c68;
const STORE: u32 = 0x62c68;
const STORE_PAIR: u32 = 0x62e68;

/// Shared executable only. The helper's JM data and its successor are
/// private to each submission.
pub fn kernel() -> Result<&'static [u8], Error> {
    static CODE: OnceLock<Result<Vec<u8>, Error>> = OnceLock::new();
    CODE.get_or_init(compile).as_deref().map_err(|e| *e)
}

// R is a work register. U counts FAU words beginning at u0.w0. A single
// tuple can access both halves of exactly one FAU pair. Z is FMA zero.
#[derive(Clone, Copy)]
enum Source {
    R(u8),
    U(u8),
    Z,
}
use Source::*;

struct Program(Vec<u8>);
impl Program {
    fn op(&mut self, dst: u8, opcode: u32, src: &[Source]) -> Result<(), Error> {
        let add = matches!(opcode, 0xbc600 | 0xbd600);
        let mut regs = [0; 3];
        let mut n = 0;
        let mut pair = None;
        for &s in src {
            match s {
                R(r) => {
                    *regs.get_mut(n).ok_or(Error::InvalidRegister)? = r;
                    n += 1;
                }
                U(k) => {
                    if pair.replace(k / 2).is_some_and(|p| p != k / 2) {
                        return Err(Error::InvalidUniform);
                    }
                }
                Z => (),
            }
        }
        let (mut ports, mut selectors) = full_ports(dst, &regs[..n], add)?;
        if let Some(p) = pair {
            ports |= u128::from(128 + p);
        }
        let mut op = opcode;
        for (i, &s) in src.iter().enumerate() {
            let id = match s {
                R(_) => {
                    let p = selectors & 7;
                    selectors >>= 3;
                    p
                }
                U(k) => 4 + u32::from(k & 1),
                Z => 3,
            };
            op |= id << (3 * i);
        }
        let (fma, alu) = if add { (FMA_NOP, op) } else { (op, ADD_NOP) };
        self.0.extend(clause(ports, fma, alu, NEXT));
        Ok(())
    }
    fn gt(&mut self, dst: u8, src: [Source; 4]) -> Result<(), Error> {
        self.op(dst, 0x2e6000, &src)
    }
    fn add(&mut self, dst: u8, x: Source, y: Source) -> Result<(), Error> {
        self.op(dst, 0xbc600, &[x, y])
    }
    fn sub(&mut self, dst: u8, x: Source, y: Source) -> Result<(), Error> {
        self.op(dst, 0xbd600, &[x, y])
    }
    fn mov(&mut self, dst: u8, x: Source) -> Result<(), Error> {
        self.op(dst, 0x701968, &[x])
    }
    fn pack(&mut self, dst: u8, x: u8, shift: Source) -> Result<(), Error> {
        self.op(dst, 0x317000, &[R(x), R(dst), shift])
    }
    fn mem(&mut self, opcode: u32, stage: u8, last: bool) -> Result<(), Error> {
        // Advertise the message in the preceding clause, wait on slot 0
        // and keep staging live through a nonterminal store.
        let load = opcode == LOAD;
        let msg = if load { 5u8 } else { 6 };
        *self.0.last_mut().ok_or(Error::InvalidJob)? |= msg << 3;
        let mut header = (u128::from(msg) << 35) | (u128::from(stage) << 18);
        if !last {
            header |= NEXT | 1 << 24 | u128::from(!load) << 17;
        }
        // r0 + upper word of u1 (arguments) or u0 (consumer +16).
        let ports = (32 << 25) | 0x80 | u128::from(load);
        self.0.extend(clause(ports, FMA_NOP, opcode, header));
        Ok(())
    }
}

fn compile() -> Result<Vec<u8>, Error> {
    let mut a = Program(Vec::new());
    a.0.try_reserve_exact(48 * 16 + PREFETCH_PADDING)
        .map_err(|_| Error::InvalidScratch)?;
    // LOAD.i32 three times. The argument offset need only be 4-aligned.
    a.mov(0, U(2))?;
    for d in 1..=3 {
        if d != 1 {
            a.add(0, R(0), U(8))?;
        }
        a.mem(LOAD, d, false)?;
    }
    // r4 is validity independent of zero axes. r5 additionally requires
    // nonzero X, Y and Z. A malformed NULL receives a distinct marker.
    a.gt(4, [R(1), U(6), Z, U(7)])?;
    a.gt(4, [R(2), U(6), Z, R(4)])?;
    a.gt(4, [R(3), U(7), Z, R(4)])?;
    a.gt(5, [R(1), Z, R(4), Z])?;
    a.gt(5, [R(2), Z, R(5), Z])?;
    a.gt(5, [R(3), Z, R(5), Z])?;
    a.gt(6, [R(5), Z, U(10), U(11)])?;
    a.gt(4, [R(4), Z, Z, U(9)])?;

    // Positive counts are clipped to entire groups covering the image.
    // Use a harmless 1x1 candidate on NULL so even unused shifts are valid.
    for (coord, limit, width) in [(1, 4, 7), (2, 5, 8)] {
        a.gt(coord, [R(5), Z, R(coord), U(7)])?;
        a.gt(coord, [R(coord), U(limit), U(limit), R(coord)])?;
        a.sub(coord, R(coord), U(7))?;
        // CLZ.u32 without the mask modifier. 32 - CLZ(0) gives 0.
        a.op(width, 0x701fd0, &[R(coord)])?;
        a.sub(width, U(13), R(width))?;
    }
    a.add(7, U(12), R(7))?; // workgroup Y shift
    a.add(8, R(7), R(8))?; // workgroup Z shift
    a.mov(10, U(14))?;
    a.pack(10, 1, U(12))?;
    a.pack(10, 2, R(7))?;
    a.mov(11, U(15))?;
    a.pack(11, 7, U(16))?;
    a.pack(11, 8, U(17))?;
    a.gt(10, [R(5), Z, R(10), R(4)])?;
    a.gt(11, [R(5), Z, R(11), Z])?;

    // Only these three words are mutable. Publish the type last.
    a.mov(0, U(0))?;
    a.add(0, R(0), U(16))?;
    a.mem(STORE_PAIR, 10, false)?;
    a.mov(0, U(0))?;
    a.mem(STORE, 6, true)?;
    a.0.resize(a.0.len() + PREFETCH_PADDING, 0);
    Ok(a.0)
}
