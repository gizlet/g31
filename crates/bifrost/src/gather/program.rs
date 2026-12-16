//! One format-0 clause per operation. Keep the raw index in r1 for
//! both bounds checks. FAU selectors here count words starting at u0.
use super::{CODE_BYTES, Error};
use crate::isa::{ADD_NOP, Alu, FMA_NOP, clause, full_alu, full_ports};

type Clause = [u8; 16];
const NEXT: u128 = 3 << 11 | 1 << 16;
const LOAD: u8 = 5;
const STORE: u8 = 6;
const LOAD_U16: u32 = 0x63200;
const LOAD_U32: u32 = 0x60c00;
const STORE_32: u32 = 0x62c00;
const STORE_64: u32 = 0x62e00;

fn uniform(word: u8) -> (u128, u32) {
    (u128::from(128 + word / 2), 4 + u32::from(word & 1))
}

fn mul(dst: u8, left: u8, word: u8) -> Result<Clause, Error> {
    let (ports, src) = full_ports(dst, &[left], false)?;
    let (pair, selector) = uniform(word);
    Ok(clause(
        ports | pair,
        0x73c0c0 | src | selector << 3,
        ADD_NOP,
        NEXT,
    ))
}
fn add(dst: u8, left: u8, word: u8) -> Result<Clause, Error> {
    let (ports, src) = full_ports(dst, &[left], true)?;
    let (pair, selector) = uniform(word);
    Ok(clause(
        ports | pair,
        FMA_NOP,
        0xbc600 | src | selector << 3,
        NEXT,
    ))
}
fn select(dst: u8, x: u8, y: u8, yes: Option<u8>, no: u8) -> Result<Clause, Error> {
    let (ports, src) = match yes {
        Some(r) => full_ports(dst, &[x, y, r], false)?,
        None => {
            let (ports, src) = full_ports(dst, &[x, y], false)?;
            (ports, src | 3 << 6) // FMA source 3 supplies zero.
        }
    };
    let (pair, selector) = uniform(no);
    Ok(clause(
        ports | pair,
        0x2e7000 | src | selector << 9,
        ADD_NOP,
        NEXT,
    ))
}

// The previous clause announces this memory operation. The successor
// waits on scoreboard slot zero before reusing its staging registers.
fn before(mut c: Clause, message: u8) -> Clause {
    c[15] |= message << 3;
    c
}
fn memory(op: u32, stage: u8, low: u8, high_pair: u8, last: bool) -> Clause {
    let store = matches!(op, STORE_32 | STORE_64);
    let msg = if store { STORE } else { LOAD };
    let ports = (32 << 25) | u128::from(low) << 20 | u128::from(128 + high_pair);
    let mut header = (u128::from(msg) << 35) | (u128::from(stage) << 18);
    if !last {
        header |= NEXT | 1 << 24 | u128::from(store) << 17;
    }
    clause(ports, FMA_NOP, op | 0x68, header)
}

pub(super) fn encode(width: u32) -> Result<[u8; CODE_BYTES], Error> {
    let read = match width {
        2 => LOAD_U16,
        4 => LOAD_U32,
        _ => return Err(Error::InvalidExtent),
    };
    let body = [
        // r60 is the invocation index. A final 16-bit index must
        // never require the following halfword to be accessible.
        mul(0, 60, 9)?,
        before(add(0, 0, 2)?, LOAD),
        memory(read, 1, 0, 1, false),
        full_alu(2, Alu::Uniform(4))?,
        full_alu(3, Alu::Uniform(5))?,
        full_alu(4, Alu::Sub(1, 2))?,
        mul(4, 4, 8)?,
        add(4, 4, 10)?,
        // r6 receives the selected address. Only dereference a complete
        // vec2 or the private zero pair, even if r4 wrapped modulo 2^32.
        select(5, 1, 2, Some(4), 4)?,
        before(select(6, 3, 1, Some(5), 4)?, LOAD),
        memory(LOAD_U32, 8, 6, 2, false),
        before(add(7, 6, 16)?, LOAD),
        memory(LOAD_U32, 9, 7, 2, false),
        // r11 reports one on either failed comparison. Store the exact
        // position bits first and a separate status for each invocation.
        select(10, 1, 2, None, 13)?,
        select(11, 3, 1, Some(10), 13)?,
        mul(12, 60, 12)?,
        before(add(12, 12, 0)?, STORE),
        memory(STORE_64, 8, 12, 0, false),
        mul(13, 60, 16)?,
        before(add(13, 13, 14)?, STORE),
        memory(STORE_32, 11, 13, 7, true),
    ];
    let mut code = [0; CODE_BYTES];
    code[..body.len() * 16].copy_from_slice(body.as_flattened());
    Ok(code)
}
