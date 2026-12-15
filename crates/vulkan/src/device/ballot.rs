//! A broadcast can use a literal, a specialized constant or a dynamically
//! uniform ID. Check the SPIR-V requirements before lookup and the core's
//! full reflection before recording any command.
use super::*;
use g31_abi as abi;

const WIDE: u32 = abi::BALLOT_EXTENDED
    | abi::BALLOT_INT8
    | abi::BALLOT_INT16
    | abi::BALLOT_FLOAT16
    | abi::BALLOT_INT64;

pub(super) fn enabled(f: features::Enabled) -> u32 {
    let mut mask = 0;
    for (on, bit) in [
        (f.dynamic_id, abi::BALLOT_DYNAMIC),
        (f.extended_types, abi::BALLOT_EXTENDED),
        (f.int8, abi::BALLOT_INT8),
        (f.int16, abi::BALLOT_INT16),
        (f.float16, abi::BALLOT_FLOAT16),
        (f.int64, abi::BALLOT_INT64),
        (f.maintenance4, abi::BALLOT_MAINTENANCE4),
    ] {
        if on {
            mask |= bit;
        }
    }
    mask
}

/// Classify only the operand forms accepted by the structured compiler.
/// Each stage is bounded to 32768 words. A fixed bitset avoids allocation
/// based on an untrusted SPIR-V ID bound, including during blob import.
pub(super) fn requirements(words: &[u32]) -> u32 {
    let mut constants = [0u64; 64];
    let mut result = 0;
    let mut code = &words[5..];
    while let Some(&word) = code.first() {
        let n = (word >> 16) as usize;
        let Some(args) = code.get(1..n) else { break };
        match (word as u16, args) {
            // The packed profile uses all four extended operand types.
            (17, [9 | 11 | 22 | 39]) => result |= WIDE,
            (43 | 50, [_, id, ..]) if *id < 4096 => constants[*id as usize / 64] |= 1 << (*id % 64),
            (337, [_, _, _, _, id])
                if *id >= 4096 || constants[*id as usize / 64] & (1 << (*id % 64)) == 0 =>
            {
                result |= abi::BALLOT_DYNAMIC
            }
            (331, [_, 38, ..]) => result |= abi::BALLOT_MAINTENANCE4,
            _ => (),
        }
        code = &code[n..];
    }
    result
}

pub(super) fn validate(d: &Logical, info: abi::BallotInfo) -> Result {
    if info.requires & !d.ballot_mask != 0 {
        return Err(UNSUPPORTED);
    }
    // Fixed sources don't consume push word zero even when the interface
    // still declares it. A dynamic SSA constant may also need no source word.
    if info.push_mask & !info.declared_push_mask != 0
        || !matches!(
            (info.stride, info.declared_push_mask),
            (128, 2 | 3) | (64, 1)
        )
    {
        return Err(INVALID);
    }
    let wide = info.requires & WIDE;
    match (info.stride, info.push_bytes, info.push_mask) {
        (128, 8, 2 | 3) if wide == 0 => (),
        (64, 4, 0 | 1) if wide == WIDE => (),
        _ => return Err(INVALID),
    }
    if info.push_mask & 1 != 0 && info.requires & abi::BALLOT_DYNAMIC == 0 {
        return Err(INVALID);
    }
    Ok(())
}
