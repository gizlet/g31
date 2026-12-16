//! Test-only SPIR-V 1.3. Each variant matches the optimized glslang
//! output of counter.comp byte for byte, including the instruction count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Min,
    Max,
    And,
    Or,
    Xor,
    Exchange,
    CompSwap,
}

impl Op {
    pub fn opcode(self, signed: bool) -> u16 {
        match self {
            Self::Add => 234,
            Self::Min => {
                if signed {
                    236
                } else {
                    237
                }
            }
            Self::Max => {
                if signed {
                    238
                } else {
                    239
                }
            }
            Self::And => 240,
            Self::Or => 241,
            Self::Xor => 242,
            Self::Exchange => 229,
            Self::CompSwap => 230,
        }
    }
}

/// The counter is word zero. Push step at byte 0, and for CAS also
/// compare at byte 4. The returned stream starts at byte 4 of the SSBO.
pub fn module(signed: bool, returned: bool, op: Op) -> Vec<u8> {
    let cas = op == Op::CompSwap;
    let seed: &[u8] = match (signed, returned, cas) {
        (false, false, false) => include_bytes!("uint-add-discard.spv"),
        (false, true, false) => include_bytes!("uint-add-return.spv"),
        (true, false, false) => include_bytes!("int-add-discard.spv"),
        (true, true, false) => include_bytes!("int-add-return.spv"),
        (false, false, true) => include_bytes!("uint-cas-discard.spv"),
        (false, true, true) => include_bytes!("uint-cas-return.spv"),
        (true, false, true) => include_bytes!("int-cas-discard.spv"),
        (true, true, true) => include_bytes!("int-cas-return.spv"),
    };
    let mut code = seed.to_vec();
    let expected = if cas { Op::CompSwap } else { Op::Add };
    {
        // Walk instruction boundaries. Never rewrite a literal or an ID
        // whose low bits happen to equal OpAtomicIAdd.
        let mut at = 20;
        let mut seen = 0;
        while at < code.len() {
            let word = u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
            let len = (word >> 16) as usize;
            assert!(len != 0 && at + 4 * len <= code.len());
            if (227..=242).contains(&(word as u16)) {
                assert_eq!(word as u16, expected.opcode(signed));
                assert_eq!(len, if cas { 9 } else { 7 });
                if op != expected {
                    assert_eq!(expected, Op::Add);
                    code[at..at + 2].copy_from_slice(&op.opcode(signed).to_le_bytes());
                }
                assert_eq!(
                    u16::from_le_bytes(code[at..at + 2].try_into().unwrap()),
                    op.opcode(signed)
                );
                seen += 1;
            }
            at += 4 * len;
        }
        assert_eq!(seen, 1);
    }
    code
}
