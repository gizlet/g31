//! The source uses an independent pitch. No candidate address reaches a
//! memory instruction until both coordinate checks have passed.
use super::{ADD_NOP, Alu, Builder, Error, FMA_NOP, NEXT, clause, full_ports};

const LOAD: u128 = 5;
const WAIT: u128 = 1 << 24;

impl Builder {
    fn mask(&mut self, reg: u8) -> Result<(), Error> {
        // CSEL.u32.ge reg, coord, u9.{x,y}, #0, reg
        for (coord, selector) in [(60, 4), (61, 5)] {
            let (r, s) = full_ports(reg, &[coord, reg], false)?;
            let op = 0x2e7000 | (s & 7) | selector << 3 | 3 << 6 | (s >> 3) << 9;
            self.emit(clause(r | 0x89, op, ADD_NOP, NEXT))?;
        }
        Ok(())
    }

    pub(super) fn load(&mut self) -> Result<(), Error> {
        let (r, s) = full_ports(1, &[60], false)?;
        self.emit(clause(
            r | 0x85,
            0x317000 | s | 3 << 3 | 5 << 6,
            ADD_NOP,
            NEXT,
        ))?;
        self.alu(2, Alu::Uniform(18))?;
        self.alu(2, Alu::Mul(61, 2))?;
        self.alu(2, Alu::Add(2, 1))?;
        // Redirect both out-of-bounds axes to byte zero in a validated
        // non-empty source. A discarded pitch product may have wrapped.
        self.mask(2)?;
        let (r, s) = full_ports(2, &[2], true)?;
        self.emit(clause(
            r | 0x88,
            FMA_NOP,
            0xbc620 | s,
            NEXT | WAIT | LOAD << 40,
        ))?;
        self.emit(clause(
            0x88 | (2 << 20) | (32 << 25),
            FMA_NOP,
            0x60c68,
            NEXT | (3 << 18) | WAIT | LOAD << 35,
        ))?;
        self.mask(3)?;

        self.alu(1, Alu::Uniform(20))?;
        self.alu(2, Alu::Uniform(21))?;
        for lane in 0..4 {
            if self.lanes >> lane == 0 {
                break;
            }
            if lane != 0 {
                // RSHIFT_OR.i32 r3, r3, #0, #8
                let (r, s) = full_ports(3, &[3], false)?;
                self.emit(clause(
                    r | 0x86,
                    0x307000 | s | 3 << 3 | 4 << 6,
                    ADD_NOP,
                    NEXT,
                ))?;
            }
            if self.lanes & (1 << lane) != 0 {
                // RSHIFT_AND.i32 r5, r3, #255, #0
                let (r, s) = full_ports(5, &[3], false)?;
                self.emit(clause(
                    r | 0x8a,
                    0x309000 | s | 5 << 3 | 3 << 6,
                    ADD_NOP,
                    NEXT,
                ))?;
                self.alu(
                    5,
                    Alu::IntegerToFloat {
                        src: 5,
                        signed: false,
                    },
                )?;
                // A single multiply by rounded 1/255 misses some values by
                // one ulp. With the residual, all 256 match f32(n / 255).
                self.alu(4, Alu::FMul(5, 2))?;
                self.alu(12 + lane, Alu::Fma(5, 1, 4))?;
            }
        }
        Ok(())
    }
}
