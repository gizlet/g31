//! Read the actual format-0 tuples and format-12 constants. Evaluate
//! individual ALU instructions on a register vector, with the two tile
//! messages checked against caller-supplied data at the ABI boundary.
//! This test does not create a framebuffer or rasterize geometry.
use g31_bifrost::isa::{PREFETCH_PADDING, blend::MAX_BYTES};

fn word(bytes: &[u8]) -> u128 {
    u128::from_le_bytes(bytes[..16].try_into().unwrap())
}

#[derive(Clone, Copy, Debug)]
pub struct Inputs {
    pub src: [f32; 4],
    pub secondary: [f32; 4],
    pub dst: [u8; 4],
    pub rt: u8,
    pub sample: Option<u8>,
    pub link: u32,
    /// How the tile has to be read and written.
    pub conversion: u32,
    /// The color in a tile without bytes, instead of `dst`.
    pub tile: Option<[f32; 4]>,
    /// No other color can follow.
    pub alone: bool,
}

impl Inputs {
    /// The color in the tile.
    pub fn previous(self) -> [f32; 4] {
        self.tile
            .unwrap_or_else(|| self.dst.map(|v| f32::from(v) / 255.))
    }
    pub fn run(self, program: &[u8]) -> [f32; 4] {
        assert!(program.len().is_multiple_of(16) && program.len() <= MAX_BYTES);
        let (mut stream, padding) = program.split_at(program.len() - PREFETCH_PADDING);
        assert_eq!(padding, [0; 112]);
        let mut regs = [0x7fc0_0000; 64];
        regs[..4].copy_from_slice(&self.src.map(f32::to_bits));
        regs[4..8].copy_from_slice(&self.secondary.map(f32::to_bits));
        regs[48] = self.link;
        regs[60] = 0xdead_beef;
        regs[61] = 0xffe0_4321 | (u32::from(self.sample.unwrap_or(17)) << 16);
        let mut announced = 0;
        let mut events = Vec::new();
        let mut stage = None;
        while !stream.is_empty() {
            let b = word(stream);
            stream = &stream[16..];
            let field = |start: u32, width: u32| ((b >> start) & ((1u128 << width) - 1)) as u32;
            assert_eq!(field(3, 3), 1);
            assert_eq!(field(7, 1), 0);
            let fau = field(8, 8);
            let ec = if field(6, 1) == 0 {
                let quad = word(stream);
                stream = &stream[16..];
                assert_eq!(quad & 255, 0x70);
                assert_eq!(fau >> 4, 4);
                let n0 = (quad >> 64) & 15;
                let n1 = quad >> 124;
                assert_eq!(n0, n1, "unexpected PC-relative constant");
                ((quad >> 4) as u64 & !15) | u64::from(fau & 15)
            } else {
                assert_eq!(fau, 0, "unexpected uniform or injected descriptor");
                0
            };
            let mut mode = field(39, 4);
            let mut a = field(28, 5);
            let mut c = field(33, 6);
            if mode == 0 {
                mode = c >> 2;
                a = if c & 2 != 0 { 64 } else { a | ((c & 1) << 5) };
                c = 64;
            } else {
                assert!(a < c);
            }
            let dst = field(16, 6) as usize;
            let third = field(22, 6) as usize;
            if mode == 3 {
                assert!(third < 16, "third source outside the blend work registers");
                assert!(c < 16 && a < 16 && third != a as usize && third != c as usize);
            } else {
                assert_eq!(third, dst);
            }
            assert!(dst < 16, "clobbers high registers");
            // Colors that follow can have values there.
            assert!(self.alone || !(4..8).contains(&dst), "clobbers r{dst}");
            let arg = |n: u32| match n & 7 {
                0 => regs[a as usize],
                1 => regs[c as usize],
                2 if mode == 3 => regs[third],
                3 => 0, // FMA zero
                4 => ec as u32,
                5 => (ec >> 32) as u32,
                _ => panic!("illegal selector for a one-tuple clause"),
            };
            let fma = field(43, 23);
            let add = field(66, 17) | (field(0, 3) << 17);
            let msg = field(118, 5);
            assert_eq!(msg, announced);
            announced = field(123, 5);
            assert_eq!(field(115, 3), 0);
            assert_eq!(
                field(107, 8),
                u32::from(msg != 0),
                "missing scoreboard wait"
            );
            assert_eq!(field(100, 1), u32::from(msg == 9));
            assert_eq!(field(94, 3), if stream.is_empty() { 0 } else { 3 });
            assert_eq!(field(99, 1), u32::from(!stream.is_empty()));
            if fma != 0x701963 {
                assert_eq!((msg, add), (0, 0x3d964));
                assert!(matches!(mode, 3 | 9));
                let x = arg(fma);
                let y = arg(fma >> 3);
                let neg = |v: u32, bit: u32| {
                    if fma & (1u32 << bit) != 0 {
                        -f32::from_bits(v)
                    } else {
                        f32::from_bits(v)
                    }
                };
                let out = match fma {
                    _ if fma & 0x7ffff8 == 0x701968 => x,
                    _ if fma & 0x7fc000 == 0x2e0000 => {
                        // Bifrost ISA.xml CSEL.f32: the comparison ports
                        // exclude register selector 2. LT/LE/NE require
                        // the assembler to exchange the operands.
                        assert_ne!(fma & 7, 2);
                        assert_ne!((fma >> 3) & 7, 2);
                        let (x, y) = (f32::from_bits(x), f32::from_bits(y));
                        let choose = match (fma >> 12) & 3 {
                            0 => x == y,
                            1 => x > y,
                            2 => x >= y,
                            _ => panic!("reserved CSEL comparison"),
                        };
                        let yes = arg(fma >> 6);
                        let no = arg(fma >> 9);
                        if choose { yes } else { no }
                    }
                    _ if fma & 0x7e0000 == 0x2c0000 => {
                        let sum = neg(x, 7) + neg(y, 8);
                        match (fma >> 15) & 3 {
                            0 => sum,
                            2 => sum.clamp(-1., 1.),
                            3 => sum.clamp(0., 1.),
                            _ => panic!("unsupported clamp"),
                        }
                        .to_bits()
                    }
                    _ if fma & !63 == 0x400c0 => (f32::from_bits(x) * f32::from_bits(y)).to_bits(),
                    _ if fma & 0x7c0000 == 0 => {
                        let z = arg(fma >> 6);
                        let res = f32::from_bits(x).mul_add(f32::from_bits(y), f32::from_bits(z));
                        match (fma >> 15) & 3 {
                            0 => res,
                            2 => res.clamp(-1., 1.),
                            3 => res.clamp(0., 1.),
                            _ => panic!("unsupported FMA clamp"),
                        }
                        .to_bits()
                    }
                    _ if fma & 0x7fd800 == 0x325000 => {
                        let r = (x << arg(fma >> 6)) ^ y;
                        if fma & (1 << 13) != 0 { !r } else { r }
                    }
                    _ => {
                        let shift = arg(fma >> 6);
                        let p = fma & (1 << 14) != 0;
                        let n = fma & (1 << 15) != 0;
                        match fma & 0x7f3800 {
                            0x301000 | 0x311000 => {
                                let a = if fma & (1 << 16) == 0 {
                                    x >> shift
                                } else {
                                    x << shift
                                };
                                let r = a & if p { !y } else { y };
                                if n { r } else { !r }
                            }
                            0x313000 => {
                                let r = (x << shift) | if p { y } else { !y };
                                if n { !r } else { r }
                            }
                            _ => panic!("unexpected FMA {fma:#x}"),
                        }
                    }
                };
                regs[dst] = out;
            } else if mode == 13 && msg == 0 {
                regs[dst] = match add & !7 {
                    0x66000 | 0x66100 => {
                        // FRCP/FRSQ.f32 with neither sign nor widening
                        // modifiers. Round the ideal result once to f32.
                        assert_ne!(add & 7, 3);
                        let input = f64::from(f32::from_bits(arg(add)));
                        assert!(
                            input.is_finite() && input > 0.,
                            "invalid guarded reciprocal {input}"
                        );
                        let n = if add & (1 << 8) != 0 {
                            input.sqrt()
                        } else {
                            input
                        };
                        (n.recip() as f32).to_bits()
                    }
                    0x3c988 => f32::from_bits(arg(add)).round_ties_even() as u32,
                    0x3cb88 => f32::from(arg(add) as u8).to_bits(),
                    0x3cbc8 => (arg(add) as f32).to_bits(),
                    _ => {
                        let x = f32::from_bits(arg(add));
                        let y = f32::from_bits(arg(add >> 3));
                        match add & !63 {
                            0x10000 => x.min(y).to_bits(),
                            0 => x.max(y).to_bits(),
                            _ => panic!("unexpected ADD {add:#x}"),
                        }
                    }
                };
            } else {
                events.push(msg);
                match msg {
                    10 => {
                        assert_eq!((mode, add & !511, field(101, 6)), (8, 0xcb600, 8));
                        let pi = 0xff00_0000
                            | u32::from(self.rt) << 8
                            | u32::from(self.sample.unwrap_or(0));
                        assert_eq!(
                            (arg(add), arg(add >> 3), arg(add >> 6)),
                            (pi, 15, self.conversion)
                        );
                        regs[8..12].copy_from_slice(&self.previous().map(f32::to_bits));
                    }
                    9 => {
                        assert_eq!((mode, add & !511, field(101, 6)), (13, 0xca800, 0));
                        assert_eq!(arg(add), 0xdead_beef);
                        assert_eq!(arg(add >> 3), 0x19 | u32::from(self.rt) << 16);
                        assert_eq!(arg(add >> 6), self.conversion);
                        stage = Some(std::array::from_fn(|i| f32::from_bits(regs[i])));
                        regs[dst] = 0; // Normal link destination, independent of r48.
                    }
                    0 => {
                        assert_eq!((mode, add & 0xffe3f), (8, 0x6fe34));
                        assert_eq!(arg(add >> 6), self.link);
                        assert!(stream.is_empty());
                    }
                    _ => panic!("unexpected message {msg}"),
                }
            }
        }
        assert_eq!(events, [10, 9, 0]);
        assert_eq!(announced, 0);
        stage.unwrap()
    }
}
