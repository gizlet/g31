pub fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}
fn address(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

fn half(raw: u16) -> u32 {
    let sign = u32::from(raw & 0x8000) << 16;
    let fraction = u32::from(raw & 1023);
    sign | match (raw >> 10) & 31 {
        0 => ((fraction as f32) / 16_777_216.).to_bits(),
        31 => 0x7f800000 | fraction << 13,
        biased => (u32::from(biased) + 112) << 23 | fraction << 13,
    }
}

/// Decode the v7 format family and channel-count bits directly. The
/// production format enum is deliberately unavailable to this model.
fn convert(attribute: u32, format: u32, pixel: &[u8]) -> [u32; 4] {
    let channels = ((format >> 3) & 3) as usize + 1;
    let family = format & !0x18;
    assert_eq!((attribute >> 10) & 4095, if channels < 4 { 16 } else { 0 });
    // Buffer RGB is only legal for 32-bit components in the ES profile.
    assert!(channels != 3 || matches!(family, 133 | 167 | 197));
    let bytes = match family {
        131 | 163 | 195 => 1,
        132 | 164 | 196 | 199 => 2,
        133 | 167 | 197 => 4,
        _ => panic!("unsupported v7 texel format"),
    };
    assert_eq!(pixel.len(), channels * bytes);
    // LD_CVT writes 32-bit words according to the descriptor's native
    // register class. The shader's explicit casts happen afterwards.
    let alpha = if matches!(family,131..=133|195..=197) {
        1
    } else {
        1f32.to_bits()
    };
    let mut out = [0, 0, 0, alpha];
    for (channel, src) in out.iter_mut().zip(pixel.chunks_exact(bytes)) {
        *channel = match family {
            131 => u32::from(src[0]),
            132 => u32::from(u16::from_le_bytes(src.try_into().unwrap())),
            195 => i32::from(src[0] as i8) as u32,
            196 => i32::from(i16::from_le_bytes(src.try_into().unwrap())) as u32,
            163 => (f32::from(src[0]) / 255.).to_bits(),
            164 => (f32::from(u16::from_le_bytes(src.try_into().unwrap())) / 65535.).to_bits(),
            199 => half(u16::from_le_bytes(src.try_into().unwrap())),
            133 | 167 | 197 => word(src, 0),
            _ => unreachable!(),
        };
    }
    out
}

/// Four independent GPU regions. Decode the linked entry point, table,
/// staged size and index from the submitted bytes.
pub struct Memory<'a> {
    pub geometry: u64,
    pub shader: (u64, &'a [u8]),
    pub descriptor: (u64, &'a [u8]),
    pub data: (u64, &'a [u8]),
}
impl Memory<'_> {
    pub fn run(&self, job: &[u8]) -> ([u32; 4], usize) {
        let (result, read) = self.execute(job);
        (result, read.expect("expected a texel load"))
    }
    pub fn execute(&self, job: &[u8]) -> ([u32; 4], Option<usize>) {
        let (code_base, code) = self.shader;
        let (descriptor_base, table) = self.descriptor;
        let (source_base, memory) = self.data;
        assert_eq!(address(job, 376), self.geometry + 512);
        assert_eq!(word(job, 520), 0);
        assert_eq!(&job[352..368], &[0; 16]);
        let binding = if table.is_empty() {
            assert_eq!((descriptor_base, source_base, memory.len()), (0, 0, 0));
            assert_eq!(word(job, 524) & 65535, 0);
            assert_eq!(&job[384..400], &[0; 16]);
            None
        } else {
            assert_ne!(descriptor_base, 0);
            assert_eq!(word(job, 524) & 65535, 1);
            assert_eq!(address(job, 384), descriptor_base);
            assert_eq!(address(job, 392), descriptor_base + 32);
            assert_eq!(&table[16..32], &[0; 16]);
            let attribute = word(table, 32);
            assert_eq!(attribute & 1023, 0);
            assert_eq!(word(table, 36), 0);
            let stride = word(table, 8) as usize;
            let bytes = word(table, 12) as usize;
            let gpu = address(table, 0);
            assert_eq!(gpu & 63, 1);
            let base = ((gpu & !63) - source_base) as usize;
            Some((attribute, stride, bytes, base))
        };
        let push = (address(job, 368) - self.geometry) as usize;
        let pairs = (word(job, 560) >> 15) & 127;
        let start = (address(job, 512) - code_base) as usize;
        let mut r = [0xdeadbeef; 16];
        let mut addr = None;
        let mut msg = 0;
        let mut alpha = false;
        let mut out = None;
        for c in code[start..].as_chunks::<16>().0 {
            let (a, b, x, d) = (word(c, 0), word(c, 4), word(c, 8), word(c, 12));
            assert_eq!(a & 0xf8, 0x48);
            let fma = (b >> 11) | (x & 3) << 21;
            let add = (x >> 2) & 0x1ffff | (a & 7) << 17;
            let sr = (d >> 5) & 63;
            assert_eq!((d >> 22) & 31, msg);
            let regs = [(a >> 28) | ((b & 1) << 4), (b >> 1) & 63, (a >> 22) & 63];
            let read = |s: u32| match s & 7 {
                id @ 0..=2 => r[regs[id as usize] as usize],
                3 => 0,
                id @ (4 | 5) => {
                    let pair = ((a >> 8) & 255).checked_sub(128).unwrap();
                    assert!(pair < pairs);
                    word(job, push + (8 * pair + 4 * (id & 1)) as usize)
                }
                _ => panic!("unknown port"),
            };
            let dst = ((a >> 16) & 63) as usize;
            match add {
                0x3cbc0 | 0x3cbc8 => {
                    assert_eq!((msg, fma, (b >> 3) & 15), (0, 0x701963, 13));
                    assert_eq!((a >> 8) & 255, 0);
                    let value = read(add);
                    r[dst] = if add == 0x3cbc0 {
                        (value as i32 as f32).to_bits()
                    } else {
                        (value as f32).to_bits()
                    };
                }
                0x3cbc4 | 0x3cbc5 => {
                    assert_eq!((msg, fma, (b >> 3) & 15), (0, 0x701963, 13));
                    r[dst] = (read(add) as i32 as f32).to_bits();
                }
                0x3d964 if fma & !63 == 0x0400c0 => {
                    r[dst] = (f32::from_bits(read(fma)) * f32::from_bits(read(fma >> 3))).to_bits();
                }
                0x3d964 if fma & !63 == 0x73c0c0 => {
                    assert_eq!(msg, 0);
                    assert!(fma & 7 < 2 && (fma >> 3) & 7 < 2);
                    r[dst] = read(fma).wrapping_mul(read(fma >> 3));
                }
                0x3d964 if fma & 0x7ff838 == 0x335018 => {
                    assert_eq!(msg, 0);
                    assert_eq!((fma >> 9) & 3, 0);
                    let count = read(fma >> 6) & 255;
                    assert!(count < 32);
                    r[dst] = ((read(fma) as i32) >> count) as u32;
                }
                0x3d964 if matches!(fma & !0x1ff, 0x307000 | 0x317000 | 0x319000 | 0x325000) => {
                    assert_eq!(msg, 0);
                    let count = read(fma >> 6) & 255;
                    assert!(count < 32);
                    let x = read(fma);
                    let y = read(fma >> 3);
                    r[dst] = match fma & !0x1ff {
                        0x307000 => (x >> count) | y,
                        0x317000 => (x << count) | y,
                        0x319000 => (x << count) & y,
                        0x325000 => (x << count) ^ y,
                        _ => unreachable!(),
                    };
                }
                op if matches!(op & !63, 0xbc600 | 0xbd600) => {
                    assert_eq!((msg, fma), (0, 0x701963));
                    assert!(op & 7 < 2 && (op >> 3) & 7 < 2);
                    let (x, y) = (read(op), read(op >> 3));
                    r[dst] = if op & !63 == 0xbc600 {
                        x.wrapping_add(y)
                    } else {
                        x.wrapping_sub(y)
                    };
                }
                0x3d964 if fma & !7 == 0x701968 => r[dst] = read(fma),
                0x3d964 if fma & !63 == 0x2c0000 => {
                    r[dst] = (f32::from_bits(read(fma)) + f32::from_bits(read(fma >> 3))).to_bits();
                }
                0x3d964 if fma & !0xfff == 0x2e7000 => {
                    r[dst] = if read(fma) >= read(fma >> 3) {
                        read(fma >> 6)
                    } else {
                        read(fma >> 9)
                    };
                }
                0xc8023 => {
                    let (attribute, stride, bytes, base) =
                        binding.expect("LEA_ATTR without a buffer view");
                    let fmt = attribute >> 22;
                    // DTSEL_IMM.attribute_1 forwards r9 to LEA_ATTR's
                    // same-tuple input. FAU zero supplies instance zero.
                    assert_eq!((msg, sr, fma, (a >> 8) & 255), (2, 4, 0x70f3e0, 0));
                    assert_eq!(regs[0], 9);
                    assert_ne!(d & (1 << 11), 0);
                    let index = read(fma) as usize;
                    assert!(index < bytes / stride, "out-of-bounds LEA_ATTR");
                    let ptr = base + stride * index;
                    assert!(ptr + stride <= memory.len());
                    addr = Some(ptr);
                    r[4..7].copy_from_slice(&[ptr as u32, 0, fmt]);
                }
                0xc9688 => {
                    let (attribute, stride, _, _) = binding.expect("LD_CVT without a buffer view");
                    assert_eq!((msg, sr, fma, regs), (5, 0, 0x701963, [4, 5, 6]));
                    assert_ne!(d & (1 << 11), 0);
                    let at = read(add) as usize;
                    assert_eq!(read(add >> 3), 0);
                    assert_eq!(Some(at), addr);
                    let rgba = convert(attribute, read(add >> 6), &memory[at..at + stride]);
                    r[..4].copy_from_slice(&rgba);
                }
                0xc8f41 => {
                    assert_eq!(msg, 13);
                    alpha = true;
                }
                0xca960 => {
                    assert!(alpha);
                    assert_eq!(msg, 9);
                    out = Some(r[..4].try_into().unwrap());
                }
                _ => panic!("unknown v7 clause {add:x} {fma:x}"),
            }
            msg = d >> 27;
            if (x >> 30) | ((d & 1) << 2) == 0 {
                break;
            }
        }
        (out.unwrap(), addr)
    }
}
