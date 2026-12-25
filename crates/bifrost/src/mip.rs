//! Chained 2D JS1 compute 2x2 box-filter mipmap downsampler for linear planes
//! (`R8`, `RG8`, `RGB565`, `RGBA8`, `SRGB8_ALPHA8`).
//!
//! All kernels (scalar + wide 32-bit-store packed variants `R8x4`, `Rg8x2`,
//! `Rgb565x2`) fit in a single executable code BO cached once per `Device`.
//! Multiple mip steps (across one or many textures) are encoded into one
//! contiguous job-chain BO and submitted with a single JS1 ioctl.

use crate::{
    COMPUTE_BYTES, Error,
    compute::compute_record,
    double, end,
    image::Grid,
    isa::{
        ADD_NOP, Alu, Bitwise, FMA_NOP, PREFETCH_PADDING, clause, extended, full_alu, full_ports,
    },
    word,
};

const NEXT: u128 = (3 << 11) | (1 << 16);
const LOAD: u128 = 5;
const STORE: u128 = 6;
const WAIT: u128 = 1 << 24;
const STAGE_BARRIER: u128 = 1 << 17;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum MipFormat {
    R8 = 0,
    Rg8 = 1,
    Rgb565 = 2,
    Rgba8 = 3,
    Srgb8Alpha8 = 4,
}

impl MipFormat {
    pub const COUNT: usize = 5;

    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::R8 => 1,
            Self::Rg8 | Self::Rgb565 => 2,
            Self::Rgba8 | Self::Srgb8Alpha8 => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum KernelKind {
    R8 = 0,
    Rg8 = 1,
    Rgb565 = 2,
    Rgba8 = 3,
    Srgb8Alpha8 = 4,
    R8x4 = 5,
    Rg8x2 = 6,
    Rgb565x2 = 7,
}

impl KernelKind {
    const COUNT: usize = 8;
    const ALL: [Self; Self::COUNT] = [
        Self::R8,
        Self::Rg8,
        Self::Rgb565,
        Self::Rgba8,
        Self::Srgb8Alpha8,
        Self::R8x4,
        Self::Rg8x2,
        Self::Rgb565x2,
    ];
}

pub const KERNEL_COUNT: usize = KernelKind::COUNT;

/// All scalar and wide 2x2 box-filter compute kernels packed into one executable image.
pub struct MipCodePack {
    pub bytes: Vec<u8>,
    pub offsets: [u32; KERNEL_COUNT],
}

impl MipCodePack {
    pub fn build() -> Self {
        let mut bytes = Vec::with_capacity(8192);
        let mut offsets = [0u32; KERNEL_COUNT];
        for (i, kind) in KernelKind::ALL.into_iter().enumerate() {
            while !bytes.len().is_multiple_of(16) {
                bytes.push(0);
            }
            offsets[i] = bytes.len() as u32;
            let k = emit_kernel(kind);
            bytes.extend_from_slice(&k);
            bytes.extend([0u8; PREFETCH_PADDING]);
        }
        Self { bytes, offsets }
    }
}

/// One 2x2 downsample step (`src_size == 2 * dst_size`) in a chained JS1 batch.
#[derive(Clone, Copy, Debug)]
pub struct MipDesc {
    pub src: u64,
    pub src_stride: u32,
    pub dst: u64,
    pub dst_stride: u32,
    pub dst_size: [u32; 2],
    pub format: MipFormat,
    /// Wait on the immediately preceding compute job (`index = i`) before running.
    pub dep_prev: bool,
}

impl MipDesc {
    pub fn src_bytes(self) -> Result<u64, Error> {
        let [dw, dh] = self.dst_size;
        let bpp = self.format.bytes_per_pixel();
        let sw = dw.checked_mul(2).ok_or(Error::InvalidExtent)?;
        let sh = dh.checked_mul(2).ok_or(Error::InvalidExtent)?;
        let row = sw.checked_mul(bpp).ok_or(Error::InvalidStride)?;
        if self.src_stride < row {
            return Err(Error::InvalidStride);
        }
        u64::from(sh - 1)
            .checked_mul(u64::from(self.src_stride))
            .and_then(|v| v.checked_add(u64::from(row)))
            .ok_or(Error::InvalidAddress)
    }

    pub fn dst_bytes(self) -> Result<u64, Error> {
        let [dw, dh] = self.dst_size;
        let bpp = self.format.bytes_per_pixel();
        let row = dw.checked_mul(bpp).ok_or(Error::InvalidStride)?;
        if self.dst_stride < row {
            return Err(Error::InvalidStride);
        }
        u64::from(dh - 1)
            .checked_mul(u64::from(self.dst_stride))
            .and_then(|v| v.checked_add(u64::from(row)))
            .ok_or(Error::InvalidAddress)
    }

    fn select_kernel(self) -> (KernelKind, u32) {
        let [dw, _] = self.dst_size;
        let aligned4 = self.src.is_multiple_of(4)
            && self.src_stride.is_multiple_of(4)
            && self.dst.is_multiple_of(4)
            && self.dst_stride.is_multiple_of(4);
        match self.format {
            MipFormat::R8 if aligned4 && dw >= 4 && dw.is_multiple_of(4) => (KernelKind::R8x4, 4),
            MipFormat::Rg8 if aligned4 && dw >= 2 && dw.is_multiple_of(2) => (KernelKind::Rg8x2, 2),
            MipFormat::Rgb565 if aligned4 && dw >= 2 && dw.is_multiple_of(2) => {
                (KernelKind::Rgb565x2, 2)
            }
            MipFormat::R8 => (KernelKind::R8, 1),
            MipFormat::Rg8 => (KernelKind::Rg8, 1),
            MipFormat::Rgb565 => (KernelKind::Rgb565, 1),
            MipFormat::Rgba8 => (KernelKind::Rgba8, 1),
            MipFormat::Srgb8Alpha8 => (KernelKind::Srgb8Alpha8, 1),
        }
    }

    pub fn validate(self) -> Result<Grid, Error> {
        let [dw, dh] = self.dst_size;
        if dw == 0 || dh == 0 || dw > 4096 || dh > 4096 {
            return Err(Error::InvalidExtent);
        }
        // RG8 / RGB565 load 2 adjacent 16-bit pixels via aligned 32-bit LOAD.
        if matches!(
            self.format,
            MipFormat::Rg8 | MipFormat::Rgb565 | MipFormat::Rgba8 | MipFormat::Srgb8Alpha8
        ) && (!self.src.is_multiple_of(4) || !self.src_stride.is_multiple_of(4))
        {
            return Err(Error::Misaligned);
        }
        if matches!(self.format, MipFormat::Rgba8 | MipFormat::Srgb8Alpha8)
            && (!self.dst.is_multiple_of(4) || !self.dst_stride.is_multiple_of(4))
        {
            return Err(Error::Misaligned);
        }
        let sbytes = self.src_bytes()?;
        let dbytes = self.dst_bytes()?;
        let send = end(self.src, sbytes, 1)?;
        let dend = end(self.dst, dbytes, 1)?;
        // Address arithmetic adds low 32-bit offsets against fixed upper 32 bits.
        if (self.src >> 32) != ((send - 1) >> 32) || (self.dst >> 32) != ((dend - 1) >> 32) {
            return Err(Error::InvalidAddress);
        }
        if send > self.dst && self.src < dend {
            return Err(Error::Overlap);
        }
        let (_, px_per_thread) = self.select_kernel();
        let tw = dw / px_per_thread;
        let lx = (1u32 << tw.trailing_zeros()).min(8);
        let ly = (1u32 << dh.trailing_zeros()).min(8);
        Grid::new([tw / lx, dh / ly], [lx, ly])
    }
}

/// Encode `steps` as one chained JS1 compute job list into `out`.
pub fn encode_mip_chain(
    steps: &[MipDesc],
    job_va: u64,
    code_base_va: u64,
    code_offsets: &[u32; KERNEL_COUNT],
    code_len: usize,
    out: &mut [[u8; COMPUTE_BYTES]],
) -> Result<(), Error> {
    if steps.is_empty() || steps.len() != out.len() || steps.len() > u16::MAX as usize {
        return Err(Error::InvalidJob);
    }
    let jobs = job_va..end(job_va, size_of_val(out) as u64, 64)?;
    let shader = code_base_va..end(code_base_va, code_len as u64, 16)?;
    if (code_base_va >> 24) != ((shader.end - 1) >> 24) {
        return Err(Error::InvalidAddress);
    }
    if jobs.start < shader.end && shader.start < jobs.end {
        return Err(Error::Overlap);
    }

    let count = steps.len();
    for (i, (dest, &step)) in out.iter_mut().zip(steps).enumerate() {
        let grid = step.validate()?;
        let sbytes = step.src_bytes()?;
        let dbytes = step.dst_bytes()?;
        for (base, bytes) in [(step.src, sbytes), (step.dst, dbytes)] {
            for range in [&jobs, &shader] {
                if base < range.end && range.start < base + bytes {
                    return Err(Error::Overlap);
                }
            }
        }
        let gpu = job_va + (i * COMPUTE_BYTES) as u64;
        let (kind, _) = step.select_kernel();
        let code = code_base_va + u64::from(code_offsets[kind as usize]);
        let mut inputs = [0u32; 14];
        let n_inputs = match step.format {
            #[allow(clippy::excessive_precision)]
            MipFormat::Srgb8Alpha8 => {
                inputs[0] = step.src as u32;
                inputs[1] = (step.src >> 32) as u32;
                inputs[2] = step.src_stride;
                inputs[3] = step.dst_stride;
                // Perceptually weighted 3-FMA decode (pre-scaled by 0.25 / 255^k)
                // and 2-sqrt encode (pre-scaled by 255.0): max error <= 2 LSB.
                inputs[4] = 5.833_394e-9f32.to_bits(); // Uniform(4): A4
                inputs[5] = 2.245_587_8e-6f32.to_bits(); // Uniform(5): B4
                inputs[6] = 3.688_837_5e-5f32.to_bits(); // Uniform(6): C4
                inputs[7] = 1e-12f32.to_bits(); // Uniform(7): eps
                inputs[8] = (255.0f32 * 12.92).to_bits(); // Uniform(8): 255 * 12.92
                inputs[9] = (255.0f32 * 0.040_45).to_bits(); // Uniform(9): 255 * 0.04045
                inputs[10] = (255.0f32 * 0.694_643_45).to_bits(); // Uniform(10): 255 * e1
                inputs[11] = (255.0f32 * 0.405_112_62).to_bits(); // Uniform(11): 255 * e2
                inputs[12] = (255.0f32 * (-0.097_497_13)).to_bits(); // Uniform(12): 255 * e0
                inputs[13] = 255.0f32.to_bits(); // Uniform(13): 255.0
                14
            }
            _ => {
                inputs[0] = step.src as u32;
                inputs[1] = (step.src >> 32) as u32;
                inputs[2] = step.src_stride;
                inputs[3] = step.dst_stride;
                4
            }
        };
        *dest = compute_record(gpu, code, step.dst, &inputs[..n_inputs]);
        // 64-bit COMPUTE job; set barrier + dep_prev only when reading the
        // previous job's output so independent textures execute concurrently.
        let has_dep = i > 0 && step.dep_prev;
        word(
            dest,
            16,
            ((i as u32 + 1) << 16) | if has_dep { 0x109 } else { 0x009 },
        );
        word(dest, 20, if has_dep { i as u32 } else { 0 });
        if i + 1 < count {
            double(dest, 24, gpu + COMPUTE_BYTES as u64);
        }
        grid.encode(dest);
    }
    Ok(())
}

// ---------- Bifrost v7 ISA emitter for scalar & wide 2x2 mip kernels ----------

struct Asm {
    bytes: Vec<u8>,
    last_header: usize,
}

impl Asm {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(512),
            last_header: 0,
        }
    }

    fn emit16(&mut self, c: [u8; 16]) {
        self.last_header = self.bytes.len();
        self.bytes.extend_from_slice(&c);
    }

    fn emit32(&mut self, c: [u8; 32]) {
        self.last_header = self.bytes.len();
        self.bytes.extend_from_slice(&c);
    }

    fn alu(&mut self, dst: u8, op: Alu) {
        self.emit16(full_alu(dst, op).expect("valid bifrost ALU op"));
    }

    fn mov(&mut self, dst: u8, src: u8) {
        let (p, s) = full_ports(dst, &[src], false).unwrap();
        self.emit16(clause(p, 0x701968 | s, ADD_NOP, NEXT));
    }

    fn lit(&mut self, dst: u8, val: u32) {
        let (p, _) = full_ports(dst, &[], false).unwrap();
        self.emit32(extended(p, 0x70196c, ADD_NOP, NEXT, u64::from(val)));
    }

    fn add_u0_lo(&mut self, dst: u8, src: u8) {
        let (p, s) = full_ports(dst, &[src], true).unwrap();
        self.emit16(clause(p | 0x80, FMA_NOP, 0xbc620 | s, NEXT));
    }

    fn add_u1_lo(&mut self, dst: u8, src: u8) {
        let (p, s) = full_ports(dst, &[src], true).unwrap();
        self.emit16(clause(p | 0x81, FMA_NOP, 0xbc620 | s, NEXT));
    }

    fn add_imm(&mut self, dst: u8, src: u8, imm: u32, tmp: u8) {
        self.lit(tmp, imm);
        self.alu(dst, Alu::Add(src, tmp));
    }

    fn shl_imm(&mut self, dst: u8, src: u8, shift: u32) {
        let (p, s) = full_ports(dst, &[src], false).unwrap();
        self.emit32(extended(
            p,
            0x317000 | s | (3 << 3) | (4 << 6),
            ADD_NOP,
            NEXT,
            u64::from(shift),
        ));
    }

    fn shr_imm(&mut self, dst: u8, src: u8, shift: u32) {
        let (p, s) = full_ports(dst, &[src], false).unwrap();
        self.emit32(extended(
            p,
            0x307000 | s | (3 << 3) | (4 << 6),
            ADD_NOP,
            NEXT,
            u64::from(shift),
        ));
    }

    fn and_reg(&mut self, dst: u8, a: u8, b: u8) {
        self.alu(
            dst,
            Alu::Bitwise {
                left: a,
                right: b,
                op: Bitwise::And,
            },
        );
    }

    fn and_imm(&mut self, dst: u8, src: u8, mask: u32, tmp: u8) {
        self.lit(tmp, mask);
        self.and_reg(dst, src, tmp);
    }

    fn or(&mut self, dst: u8, a: u8, b: u8) {
        self.alu(
            dst,
            Alu::Bitwise {
                left: a,
                right: b,
                op: Bitwise::Or,
            },
        );
    }

    fn f32_to_u32_rte(&mut self, dst: u8, src: u8) {
        let (p, s) = full_ports(dst, &[src], true).unwrap();
        self.emit16(clause(p, FMA_NOP, 0x3c988 | s, NEXT));
    }

    fn announce_next_msg(&mut self, msg: u8) {
        self.bytes[self.last_header + 15] |= msg << 3;
    }

    /// Issue a LOAD (`0x63668` byte, `0x63268` u16 zext, `0x60c68` u32) from
    /// `[addr_reg, u1.hi]` into `dst_reg` on scoreboard `slot`, optionally
    /// setting `wait_mask` (applied before the next clause executes).
    fn load_reg(&mut self, dst_reg: u8, addr_reg: u8, op: u32, slot: u8, wait_mask: u8) {
        self.announce_next_msg(LOAD as u8);
        let header = NEXT
            | (u128::from(dst_reg) << 18)
            | (u128::from(wait_mask) << 24)
            | (u128::from(slot) << 32)
            | (LOAD << 35);
        self.emit16(clause(
            0x81 | (u128::from(addr_reg) << 20) | (32 << 25),
            FMA_NOP,
            op,
            header,
        ));
    }

    /// Issue 4 parallel 32-bit LOADs from `[r1], [r1+4], [r2], [r2+4]` into
    /// `r5, r6, r7, r8` across scoreboard slots 0..3 with a single combined wait.
    fn load4_u32_2x2(&mut self) {
        self.lit(10, 4);
        self.alu(3, Alu::Add(1, 10));
        self.alu(4, Alu::Add(2, 10));
        self.load_reg(5, 1, 0x60c68, 0, 0);
        self.load_reg(6, 3, 0x60c68, 1, 0);
        self.load_reg(7, 2, 0x60c68, 2, 0);
        self.load_reg(8, 4, 0x60c68, 3, 0x0f);
    }

    /// Store byte (`0x62068`) or u32 (`0x62c68`) from `r3` to `[addr_reg, u0.hi]`.
    fn store_from_r3(&mut self, addr_reg: u8, byte: bool, last: bool) {
        self.announce_next_msg(STORE as u8);
        let op = if byte { 0x62068 } else { 0x62c68 };
        let mut header = (3 << 18) | (STORE << 35);
        if !last {
            header |= NEXT | STAGE_BARRIER | WAIT;
        }
        self.emit16(clause(
            0x80 | (u128::from(addr_reg) << 20) | (32 << 25),
            FMA_NOP,
            op,
            header,
        ));
    }
}

/// Prologue common to all kernels:
/// - `r0` = dst_va.lo + y * dst_stride + (tx << dst_x_shift)
/// - `r1` = src_va.lo + (2*y) * src_stride + (tx << src_x_shift)
/// - `r2` = r1 + src_stride (row `2*y + 1`)
fn emit_coords(a: &mut Asm, dst_x_shift: u32, src_x_shift: u32) {
    a.alu(4, Alu::Uniform(2)); // src_stride
    a.alu(5, Alu::Uniform(3)); // dst_stride
    a.alu(0, Alu::Mul(61, 5));
    if dst_x_shift == 0 {
        a.alu(0, Alu::Add(0, 60));
    } else {
        a.shl_imm(6, 60, dst_x_shift);
        a.alu(0, Alu::Add(0, 6));
    }
    a.add_u0_lo(0, 0);
    a.shl_imm(6, 61, 1);
    a.alu(1, Alu::Mul(6, 4));
    a.shl_imm(6, 60, src_x_shift);
    a.alu(1, Alu::Add(1, 6));
    a.add_u1_lo(1, 1);
    a.alu(2, Alu::Add(1, 4));
}

/// SWAR RGB565 2x2 average of `row0 = [p00 (lo16), p01 (hi16)]` and
/// `row1 = [p10 (lo16), p11 (hi16)]` -> packed 16-bit RGB565 in `dst`.
/// Expects masks in `r48 = 0x001f_001f`, `r49 = 0x003f_003f`, `r50 = 0xffff`, `r51 = 2`.
fn emit_rgb565_swar_avg(a: &mut Asm, dst: u8, row0: u8, row1: u8) {
    // B (bits 0..5 & 16..21) -> r10
    a.and_reg(9, row0, 48);
    a.and_reg(11, row1, 48);
    a.alu(9, Alu::Add(9, 11));
    a.shr_imm(11, 9, 16);
    a.and_reg(9, 9, 50);
    a.alu(9, Alu::Add(9, 11));
    a.alu(9, Alu::Add(9, 51));
    a.shr_imm(10, 9, 2);
    // G (bits 5..11 & 21..27) -> r12
    a.shr_imm(9, row0, 5);
    a.and_reg(9, 9, 49);
    a.shr_imm(11, row1, 5);
    a.and_reg(11, 11, 49);
    a.alu(9, Alu::Add(9, 11));
    a.shr_imm(11, 9, 16);
    a.and_reg(9, 9, 50);
    a.alu(9, Alu::Add(9, 11));
    a.alu(9, Alu::Add(9, 51));
    a.shr_imm(12, 9, 2);
    // R (bits 11..16 & 27..32) -> r13
    a.shr_imm(9, row0, 11);
    a.and_reg(9, 9, 48);
    a.shr_imm(11, row1, 11);
    a.and_reg(11, 11, 48);
    a.alu(9, Alu::Add(9, 11));
    a.shr_imm(11, 9, 16);
    a.and_reg(9, 9, 50);
    a.alu(9, Alu::Add(9, 11));
    a.alu(9, Alu::Add(9, 51));
    a.shr_imm(13, 9, 2);
    // Pack: (R << 11) | (G << 5) | B -> dst
    a.shl_imm(13, 13, 11);
    a.shl_imm(12, 12, 5);
    a.or(dst, 13, 12);
    a.or(dst, dst, 10);
}

/// SWAR RG8 2x2 average of `row0 = [r00,g00,r01,g01]` and `row1 = [r10,g10,r11,g11]`
/// -> packed 16-bit `[R (lo8), G (hi8)]` in `dst`.
/// Expects `r48 = 0x00ff_00ff`, `r49 = 0xffff`, `r50 = 2`.
fn emit_rg8_swar_avg(a: &mut Asm, dst: u8, row0: u8, row1: u8) {
    a.and_reg(9, row0, 48);
    a.and_reg(10, row1, 48);
    a.alu(9, Alu::Add(9, 10));
    a.shr_imm(10, 9, 16);
    a.and_reg(9, 9, 49);
    a.alu(9, Alu::Add(9, 10));
    a.alu(9, Alu::Add(9, 50));
    a.shr_imm(11, 9, 2); // R in r11

    a.shr_imm(9, row0, 8);
    a.and_reg(9, 9, 48);
    a.shr_imm(10, row1, 8);
    a.and_reg(10, 10, 48);
    a.alu(9, Alu::Add(9, 10));
    a.shr_imm(10, 9, 16);
    a.and_reg(9, 9, 49);
    a.alu(9, Alu::Add(9, 10));
    a.alu(9, Alu::Add(9, 50));
    a.shr_imm(9, 9, 2); // G in r9
    a.shl_imm(9, 9, 8);
    a.or(dst, 11, 9);
}

fn emit_kernel(kind: KernelKind) -> Vec<u8> {
    let mut a = Asm::new();
    match kind {
        KernelKind::R8 => {
            emit_coords(&mut a, 0, 1);
            // 4 parallel byte loads into r5..r8
            a.lit(10, 1);
            a.alu(3, Alu::Add(1, 10));
            a.alu(4, Alu::Add(2, 10));
            a.load_reg(5, 1, 0x63668, 0, 0);
            a.load_reg(6, 3, 0x63668, 1, 0);
            a.load_reg(7, 2, 0x63668, 2, 0);
            a.load_reg(8, 4, 0x63668, 3, 0x0f);
            a.alu(5, Alu::Add(5, 6));
            a.alu(7, Alu::Add(7, 8));
            a.alu(5, Alu::Add(5, 7));
            a.add_imm(5, 5, 2, 7);
            a.shr_imm(3, 5, 2);
            a.store_from_r3(0, true, true);
        }
        KernelKind::R8x4 => {
            // 4 adjacent R8 output pixels per thread -> 1 STORE.i32
            emit_coords(&mut a, 2, 3);
            a.load4_u32_2x2();
            a.lit(48, 0x00ff_00ff);
            a.lit(49, 0x0002_0002);
            a.lit(50, 0xff);
            a.lit(51, 0xff00);
            // SWAR average of 2 output pixels from (r_top, r_bot) -> 16-bit [out0, out1] in dst.
            let avg2 = |a: &mut Asm, dst: u8, top: u8, bot: u8| {
                a.and_reg(9, top, 48);
                a.and_reg(10, bot, 48);
                a.alu(9, Alu::Add(9, 10)); // even: [a0+b0, a2+b2]
                a.shr_imm(11, top, 8);
                a.and_reg(11, 11, 48);
                a.shr_imm(12, bot, 8);
                a.and_reg(12, 12, 48);
                a.alu(11, Alu::Add(11, 12)); // odd: [a1+b1, a3+b3]
                a.alu(9, Alu::Add(9, 11));
                a.alu(9, Alu::Add(9, 49));
                a.shr_imm(9, 9, 2);
                a.and_reg(10, 9, 50); // out0 at bits 0..8
                a.shr_imm(11, 9, 8);
                a.and_reg(11, 11, 51); // out1 at bits 8..16
                a.or(dst, 10, 11);
            };
            avg2(&mut a, 13, 5, 7);
            avg2(&mut a, 14, 6, 8);
            a.shl_imm(14, 14, 16);
            a.or(3, 13, 14);
            a.store_from_r3(0, false, true);
        }
        KernelKind::Rg8 => {
            emit_coords(&mut a, 1, 2);
            a.load_reg(5, 1, 0x60c68, 0, 0);
            a.load_reg(6, 2, 0x60c68, 1, 0x03);
            a.lit(48, 0x00ff_00ff);
            a.lit(49, 0xffff);
            a.lit(50, 2);
            emit_rg8_swar_avg(&mut a, 14, 5, 6);
            a.and_imm(3, 14, 0xff, 11);
            a.store_from_r3(0, true, false);
            a.shr_imm(3, 14, 8);
            a.add_imm(0, 0, 1, 11);
            a.store_from_r3(0, true, true);
        }
        KernelKind::Rg8x2 => {
            // 2 adjacent RG8 output pixels per thread -> 1 STORE.i32
            emit_coords(&mut a, 2, 3);
            a.load4_u32_2x2();
            a.lit(48, 0x00ff_00ff);
            a.lit(49, 0xffff);
            a.lit(50, 2);
            emit_rg8_swar_avg(&mut a, 13, 5, 7);
            emit_rg8_swar_avg(&mut a, 14, 6, 8);
            a.shl_imm(14, 14, 16);
            a.or(3, 13, 14);
            a.store_from_r3(0, false, true);
        }
        KernelKind::Rgb565 => {
            emit_coords(&mut a, 1, 2);
            a.load_reg(5, 1, 0x60c68, 0, 0);
            a.load_reg(6, 2, 0x60c68, 1, 0x03);
            a.lit(48, 0x001f_001f);
            a.lit(49, 0x003f_003f);
            a.lit(50, 0xffff);
            a.lit(51, 2);
            emit_rgb565_swar_avg(&mut a, 14, 5, 6);
            a.and_imm(3, 14, 0xff, 11);
            a.store_from_r3(0, true, false);
            a.shr_imm(3, 14, 8);
            a.add_imm(0, 0, 1, 11);
            a.store_from_r3(0, true, true);
        }
        KernelKind::Rgb565x2 => {
            // 2 adjacent RGB565 output pixels per thread -> 1 STORE.i32
            emit_coords(&mut a, 2, 3);
            a.load4_u32_2x2();
            a.lit(48, 0x001f_001f);
            a.lit(49, 0x003f_003f);
            a.lit(50, 0xffff);
            a.lit(51, 2);
            emit_rgb565_swar_avg(&mut a, 14, 5, 7);
            emit_rgb565_swar_avg(&mut a, 15, 6, 8);
            a.shl_imm(15, 15, 16);
            a.or(3, 14, 15);
            a.store_from_r3(0, false, true);
        }
        KernelKind::Rgba8 => {
            emit_coords(&mut a, 2, 3);
            a.load4_u32_2x2();
            a.lit(48, 0x00ff_00ff);
            a.lit(49, 0x0002_0002);
            // SWAR accumulate rb in r12, ga in r13 across r5..r8
            for (idx, &px) in [5u8, 6, 7, 8].iter().enumerate() {
                a.and_reg(9, px, 48);
                a.shr_imm(10, px, 8);
                a.and_reg(10, 10, 48);
                if idx == 0 {
                    a.mov(12, 9);
                    a.mov(13, 10);
                } else {
                    a.alu(12, Alu::Add(12, 9));
                    a.alu(13, Alu::Add(13, 10));
                }
            }
            a.alu(12, Alu::Add(12, 49));
            a.shr_imm(12, 12, 2);
            a.and_reg(12, 12, 48);
            a.alu(13, Alu::Add(13, 49));
            a.shr_imm(13, 13, 2);
            a.and_reg(13, 13, 48);
            a.shl_imm(13, 13, 8);
            a.or(3, 12, 13);
            a.store_from_r3(0, false, true);
        }
        KernelKind::Srgb8Alpha8 => {
            emit_coords(&mut a, 2, 3);
            a.load4_u32_2x2();

            // Hoist all loop-invariant constants into high split-file registers r48..r59.
            a.lit(15, 0);
            a.lit(48, 0xff);
            a.alu(49, Alu::Uniform(4)); // A4
            a.alu(50, Alu::Uniform(5)); // B4
            a.alu(51, Alu::Uniform(6)); // C4
            a.alu(52, Alu::Uniform(7)); // 1e-12
            a.alu(53, Alu::Uniform(8)); // 255 * 12.92
            a.alu(54, Alu::Uniform(9)); // 255 * 0.04045
            a.alu(55, Alu::Uniform(10)); // 255 * e1
            a.alu(56, Alu::Uniform(11)); // 255 * e2
            a.alu(57, Alu::Uniform(12)); // 255 * e0
            a.alu(58, Alu::Uniform(13)); // 255.0
            a.lit(59, 0); // 0.0f32

            // R (shift 0), G (shift 8), B (shift 16):
            // 3-FMA perceptual-weighted linear average + 2-sqrt pre-scaled sRGB encode.
            for shift in [0u32, 8, 16] {
                for (pi, &px_reg) in [5u8, 6, 7, 8].iter().enumerate() {
                    if shift == 0 {
                        a.and_reg(9, px_reg, 48);
                    } else {
                        a.shr_imm(9, px_reg, shift);
                        a.and_reg(9, 9, 48);
                    }
                    a.alu(
                        9,
                        Alu::IntegerToFloat {
                            src: 9,
                            signed: false,
                        },
                    );
                    a.alu(10, Alu::Fma(49, 9, 50)); // A4*u + B4
                    a.alu(10, Alu::Fma(10, 9, 51)); // (A4*u + B4)*u + C4
                    if pi == 0 {
                        a.alu(12, Alu::FMul(10, 9));
                    } else {
                        a.alu(12, Alu::Fma(10, 9, 12)); // sum += u * (...)
                    }
                }
                // toe = min((255*12.92) * avg, 255*0.04045) in r4
                a.alu(4, Alu::FMul(12, 53));
                a.alu(4, Alu::FMin(4, 54));
                // s1 = sqrt(avg) in r13, s2 = sqrt(s1) in r14
                a.alu(11, Alu::FMax(12, 52));
                a.alu(11, Alu::ReciprocalSqrt(11));
                a.alu(13, Alu::FMul(12, 11));
                a.alu(11, Alu::FMax(13, 52));
                a.alu(11, Alu::ReciprocalSqrt(11));
                a.alu(14, Alu::FMul(13, 11));
                // poly = (255*e1)*s1 + (255*e2)*s2 + (255*e0)
                a.alu(12, Alu::Fma(55, 13, 57));
                a.alu(12, Alu::Fma(56, 14, 12));
                // clamp(max(poly, toe), 0.0, 255.0) -> u32
                a.alu(12, Alu::FMax(12, 4));
                a.alu(12, Alu::FMax(12, 59));
                a.alu(12, Alu::FMin(12, 58));
                a.f32_to_u32_rte(12, 12);
                if shift > 0 {
                    a.shl_imm(12, 12, shift);
                }
                a.or(15, 15, 12);
            }
            // Alpha channel: linear average of top bytes of r5..r8
            for (pi, &px_reg) in [5u8, 6, 7, 8].iter().enumerate() {
                a.shr_imm(9, px_reg, 24);
                if pi == 0 {
                    a.mov(12, 9);
                } else {
                    a.alu(12, Alu::Add(12, 9));
                }
            }
            a.add_imm(12, 12, 2, 10);
            a.shr_imm(12, 12, 2);
            a.shl_imm(12, 12, 24);
            a.or(3, 15, 12);
            a.store_from_r3(0, false, true);
        }
    }
    a.bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_srgb_to_lin(u: u8) -> f32 {
        let c = f32::from(u) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }

    fn ref_lin_to_srgb(l: f32) -> u8 {
        let s = if l <= 0.003_130_8 {
            12.92 * l
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        };
        (s.clamp(0.0, 1.0) * 255.0).round() as u8
    }

    #[allow(clippy::excessive_precision)]
    fn approx_srgb_avg(vals: [u8; 4]) -> u8 {
        let mut avg = 0.0f32;
        for v in vals {
            let u = f32::from(v);
            avg = u.mul_add(
                u.mul_add(5.833_394e-9f32, 2.245_587_8e-6f32)
                    .mul_add(u, 3.688_837_5e-5f32),
                avg,
            );
        }
        let toe = ((255.0 * 12.92) * avg).min(255.0 * 0.040_45);
        let s1 = avg * avg.max(1e-12).sqrt().recip();
        let s2 = s1 * s1.max(1e-12).sqrt().recip();
        let poly = (255.0 * 0.694_643_45f32).mul_add(s1, 255.0 * (-0.097_497_13f32));
        let poly = (255.0 * 0.405_112_62f32).mul_add(s2, poly);
        poly.max(toe).clamp(0.0, 255.0).round_ties_even() as u8
    }

    #[test]
    fn code_pack_fits_single_page_and_encodes_chain() {
        let pack = MipCodePack::build();
        assert!(
            pack.bytes.len() <= 16384,
            "mip code pack {} bytes > 16384",
            pack.bytes.len()
        );
        let steps = [
            MipDesc {
                src: 0x0400_0000,
                src_stride: 128,
                dst: 0x0400_4000,
                dst_stride: 64,
                dst_size: [64, 64],
                format: MipFormat::R8,
                dep_prev: false,
            },
            MipDesc {
                src: 0x0400_4000,
                src_stride: 64,
                dst: 0x0400_5000,
                dst_stride: 64,
                dst_size: [32, 32],
                format: MipFormat::R8,
                dep_prev: true,
            },
        ];
        let mut out = [[0u8; COMPUTE_BYTES]; 2];
        encode_mip_chain(
            &steps,
            0x0200_0000,
            0x0300_0000,
            &pack.offsets,
            pack.bytes.len(),
            &mut out,
        )
        .unwrap();
        assert_eq!(u32::from_le_bytes(out[0][20..24].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(out[1][20..24].try_into().unwrap()), 1);
    }

    #[test]
    fn srgb_polynomial_approx_within_2_lsb() {
        let mut max_err = 0i32;
        for a in (0u8..=255).step_by(5) {
            for b in (0u8..=255).step_by(17) {
                let vals = [a, b, a.wrapping_add(b), b / 2];
                let exact = ref_lin_to_srgb(
                    0.25 * (ref_srgb_to_lin(vals[0])
                        + ref_srgb_to_lin(vals[1])
                        + ref_srgb_to_lin(vals[2])
                        + ref_srgb_to_lin(vals[3])),
                );
                let approx = approx_srgb_avg(vals);
                max_err = max_err.max((i32::from(exact) - i32::from(approx)).abs());
            }
        }
        assert!(max_err <= 2, "sRGB approx max_err={max_err}");
    }
}
