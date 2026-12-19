//! Frozen single-instance static geometry for general shaders (`1..=4` vec4
//! attributes, optional `UINT16` indices). Staged inputs upload lazily to a
//! persistent read-only GPU buffer so steady-state frames avoid CPU vertex
//! expansion, repacking and staging copies.
use super::*;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use triangle::list::GeneralMeshLayout;

static STAGED_POOL: LazyLock<Mutex<Vec<Vec<u8>>>> = LazyLock::new(|| Mutex::new(Vec::new()));
const STAGED_POOL_MAX: usize = 128;
const STAGED_POOL_MIN_BYTES: usize = 2048;
const STAGED_POOL_MAX_BYTES: usize = 4 << 20;

const U8_NORM_BITS: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = (i as f32 / 255.0).to_bits();
        i += 1;
    }
    table
};

const I8_NORM_BITS: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let s = i as i8;
        let v = if s == -128 { -1.0f32 } else { s as f32 / 127.0 };
        table[i] = v.to_bits();
        i += 1;
    }
    table
};

#[derive(Clone, Copy, Debug)]
pub enum RawAttrFmt {
    F32_1,
    F32_2,
    F32_3,
    F32_4,
    U8N3,
    U8N4,
    I8N3,
    I8N4,
    Const([u32; 4]),
}

#[derive(Clone, Copy, Debug)]
pub struct RawAttrSpec {
    pub fmt: RawAttrFmt,
    pub buf_idx: u8,
    pub offset: usize,
    pub stride: usize,
}

/// Reference-counted byte buffer recycled into `STAGED_POOL` once the last
/// owner drops, allowing zero-copy sharing of `glBufferSubData`/`glBufferData`
/// uploads across multiple deferred `RawMesh` draws.
#[derive(Clone, Debug)]
pub struct SharedBuf(Option<Arc<Vec<u8>>>);

impl SharedBuf {
    pub fn from_vec(v: Vec<u8>) -> Self {
        Self(Some(Arc::new(v)))
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.0.as_deref().map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Drop for SharedBuf {
    fn drop(&mut self) {
        if let Some(arc) = self.0.take()
            && let Ok(buf) = Arc::try_unwrap(arc)
        {
            return_staged_buf(buf);
        }
    }
}

/// Backing bytes for a `RawMesh` attribute or index stream: either an owned
/// pooled slice or a zero-copy sub-slice of a `SharedBuf`.
#[derive(Debug)]
pub enum RawBuf {
    Owned(Vec<u8>),
    Shared {
        data: SharedBuf,
        start: usize,
        len: usize,
    },
}

impl RawBuf {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Shared { data, start, len } => &data.as_slice()[*start..*start + *len],
        }
    }
}

impl std::ops::Deref for RawBuf {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

/// Compact raw VBO + index snapshot unpacked directly into a GPU geometry BO on
/// the submission worker thread, eliminating intermediate 96B/vertex staging
/// expansion and the 2.2+ MiB CPU->GPU double-copy for large dynamic meshes.
#[derive(Debug)]
pub struct RawMesh {
    pub bufs: Vec<RawBuf>,
    pub raw_indices: RawBuf,
    pub min_id: u16,
    pub unique: Vec<u16>,
    pub attrs: [RawAttrSpec; 8],
    pub n_attrs: u8,
    pub n_verts: usize,
    pub indices_len: usize,
    pub index_offset: usize,
    pub input_bytes: usize,
}

impl RawMesh {
    /// Validate every attribute buffer range and index length up front so
    /// `write_into` is bounds-safe without per-vertex checks.
    pub fn validate(&self) -> io::Result<()> {
        let n_attrs = usize::from(self.n_attrs);
        if !(1..=8).contains(&n_attrs) || self.n_verts == 0 {
            return Err(invalid("invalid raw general mesh dimensions"));
        }
        let vertex_bytes = self.n_verts.checked_mul(n_attrs * 16).ok_or_else(|| invalid("raw mesh overflow"))?;
        if self.index_offset < vertex_bytes || self.input_bytes < self.index_offset {
            return Err(invalid("invalid raw mesh layout offsets"));
        }
        if self.indices_len > 0 {
            let idx_bytes = self.indices_len.checked_mul(2).ok_or_else(|| invalid("raw index overflow"))?;
            if self.raw_indices.len() != idx_bytes
                || self.index_offset.checked_add(idx_bytes).is_none_or(|e| e > self.input_bytes)
            {
                return Err(invalid("raw mesh index length mismatch"));
            }
        }
        let max_id = if self.unique.is_empty() {
            self.n_verts - 1
        } else {
            if self.unique.len() != self.n_verts {
                return Err(invalid("raw mesh unique vertex count mismatch"));
            }
            usize::from(self.unique.iter().copied().max().unwrap_or(0))
        };
        for spec in &self.attrs[..n_attrs] {
            let elem_bytes = match spec.fmt {
                RawAttrFmt::Const(_) => continue,
                RawAttrFmt::F32_1 => 4,
                RawAttrFmt::F32_2 => 8,
                RawAttrFmt::F32_3 => 12,
                RawAttrFmt::F32_4 => 16,
                RawAttrFmt::U8N3 | RawAttrFmt::I8N3 => 3,
                RawAttrFmt::U8N4 | RawAttrFmt::I8N4 => 4,
            };
            let Some(buf) = self.bufs.get(usize::from(spec.buf_idx)) else {
                return Err(invalid("raw mesh buffer index out of range"));
            };
            let end = max_id
                .checked_mul(spec.stride)
                .and_then(|v| v.checked_add(spec.offset))
                .and_then(|v| v.checked_add(elem_bytes))
                .ok_or_else(|| invalid("raw mesh attribute offset overflow"))?;
            if end > buf.len() {
                return Err(invalid("raw mesh attribute range out of bounds"));
            }
        }
        Ok(())
    }

    /// Unpack compact raw attributes and indices sequentially into `dst` (which
    /// may be write-combined GPU memory — writes strictly forward, never reads).
    pub fn write_into(&self, dst_bytes: &mut [u8]) -> io::Result<()> {
        if dst_bytes.len() < self.input_bytes {
            return Err(invalid("raw mesh destination slice too short"));
        }
        let n_attrs = usize::from(self.n_attrs);
        let n_verts = self.n_verts;
        let one_bits = 1.0f32.to_bits().to_le();
        let mut ptrs = [std::ptr::null::<u8>(); 8];
        let mut strides = [0usize; 8];
        for s in 0..n_attrs {
            let spec = self.attrs[s];
            strides[s] = spec.stride;
            if !matches!(spec.fmt, RawAttrFmt::Const(_)) {
                ptrs[s] = self.bufs[usize::from(spec.buf_idx)]
                    .as_ptr()
                    .wrapping_add(spec.offset);
            }
        }
        let mut dst = dst_bytes.as_mut_ptr().cast::<u32>();

        #[cfg(target_arch = "aarch64")]
        #[inline(always)]
        unsafe fn neon_u8n4(ptr: *const u8) -> std::arch::aarch64::uint32x4_t {
            use std::arch::aarch64::*;
            unsafe {
                let raw = ptr.cast::<u32>().read_unaligned();
                let b8 = vreinterpret_u8_u32(vdup_n_u32(raw));
                let u16v = vget_low_u16(vmovl_u8(b8));
                let u32v = vmovl_u16(u16v);
                let fv = vcvtq_f32_u32(u32v);
                let hi = vdupq_n_f32(f32::from_bits(0x3b80_8081));
                let lo = vdupq_n_f32(f32::from_bits(0xaf7e_feff));
                vreinterpretq_u32_f32(vfmaq_f32(vmulq_f32(fv, lo), fv, hi))
            }
        }

        #[cfg(target_arch = "aarch64")]
        #[inline(always)]
        unsafe fn neon_i8n4(ptr: *const u8) -> std::arch::aarch64::uint32x4_t {
            use std::arch::aarch64::*;
            unsafe {
                let raw = ptr.cast::<u32>().read_unaligned();
                let b8 = vreinterpret_s8_u32(vdup_n_u32(raw));
                let s16v = vget_low_s16(vmovl_s8(b8));
                let s32v = vmovl_s16(s16v);
                let fv = vcvtq_f32_s32(s32v);
                let hi = vdupq_n_f32(f32::from_bits(0x3c01_0204));
                let lo = vdupq_n_f32(f32::from_bits(0x2e01_0204));
                let neg1 = vdupq_n_f32(-1.0);
                vreinterpretq_u32_f32(vmaxq_f32(vfmaq_f32(vmulq_f32(fv, lo), fv, hi), neg1))
            }
        }

        #[inline(always)]
        unsafe fn pack_skin6_i8(
            p0: *const u8,
            p1: *const u8,
            p2: *const u8,
            p3: *const u8,
            p4: *const u8,
            p5: *const u8,
            dst: *mut u32,
            one_bits: u32,
        ) {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let x0 = p0.cast::<u32>().read_unaligned();
                let y0 = p0.add(4).cast::<u32>().read_unaligned();
                let z0 = p0.add(8).cast::<u32>().read_unaligned();
                let x2 = p2.cast::<u32>().read_unaligned();
                let y2 = p2.add(4).cast::<u32>().read_unaligned();
                let v0 = vld1q_u32([x0, y0, z0, one_bits].as_ptr());
                let v1 = neon_i8n4(p1);
                let v2 = vld1q_u32([x2, y2, 0, one_bits].as_ptr());
                let v3 = neon_u8n4(p3);
                let v4 = neon_u8n4(p4);
                let v5 = neon_u8n4(p5);
                vst1q_u32_x4(dst, uint32x4x4_t(v0, v1, v2, v3));
                vst1q_u32_x2(dst.add(16), uint32x4x2_t(v4, v5));
            }
            #[cfg(not(target_arch = "aarch64"))]
            unsafe {
                let x0 = p0.cast::<u32>().read_unaligned();
                let y0 = p0.add(4).cast::<u32>().read_unaligned();
                let z0 = p0.add(8).cast::<u32>().read_unaligned();
                let x2 = p2.cast::<u32>().read_unaligned();
                let y2 = p2.add(4).cast::<u32>().read_unaligned();
                let n1 = p1.cast::<[u8; 4]>().read();
                let c3 = p3.cast::<[u8; 4]>().read();
                let w4 = p4.cast::<[u8; 4]>().read();
                let w5 = p5.cast::<[u8; 4]>().read();
                let v0 = [x0, y0, z0, one_bits];
                let v1 = [
                    I8_NORM_BITS[n1[0] as usize].to_le(),
                    I8_NORM_BITS[n1[1] as usize].to_le(),
                    I8_NORM_BITS[n1[2] as usize].to_le(),
                    I8_NORM_BITS[n1[3] as usize].to_le(),
                ];
                let v2 = [x2, y2, 0, one_bits];
                let v3 = [
                    U8_NORM_BITS[c3[0] as usize].to_le(),
                    U8_NORM_BITS[c3[1] as usize].to_le(),
                    U8_NORM_BITS[c3[2] as usize].to_le(),
                    U8_NORM_BITS[c3[3] as usize].to_le(),
                ];
                let v4 = [
                    U8_NORM_BITS[w4[0] as usize].to_le(),
                    U8_NORM_BITS[w4[1] as usize].to_le(),
                    U8_NORM_BITS[w4[2] as usize].to_le(),
                    U8_NORM_BITS[w4[3] as usize].to_le(),
                ];
                let v5 = [
                    U8_NORM_BITS[w5[0] as usize].to_le(),
                    U8_NORM_BITS[w5[1] as usize].to_le(),
                    U8_NORM_BITS[w5[2] as usize].to_le(),
                    U8_NORM_BITS[w5[3] as usize].to_le(),
                ];
                dst.cast::<[u32; 4]>().write_unaligned(v0);
                dst.add(4).cast::<[u32; 4]>().write_unaligned(v1);
                dst.add(8).cast::<[u32; 4]>().write_unaligned(v2);
                dst.add(12).cast::<[u32; 4]>().write_unaligned(v3);
                dst.add(16).cast::<[u32; 4]>().write_unaligned(v4);
                dst.add(20).cast::<[u32; 4]>().write_unaligned(v5);
            }
        }

        #[inline(always)]
        unsafe fn pack_skin6_f32(
            p0: *const u8,
            p1: *const u8,
            p2: *const u8,
            p3: *const u8,
            p4: *const u8,
            p5: *const u8,
            dst: *mut u32,
            one_bits: u32,
        ) {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let v0 = vld1q_u32(
                    [
                        p0.cast::<u32>().read_unaligned(),
                        p0.add(4).cast::<u32>().read_unaligned(),
                        p0.add(8).cast::<u32>().read_unaligned(),
                        one_bits,
                    ]
                    .as_ptr(),
                );
                let v1 = vld1q_u32(
                    [
                        p1.cast::<u32>().read_unaligned(),
                        p1.add(4).cast::<u32>().read_unaligned(),
                        p1.add(8).cast::<u32>().read_unaligned(),
                        one_bits,
                    ]
                    .as_ptr(),
                );
                let v2 = vld1q_u32(
                    [
                        p2.cast::<u32>().read_unaligned(),
                        p2.add(4).cast::<u32>().read_unaligned(),
                        0,
                        one_bits,
                    ]
                    .as_ptr(),
                );
                let v3 = neon_u8n4(p3);
                let v4 = neon_u8n4(p4);
                let v5 = neon_u8n4(p5);
                vst1q_u32_x4(dst, uint32x4x4_t(v0, v1, v2, v3));
                vst1q_u32_x2(dst.add(16), uint32x4x2_t(v4, v5));
            }
            #[cfg(not(target_arch = "aarch64"))]
            unsafe {
                let v0 = [
                    p0.cast::<u32>().read_unaligned(),
                    p0.add(4).cast::<u32>().read_unaligned(),
                    p0.add(8).cast::<u32>().read_unaligned(),
                    one_bits,
                ];
                let v1 = [
                    p1.cast::<u32>().read_unaligned(),
                    p1.add(4).cast::<u32>().read_unaligned(),
                    p1.add(8).cast::<u32>().read_unaligned(),
                    one_bits,
                ];
                let v2 = [
                    p2.cast::<u32>().read_unaligned(),
                    p2.add(4).cast::<u32>().read_unaligned(),
                    0,
                    one_bits,
                ];
                let c3 = p3.cast::<[u8; 4]>().read();
                let w4 = p4.cast::<[u8; 4]>().read();
                let w5 = p5.cast::<[u8; 4]>().read();
                let v3 = [
                    U8_NORM_BITS[c3[0] as usize].to_le(),
                    U8_NORM_BITS[c3[1] as usize].to_le(),
                    U8_NORM_BITS[c3[2] as usize].to_le(),
                    U8_NORM_BITS[c3[3] as usize].to_le(),
                ];
                let v4 = [
                    U8_NORM_BITS[w4[0] as usize].to_le(),
                    U8_NORM_BITS[w4[1] as usize].to_le(),
                    U8_NORM_BITS[w4[2] as usize].to_le(),
                    U8_NORM_BITS[w4[3] as usize].to_le(),
                ];
                let v5 = [
                    U8_NORM_BITS[w5[0] as usize].to_le(),
                    U8_NORM_BITS[w5[1] as usize].to_le(),
                    U8_NORM_BITS[w5[2] as usize].to_le(),
                    U8_NORM_BITS[w5[3] as usize].to_le(),
                ];
                dst.cast::<[u32; 4]>().write_unaligned(v0);
                dst.add(4).cast::<[u32; 4]>().write_unaligned(v1);
                dst.add(8).cast::<[u32; 4]>().write_unaligned(v2);
                dst.add(12).cast::<[u32; 4]>().write_unaligned(v3);
                dst.add(16).cast::<[u32; 4]>().write_unaligned(v4);
                dst.add(20).cast::<[u32; 4]>().write_unaligned(v5);
            }
        }

        #[inline(always)]
        unsafe fn write_one(fmt: RawAttrFmt, q: *const u8, dst: *mut u32, one_bits: u32) {
            unsafe {
                let v = match fmt {
                    RawAttrFmt::F32_1 => [q.cast::<u32>().read_unaligned(), 0, 0, one_bits],
                    RawAttrFmt::F32_2 => [
                        q.cast::<u32>().read_unaligned(),
                        q.add(4).cast::<u32>().read_unaligned(),
                        0,
                        one_bits,
                    ],
                    RawAttrFmt::F32_3 => [
                        q.cast::<u32>().read_unaligned(),
                        q.add(4).cast::<u32>().read_unaligned(),
                        q.add(8).cast::<u32>().read_unaligned(),
                        one_bits,
                    ],
                    RawAttrFmt::F32_4 => [
                        q.cast::<u32>().read_unaligned(),
                        q.add(4).cast::<u32>().read_unaligned(),
                        q.add(8).cast::<u32>().read_unaligned(),
                        q.add(12).cast::<u32>().read_unaligned(),
                    ],
                    RawAttrFmt::U8N3 => [
                        U8_NORM_BITS[*q as usize].to_le(),
                        U8_NORM_BITS[*q.add(1) as usize].to_le(),
                        U8_NORM_BITS[*q.add(2) as usize].to_le(),
                        one_bits,
                    ],
                    RawAttrFmt::U8N4 => {
                        #[cfg(target_arch = "aarch64")]
                        {
                            std::arch::aarch64::vst1q_u32(dst, neon_u8n4(q));
                            return;
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            let px = q.cast::<[u8; 4]>().read();
                            [
                                U8_NORM_BITS[px[0] as usize].to_le(),
                                U8_NORM_BITS[px[1] as usize].to_le(),
                                U8_NORM_BITS[px[2] as usize].to_le(),
                                U8_NORM_BITS[px[3] as usize].to_le(),
                            ]
                        }
                    }
                    RawAttrFmt::I8N3 => [
                        I8_NORM_BITS[*q as usize].to_le(),
                        I8_NORM_BITS[*q.add(1) as usize].to_le(),
                        I8_NORM_BITS[*q.add(2) as usize].to_le(),
                        one_bits,
                    ],
                    RawAttrFmt::I8N4 => {
                        #[cfg(target_arch = "aarch64")]
                        {
                            std::arch::aarch64::vst1q_u32(dst, neon_i8n4(q));
                            return;
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            let px = q.cast::<[u8; 4]>().read();
                            [
                                I8_NORM_BITS[px[0] as usize].to_le(),
                                I8_NORM_BITS[px[1] as usize].to_le(),
                                I8_NORM_BITS[px[2] as usize].to_le(),
                                I8_NORM_BITS[px[3] as usize].to_le(),
                            ]
                        }
                    }
                    RawAttrFmt::Const(c) => c,
                };
                dst.cast::<[u32; 4]>().write_unaligned(v);
            }
        }

        let is_skin6 = n_attrs == 6
            && matches!(
                [
                    self.attrs[0].fmt,
                    self.attrs[2].fmt,
                    self.attrs[3].fmt,
                    self.attrs[4].fmt,
                    self.attrs[5].fmt,
                ],
                [
                    RawAttrFmt::F32_3,
                    RawAttrFmt::F32_2,
                    RawAttrFmt::U8N4,
                    RawAttrFmt::U8N4,
                    RawAttrFmt::U8N4,
                ]
            )
            && matches!(self.attrs[1].fmt, RawAttrFmt::F32_3 | RawAttrFmt::I8N4);

        // SAFETY: `validate()` checked every attribute range and `dst_bytes.len() >= input_bytes`.
        unsafe {
            if is_skin6 {
                let i8_nrm = matches!(self.attrs[1].fmt, RawAttrFmt::I8N4);
                let (s0, s1, s2, s3, s4, s5) = (
                    strides[0], strides[1], strides[2], strides[3], strides[4], strides[5],
                );
                if self.unique.is_empty() {
                    let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5) =
                        (ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5]);
                    if i8_nrm {
                        for _ in 0..n_verts {
                            pack_skin6_i8(p0, p1, p2, p3, p4, p5, dst, one_bits);
                            p0 = p0.wrapping_add(s0);
                            p1 = p1.wrapping_add(s1);
                            p2 = p2.wrapping_add(s2);
                            p3 = p3.wrapping_add(s3);
                            p4 = p4.wrapping_add(s4);
                            p5 = p5.wrapping_add(s5);
                            dst = dst.add(24);
                        }
                    } else {
                        for _ in 0..n_verts {
                            pack_skin6_f32(p0, p1, p2, p3, p4, p5, dst, one_bits);
                            p0 = p0.wrapping_add(s0);
                            p1 = p1.wrapping_add(s1);
                            p2 = p2.wrapping_add(s2);
                            p3 = p3.wrapping_add(s3);
                            p4 = p4.wrapping_add(s4);
                            p5 = p5.wrapping_add(s5);
                            dst = dst.add(24);
                        }
                    }
                } else {
                    let (b0, b1, b2, b3, b4, b5) =
                        (ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5]);
                    if i8_nrm {
                        for &u in &self.unique {
                            let id = usize::from(u);
                            pack_skin6_i8(
                                b0.wrapping_add(id * s0),
                                b1.wrapping_add(id * s1),
                                b2.wrapping_add(id * s2),
                                b3.wrapping_add(id * s3),
                                b4.wrapping_add(id * s4),
                                b5.wrapping_add(id * s5),
                                dst,
                                one_bits,
                            );
                            dst = dst.add(24);
                        }
                    } else {
                        for &u in &self.unique {
                            let id = usize::from(u);
                            pack_skin6_f32(
                                b0.wrapping_add(id * s0),
                                b1.wrapping_add(id * s1),
                                b2.wrapping_add(id * s2),
                                b3.wrapping_add(id * s3),
                                b4.wrapping_add(id * s4),
                                b5.wrapping_add(id * s5),
                                dst,
                                one_bits,
                            );
                            dst = dst.add(24);
                        }
                    }
                }
            } else if self.unique.is_empty() {
                for _ in 0..n_verts {
                    for s in 0..n_attrs {
                        write_one(self.attrs[s].fmt, ptrs[s], dst, one_bits);
                        ptrs[s] = ptrs[s].wrapping_add(strides[s]);
                        dst = dst.add(4);
                    }
                }
            } else {
                for &u in &self.unique {
                    let id = usize::from(u);
                    for s in 0..n_attrs {
                        let q = ptrs[s].wrapping_add(id * strides[s]);
                        write_one(self.attrs[s].fmt, q, dst, one_bits);
                        dst = dst.add(4);
                    }
                }
            }
        }

        let vertex_bytes = n_verts * n_attrs * 16;
        if self.indices_len > 0 && self.index_offset > vertex_bytes {
            dst_bytes[vertex_bytes..self.index_offset].fill(0);
        }
        let idx_end = if self.indices_len > 0 {
            let nbytes = self.indices_len * 2;
            let out_idx = &mut dst_bytes[self.index_offset..self.index_offset + nbytes];
            if !self.unique.is_empty() || self.min_id == 0 {
                out_idx.copy_from_slice(&self.raw_indices);
            } else {
                let min_id = self.min_id;
                for (src_c, dst_c) in self
                    .raw_indices
                    .chunks_exact(2)
                    .zip(out_idx.chunks_exact_mut(2))
                {
                    let v = u16::from_le_bytes([src_c[0], src_c[1]]).wrapping_sub(min_id);
                    let le = v.to_le_bytes();
                    dst_c[0] = le[0];
                    dst_c[1] = le[1];
                }
            }
            self.index_offset + nbytes
        } else {
            vertex_bytes
        };
        if self.input_bytes > idx_end {
            dst_bytes[idx_end..self.input_bytes].fill(0);
        }
        Ok(())
    }
}

/// Immutable interleaved general vertex buffer + optional `u16` index list,
/// lazily backed by a persistent GPU buffer per render device.
#[derive(Debug)]
pub struct GeneralMesh {
    vertices: usize,
    instances: usize,
    attrs: u8,
    inst_mask: u8,
    indices_len: usize,
    inline_staged: bool,
    input_bytes: usize,
    staged: Vec<u8>,
    raw: Option<Box<RawMesh>>,
    materialized: OnceLock<Vec<u8>>,
    first_points: [[f32; 2]; 3],
    first_z: [f32; 3],
    first_w: [f32; 3],
    first_extra: [[[f32; 4]; 3]; 3],
    gpu: Mutex<Option<(u64, Buffer, u64)>>,
}

fn return_staged_buf(mut buf: Vec<u8>) {
    if (STAGED_POOL_MIN_BYTES..=STAGED_POOL_MAX_BYTES).contains(&buf.capacity()) {
        let mut pool = STAGED_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < STAGED_POOL_MAX {
            buf.clear();
            pool.push(buf);
        } else if buf.capacity() >= 65536
            && let Some((idx, _)) = pool
                .iter()
                .enumerate()
                .filter(|(_, b)| b.capacity() < 65536)
                .min_by_key(|(_, b)| b.capacity())
        {
            buf.clear();
            pool[idx] = buf;
        }
    }
}

impl Drop for GeneralMesh {
    fn drop(&mut self) {
        if self.inline_staged {
            if !self.staged.is_empty() {
                return_staged_buf(std::mem::take(&mut self.staged));
            }
            if let Some(raw) = self.raw.take() {
                for buf in raw.bufs {
                    if let RawBuf::Owned(v) = buf {
                        return_staged_buf(v);
                    }
                }
                if let RawBuf::Owned(v) = raw.raw_indices {
                    return_staged_buf(v);
                }
            }
        }
    }
}

impl GeneralMesh {
    /// Acquire a pooled staging `Vec<u8>` with at least `needed` bytes of
    /// capacity to avoid glibc `mmap`/`munmap` + demand-zero page faults on
    /// per-frame dynamic meshes (>= 128 KiB).
    pub fn take_staged_buf(needed: usize) -> io::Result<Vec<u8>> {
        if (STAGED_POOL_MIN_BYTES..=STAGED_POOL_MAX_BYTES).contains(&needed) {
            let bucket = needed
                .checked_next_power_of_two()
                .unwrap_or(STAGED_POOL_MAX_BYTES)
                .clamp(4096, STAGED_POOL_MAX_BYTES);
            let max_cap = bucket.saturating_mul(2);
            let mut pool = STAGED_POOL.lock().unwrap_or_else(|e| e.into_inner());
            let mut best: Option<(usize, usize)> = None;
            for (idx, buf) in pool.iter().enumerate().rev() {
                let cap = buf.capacity();
                if cap == bucket {
                    best = Some((idx, cap));
                    break;
                }
                if cap >= needed && cap <= max_cap && best.is_none_or(|(_, bc)| cap < bc) {
                    best = Some((idx, cap));
                }
            }
            if let Some((idx, _)) = best {
                let mut buf = pool.swap_remove(idx);
                buf.clear();
                return Ok(buf);
            }
            drop(pool);
            let mut buf = Vec::new();
            buf.try_reserve_exact(bucket)
                .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
            return Ok(buf);
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(needed)
            .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        Ok(buf)
    }
    /// Validate dimensions and return `(stride, index_offset, input_bytes)`
    /// for packing staged vertex and optional `u16` index bytes.
    pub fn staged_layout(
        vertices: usize,
        indices_len: usize,
        attrs: u8,
    ) -> io::Result<(usize, usize, usize)> {
        let layout =
            GeneralMeshLayout::new(vertices, indices_len, attrs, 0).map_err(io::Error::other)?;
        Ok((layout.stride(), layout.index_offset(), layout.input_bytes()))
    }

    /// Validate instanced dimensions and return
    /// `(vert_stride, inst_stride, instance_offset, index_offset, input_bytes)`.
    pub fn staged_layout_instanced(
        vertices: usize,
        indices_len: usize,
        instances: usize,
        attrs: u8,
        inst_mask: u8,
    ) -> io::Result<(usize, usize, usize, usize, usize)> {
        let layout =
            GeneralMeshLayout::new_instanced(vertices, indices_len, instances, attrs, inst_mask, 0)
                .map_err(io::Error::other)?;
        Ok((
            layout.stride(),
            layout.inst_stride(),
            layout.instance_offset(),
            layout.index_offset(),
            layout.input_bytes(),
        ))
    }

    pub fn new(
        vertices: usize,
        attrs: u8,
        indices_len: usize,
        staged: Vec<u8>,
        first: [[[f32; 4]; 3]; 8],
        inline_staged: bool,
    ) -> io::Result<Self> {
        Self::new_instanced(
            vertices,
            1,
            attrs,
            0,
            indices_len,
            staged,
            first,
            inline_staged,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_instanced(
        vertices: usize,
        instances: usize,
        attrs: u8,
        inst_mask: u8,
        indices_len: usize,
        staged: Vec<u8>,
        first: [[[f32; 4]; 3]; 8],
        inline_staged: bool,
    ) -> io::Result<Self> {
        let layout =
            GeneralMeshLayout::new_instanced(vertices, indices_len, instances, attrs, inst_mask, 0)
                .map_err(io::Error::other)?;
        if staged.len() != layout.input_bytes() {
            return Err(invalid("general mesh staged byte count mismatch"));
        }
        if first
            .iter()
            .take(usize::from(attrs))
            .flatten()
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err(invalid("nonfinite general mesh template vertex"));
        }
        let first_points = std::array::from_fn(|v| [first[0][v][0], first[0][v][1]]);
        let first_z = std::array::from_fn(|v| first[0][v][2]);
        let first_w = std::array::from_fn(|v| first[0][v][3]);
        let first_extra = [first[1], first[2], first[3]];
        let input_bytes = staged.len();
        Ok(Self {
            vertices,
            instances,
            attrs,
            inst_mask,
            indices_len,
            inline_staged,
            input_bytes,
            staged,
            raw: None,
            materialized: OnceLock::new(),
            first_points,
            first_z,
            first_w,
            first_extra,
            gpu: Mutex::new(None),
        })
    }

    pub fn new_raw(raw: RawMesh, first: [[[f32; 4]; 3]; 8]) -> io::Result<Self> {
        let layout = GeneralMeshLayout::new_instanced(
            raw.n_verts,
            raw.indices_len,
            1,
            raw.n_attrs,
            0,
            0,
        )
        .map_err(io::Error::other)?;
        if raw.input_bytes != layout.input_bytes() || raw.index_offset != layout.index_offset() {
            return Err(invalid("raw general mesh byte layout mismatch"));
        }
        raw.validate()?;
        if first
            .iter()
            .take(usize::from(raw.n_attrs))
            .flatten()
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err(invalid("nonfinite general mesh template vertex"));
        }
        let first_points = std::array::from_fn(|v| [first[0][v][0], first[0][v][1]]);
        let first_z = std::array::from_fn(|v| first[0][v][2]);
        let first_w = std::array::from_fn(|v| first[0][v][3]);
        let first_extra = [first[1], first[2], first[3]];
        Ok(Self {
            vertices: raw.n_verts,
            instances: 1,
            attrs: raw.n_attrs,
            inst_mask: 0,
            indices_len: raw.indices_len,
            inline_staged: true,
            input_bytes: raw.input_bytes,
            staged: Vec::new(),
            raw: Some(Box::new(raw)),
            materialized: OnceLock::new(),
            first_points,
            first_z,
            first_w,
            first_extra,
            gpu: Mutex::new(None),
        })
    }

    pub fn instances(&self) -> usize {
        self.instances
    }

    pub fn inst_mask(&self) -> u8 {
        self.inst_mask
    }

    pub fn is_inline(&self) -> bool {
        self.inline_staged
    }

    pub fn vertices(&self) -> usize {
        self.vertices
    }

    pub fn attrs(&self) -> u8 {
        self.attrs
    }

    pub fn indices_len(&self) -> usize {
        self.indices_len
    }

    pub fn triangles(&self) -> usize {
        let per = if self.indices_len > 0 {
            self.indices_len / 3
        } else {
            self.vertices / 3
        };
        per * self.instances
    }

    pub fn bytes(&self) -> usize {
        self.input_bytes
    }

    pub fn write_payload_into(&self, dst: &mut [u8]) -> io::Result<()> {
        if let Some(raw) = &self.raw {
            return raw.write_into(dst);
        }
        if dst.len() < self.staged.len() {
            return Err(invalid("general mesh destination too small"));
        }
        dst[..self.staged.len()].copy_from_slice(&self.staged);
        Ok(())
    }

    pub fn staged(&self) -> &[u8] {
        if let Some(raw) = &self.raw {
            return self.materialized.get_or_init(|| {
                let mut v = vec![0u8; raw.input_bytes];
                let _ = raw.write_into(&mut v);
                v
            });
        }
        &self.staged
    }

    pub fn layout(&self, streams: u8) -> io::Result<GeneralMeshLayout> {
        GeneralMeshLayout::new_instanced(
            self.vertices,
            self.indices_len,
            self.instances,
            self.attrs,
            self.inst_mask,
            streams,
        )
        .map_err(io::Error::other)
    }

    pub(in crate::triangle::batch) fn gpu_slice(
        &self,
        device: &Device,
    ) -> io::Result<(Buffer, u64)> {
        let dev_id = device.id();
        {
            let guard = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((id, bo, off)) = guard.as_ref()
                && *id == dev_id
                && !device.is_lost()
            {
                return Ok((bo.clone(), *off));
            }
        }
        let (bo, off) = device.allocate_mesh_slice(self.staged())?;
        let mut guard = self.gpu.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some((dev_id, bo.clone(), off));
        Ok((bo, off))
    }
}

#[derive(Clone, Copy)]
pub(super) struct GeneralDraw<'s, 'a> {
    pub(super) mesh: &'a Arc<GeneralMesh>,
    pub(super) program: &'a Program,
    pub(super) uniforms: &'a [f32],
    pub(super) texture: Option<&'a crate::SampledImage>,
    pub(super) state: &'s RasterState,
}

impl<'a> GeneralDraw<'_, 'a> {
    pub(super) fn head(self, size: [u32; 2], stride: u32) -> RasterDraw<'a> {
        let pos_w = (self.program.position_components() == 4).then_some(self.mesh.first_w);
        let pos_z = (self.program.position_components() >= 3).then_some(self.mesh.first_z);
        let is_general = self.program.is_general();
        let uv = (!is_general && self.program.uv_attribute().is_some())
            .then(|| self.mesh.first_extra[0].map(|v| [v[0], v[1]]));
        let colors = (!is_general && self.program.color_attribute().is_some())
            .then_some(self.mesh.first_extra[1]);
        RasterDraw {
            texture: self.texture,
            occlusion: None,
            extra: (is_general && self.mesh.attrs > 1).then_some(&self.mesh.first_extra),
            draw: BatchDraw {
                program: self.program,
                uniforms: self.uniforms,
                triangle: Triangle {
                    size,
                    stride,
                    points: self.mesh.first_points,
                    color: [0; 4],
                    clear: [0; 4],
                },
            },
            state: RasterState {
                position_z: pos_z,
                position_w: pos_w,
                uv,
                colors,
                ..*self.state
            },
        }
    }
}

#[cfg(test)]
mod raw_tests {
    use super::*;

    #[test]
    fn raw_mesh_skin6_i8_dense_and_indexed_match_staged_bytes() {
        let n_verts = 4usize;
        let stride0 = 28usize;
        let stride1 = 8usize;
        let mut vbo0 = vec![0u8; n_verts * stride0];
        let mut vbo1 = vec![0u8; n_verts * stride1];
        for v in 0..n_verts {
            let b0 = v * stride0;
            // uv @ 0 (F32_2)
            vbo0[b0..b0 + 4].copy_from_slice(&(v as f32 * 0.25).to_le_bytes());
            vbo0[b0 + 4..b0 + 8].copy_from_slice(&(1.0 - v as f32 * 0.25).to_le_bytes());
            // col @ 8 (U8N4)
            vbo0[b0 + 8..b0 + 12].copy_from_slice(&[255, (v * 60) as u8, 128, 255]);
            // nrm @ 12 (I8N4)
            vbo0[b0 + 12..b0 + 16].copy_from_slice(&[127u8, 0u8, (-128i8) as u8, 64u8]);
            // pos @ 16 (F32_3)
            vbo0[b0 + 16..b0 + 20].copy_from_slice(&(v as f32).to_le_bytes());
            vbo0[b0 + 20..b0 + 24].copy_from_slice(&(-1.5 + v as f32).to_le_bytes());
            vbo0[b0 + 24..b0 + 28].copy_from_slice(&(0.5f32).to_le_bytes());

            let b1 = v * stride1;
            vbo1[b1..b1 + 4].copy_from_slice(&[255, 0, 0, 0]);
            vbo1[b1 + 4..b1 + 8].copy_from_slice(&[0, 128, 64, 0]);
        }
        let raw_idx_vals: [u16; 6] = [10, 11, 12, 12, 11, 13];
        let mut raw_indices = Vec::new();
        for &i in &raw_idx_vals {
            raw_indices.extend_from_slice(&i.to_le_bytes());
        }
        let (_stride, index_offset, input_bytes) =
            GeneralMesh::staged_layout(n_verts, raw_idx_vals.len(), 6).unwrap();
        let mut attrs = [RawAttrSpec {
            fmt: RawAttrFmt::Const([0; 4]),
            buf_idx: 0,
            offset: 0,
            stride: 0,
        }; 8];
        attrs[0] = RawAttrSpec { fmt: RawAttrFmt::F32_3, buf_idx: 0, offset: 16, stride: stride0 };
        attrs[1] = RawAttrSpec { fmt: RawAttrFmt::I8N4, buf_idx: 0, offset: 12, stride: stride0 };
        attrs[2] = RawAttrSpec { fmt: RawAttrFmt::F32_2, buf_idx: 0, offset: 0, stride: stride0 };
        attrs[3] = RawAttrSpec { fmt: RawAttrFmt::U8N4, buf_idx: 0, offset: 8, stride: stride0 };
        attrs[4] = RawAttrSpec { fmt: RawAttrFmt::U8N4, buf_idx: 1, offset: 0, stride: stride1 };
        attrs[5] = RawAttrSpec { fmt: RawAttrFmt::U8N4, buf_idx: 1, offset: 4, stride: stride1 };
        let mut padded = vec![0xEEu8; 64];
        padded.extend_from_slice(&vbo0);
        padded.extend_from_slice(&[0xDDu8; 32]);
        let shared_vbo0 = SharedBuf::from_vec(padded);
        let raw = RawMesh {
            bufs: vec![
                RawBuf::Shared {
                    data: shared_vbo0,
                    start: 64,
                    len: vbo0.len(),
                },
                RawBuf::Owned(vbo1),
            ],
            raw_indices: RawBuf::Owned(raw_indices),
            min_id: 10,
            unique: Vec::new(),
            attrs,
            n_attrs: 6,
            n_verts,
            indices_len: raw_idx_vals.len(),
            index_offset,
            input_bytes,
        };
        let mesh = GeneralMesh::new_raw(raw, [[[0.0; 4]; 3]; 8]).unwrap();
        let mut out = vec![0xAAu8; input_bytes];
        mesh.write_payload_into(&mut out).unwrap();
        assert_eq!(out.as_slice(), mesh.staged());
        // Verify shifted indices: [0, 1, 2, 2, 1, 3]
        let decoded_idx: Vec<u16> = out[index_offset..index_offset + 12]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(decoded_idx, vec![0, 1, 2, 2, 1, 3]);
        // Verify vertex 2 pos.x == 2.0 and nrm.z == -1.0
        let v2_pos_x = f32::from_le_bytes(out[2 * 96..2 * 96 + 4].try_into().unwrap());
        let v2_nrm_z = f32::from_le_bytes(out[2 * 96 + 16 + 8..2 * 96 + 16 + 12].try_into().unwrap());
        assert_eq!(v2_pos_x, 2.0);
        assert_eq!(v2_nrm_z, -1.0);
    }

    #[test]
    fn raw_mesh_u8_i8_norm_is_bit_exact_across_all_256_values() {
        let n_verts = 64usize;
        let stride0 = 28usize;
        let stride1 = 8usize;
        let mut vbo0 = Vec::with_capacity(n_verts * stride0);
        let mut vbo1 = Vec::with_capacity(n_verts * stride1);
        for i in 0..n_verts {
            let b0 = (i * 4) as u8;
            let b1 = (i * 4 + 1) as u8;
            let b2 = (i * 4 + 2) as u8;
            let b3 = (i * 4 + 3) as u8;
            // uv (0..8), col u8n4 (8..12), nrm i8n4 (12..16), pos f32x3 (16..28)
            vbo0.extend_from_slice(&(i as f32).to_le_bytes());
            vbo0.extend_from_slice(&(0.5f32).to_le_bytes());
            vbo0.extend_from_slice(&[b0, b1, b2, b3]);
            vbo0.extend_from_slice(&[b0, b1, b2, b3]);
            vbo0.extend_from_slice(&(i as f32).to_le_bytes());
            vbo0.extend_from_slice(&(0.0f32).to_le_bytes());
            vbo0.extend_from_slice(&(1.0f32).to_le_bytes());
            vbo1.extend_from_slice(&[b3, b2, b1, b0, b0, b2, b1, b3]);
        }
        let mut raw_indices = Vec::new();
        for i in 0..3u16 {
            raw_indices.extend_from_slice(&i.to_le_bytes());
        }
        let (_stride, index_offset, input_bytes) =
            GeneralMesh::staged_layout(n_verts, 3, 6).unwrap();
        let mut attrs = [RawAttrSpec {
            fmt: RawAttrFmt::Const([0; 4]),
            buf_idx: 0,
            offset: 0,
            stride: 0,
        }; 8];
        attrs[0] = RawAttrSpec { fmt: RawAttrFmt::F32_3, buf_idx: 0, offset: 16, stride: stride0 };
        attrs[1] = RawAttrSpec { fmt: RawAttrFmt::I8N4, buf_idx: 0, offset: 12, stride: stride0 };
        attrs[2] = RawAttrSpec { fmt: RawAttrFmt::F32_2, buf_idx: 0, offset: 0, stride: stride0 };
        attrs[3] = RawAttrSpec { fmt: RawAttrFmt::U8N4, buf_idx: 0, offset: 8, stride: stride0 };
        attrs[4] = RawAttrSpec { fmt: RawAttrFmt::U8N4, buf_idx: 1, offset: 0, stride: stride1 };
        attrs[5] = RawAttrSpec { fmt: RawAttrFmt::U8N4, buf_idx: 1, offset: 4, stride: stride1 };
        let raw = RawMesh {
            bufs: vec![RawBuf::Owned(vbo0), RawBuf::Owned(vbo1)],
            raw_indices: RawBuf::Owned(raw_indices),
            min_id: 0,
            unique: Vec::new(),
            attrs,
            n_attrs: 6,
            n_verts,
            indices_len: 3,
            index_offset,
            input_bytes,
        };
        let mut out = vec![0u8; input_bytes];
        raw.write_into(&mut out).unwrap();
        for i in 0..n_verts {
            let base = i * 96;
            for lane in 0..4 {
                let byte = (i * 4 + lane) as usize;
                let got_i8 = u32::from_le_bytes(
                    out[base + 16 + lane * 4..base + 16 + lane * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                let got_u8 = u32::from_le_bytes(
                    out[base + 48 + lane * 4..base + 48 + lane * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(got_i8, I8_NORM_BITS[byte], "i8 mismatch at byte {byte}");
                assert_eq!(got_u8, U8_NORM_BITS[byte], "u8 mismatch at byte {byte}");
            }
        }
    }
}
