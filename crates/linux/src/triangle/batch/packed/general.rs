//! Frozen single-instance static geometry for general shaders (`1..=4` vec4
//! attributes, optional `UINT16` indices). Staged inputs upload lazily to a
//! persistent read-only GPU buffer so steady-state frames avoid CPU vertex
//! expansion, repacking and staging copies.
use super::*;
use crate::Primitive;
use std::ops::Range;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use triangle::list::{
    AttrFormat, CompactAttrs, DirectInputs, GeneralMeshLayout, IndexType, MAX_ATTRIBUTES,
    MAX_DIRECT_BUFFERS, MAX_STREAMS,
};

pub(in crate::triangle::batch) type MeshHead<'a> =
    ([[f32; 2]; 3], [f32; 3], &'a [[[f32; 4]; 3]; 3]);

/// One client vertex buffer read in place: the BO byte offset of vertex 0,
/// its stride and the readable bytes from that offset.
#[derive(Clone, Copy, Debug)]
pub struct DirectBuf {
    pub offset: u64,
    pub stride: u32,
    pub bytes: u32,
}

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

/// Convert an IEEE 754 binary16 bit pattern to `f32` (handling normals, subnormals, inf, NaN).
#[inline]
pub fn f16_to_f32(raw: u16) -> f32 {
    let sign = u32::from(raw & 0x8000) << 16;
    let exp = (raw >> 10) & 0x1f;
    let frac = u32::from(raw & 0x03ff);
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 113u32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((u32::from(exp) + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawAttrFmt {
    F32_1,
    F32_2,
    F32_3,
    F32_4,
    F16_1,
    F16_2,
    F16_3,
    F16_4,
    U8N1,
    U8N2,
    U8N3,
    U8N4,
    /// Blue comes first.
    Bgra8Unorm,
    I8N1,
    I8N2,
    I8N3,
    I8N4,
    U8S1,
    U8S2,
    U8S3,
    U8S4,
    I8S1,
    I8S2,
    I8S3,
    I8S4,
    U16N1,
    U16N2,
    U16N3,
    U16N4,
    I16N1,
    I16N2,
    I16N3,
    I16N4,
    U16S1,
    U16S2,
    U16S3,
    U16S4,
    I16S1,
    I16S2,
    I16S3,
    I16S4,
    Rgb10A2Unorm,
    Rgb10A2Snorm,
    Rgb10A2Uscaled,
    Rgb10A2Sscaled,
    Rgb10A2Uint,
    Rgb10A2Sint,
    U8I1,
    U8I2,
    U8I3,
    U8I4,
    I8I1,
    I8I2,
    I8I3,
    I8I4,
    U16I1,
    U16I2,
    U16I3,
    U16I4,
    I16I1,
    I16I2,
    I16I3,
    I16I4,
    U32I1,
    U32I2,
    U32I3,
    U32I4,
    I32I1,
    I32I2,
    I32I3,
    I32I4,
    Const([u32; 4]),
}

impl RawAttrFmt {
    /// Returns `true` for pure integer (`UINT`/`SINT`) vertex attributes that
    /// should not be converted to float.
    #[inline]
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::U8I1
                | Self::U8I2
                | Self::U8I3
                | Self::U8I4
                | Self::I8I1
                | Self::I8I2
                | Self::I8I3
                | Self::I8I4
                | Self::U16I1
                | Self::U16I2
                | Self::U16I3
                | Self::U16I4
                | Self::I16I1
                | Self::I16I2
                | Self::I16I3
                | Self::I16I4
                | Self::U32I1
                | Self::U32I2
                | Self::U32I3
                | Self::U32I4
                | Self::I32I1
                | Self::I32I2
                | Self::I32I3
                | Self::Rgb10A2Uint
                | Self::Rgb10A2Sint
                | Self::I32I4
        )
    }

    /// Returns `(hw_format, byte_width)`.
    #[inline]
    pub const fn hw(self) -> (AttrFormat, usize) {
        raw_fmt_hw(self)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RawAttrSpec {
    pub fmt: RawAttrFmt,
    pub buf_idx: u8,
    pub offset: usize,
    pub stride: usize,
}
impl RawAttrSpec {
    /// Zeros, for the places behind the last attribute.
    pub const NONE: Self = Self {
        fmt: RawAttrFmt::Const([0; 4]),
        buf_idx: 0,
        offset: 0,
        stride: 0,
    };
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
    pub attrs: [RawAttrSpec; MAX_ATTRIBUTES],
    pub n_attrs: u8,
    pub n_verts: usize,
    pub indices_len: usize,
    pub index_offset: usize,
    pub input_bytes: usize,
    pub compact: Option<CompactAttrs>,
}

const fn raw_fmt_hw(fmt: RawAttrFmt) -> (AttrFormat, usize) {
    let hw = match fmt {
        RawAttrFmt::F32_1 => AttrFormat::R32F,
        RawAttrFmt::F32_2 => AttrFormat::Rg32F,
        RawAttrFmt::F32_3 => AttrFormat::Rgb32F,
        RawAttrFmt::F32_4 | RawAttrFmt::Const(_) => AttrFormat::Rgba32F,
        RawAttrFmt::F16_1 => AttrFormat::R16F,
        RawAttrFmt::F16_2 => AttrFormat::Rg16F,
        RawAttrFmt::F16_3 => AttrFormat::Rgb16F,
        RawAttrFmt::F16_4 => AttrFormat::Rgba16F,
        RawAttrFmt::U8N1 => AttrFormat::R8Unorm,
        RawAttrFmt::U8N2 => AttrFormat::Rg8Unorm,
        RawAttrFmt::U8N3 => AttrFormat::Rgb8Unorm,
        RawAttrFmt::U8N4 => AttrFormat::Rgba8Unorm,
        RawAttrFmt::Bgra8Unorm => AttrFormat::Bgra8Unorm,
        RawAttrFmt::I8N1 => AttrFormat::R8Snorm,
        RawAttrFmt::I8N2 => AttrFormat::Rg8Snorm,
        RawAttrFmt::I8N3 => AttrFormat::Rgb8Snorm,
        RawAttrFmt::I8N4 => AttrFormat::Rgba8Snorm,
        RawAttrFmt::U8S1 | RawAttrFmt::U8I1 => AttrFormat::R8Uint,
        RawAttrFmt::U8S2 | RawAttrFmt::U8I2 => AttrFormat::Rg8Uint,
        RawAttrFmt::U8S3 | RawAttrFmt::U8I3 => AttrFormat::Rgb8Uint,
        RawAttrFmt::U8S4 | RawAttrFmt::U8I4 => AttrFormat::Rgba8Uint,
        RawAttrFmt::I8S1 | RawAttrFmt::I8I1 => AttrFormat::R8Sint,
        RawAttrFmt::I8S2 | RawAttrFmt::I8I2 => AttrFormat::Rg8Sint,
        RawAttrFmt::I8S3 | RawAttrFmt::I8I3 => AttrFormat::Rgb8Sint,
        RawAttrFmt::I8S4 | RawAttrFmt::I8I4 => AttrFormat::Rgba8Sint,
        RawAttrFmt::U16N1 => AttrFormat::R16Unorm,
        RawAttrFmt::U16N2 => AttrFormat::Rg16Unorm,
        RawAttrFmt::U16N3 => AttrFormat::Rgb16Unorm,
        RawAttrFmt::U16N4 => AttrFormat::Rgba16Unorm,
        RawAttrFmt::I16N1 => AttrFormat::R16Snorm,
        RawAttrFmt::I16N2 => AttrFormat::Rg16Snorm,
        RawAttrFmt::I16N3 => AttrFormat::Rgb16Snorm,
        RawAttrFmt::I16N4 => AttrFormat::Rgba16Snorm,
        RawAttrFmt::U16S1 | RawAttrFmt::U16I1 => AttrFormat::R16Uint,
        RawAttrFmt::U16S2 | RawAttrFmt::U16I2 => AttrFormat::Rg16Uint,
        RawAttrFmt::U16S3 | RawAttrFmt::U16I3 => AttrFormat::Rgb16Uint,
        RawAttrFmt::U16S4 | RawAttrFmt::U16I4 => AttrFormat::Rgba16Uint,
        RawAttrFmt::I16S1 | RawAttrFmt::I16I1 => AttrFormat::R16Sint,
        RawAttrFmt::I16S2 | RawAttrFmt::I16I2 => AttrFormat::Rg16Sint,
        RawAttrFmt::I16S3 | RawAttrFmt::I16I3 => AttrFormat::Rgb16Sint,
        RawAttrFmt::I16S4 | RawAttrFmt::I16I4 => AttrFormat::Rgba16Sint,
        RawAttrFmt::U32I1 => AttrFormat::R32Uint,
        RawAttrFmt::U32I2 => AttrFormat::Rg32Uint,
        RawAttrFmt::U32I3 => AttrFormat::Rgb32Uint,
        RawAttrFmt::U32I4 => AttrFormat::Rgba32Uint,
        RawAttrFmt::I32I1 => AttrFormat::R32Sint,
        RawAttrFmt::I32I2 => AttrFormat::Rg32Sint,
        RawAttrFmt::I32I3 => AttrFormat::Rgb32Sint,
        RawAttrFmt::I32I4 => AttrFormat::Rgba32Sint,
        RawAttrFmt::Rgb10A2Unorm => AttrFormat::Rgb10A2Unorm,
        RawAttrFmt::Rgb10A2Snorm => AttrFormat::Rgb10A2Snorm,
        RawAttrFmt::Rgb10A2Uscaled | RawAttrFmt::Rgb10A2Uint => AttrFormat::Rgb10A2Uint,
        RawAttrFmt::Rgb10A2Sscaled | RawAttrFmt::Rgb10A2Sint => AttrFormat::Rgb10A2Sint,
    };
    (hw, hw.bytes())
}

/// Decode one packed vertex attribute element into 4 little-endian 32-bit words
/// (FP32 bits for float/norm/scaled formats, raw `u32`/`i32` for integer formats).
#[inline]
pub fn decode_raw_attr_bits(fmt: RawAttrFmt, src: &[u8]) -> [u32; 4] {
    if let RawAttrFmt::Const(c) = fmt {
        return c;
    }
    let is_int = fmt.is_integer();
    let one = if is_int { 1u32 } else { 1.0f32.to_bits() };
    let mut out = [0u32, 0, 0, one];
    let rd_u16 = |i: usize| u16::from_le_bytes([src[i], src[i + 1]]);
    let rd_i16 = |i: usize| i16::from_le_bytes([src[i], src[i + 1]]);
    let rd_u32 = |i: usize| u32::from_le_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]]);
    let rd_i32 = |i: usize| i32::from_le_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]]);
    let u16n = |i: usize| (f32::from(rd_u16(i)) / 65535.0).to_bits();
    let i16n = |i: usize| (f32::from(rd_i16(i)) / 32767.0).max(-1.0).to_bits();
    fn fill(out: &mut [u32; 4], n: usize, mut f: impl FnMut(usize) -> u32) {
        for (i, slot) in out.iter_mut().take(n).enumerate() {
            *slot = f(i);
        }
    }
    match fmt {
        RawAttrFmt::F32_1 => fill(&mut out, 1, |i| rd_u32(i * 4)),
        RawAttrFmt::F32_2 => fill(&mut out, 2, |i| rd_u32(i * 4)),
        RawAttrFmt::F32_3 => fill(&mut out, 3, |i| rd_u32(i * 4)),
        RawAttrFmt::F32_4 => fill(&mut out, 4, |i| rd_u32(i * 4)),
        RawAttrFmt::F16_1 => fill(&mut out, 1, |i| f16_to_f32(rd_u16(i * 2)).to_bits()),
        RawAttrFmt::F16_2 => fill(&mut out, 2, |i| f16_to_f32(rd_u16(i * 2)).to_bits()),
        RawAttrFmt::F16_3 => fill(&mut out, 3, |i| f16_to_f32(rd_u16(i * 2)).to_bits()),
        RawAttrFmt::F16_4 => fill(&mut out, 4, |i| f16_to_f32(rd_u16(i * 2)).to_bits()),
        RawAttrFmt::U8N1 => fill(&mut out, 1, |i| U8_NORM_BITS[src[i] as usize]),
        RawAttrFmt::U8N2 => fill(&mut out, 2, |i| U8_NORM_BITS[src[i] as usize]),
        RawAttrFmt::U8N3 => fill(&mut out, 3, |i| U8_NORM_BITS[src[i] as usize]),
        RawAttrFmt::U8N4 => fill(&mut out, 4, |i| U8_NORM_BITS[src[i] as usize]),
        RawAttrFmt::Bgra8Unorm => {
            fill(&mut out, 4, |i| U8_NORM_BITS[src[i] as usize]);
            out.swap(0, 2);
        }
        RawAttrFmt::I8N1 => fill(&mut out, 1, |i| I8_NORM_BITS[src[i] as usize]),
        RawAttrFmt::I8N2 => fill(&mut out, 2, |i| I8_NORM_BITS[src[i] as usize]),
        RawAttrFmt::I8N3 => fill(&mut out, 3, |i| I8_NORM_BITS[src[i] as usize]),
        RawAttrFmt::I8N4 => fill(&mut out, 4, |i| I8_NORM_BITS[src[i] as usize]),
        RawAttrFmt::U8S1 => fill(&mut out, 1, |i| f32::from(src[i]).to_bits()),
        RawAttrFmt::U8S2 => fill(&mut out, 2, |i| f32::from(src[i]).to_bits()),
        RawAttrFmt::U8S3 => fill(&mut out, 3, |i| f32::from(src[i]).to_bits()),
        RawAttrFmt::U8S4 => fill(&mut out, 4, |i| f32::from(src[i]).to_bits()),
        RawAttrFmt::I8S1 => fill(&mut out, 1, |i| f32::from(src[i] as i8).to_bits()),
        RawAttrFmt::I8S2 => fill(&mut out, 2, |i| f32::from(src[i] as i8).to_bits()),
        RawAttrFmt::I8S3 => fill(&mut out, 3, |i| f32::from(src[i] as i8).to_bits()),
        RawAttrFmt::I8S4 => fill(&mut out, 4, |i| f32::from(src[i] as i8).to_bits()),
        RawAttrFmt::U16N1 => fill(&mut out, 1, |i| u16n(i * 2)),
        RawAttrFmt::U16N2 => fill(&mut out, 2, |i| u16n(i * 2)),
        RawAttrFmt::U16N3 => fill(&mut out, 3, |i| u16n(i * 2)),
        RawAttrFmt::U16N4 => fill(&mut out, 4, |i| u16n(i * 2)),
        RawAttrFmt::I16N1 => fill(&mut out, 1, |i| i16n(i * 2)),
        RawAttrFmt::I16N2 => fill(&mut out, 2, |i| i16n(i * 2)),
        RawAttrFmt::I16N3 => fill(&mut out, 3, |i| i16n(i * 2)),
        RawAttrFmt::I16N4 => fill(&mut out, 4, |i| i16n(i * 2)),
        RawAttrFmt::U16S1 => fill(&mut out, 1, |i| f32::from(rd_u16(i * 2)).to_bits()),
        RawAttrFmt::U16S2 => fill(&mut out, 2, |i| f32::from(rd_u16(i * 2)).to_bits()),
        RawAttrFmt::U16S3 => fill(&mut out, 3, |i| f32::from(rd_u16(i * 2)).to_bits()),
        RawAttrFmt::U16S4 => fill(&mut out, 4, |i| f32::from(rd_u16(i * 2)).to_bits()),
        RawAttrFmt::I16S1 => fill(&mut out, 1, |i| f32::from(rd_i16(i * 2)).to_bits()),
        RawAttrFmt::I16S2 => fill(&mut out, 2, |i| f32::from(rd_i16(i * 2)).to_bits()),
        RawAttrFmt::I16S3 => fill(&mut out, 3, |i| f32::from(rd_i16(i * 2)).to_bits()),
        RawAttrFmt::I16S4 => fill(&mut out, 4, |i| f32::from(rd_i16(i * 2)).to_bits()),
        RawAttrFmt::U8I1 => fill(&mut out, 1, |i| u32::from(src[i])),
        RawAttrFmt::U8I2 => fill(&mut out, 2, |i| u32::from(src[i])),
        RawAttrFmt::U8I3 => fill(&mut out, 3, |i| u32::from(src[i])),
        RawAttrFmt::U8I4 => fill(&mut out, 4, |i| u32::from(src[i])),
        RawAttrFmt::I8I1 => fill(&mut out, 1, |i| i32::from(src[i] as i8) as u32),
        RawAttrFmt::I8I2 => fill(&mut out, 2, |i| i32::from(src[i] as i8) as u32),
        RawAttrFmt::I8I3 => fill(&mut out, 3, |i| i32::from(src[i] as i8) as u32),
        RawAttrFmt::I8I4 => fill(&mut out, 4, |i| i32::from(src[i] as i8) as u32),
        RawAttrFmt::U16I1 => fill(&mut out, 1, |i| u32::from(rd_u16(i * 2))),
        RawAttrFmt::U16I2 => fill(&mut out, 2, |i| u32::from(rd_u16(i * 2))),
        RawAttrFmt::U16I3 => fill(&mut out, 3, |i| u32::from(rd_u16(i * 2))),
        RawAttrFmt::U16I4 => fill(&mut out, 4, |i| u32::from(rd_u16(i * 2))),
        RawAttrFmt::I16I1 => fill(&mut out, 1, |i| i32::from(rd_i16(i * 2)) as u32),
        RawAttrFmt::I16I2 => fill(&mut out, 2, |i| i32::from(rd_i16(i * 2)) as u32),
        RawAttrFmt::I16I3 => fill(&mut out, 3, |i| i32::from(rd_i16(i * 2)) as u32),
        RawAttrFmt::I16I4 => fill(&mut out, 4, |i| i32::from(rd_i16(i * 2)) as u32),
        RawAttrFmt::U32I1 => fill(&mut out, 1, |i| rd_u32(i * 4)),
        RawAttrFmt::U32I2 => fill(&mut out, 2, |i| rd_u32(i * 4)),
        RawAttrFmt::U32I3 => fill(&mut out, 3, |i| rd_u32(i * 4)),
        RawAttrFmt::U32I4 => fill(&mut out, 4, |i| rd_u32(i * 4)),
        RawAttrFmt::I32I1 => fill(&mut out, 1, |i| rd_i32(i * 4) as u32),
        RawAttrFmt::I32I2 => fill(&mut out, 2, |i| rd_i32(i * 4) as u32),
        RawAttrFmt::I32I3 => fill(&mut out, 3, |i| rd_i32(i * 4) as u32),
        RawAttrFmt::I32I4 => fill(&mut out, 4, |i| rd_i32(i * 4) as u32),
        RawAttrFmt::Rgb10A2Unorm | RawAttrFmt::Rgb10A2Uscaled | RawAttrFmt::Rgb10A2Uint => {
            let v = rd_u32(0);
            let norm = matches!(fmt, RawAttrFmt::Rgb10A2Unorm);
            let raw_int = matches!(fmt, RawAttrFmt::Rgb10A2Uint);
            for (i, slot) in out.iter_mut().enumerate() {
                let bits = if i == 3 { 2 } else { 10 };
                let raw = (v >> (i * 10)) & ((1u32 << bits) - 1);
                *slot = if raw_int {
                    raw
                } else if norm {
                    (raw as f32 / ((1u32 << bits) - 1) as f32).to_bits()
                } else {
                    (raw as f32).to_bits()
                };
            }
        }
        RawAttrFmt::Rgb10A2Snorm | RawAttrFmt::Rgb10A2Sscaled | RawAttrFmt::Rgb10A2Sint => {
            let v = rd_u32(0);
            let norm = matches!(fmt, RawAttrFmt::Rgb10A2Snorm);
            let raw_int = matches!(fmt, RawAttrFmt::Rgb10A2Sint);
            for (i, slot) in out.iter_mut().enumerate() {
                let bits = if i == 3 { 2 } else { 10 };
                let raw = (v >> (i * 10)) & ((1u32 << bits) - 1);
                let s = ((raw << (32 - bits)) as i32) >> (32 - bits);
                *slot = if raw_int {
                    s as u32
                } else if norm {
                    (s as f32 / ((1i32 << (bits - 1)) - 1) as f32)
                        .max(-1.0)
                        .to_bits()
                } else {
                    (s as f32).to_bits()
                };
            }
        }
        RawAttrFmt::Const(_) => unreachable!(),
    }
    out.map(u32::to_le)
}

fn decode_hw_attr_f32(fmt: AttrFormat, src: &[u8]) -> [f32; 4] {
    let mut out = [0.0f32, 0.0, 0.0, 1.0];
    let rd_u16 = |i: usize| u16::from_le_bytes([src[i], src[i + 1]]);
    let rd_i16 = |i: usize| i16::from_le_bytes([src[i], src[i + 1]]);
    let rd_u32 = |i: usize| u32::from_le_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]]);
    let rd_f32 = |i: usize| f32::from_bits(rd_u32(i));
    let u8n = |i: usize| f32::from_bits(U8_NORM_BITS[src[i] as usize]);
    let i8n = |i: usize| f32::from_bits(I8_NORM_BITS[src[i] as usize]);
    let u16n = |i: usize| f32::from(rd_u16(i)) / 65535.0;
    let i16n = |i: usize| (f32::from(rd_i16(i)) / 32767.0).max(-1.0);
    fn fill(out: &mut [f32; 4], n: usize, mut f: impl FnMut(usize) -> f32) {
        for (i, slot) in out.iter_mut().take(n).enumerate() {
            *slot = f(i);
        }
    }
    match fmt {
        AttrFormat::R32F => fill(&mut out, 1, |i| rd_f32(i * 4)),
        AttrFormat::Rg32F => fill(&mut out, 2, |i| rd_f32(i * 4)),
        AttrFormat::Rgb32F => fill(&mut out, 3, |i| rd_f32(i * 4)),
        AttrFormat::Rgba32F => fill(&mut out, 4, |i| rd_f32(i * 4)),
        AttrFormat::R16F => fill(&mut out, 1, |i| f16_to_f32(rd_u16(i * 2))),
        AttrFormat::Rg16F => fill(&mut out, 2, |i| f16_to_f32(rd_u16(i * 2))),
        AttrFormat::Rgb16F => fill(&mut out, 3, |i| f16_to_f32(rd_u16(i * 2))),
        AttrFormat::Rgba16F => fill(&mut out, 4, |i| f16_to_f32(rd_u16(i * 2))),
        AttrFormat::R8Unorm => fill(&mut out, 1, u8n),
        AttrFormat::Rg8Unorm => fill(&mut out, 2, u8n),
        AttrFormat::Rgb8Unorm => fill(&mut out, 3, u8n),
        AttrFormat::Rgba8Unorm => fill(&mut out, 4, u8n),
        AttrFormat::Bgra8Unorm => {
            fill(&mut out, 4, u8n);
            out.swap(0, 2);
        }
        AttrFormat::R8Snorm => fill(&mut out, 1, i8n),
        AttrFormat::Rg8Snorm => fill(&mut out, 2, i8n),
        AttrFormat::Rgb8Snorm => fill(&mut out, 3, i8n),
        AttrFormat::Rgba8Snorm => fill(&mut out, 4, i8n),
        AttrFormat::R16Unorm => fill(&mut out, 1, |i| u16n(i * 2)),
        AttrFormat::Rg16Unorm => fill(&mut out, 2, |i| u16n(i * 2)),
        AttrFormat::Rgb16Unorm => fill(&mut out, 3, |i| u16n(i * 2)),
        AttrFormat::Rgba16Unorm => fill(&mut out, 4, |i| u16n(i * 2)),
        AttrFormat::R16Snorm => fill(&mut out, 1, |i| i16n(i * 2)),
        AttrFormat::Rg16Snorm => fill(&mut out, 2, |i| i16n(i * 2)),
        AttrFormat::Rgb16Snorm => fill(&mut out, 3, |i| i16n(i * 2)),
        AttrFormat::Rgba16Snorm => fill(&mut out, 4, |i| i16n(i * 2)),
        AttrFormat::R8Uint => fill(&mut out, 1, |i| f32::from(src[i])),
        AttrFormat::Rg8Uint => fill(&mut out, 2, |i| f32::from(src[i])),
        AttrFormat::Rgb8Uint => fill(&mut out, 3, |i| f32::from(src[i])),
        AttrFormat::Rgba8Uint => fill(&mut out, 4, |i| f32::from(src[i])),
        AttrFormat::R8Sint => fill(&mut out, 1, |i| f32::from(src[i] as i8)),
        AttrFormat::Rg8Sint => fill(&mut out, 2, |i| f32::from(src[i] as i8)),
        AttrFormat::Rgb8Sint => fill(&mut out, 3, |i| f32::from(src[i] as i8)),
        AttrFormat::Rgba8Sint => fill(&mut out, 4, |i| f32::from(src[i] as i8)),
        AttrFormat::R16Uint => fill(&mut out, 1, |i| f32::from(rd_u16(i * 2))),
        AttrFormat::Rg16Uint => fill(&mut out, 2, |i| f32::from(rd_u16(i * 2))),
        AttrFormat::Rgb16Uint => fill(&mut out, 3, |i| f32::from(rd_u16(i * 2))),
        AttrFormat::Rgba16Uint => fill(&mut out, 4, |i| f32::from(rd_u16(i * 2))),
        AttrFormat::R16Sint => fill(&mut out, 1, |i| f32::from(rd_i16(i * 2))),
        AttrFormat::Rg16Sint => fill(&mut out, 2, |i| f32::from(rd_i16(i * 2))),
        AttrFormat::Rgb16Sint => fill(&mut out, 3, |i| f32::from(rd_i16(i * 2))),
        AttrFormat::Rgba16Sint => fill(&mut out, 4, |i| f32::from(rd_i16(i * 2))),
        AttrFormat::R32Uint => fill(&mut out, 1, |i| f32::from_bits(rd_u32(i * 4))),
        AttrFormat::Rg32Uint => fill(&mut out, 2, |i| f32::from_bits(rd_u32(i * 4))),
        AttrFormat::Rgb32Uint => fill(&mut out, 3, |i| f32::from_bits(rd_u32(i * 4))),
        AttrFormat::Rgba32Uint => fill(&mut out, 4, |i| f32::from_bits(rd_u32(i * 4))),
        AttrFormat::R32Sint => fill(&mut out, 1, |i| f32::from_bits(rd_u32(i * 4))),
        AttrFormat::Rg32Sint => fill(&mut out, 2, |i| f32::from_bits(rd_u32(i * 4))),
        AttrFormat::Rgb32Sint => fill(&mut out, 3, |i| f32::from_bits(rd_u32(i * 4))),
        AttrFormat::Rgba32Sint => fill(&mut out, 4, |i| f32::from_bits(rd_u32(i * 4))),
        AttrFormat::Rgb10A2Unorm => {
            let v = rd_u32(0);
            for (i, slot) in out.iter_mut().enumerate() {
                let bits = if i == 3 { 2 } else { 10 };
                *slot =
                    ((v >> (i * 10)) & ((1u32 << bits) - 1)) as f32 / ((1u32 << bits) - 1) as f32;
            }
        }
        AttrFormat::Rgb10A2Snorm => {
            let v = rd_u32(0);
            for (i, slot) in out.iter_mut().enumerate() {
                let bits = if i == 3 { 2 } else { 10 };
                let raw = (v >> (i * 10)) & ((1u32 << bits) - 1);
                let s = ((raw << (32 - bits)) as i32) >> (32 - bits);
                *slot = (s as f32 / ((1i32 << (bits - 1)) - 1) as f32).max(-1.0);
            }
        }
        AttrFormat::Rgb10A2Uint => {
            let v = rd_u32(0);
            for (i, slot) in out.iter_mut().enumerate() {
                let bits = if i == 3 { 2 } else { 10 };
                *slot = ((v >> (i * 10)) & ((1u32 << bits) - 1)) as f32;
            }
        }
        AttrFormat::Rgb10A2Sint => {
            let v = rd_u32(0);
            for (i, slot) in out.iter_mut().enumerate() {
                let bits = if i == 3 { 2 } else { 10 };
                let raw = (v >> (i * 10)) & ((1u32 << bits) - 1);
                *slot = (((raw << (32 - bits)) as i32) >> (32 - bits)) as f32;
            }
        }
    }
    out
}

// Group complete, independently strided source rows before starting the
// vertex loop. Decline incomplete selected rows before writing any bytes.
fn interleave_rows<const SRC: usize, const DST: usize>(
    vertices: &[u8],
    tail: &[u8],
    unique: &[u16],
    dst: &mut [u8],
) -> bool {
    let rows = vertices.as_chunks::<SRC>().0;
    let extras = tail.as_chunks::<8>().0;
    let (output, rest) = dst.as_chunks_mut::<DST>();
    if !rest.is_empty() {
        return false;
    }
    #[inline(always)]
    fn copy<const A: usize, const B: usize>(src: &[u8; A], extra: &[u8; 8], dst: &mut [u8; B]) {
        dst[..12].copy_from_slice(&src[A - 12..]);
        if A == 36 {
            dst[12..24].copy_from_slice(&src[12..24]);
        }
        dst[B - 20..B - 8].copy_from_slice(&src[..12]);
        dst[B - 8..].copy_from_slice(extra);
    }
    if unique.is_empty() {
        if rows.len() < output.len() || extras.len() < output.len() {
            return false;
        }
        for ((src, extra), out) in rows.iter().zip(extras).zip(output) {
            copy(src, extra, out);
        }
    } else {
        if unique.len() != output.len()
            || unique
                .iter()
                .any(|&i| usize::from(i) >= rows.len().min(extras.len()))
        {
            return false;
        }
        for (&id, out) in unique.iter().zip(output) {
            let i = usize::from(id);
            copy(&rows[i], &extras[i], out);
        }
    }
    true
}

impl RawMesh {
    /// Detect if all `0..n_attrs` come directly from one interleaved VBO with a
    /// shared 4-byte-aligned stride matching `compact` (zero per-attr unpack).
    fn direct_single_buf(&self) -> Option<(usize, usize)> {
        let compact = self.compact?;
        let n_attrs = usize::from(self.n_attrs);
        let stride = usize::from(compact.stride);
        if n_attrs == 0 || stride == 0 {
            return None;
        }
        let first = self.attrs[0];
        if matches!(first.fmt, RawAttrFmt::Const(_)) {
            return None;
        }
        let b0 = usize::from(first.buf_idx);
        for s in 0..n_attrs {
            let spec = self.attrs[s];
            if matches!(spec.fmt, RawAttrFmt::Const(_))
                || usize::from(spec.buf_idx) != b0
                || spec.stride != stride
                || spec.offset != usize::from(compact.offsets[s])
            {
                return None;
            }
        }
        Some((b0, stride))
    }

    /// Switch this `RawMesh` to native Bifrost v7 hardware attribute formats
    /// (`RGB32F`, `RG32F`, `RGBA8_UNORM`, `RGBA8_SNORM`, etc.), updating
    /// `compact`, `index_offset`, and `input_bytes`. Returns `true` if compact
    /// layout was enabled.
    pub fn enable_compact(&mut self) -> bool {
        let n_attrs = usize::from(self.n_attrs);
        if !(1..=MAX_ATTRIBUTES).contains(&n_attrs) || self.n_verts == 0 {
            return false;
        }
        let expanded_stride = n_attrs * 16;
        // Case 1: single interleaved VBO with shared 4-byte-aligned stride and
        // 4-byte-aligned >=4B attributes -> zero-unpack direct copy from VBO!
        let mut can_direct = !matches!(self.attrs[0].fmt, RawAttrFmt::Const(_));
        let b0 = self.attrs[0].buf_idx;
        let s0 = self.attrs[0].stride;
        if can_direct {
            can_direct = s0 > 0
                && s0 <= expanded_stride
                && s0 <= usize::from(u16::MAX)
                && s0.is_multiple_of(4);
        }
        if can_direct {
            for &spec in &self.attrs[..n_attrs] {
                if matches!(spec.fmt, RawAttrFmt::Const(_)) {
                    can_direct = false;
                    break;
                }
                let (hw, eb) = raw_fmt_hw(spec.fmt);
                let align = hw.comp_align();
                if spec.buf_idx != b0
                    || spec.stride != s0
                    || spec.offset + eb > s0
                    || !spec.offset.is_multiple_of(align)
                {
                    can_direct = false;
                    break;
                }
            }
        }
        let compact = if can_direct {
            let mut formats = [AttrFormat::Rgba32F; MAX_ATTRIBUTES];
            let mut offsets = [0u16; MAX_ATTRIBUTES];
            for s in 0..n_attrs {
                let (hw, _) = raw_fmt_hw(self.attrs[s].fmt);
                formats[s] = hw;
                offsets[s] = self.attrs[s].offset as u16;
            }
            CompactAttrs {
                stride: s0 as u16,
                formats,
                offsets,
            }
        } else {
            // Case 2: tight hardware-format packing (zero float conversion).
            let mut off = 0usize;
            let mut formats = [AttrFormat::Rgba32F; MAX_ATTRIBUTES];
            let mut offsets = [0u16; MAX_ATTRIBUTES];
            for s in 0..n_attrs {
                let (hw, eb) = raw_fmt_hw(self.attrs[s].fmt);
                off = off.next_multiple_of(hw.comp_align());
                formats[s] = hw;
                offsets[s] = off as u16;
                off += eb;
            }
            let stride = off.next_multiple_of(4);
            if stride == 0 || stride > expanded_stride || stride > usize::from(u16::MAX) {
                return false;
            }
            CompactAttrs {
                stride: stride as u16,
                formats,
                offsets,
            }
        };
        let Ok(layout) =
            GeneralMeshLayout::new_instanced(self.n_verts, self.indices_len, 1, self.n_attrs, 0, 0)
                .and_then(|l| l.with_compact(compact))
        else {
            return false;
        };
        self.compact = Some(compact);
        self.index_offset = layout.index_offset();
        self.input_bytes = layout.input_bytes();
        true
    }

    /// Validate every attribute buffer range and index length up front so
    /// `write_into` is bounds-safe without per-vertex checks.
    pub fn validate(&self) -> io::Result<()> {
        let n_attrs = usize::from(self.n_attrs);
        if !(1..=MAX_ATTRIBUTES).contains(&n_attrs) || self.n_verts == 0 {
            return Err(invalid("invalid raw general mesh dimensions"));
        }
        let out_stride = match self.compact {
            Some(c) => {
                if c.stride == 0 {
                    return Err(invalid("invalid compact raw mesh stride"));
                }
                let s = usize::from(c.stride);
                for idx in 0..n_attrs {
                    let (hw, eb) = raw_fmt_hw(self.attrs[idx].fmt);
                    if c.formats[idx] != hw
                        || usize::from(c.offsets[idx])
                            .checked_add(eb)
                            .is_none_or(|e| e > s)
                    {
                        return Err(invalid("invalid compact raw mesh attribute offset"));
                    }
                }
                s
            }
            None => n_attrs * 16,
        };
        let vertex_bytes = self
            .n_verts
            .checked_mul(out_stride)
            .ok_or_else(|| invalid("raw mesh overflow"))?;
        if self.index_offset < vertex_bytes || self.input_bytes < self.index_offset {
            return Err(invalid("invalid raw mesh layout offsets"));
        }
        if self.indices_len > 0 {
            let idx_bytes = self
                .indices_len
                .checked_mul(2)
                .ok_or_else(|| invalid("raw index overflow"))?;
            if self.raw_indices.len() != idx_bytes
                || self
                    .index_offset
                    .checked_add(idx_bytes)
                    .is_none_or(|e| e > self.input_bytes)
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
            if matches!(spec.fmt, RawAttrFmt::Const(_)) {
                continue;
            }
            let (_, elem_bytes) = raw_fmt_hw(spec.fmt);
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

    // Match byte ranges, independent of shader input semantics. The first
    // stream contributes its final 12 bytes, an optional middle 12 and its
    // first 12 bytes. Two adjacent words from a second stream complete the
    // row. Leave constants and other layouts to the general writer.
    fn write_compact_runs(&self, compact: CompactAttrs, dst: &mut [u8]) -> bool {
        let n = usize::from(self.n_attrs);
        let first = self.attrs[0];
        let (vbo, stride) = (first.buf_idx, first.stride);
        if !matches!((n, stride, compact.stride), (5, 24 | 28, 32) | (6, 36, 44)) {
            return false;
        }
        let extra = self.attrs[n - 1].buf_idx;
        if extra == vbo {
            return false;
        }
        let mut out = 0;
        for (i, s) in self.attrs[..n].iter().enumerate() {
            let expected = match n - i {
                1 => (extra, 8, 4, 4),
                2 => (extra, 8, 0, 4),
                3 => (vbo, stride, 8, 4),
                4 => (vbo, stride, 0, 8),
                5 if n == 6 => (vbo, stride, 12, 12),
                _ => (vbo, stride, stride - 12, 12),
            };
            let width = raw_fmt_hw(s.fmt).1;
            if (s.buf_idx, s.stride, s.offset, width) != expected
                || usize::from(compact.offsets[i]) != out
            {
                return false;
            }
            out += width;
        }
        let vertices = &self.bufs[usize::from(vbo)];
        let tail = &self.bufs[usize::from(extra)];
        match stride {
            24 => interleave_rows::<24, 32>(vertices, tail, &self.unique, dst),
            28 => interleave_rows::<28, 32>(vertices, tail, &self.unique, dst),
            36 => interleave_rows::<36, 44>(vertices, tail, &self.unique, dst),
            _ => false,
        }
    }

    /// Unpack compact raw attributes and indices sequentially into `dst` (which
    /// may be write-combined GPU memory — writes strictly forward, never reads).
    pub fn write_into(&self, dst_bytes: &mut [u8]) -> io::Result<()> {
        if dst_bytes.len() < self.input_bytes {
            return Err(invalid("raw mesh destination slice too short"));
        }
        let n_attrs = usize::from(self.n_attrs);
        let n_verts = self.n_verts;
        if let Some(compact) = self.compact {
            let out_stride = usize::from(compact.stride);
            let vertex_bytes = n_verts * out_stride;
            if let Some((b0, stride)) = self.direct_single_buf() {
                let src = self.bufs[b0].as_slice();
                if self.unique.is_empty() {
                    let copy_len = src.len().min(vertex_bytes);
                    dst_bytes[..copy_len].copy_from_slice(&src[..copy_len]);
                    if copy_len < vertex_bytes {
                        dst_bytes[copy_len..vertex_bytes].fill(0);
                    }
                } else {
                    // Sparse indexed mesh on a single interleaved VBO: copy one
                    // whole compact vertex struct per unique vertex.
                    let src_ptr = src.as_ptr();
                    let src_len = src.len();
                    let mut out_ptr = dst_bytes.as_mut_ptr();
                    // SAFETY: `validate()` verified every attr of every `u` in
                    // `self.unique` is in-bounds of `src`; only the final vertex
                    // in `src` can lack trailing struct padding (< stride bytes).
                    unsafe {
                        for &u in &self.unique {
                            let off = usize::from(u) * stride;
                            if off + stride <= src_len {
                                std::ptr::copy_nonoverlapping(src_ptr.add(off), out_ptr, stride);
                            } else {
                                let avail = src_len.saturating_sub(off);
                                std::ptr::copy_nonoverlapping(src_ptr.add(off), out_ptr, avail);
                                std::ptr::write_bytes(out_ptr.add(avail), 0, stride - avail);
                            }
                            out_ptr = out_ptr.add(stride);
                        }
                    }
                }
            } else if !self.write_compact_runs(compact, &mut dst_bytes[..vertex_bytes]) {
                // Multi-VBO / non-interleaved / Const compact repack: zero float
                // conversion, raw byte copy into hardware-native compact stride.
                let mut ptrs = [std::ptr::null::<u8>(); MAX_ATTRIBUTES];
                let mut strides = [0usize; MAX_ATTRIBUTES];
                for s in 0..n_attrs {
                    let spec = self.attrs[s];
                    strides[s] = spec.stride;
                    if !matches!(spec.fmt, RawAttrFmt::Const(_)) {
                        ptrs[s] = self.bufs[usize::from(spec.buf_idx)]
                            .as_ptr()
                            .wrapping_add(spec.offset);
                    }
                }
                #[inline(always)]
                unsafe fn copy_attr_raw(fmt: RawAttrFmt, src: *const u8, dst: *mut u8) {
                    unsafe {
                        if let RawAttrFmt::Const(c) = fmt {
                            dst.cast::<[u32; 4]>().write_unaligned(c);
                            return;
                        }
                        let n = raw_fmt_hw(fmt).1;
                        match n {
                            1 => *dst = *src,
                            2 => dst
                                .cast::<u16>()
                                .write_unaligned(src.cast::<u16>().read_unaligned()),
                            3 => dst.cast::<[u8; 3]>().write(src.cast::<[u8; 3]>().read()),
                            4 => dst
                                .cast::<u32>()
                                .write_unaligned(src.cast::<u32>().read_unaligned()),
                            6 => {
                                dst.cast::<u32>()
                                    .write_unaligned(src.cast::<u32>().read_unaligned());
                                dst.add(4)
                                    .cast::<u16>()
                                    .write_unaligned(src.add(4).cast::<u16>().read_unaligned());
                            }
                            8 => dst
                                .cast::<u64>()
                                .write_unaligned(src.cast::<u64>().read_unaligned()),
                            12 => {
                                dst.cast::<u64>()
                                    .write_unaligned(src.cast::<u64>().read_unaligned());
                                dst.add(8)
                                    .cast::<u32>()
                                    .write_unaligned(src.add(8).cast::<u32>().read_unaligned());
                            }
                            16 => dst
                                .cast::<[u64; 2]>()
                                .write_unaligned(src.cast::<[u64; 2]>().read_unaligned()),
                            _ => std::ptr::copy_nonoverlapping(src, dst, n),
                        }
                    }
                }
                let mut out_ptr = dst_bytes.as_mut_ptr();
                // SAFETY: `validate()` checked every attr range and `compact` bounds.
                unsafe {
                    if self.unique.is_empty() {
                        for _ in 0..n_verts {
                            for s in 0..n_attrs {
                                copy_attr_raw(
                                    self.attrs[s].fmt,
                                    ptrs[s],
                                    out_ptr.add(usize::from(compact.offsets[s])),
                                );
                                ptrs[s] = ptrs[s].wrapping_add(strides[s]);
                            }
                            out_ptr = out_ptr.add(out_stride);
                        }
                    } else {
                        for &u in &self.unique {
                            let id = usize::from(u);
                            for s in 0..n_attrs {
                                copy_attr_raw(
                                    self.attrs[s].fmt,
                                    ptrs[s].wrapping_add(id * strides[s]),
                                    out_ptr.add(usize::from(compact.offsets[s])),
                                );
                            }
                            out_ptr = out_ptr.add(out_stride);
                        }
                    }
                }
            }
            return self.write_indices_tail(dst_bytes, vertex_bytes);
        }
        let one_bits = 1.0f32.to_bits().to_le();
        let mut ptrs = [std::ptr::null::<u8>(); MAX_ATTRIBUTES];
        let mut strides = [0usize; MAX_ATTRIBUTES];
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
        #[allow(clippy::too_many_arguments)]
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
        #[allow(clippy::too_many_arguments)]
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
                    other => {
                        let bytes = std::slice::from_raw_parts(q, raw_fmt_hw(other).1);
                        decode_raw_attr_bits(other, bytes)
                    }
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
        self.write_indices_tail(dst_bytes, vertex_bytes)
    }

    fn write_indices_tail(&self, dst_bytes: &mut [u8], vertex_bytes: usize) -> io::Result<()> {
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
                let src = self.raw_indices.as_slice();
                let mut i = 0usize;
                #[cfg(target_arch = "aarch64")]
                // SAFETY: chunks of 16 bytes (8 x u16) within `src` and `out_idx`.
                unsafe {
                    use std::arch::aarch64::*;
                    let vmin = vdupq_n_u16(min_id);
                    while i + 16 <= nbytes {
                        let v = vld1q_u16(src.as_ptr().add(i).cast::<u16>());
                        vst1q_u16(
                            out_idx.as_mut_ptr().add(i).cast::<u16>(),
                            vsubq_u16(v, vmin),
                        );
                        i += 16;
                    }
                }
                while i + 2 <= nbytes {
                    let v = u16::from_le_bytes([src[i], src[i + 1]]).wrapping_sub(min_id);
                    let le = v.to_le_bytes();
                    out_idx[i] = le[0];
                    out_idx[i + 1] = le[1];
                    i += 2;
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

const DIRECT_DUMMY_POINTS: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
const DIRECT_DUMMY_Z: [f32; 3] = [0.0; 3];
const DIRECT_DUMMY_W: [f32; 3] = [1.0; 3];
static DIRECT_DUMMY_EXTRA: [[[f32; 4]; 3]; 3] = [[[0.0; 4]; 3]; 3];

#[derive(Debug)]
struct FirstHead {
    points: [[f32; 2]; 3],
    z: [f32; 3],
    w: [f32; 3],
    extra: [[[f32; 4]; 3]; 3],
}

#[derive(Debug)]
struct DirectMesh {
    /// Deduplicated GPU BOs: `bos[0]` is primary (index BO if indexed, else
    /// first attribute BO); `bos[1..8]` hold up to 7 additional distinct BOs.
    bos: [Option<Buffer>; 8],
    buf_bo_idx: [u8; MAX_DIRECT_BUFFERS],
    buf_offs: [u64; MAX_DIRECT_BUFFERS],
    index_off: u64,
    layout: GeneralMeshLayout,
    first_head: Option<Box<FirstHead>>,
    /// The vertices in all of the buffers, counted from the first one here.
    reach: OnceLock<Range<i64>>,
    /// The buffers of inputs that no job writes to, one bit for each.
    settled: u32,
}

/// So many vertices of a mesh the CPU reads back to find out where it is drawn.
const FEW: usize = 16;
/// From so many attributes.
const FEW_ATTRIBUTES: usize = 4;

/// The values of an attribute for a few vertices.
type FewValues = [[f32; 4]; FEW];

/// Some of the vertices in the buffers of a mesh.
#[derive(Clone, Copy, Debug)]
pub struct MeshPart {
    pub primitive: Primitive,
    /// Vertices from the first one of the mesh to the first one of the part.
    pub by: i32,
    pub vertices: usize,
    pub indices: Option<PartIndices>,
}

/// Indices in the buffer where the mesh has its own.
#[derive(Clone, Copy, Debug)]
pub struct PartIndices {
    pub offset: u64,
    pub count: usize,
    /// The number that the first vertex has in them.
    pub first: u32,
}

/// Buffers and a layout that a mesh has for itself, or that it takes a part of.
pub(in crate::triangle::batch) struct InBuffers<'a> {
    pub of: &'a GeneralMesh,
    pub layout: &'a GeneralMeshLayout,
    /// The first vertex, counted from that of the layout.
    pub first: i32,
    pub index_address: u64,
    pub index_bias: i32,
    of_all: &'a DirectMesh,
}

impl InBuffers<'_> {
    /// All vertices that are in the buffers, counted like `first`. Other draws can read
    /// any of them. Only those of the mesh if it has instances.
    pub fn reach(&self) -> Range<i64> {
        match self.layout.instances {
            1 => (self.of_all.reach)
                .get_or_init(|| self.of_all.find_reach())
                .clone(),
            _ => 0..self.layout.vertices as i64,
        }
    }
}

/// Other vertices in the buffers of a mesh that the GPU reads in place.
#[derive(Debug)]
struct ShiftedMesh {
    /// A direct mesh without instances.
    of: Arc<GeneralMesh>,
    /// Vertices from the first one there to the first one here.
    by: i32,
    index_bias: i32,
    index_off: u64,
}

#[derive(Debug)]
struct StagedMesh {
    inline_staged: bool,
    compact: Option<CompactAttrs>,
    staged: Vec<u8>,
    raw: Option<Box<RawMesh>>,
    materialized: OnceLock<Vec<u8>>,
    xyuv_bounds: OnceLock<Option<[[f32; 2]; 2]>>,
    first_points: [[f32; 2]; 3],
    first_z: [f32; 3],
    first_w: [f32; 3],
    first_extra: [[[f32; 4]; 3]; 3],
    gpu_fast: OnceLock<(u64, Buffer, u64)>,
    gpu: Mutex<Option<(u64, Buffer, u64)>>,
}

#[derive(Debug)]
#[allow(clippy::large_enum_variant)]
enum MeshStorage {
    /// Client memory fetched in place across `1..=8` GPU BOs. No CPU copy.
    Direct(Box<DirectMesh>),
    /// Many draws can share one of those.
    Shifted(ShiftedMesh),
    Staged(Box<StagedMesh>),
}

impl DirectMesh {
    fn find_reach(&self) -> Range<i64> {
        let Some(inputs) = &self.layout.direct else {
            return 0..0;
        };
        let mut reach = i64::MIN..i64::MAX;
        for (i, &(_, stride, bytes)) in inputs.buffers.iter().enumerate() {
            if i >= usize::from(inputs.count) || stride == 0 {
                continue;
            }
            let Some(buffer) = &self.bos[usize::from(self.buf_bo_idx[i])] else {
                return 0..0;
            };
            // The bytes that a vertex reads from its first one on, and those
            // that are in the buffer from the first vertex on.
            let last = (self.layout.vertices as u64 - 1) * u64::from(stride);
            let one = u64::from(bytes) - last;
            let rest = buffer.size() - self.buf_offs[i];
            let before = (self.buf_offs[i] / u64::from(stride)) as i64;
            let behind = ((rest - one) / u64::from(stride)) as i64 + 1;
            reach = reach.start.max(-before)..reach.end.min(behind);
        }
        reach
    }

    /// What `part` is a list of. None if the buffers do not have all of it.
    fn list_of(&self, part: &MeshPart) -> Option<PartList> {
        let (list, kind) = match part.indices {
            Some(indices) => (indices.count, self.layout.index_type),
            None => (part.vertices, IndexType::None),
        };
        let corners = part.primitive.vertices();
        let primitives = part.primitive.count(list);
        let from = i64::from(part.by);
        let to = from + part.vertices as i64;
        let reach = self.reach.get_or_init(|| self.find_reach());
        if from < reach.start
            || to > reach.end
            || !(corners..=kind.most_vertices()).contains(&part.vertices)
            || primitives * corners != list
            || primitives > MAX_MESH_PASS_TRIANGLES
        {
            return None;
        }
        let Some(indices) = part.indices else {
            return Some(PartList {
                primitives,
                index_bias: 0,
                index_off: 0,
            });
        };
        let width = kind.byte_width() as u64;
        let bytes = (indices.count as u64).checked_mul(width)?;
        let end = indices.offset.checked_add(bytes)?;
        if bytes == 0 || indices.offset & (width - 1) != 0 || end > self.bos[0].as_ref()?.size() {
            return None;
        }
        Some(PartList {
            primitives,
            index_bias: i32::try_from(indices.first).ok()?.checked_neg()?,
            index_off: indices.offset,
        })
    }
}

/// The primitives of a part, and where it has its indices.
struct PartList {
    primitives: usize,
    index_bias: i32,
    index_off: u64,
}

impl GeneralMesh {
    /// Whether the GPU is going to read vertices or indices from this memory.
    pub fn reads_from(&self, buffer: &Buffer) -> bool {
        let direct = match &self.storage {
            MeshStorage::Direct(direct) => direct,
            MeshStorage::Shifted(shifted) => return shifted.of.reads_from(buffer),
            MeshStorage::Staged(_) => return false,
        };
        let mut buffers = direct.bos.iter().flatten();
        buffers.any(|b| b.handle() == buffer.handle() && b.file_id() == buffer.file_id())
    }
}

/// Immutable interleaved general vertex buffer + optional `u16` index list,
/// lazily backed by a persistent GPU buffer per render device.
#[derive(Debug)]
pub struct GeneralMesh {
    primitive: Primitive,
    vertices: usize,
    instances: usize,
    attrs: u8,
    inst_mask: u32,
    indices_len: usize,
    primitives: usize,
    input_bytes: usize,
    storage: MeshStorage,
}

/// The first inputs of the first triangle.
pub type Corners = [[[f32; 4]; 3]; 4];

/// The first triangle as the encoder may show it until the mesh takes its
/// place. The data of a program can hold anything, such as whole numbers with
/// the bits of a NaN.
fn template(first: &Corners) -> Corners {
    first.map(|rows| rows.map(|row| row.map(|v| if v.is_finite() { v } else { 0.0 })))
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
        if let MeshStorage::Staged(st) = &mut self.storage
            && st.inline_staged
        {
            if !st.staged.is_empty() {
                return_staged_buf(std::mem::take(&mut st.staged));
            }
            if let Some(raw) = st.raw.take() {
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

    /// Vectors that the CPU has collected, and 16-bit indices.
    fn shape(
        primitive: Primitive,
        vertices: usize,
        indices_len: usize,
        instances: usize,
        attrs: u8,
        inst_mask: u32,
    ) -> io::Result<GeneralMeshLayout> {
        let index_type = if indices_len > 0 {
            IndexType::U16
        } else {
            IndexType::None
        };
        GeneralMeshLayout::new_instanced_typed(
            primitive,
            vertices,
            indices_len,
            index_type,
            instances,
            attrs,
            inst_mask,
            0,
        )
        .map_err(io::Error::other)
    }

    /// Validate instanced dimensions and return
    /// `(vert_stride, inst_stride, instance_offset, index_offset, input_bytes)`.
    pub fn staged_layout_instanced(
        primitive: Primitive,
        vertices: usize,
        indices_len: usize,
        instances: usize,
        attrs: u8,
        inst_mask: u32,
    ) -> io::Result<(usize, usize, usize, usize, usize)> {
        let layout = Self::shape(
            primitive,
            vertices,
            indices_len,
            instances,
            attrs,
            inst_mask,
        )?;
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
        first: Corners,
        inline_staged: bool,
    ) -> io::Result<Self> {
        Self::new_instanced(
            Primitive::Triangles,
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
        primitive: Primitive,
        vertices: usize,
        instances: usize,
        attrs: u8,
        inst_mask: u32,
        indices_len: usize,
        staged: Vec<u8>,
        first: Corners,
        inline_staged: bool,
    ) -> io::Result<Self> {
        let layout = Self::shape(
            primitive,
            vertices,
            indices_len,
            instances,
            attrs,
            inst_mask,
        )?;
        if staged.len() != layout.input_bytes() {
            return Err(invalid("general mesh staged byte count mismatch"));
        }
        let first = template(&first);
        let first_points = std::array::from_fn(|v| [first[0][v][0], first[0][v][1]]);
        let first_z = std::array::from_fn(|v| first[0][v][2]);
        let first_w = std::array::from_fn(|v| first[0][v][3]);
        let first_extra = [first[1], first[2], first[3]];
        let input_bytes = staged.len();
        Ok(Self {
            primitive,
            vertices,
            instances,
            attrs,
            inst_mask,
            indices_len,
            primitives: layout.primitives(),
            input_bytes,
            storage: MeshStorage::Staged(Box::new(StagedMesh {
                inline_staged,
                compact: None,
                staged,
                raw: None,
                materialized: OnceLock::new(),
                xyuv_bounds: OnceLock::new(),
                first_points,
                first_z,
                first_w,
                first_extra,
                gpu_fast: OnceLock::new(),
                gpu: Mutex::new(None),
            })),
        })
    }

    /// Reference client vertex buffers and optional `u16` indices in `bo`
    /// without a CPU copy. Indices select vertices `0..vertices` from each
    /// buffer's vertex 0.
    #[allow(clippy::too_many_arguments)]
    pub fn new_direct(
        device: &Device,
        bo: &Buffer,
        buffers: &[DirectBuf],
        attrs: &[RawAttrSpec],
        vertices: usize,
        index_offset: u64,
        indices_len: usize,
        first: Corners,
    ) -> io::Result<Self> {
        let mut pairs: [(&Buffer, DirectBuf); 3] = [(
            bo,
            DirectBuf {
                offset: 0,
                stride: 0,
                bytes: 0,
            },
        ); 3];
        if !(1..=3).contains(&buffers.len()) {
            return Err(invalid("invalid direct general mesh"));
        }
        for (dst, &b) in pairs.iter_mut().zip(buffers) {
            *dst = (bo, b);
        }
        let index = (indices_len > 0).then_some((bo, index_offset, indices_len));
        Self::new_direct_multi(
            device,
            index,
            &pairs[..buffers.len()],
            attrs,
            vertices,
            first,
        )
    }

    /// Reference client vertex buffers (across `1..=3` distinct GPU BOs) and
    /// optional `u16` indices (in its own or shared GPU BO) without a CPU copy.
    /// Each referenced BO becomes client-ordered.
    #[allow(clippy::too_many_arguments)]
    pub fn new_direct_multi(
        device: &Device,
        index: Option<(&Buffer, u64, usize)>,
        buffers: &[(&Buffer, DirectBuf)],
        attrs: &[RawAttrSpec],
        vertices: usize,
        first: Corners,
    ) -> io::Result<Self> {
        let owned_idx = index.map(|(bo, off, len)| (bo.clone(), off, len));
        let mut owned_bufs: [Option<(Buffer, DirectBuf)>; 3] = [None, None, None];
        if !(1..=3).contains(&buffers.len()) {
            return Err(invalid("invalid direct general mesh"));
        }
        for (dst, &(bo, b)) in owned_bufs.iter_mut().zip(buffers) {
            *dst = Some((bo.clone(), b));
        }
        Self::new_direct_owned(
            device,
            owned_idx,
            owned_bufs,
            buffers.len(),
            attrs,
            vertices,
            first,
        )
    }

    /// Zero-clone deduplicated variant taking pre-deduplicated `Buffer` handles
    /// so shared upload slabs never incur redundant `Arc` clone/drop traffic.
    #[allow(clippy::too_many_arguments)]
    pub fn new_direct_dedup(
        device: &Device,
        bos: [Option<Buffer>; 4],
        n_bos: usize,
        index: Option<(u8, u64, usize)>,
        buf_slots: [(u8, DirectBuf); 3],
        buf_count: usize,
        attrs: &[RawAttrSpec],
        vertices: usize,
        first: Option<&Corners>,
    ) -> io::Result<Self> {
        let mut wide_bos: [Option<Buffer>; 8] = Default::default();
        for (dst, src) in wide_bos[..4].iter_mut().zip(bos) {
            *dst = src;
        }
        let mut wide_slots = [(
            0u8,
            DirectBuf {
                offset: 0,
                stride: 0,
                bytes: 0,
            },
        ); MAX_DIRECT_BUFFERS];
        wide_slots[..3].copy_from_slice(&buf_slots);
        let index_ext = index.map(|(bi, off, len)| (bi, off, len, IndexType::U16));
        Self::new_direct_dedup_ext(
            device,
            Primitive::Triangles,
            wide_bos,
            n_bos,
            index_ext,
            wide_slots,
            [0; MAX_DIRECT_BUFFERS],
            buf_count,
            attrs,
            vertices,
            1,
            first,
        )
    }

    /// Extended zero-copy direct mesh constructor supporting up to 6 attribute
    /// buffer streams, up to 8 deduplicated GPU BOs, `U8`/`U16`/`U32` indices,
    /// and multi-instance draws with per-buffer divisors.
    #[allow(clippy::too_many_arguments)]
    pub fn new_direct_dedup_ext(
        device: &Device,
        primitive: Primitive,
        bos: [Option<Buffer>; 8],
        n_bos: usize,
        index: Option<(u8, u64, usize, IndexType)>,
        buf_slots: [(u8, DirectBuf); MAX_DIRECT_BUFFERS],
        divisors: [u32; MAX_DIRECT_BUFFERS],
        buf_count: usize,
        attrs: &[RawAttrSpec],
        vertices: usize,
        instances: usize,
        first: Option<&Corners>,
    ) -> io::Result<Self> {
        let n_attrs = attrs.len();
        if !(1..=MAX_DIRECT_BUFFERS).contains(&buf_count)
            || !(1..=MAX_ATTRIBUTES).contains(&n_attrs)
            || !(1..=8).contains(&n_bos)
            || instances == 0
        {
            return Err(invalid("invalid direct general mesh"));
        }
        let dev_id = device.id();
        for slot in &bos[..n_bos] {
            let Some(bo) = slot.as_ref() else {
                return Err(invalid("missing direct buffer"));
            };
            if bo.file_id() != dev_id || !bo.set_client_ordered() {
                return Err(invalid("invalid direct buffer"));
            }
        }
        let (index_va, indices_len, index_off, index_type) = match index {
            Some((bo_idx, off, len, ity)) => {
                let Some(ibo) = bos.get(usize::from(bo_idx)).and_then(Option::as_ref) else {
                    return Err(invalid("invalid direct index buffer"));
                };
                let iw = ity.byte_width() as u64;
                if len == 0
                    || iw == 0
                    || off
                        .checked_add((len as u64).saturating_mul(iw))
                        .is_none_or(|end| end > ibo.size())
                {
                    return Err(invalid("invalid direct index buffer"));
                }
                (ibo.gpu_va() + off, len, off, ity)
            }
            None => (0, 0, 0, IndexType::None),
        };
        let mut table = DirectInputs {
            buffers: [(0, 0, 0); MAX_DIRECT_BUFFERS],
            divisors,
            count: buf_count as u8,
            buffer_of: [0; MAX_ATTRIBUTES],
            index_offset: index_va,
            index_bias: 0,
            absolute_va: true,
        };
        let mut buf_bo_idx = [0u8; MAX_DIRECT_BUFFERS];
        let mut buf_offs = [0u64; MAX_DIRECT_BUFFERS];
        let mut max_stride = 0u32;
        for (i, &(bo_idx, b)) in buf_slots.iter().enumerate().take(buf_count) {
            let Some(bo) = bos.get(usize::from(bo_idx)).and_then(Option::as_ref) else {
                return Err(invalid("missing direct vertex buffer"));
            };
            if b.offset
                .checked_add(u64::from(b.bytes))
                .is_none_or(|end| end > bo.size())
            {
                return Err(invalid("direct vertex buffer out of bounds"));
            }
            max_stride = max_stride.max(b.stride);
            table.buffers[i] = (bo.gpu_va() + b.offset, b.stride, b.bytes);
            buf_offs[i] = b.offset;
            buf_bo_idx[i] = bo_idx;
        }
        let mut compact = CompactAttrs {
            stride: u16::try_from(max_stride).map_err(|_| invalid("direct stride"))?,
            formats: [AttrFormat::Rgba32F; MAX_ATTRIBUTES],
            offsets: [0; MAX_ATTRIBUTES],
        };
        let mut inst_mask = 0;
        for (s, spec) in attrs.iter().enumerate() {
            if matches!(spec.fmt, RawAttrFmt::Const(_)) || usize::from(spec.buf_idx) >= buf_count {
                return Err(invalid("invalid direct attribute"));
            }
            compact.formats[s] = raw_fmt_hw(spec.fmt).0;
            compact.offsets[s] =
                u16::try_from(spec.offset).map_err(|_| invalid("direct attribute offset"))?;
            // Buffers without a stride can have more bytes than a vertex.
            let end = compact.offsets[s].saturating_add(compact.formats[s].bytes() as u16);
            compact.stride = compact.stride.max(end);
            table.buffer_of[s] = spec.buf_idx;
            if divisors[usize::from(spec.buf_idx)] != 0 {
                inst_mask |= 1 << s;
            }
        }
        let layout = GeneralMeshLayout::new_instanced_typed(
            primitive,
            vertices,
            indices_len,
            index_type,
            instances,
            n_attrs as u8,
            inst_mask,
            0,
        )
        .and_then(|l| l.with_compact(compact))
        .and_then(|l| l.with_direct(table))
        .map_err(io::Error::other)?;
        let first_head = match first {
            Some(f) => {
                let f = template(f);
                Some(Box::new(FirstHead {
                    points: std::array::from_fn(|v| [f[0][v][0], f[0][v][1]]),
                    z: std::array::from_fn(|v| f[0][v][2]),
                    w: std::array::from_fn(|v| f[0][v][3]),
                    extra: [f[1], f[2], f[3]],
                }))
            }
            None => None,
        };
        Ok(Self {
            primitive,
            vertices,
            instances,
            attrs: n_attrs as u8,
            inst_mask,
            indices_len,
            primitives: layout.primitives(),
            input_bytes: 0,
            storage: MeshStorage::Direct(Box::new(DirectMesh {
                bos,
                buf_bo_idx,
                buf_offs,
                index_off,
                layout,
                first_head,
                reach: OnceLock::new(),
                settled: 0,
            })),
        })
    }

    /// Whether indices name so few of the vertices in their range that a mesh
    /// with copies of these is the better one. The GPU reserves room for the
    /// results of the whole range, and does so for each instance. A mesh of
    /// copies has 16-bit indices.
    pub fn is_sparse(range: usize, indices: usize, instances: usize) -> bool {
        const FEW: usize = 4096;
        indices < usize::from(u16::MAX)
            && range.saturating_mul(instances) > FEW + 8 * indices.saturating_mul(instances)
    }

    /// Indices that start at `first`, which is the first vertex of the buffers.
    pub fn starting_at(mut self, first: u32) -> io::Result<Self> {
        if first != 0 {
            let bias = i32::try_from(first).map_err(|_| invalid("vertex numbers are too large"))?;
            match &mut self.storage {
                MeshStorage::Direct(dm) if self.indices_len > 0 => {
                    let direct = dm.layout.direct.as_mut();
                    direct.ok_or_else(|| invalid("no buffers"))?.index_bias = -bias;
                }
                _ => return Err(invalid("vertices without indices in a buffer")),
            }
        }
        Ok(self)
    }

    /// For a mesh with buffers of inputs that no job writes to, one bit for each of them.
    pub fn with_settled(mut self, buffers: u32) -> Self {
        if let MeshStorage::Direct(dm) = &mut self.storage {
            dm.settled = buffers;
        }
        self
    }

    /// Whether the CPU can follow the vertices: there are only a few in the buffers.
    pub fn is_small(&self) -> bool {
        self.vertices <= FEW && self.instances == 1 && self.is_direct()
    }

    /// The corners `[x, y, x, y]` of the rectangle around all vertices of a small mesh, in
    /// normalized coordinates and with rounding errors. The CPU reads the vertices back from
    /// the buffers that are settled, or if `quiet` says so.
    pub fn bounds(
        &self,
        program: &Program,
        uniforms: &[f32],
        quiet: impl Fn(&Buffer) -> bool,
    ) -> Option<[f32; 4]> {
        let positions = program.positions().filter(|_| self.is_small())?;
        let mut known = [(0, [[0.; 4]; FEW]); FEW_ATTRIBUTES];
        let mut count = 0;
        for slot in positions.attributes() {
            if known[..count].iter().all(|(of, _)| *of != slot) {
                let whole = program.integer_inputs().contains(slot.into());
                *known.get_mut(count)? = (slot, self.few_values(slot.into(), whole, &quiet)?);
                count += 1;
            }
        }
        positions.bounds(uniforms, self.vertices, |slot, vertex| {
            let of = known[..count].iter().find(|(of, _)| *of == slot);
            of.expect("every attribute is there").1[vertex]
        })
    }

    /// One attribute of all vertices in the range of the indices, as the shader gets it:
    /// `whole` numbers have their bits.
    fn few_values(
        &self,
        slot: usize,
        whole: bool,
        quiet: impl Fn(&Buffer) -> bool,
    ) -> Option<FewValues> {
        let first = match &self.storage {
            MeshStorage::Shifted(shifted) => i64::from(shifted.by),
            _ => 0,
        };
        let dm = self.direct().filter(|_| slot < usize::from(self.attrs))?;
        let (compact, inputs) = (dm.layout.compact?, dm.layout.direct?);
        let source = usize::from(inputs.buffer_of[slot]);
        let buffer = dm.bos[usize::from(dm.buf_bo_idx[source])].as_ref()?;
        if inputs.divisors[source] != 0 || !(dm.settled >> source & 1 != 0 || quiet(buffer)) {
            return None;
        }
        let format = compact.formats[slot];
        let words = format.words().is_some();
        if words && !whole && !Self::holds_floats(format) {
            return None;
        }
        let start = dm.buf_offs[source] + u64::from(compact.offsets[slot]);
        let stride = u64::from(inputs.buffers[source].1);
        let mut values = [[0.; 4]; FEW];
        for (number, value) in (first..).zip(&mut values[..self.vertices]) {
            let at = start + u64::try_from(number).ok()? * stride;
            let mut bytes = [0; 16];
            let bytes = &mut bytes[..format.bytes()];
            buffer.read(at, bytes).ok()?;
            *value = decode_hw_attr_f32(format, bytes);
            if whole {
                let lanes = if words { format.bytes() / 4 } else { 0 };
                for number in &mut value[lanes..] {
                    *number = f32::from_bits(*number as i32 as u32);
                }
            }
        }
        Some(values)
    }

    fn holds_floats(format: AttrFormat) -> bool {
        use AttrFormat::{R32F, Rg32F, Rgb32F, Rgba32F};
        matches!(format, R32F | Rg32F | Rgb32F | Rgba32F)
    }

    /// A part of `of`, which has to be a direct mesh without instances. None if
    /// the buffers do not have all of it.
    pub fn shifted(of: &Arc<Self>, part: MeshPart) -> Option<Self> {
        let MeshStorage::Direct(dm) = &of.storage else {
            return None;
        };
        if of.instances != 1 || dm.first_head.is_some() {
            return None;
        }
        let list = dm.list_of(&part)?;
        Some(Self {
            primitive: part.primitive,
            vertices: part.vertices,
            instances: 1,
            attrs: of.attrs,
            inst_mask: 0,
            indices_len: part.indices.map_or(0, |i| i.count),
            primitives: list.primitives,
            input_bytes: 0,
            storage: MeshStorage::Shifted(ShiftedMesh {
                of: of.clone(),
                by: part.by,
                index_bias: list.index_bias,
                index_off: list.index_off,
            }),
        })
    }

    /// Where the vertices of `of` are that this is a part of, and its indices.
    pub fn place_in(&self, of: &Arc<Self>) -> Option<(Range<i64>, Range<u64>)> {
        let MeshStorage::Shifted(shifted) = &self.storage else {
            return None;
        };
        let bytes = (self.indices_len * self.index_type().byte_width()) as u64;
        let (by, at) = (i64::from(shifted.by), shifted.index_off);
        Arc::ptr_eq(&shifted.of, of).then(|| (by..by + self.vertices as i64, at..at + bytes))
    }

    /// The part goes on with `vertices` more, which lie behind its own. `indices` are
    /// then those of all primitives. False if the buffers do not have all of it.
    pub fn go_on(&mut self, vertices: usize, indices: Option<PartIndices>) -> bool {
        let MeshStorage::Shifted(shifted) = &mut self.storage else {
            return false;
        };
        let part = MeshPart {
            primitive: self.primitive,
            by: shifted.by,
            vertices: self.vertices + vertices,
            indices,
        };
        let Some(list) = shifted.of.direct().and_then(|dm| dm.list_of(&part)) else {
            return false;
        };
        shifted.index_bias = list.index_bias;
        shifted.index_off = list.index_off;
        self.vertices = part.vertices;
        self.indices_len = indices.map_or(0, |i| i.count);
        self.primitives = list.primitives;
        true
    }

    /// Where the buffers and the layout are, if the GPU reads the vertices in
    /// place. Many parts have both in common.
    #[inline]
    pub(in crate::triangle::batch) fn in_buffers(&self) -> Option<InBuffers<'_>> {
        let (of, dm, first) = match &self.storage {
            MeshStorage::Direct(dm) => (self, &**dm, 0),
            MeshStorage::Shifted(shifted) => (&*shifted.of, shifted.of.direct()?, shifted.by),
            MeshStorage::Staged(_) => return None,
        };
        let inputs = dm.layout.direct.as_ref().filter(|d| d.absolute_va)?;
        let (index_address, index_bias) = match &self.storage {
            MeshStorage::Shifted(shifted) => (
                inputs.index_offset - dm.index_off + shifted.index_off,
                shifted.index_bias,
            ),
            _ => (inputs.index_offset, inputs.index_bias),
        };
        Some(InBuffers {
            of,
            layout: &dm.layout,
            first,
            index_address,
            index_bias,
            of_all: dm,
        })
    }

    /// The buffers that the GPU reads in place.
    #[inline]
    fn direct(&self) -> Option<&DirectMesh> {
        match &self.storage {
            MeshStorage::Direct(dm) => Some(dm),
            MeshStorage::Shifted(shifted) => shifted.of.direct(),
            MeshStorage::Staged(_) => None,
        }
    }

    /// Zero-clone variant of [`Self::new_direct_multi`] taking owned `Buffer`
    /// handles directly to avoid redundant `Arc` refcount traffic on the draw
    /// hot path.
    #[allow(clippy::too_many_arguments)]
    pub fn new_direct_owned(
        device: &Device,
        index: Option<(Buffer, u64, usize)>,
        mut buffers: [Option<(Buffer, DirectBuf)>; 3],
        buf_count: usize,
        attrs: &[RawAttrSpec],
        vertices: usize,
        first: Corners,
    ) -> io::Result<Self> {
        let n_attrs = attrs.len();
        if !(1..=3).contains(&buf_count) || !(1..=MAX_ATTRIBUTES).contains(&n_attrs) {
            return Err(invalid("invalid direct general mesh"));
        }
        let dev_id = device.id();
        let mut bos: [Option<Buffer>; 8] = Default::default();
        let mut n_bos = 0usize;
        let index_ext = match index {
            Some((ibo, off, len)) => {
                if len == 0
                    || ibo.file_id() != dev_id
                    || off
                        .checked_add(len as u64 * 2)
                        .is_none_or(|end| end > ibo.size())
                    || !ibo.set_client_ordered()
                {
                    return Err(invalid("invalid direct index buffer"));
                }
                bos[0] = Some(ibo);
                n_bos = 1;
                Some((0u8, off, len, IndexType::U16))
            }
            None => None,
        };
        let mut slots = [(
            0u8,
            DirectBuf {
                offset: 0,
                stride: 0,
                bytes: 0,
            },
        ); MAX_DIRECT_BUFFERS];
        for i in 0..buf_count {
            let Some((bo, b)) = buffers[i].take() else {
                return Err(invalid("missing direct vertex buffer"));
            };
            if bo.file_id() != dev_id
                || b.offset
                    .checked_add(u64::from(b.bytes))
                    .is_none_or(|end| end > bo.size())
                || !bo.set_client_ordered()
            {
                return Err(invalid("direct vertex buffer out of bounds"));
            }
            let h = bo.handle();
            let slot = if let Some(pos) = bos[..n_bos]
                .iter()
                .position(|e| e.as_ref().is_some_and(|prev| prev.handle() == h))
            {
                pos
            } else {
                let pos = n_bos;
                bos[pos] = Some(bo);
                n_bos += 1;
                pos
            };
            slots[i] = (slot as u8, b);
        }
        Self::new_direct_dedup_ext(
            device,
            Primitive::Triangles,
            bos,
            n_bos,
            index_ext,
            slots,
            [0; MAX_DIRECT_BUFFERS],
            buf_count,
            attrs,
            vertices,
            1,
            Some(&first),
        )
    }

    pub fn is_direct(&self) -> bool {
        !matches!(self.storage, MeshStorage::Staged(_))
    }

    /// The number that the first vertex has in the indices.
    pub fn first_index(&self) -> u32 {
        let bias = match &self.storage {
            MeshStorage::Direct(dm) => dm.layout.index_bias(),
            MeshStorage::Shifted(shifted) => shifted.index_bias,
            MeshStorage::Staged(_) => 0,
        };
        bias.unsigned_abs()
    }

    pub(in crate::triangle::batch) fn extra_gpu_bos(&self) -> &[Option<Buffer>] {
        self.direct().map_or(&[], |dm| &dm.bos[1..])
    }

    pub fn new_raw(raw: RawMesh, first: Corners) -> io::Result<Self> {
        Self::new_raw_with_mode(raw, first, true)
    }

    pub fn new_raw_with_mode(
        raw: RawMesh,
        first: Corners,
        inline_staged: bool,
    ) -> io::Result<Self> {
        let mut layout =
            GeneralMeshLayout::new_instanced(raw.n_verts, raw.indices_len, 1, raw.n_attrs, 0, 0)
                .map_err(io::Error::other)?;
        if let Some(compact) = raw.compact {
            layout = layout.with_compact(compact).map_err(io::Error::other)?;
        }
        if raw.input_bytes != layout.input_bytes() || raw.index_offset != layout.index_offset() {
            return Err(invalid("raw general mesh byte layout mismatch"));
        }
        raw.validate()?;
        let first = template(&first);
        let first_points = std::array::from_fn(|v| [first[0][v][0], first[0][v][1]]);
        let first_z = std::array::from_fn(|v| first[0][v][2]);
        let first_w = std::array::from_fn(|v| first[0][v][3]);
        let first_extra = [first[1], first[2], first[3]];
        let (staged, stored_raw) = if inline_staged {
            (Vec::new(), Some(Box::new(raw)))
        } else {
            let mut v = Vec::new();
            v.try_reserve_exact(layout.input_bytes())
                .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
            v.resize(layout.input_bytes(), 0);
            raw.write_into(&mut v)?;
            // Return owned temp buffers from `raw` before dropping.
            for buf in raw.bufs {
                if let RawBuf::Owned(b) = buf {
                    return_staged_buf(b);
                }
            }
            if let RawBuf::Owned(b) = raw.raw_indices {
                return_staged_buf(b);
            }
            (v, None)
        };
        Ok(Self {
            primitive: layout.primitive,
            vertices: layout.vertices,
            instances: 1,
            attrs: layout.attrs,
            inst_mask: 0,
            indices_len: layout.indices,
            primitives: layout.primitives(),
            input_bytes: layout.input_bytes(),
            storage: MeshStorage::Staged(Box::new(StagedMesh {
                inline_staged,
                compact: layout.compact,
                staged,
                raw: stored_raw,
                materialized: OnceLock::new(),
                xyuv_bounds: OnceLock::new(),
                first_points,
                first_z,
                first_w,
                first_extra,
                gpu_fast: OnceLock::new(),
                gpu: Mutex::new(None),
            })),
        })
    }

    pub fn instances(&self) -> usize {
        self.instances
    }

    pub fn inst_mask(&self) -> u32 {
        self.inst_mask
    }

    pub fn is_inline(&self) -> bool {
        matches!(&self.storage, MeshStorage::Staged(st) if st.inline_staged)
    }

    #[inline]
    pub(in crate::triangle::batch) fn first_head(&self) -> MeshHead<'_> {
        const NONE: MeshHead<'static> = (DIRECT_DUMMY_POINTS, DIRECT_DUMMY_Z, &DIRECT_DUMMY_EXTRA);
        match &self.storage {
            MeshStorage::Direct(dm) => match &dm.first_head {
                Some(h) => (h.points, h.z, &h.extra),
                None => NONE,
            },
            MeshStorage::Shifted(_) => NONE,
            MeshStorage::Staged(st) => (st.first_points, st.first_z, &st.first_extra),
        }
    }

    #[inline]
    fn first_w(&self) -> [f32; 3] {
        match &self.storage {
            MeshStorage::Direct(dm) => dm.first_head.as_ref().map_or(DIRECT_DUMMY_W, |h| h.w),
            MeshStorage::Shifted(_) => DIRECT_DUMMY_W,
            MeshStorage::Staged(st) => st.first_w,
        }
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

    /// What its vertices or indices are a list of.
    #[inline]
    pub fn primitive(&self) -> Primitive {
        self.primitive
    }

    /// Those of all instances.
    #[inline]
    pub fn primitives(&self) -> usize {
        self.primitives
    }

    pub fn bytes(&self) -> usize {
        self.input_bytes
    }

    pub fn write_payload_into(&self, dst: &mut [u8]) -> io::Result<()> {
        let MeshStorage::Staged(st) = &self.storage else {
            return Ok(());
        };
        if let Some(raw) = &st.raw {
            return raw.write_into(dst);
        }
        if dst.len() < st.staged.len() {
            return Err(invalid("general mesh destination too small"));
        }
        dst[..st.staged.len()].copy_from_slice(&st.staged);
        Ok(())
    }

    pub fn staged(&self) -> &[u8] {
        let MeshStorage::Staged(st) = &self.storage else {
            return &[];
        };
        if let Some(raw) = &st.raw {
            return st.materialized.get_or_init(|| {
                let mut v = vec![0u8; raw.input_bytes];
                let _ = raw.write_into(&mut v);
                v
            });
        }
        &st.staged
    }

    #[inline]
    pub fn layout(&self, streams: u8) -> io::Result<GeneralMeshLayout> {
        match &self.storage {
            MeshStorage::Direct(dm) => {
                if usize::from(streams) > MAX_STREAMS {
                    return Err(invalid("invalid direct mesh stream count"));
                }
                let mut layout = dm.layout;
                layout.streams = streams;
                Ok(layout)
            }
            MeshStorage::Shifted(shifted) => {
                let whole = shifted.of.layout(streams)?;
                let part = whole.part(shifted.by, self.vertices);
                let mut layout = part.ok_or_else(|| invalid("a part of no mesh"))?;
                layout.primitive = self.primitive;
                layout.indices = self.indices_len;
                layout.index_type = self.index_type();
                if let (Some(inputs), Some(dm)) = (&mut layout.direct, shifted.of.direct()) {
                    inputs.index_offset = if self.indices_len > 0 {
                        inputs.index_offset - dm.index_off + shifted.index_off
                    } else {
                        0
                    };
                    inputs.index_bias = shifted.index_bias;
                }
                Ok(layout)
            }
            MeshStorage::Staged(st) => {
                if usize::from(streams) > MAX_STREAMS {
                    return Err(invalid("invalid mesh stream count"));
                }
                let mut layout = Self::shape(
                    self.primitive,
                    self.vertices,
                    self.indices_len,
                    self.instances,
                    self.attrs,
                    self.inst_mask,
                )?;
                layout.streams = streams;
                match st.compact {
                    Some(c) => layout.with_compact(c).map_err(io::Error::other),
                    None => Ok(layout),
                }
            }
        }
    }

    /// All captured FP32 records for one attribute, including any unreferenced
    /// vertices in a dense index range. Read the immutable snapshot directly
    /// so a bounds query never expands a raw mesh or copies its index data.
    pub fn float_vertices(
        &self,
        slot: usize,
    ) -> Option<impl ExactSizeIterator<Item = [f32; 4]> + '_> {
        let MeshStorage::Staged(st) = &self.storage else {
            return None;
        };
        if slot >= usize::from(self.attrs) || self.instances != 1 || self.inst_mask != 0 {
            return None;
        }
        let (bytes, stride, offset, format, unique) = if let Some(raw) = &st.raw {
            let attr = raw.attrs[slot];
            if matches!(attr.fmt, RawAttrFmt::Const(_)) {
                return None;
            }
            (
                raw.bufs[usize::from(attr.buf_idx)].as_slice(),
                attr.stride,
                attr.offset,
                raw_fmt_hw(attr.fmt).0,
                raw.unique.as_slice(),
            )
        } else {
            let (stride, offset, fmt) = match st.compact {
                Some(c) => (
                    usize::from(c.stride),
                    usize::from(c.offsets[slot]),
                    c.formats[slot],
                ),
                None => (usize::from(self.attrs) * 16, slot * 16, AttrFormat::Rgba32F),
            };
            (st.staged.as_slice(), stride, offset, fmt, &[][..])
        };
        let lanes = match format {
            AttrFormat::R32F => 1,
            AttrFormat::Rg32F => 2,
            AttrFormat::Rgb32F => 3,
            AttrFormat::Rgba32F => 4,
            _ => return None,
        };
        // RawMesh::validate checked the largest remapped id against the
        // attribute slice. Dense raw buffers already start at min_id.
        Some((0..self.vertices).map(move |i| {
            let id = if unique.is_empty() {
                i
            } else {
                usize::from(unique[i])
            };
            let start = id * stride + offset;
            let mut value = [0., 0., 0., 1.];
            let (src, _) = bytes[start..start + 4 * lanes].as_chunks::<4>();
            for (dst, &bits) in value[..lanes].iter_mut().zip(src) {
                *dst = f32::from_le_bytes(bits);
            }
            value
        }))
    }

    /// Legacy two-vec2 programs read one physical XYUV attribute. Require direct
    /// clip XY so position cannot depend on the UV lanes or on draw uniforms.
    pub fn supports_xyuv(p: &Program) -> bool {
        p.direct_clip_xy()
            && Inputs::for_program(p) == Some(Inputs::Quad)
            && compatible(p)
            && p.active_attribute().is_some()
            && p.needs_sampled_image()
            && p.sampler_count() == 1
            && p.sampler_kind(0) == g31_compiler::graphics::SamplerKind::Tex2D
            && p.draws_apart()
            && !p.dual_source()
            && !p.writes_depth()
            && !p.reads_tile()
    }

    /// Verify the immutable logical slots and all staged vertices and indices
    /// once. A mesh reused by a general program retains its two RG descriptors.
    pub fn xyuv_bounds(&self) -> Option<[[f32; 2]; 2]> {
        let MeshStorage::Staged(st) = &self.storage else {
            return None;
        };
        *st.xyuv_bounds.get_or_init(|| {
            if st.inline_staged
                || self.attrs != 2
                || self.instances != 1
                || self.indices_len == 0
                || st.first_z != [0.; 3]
                || st.first_w != [1.; 3]
            {
                return None;
            }
            let c = st.compact?;
            if c.formats[..2] != [AttrFormat::Rg32F; 2]
                || c.offsets[0].checked_add(8)? != c.offsets[1]
                || !c.offsets[0].is_multiple_of(4)
                || !c.stride.is_multiple_of(4)
            {
                return None;
            }
            let layout = self.layout(1).ok()?;
            let mut lo = [f32::MAX; 2];
            let mut hi = [f32::MIN; 2];
            for (pos, uv) in self.float_vertices(0)?.zip(self.float_vertices(1)?) {
                for axis in 0..2 {
                    if !pos[axis].is_finite() || !uv[axis].is_finite() {
                        return None;
                    }
                    lo[axis] = lo[axis].min(pos[axis]);
                    hi[axis] = hi[axis].max(pos[axis]);
                }
            }
            for (i, &word) in st.staged[layout.index_offset()..]
                .as_chunks::<2>()
                .0
                .iter()
                .enumerate()
            {
                let v = usize::from(u16::from_le_bytes(word));
                if v >= self.vertices {
                    return None;
                }
                if i < 3 {
                    let [x, y, _, _] = self.read_vec4(v, 0, 0);
                    if st.first_points[i] != [x, y]
                        || st.first_extra[0][i] != self.read_vec4(v, 0, 1)
                    {
                        return None;
                    }
                }
            }
            Some([lo, hi])
        })
    }

    /// Whether `program` reads vertices of this kind.
    pub(in crate::triangle::batch) fn fits(&self, program: &Program) -> bool {
        if program.is_general() {
            program.general_attributes().len() == usize::from(self.attrs)
        } else if Self::supports_xyuv(program) {
            self.xyuv_bounds().is_some()
        } else {
            Inputs::for_program(program) == Some(Inputs::Color) && self.attrs == 3
        }
    }

    pub(in crate::triangle::batch) fn draw_layout(
        &self,
        inputs: Inputs,
    ) -> io::Result<GeneralMeshLayout> {
        if inputs != Inputs::Quad {
            let layout = self.layout(inputs.streams() as u8)?;
            return Ok(layout.reading(inputs.integers()));
        }
        self.xyuv_bounds()
            .ok_or_else(|| invalid("invalid packed XYUV mesh"))?;
        let MeshStorage::Staged(st) = &self.storage else {
            return Err(invalid("missing XYUV layout"));
        };
        let mut compact = st.compact.ok_or_else(|| invalid("missing XYUV layout"))?;
        compact.formats[0] = AttrFormat::Rgba32F;
        // The same payload, stride and EBO offset serve both physical layouts.
        GeneralMeshLayout::new(self.vertices, self.indices_len, 1, 1)
            .and_then(|layout| layout.with_compact(compact))
            .map_err(io::Error::other)
    }

    pub fn index_type(&self) -> IndexType {
        match self.direct() {
            _ if self.indices_len == 0 => IndexType::None,
            Some(dm) => dm.layout.index_type,
            None => IndexType::U16,
        }
    }

    pub fn read_index_u16(&self, pos: usize) -> u16 {
        if self.is_direct() && self.indices_len > 0 {
            return self.read_index_u32(pos) as u16;
        }
        let staged = self.staged();
        let layout = self.layout(0).expect("validated general mesh layout");
        let off = layout.index_offset() + pos * 2;
        u16::from_le_bytes([staged[off], staged[off + 1]])
    }

    pub fn read_index_u32(&self, pos: usize) -> u32 {
        if let Some(dm) = self.direct()
            && self.indices_len > 0
            && let Some(bo) = &dm.bos[0]
        {
            let (at, bias) = match &self.storage {
                MeshStorage::Shifted(shifted) => (shifted.index_off, shifted.index_bias),
                _ => (dm.index_off, dm.layout.index_bias()),
            };
            let index = match dm.layout.index_type {
                IndexType::U8 => {
                    let mut raw = [0u8; 1];
                    let _ = bo.read(at + pos as u64, &mut raw);
                    u32::from(raw[0])
                }
                IndexType::U16 => {
                    let mut raw = [0u8; 2];
                    let _ = bo.read(at + (pos as u64) * 2, &mut raw);
                    u32::from(u16::from_le_bytes(raw))
                }
                IndexType::U32 => {
                    let mut raw = [0u8; 4];
                    let _ = bo.read(at + (pos as u64) * 4, &mut raw);
                    u32::from_le_bytes(raw)
                }
                IndexType::None => 0,
            };
            return index.wrapping_add_signed(bias);
        }
        u32::from(self.read_index_u16(pos))
    }

    pub fn read_vec4(&self, vertex: usize, inst: usize, slot: usize) -> [f32; 4] {
        if let MeshStorage::Shifted(shifted) = &self.storage {
            let vertex = vertex.wrapping_add_signed(shifted.by as isize);
            return shifted.of.read_vec4(vertex, inst, slot);
        }
        if let MeshStorage::Direct(dm) = &self.storage
            && let Some(compact) = dm.layout.compact
            && let Some(inputs) = dm.layout.direct
        {
            let b = usize::from(inputs.buffer_of[slot]);
            if let Some(bo) = &dm.bos[usize::from(dm.buf_bo_idx[b])] {
                let (_, stride, _) = inputs.buffers[b];
                let div = inputs.divisors[b];
                let elem = if div == 0 {
                    vertex
                } else {
                    inst / div as usize
                };
                let at = dm.buf_offs[b]
                    + (elem as u64) * u64::from(stride)
                    + u64::from(compact.offsets[slot]);
                let fmt = compact.formats[slot];
                let mut raw = [0u8; 16];
                let _ = bo.read(at, &mut raw[..fmt.bytes()]);
                return decode_hw_attr_f32(fmt, &raw[..fmt.bytes()]);
            }
        }
        let staged = self.staged();
        let layout = self.layout(0).expect("validated general mesh layout");
        if self.instances > 1 && (self.inst_mask & (1 << slot)) != 0 {
            let i_slot = (0..slot)
                .filter(|s| (self.inst_mask & (1 << s)) != 0)
                .count();
            let at = layout.instance_offset() + inst * layout.inst_stride() + i_slot * 16;
            return std::array::from_fn(|lane| {
                f32::from_le_bytes(staged[at + lane * 4..at + lane * 4 + 4].try_into().unwrap())
            });
        }
        if let Some(compact) = layout.compact {
            let at = vertex * layout.stride() + usize::from(compact.offsets[slot]);
            let fmt = compact.formats[slot];
            return decode_hw_attr_f32(fmt, &staged[at..at + fmt.bytes()]);
        }
        let v_slot = (0..slot)
            .filter(|s| (self.inst_mask & (1 << s)) == 0)
            .count();
        let at = vertex * layout.stride() + v_slot * 16;
        std::array::from_fn(|lane| {
            f32::from_le_bytes(staged[at + lane * 4..at + lane * 4 + 4].try_into().unwrap())
        })
    }

    /// Say where the vertices are, in tests without a GPU.
    #[cfg(test)]
    pub(in crate::triangle::batch) fn place(&self, device: &Device, buffer: Buffer, offset: u64) {
        if let MeshStorage::Staged(st) = &self.storage {
            let _ = st.gpu_fast.set((device.id(), buffer, offset));
        }
    }

    pub(in crate::triangle::batch) fn gpu_slice(
        &self,
        device: &Device,
    ) -> io::Result<(Buffer, u64)> {
        let dev_id = device.id();
        match &self.storage {
            MeshStorage::Shifted(shifted) => shifted.of.gpu_slice(device),
            MeshStorage::Direct(dm) => {
                let Some(primary) = &dm.bos[0] else {
                    return Err(invalid("missing direct primary buffer"));
                };
                if device.is_lost() || dm.bos.iter().flatten().any(|bo| bo.file_id() != dev_id) {
                    return Err(invalid("direct mesh on another device"));
                }
                Ok((primary.clone(), 0))
            }
            MeshStorage::Staged(st) => {
                if let Some((id, bo, off)) = st.gpu_fast.get()
                    && *id == dev_id
                    && !device.is_lost()
                {
                    return Ok((bo.clone(), *off));
                }
                {
                    let guard = st.gpu.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((id, bo, off)) = guard.as_ref()
                        && *id == dev_id
                        && !device.is_lost()
                    {
                        let _ = st.gpu_fast.set((dev_id, bo.clone(), *off));
                        return Ok((bo.clone(), *off));
                    }
                }
                let (bo, off) = device.keep_mesh(self.staged())?;
                let _ = st.gpu_fast.set((dev_id, bo.clone(), off));
                let mut guard = st.gpu.lock().unwrap_or_else(|e| e.into_inner());
                *guard = Some((dev_id, bo.clone(), off));
                Ok((bo, off))
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct GeneralDraw<'s, 'a> {
    pub(super) mesh: &'a GeneralMesh,
    pub(super) program: &'a Program,
    pub(super) uniforms: &'a [f32],
    pub(super) texture: Option<&'a crate::SampledImage>,
    pub(super) state: &'s RasterState,
}

impl<'a> GeneralDraw<'_, 'a> {
    #[inline]
    pub(super) fn head(self, size: [u32; 2], stride: u32) -> RasterDraw<'a> {
        let (first_points, first_z, first_extra) = self.mesh.first_head();
        let pos_w = (self.program.position_components() == 4).then(|| self.mesh.first_w());
        let pos_z = (self.program.position_components() >= 3).then_some(first_z);
        let is_general = self.program.is_general();
        let uv = (!is_general && self.program.uv_attribute().is_some())
            .then(|| first_extra[0].map(|v| [v[0], v[1]]));
        let colors =
            (!is_general && self.program.color_attribute().is_some()).then_some(first_extra[1]);
        RasterDraw {
            texture: self.texture,
            occlusion: None,
            extra: (super::super::strict_audit() && is_general && self.mesh.attrs > 1)
                .then_some(first_extra),
            draw: BatchDraw {
                program: self.program,
                uniforms: self.uniforms,
                triangle: Triangle {
                    size,
                    stride,
                    points: first_points,
                    color: [0; 4],
                    clear: ClearColor::default(),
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
        }; MAX_ATTRIBUTES];
        attrs[0] = RawAttrSpec {
            fmt: RawAttrFmt::F32_3,
            buf_idx: 0,
            offset: 16,
            stride: stride0,
        };
        attrs[1] = RawAttrSpec {
            fmt: RawAttrFmt::I8N4,
            buf_idx: 0,
            offset: 12,
            stride: stride0,
        };
        attrs[2] = RawAttrSpec {
            fmt: RawAttrFmt::F32_2,
            buf_idx: 0,
            offset: 0,
            stride: stride0,
        };
        attrs[3] = RawAttrSpec {
            fmt: RawAttrFmt::U8N4,
            buf_idx: 0,
            offset: 8,
            stride: stride0,
        };
        attrs[4] = RawAttrSpec {
            fmt: RawAttrFmt::U8N4,
            buf_idx: 1,
            offset: 0,
            stride: stride1,
        };
        attrs[5] = RawAttrSpec {
            fmt: RawAttrFmt::U8N4,
            buf_idx: 1,
            offset: 4,
            stride: stride1,
        };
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
            compact: None,
        };
        let mesh = GeneralMesh::new_raw(raw, [[[0.0; 4]; 3]; 4]).unwrap();
        let mut out = vec![0xAAu8; input_bytes];
        mesh.write_payload_into(&mut out).unwrap();
        assert_eq!(out.as_slice(), mesh.staged());
        // Verify shifted indices: [0, 1, 2, 2, 1, 3]
        let decoded_idx: Vec<u16> = out[index_offset..index_offset + 12]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        assert_eq!(decoded_idx, vec![0, 1, 2, 2, 1, 3]);
        // Verify vertex 2 pos.x == 2.0 and nrm.z == -1.0
        let v2_pos_x = f32::from_le_bytes(out[2 * 96..2 * 96 + 4].try_into().unwrap());
        let v2_nrm_z =
            f32::from_le_bytes(out[2 * 96 + 16 + 8..2 * 96 + 16 + 12].try_into().unwrap());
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
        }; MAX_ATTRIBUTES];
        attrs[0] = RawAttrSpec {
            fmt: RawAttrFmt::F32_3,
            buf_idx: 0,
            offset: 16,
            stride: stride0,
        };
        attrs[1] = RawAttrSpec {
            fmt: RawAttrFmt::I8N4,
            buf_idx: 0,
            offset: 12,
            stride: stride0,
        };
        attrs[2] = RawAttrSpec {
            fmt: RawAttrFmt::F32_2,
            buf_idx: 0,
            offset: 0,
            stride: stride0,
        };
        attrs[3] = RawAttrSpec {
            fmt: RawAttrFmt::U8N4,
            buf_idx: 0,
            offset: 8,
            stride: stride0,
        };
        attrs[4] = RawAttrSpec {
            fmt: RawAttrFmt::U8N4,
            buf_idx: 1,
            offset: 0,
            stride: stride1,
        };
        attrs[5] = RawAttrSpec {
            fmt: RawAttrFmt::U8N4,
            buf_idx: 1,
            offset: 4,
            stride: stride1,
        };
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
            compact: None,
        };
        let mut out = vec![0u8; input_bytes];
        raw.write_into(&mut out).unwrap();
        for i in 0..n_verts {
            let base = i * 96;
            for lane in 0..4 {
                let byte = i * 4 + lane;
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

    #[test]
    fn compact_runs_preserve_every_attribute_and_sparse_order() {
        use RawAttrFmt::*;
        for (stride, with_normal) in [(24, false), (28, false), (36, true)] {
            for sparse in [false, true] {
                let order: Vec<u16> = if sparse {
                    vec![12, 3, 0, 2, 6, 7]
                } else {
                    (0..6).collect()
                };
                let records = usize::from(*order.iter().max().unwrap()) + 1;
                let bytes = |n: usize| (0..n).map(|i| (i * 71 + 5) as u8).collect::<Vec<_>>();
                let attr = |fmt, offset| RawAttrSpec {
                    fmt,
                    buf_idx: 0,
                    stride,
                    offset,
                };
                let mut attrs = [attr(F32_3, stride - 12); MAX_ATTRIBUTES];
                let next = if with_normal {
                    attrs[1] = attr(F32_3, 12);
                    2
                } else {
                    1
                };
                attrs[next] = attr(F32_2, 0);
                attrs[next + 1] = attr(U8N4, 8);
                for i in 0..2 {
                    attrs[next + 2 + i] = RawAttrSpec {
                        fmt: U8N4,
                        buf_idx: 1,
                        offset: i * 4,
                        stride: 8,
                    };
                }
                let mut mesh = RawMesh {
                    bufs: vec![
                        RawBuf::Shared {
                            data: SharedBuf::from_vec(bytes(3 + records * stride)),
                            start: 3,
                            len: records * stride,
                        },
                        RawBuf::Owned(bytes(records * 8)),
                    ],
                    raw_indices: RawBuf::Owned(
                        [2u16, 0, 1, 4, 5, 3]
                            .into_iter()
                            .flat_map(u16::to_le_bytes)
                            .collect(),
                    ),
                    min_id: 0,
                    unique: if sparse { order.clone() } else { Vec::new() },
                    attrs,
                    n_attrs: (next + 4) as u8,
                    n_verts: 6,
                    indices_len: 6,
                    index_offset: 0,
                    input_bytes: 0,
                    compact: None,
                };
                assert!(mesh.enable_compact());
                mesh.validate().unwrap();
                let layout = mesh.compact.unwrap();
                let width = usize::from(layout.stride);
                let mut out = vec![0x5a; mesh.input_bytes + 9];
                assert!(mesh.write_compact_runs(layout, &mut out[..width * 6]));
                let mut expected = vec![0x5a; out.len()];
                for (j, &vertex) in order.iter().enumerate() {
                    for (i, a) in mesh.attrs[..usize::from(mesh.n_attrs)].iter().enumerate() {
                        let from = usize::from(vertex) * a.stride + a.offset;
                        let dest = j * width + usize::from(layout.offsets[i]);
                        let len = raw_fmt_hw(a.fmt).1;
                        expected[dest..dest + len]
                            .copy_from_slice(&mesh.bufs[usize::from(a.buf_idx)][from..from + len]);
                    }
                }
                assert_eq!(out, expected);
                out.fill(0x5a);
                assert!(mesh.write_into(&mut out[..mesh.input_bytes - 1]).is_err());
                assert!(out.iter().all(|&b| b == 0x5a));
                mesh.write_into(&mut out).unwrap();
                expected[width * 6..mesh.index_offset].fill(0);
                expected[mesh.index_offset..mesh.index_offset + 12]
                    .copy_from_slice(&mesh.raw_indices);
                expected[mesh.index_offset + 12..mesh.input_bytes].fill(0);
                assert_eq!(out, expected);
                let mut changed = layout;
                changed.offsets[1] += 1;
                assert!(!mesh.write_compact_runs(changed, &mut out[..width * 6]));
                mesh.attrs[next + 3].stride = 7;
                assert!(!mesh.write_compact_runs(layout, &mut out[..width * 6]));
                mesh.attrs[next + 3].stride = 8;
                mesh.attrs[next + 3].fmt = Const([0; 4]);
                assert!(!mesh.write_compact_runs(layout, &mut out[..width * 6]));
                assert_eq!(out, expected);
            }
        }
    }

    #[test]
    fn compact_rows_preflight_never_partially_writes() {
        fn check<const SRC: usize, const DST: usize>() {
            let main = vec![0x12; 3 * SRC];
            let tail = [0x34; 24];
            let mut out = vec![0xa5; 3 * DST + 2];
            for order in [&[][..], &[2, 0, 1]] {
                for (width, extra, len) in [
                    (main.len() - 1, tail.len(), 3 * DST),
                    (main.len(), tail.len() - 1, 3 * DST),
                    (main.len(), tail.len(), 3 * DST - 1),
                ] {
                    assert!(!interleave_rows::<SRC, DST>(
                        &main[..width],
                        &tail[..extra],
                        order,
                        &mut out[1..1 + len],
                    ));
                    assert!(out.iter().all(|&x| x == 0xa5));
                }
            }
            for order in [&[0, 1][..], &[0, 1, 3], &[0, 1, u16::MAX]] {
                assert!(!interleave_rows::<SRC, DST>(
                    &main,
                    &tail,
                    order,
                    &mut out[1..1 + 3 * DST],
                ));
                assert!(out.iter().all(|&x| x == 0xa5));
            }
        }
        check::<24, 32>();
        check::<28, 32>();
        check::<36, 44>();
    }

    #[test]
    fn compact_rows_keep_unaligned_bounds_and_skip_padding() {
        let data: Vec<u8> = (0..60).collect();
        let extra: Vec<u8> = (80..99).collect();
        let mut out = [0xff; 66];
        // Start both streams on odd byte boundaries. A partial third row
        // following the two selected rows cannot affect the result.
        assert!(interleave_rows::<28, 32>(
            &data[1..],
            &extra[1..],
            &[1, 0],
            &mut out[1..65],
        ));
        assert_eq!((out[0], out[65]), (0xff, 0xff));
        assert_eq!(&out[1..13], &data[45..57]);
        assert_eq!(&out[13..25], &data[29..41]);
        assert_eq!(&out[25..33], &extra[9..17]);
        assert_eq!(&out[33..45], &data[17..29]);
        assert_eq!(&out[45..57], &data[1..13]);
        assert_eq!(&out[57..65], &extra[1..9]);
    }

    #[test]
    fn few_vertices_of_a_large_range_are_copied() {
        let copied = [
            (65_792, 768, 64),
            (65_792, 768, 1),
            (4_000, 36, 1_000),
            (6 << 20, 65_534, 1),
        ];
        let in_place = [
            (24, 36, 1_000_000),
            (4_096, 3, 1),
            (5_000, 60_000, 500),
            // More than such a mesh can have.
            (6 << 20, 65_535, 1),
        ];
        for (range, indices, instances) in copied {
            assert!(GeneralMesh::is_sparse(range, indices, instances));
        }
        for (range, indices, instances) in in_place {
            assert!(!GeneralMesh::is_sparse(range, indices, instances));
        }
    }

    #[test]
    fn raw_mesh_compact_direct_single_vbo_and_repack_paths() {
        // Case 1A: single interleaved 36-byte skin6_i8 VBO -> direct memcpy (62.5% smaller!).
        let n_verts = 32usize;
        let stride = 36usize;
        let mut vbo = Vec::with_capacity(n_verts * stride);
        for i in 0..n_verts {
            vbo.extend_from_slice(&(i as f32).to_le_bytes()); // pos.x @ 0
            vbo.extend_from_slice(&((i * 2) as f32).to_le_bytes()); // pos.y @ 4
            vbo.extend_from_slice(&(-1.0f32).to_le_bytes()); // pos.z @ 8
            vbo.extend_from_slice(&[127u8, 0, 128, 64]); // nrm i8n4 @ 12
            vbo.extend_from_slice(&(0.25f32).to_le_bytes()); // uv.x @ 16
            vbo.extend_from_slice(&(0.75f32).to_le_bytes()); // uv.y @ 20
            vbo.extend_from_slice(&[255u8, 128, 64, 32]); // col u8n4 @ 24
            vbo.extend_from_slice(&[255u8, 0, 0, 0]); // w0 u8n4 @ 28
            vbo.extend_from_slice(&[0u8, 0, 0, 0]); // w1 u8n4 @ 32
        }
        let raw_idx_vals: Vec<u16> = (0..24u16).map(|i| i + 100).collect();
        let mut raw_indices = Vec::new();
        for &i in &raw_idx_vals {
            raw_indices.extend_from_slice(&i.to_le_bytes());
        }
        let mut attrs = [RawAttrSpec {
            fmt: RawAttrFmt::Const([0; 4]),
            buf_idx: 0,
            offset: 0,
            stride: 0,
        }; MAX_ATTRIBUTES];
        attrs[0] = RawAttrSpec {
            fmt: RawAttrFmt::F32_3,
            buf_idx: 0,
            offset: 0,
            stride,
        };
        attrs[1] = RawAttrSpec {
            fmt: RawAttrFmt::I8N4,
            buf_idx: 0,
            offset: 12,
            stride,
        };
        attrs[2] = RawAttrSpec {
            fmt: RawAttrFmt::F32_2,
            buf_idx: 0,
            offset: 16,
            stride,
        };
        attrs[3] = RawAttrSpec {
            fmt: RawAttrFmt::U8N4,
            buf_idx: 0,
            offset: 24,
            stride,
        };
        attrs[4] = RawAttrSpec {
            fmt: RawAttrFmt::U8N4,
            buf_idx: 0,
            offset: 28,
            stride,
        };
        attrs[5] = RawAttrSpec {
            fmt: RawAttrFmt::U8N4,
            buf_idx: 0,
            offset: 32,
            stride,
        };
        let mut raw = RawMesh {
            bufs: vec![RawBuf::Owned(vbo.clone())],
            raw_indices: RawBuf::Owned(raw_indices),
            min_id: 100,
            unique: Vec::new(),
            attrs,
            n_attrs: 6,
            n_verts,
            indices_len: raw_idx_vals.len(),
            index_offset: 0,
            input_bytes: 0,
            compact: None,
        };
        assert!(raw.enable_compact());
        let compact = raw.compact.unwrap();
        assert_eq!(compact.stride, 36);
        assert_eq!(raw.direct_single_buf(), Some((0, 36)));
        assert_eq!(raw.index_offset, (n_verts * 36).next_multiple_of(64));
        let mesh = GeneralMesh::new_raw(raw, [[[0.0; 4]; 3]; 4]).unwrap();
        let layout = mesh.layout(2).unwrap();
        assert_eq!(
            mesh.float_vertices(0).unwrap().last(),
            Some([31., 62., -1., 1.])
        );
        assert_eq!(
            mesh.float_vertices(2).unwrap().next(),
            Some([0.25, 0.75, 0., 1.])
        );
        assert!(mesh.float_vertices(1).is_none());
        assert!(mesh.float_vertices(8).is_none());
        assert!(matches!(
            &mesh.storage,
            MeshStorage::Staged(st) if st.materialized.get().is_none()
        ));
        assert_eq!(layout.stride(), 36);
        assert_eq!(layout.compact, Some(compact));
        let mut out = vec![0xCCu8; mesh.bytes()];
        mesh.write_payload_into(&mut out).unwrap();
        assert_eq!(&out[..vbo.len()], vbo.as_slice());
        // Verify NEON/scalar u16 shifted indices 0..24.
        let idx_off = layout.index_offset();
        let got_idx: Vec<u16> = out[idx_off..idx_off + 48]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        assert_eq!(got_idx, (0..24u16).collect::<Vec<_>>());

        // Case 2: multi-VBO + Const + static materialization (`inline_staged = false`).
        let mut b0 = Vec::new();
        let mut b1 = Vec::new();
        for i in 0..6usize {
            b0.extend_from_slice(&(i as f32).to_le_bytes());
            b0.extend_from_slice(&(1.0f32).to_le_bytes());
            b0.extend_from_slice(&(2.0f32).to_le_bytes());
            b1.extend_from_slice(&[10u8, 20, 30, 40]);
        }
        let mut a2 = [RawAttrSpec {
            fmt: RawAttrFmt::Const([0; 4]),
            buf_idx: 0,
            offset: 0,
            stride: 0,
        }; MAX_ATTRIBUTES];
        a2[0] = RawAttrSpec {
            fmt: RawAttrFmt::F32_3,
            buf_idx: 0,
            offset: 0,
            stride: 12,
        };
        a2[1] = RawAttrSpec {
            fmt: RawAttrFmt::U8N4,
            buf_idx: 1,
            offset: 0,
            stride: 4,
        };
        a2[2] = RawAttrSpec {
            fmt: RawAttrFmt::Const([1.0f32.to_bits().to_le(), 0, 0, 1.0f32.to_bits().to_le()]),
            buf_idx: 0,
            offset: 0,
            stride: 0,
        };
        let mut raw2 = RawMesh {
            bufs: vec![RawBuf::Owned(b0), RawBuf::Owned(b1)],
            raw_indices: RawBuf::Owned(Vec::new()),
            min_id: 0,
            unique: vec![5, 4, 3, 2, 1, 0],
            attrs: a2,
            n_attrs: 3,
            n_verts: 6,
            indices_len: 0,
            index_offset: 0,
            input_bytes: 0,
            compact: None,
        };
        assert!(raw2.enable_compact());
        let c2 = raw2.compact.unwrap();
        assert_eq!(c2.stride, 32); // 12 + 4 + 16 = 32 (vs 48 expanded!)
        assert_eq!(c2.offsets[..3], [0, 12, 16]);
        let mut inline = GeneralMesh::new_raw(raw2, [[[0.0; 4]; 3]; 4]).unwrap();
        let sparse: Vec<_> = inline.float_vertices(0).unwrap().collect();
        let raw2 = match &mut inline.storage {
            MeshStorage::Staged(st) => {
                assert!(st.materialized.get().is_none());
                *st.raw.take().unwrap()
            }
            _ => unreachable!(),
        };
        let mesh2 = GeneralMesh::new_raw_with_mode(raw2, [[[0.0; 4]; 3]; 4], false).unwrap();
        assert!(mesh2.float_vertices(0).unwrap().eq(sparse));
        assert!(!mesh2.is_inline());
        assert_eq!(mesh2.bytes(), 6 * 32);
        // Vertex 0 comes from unique[0] = 5 -> pos.x == 5.0, u8n4 == [10,20,30,40], const.x == 1.0
        let s2 = mesh2.staged();
        assert_eq!(f32::from_le_bytes(s2[0..4].try_into().unwrap()), 5.0);
        assert_eq!(&s2[12..16], &[10, 20, 30, 40]);
        assert_eq!(f32::from_le_bytes(s2[16..20].try_into().unwrap()), 1.0);
        assert_eq!(mesh2.read_vec4(0, 0, 0), [5.0, 1.0, 2.0, 1.0]);
        assert_eq!(
            mesh2.float_vertices(0).unwrap().next(),
            Some([5., 1., 2., 1.])
        );
        assert!(mesh2.float_vertices(1).is_none());
        assert_eq!(
            mesh2.read_vec4(0, 0, 1),
            [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 40.0 / 255.0]
        );
        assert_eq!(mesh2.read_vec4(0, 0, 2), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(mesh.read_vec4(2, 0, 0), [2.0, 4.0, -1.0, 1.0]);
        assert_eq!(mesh.read_vec4(2, 0, 1), [1.0, 0.0, -1.0, 64.0 / 127.0]);
        assert_eq!(mesh.read_vec4(2, 0, 2), [0.25, 0.75, 0.0, 1.0]);
        assert_eq!(
            mesh.read_vec4(2, 0, 3),
            [1.0, 128.0 / 255.0, 64.0 / 255.0, 32.0 / 255.0]
        );
    }

    #[test]
    fn direct_mesh_split_supports_omitted_first_head_and_dedup() {
        assert!(
            std::mem::size_of::<GeneralMesh>() <= 272,
            "GeneralMesh regressed in size: {}",
            std::mem::size_of::<GeneralMesh>()
        );
        let d = crate::submit::faults::fixture();
        let bo0 = Buffer::batch_fixture(&d, 10, MemoryKind::Data, 4096);
        let bo1 = Buffer::batch_fixture(&d, 11, MemoryKind::Data, 4096);
        let attrs = [
            RawAttrSpec {
                fmt: RawAttrFmt::F32_3,
                buf_idx: 0,
                offset: 0,
                stride: 20,
            },
            RawAttrSpec {
                fmt: RawAttrFmt::F32_2,
                buf_idx: 0,
                offset: 12,
                stride: 20,
            },
        ];
        let db = DirectBuf {
            offset: 64,
            stride: 20,
            bytes: 120,
        };
        let mesh_none = GeneralMesh::new_direct_dedup(
            &d,
            [Some(bo0.clone()), Some(bo1.clone()), None, None],
            2,
            Some((1, 0, 6)),
            [(0, db), (0, db), (0, db)],
            1,
            &attrs,
            4,
            None,
        )
        .unwrap();
        assert!(mesh_none.is_direct());
        assert_eq!(mesh_none.primitives(), 2);
        assert_eq!(mesh_none.first_head().0, DIRECT_DUMMY_POINTS);
        assert_eq!(mesh_none.first_w(), DIRECT_DUMMY_W);
        assert!(mesh_none.extra_gpu_bos()[0].is_some());
        assert!(mesh_none.extra_gpu_bos()[1].is_none());

        let mut custom = [[[0.0f32; 4]; 3]; 4];
        custom[0] = [
            [0.1, 0.2, 0.3, 1.5],
            [0.4, 0.5, 0.6, 2.0],
            [0.7, 0.8, 0.9, 2.5],
        ];
        let mesh_some = GeneralMesh::new_direct_dedup(
            &d,
            [Some(bo0), None, None, None],
            1,
            None,
            [(0, db), (0, db), (0, db)],
            1,
            &attrs,
            3,
            Some(&custom),
        )
        .unwrap();
        assert_eq!(
            mesh_some.first_head().0,
            [[0.1, 0.2], [0.4, 0.5], [0.7, 0.8]]
        );
        assert_eq!(mesh_some.first_w(), [1.5, 2.0, 2.5]);
    }
}
