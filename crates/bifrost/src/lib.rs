//! Bifrost v7 Job Manager descriptors for Mali-G31. All offsets are byte
//! offsets and all on-wire words are little endian. Addresses are GPU VAs
//! in the submitting DRM file, never host pointers or GEM handles.
#![forbid(unsafe_code)]

use std::fmt;

pub mod address;
pub mod atomic;
pub mod ballot;
pub mod blend;
pub mod blit;
pub mod chain;
mod compute;
mod decode;
pub mod dot;
pub mod draw;
pub mod draw_indirect;
pub mod feedback;
pub mod fragment;
mod frame;
pub mod gather;
pub mod image;
pub mod indirect;
pub use compute::{COMPUTE_BYTES, Dispatch1D, encode_scalar_compute};
pub use frame::{
    AfbcTiledLayout, ClearColor, ClearPass, Color, Crc, Depth, Layout, MAX_CLEAR_BYTES, MrtPass,
    PRE_FRAME_BYTES, PreFrameColorShader, Surface, Target, afbc_tiled_layout, apply_crc,
    apply_pre_frame_color, crc_clear_color, crc_layout, draw_by_frame, encode_pre_frame_color,
    leave_out_colors, leave_out_tiler, pre_frame_color_shader, set_fragment_tile_bounds,
};
pub mod isa;
pub mod mip;
pub mod occlusion;
pub mod polygon;
pub mod raster;
pub mod robust;
pub mod scatter;
mod storage;
pub mod subgroup;
pub mod texel;
pub mod texture;
mod tile;
mod transfer;
pub mod triangle;
pub mod vector;
pub mod visibility;
pub mod word;
pub mod workgroup;
pub use decode::{ClearRgba8, WriteJob};
pub use storage::{Scratch, TILER_BYTES, Tiler, Workgroups, use_part_of_heap};
pub use tile::{MAX_COLORS, Samples, TILE_PLANE_BYTES, TileLayout};
pub use transfer::{Transfer, decode_transfers, encode_transfers, ticks_to_ns};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Truncated,
    InvalidJob,
    InvalidRegister,
    InvalidUniform,
    InvalidAddress,
    Misaligned,
    Overlap,
    InvalidExtent,
    InvalidStride,
    InvalidSamples,
    InvalidSampler,
    InvalidTarget,
    InvalidTiler,
    InvalidScratch,
    InvalidClock,
    TileOverflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "G31 v7 descriptor: {self:?}")
    }
}

impl std::error::Error for Error {}

// Linux 7.1.2 panfrost_mmu_ctx_create reserves the bottom 32 MiB and
// manages a 4 GiB GPU VA space. This is independent of the ARM64 host VA.
fn end(base: u64, len: u64, alignment: u64) -> Result<u64, Error> {
    if !base.is_multiple_of(alignment) {
        return Err(Error::Misaligned);
    }
    let end = base.checked_add(len).ok_or(Error::InvalidAddress)?;
    if base < 32 << 20 || end > 1 << 32 || len == 0 {
        return Err(Error::InvalidAddress);
    }
    Ok(end)
}

fn word(b: &mut [u8], offset: usize, v: u32) {
    b[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
}

fn double(b: &mut [u8], offset: usize, v: u64) {
    b[offset..offset + 8].copy_from_slice(&v.to_le_bytes());
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum JobType {
    WriteValue = 2,
    CacheFlush = 3,
    Compute = 4,
    Vertex = 5,
    Tiler = 7,
    Fragment = 9,
    IndexedVertex = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobHeader {
    pub exception_status: u32,
    pub first_incomplete_task: u32,
    pub fault_pointer: u64,
    pub kind: JobType,
    pub index: u16,
    pub barrier: bool,
    pub dependencies: [u16; 2],
    pub next: u64,
}

impl JobHeader {
    /// Only the status, first incomplete task and fault pointer may be
    /// written by the device. Decode them after waiting for completion.
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        let header = bytes.first_chunk::<32>().ok_or(Error::Truncated)?;
        let field = |i: usize| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
        let wide = |i| u64::from(field(i)) | u64::from(field(i + 4)) << 32;
        let flags = field(16);
        if flags & 0xfe01 != 1 {
            return Err(Error::InvalidJob);
        }
        let kind = match (flags >> 1) & 127 {
            2 => JobType::WriteValue,
            3 => JobType::CacheFlush,
            4 => JobType::Compute,
            5 => JobType::Vertex,
            7 => JobType::Tiler,
            9 => JobType::Fragment,
            10 => JobType::IndexedVertex,
            _ => return Err(Error::InvalidJob),
        };
        let index = (flags >> 16) as u16;
        let dependencies = [field(20) as u16, (field(20) >> 16) as u16];
        if index == 0 || dependencies.iter().any(|&d| d >= index) {
            return Err(Error::InvalidJob);
        }
        let next = wide(24);
        if next != 0 {
            end(next, 64, 64)?;
        }
        Ok(Self {
            exception_status: field(0),
            first_incomplete_task: field(4),
            fault_pointer: wide(8),
            kind,
            index,
            dependencies,
            next,
            barrier: flags & 0x100 != 0,
        })
    }
}

fn single(kind: JobType, job: &mut [u8]) {
    // 64-bit descriptor, index 1. No dependencies, no successor.
    word(job, 16, (1 << 16) | ((kind as u32) << 1) | 1);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteValue {
    CycleCounter,
    SystemTimestamp,
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
}

impl WriteValue {
    /// The corresponding SUBMIT must hold a cycle-counter reference.
    pub const fn needs_cycle_count(self) -> bool {
        matches!(self, Self::CycleCounter | Self::SystemTimestamp)
    }

    pub const fn byte_len(self) -> u64 {
        match self {
            Self::U8(_) => 1,
            Self::U16(_) => 2,
            Self::U32(_) => 4,
            _ => 8,
        }
    }
}

/// One JS1 WRITE_VALUE job, including trailing alignment padding. The
/// caller must keep the descriptor and destination resident and disjoint.
pub fn encode_write_value(dst_gpu: u64, value: WriteValue) -> Result<[u8; 64], Error> {
    end(dst_gpu, value.byte_len(), value.byte_len())?;
    let (tag, data) = match value {
        WriteValue::CycleCounter => (1, 0),
        WriteValue::SystemTimestamp => (2, 0),
        WriteValue::U8(x) => (4, x.into()),
        WriteValue::U16(x) => (5, x.into()),
        WriteValue::U32(x) => (6, x.into()),
        WriteValue::U64(x) => (7, x),
    };
    let mut b = [0; 64];
    single(JobType::WriteValue, &mut b);
    double(&mut b, 32, dst_gpu);
    word(&mut b, 40, tag);
    double(&mut b, 48, data);
    Ok(b)
}

/// A 64-byte fragment job, 128-byte FBD, 64-byte RT and sample table.
pub const CLEAR_BYTES: usize = 512;

/// Encode an entire one-sample linear RGBA8 UNORM render pass containing
/// only a clear. Submit the first byte of the returned image on JS0 (FS).
/// The caller supplies two disjoint resident regions of at least CLEAR_BYTES
/// and stride * height bytes and must keep them live until retirement.
pub fn encode_clear_rgba8(
    job_gpu: u64,
    dst_gpu: u64,
    width: u32,
    height: u32,
    stride: u32,
    rgba: [u8; 4],
) -> Result<[u8; CLEAR_BYTES], Error> {
    let mut image = [0; CLEAR_BYTES];
    let color = Target {
        surface: Surface {
            gpu: dst_gpu,
            bytes: u64::from(stride) * u64::from(height),
            layout: Layout::Linear { pitch: stride },
        },
        clear: Color::Rgba8(rgba),
        resolve: false,
    };
    ClearPass {
        extent: [width, height],
        samples: Samples::One,
        colors: &[color],
        depth: None,
    }
    .encode(job_gpu, &mut image)?;
    Ok(image)
}
