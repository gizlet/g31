//! Read-back decoder for the narrow descriptor profiles emitted by this
//! crate. Check encoded offsets, fields and reserved words directly rather
//! than serializing from the same input and comparing two identical paths.

use crate::{CLEAR_BYTES, Error, JobHeader, JobType, WriteValue, end};

fn read32<const N: usize>(b: &[u8; N], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn read64<const N: usize>(b: &[u8; N], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn validate(condition: bool) -> Result<(), Error> {
    condition.then_some(()).ok_or(Error::InvalidJob)
}

fn standalone(b: &[u8], kind: JobType) -> Result<JobHeader, Error> {
    let header = JobHeader::decode(b)?;
    validate(header.kind == kind && header.index == 1 && !header.barrier && header.next == 0)?;
    Ok(header)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteJob {
    pub header: JobHeader,
    pub destination: u64,
    pub value: WriteValue,
}

impl WriteJob {
    /// Read one standalone WRITE_VALUE including its reserved and padding words.
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        let b = bytes.first_chunk::<64>().ok_or(Error::Truncated)?;
        let h = standalone(b, JobType::WriteValue)?;
        let (destination, value) = decode_write_payload(b)?;
        Ok(Self {
            header: h,
            destination,
            value,
        })
    }
}

pub(crate) fn decode_write_payload(b: &[u8; 64]) -> Result<(u64, WriteValue), Error> {
    let destination = read64(b, 32);
    let data = read64(b, 48);
    validate(read32(b, 44) == 0 && read64(b, 56) == 0)?;
    let value = match read32(b, 40) {
        1 if data == 0 => WriteValue::CycleCounter,
        2 if data == 0 => WriteValue::SystemTimestamp,
        4 if data <= u8::MAX.into() => WriteValue::U8(data as u8),
        5 if data <= u16::MAX.into() => WriteValue::U16(data as u16),
        6 if data <= u32::MAX.into() => WriteValue::U32(data as u32),
        7 => WriteValue::U64(data),
        _ => return Err(Error::InvalidJob),
    };
    end(destination, value.byte_len(), value.byte_len())?;
    Ok((destination, value))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClearRgba8 {
    pub header: JobHeader,
    pub destination: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub rgba: [u8; 4],
}

impl ClearRgba8 {
    /// Decode only the single-target RGBA8 profile with a colocated FBD,
    /// render target and sample table. No bytes from a GPU address are
    /// dereferenced while inspecting an untrusted capture.
    pub fn decode(job_gpu: u64, bytes: &[u8]) -> Result<Self, Error> {
        let b = bytes.first_chunk::<CLEAR_BYTES>().ok_or(Error::Truncated)?;
        let header = standalone(b, JobType::Fragment)?;
        let job_end = end(job_gpu, CLEAR_BYTES as u64, 64)?;
        let empty = |r: std::ops::Range<usize>| b[r].iter().all(|&v| v == 0);
        let wd = |offset| read32(b, offset);

        let dims = wd(96);
        let width = (dims & 65535) + 1;
        let height = (dims >> 16) + 1;
        let bounds = wd(36);
        validate(
            wd(32) == 0
                && (bounds & 65535) + 1 == width.div_ceil(16)
                && (bounds >> 16) + 1 == height.div_ceil(16),
        )?;
        let fb_ptr = read64(b, 40);
        validate(fb_ptr & 63 == 1 && fb_ptr & !63 == job_gpu + 64)?;
        validate(empty(48..80) && read64(b, 80) == job_gpu + 256 && empty(88..96))?;
        validate(wd(100) == 0 && wd(104) == dims)?;
        // Verify a single color attachment with 1 KiB allocated, no depth
        // buffer, tiler or programmable frame state.
        validate(wd(108) == 0x0100_1080 && wd(112) == 0x0001_0000 && empty(116..192))?;
        validate(wd(192) == 0x0400_0000 && wd(196) == 0x8688_8299 && empty(200..224))?;
        let destination = read64(b, 224);
        let stride = wd(232);
        let surface = wd(236);
        if (stride & 63) != 0 || width > stride / 4 || stride.checked_mul(height) != Some(surface) {
            return Err(Error::InvalidStride);
        }
        let dst_end = end(destination, surface.into(), 64)?;
        if destination < job_end && job_gpu < dst_end {
            return Err(Error::Overlap);
        }
        let rgba = wd(240).to_le_bytes();
        validate(b[244..256].as_chunks::<4>().0.iter().all(|s| *s == rgba))?;
        validate(
            wd(256) == 0x0080_0080 && empty(260..384) && wd(384) == 0x0080_0080 && empty(388..512),
        )?;
        Ok(Self {
            header,
            destination,
            width,
            height,
            stride,
            rgba,
        })
    }
}
