//! Standalone v7 vertex jobs. The caller expands primitive order into a
//! contiguous attribute stream. There is no tiler, viewport transform,
//! fragment job or SNAP position descriptor in this path.
mod shader;

use crate::{Error, JobHeader, JobType, double, end, isa::PREFETCH_PADDING, word};

pub const JOB_BYTES: usize = 896;
pub const MAX_STREAMS: usize = 4;
pub const MAX_VARYINGS: usize = 16;
/// Per-record bound. Long streams continue in independently rebased jobs.
pub const MAX_VERTICES: u32 = 65535;
pub const RSD: usize = 192;
pub const TLS: usize = 256;
pub const INPUT: usize = 320;
pub const ATTRIBUTES: usize = 352;
pub const OUTPUT: usize = 384;
pub const VARYINGS: usize = 480;
pub const PUSH: usize = 640;
const _: () = assert!(
    OUTPUT + (MAX_STREAMS + 1) * 16 <= VARYINGS
        && VARYINGS + MAX_VARYINGS * 8 <= PUSH
        && PUSH + 64 * 4 == JOB_BYTES
);

/// Effective first vertex address and resident bytes from there. A
/// nonzero four-byte aligned prefix is folded into attribute offsets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stream {
    pub gpu: u64,
    pub bytes: u64,
    pub stride: u32,
}

/// One shader output slot, relative to the start of its output vertex.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Varying {
    pub buffer: u8,
    pub offset: u32,
    pub components: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct Job<'a> {
    pub vertices: u32,
    /// Each input vertex occupies this many consecutive float4 values.
    /// XYUV may share one value. XYZ(W), UV01 and color use separate ones.
    pub attributes: u8,
    pub input: u64,
    pub code: u64,
    pub code_bytes: u64,
    pub push: &'a [u32],
    pub streams: &'a [Stream],
    pub varyings: &'a [Varying],
}

/// Decoded job with owned tables. The decoded streams report the exact
/// addressed ranges, independent of any extra allocation capacity.
#[derive(Clone, Debug)]
pub struct Decoded {
    pub header: JobHeader,
    vertices: u32,
    attributes: u8,
    input: u64,
    code: u64,
    code_bytes: u64,
    push: [u32; 64],
    push_count: usize,
    streams: [Stream; MAX_STREAMS],
    stream_count: usize,
    varyings: [Varying; MAX_VARYINGS],
    varying_count: usize,
}

impl Decoded {
    pub fn job(&self) -> Job<'_> {
        Job {
            vertices: self.vertices,
            attributes: self.attributes,
            input: self.input,
            code: self.code,
            code_bytes: self.code_bytes,
            push: &self.push[..self.push_count],
            streams: &self.streams[..self.stream_count],
            varyings: &self.varyings[..self.varying_count],
        }
    }
}

/// Decode an unsubmitted or retired vertex packet. V7 stores the shader
/// address but no executable length, so supply the linked shader's size.
/// For submission use Job::validate_linked against known BO bindings.
pub fn decode(job_gpu: u64, code_bytes: u64, bytes: &[u8]) -> Result<Decoded, Error> {
    let b = bytes.first_chunk::<JOB_BYTES>().ok_or(Error::Truncated)?;
    let header = JobHeader::decode(b)?;
    if header.kind != JobType::Vertex {
        return Err(Error::InvalidJob);
    }
    let get = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    let wide = |i| u64::from(get(i)) | (u64::from(get(i + 4)) << 32);
    let vertices = get(32).checked_add(1).ok_or(Error::InvalidExtent)?;
    let counts = get(RSD + 12);
    let attributes = u8::try_from(counts & 0xffff).map_err(|_| Error::InvalidTarget)?;
    let varying_count = (counts >> 16) as usize;
    let push_count = (((get(RSD + 48) >> 15) & 127) * 2) as usize;
    if !(1..=MAX_VARYINGS).contains(&varying_count) || push_count > 64 {
        return Err(Error::InvalidJob);
    }
    let mut image = Decoded {
        header,
        vertices,
        attributes,
        input: wide(INPUT) & !63,
        code: wide(RSD),
        code_bytes,
        push: std::array::from_fn(|i| get(PUSH + 4 * i)),
        push_count,
        streams: [Stream::default(); MAX_STREAMS],
        stream_count: 0,
        varyings: [Varying::default(); MAX_VARYINGS],
        varying_count,
    };
    for (i, out) in image.varyings[..varying_count].iter_mut().enumerate() {
        let attr = get(VARYINGS + i * 8);
        let slot = (attr & 511) as usize;
        let stream = image.streams.get_mut(slot).ok_or(Error::InvalidTarget)?;
        let at = OUTPUT + slot * 16;
        let stride = get(at + 8);
        let span = vertices.checked_mul(stride).ok_or(Error::InvalidStride)?;
        let prefix = get(at + 12)
            .checked_sub(span)
            .filter(|&n| n < 64)
            .ok_or(Error::InvalidStride)?;
        *stream = Stream {
            gpu: (wide(at) & !63) | u64::from(prefix),
            bytes: span.into(),
            stride,
        };
        image.stream_count = image.stream_count.max(slot + 1);
        let offset = get(VARYINGS + i * 8 + 4)
            .checked_sub(prefix)
            .ok_or(Error::InvalidStride)?;
        let components = match attr >> 22 {
            167 => 1,
            175 => 2,
            183 => 3,
            191 => 4,
            _ => return Err(Error::InvalidTarget),
        };
        *out = Varying {
            buffer: slot as u8,
            offset,
            components,
        };
    }
    let expected = image
        .job()
        .encode_linked(job_gpu, header.index, header.next)?;
    // The hardware owns the first 16 bytes after submission.
    if b[16..] != expected[16..] {
        return Err(Error::InvalidJob);
    }
    Ok(image)
}

impl Job<'_> {
    fn check(&self, job_gpu: u64, index: u16, next: u64) -> Result<(), Error> {
        if index == 0 || index == u16::MAX && next != 0 {
            return Err(Error::InvalidJob);
        }
        if !(1..=MAX_VERTICES).contains(&self.vertices) {
            return Err(Error::InvalidExtent);
        }
        if !(1..=3).contains(&self.attributes)
            || !(1..=MAX_STREAMS).contains(&self.streams.len())
            || !(1..=MAX_VARYINGS).contains(&self.varyings.len())
        {
            return Err(Error::InvalidTarget);
        }
        if self.push.len() > 64 || !self.push.len().is_multiple_of(2) {
            return Err(Error::InvalidUniform);
        }
        let mut regions = [(0, 0); 4 + MAX_STREAMS];
        let mut n = 0;
        let mut add = |base, bytes, align| {
            let last = end(base, bytes, align)?;
            if regions[..n]
                .iter()
                .any(|&(start, stop)| start < last && base < stop)
            {
                return Err(Error::Overlap);
            }
            regions[n] = (base, last);
            n += 1;
            Ok(last)
        };
        add(job_gpu, JOB_BYTES as u64, 64)?;
        if next != 0 {
            add(next, JOB_BYTES as u64, 64)?;
        }
        let code_end = add(self.code, self.code_bytes, 16)?;
        if self.code_bytes < 32 + PREFETCH_PADDING as u64
            || !self.code_bytes.is_multiple_of(16)
            || self.code >> 24 != (code_end - 1) >> 24
        {
            return Err(Error::InvalidAddress);
        }
        add(
            self.input,
            u64::from(self.vertices) * u64::from(self.attributes) * 16,
            64,
        )?;

        for (i, stream) in self.streams.iter().enumerate() {
            if !self.varyings.iter().any(|v| usize::from(v.buffer) == i) {
                return Err(Error::InvalidTarget);
            }
            if stream.stride == 0 || !stream.stride.is_multiple_of(4) {
                return Err(Error::InvalidStride);
            }
            let bytes = self
                .vertices
                .checked_mul(stream.stride)
                .ok_or(Error::InvalidStride)?;
            bytes
                .checked_add((stream.gpu & 63) as u32)
                .ok_or(Error::InvalidStride)?;
            if u64::from(bytes) > stream.bytes {
                return Err(Error::InvalidAddress);
            }
            add(stream.gpu, u64::from(bytes), 4)?;
        }
        for (i, v) in self.varyings.iter().enumerate() {
            let stream = self
                .streams
                .get(usize::from(v.buffer))
                .ok_or(Error::InvalidTarget)?;
            if !(1..=4).contains(&v.components) {
                return Err(Error::InvalidTarget);
            }
            let stop = v
                .offset
                .checked_add(u32::from(v.components) * 4)
                .ok_or(Error::InvalidStride)?;
            if !v.offset.is_multiple_of(4)
                || stop > stream.stride
                || u64::from(v.offset) + (stream.gpu & 63) > i32::MAX as u64
            {
                return Err(Error::InvalidStride);
            }
            if self.varyings[..i].iter().any(|other| {
                other.buffer == v.buffer
                    && other.offset < stop
                    && v.offset < other.offset + u32::from(other.components) * 4
            }) {
                return Err(Error::Overlap);
            }
        }
        Ok(())
    }

    pub fn encode(&self, job_gpu: u64) -> Result<[u8; JOB_BYTES], Error> {
        self.encode_linked(job_gpu, 1, 0)
    }

    /// Every slice starts r61 at zero and retains r62 as the zero
    /// instance. Input and output VAs already include the slice base.
    pub fn encode_linked(
        &self,
        job_gpu: u64,
        index: u16,
        next: u64,
    ) -> Result<[u8; JOB_BYTES], Error> {
        self.check(job_gpu, index, next)?;
        let mut b = [0; JOB_BYTES];
        word(
            &mut b,
            16,
            u32::from(index) << 16 | (JobType::Vertex as u32) << 1 | 1,
        );
        word(&mut b, 20, u32::from(index - 1));
        double(&mut b, 24, next);
        // Non-instanced VERTEX grid (1, vertices, 1). Group Z begins
        // beyond bit 31. The v7 task split is 5 for vertex work.
        word(&mut b, 32, self.vertices - 1);
        word(&mut b, 36, 32 << 22 | 2 << 28);
        word(&mut b, 40, 5 << 26);
        word(&mut b, 64, 3);
        for (field, at) in [
            (120, RSD),
            (128, INPUT),
            (136, ATTRIBUTES),
            (144, OUTPUT),
            (152, VARYINGS),
            (176, TLS),
        ] {
            double(&mut b, field, job_gpu + at as u64);
        }
        if !self.push.is_empty() {
            double(&mut b, 112, job_gpu + PUSH as u64);
        }
        for (i, &value) in self.push.iter().enumerate() {
            word(&mut b, PUSH + i * 4, value);
        }
        double(&mut b, RSD, self.code);
        word(
            &mut b,
            RSD + 12,
            u32::from(self.attributes) | (self.varyings.len() as u32) << 16,
        );
        word(&mut b, RSD + 16, 2 << 12);
        word(
            &mut b,
            RSD + 48,
            3 << 13 | (self.push.len() as u32 / 2) << 15,
        );
        word(&mut b, TLS + 4, 31);

        let stride = u32::from(self.attributes) * 16;
        double(&mut b, INPUT, self.input | 1);
        word(&mut b, INPUT + 8, stride);
        word(&mut b, INPUT + 12, self.vertices * stride);
        for i in 0..usize::from(self.attributes) {
            word(&mut b, ATTRIBUTES + 8 * i, (191 << 22) | (1 << 9));
            word(&mut b, ATTRIBUTES + 8 * i + 4, (16 * i) as u32);
        }
        // Each buffer table includes a trailing zero descriptor. Never
        // extend the final record into padding beyond its declared stride.
        for (i, s) in self.streams.iter().enumerate() {
            let at = OUTPUT + 16 * i;
            double(&mut b, at, (s.gpu & !63) | 1);
            word(&mut b, at + 8, s.stride);
            word(
                &mut b,
                at + 12,
                (s.gpu & 63) as u32 + self.vertices * s.stride,
            );
        }
        for (i, v) in self.varyings.iter().enumerate() {
            // V7 generic R32F/RG32F/RGB32F/RGBA32F. RGB1 is the
            // component order for the short formats. Offset-enable is
            // clear for varyings and the signed byte offset stays live.
            let fmt = 159 + 8 * u32::from(v.components);
            let order = if v.components == 4 { 0 } else { 16 };
            let stream = self.streams[usize::from(v.buffer)];
            word(
                &mut b,
                VARYINGS + 8 * i,
                fmt << 22 | order << 10 | u32::from(v.buffer),
            );
            word(
                &mut b,
                VARYINGS + 8 * i + 4,
                (stream.gpu & 63) as u32 + v.offset,
            );
        }
        Ok(b)
    }
    pub fn validate(&self, job_gpu: u64, b: &[u8]) -> Result<(), Error> {
        self.validate_linked(job_gpu, 1, 0, b)
    }
    /// Compare all fresh bytes, including the job status fields, table
    /// terminators and padding, with the expected allocation bindings.
    pub fn validate_linked(
        &self,
        job_gpu: u64,
        index: u16,
        next: u64,
        b: &[u8],
    ) -> Result<(), Error> {
        let expected = self.encode_linked(job_gpu, index, next)?;
        if b.len() < JOB_BYTES {
            return Err(Error::Truncated);
        }
        if b != expected {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }
}
