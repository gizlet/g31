//! Bifrost v7 buffer textures. Use the FS attribute table, not a 2D
//! texture or a sampler descriptor. Pack the 1D buffer and prefetch
//! terminator before the 8-byte attribute record.
use crate::{
    Error, double, end,
    triangle::{FS, FS_PUSH, GEOMETRY_BYTES, TILER_JOB},
    word,
};

pub const MAX_TEXELS: u32 = 65536;
pub const DESCRIPTOR_BYTES: usize = 40;
const BUFFERS: usize = TILER_JOB + 192;
const ATTRIBUTES: usize = TILER_JOB + 200;

/// Register class produced by LEA_ATTR_IMM.auto and LD_CVT.v4.
/// Keep signed and unsigned integer channels in their original domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Class {
    Float,
    Sint,
    Uint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    R8Unorm,
    Rg8Unorm,
    Rgba8Unorm,
    R16Unorm,
    Rg16Unorm,
    Rgba16Unorm,
    R16Float,
    Rg16Float,
    Rgba16Float,
    R32Float,
    Rg32Float,
    Rgb32Float,
    Rgba32Float,
    R8Sint,
    Rg8Sint,
    Rgba8Sint,
    R16Sint,
    Rg16Sint,
    Rgba16Sint,
    R32Sint,
    Rg32Sint,
    Rgb32Sint,
    Rgba32Sint,
    R8Uint,
    Rg8Uint,
    Rgba8Uint,
    R16Uint,
    Rg16Uint,
    Rgba16Uint,
    R32Uint,
    Rg32Uint,
    Rgb32Uint,
    Rgba32Uint,
}
impl Format {
    /// Byte distance between consecutive texels. RGB32 has no alpha padding.
    pub const fn stride(self) -> u32 {
        self.encode().0
    }

    pub const fn class(self) -> Class {
        self.encode().2
    }

    /// The number of the format and the order of its channels.
    pub(crate) const fn pixel(self) -> (u32, u32) {
        let word = self.encode().1;
        (word >> 22, word >> 10 & 0xfff)
    }

    const fn encode(self) -> (u32, u32, Class) {
        // Mesa 26.2.8 pan_format.c and v7.xml. The 1D attribute uses
        // RGB1 for R001, RG01 and RGB1. Missing color lanes read zero.
        const RGB1: u32 = 16;
        const RGBA: u32 = 0;
        // V7's RGB1 swizzle inserts a one of the native register class.
        // Only the full four-lane formats load alpha from memory.
        let (stride, format, order, class) = match self {
            Self::R8Unorm => (1, 163, RGB1, Class::Float),
            Self::Rg8Unorm => (2, 171, RGB1, Class::Float),
            Self::Rgba8Unorm => (4, 187, RGBA, Class::Float),
            Self::R16Unorm => (2, 164, RGB1, Class::Float),
            Self::Rg16Unorm => (4, 172, RGB1, Class::Float),
            Self::Rgba16Unorm => (8, 188, RGBA, Class::Float),
            Self::R16Float => (2, 199, RGB1, Class::Float),
            Self::Rg16Float => (4, 207, RGB1, Class::Float),
            Self::Rgba16Float => (8, 223, RGBA, Class::Float),
            Self::R32Float => (4, 167, RGB1, Class::Float),
            Self::Rg32Float => (8, 175, RGB1, Class::Float),
            Self::Rgb32Float => (12, 183, RGB1, Class::Float),
            Self::Rgba32Float => (16, 191, RGBA, Class::Float),
            Self::R8Sint => (1, 195, RGB1, Class::Sint),
            Self::Rg8Sint => (2, 203, RGB1, Class::Sint),
            Self::Rgba8Sint => (4, 219, RGBA, Class::Sint),
            Self::R16Sint => (2, 196, RGB1, Class::Sint),
            Self::Rg16Sint => (4, 204, RGB1, Class::Sint),
            Self::Rgba16Sint => (8, 220, RGBA, Class::Sint),
            Self::R32Sint => (4, 197, RGB1, Class::Sint),
            Self::Rg32Sint => (8, 205, RGB1, Class::Sint),
            Self::Rgb32Sint => (12, 213, RGB1, Class::Sint),
            Self::Rgba32Sint => (16, 221, RGBA, Class::Sint),
            Self::R8Uint => (1, 131, RGB1, Class::Uint),
            Self::Rg8Uint => (2, 139, RGB1, Class::Uint),
            Self::Rgba8Uint => (4, 155, RGBA, Class::Uint),
            Self::R16Uint => (2, 132, RGB1, Class::Uint),
            Self::Rg16Uint => (4, 140, RGB1, Class::Uint),
            Self::Rgba16Uint => (8, 156, RGBA, Class::Uint),
            Self::R32Uint => (4, 133, RGB1, Class::Uint),
            Self::Rg32Uint => (8, 141, RGB1, Class::Uint),
            Self::Rgb32Uint => (12, 149, RGB1, Class::Uint),
            Self::Rgba32Uint => (16, 157, RGBA, Class::Uint),
        };
        (stride, format << 22 | order << 10, class)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct View {
    pub gpu: u64,
    pub bytes: u64,
    pub offset: u64,
    pub size: u64,
    pub format: Format,
}
#[derive(Debug)]
pub struct Prepared {
    format: Format,
    table: u64,
    texels: u32,
    data: u64,
    size: u32,
    descriptor: [u8; DESCRIPTOR_BYTES],
}

impl View {
    pub fn prepare(self, table: u64) -> Result<Prepared, Error> {
        let bound = end(self.gpu, self.bytes, 64)?;
        let stop = end(table, DESCRIPTOR_BYTES as u64, 32)?;
        if self.gpu < stop && table < bound {
            return Err(Error::Overlap);
        }
        let data = self
            .gpu
            .checked_add(self.offset)
            .ok_or(Error::InvalidAddress)?;
        if end(data, self.size, 64)? > bound {
            return Err(Error::InvalidAddress);
        }
        let (stride, format, _) = self.format.encode();
        let texels = (self.size / u64::from(stride)).min(u64::from(MAX_TEXELS)) as u32;
        if texels == 0 {
            return Err(Error::InvalidExtent);
        }
        let size = texels * stride;
        let mut descriptor = [0; DESCRIPTOR_BYTES];
        double(&mut descriptor, 0, data | 1);
        word(&mut descriptor, 8, stride);
        word(&mut descriptor, 12, size);
        word(&mut descriptor, 32, format);
        Ok(Prepared {
            format: self.format,
            table,
            texels,
            data,
            size,
            descriptor,
        })
    }
}
impl Prepared {
    pub const fn format(&self) -> Format {
        self.format
    }
    pub const fn class(&self) -> Class {
        self.format.class()
    }
    pub fn texels(&self) -> u32 {
        self.texels
    }
    pub fn descriptor(&self) -> &[u8; DESCRIPTOR_BYTES] {
        &self.descriptor
    }
    pub fn data(&self) -> (u64, u32) {
        (self.data, self.size)
    }
    fn check_count(&self, job: &[u8; GEOMETRY_BYTES], gpu: u64, slot: u8) -> Result<(), Error> {
        let stop = end(gpu, GEOMETRY_BYTES as u64, 64)?;
        for (base, len) in [
            (self.table, DESCRIPTOR_BYTES as u64),
            (self.data, u64::from(self.size)),
        ] {
            if base < stop && gpu < base + len {
                return Err(Error::Overlap);
            }
        }
        let pairs = (u32::from_le_bytes(job[FS + 48..FS + 52].try_into().unwrap()) >> 15) & 127;
        let at = FS_PUSH + 4 * usize::from(slot);
        if pairs > 32
            || u32::from(slot) >= 2 * pairs
            || job[TILER_JOB + 176..TILER_JOB + 184] != (gpu + FS_PUSH as u64).to_le_bytes()
            || job[at..at + 4] != self.texels.to_le_bytes()
        {
            return Err(Error::InvalidUniform);
        }
        Ok(())
    }
    pub fn bind(&self, job: &mut [u8; GEOMETRY_BYTES], gpu: u64, slot: u8) -> Result<(), Error> {
        self.check_count(job, gpu, slot)?;
        if job[BUFFERS..ATTRIBUTES + 8] != [0; 16]
            || job[FS + 8..FS + 14] != [0; 6]
            || job[TILER_JOB + 160..TILER_JOB + 176] != [0; 16]
        {
            return Err(Error::InvalidJob);
        }
        double(job, BUFFERS, self.table);
        double(job, ATTRIBUTES, self.table + 32);
        job[FS + 12..FS + 14].copy_from_slice(&1u16.to_le_bytes());
        Ok(())
    }
    pub fn validate(
        &self,
        job: &[u8; GEOMETRY_BYTES],
        gpu: u64,
        slot: u8,
        table: &[u8],
    ) -> Result<(), Error> {
        self.check_count(job, gpu, slot)?;
        if table != self.descriptor
            || job[BUFFERS..BUFFERS + 8] != self.table.to_le_bytes()
            || job[ATTRIBUTES..ATTRIBUTES + 8] != (self.table + 32).to_le_bytes()
            || job[FS + 8..FS + 14] != [0, 0, 0, 0, 1, 0]
            || job[TILER_JOB + 160..TILER_JOB + 176] != [0; 16]
        {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }
}
