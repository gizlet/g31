//! Chained 2D JS1 compute 2x2 box-filter mipmap downsampler.
//!
//! All five format kernels (`R8`, `RG8`, `RGB565`, `RGBA8`, `SRGB8_ALPHA8`) live
//! in one cached executable BO on `Device`. Multiple mip levels (and multiple
//! independent textures) are encoded into one contiguous job-chain BO and
//! submitted with a single JS1 ioctl.

use crate::{Buffer, Device, Fence, ImageWrite, MemoryKind, invalid, unsupported};
use g31_bifrost::{
    COMPUTE_BYTES,
    mip::{KERNEL_COUNT, MipCodePack, MipDesc, MipFormat, encode_mip_chain},
};
use std::io;

#[derive(Clone, Copy, Debug)]
pub struct MipStep<'a> {
    pub src: &'a Buffer,
    pub src_offset: u64,
    pub src_stride: u32,
    pub dst: &'a Buffer,
    pub dst_offset: u64,
    pub dst_stride: u32,
    pub dst_size: [u32; 2],
    pub format: MipFormat,
    /// When true, this compute job waits on the immediately preceding step
    /// (`index = i`) in the same JS1 job chain (e.g., level k -> level k+1).
    pub dep_prev: bool,
}

impl Device {
    fn mip_code_pack(&self) -> io::Result<(Buffer, [u32; KERNEL_COUNT], usize)> {
        let mut guard = self.0.mip_code.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((bo, offsets, len)) = guard.as_ref() {
            return Ok((bo.clone(), *offsets, *len));
        }
        let pack = MipCodePack::build();
        let len = pack.bytes.len();
        let bo = self.allocate(len as u32, MemoryKind::Code)?;
        bo.write(0, &pack.bytes)?;
        *guard = Some((bo.clone(), pack.offsets, len));
        Ok((bo, pack.offsets, len))
    }

    /// Downsample one or more linear 2x2 mip steps in a single chained JS1
    /// compute submission. Caller retains any leases passed in `owned_writes`;
    /// distinct read-only sources acquire `image_read_after(deps)`, and
    /// unowned destinations acquire `begin_image_write(None)`.
    pub fn downsample_mips(
        &self,
        steps: &[MipStep<'_>],
        deps: &[&Fence],
        owned_writes: &[ImageWrite],
    ) -> io::Result<Fence> {
        if steps.is_empty() {
            return Err(invalid("empty mip downsample chain"));
        }
        if crate::triangle::batch::strict_audit() || self.1.trace.is_some() {
            return Err(unsupported(
                "compute mip chain bypassed under strict audit/trace",
            ));
        }
        let count = steps.len();
        if count > u16::MAX as usize {
            return Err(invalid("too many mip steps"));
        }
        let mut descs = Vec::with_capacity(count);
        let mut writers: Vec<&Buffer> = Vec::with_capacity(count);
        let mut readers: Vec<&Buffer> = Vec::with_capacity(count);
        for step in steps {
            if step.src.file_id() != self.id()
                || step.dst.file_id() != self.id()
                || !step.src.transfer_data()
                || !step.dst.transfer_data()
                || step.src.is_afbc()
                || step.dst.is_afbc()
            {
                return Err(invalid("invalid mip downsample buffer"));
            }
            let src_m = step.src.mapping();
            let dst_m = step.dst.mapping();
            let desc = MipDesc {
                src: src_m
                    .gpu_va
                    .checked_add(step.src_offset)
                    .ok_or_else(|| invalid("mip src VA overflow"))?,
                src_stride: step.src_stride,
                dst: dst_m
                    .gpu_va
                    .checked_add(step.dst_offset)
                    .ok_or_else(|| invalid("mip dst VA overflow"))?,
                dst_stride: step.dst_stride,
                dst_size: step.dst_size,
                format: step.format,
                dep_prev: step.dep_prev,
            };
            let sbytes = desc.src_bytes().map_err(io::Error::other)?;
            let dbytes = desc.dst_bytes().map_err(io::Error::other)?;
            if step
                .src_offset
                .checked_add(sbytes)
                .is_none_or(|e| e > src_m.size)
                || step
                    .dst_offset
                    .checked_add(dbytes)
                    .is_none_or(|e| e > dst_m.size)
            {
                return Err(invalid("mip downsample outside buffer bounds"));
            }
            descs.push(desc);
            if !writers.iter().any(|b| b.handle() == step.dst.handle()) {
                writers.push(step.dst);
            }
            if !readers.iter().any(|b| b.handle() == step.src.handle()) {
                readers.push(step.src);
            }
        }

        let (code, offsets, code_len) = self.mip_code_pack()?;
        let job_bytes = (count * COMPUTE_BYTES) as u32;
        let job = match self
            .1
            .pool
            .as_ref()
            .and_then(|p| p.take_data_buffer(self, job_bytes))
        {
            Some(bo) => bo,
            None => self.allocate(job_bytes, MemoryKind::Data)?,
        };
        if count <= 16 {
            let mut stack = [[0u8; COMPUTE_BYTES]; 16];
            let slice = &mut stack[..count];
            encode_mip_chain(
                &descs,
                job.gpu_va(),
                code.gpu_va(),
                &offsets,
                code_len,
                slice,
            )
            .map_err(io::Error::other)?;
            job.write(0, slice.as_flattened())?;
        } else {
            let mut image = vec![[0u8; COMPUTE_BYTES]; count];
            encode_mip_chain(
                &descs,
                job.gpu_va(),
                code.gpu_va(),
                &offsets,
                code_len,
                &mut image,
            )
            .map_err(io::Error::other)?;
            job.write(0, image.as_flattened())?;
        }

        let fence = self.submit_compute_batch_fast(
            job.gpu_va(),
            (&[], vec![job.clone(), code]),
            &writers,
            crate::submit::Readers {
                images: &readers,
                beside_others: false,
            },
            owned_writes,
            deps,
        )?;
        if let Some(pool) = self.1.pool.as_ref() {
            pool.retire_data_buffer(job, &fence);
        }
        Ok(fence)
    }
}
