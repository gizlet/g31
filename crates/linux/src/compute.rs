//! Submit a scalar or X-indexed kernel with separate executable storage. Cache
//! identity, uniforms and code are never keyed by a recycled GPU address.
use crate::{Buffer, Device, Fence, MemoryKind, invalid, probe};
use g31_bifrost::{Dispatch1D, JobHeader, JobType};
use g31_compiler::{COMPUTE_BYTES, ScalarKernel};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::{io, time::Duration};

fn output_span(
    kernel: &ScalarKernel,
    grid: Option<Dispatch1D>,
    offset: u64,
    size: u64,
) -> io::Result<u64> {
    let bytes = grid.map_or(4, Dispatch1D::output_bytes);
    if kernel.indexed() != grid.is_some()
        || !offset.is_multiple_of(4)
        || offset.checked_add(bytes).is_none_or(|end| end > size)
    {
        return Err(invalid("incompatible compute output shape or span"));
    }
    Ok(bytes)
}

fn graph(
    job: Mapping,
    code: Mapping,
    target: Mapping,
    kernel: &ScalarKernel,
    grid: Option<Dispatch1D>,
    offset: u64,
    image: &[u8; COMPUTE_BYTES],
) -> io::Result<(AddressSpace, Chain)> {
    let header = JobHeader::decode(image).map_err(io::Error::other)?;
    if header.kind != JobType::Compute
        || !probe::fresh(header)
        || header.next != 0
        || header.index != 1
        || !header.barrier
        || header.dependencies != [0, 0]
    {
        return Err(invalid("expected one fresh scalar compute job"));
    }
    let bytes = output_span(kernel, grid, offset, target.size)?;
    let code_bytes = kernel.code().len() as u64;
    code.executable(0, code_bytes).map_err(io::Error::other)?;
    if job.handle == code.handle || target.handle == job.handle || target.handle == code.handle {
        return Err(invalid(
            "compute control and output allocations must be distinct",
        ));
    }
    let word = |i: usize| u32::from_le_bytes(image[i..i + 4].try_into().unwrap());
    let (groups, local) = grid.map_or((1, 1), Dispatch1D::dimensions);
    let x = local.next_power_of_two().ilog2();
    let y = x + groups.next_power_of_two().ilog2();
    let stats = kernel.stats();
    let pairs = 1 + u32::from(stats.input_words + stats.literal_words).div_ceil(2);
    let preload = (pairs << 15) | (u32::from(kernel.indexed()) << 12);
    // A correct pointer with a corrupt grid would still escape its BO.
    // Check the packed shape and selector bits against the launch contract.
    if word(32) != ((local - 1) | ((groups - 1) << x))
        || word(36) != (x | (x << 5) | (x << 10) | (y << 16) | (y << 22) | (x << 28))
        || word(40) != ((local.ilog2() + 3) << 26)
        || word(64) != 3
        || word(208) != 0x2000
        || word(240) != preload
        || word(260) != 31
    {
        return Err(invalid("invalid packed compute dimensions or preloads"));
    }
    let mut space = AddressSpace::new(job.file);
    let descriptor = space.insert(job).map_err(io::Error::other)?;
    let executable = space.insert(code).map_err(io::Error::other)?;
    let result = space.insert(target).map_err(io::Error::other)?;
    let root = Address::new(descriptor, 0, 192);
    let rsd = Address::new(descriptor, 192, 64);
    let tls = Address::new(descriptor, 256, 32);
    let uniforms = Address::new(descriptor, 320, 256);
    let field = |i: usize| u64::from_le_bytes(image[i..i + 8].try_into().unwrap());
    let mut chain = Chain::new(root);
    chain.reference(root, uniforms, field(112));
    chain.reference(root, rsd, field(120));
    chain.reference(root, tls, field(176));
    chain.reference(rsd, Address::new(executable, 0, code_bytes), field(192));
    chain.reference(uniforms, Address::new(result, offset, bytes), field(320));
    Ok((space, chain))
}

impl Device {
    /// Read one UBO word when the queue reaches a dispatch, not when it
    /// records the descriptor. Buffer::read holds the image read lease,
    /// waits for preceding GPU access and performs native cache maintenance.
    pub fn read_uniform(&self, buffer: &Buffer, offset: u64) -> io::Result<u32> {
        if self.is_lost()
            || self.id() != buffer.file_id()
            || !buffer.transfer_data()
            || !offset.is_multiple_of(4)
            || offset.checked_add(4).is_none_or(|end| end > buffer.size())
        {
            return Err(invalid("invalid uniform word or backing allocation"));
        }
        let mut bytes = [0; 4];
        buffer.read(offset, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn compute_job(
        &self,
        kernel: &ScalarKernel,
        inputs: &[u32],
        dst: &Buffer,
        offset: u64,
        grid: Option<Dispatch1D>,
        deps: &[&Fence],
    ) -> io::Result<(Buffer, Fence)> {
        if dst.file_id() != self.id()
            || !dst.transfer_data()
            || inputs.len() != usize::from(kernel.stats().input_words)
        {
            return Err(invalid("bad scalar compute destination"));
        }
        output_span(kernel, grid, offset, dst.size())?;
        let job = self.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let len = kernel
            .code()
            .len()
            .try_into()
            .map_err(|_| invalid("executable too large"))?;
        let code = self.allocate(len, MemoryKind::Code)?;
        let base = dst
            .gpu_va()
            .checked_add(offset)
            .ok_or_else(|| invalid("invalid compute offset"))?;
        let image = if let Some(grid) = grid {
            let (groups, local) = grid.dimensions();
            kernel.job_1d(job.gpu_va(), code.gpu_va(), base, inputs, groups, local)
        } else {
            kernel.job(job.gpu_va(), code.gpu_va(), base, inputs)
        }
        .map_err(io::Error::other)?;
        let (space, chain) = graph(
            job.mapping(),
            code.mapping(),
            dst.mapping(),
            kernel,
            grid,
            offset,
            &image,
        )?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        code.write(0, kernel.code())?;
        job.write(0, &image)?;
        // The retirement queue owns separate executable and descriptor BOs
        // and an exclusive output lease until the actual JS1 completion.
        let fence = self.submit_transfer(&checked, &job, &code, dst, None, deps)?;
        Ok((job, fence))
    }

    pub fn dispatch_scalar(
        &self,
        kernel: &ScalarKernel,
        inputs: &[u32],
        dst: &Buffer,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        self.dispatch_scalar_at(kernel, inputs, dst, 0, deps)
    }

    pub fn dispatch_scalar_at(
        &self,
        kernel: &ScalarKernel,
        inputs: &[u32],
        dst: &Buffer,
        offset: u64,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        self.compute_job(kernel, inputs, dst, offset, None, deps)
            .map(|(_, f)| f)
    }

    /// Write one word per invocation in global X order. Groups and local
    /// sizes are launch parameters; all other dimensions are fixed at one.
    #[allow(
        clippy::too_many_arguments,
        reason = "The scalar dispatch contract plus explicit group count and local size"
    )]
    pub fn dispatch_1d_at(
        &self,
        kernel: &ScalarKernel,
        inputs: &[u32],
        dst: &Buffer,
        offset: u64,
        groups_x: u32,
        local_size_x: u32,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        let grid = Dispatch1D::new(groups_x, local_size_x)
            .map_err(|_| invalid("unsupported X dispatch dimensions"))?;
        self.compute_job(kernel, inputs, dst, offset, Some(grid), deps)
            .map(|(_, f)| f)
    }

    pub fn probe_compute(&self, timeout: Duration) -> io::Result<u32> {
        let kernel = g31_compiler::probe_kernel().map_err(io::Error::other)?;
        let dst = self.allocate(64, MemoryKind::Data)?;
        dst.write(0, &[0x3c; 64])?;
        let inputs = [91u32, 37, 12];
        let (job, fence) = self.compute_job(&kernel, &inputs, &dst, 0, None, &[])?;
        fence.wait(timeout)?;
        probe::completed(&job)?;
        let mut bytes = [0; 64];
        dst.read(0, &mut bytes)?;
        let result = u32::from_le_bytes(*bytes.first_chunk().unwrap());
        if result != inputs[0].wrapping_mul(inputs[1]).wrapping_add(inputs[2])
            || bytes[4..] != [0x3c; 60]
        {
            return Err(io::Error::other(format!(
                "G31 scalar compute readback failed at {result:#x}"
            )));
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_word_checks_the_exact_bo_tail_and_rejects_in_flight_or_failed_writes() {
        use crate::submit::faults;
        use std::io::ErrorKind;
        let d = faults::fixture();
        let other = faults::fixture();
        let buffer = Buffer::retirement_fixture(&d);
        // Guard even the valid spans with a producer. Nonblocking read
        // acquisition must fail before the inert test fd could be used.
        let producer = buffer.begin_image_write(None).unwrap();
        let kind = |d: &Device, at| d.read_uniform(&buffer, at).unwrap_err().kind();
        for at in [0, 4, 324, 572, buffer.size() - 4] {
            assert_eq!(kind(&d, at), ErrorKind::WouldBlock);
        }
        for bad in [1, 2, buffer.size() - 1, buffer.size(), u64::MAX - 3] {
            assert_eq!(kind(&d, bad), ErrorKind::InvalidInput);
        }
        assert_eq!(kind(&other, 0), ErrorKind::InvalidInput);
        producer.complete();
        drop(buffer.image_read().unwrap());
        drop(buffer.begin_image_write(None).unwrap());
        assert_eq!(kind(&d, 0), ErrorKind::InvalidInput);
    }

    #[test]
    fn graph_covers_every_index_and_isolates_allocation_generations() {
        use g31_compiler::{Expr::*, compile_indexed};
        let kernel = compile_indexed(&[GlobalInvocationX, IMul(0, 0)], 1).unwrap();
        let job = Mapping {
            file: 31,
            handle: 5,
            generation: 19,
            gpu_va: 0x0200_0000,
            size: 4096,
            reservation: 2,
            bda: false,
        };
        let code = Mapping {
            handle: 6,
            generation: 20,
            gpu_va: 0x0300_0000,
            reservation: 3,
            ..job
        };
        let offset = 64;
        let dst = Mapping {
            handle: 1,
            generation: 21,
            gpu_va: 0x0400_0000,
            reservation: 4,
            size: offset + 4 * 37 * 19,
            ..job
        };
        let grid = Dispatch1D::new(19, 37).unwrap();
        let image = kernel
            .job_1d(job.gpu_va, code.gpu_va, dst.gpu_va + offset, &[], 19, 37)
            .unwrap();
        let valid = |job, code, dst, g, at, bytes: &[u8; COMPUTE_BYTES]| {
            graph(job, code, dst, &kernel, g, at, bytes).is_ok_and(|(s, c)| s.check(&c).is_ok())
        };
        let (mut space, chain) =
            graph(job, code, dst, &kernel, Some(grid), offset, &image).unwrap();
        assert_eq!(space.check(&chain).unwrap().handles(), &[1, 5, 6]);
        space.remove(dst.bo()).unwrap();
        space
            .insert(Mapping {
                generation: dst.generation + 1,
                ..dst
            })
            .unwrap();
        assert!(space.check(&chain).is_err());
        for bad in [
            Mapping { file: 8, ..dst },
            Mapping {
                size: dst.size - 1,
                ..dst
            },
            Mapping {
                gpu_va: dst.gpu_va + 64,
                ..dst
            },
            Mapping {
                handle: job.handle,
                ..dst
            },
            Mapping {
                handle: code.handle,
                ..dst
            },
            Mapping {
                gpu_va: code.gpu_va,
                ..dst
            },
        ] {
            assert!(!valid(job, code, bad, Some(grid), offset, &image));
        }
        for index in [
            0, 4, 8, 16, 17, 18, 20, 24, 32, 36, 37, 38, 39, 40, 64, 112, 120, 176, 192, 208, 240,
            241, 260, 320, 324,
        ] {
            let mut wrong = image;
            wrong[index] ^= 1;
            assert!(
                !valid(job, code, dst, Some(grid), offset, &wrong),
                "offset {index}"
            );
        }
        for at in [0, offset + 1, offset + 4, u64::MAX - 3] {
            assert!(!valid(job, code, dst, Some(grid), at, &image));
        }
        // Even a permutation with the same number of invocations must
        // match the encoded local dimensions.
        assert!(!valid(
            job,
            code,
            dst,
            Some(Dispatch1D::new(37, 19).unwrap()),
            offset,
            &image
        ));
        assert!(!valid(job, code, dst, None, offset, &image));
        assert!(!valid(
            Mapping { size: 575, ..job },
            code,
            dst,
            Some(grid),
            offset,
            &image
        ));
        assert!(!valid(
            job,
            Mapping { size: 128, ..code },
            dst,
            Some(grid),
            offset,
            &image
        ));
        assert!(valid(job, code, dst, Some(grid), offset, &image));
    }

    #[test]
    fn scalar_kernel_cannot_alias_multiple_invocations_to_one_word() {
        let scalar = g31_compiler::probe_kernel().unwrap();
        assert_eq!(output_span(&scalar, None, 60, 64).unwrap(), 4);
        for size in [1, 7, 64] {
            let grid = Dispatch1D::new(2, size).unwrap();
            assert!(output_span(&scalar, Some(grid), 0, 4096).is_err());
        }
    }

    #[test]
    fn all_compute_address_fields_participate_in_validation() {
        let job = Mapping {
            file: 1,
            handle: 50,
            generation: 1,
            gpu_va: 0x2000000,
            size: 4096,
            reservation: 1,
            bda: false,
        };
        let code = Mapping {
            handle: 6,
            gpu_va: 0x2100000,
            ..job
        };
        let dst = Mapping {
            handle: 10,
            gpu_va: 0x2200000,
            ..job
        };
        let kernel = g31_compiler::probe_kernel().unwrap();
        let image = kernel
            .job(job.gpu_va, code.gpu_va, dst.gpu_va, &[91, 37, 12])
            .unwrap();
        let make =
            |bytes: &[u8; COMPUTE_BYTES]| graph(job, code, dst, &kernel, None, 0, bytes).unwrap();
        let (space, chain) = make(&image);
        assert_eq!(space.check(&chain).unwrap().handles(), &[6, 10, 50]);
        let at_end = kernel
            .job(job.gpu_va, code.gpu_va, dst.gpu_va + 4092, &[91, 37, 12])
            .unwrap();
        let (space, chain) = graph(job, code, dst, &kernel, None, 4092, &at_end).unwrap();
        assert!(space.check(&chain).is_ok());
        for offset in [4093, 4096, u64::MAX] {
            assert!(graph(job, code, dst, &kernel, None, offset, &at_end).is_err());
        }
        let (space, chain) = graph(job, code, dst, &kernel, None, 0, &at_end).unwrap();
        assert!(space.check(&chain).is_err());
        for offset in [112, 120, 176, 192, 320] {
            let mut wrong = image;
            wrong[offset] ^= 16;
            let (space, chain) = make(&wrong);
            assert!(space.check(&chain).is_err());
        }
        for offset in [0, 4, 8] {
            let mut stale = image;
            stale[offset] ^= 1;
            assert!(graph(job, code, dst, &kernel, None, 0, &stale).is_err());
        }
    }
}
