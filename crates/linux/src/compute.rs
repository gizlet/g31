//! Submit a scalar compute kernel with separate executable storage. Cache
//! identity, uniforms and code are never keyed by a recycled GPU address.
use crate::{Buffer, Device, Fence, MemoryKind, Stage, invalid, probe};
use g31_bifrost::{JobHeader, JobType};
use g31_compiler::{COMPUTE_BYTES, ScalarKernel};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::{io, time::Duration};

fn graph(
    job: Mapping,
    code: Mapping,
    target: Mapping,
    code_bytes: u64,
    image: &[u8; COMPUTE_BYTES],
) -> io::Result<(AddressSpace, Chain)> {
    let header = JobHeader::decode(image).map_err(io::Error::other)?;
    if header.kind != JobType::Compute || !probe::fresh(header) || header.next != 0 {
        return Err(invalid("expected one fresh scalar compute job"));
    }
    code.executable(0, code_bytes).map_err(io::Error::other)?;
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
    chain.reference(uniforms, Address::new(result, 0, 4), field(320));
    Ok((space, chain))
}

impl Device {
    fn compute_job(
        &self,
        kernel: &ScalarKernel,
        inputs: &[u32],
        dst: &Buffer,
        deps: &[&Fence],
    ) -> io::Result<(Buffer, Fence)> {
        let job = self.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let len = kernel
            .code()
            .len()
            .try_into()
            .map_err(|_| invalid("executable too large"))?;
        let code = self.allocate(len, MemoryKind::Code)?;
        let image = kernel
            .job(job.gpu_va(), code.gpu_va(), dst.gpu_va(), inputs)
            .map_err(io::Error::other)?;
        let (space, chain) = graph(
            job.mapping(),
            code.mapping(),
            dst.mapping(),
            len.into(),
            &image,
        )?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        code.write(0, kernel.code())?;
        job.write(0, &image)?;
        let fence = self.submit(&checked, &[&job, &code, dst], deps, Stage::VertexTiler)?;
        Ok((job, fence))
    }

    pub fn dispatch_scalar(
        &self,
        kernel: &ScalarKernel,
        inputs: &[u32],
        dst: &Buffer,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        self.compute_job(kernel, inputs, dst, deps).map(|(_, f)| f)
    }

    pub fn probe_compute(&self, timeout: Duration) -> io::Result<u32> {
        let kernel = g31_compiler::probe_kernel().map_err(io::Error::other)?;
        let dst = self.allocate(64, MemoryKind::Data)?;
        dst.write(0, &[0x3c; 64])?;
        let inputs = [91u32, 37, 12];
        let (job, fence) = self.compute_job(&kernel, &inputs, &dst, &[])?;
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
        let make = |bytes: &[u8; COMPUTE_BYTES]| {
            graph(job, code, dst, kernel.code().len() as u64, bytes).unwrap()
        };
        let (space, chain) = make(&image);
        assert_eq!(space.check(&chain).unwrap().handles(), &[6, 10, 50]);
        for offset in [112, 120, 176, 192, 320] {
            let mut wrong = image;
            wrong[offset] ^= 16;
            let (space, chain) = make(&wrong);
            assert!(space.check(&chain).is_err());
        }
        for offset in [0, 4, 8] {
            let mut stale = image;
            stale[offset] ^= 1;
            assert!(graph(job, code, dst, kernel.code().len() as u64, &stale).is_err());
        }
    }
}
