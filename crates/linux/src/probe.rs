//! Hardware probes submit real v7 descriptors. Always inspect a nonempty
//! readback and the job header, even if the sync_file reported success.
use super::{Buffer, Device, Fence, MemoryKind, Stage, invalid};
use g31_bifrost::{
    CLEAR_BYTES, ClearRgba8, JobHeader, WriteJob, WriteValue, encode_clear_rgba8,
    encode_write_value,
};
use g31_execution::{Address, AddressSpace, Chain, Mapping};
use std::{io, time::Duration};

pub(super) fn fresh(header: JobHeader) -> bool {
    header.exception_status == 0 && header.first_incomplete_task == 0 && header.fault_pointer == 0
}
pub(super) fn address_graph(
    job: Mapping,
    dst: Mapping,
    encoded: &[u8],
    stage: Stage,
) -> io::Result<(AddressSpace, Chain)> {
    let mut space = AddressSpace::new(job.file);
    let root_bo = space.insert(job).map_err(io::Error::other)?;
    let out_bo = space.insert(dst).map_err(io::Error::other)?;
    let root = Address::new(root_bo, 0, 64);
    let mut chain = Chain::new(root);
    match stage {
        Stage::VertexTiler => {
            let desc = WriteJob::decode(encoded).map_err(io::Error::other)?;
            if !fresh(desc.header) {
                return Err(invalid("a job header must be fresh"));
            }
            let out = Address::new(out_bo, 0, desc.value.byte_len());
            chain.reference(root, out, desc.destination);
            chain.writes_timestamp = desc.value.needs_cycle_count();
            chain.cycle_count = desc.value.needs_cycle_count();
        }
        Stage::Fragment => {
            let desc = ClearRgba8::decode(job.gpu_va, encoded).map_err(io::Error::other)?;
            if !fresh(desc.header) {
                return Err(invalid("a job header must be fresh"));
            }
            let framebuffer = Address::new(root_bo, 64, 192);
            let samples = Address::new(root_bo, 256, 256);
            let out = Address::new(out_bo, 0, u64::from(desc.stride) * u64::from(desc.height));
            let field = |at: usize| u64::from_le_bytes(encoded[at..at + 8].try_into().unwrap());
            chain.reference(root, framebuffer, field(40) & !63);
            chain.reference(framebuffer, samples, field(80));
            chain.reference(framebuffer, out, desc.destination);
        }
    }
    Ok((space, chain))
}

pub(super) fn completed(job: &Buffer) -> io::Result<()> {
    let mut header = [0; 32];
    job.read(0, &mut header)?;
    let status = JobHeader::decode(&header)
        .map_err(io::Error::other)?
        .exception_status;
    if status != 1 {
        return Err(io::Error::other(format!(
            "Bifrost job exception status {status:#010x}"
        )));
    }
    Ok(())
}

impl Device {
    pub(super) fn issue(
        &self,
        job: &Buffer,
        dst: &Buffer,
        encoded: &[u8],
        stage: Stage,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        // This job takes no write lease. The caller may hold one that the next
        // pass with tile checksums uses too.
        dst.invalidate_crc();
        let (space, chain) = address_graph(job.mapping(), dst.mapping(), encoded, stage)?;
        let checked = space.check(&chain).map_err(io::Error::other)?;
        job.write(0, encoded)?;
        self.submit(&checked, &[job, dst], inputs, stage)
    }

    /// A freshly allocated, private JS1 submission. A timestamp write
    /// requests a cycle counter reference on that same SUBMIT.
    pub fn write_value(
        &self,
        dst: &Buffer,
        value: WriteValue,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        let job = self.allocate(64, MemoryKind::Data)?;
        let encoded = encode_write_value(dst.gpu_va(), value).map_err(io::Error::other)?;
        self.issue(&job, dst, &encoded, Stage::VertexTiler, inputs)
    }

    /// A one-target linear RGBA8 clear on JS0, asynchronous and device-local.
    pub fn clear_rgba8(
        &self,
        dst: &Buffer,
        size: [u32; 2],
        stride: u32,
        rgba: [u8; 4],
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        let job = self.allocate(CLEAR_BYTES as u32, MemoryKind::Data)?;
        let encoded =
            encode_clear_rgba8(job.gpu_va(), dst.gpu_va(), size[0], size[1], stride, rgba)
                .map_err(io::Error::other)?;
        self.issue(&job, dst, &encoded, Stage::Fragment, inputs)
    }

    pub fn probe_write_value(&self, timeout: Duration) -> io::Result<u64> {
        self.probe_memory(MemoryKind::Data, timeout)
    }

    /// A sentinel guards both sides of the native write-back or WC path.
    /// Bytes outside the addressed payload must remain unchanged.
    pub fn probe_memory(&self, kind: MemoryKind, timeout: Duration) -> io::Result<u64> {
        if !matches!(kind, MemoryKind::Data | MemoryKind::Cached) {
            return Err(invalid("probe requires a CPU-visible data allocation"));
        }
        const MAGIC: u64 = 0x4d61_6c69_4733_3121;
        let job = self.allocate(64, kind)?;
        let dst = self.allocate(64, kind)?;
        dst.write(0, &[0x55; 64])?;
        let encoded =
            encode_write_value(dst.gpu_va(), WriteValue::U64(MAGIC)).map_err(io::Error::other)?;
        self.issue(&job, &dst, &encoded, Stage::VertexTiler, &[])?
            .wait(timeout)?;
        completed(&job)?;
        // A CPU store in the same cache line must preserve GPU output.
        dst.write(8, &[0x3c])?;
        let mut result = [0; 64];
        dst.read(0, &mut result)?;
        let observed = u64::from_le_bytes(*result.first_chunk().unwrap());
        if observed != MAGIC || result[8] != 0x3c || result[9..] != [0x55; 55] {
            return Err(io::Error::other(format!(
                "G31 WRITE_VALUE readback failed at {observed:#x}"
            )));
        }
        Ok(observed)
    }

    pub fn probe_clear(&self, timeout: Duration) -> io::Result<[u8; 4]> {
        const COLOR: [u8; 4] = [17, 85, 201, 255];
        let job = self.allocate(CLEAR_BYTES as u32, MemoryKind::Data)?;
        let dst = self.allocate(4096, MemoryKind::Data)?;
        dst.write(0, &[0xa5; 4096])?;
        let encoded = encode_clear_rgba8(job.gpu_va(), dst.gpu_va(), 32, 32, 128, COLOR)
            .map_err(io::Error::other)?;
        self.issue(&job, &dst, &encoded, Stage::Fragment, &[])?
            .wait(timeout)?;
        completed(&job)?;
        let mut pixels = [0; 4096];
        dst.read(0, &mut pixels)?;
        for (i, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
            if *pixel != COLOR {
                return Err(io::Error::other(format!(
                    "G31 clear pixel {i}: {pixel:?} expected {COLOR:?}"
                )));
            }
        }
        Ok(*pixels.first_chunk().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const JOB: Mapping = Mapping {
        file: 2,
        handle: 17,
        gpu_va: 0x2000000,
        size: 4096,
        generation: 31,
        reservation: 1,
        bda: false,
    };
    const DST: Mapping = Mapping {
        handle: 3,
        gpu_va: 0x2100000,
        reservation: 2,
        ..JOB
    };

    #[test]
    fn validate_gpu_visible_addresses_before_submit() {
        let image = encode_clear_rgba8(JOB.gpu_va, DST.gpu_va, 32, 32, 128, [55; 4]).unwrap();
        let (space, chain) = address_graph(JOB, DST, &image, Stage::Fragment).unwrap();
        let checked = space.check(&chain).unwrap();
        assert_eq!(checked.handles(), &[3, 17]);
        assert_eq!(checked.jc(), JOB.gpu_va);
        for (job, dst) in [
            (Mapping { size: 511, ..JOB }, DST),
            (JOB, Mapping { size: 4095, ..DST }),
            (
                JOB,
                Mapping {
                    gpu_va: 0x2200000,
                    ..DST
                },
            ),
        ] {
            let (space, chain) = address_graph(job, dst, &image, Stage::Fragment).unwrap();
            assert!(space.check(&chain).is_err());
        }
        let mut bad = image;
        bad[80] ^= 64;
        assert!(address_graph(JOB, DST, &bad, Stage::Fragment).is_err());
    }

    #[test]
    fn cycle_counter_is_enabled_on_the_exact_write_job() {
        for value in [
            WriteValue::U64(99),
            WriteValue::SystemTimestamp,
            WriteValue::CycleCounter,
        ] {
            let image = encode_write_value(DST.gpu_va, value).unwrap();
            let (space, chain) = address_graph(JOB, DST, &image, Stage::VertexTiler).unwrap();
            let checked = space.check(&chain).unwrap();
            assert_eq!(checked.cycle_count(), value.needs_cycle_count());
            assert_eq!(checked.handles(), &[3, 17]);
            let mut stale = image;
            stale[0] = 1;
            assert!(address_graph(JOB, DST, &stale, Stage::VertexTiler).is_err());
        }
    }
}
