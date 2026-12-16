//! Check the original, fully linked chain before changing any header.
//! Handing the same mutable records to the helper twice is an error.
use super::*;
use crate::triangle::{CONTEXT, VS};

type Record = [u8; GEOMETRY_BYTES];
fn get(b: &Record, at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn addr(b: &Record, at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

impl Prepared {
    /// Caller first validates the ordinary JS1 graph, including the shader
    /// mapping and the program's exact draw_slots. Arm only private records.
    /// The helper must finish and its status must be checked before JM
    /// may fetch this chain. Never re-upload the old unpatched records.
    pub fn arm(&self, records: &mut [Record]) -> Result<(), Error> {
        let restore = self.plan.restore as usize;
        if records.len() != restore + self.plan.triangles as usize {
            return Err(Error::InvalidExtent);
        }
        let base = self.addresses.geometry;
        for (i, record) in records.iter().enumerate() {
            let vs = base + (i * GEOMETRY_BYTES) as u64;
            let index = i as u32 * 2;
            let next = if i + 1 == records.len() {
                0
            } else {
                vs + GEOMETRY_BYTES as u64
            };
            if record[..16] != [0; 16]
                || record[TILER_JOB..TILER_JOB + 16] != [0; 16]
                || get(record, 16) != ((index + 1) << 16 | 11)
                || get(record, 20) != 0
                || addr(record, 24) != vs + TILER_JOB as u64
                || get(record, TILER_JOB + 16) != ((index + 2) << 16 | 15)
                || get(record, TILER_JOB + 20) != (index << 16 | (index + 1))
                || addr(record, TILER_JOB + 24) != next
                || addr(record, TILER_JOB + 72) != base + CONTEXT as u64
            {
                return Err(Error::InvalidJob);
            }
            if i < restore {
                continue;
            }
            let stream = self.stream().va + 24 * (i - restore) as u64;
            let skip = (stream & 63) as u32;
            let attr = (175 << 22) | (16 << 10) | (1 << 9);
            if addr(record, 112) != vs + VS_PUSH as u64
                || addr(record, 120) != vs + VS as u64
                || addr(record, 128) != vs + 768
                || addr(record, 136) != vs + 832
                || addr(record, 768) != ((stream & !63) | 1)
                || get(record, 776) != 8
                || get(record, 780) != skip + 24
                || get(record, 832) != attr
                || get(record, 836) != skip
            {
                return Err(Error::InvalidAddress);
            }
            let pairs = (get(record, VS + 48) >> 15) & 127;
            if !(3..=32).contains(&pairs) || get(record, VS + 48) != (pairs << 15 | 3 << 13) {
                return Err(Error::InvalidUniform);
            }
            for (field, slot) in self.plan.draw_slots.iter().enumerate() {
                if let Some(slot) = slot {
                    let expected = if field == 2 { self.plan.draw_index } else { 0 };
                    if u32::from(*slot) >= pairs * 2
                        || get(record, VS_PUSH + usize::from(*slot) * 4) != expected
                    {
                        return Err(Error::InvalidUniform);
                    }
                }
            }
        }
        for record in &mut records[restore..] {
            // Preserve the 64-bit descriptor bit and the job index.
            record[16] = 1;
            record[TILER_JOB + 16] = 1;
        }
        Ok(())
    }
}
