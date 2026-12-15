//! linux-dmabuf v4 format-table and tranche transactions. Replace a
//! previous announcement only on done, never during a partial update.
use super::Error;
use std::{fs::File, os::unix::fs::FileExt};
use wayland_protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_feedback_v1::{
    Event, ZwpLinuxDmabufFeedbackV1 as Proxy,
};

const MAX_ENTRIES: usize = 1 << 16;
type Pair = (u32, u64);

fn device(bytes: &[u8]) -> Result<u64, Error> {
    let id = u64::from_ne_bytes(bytes.try_into().map_err(|_| Error::InvalidFeedback)?);
    (id != 0).then_some(id).ok_or(Error::InvalidFeedback)
}

fn decode(bytes: &[u8]) -> Result<Vec<Pair>, Error> {
    let (rows, tail) = bytes.as_chunks::<16>();
    if rows.is_empty() || !tail.is_empty() || rows.len() > MAX_ENTRIES {
        return Err(Error::InvalidFeedback);
    }
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(rows.len())
        .map_err(|_| Error::OutOfMemory)?;
    for entry in rows {
        let format = u32::from_ne_bytes(*entry.first_chunk().unwrap());
        let modifier = u64::from_ne_bytes(*entry.last_chunk().unwrap());
        entries.push((format, modifier));
    }
    Ok(entries)
}

#[derive(Default)]
struct Batch {
    main: Option<u64>,
    current: Option<u64>,
    matched: bool,
    pairs: Vec<Pair>,
    pending: Vec<Pair>,
}
impl Batch {
    fn add(&mut self, table: &[Pair], indices: &[u8]) -> Result<(), Error> {
        let (words, tail) = indices.as_chunks::<2>();
        if self.current.is_none()
            || !tail.is_empty()
            || words.len() + self.pending.len() > MAX_ENTRIES
        {
            return Err(Error::InvalidFeedback);
        }
        self.pending
            .try_reserve(words.len())
            .map_err(|_| Error::OutOfMemory)?;
        for &word in words {
            let i = u16::from_ne_bytes(word) as usize;
            self.pending
                .push(*table.get(i).ok_or(Error::InvalidFeedback)?);
        }
        Ok(())
    }
    fn finish_tranche(&mut self) -> Result<(), Error> {
        let target = self.current.take().ok_or(Error::InvalidFeedback)?;
        if self.pending.is_empty() {
            return Err(Error::InvalidFeedback);
        }
        if self.main == Some(target) {
            self.matched = true;
            if self.pending.len() + self.pairs.len() > MAX_ENTRIES {
                return Err(Error::InvalidFeedback);
            }
            self.pairs
                .try_reserve(self.pending.len())
                .map_err(|_| Error::OutOfMemory)?;
            self.pairs.append(&mut self.pending);
        } else {
            // A scanout-only device is not evidence of render-device support.
            self.pending.clear();
        }
        Ok(())
    }
    fn finish(self) -> Result<(u64, Vec<Pair>), Error> {
        if self.current.is_some() || !self.matched || self.pairs.is_empty() {
            return Err(Error::InvalidFeedback);
        }
        Ok((self.main.ok_or(Error::InvalidFeedback)?, self.pairs))
    }
}

pub(super) struct Feedback {
    pub proxy: Proxy,
    table: Vec<Pair>,
    batch: Batch,
    pub main: Option<u64>,
    pub formats: Vec<Pair>,
}

impl Feedback {
    pub fn new(proxy: Proxy) -> Self {
        Self {
            proxy,
            table: Vec::new(),
            batch: Batch::default(),
            main: None,
            formats: Vec::new(),
        }
    }
    pub fn receive(&mut self, event: Event) -> Result<(), Error> {
        match event {
            Event::FormatTable { fd, size } => {
                let len = size as usize;
                if len == 0 || len > MAX_ENTRIES * 16 || !len.is_multiple_of(16) {
                    return Err(Error::InvalidFeedback);
                }
                let mut data = Vec::new();
                data.try_reserve_exact(len)
                    .map_err(|_| Error::OutOfMemory)?;
                data.resize(len, 0);
                // Read exactly the advertised prefix. A truncated compositor
                // file returns an error instead of faulting on an mmap.
                File::from(fd)
                    .read_exact_at(&mut data, 0)
                    .map_err(|_| Error::InvalidFeedback)?;
                self.table = decode(&data)?;
            }
            Event::MainDevice { device: bytes } => {
                if self.batch.main.replace(device(&bytes)?).is_some() {
                    return Err(Error::InvalidFeedback);
                }
            }
            Event::TrancheTargetDevice { device: bytes } => {
                if self.batch.current.replace(device(&bytes)?).is_some() {
                    return Err(Error::InvalidFeedback);
                }
            }
            Event::TrancheFormats { indices } => self.batch.add(&self.table, &indices)?,
            Event::TrancheDone => self.batch.finish_tranche()?,
            Event::Done => {
                let (main, formats) = std::mem::take(&mut self.batch).finish()?;
                self.main = Some(main);
                self.formats = formats;
            }
            _ => (),
        }
        Ok(())
    }
}
impl Drop for Feedback {
    fn drop(&mut self) {
        self.proxy.destroy()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tranche_indices_and_native_dev_t_are_checked() {
        let mut bytes = [0u8; 32];
        bytes[..4].copy_from_slice(b"XR24");
        bytes[16..20].copy_from_slice(b"AR24");
        bytes[24..].copy_from_slice(&0x00ff_ffff_ffff_ffffu64.to_ne_bytes());
        let table = decode(&bytes).unwrap();
        assert_eq!(table[0], (u32::from_ne_bytes(*b"XR24"), 0));
        assert!(decode(&bytes[1..]).is_err());
        assert!(device(&[0; 4]).is_err());
        let mut batch = Batch {
            main: Some(12),
            current: Some(14),
            ..Default::default()
        };
        batch.add(&table, &1u16.to_ne_bytes()).unwrap();
        batch.finish_tranche().unwrap();
        batch.current = Some(12);
        batch.add(&table, &0u16.to_ne_bytes()).unwrap();
        batch.finish_tranche().unwrap();
        assert_eq!(batch.finish().unwrap(), (12, vec![table[0]]));
        let mut invalid = Batch {
            main: Some(1),
            current: Some(1),
            ..Default::default()
        };
        assert!(invalid.add(&table, &[0]).is_err());
        assert!(invalid.add(&table, &2u16.to_ne_bytes()).is_err());
        assert!(invalid.finish().is_err());
    }
}
