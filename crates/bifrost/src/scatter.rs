//! A single-invocation, raw-word storage producer. Read and write offsets
//! address a single SSBO, with no overlapping input and output words.
use crate::{COMPUTE_BYTES, Error, compute, end};

pub const MAX_NODES: usize = 256;
pub const MAX_STORES: usize = 64;
pub const MAX_PUSH_BYTES: u32 = 64;
pub const MAX_BYTES: u32 = 4096;

/// All buffer and push indices count words. SSA references name earlier
/// nodes. Equal yields 0 or 1. Select takes condition, true and false IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Node {
    Literal(u32),
    Push(u32),
    Read(u32),
    Equal(u32, u32),
    Select(u32, u32, u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Store {
    pub word: u32,
    pub value: u32,
    pub guard: Option<u32>,
}

#[derive(Debug, Clone, Copy)]
pub struct Launch<'a> {
    pub job: u64,
    pub code: u64,
    pub storage: u64,
    pub scratch: u64,
    pub push: &'a [u32],
}

/// One immutable, single-lane GPU kernel. No SSBO address or push
/// parameter is part of its executable.
#[derive(Debug)]
pub struct Program {
    code: Vec<u8>,
    reads: Vec<u32>,
    stores: Vec<Store>,
    push_bytes: u32,
    required_bytes: u32,
    scratch_bytes: u32,
}

impl Program {
    pub fn new(
        nodes: &[Node],
        stores: &[Store],
        push_bytes: u32,
        required_bytes: u32,
    ) -> Result<Self, Error> {
        if nodes.is_empty()
            || nodes.len() > MAX_NODES
            || stores.is_empty()
            || stores.len() > MAX_STORES
        {
            return Err(Error::InvalidJob);
        }
        if push_bytes > MAX_PUSH_BYTES || !push_bytes.is_multiple_of(4) {
            return Err(Error::InvalidUniform);
        }
        if required_bytes == 0 || required_bytes > MAX_BYTES || !required_bytes.is_multiple_of(4) {
            return Err(Error::InvalidExtent);
        }
        let words = required_bytes / 4;
        let mut reads = Vec::new();
        reads
            .try_reserve_exact(nodes.len())
            .map_err(|_| Error::InvalidJob)?;
        for (i, node) in nodes.iter().enumerate() {
            let before = |index: u32| index < i as u32;
            match *node {
                Node::Literal(_) => (),
                Node::Push(word) if word < push_bytes / 4 => (),
                Node::Read(word) if word < words => reads.push(word),
                Node::Equal(a, b) if before(a) && before(b) => (),
                Node::Select(c, a, b) if before(c) && before(a) && before(b) => (),
                _ => return Err(Error::InvalidJob),
            }
        }
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(stores.len())
            .map_err(|_| Error::InvalidJob)?;
        for (i, store) in stores.iter().enumerate() {
            if store.word >= words
                || store.value as usize >= nodes.len()
                || store.guard.is_some_and(|g| g as usize >= nodes.len())
            {
                return Err(Error::InvalidTarget);
            }
            if reads.contains(&store.word) || stores[..i].iter().any(|s| s.word == store.word) {
                return Err(Error::Overlap);
            }
            outputs.push(*store);
        }
        let code = crate::polygon::encode_scatter(nodes, stores)?;
        Ok(Self {
            code,
            reads,
            stores: outputs,
            push_bytes,
            required_bytes,
            // One entry per SSA ID and a terminal sink for masked stores.
            scratch_bytes: (nodes.len() as u32 + 1) * 4,
        })
    }

    pub fn code(&self) -> &[u8] {
        &self.code
    }
    pub fn push_bytes(&self) -> u32 {
        self.push_bytes
    }
    pub fn required_bytes(&self) -> u32 {
        self.required_bytes
    }
    pub fn scratch_bytes(&self) -> u32 {
        self.scratch_bytes
    }
    pub fn reads(&self) -> impl Iterator<Item = u32> + '_ {
        self.reads.iter().copied()
    }
    pub fn stores(&self) -> &[Store] {
        &self.stores
    }

    /// The fixed (1,1,1) job keeps both VA pairs and raw user words in
    /// the private descriptor. v7 low-word address additions cannot carry:
    /// the renderer VA domain and all addressed ranges end at or below 4 GiB.
    pub fn encode(&self, a: Launch<'_>) -> Result<[u8; COMPUTE_BYTES], Error> {
        if a.push.len() != self.push_bytes as usize / 4 {
            return Err(Error::InvalidUniform);
        }
        let mut words = [0; 2 + MAX_PUSH_BYTES as usize / 4];
        words[0] = a.scratch as u32;
        words[1] = (a.scratch >> 32) as u32;
        words[2..2 + a.push.len()].copy_from_slice(a.push);
        let bytes = self.code.len() as u64;
        let storage = u64::from(self.required_bytes);
        let job = compute::checked_dispatch(
            a.job,
            a.code,
            bytes,
            &words[..2 + a.push.len()],
            Some((a.storage, storage)),
        )?;
        let scratch_end = end(a.scratch, u64::from(self.scratch_bytes), 4)?;
        for (base, len) in [
            (a.job, COMPUTE_BYTES as u64),
            (a.code, bytes),
            (a.storage, storage),
        ] {
            if a.scratch < base + len && base < scratch_end {
                return Err(Error::Overlap);
            }
        }
        Ok(job)
    }

    pub fn validate(&self, a: Launch<'_>, image: &[u8]) -> Result<(), Error> {
        if image != self.encode(a)? {
            return Err(Error::InvalidJob);
        }
        Ok(())
    }
}
