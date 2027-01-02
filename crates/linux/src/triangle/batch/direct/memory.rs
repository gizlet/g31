//! The memory of a pass while the CPU fills it. The CPU does not cache it, so
//! that each byte should be written once and in order.
use super::*;
use std::{marker::PhantomData, ptr::NonNull, sync::Arc};
use store::Store;

/// A piece of memory, which fills from the front.
pub(super) struct Memory<'m> {
    start: NonNull<u8>,
    gpu: u64,
    at: usize,
    end: usize,
    of: PhantomData<&'m mut [u8]>,
}

impl<'m> Memory<'m> {
    pub fn new(bytes: &'m mut [u8], gpu: u64) -> Self {
        let bytes = NonNull::from(bytes);
        // SAFETY: they are borrowed for as long as this lives.
        unsafe { Self::block(bytes, gpu) }
    }

    /// # Safety
    /// Nobody else writes to these bytes, and they stay where they are for
    /// `'m`.
    pub unsafe fn block(bytes: NonNull<[u8]>, gpu: u64) -> Self {
        Self {
            start: bytes.cast(),
            gpu,
            at: 0,
            end: bytes.len(),
            of: PhantomData,
        }
    }

    /// None at all.
    pub fn none() -> Self {
        Self::new(&mut [], 0)
    }

    /// The bytes that are free.
    pub fn room(&self) -> usize {
        self.end - self.at
    }

    /// Free bytes that are going to have `len` of them.
    fn bytes(&mut self, at: usize, len: usize) -> &mut [u8] {
        assert!(at + len <= self.end, "a pass takes more than its memory");
        // SAFETY: inside of the piece, which is ours alone.
        unsafe { std::slice::from_raw_parts_mut(self.start.as_ptr().add(at), len) }
    }

    fn take(&mut self, len: usize, align: usize) -> (usize, u64) {
        let at = self.at.next_multiple_of(align);
        self.at = at + len;
        (at, self.gpu + at as u64)
    }

    /// The next bytes, and their address.
    pub fn fill(&mut self, len: usize, align: usize) -> (&mut [u8], u64) {
        let (at, gpu) = self.take(len, align);
        (self.bytes(at, len), gpu)
    }

    /// The same for what follows at the end.
    pub fn leave(&mut self, len: usize, align: usize) -> Later {
        let (bytes, gpu) = self.fill(len, align);
        Later {
            len,
            bytes: NonNull::from(bytes).cast(),
            gpu,
        }
    }

    /// The next lines of the cache, to be filled in place.
    pub fn lines<const N: usize>(&mut self) -> (&mut [u8; N], u64) {
        let (out, gpu) = self.fill(N, 64);
        (out.first_chunk_mut().expect("as many bytes"), gpu)
    }

    pub fn put(&mut self, data: &[u8], align: usize) -> u64 {
        let (out, gpu) = self.fill(data.len(), align);
        out.copy_from_slice(data);
        gpu
    }

    pub fn words(&mut self, data: &[u32], align: usize) -> u64 {
        // SAFETY: any words are bytes, and both targets are little-endian.
        self.put(
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), size_of_val(data)) },
            align,
        )
    }

    /// The address of memory that only the GPU needs, on a line of the cache. None if
    /// there is no room for it besides so many bytes behind it.
    pub fn outputs(&mut self, bytes: usize, behind: usize) -> Option<u64> {
        let fits = self.at.next_multiple_of(64) + bytes + behind + 64 <= self.end;
        fits.then(|| self.take(bytes, 64).1)
    }

    /// The address behind all that is in use.
    pub fn used(&self) -> u64 {
        self.gpu + self.at as u64
    }
}

// SAFETY: the pieces are borrowed, or belong to whoever made this from a block. Only who has
// this value writes there.
unsafe impl Send for Memory<'_> {}

/// Memory of a pass that gets its contents only when others are known.
#[derive(Clone, Copy)]
pub(super) struct Later {
    bytes: NonNull<u8>,
    len: usize,
    pub gpu: u64,
}

// SAFETY: this is only an address. Who writes there promises that nobody else does.
unsafe impl Send for Later {}
// SAFETY: the same.
unsafe impl Sync for Later {}

impl Later {
    /// A part of it.
    pub fn from(self, at: usize, len: usize) -> Self {
        assert!(at + len <= self.len, "a part behind the end");
        Self {
            // SAFETY: inside of the same memory.
            bytes: unsafe { self.bytes.add(at) },
            len,
            gpu: self.gpu + at as u64,
        }
    }

    /// Its first bytes, to be filled in place.
    ///
    /// # Safety
    /// The memory is still there, and nobody else uses it yet.
    pub unsafe fn first<'m, const N: usize>(self) -> &'m mut [u8; N] {
        assert!(N <= self.len, "more than what was left");
        // SAFETY: as the caller promises, and bytes have no alignment.
        unsafe { &mut *self.bytes.as_ptr().cast() }
    }

    /// # Safety
    /// The memory is still there, and no job reads it yet.
    pub unsafe fn write(self, data: &[u8]) {
        assert!(data.len() <= self.len, "more than what was left");
        // SAFETY: as the caller promises, with room for all of it.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.bytes.as_ptr(), data.len());
        }
    }
}

/// Jobs that run one after the other.
#[derive(Default)]
pub(super) struct Jobs {
    /// The address of the first one.
    pub first: u64,
    /// Where the last one has the address of the next.
    link: Option<Later>,
}

impl Jobs {
    /// Where the last one has the address of the next. None if there is no job.
    pub fn end(&self) -> Option<crate::submit::row::Link> {
        // SAFETY: the memory of the jobs is ours alone until the GPU has them, and stays as
        // long as its buffer does.
        self.link
            .map(|link| unsafe { crate::submit::row::Link::new(link.bytes) })
    }

    /// Put a job behind all others. `next` is where it has the address of the
    /// next one.
    ///
    /// # Safety
    /// The memory of all jobs is still there, and the GPU does not have them
    /// yet.
    pub unsafe fn add(&mut self, job: Later, next: usize) {
        let jobs = Self {
            first: job.gpu,
            link: Some(job.from(next, 8)),
        };
        // SAFETY: as the caller promises.
        unsafe { self.append(&jobs) };
    }

    /// The same for others that follow each other already.
    ///
    /// # Safety
    /// As for `add`.
    pub unsafe fn append(&mut self, jobs: &Self) {
        match self.link {
            // SAFETY: as the caller promises.
            Some(link) => unsafe { link.write(&jobs.first.to_le_bytes()) },
            None => self.first = jobs.first,
        }
        self.link = jobs.link.or(self.link);
    }
}

/// Where the memory of a pass comes from. It stays there as long as the supply
/// does.
pub(super) trait Supply {
    /// Memory for the CPU to fill, and its address for the GPU.
    fn block(&mut self, bytes: usize) -> io::Result<(NonNull<[u8]>, u64)>;
    /// The address of memory that only the GPU needs.
    fn outputs(&mut self, bytes: usize) -> io::Result<u64>;
    /// The address of the code with this identity.
    fn code(&mut self, id: u64, code: &[u8]) -> io::Result<u64>;
    /// Nothing behind `used` is in use of the last block.
    fn end(&mut self, used: u64);
}

/// Memory that the passes of a context have in common.
pub(super) struct Shared<'d> {
    device: &'d Device,
    store: Arc<Store>,
    /// Buffers that have to stay until the GPU is done, though no job names them.
    pub kept: Vec<Buffer>,
    /// The same for larger ones that only the GPU needs.
    pub pieces: Vec<Buffer>,
    /// The end of the last block, if nothing was taken behind it.
    end: u64,
}

impl<'d> Shared<'d> {
    pub fn new(device: &'d Device) -> Self {
        let pool = device.1.pool.as_ref();
        Self {
            device,
            store: pool.map_or_else(Arc::default, |pool| pool.store().clone()),
            kept: Vec::with_capacity(2),
            pieces: Vec::new(),
            end: 0,
        }
    }

    /// Memory for the threads of a job without triangles.
    pub fn scratch(&mut self, bytes: u32) -> io::Result<Buffer> {
        let found = self.store.scratch(self.device, bytes)?;
        self.keep(found.clone());
        Ok(found)
    }

    fn keep(&mut self, buffer: Buffer) {
        // The last one is nearly always the same.
        let same = |known: &Buffer| known.handle() == buffer.handle();
        if !self.kept.iter().rev().any(same) {
            self.kept.push(buffer);
        }
    }
}

impl Supply for Shared<'_> {
    fn block(&mut self, bytes: usize) -> io::Result<(NonNull<[u8]>, u64)> {
        let piece = self.store.take(self.device, bytes)?;
        self.keep(piece.block);
        self.end = piece.gpu + piece.bytes.len() as u64;
        Ok((piece.bytes, piece.gpu))
    }

    fn outputs(&mut self, bytes: usize) -> io::Result<u64> {
        if bytes < PIECE {
            let piece = self.store.take(self.device, bytes)?;
            self.keep(piece.block);
            // The rest of the last block is no longer the end of the ring.
            self.end = 0;
            return Ok(piece.gpu);
        }
        let found = self.device.take_pieces(&[bytes])?;
        let gpu = found.iter().map(Buffer::gpu_va).next();
        self.pieces.extend(found);
        gpu.ok_or_else(|| invalid("no memory for the outputs of a pass"))
    }

    fn code(&mut self, id: u64, code: &[u8]) -> io::Result<u64> {
        let (gpu, sheet) = self.store.code(self.device, id, code)?;
        self.keep(sheet);
        Ok(gpu)
    }

    fn end(&mut self, used: u64) {
        self.store.shorten(used, self.end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outputs_stay_when_the_rest_of_a_block_goes_back() {
        let device = crate::submit::faults::fixture();
        let store = Arc::new(Store::with_block(&device, 1 << 20));
        let mut supply = Shared {
            device: &device,
            store: store.clone(),
            kept: Vec::new(),
            pieces: Vec::new(),
            end: 0,
        };
        let (_, block) = supply.block(4096).unwrap();
        supply.end(block + 100);
        let (_, next) = supply.block(4096).unwrap();
        assert_eq!(next, block + 128);
        // These are behind what the CPU fills, which ends later.
        let outputs = supply.outputs(1000).unwrap();
        supply.end(next + 100);
        let piece = store.take(&device, 64).unwrap();
        assert!(outputs >= next + 4096 && piece.gpu >= outputs + 1000);
    }
}
