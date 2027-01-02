//! The memory of a pass while the CPU fills it. The CPU does not cache it, so
//! that each byte should be written once and in order.
use super::*;
use std::{marker::PhantomData, ptr::NonNull};

/// A piece of memory. Descriptors fill it from the front. What only the GPU
/// writes and reads is at the back.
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

    /// The bytes that are free between the front and the back.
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

    /// The address of memory at the back, on 64 bytes. None if there is no room
    /// for it besides so many bytes at the front.
    pub fn outputs(&mut self, bytes: usize, front: usize) -> Option<u64> {
        let start = self.end.checked_sub(bytes)? & !63;
        (start >= self.at + front).then(|| {
            self.end = start;
            self.gpu + start as u64
        })
    }
}

/// Memory of a pass that gets its contents only when others are known.
#[derive(Clone, Copy)]
pub(super) struct Later {
    bytes: NonNull<u8>,
    len: usize,
    pub gpu: u64,
}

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
    /// Put a job behind all others. `next` is where it has the address of the
    /// next one.
    ///
    /// # Safety
    /// The memory of all jobs is still there, and the GPU does not have them
    /// yet.
    pub unsafe fn add(&mut self, job: Later, next: usize) {
        match self.link.replace(job.from(next, 8)) {
            // SAFETY: as the caller promises.
            Some(link) => unsafe { link.write(&job.gpu.to_le_bytes()) },
            None => self.first = job.gpu,
        }
    }
}

/// Where the memory of a pass comes from. It stays there as long as the supply
/// does.
pub(super) trait Supply {
    /// Memory for the CPU to fill, and its address for the GPU.
    fn block(&mut self, bytes: usize) -> io::Result<(NonNull<[u8]>, u64)>;
    /// The address of memory that only the GPU needs.
    fn outputs(&mut self, bytes: usize) -> io::Result<u64>;
}

/// Buffers that other passes have had before.
pub(super) struct Pooled<'d> {
    device: &'d Device,
    /// Those that the CPU fills, the first one in front.
    pub blocks: Vec<Buffer>,
    pub pieces: Vec<Buffer>,
}

impl<'d> Pooled<'d> {
    pub fn new(device: &'d Device) -> Self {
        Self {
            device,
            blocks: Vec::with_capacity(1),
            pieces: Vec::new(),
        }
    }
}

impl Supply for Pooled<'_> {
    fn block(&mut self, bytes: usize) -> io::Result<(NonNull<[u8]>, u64)> {
        let bytes = u32::try_from(bytes).map_err(|_| invalid("too much memory for a pass"))?;
        let mut buffer = pool::block(self.device, bytes)?;
        let (bytes, gpu) = (buffer.private_bytes()?, buffer.gpu_va());
        self.blocks.push(buffer);
        Ok((bytes, gpu))
    }
    fn outputs(&mut self, bytes: usize) -> io::Result<u64> {
        let found = self.device.take_pieces(&[bytes])?;
        let gpu = found.iter().map(Buffer::gpu_va).next();
        self.pieces.extend(found);
        gpu.ok_or_else(|| invalid("no memory for the outputs of a pass"))
    }
}
