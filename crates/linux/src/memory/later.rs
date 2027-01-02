//! Places in mapped memory that get their contents only when others are known.
use std::ptr::NonNull;

/// Some bytes of memory that the GPU is going to read, such as the place where a job has the
/// address of the next one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Later {
    bytes: NonNull<u8>,
    len: usize,
    pub gpu: u64,
}

// SAFETY: this is only an address. Who writes there promises that nobody else does.
unsafe impl Send for Later {}
// SAFETY: the same.
unsafe impl Sync for Later {}

impl Later {
    /// `bytes` have this address for the GPU.
    pub fn new(bytes: &mut [u8], gpu: u64) -> Self {
        Self {
            len: bytes.len(),
            bytes: NonNull::from(bytes).cast(),
            gpu,
        }
    }

    /// The first word, which the GPU may write at any time.
    ///
    /// # Safety
    /// The memory is still there.
    pub unsafe fn read(self) -> u32 {
        assert!(self.len >= 4 && self.bytes.addr().get().is_multiple_of(4));
        // SAFETY: as the caller promises, and the place has the alignment.
        unsafe { self.bytes.cast::<u32>().read_volatile() }
    }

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
