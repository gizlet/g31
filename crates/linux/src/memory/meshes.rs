//! Memory for meshes and for other data that stay. Many small ones share a buffer
//! object, so that a pass does not have to name one for each of its draws.
use super::{Buffer, Device};
use crate::invalid;
use std::io;

/// The kernel takes more than 2 ms for a new one on an RK3326. One mesh keeps
/// all of it, so that larger slabs could stay when most of a level is gone.
const SLAB: u32 = 1 << 20;
/// Larger meshes have a buffer object of their own.
const MAX_SHARED: usize = SLAB as usize / 2;
/// Slabs that take more meshes. The others belong to their meshes, and to the
/// jobs that read them.
const MAX_OPEN: usize = 4;

#[derive(Debug, Default)]
pub(crate) struct Slabs {
    open: Vec<(Buffer, u32)>,
}

impl Slabs {
    /// Room for `bytes`, a multiple of 64.
    fn place(&mut self, bytes: u32) -> Option<(Buffer, u64)> {
        for (buffer, used) in self.open.iter_mut().rev() {
            if buffer.is_unshared() {
                // No mesh is left, and the GPU is done with them.
                *used = 0;
            }
            if SLAB - *used >= bytes {
                let at = *used;
                *used += bytes;
                return Some((buffer.clone(), at.into()));
            }
        }
        None
    }

    /// Another slab, which already has `bytes`. The fullest one goes for it.
    fn open(&mut self, buffer: Buffer, bytes: u32) {
        if self.open.len() == MAX_OPEN {
            let fullest = (0..MAX_OPEN).max_by_key(|&i| self.open[i].1);
            self.open.remove(fullest.unwrap_or(0));
        }
        self.open.push((buffer, bytes));
    }
}

impl Device {
    /// A copy of a mesh or of a part of one that the GPU can read, and where it
    /// is. It stays as long as the buffer does.
    pub fn keep_mesh(&self, mesh: &[u8]) -> io::Result<(Buffer, u64)> {
        if mesh.is_empty() {
            return Err(invalid("empty mesh allocation"));
        }
        let bytes = u32::try_from(mesh.len())
            .ok()
            .and_then(|bytes| bytes.checked_next_multiple_of(64))
            .ok_or_else(|| invalid("general mesh exceeds GPU allocation limit"))?;
        let slabs = || self.0.meshes.lock().unwrap_or_else(|e| e.into_inner());
        let shared = mesh.len() <= MAX_SHARED;
        let found = shared.then(|| slabs().place(bytes)).flatten();
        let (buffer, at) = match found {
            Some(place) => place,
            None => {
                let size = if shared { SLAB } else { bytes };
                let buffer = self.allocate_unzeroed(size)?;
                if shared {
                    slabs().open(buffer.clone(), bytes);
                }
                (buffer, 0)
            }
        };
        buffer.write_arena_slice(at, mesh)?;
        Ok((buffer, at))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryKind;

    #[test]
    fn a_slab_starts_again_when_its_meshes_are_gone() {
        let d = crate::submit::faults::fixture();
        let slab = |handle| Buffer::batch_fixture(&d, handle, MemoryKind::Data, SLAB);
        let mut slabs = Slabs::default();
        assert!(slabs.place(64).is_none());
        slabs.open(slab(1), 128);
        // The first mesh, one more, and one that does not fit.
        let first = slabs.open[0].0.clone();
        let (second, at) = slabs.place(SLAB - 192).unwrap();
        assert_eq!((second.handle(), at), (1, 128));
        assert!(slabs.place(128).is_none());
        let (third, at) = slabs.place(64).unwrap();
        assert_eq!((third.handle(), at), (1, u64::from(SLAB) - 64));
        // A job can still read a mesh that is gone.
        let job = first.clone();
        drop((first, second, third));
        assert!(slabs.place(64).is_none());
        drop(job);
        let (again, at) = slabs.place(SLAB).unwrap();
        assert_eq!((again.handle(), at), (1, 0));
    }

    #[test]
    fn full_slabs_belong_to_their_meshes() {
        let d = crate::submit::faults::fixture();
        let slab = |handle| Buffer::batch_fixture(&d, handle, MemoryKind::Data, SLAB);
        let mut slabs = Slabs::default();
        let mut meshes = Vec::new();
        for handle in 1..=6 {
            // The third one has the most room, and the fifth one the least.
            let used = [512, 256, 64, 320, 1024, 128][handle as usize - 1] << 10;
            slabs.open(slab(handle), used.min(SLAB));
            meshes.push(slabs.open.last().unwrap().0.clone());
        }
        let open: Vec<u32> = slabs.open.iter().map(|(b, _)| b.handle()).collect();
        assert_eq!(open, [2, 3, 4, 6]);
        // Nobody but its meshes keeps one of the others.
        for (mesh, owners) in meshes.iter().zip([1, 2, 2, 2, 1, 2]) {
            assert_eq!(std::sync::Arc::strong_count(&mesh.0), owners);
        }
    }
}
