//! GLVND v1 permits an opaque handle to be an address within a reserved
//! mapping. Neither wire XIDs nor numerical indices are valid handles.
//! Separate the address from the transient heap allocation so a stale key
//! can never select a new object when malloc reuses an address.
use std::sync::Mutex;
const ALIGN: usize = 16;
const REGION: usize = 64 * 1024;
struct Block {
    base: usize,
    used: usize,
}
impl Block {
    fn reserve() -> Option<Self> {
        // SAFETY: anonymous non-fixed mapping, never read or written. It
        // occupies virtual address space, with no committed object pages.
        let p = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                REGION,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return None;
        }
        let block = Self {
            base: p as usize,
            used: 0,
        };
        (block.base != 0).then_some(block)
    }
}
impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: the registry owns the whole mapping and frees it once
        // at vendor teardown, never on individual object destruction.
        unsafe {
            libc::munmap(self.base as *mut _, REGION);
        }
    }
}

#[derive(Default)]
struct Pool {
    blocks: Vec<Block>,
}
impl Pool {
    fn take(&mut self) -> Option<usize> {
        if self.blocks.last().is_none_or(|b| b.used == REGION) {
            self.blocks.try_reserve(1).ok()?;
            self.blocks.push(Block::reserve()?);
        }
        let block = self.blocks.last_mut()?;
        let key = block.base.checked_add(block.used)?;
        block.used += ALIGN;
        Some(key)
    }
}

static KEYS: Mutex<Pool> = Mutex::new(Pool { blocks: Vec::new() });
pub fn allocate() -> Option<usize> {
    super::x11::lock(&KEYS).take()
}

#[cfg(all(target_os = "linux", not(test)))]
pub fn shutdown() {
    super::x11::lock(&KEYS).blocks.clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn destruction_and_recreation_never_revive_old_contexts() {
        let mut keys = Pool::default();
        let mut live = std::collections::HashMap::new();
        let mut old = std::collections::HashSet::new();
        for _ in 0..(REGION / ALIGN + 3) {
            let key = keys.take().unwrap();
            assert!(key != 0 && key.is_multiple_of(ALIGN));
            assert!(old.insert(key));
            live.insert(key, Box::new(42));
            assert!(live.remove(&key).is_some());
        }
        let replacement = keys.take().unwrap();
        live.insert(replacement, Box::new(88));
        assert!(old.iter().all(|k| !live.contains_key(k)));
        assert_eq!(keys.blocks.len(), 2);
    }

    #[test]
    fn parallel_displays_share_one_collision_free_namespace() {
        let workers: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| (0..1024).map(|_| allocate().unwrap()).collect::<Vec<_>>())
            })
            .collect();
        let keys: std::collections::HashSet<_> = workers
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .collect();
        assert_eq!(keys.len(), 4096);
    }
}
