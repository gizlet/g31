//! The same draw again.
//!
//! Programs draw a rectangle with the same array object in every pass, or the same model for
//! each light. To find its mesh takes a look at all that it was made of. That is left out if
//! the last draw with the array object asked for the same and nothing has changed since.
use super::indexed::CachedGeneralHit;
use super::*;

/// What decides which mesh a draw gets, besides the array object and its buffers.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Asked {
    pub attributes: u8,
    pub locations: Locations,
    pub index: Option<(usize, usize)>,
    pub first: usize,
    pub count: usize,
    pub instances: usize,
    pub mode: u32,
    pub restart: Option<u32>,
    pub base_vertex: i32,
    /// Whether the GPU can read it from the buffers, and whether that is enough if the CPU
    /// does not know its corners.
    pub direct: [bool; 2],
    pub first_provoking: bool,
}

/// Stands for the buffer with the indices among the locations.
const INDICES: u8 = u8::MAX;
const STORES: usize = MAX_INPUTS + 1;

#[derive(Default)]
pub(super) struct Again {
    asked: Option<Asked>,
    /// Only if the draw was the same as the one before it.
    known: Option<Box<Known>>,
}

struct Known {
    hit: CachedGeneralHit,
    /// The version of each buffer.
    stores: [(u8, u64); STORES],
    count: usize,
}

impl Again {
    /// The array object changes, or one of its buffers is gone.
    #[inline]
    pub fn forget(&mut self) {
        *self = Self::default();
    }

    #[cfg(test)]
    pub fn is_known(&self) -> bool {
        self.known.is_some()
    }
}

impl Array {
    fn store(&self, at: u8) -> Option<&Store> {
        match at {
            INDICES => self.element.as_ref(),
            at => self.attrs[usize::from(at)].buffer.as_ref(),
        }
    }

    /// The mesh of the last draw, if the next one gets the same.
    #[inline]
    pub(super) fn again(&self, asked: &Asked) -> Option<CachedGeneralHit> {
        let again = self.again.borrow();
        let known = again.known.as_ref()?;
        let same = |&(at, version): &(u8, u64)| {
            self.store(at).is_some_and(|store| {
                !store.dirty.load(Ordering::Acquire)
                    && store.version.load(Ordering::Acquire) == version
            })
        };
        let all =
            again.asked.as_ref() == Some(asked) && known.stores[..known.count].iter().all(same);
        all.then(|| known.hit.clone())
    }

    /// Note what a draw has got.
    pub(super) fn note(&self, asked: &Asked, hit: Option<&CachedGeneralHit>) {
        let mut again = self.again.borrow_mut();
        let twice = again.asked.replace(*asked).as_ref() == Some(asked);
        again.known = None;
        // Others are made of data that are there for one draw.
        if let Some(hit) = hit.filter(|hit| twice && hit.1) {
            again.known = self.known(asked, hit).map(Box::new);
        }
    }

    fn known(&self, asked: &Asked, hit: &CachedGeneralHit) -> Option<Known> {
        let mut known = Known {
            hit: hit.clone(),
            stores: [(0, 0); STORES],
            count: 0,
        };
        let locations = &asked.locations[..usize::from(asked.attributes)];
        let arrays = locations
            .iter()
            .filter(|&&at| usize::from(at) != VERTEX_NUMBER);
        for &at in arrays.chain(asked.index.map(|_| &INDICES)) {
            if at != INDICES && !self.attrs.get(usize::from(at))?.enabled {
                // The value of the application can change without the array object.
                return None;
            }
            let store = self.store(at)?;
            if store.dirty.load(Ordering::Acquire) {
                return None;
            }
            let seen = &known.stores[..known.count];
            if !seen.iter().any(|&(other, _)| {
                self.store(other)
                    .is_some_and(|other| Arc::ptr_eq(other, store))
            }) {
                known.stores[known.count] = (at, store.version.load(Ordering::Acquire));
                known.count += 1;
            }
        }
        Some(known)
    }
}
