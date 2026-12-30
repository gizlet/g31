//! Programs switch between a few materials and states. A draw takes over the
//! ones of an earlier draw of its pass if they are the same. That saves memory,
//! and later steps know from the address alone that nothing is new.
use super::*;
use crate::gl::raster::{Captured, State};
use std::cell::Cell;

const SLOTS: usize = 32;

/// The number of a packet for each hash of a state. It can be out of date or
/// have another state, so that the packet decides.
#[derive(Default)]
pub(super) struct Recent {
    sources: [Cell<u16>; SLOTS],
    rasters: [Cell<u16>; SLOTS],
}

impl Inputs {
    fn next(&self) -> u16 {
        u16::try_from(self.pending.len()).unwrap_or(u16::MAX)
    }

    /// The program and the textures of a draw.
    pub(in crate::gl) fn share_source(&self, source: Source) -> Arc<Source> {
        let slot = &self.recent.sources[source.hash() % SLOTS];
        let found = self.pending.get(usize::from(slot.replace(self.next())));
        match found {
            Some(p) if p.state.source.same(&source) => p.state.source.clone(),
            _ => Arc::new(source),
        }
    }

    /// The raster state of a draw.
    pub(in crate::gl) fn share_raster(&self, raster: State) -> Arc<Captured> {
        let slot = &self.recent.rasters[raster.hash() % SLOTS];
        let found = self.pending.get(usize::from(slot.replace(self.next())));
        match found {
            Some(p) if **p.raster == raster => p.raster.clone(),
            _ => raster.captured(),
        }
    }
}
