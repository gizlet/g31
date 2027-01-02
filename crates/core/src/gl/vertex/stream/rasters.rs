//! The raster states of the draws of a pass, for one target.
use super::*;

/// Neighbours have the same state most of the time. It is there once.
#[derive(Default)]
pub(in crate::gl::vertex) struct Rasters {
    states: Vec<g31_linux::RasterState>,
    /// The number of the state of each draw.
    of: Vec<u16>,
}

impl Rasters {
    pub fn new(layout: &Layout, packets: &[Packet], height: u32, samples: u32) -> Result<Self> {
        let mut all = Self::default();
        all.fill(layout, packets, height, samples)?;
        Ok(all)
    }
    /// The same in a list that had others before, whose memory is enough for most passes.
    pub fn fill(
        &mut self,
        layout: &Layout,
        packets: &[Packet],
        height: u32,
        samples: u32,
    ) -> Result<()> {
        let all = self;
        all.clear();
        all.of
            .try_reserve_exact(packets.len())
            .map_err(|_| OUT_OF_MEMORY)?;
        let mut last: Option<&Packet> = None;
        let counter = |packet: &Packet| match &packet.occlusion {
            Some(query) => query.address(),
            None => 0,
        };
        for packet in packets {
            let same = |last: &Packet| {
                Arc::ptr_eq(&last.raster, &packet.raster) && counter(last) == counter(packet)
            };
            if last.is_some_and(same) {
                all.repeat();
            } else {
                all.push(g31_linux::RasterState {
                    counter: counter(packet),
                    ..layout.raster(packet, height, samples)?
                });
            }
            last = Some(packet);
        }
        Ok(())
    }
    #[cfg(test)]
    pub fn one(state: g31_linux::RasterState) -> Self {
        let mut all = Self::default();
        all.push(state);
        all
    }
    /// The state of the next draw. A pass has at most a few thousand.
    #[inline]
    pub fn push(&mut self, state: g31_linux::RasterState) {
        self.states.push(state);
        self.repeat();
    }
    /// The next draw has the state of the one before.
    #[inline]
    pub fn repeat(&mut self) {
        debug_assert!(!self.states.is_empty() && self.states.len() <= usize::from(u16::MAX));
        self.of.push(self.number());
    }
    /// The number of the last state, for `again`.
    #[inline]
    pub fn number(&self) -> u16 {
        (self.states.len() - 1) as u16
    }
    /// The next draw has a state that is there already.
    #[inline]
    pub fn again(&mut self, number: u16) {
        debug_assert!(usize::from(number) < self.states.len());
        self.of.push(number);
    }
    #[inline]
    pub fn get(&self, draw: usize) -> &g31_linux::RasterState {
        &self.states[usize::from(self.of[draw])]
    }
    pub fn states_mut(&mut self) -> &mut [g31_linux::RasterState] {
        &mut self.states
    }
    pub fn clear(&mut self) {
        self.states.clear();
        self.of.clear();
    }
    /// Room for this many draws without another allocation.
    pub fn capacity(&self) -> usize {
        self.of.capacity()
    }
    /// Whether another pass should have this list. Draws are numbers here, so that
    /// only many different states make it large.
    pub fn is_worth_keeping(&self) -> bool {
        (1..=1024).contains(&self.capacity()) && self.states.capacity() <= 256
    }
    pub fn try_reserve(&mut self, draws: usize) -> bool {
        self.of.try_reserve(draws).is_ok()
    }
    pub fn append(&mut self, other: &mut Self) {
        let first = self.states.len() as u16;
        self.states.append(&mut other.states);
        self.of.extend(other.of.drain(..).map(|i| i + first));
    }
}
