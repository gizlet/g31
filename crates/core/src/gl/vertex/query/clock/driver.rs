//! The production path only accepts guarded samples from the qualified
//! Panfrost system clock. Tests substitute the device, never the GL API.
use super::*;
use g31_linux::{Device, Status, Timestamp, TimestampGuard};
use std::time::Duration;

pub(super) enum Clock {
    Native(Device),
    #[cfg(test)]
    Simulated(tests::Simulation),
}
pub(super) enum Guard {
    Native(TimestampGuard),
    #[cfg(test)]
    Simulated(tests::Simulation),
}
pub(super) enum Marker {
    Native(Timestamp),
    #[cfg(test)]
    Simulated(tests::Sample),
}

impl Clock {
    pub(super) fn check(c: &Binding) -> Result<()> {
        if lost(c) || c.frames.device.as_ref().is_some_and(Device::is_lost) {
            return Err(LOST);
        }
        #[cfg(test)]
        if c.inputs
            .queries
            .timers
            .simulation
            .as_ref()
            .is_some_and(|s| s.lost())
        {
            return Err(LOST);
        }
        Ok(())
    }
    pub(super) fn source(c: &Binding) -> Result<Option<(Self, Domain)>> {
        Self::check(c)?;
        #[cfg(test)]
        if let Some(s) = &c.inputs.queries.timers.simulation {
            return Ok(s
                .info()
                .and_then(Domain::new)
                .map(|domain| (Self::Simulated(s.clone()), domain)));
        }
        Ok(c.frames
            .device
            .as_ref()
            .and_then(|d| Some((Self::Native(d.clone()), Domain::new(d.timestamp_info()?)?))))
    }
    pub(super) fn issue(&self) -> Result<Marker> {
        match self {
            Self::Native(d) => d.write_timestamp(&[]).map(Marker::Native).map_err(|_| LOST),
            #[cfg(test)]
            Self::Simulated(s) => s.issue().map(Marker::Simulated),
        }
    }
    pub(super) fn now(&self) -> Result<u64> {
        match self {
            Self::Native(d) => d.system_timestamp().map_err(|_| LOST),
            #[cfg(test)]
            Self::Simulated(s) => s.now(),
        }
    }
    pub(super) fn guard(&self) -> Result<Guard> {
        match self {
            Self::Native(d) => d.timestamp_guard().map(Guard::Native).map_err(|_| LOST),
            #[cfg(test)]
            Self::Simulated(s) => Ok(Guard::Simulated(s.clone())),
        }
    }
}
impl Guard {
    pub(super) fn validate(&self, ticks: u64) -> Result<()> {
        match self {
            Self::Native(g) => g.validate(ticks).map_err(|_| LOST),
            #[cfg(test)]
            Self::Simulated(s) => s.validate(ticks),
        }
    }
}
impl Marker {
    pub(super) fn sample(&self, wait: bool) -> Result<Option<u64>> {
        match self {
            Self::Native(marker) => {
                let fence = marker.fence();
                if !wait && fence.status() == Status::Active {
                    return Ok(None);
                }
                if wait {
                    fence.wait(Duration::from_secs(5)).map_err(|_| LOST)?;
                }
                marker.read_system().map(Some).map_err(|_| LOST)
            }
            #[cfg(test)]
            Self::Simulated(sample) => sample.read(wait),
        }
    }
}
