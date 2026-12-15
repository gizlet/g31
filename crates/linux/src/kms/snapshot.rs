//! Legacy modeset capture for the direct-display owner. This observes and
//! restores only the CRTC state that SETCRTC itself can change. It does not
//! mutate unrelated atomic planes, acquire DRM master, or read DRM events.
use super::{DisplayFile, drm, invalid, unsupported};
use std::{io, os::fd::BorrowedFd};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Output {
    pub connector: u32,
    pub kind: u32,
    pub index: u32,
    pub encoder: u32,
    pub millimeters: [u32; 2],
}

#[derive(Debug)]
struct Route {
    crtc: u32,
    fb: u32,
    pos: [u32; 2],
    mode: drm::Mode,
    outputs: Vec<Output>,
}

/// Borrow both the original file and framebuffer until restoration. The
/// owning session must keep the original FB alive on that same DRM file.
#[derive(Debug)]
pub struct Snapshot<'fd> {
    fd: BorrowedFd<'fd>,
    route: Route,
}

fn ids(count: u32) -> io::Result<Vec<u32>> {
    if count > 4096 {
        return Err(invalid("invalid resource count"));
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(count as usize)
        .map_err(io::Error::other)?;
    output.resize(count as usize, 0);
    Ok(output)
}

fn resources(fd: BorrowedFd<'_>) -> io::Result<(Vec<u32>, Vec<u32>)> {
    for _ in 0..4 {
        let mut counts = drm::Resources::default();
        drm::GET_RESOURCES.call(fd, &mut counts)?;
        let mut crtcs = ids(counts.crtc_count)?;
        let mut connectors = ids(counts.connector_count)?;
        if crtcs.is_empty() || connectors.is_empty() {
            return Err(unsupported("no KMS connectors or CRTCs"));
        }
        // Only request the two arrays we allocated. Passing the unrelated
        // fb/encoder counts back would ask the kernel to write to null.
        let mut arg = drm::Resources {
            crtc_count: counts.crtc_count,
            connector_count: counts.connector_count,
            crtc_ptr: crtcs.as_mut_ptr() as u64,
            connector_ptr: connectors.as_mut_ptr() as u64,
            ..Default::default()
        };
        drm::GET_RESOURCES.call(fd, &mut arg)?;
        if arg.crtc_count == counts.crtc_count
            && arg.connector_count == counts.connector_count
            && !crtcs.contains(&0)
            && !connectors.contains(&0)
        {
            // Keep CRTC order. possible_crtcs uses the index, never the ID.
            return Ok((crtcs, connectors));
        }
    }
    Err(io::ErrorKind::WouldBlock.into())
}

fn state(fd: BorrowedFd<'_>, crtc: u32) -> io::Result<drm::Crtc> {
    let mut arg = drm::Crtc {
        crtc,
        ..Default::default()
    };
    drm::GET_CRTC.call(fd, &mut arg)?;
    Ok(arg)
}

fn capture(fd: BorrowedFd<'_>, crtc: u32) -> io::Result<Route> {
    let (crtcs, connectors) = resources(fd)?;
    let mask = crtcs
        .iter()
        .position(|id| *id == crtc)
        .and_then(|i| 1u32.checked_shl(i as u32))
        .ok_or_else(|| invalid("unknown CRTC"))?;
    let initial = state(fd, crtc)?;
    if initial.valid == 0
        || initial.fb == 0
        || initial.mode.hdisplay == 0
        || initial.mode.vdisplay == 0
    {
        return Err(unsupported("CRTC has no active framebuffer"));
    }
    let mut outputs = Vec::new();
    outputs
        .try_reserve_exact(connectors.len())
        .map_err(io::Error::other)?;
    for id in connectors {
        // A zero count_modes may force a connector reprobe for a master.
        // Provide a one-element scratch array to avoid requesting a reprobe.
        let mut scratch = drm::Mode::default();
        let mut connector = drm::Connector {
            id,
            modes: std::ptr::from_mut(&mut scratch) as u64,
            mode_count: 1,
            ..Default::default()
        };
        drm::GET_CONNECTOR.call(fd, &mut connector)?;
        if connector.encoder == 0 {
            continue;
        }
        let mut encoder = drm::Encoder {
            id: connector.encoder,
            ..Default::default()
        };
        drm::GET_ENCODER.call(fd, &mut encoder)?;
        if encoder.crtc != crtc {
            continue;
        }
        if connector.status != 1 || encoder.possible & mask == 0 {
            return Err(unsupported("connector unavailable on its previous CRTC"));
        }
        outputs.push(Output {
            connector: id,
            kind: connector.kind,
            index: connector.kind_index,
            encoder: encoder.id,
            millimeters: [connector.mm_width, connector.mm_height],
        });
    }
    if outputs.is_empty() {
        return Err(unsupported("no active connector on CRTC"));
    }
    outputs.sort_unstable_by_key(|o| o.connector);
    let after = state(fd, crtc)?;
    if after.fb != initial.fb
        || after.valid != initial.valid
        || after.x != initial.x
        || after.y != initial.y
        || after.mode != initial.mode
    {
        return Err(io::ErrorKind::WouldBlock.into());
    }
    Ok(Route {
        crtc,
        fb: initial.fb,
        pos: [initial.x, initial.y],
        mode: initial.mode,
        outputs,
    })
}

impl Route {
    fn verify(&self, current: &Self, expected: u32) -> io::Result<()> {
        let mut left = self.mode;
        let mut right = current.mode;
        // The kernel can add USERDEF to a mode after SETCRTC. Do not
        // mistake that metadata for a different panel timing.
        left.kind = 0;
        right.kind = 0;
        if self.crtc != current.crtc
            || self.outputs != current.outputs
            || left != right
            || expected == 0
            || current.fb != expected
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "CRTC or connector changed",
            ));
        }
        Ok(())
    }

    fn set(&self, fd: BorrowedFd<'_>, expected: u32, target: u32, pos: [u32; 2]) -> io::Result<()> {
        if target == 0 {
            return Err(invalid("refusing to disable an active display"));
        }
        let current = capture(fd, self.crtc)?;
        self.verify(&current, expected)?;
        let mut connectors = ids(self.outputs.len() as u32)?;
        for (id, output) in connectors.iter_mut().zip(&self.outputs) {
            *id = output.connector;
        }
        let mut arg = drm::Crtc {
            crtc: self.crtc,
            fb: target,
            x: pos[0],
            y: pos[1],
            valid: 1,
            mode: self.mode,
            count: connectors.len() as u32,
            connectors: connectors.as_ptr() as u64,
            ..Default::default()
        };
        drm::SET_CRTC.call(fd, &mut arg)
    }
}

impl<'fd> DisplayFile<'fd> {
    pub fn active_crtcs(&self) -> io::Result<Vec<u32>> {
        let mut active = resources(self.0)?.0;
        let mut count = 0;
        for i in 0..active.len() {
            let crtc = state(self.0, active[i])?;
            if crtc.valid != 0 && crtc.fb != 0 {
                active[count] = active[i];
                count += 1;
            }
        }
        active.truncate(count);
        Ok(active)
    }

    /// Capture a display for which this process already owns the modeset
    /// and event loop. The caller chooses the CRTC explicitly.
    pub fn snapshot(&self, crtc: u32) -> io::Result<Snapshot<'fd>> {
        Ok(Snapshot {
            fd: self.0,
            route: capture(self.0, crtc)?,
        })
    }
}

impl Snapshot<'_> {
    pub fn crtc(&self) -> u32 {
        self.route.crtc
    }
    pub fn original_framebuffer(&self) -> u32 {
        self.route.fb
    }
    pub fn size(&self) -> [u16; 2] {
        [self.route.mode.hdisplay, self.route.mode.vdisplay]
    }
    pub fn outputs(&self) -> &[Output] {
        &self.route.outputs
    }
    /// Nominal mode interval. Measure actual refreshes from the event stream.
    pub fn nominal_period_ns(&self) -> Option<u64> {
        period(self.route.mode)
    }

    /// Synchronously select a new full-panel buffer on the original route.
    pub fn install(&self, expected: u32, framebuffer: u32) -> io::Result<()> {
        self.route.set(self.fd, expected, framebuffer, [0, 0])
    }
    /// Call only after draining page flips. Refuse to override a different
    /// owner's FB, an unrecognized mode, or a changed connector route.
    pub fn restore(&self, expected: u32) -> io::Result<()> {
        self.route
            .set(self.fd, expected, self.route.fb, self.route.pos)
    }
}

fn period(mode: drm::Mode) -> Option<u64> {
    if mode.clock == 0 || mode.htotal == 0 || mode.vtotal == 0 {
        return None;
    }
    let mut dots =
        u128::from(mode.htotal) * u128::from(mode.vtotal) * u128::from(mode.vscan.max(1));
    let mut khz = u128::from(mode.clock);
    if mode.flags & (1 << 4) != 0 {
        khz *= 2
    } // interlaced
    if mode.flags & (1 << 5) != 0 {
        dots *= 2
    } // double scan
    ((dots * 1_000_000 + khz / 2) / khz).try_into().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn non_sixty_hz_clocks_and_interlaced_modes() {
        let mut mode = drm::Mode {
            clock: 30_000,
            htotal: 1000,
            vtotal: 500,
            ..Default::default()
        };
        assert_eq!(period(mode), Some(16_666_667));
        mode.clock = 25_000;
        assert_eq!(period(mode), Some(20_000_000));
        mode.flags = 1 << 4;
        assert_eq!(period(mode), Some(10_000_000));
        mode.flags = 1 << 5;
        assert_eq!(period(mode), Some(40_000_000));
        mode.clock = 0;
        assert_eq!(period(mode), None);
    }
    #[test]
    fn stale_routes_and_other_owners_cannot_be_restored() {
        let route = || Route {
            crtc: 87,
            fb: 123,
            pos: [4, 8],
            mode: drm::Mode {
                clock: 28_000,
                ..Default::default()
            },
            outputs: vec![Output {
                connector: 64,
                kind: 16,
                index: 1,
                encoder: 88,
                millimeters: [50, 40],
            }],
        };
        let original = route();
        let mut current = route();
        current.fb = 321;
        current.mode.kind = 32;
        original.verify(&current, 321).unwrap();
        assert!(original.verify(&current, 123).is_err());
        current.outputs[0].connector = 60;
        assert!(original.verify(&current, 321).is_err());
        current = route();
        current.mode.clock += 1;
        assert!(original.verify(&current, 123).is_err());
        assert!(ids(u32::MAX).is_err());
    }
}
