//! The selected read and draw buffers are framebuffer state. A recorded
//! command keeps the active routing even if the application switches it.
use super::*;

const BACK: u32 = 0x0405;
const NONE: u32 = 0;

const OFF: u8 = u8::MAX;

/// The permutation identifies tilebuffer slots until the pass ends. Merely
/// disabling a slot is per-draw state and never reassigns previous draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Routes {
    pub read: u8,
    pub map: [u8; 8],
    pub active: u8,
}
impl Default for Routes {
    fn default() -> Self {
        Self {
            read: 0,
            map: [0, 1, 2, 3, 4, 5, 6, 7],
            active: 1,
        }
    }
}
fn selector(mode: u32, default: bool) -> Result<u8> {
    match mode {
        NONE => Ok(OFF),
        BACK if default => Ok(0),
        COLOR0..=COLOR7 if !default => Ok((mode - COLOR0) as u8),
        BACK | COLOR0..=0x8cff => Err(INVALID_OPERATION),
        _ => Err(INVALID_ENUM),
    }
}
impl Routes {
    fn with_draw(mut self, client: Client, modes: &[u32]) -> Result<Self> {
        self.active = 0;
        for (i, &mode) in modes.iter().enumerate() {
            let slot = selector(mode, false)?;
            if slot == OFF {
                continue;
            }
            let pos = self
                .map
                .iter()
                .position(|&v| v == slot)
                .ok_or(INVALID_OPERATION)?;
            if self.active & (1 << pos) != 0 || client == Client::Es && i != usize::from(slot) {
                return Err(INVALID_OPERATION);
            }
            self.map.swap(i, pos);
            self.active |= 1 << i;
        }
        Ok(self)
    }
}
impl Frame {
    pub(super) fn read_attachment(&self) -> Option<&Attachment> {
        self.colors.get(usize::from(self.routes.read))?.as_ref()
    }
    pub(super) fn draw_attachment(&self, index: usize) -> Option<&Attachment> {
        self.colors[usize::from(self.routes.map[index])].as_ref()
    }
    pub(super) fn refresh_attached(&mut self) {
        self.attached_mask = (0..8).fold(0, |bits, i| {
            bits | (u8::from(self.draw_attachment(i).is_some()) << i)
        });
    }
    #[inline]
    pub(super) fn attached(&self) -> u8 {
        self.attached_mask
    }
}
impl Bindings {
    pub(in crate::gl) fn selection(&self, read: bool, index: usize) -> i32 {
        let point = if read { READ } else { DRAW };
        let value = if self.id(point) == Ok(0) {
            if read {
                self.default_read.unwrap_or(BACK)
            } else if index == 0 {
                self.default_draw.unwrap_or(BACK)
            } else {
                NONE
            }
        } else {
            self.frame(point).map_or(NONE, |f| {
                let r = f.routes;
                if read && r.read != OFF {
                    COLOR0 + u32::from(r.read)
                } else if !read && r.active & (1 << index) != 0 {
                    COLOR0 + u32::from(r.map[index])
                } else {
                    NONE
                }
            })
        };
        value as i32
    }
    pub(in crate::gl) fn read_color(&self) -> bool {
        if self.read == 0 {
            self.default_read != Some(NONE)
        } else {
            self.frame(READ)
                .is_ok_and(|f| f.read_attachment().is_some())
        }
    }
    #[inline]
    pub(in crate::gl) fn require_draw_slots(&self) -> Result<(u8, u8)> {
        if self.draw == 0 {
            let s = u8::from(self.default_draw != Some(NONE));
            return Ok((s, s));
        }
        let f = self.frame(DRAW)?;
        if f.status() != COMPLETE {
            return Err(INVALID_FRAMEBUFFER);
        }
        Ok((f.routes.active, f.attached() & f.routes.active))
    }
    /// What the targets of a complete framebuffer hold. Of the window that is
    /// not known before the end of the pass.
    #[inline]
    pub(in crate::gl) fn targets(&self) -> Targets {
        if self.draw == 0 {
            return Targets::default();
        }
        let Ok(frame) = self.frame(DRAW) else {
            return Targets::default();
        };
        let held = frame.held.get();
        if held == Targets::default() {
            return held;
        }
        let drawn = frame.attached() & frame.routes.active;
        let first = drawn.trailing_zeros() as usize;
        let routed = |held: u8| {
            (0..8).fold(0, |bits, slot| {
                let from = if drawn >> slot & 1 != 0 { slot } else { first };
                let image = frame.routes.map.get(from).copied().unwrap_or(0);
                bits | (held >> image & 1) << slot
            })
        };
        Targets {
            opaque: routed(held.opaque),
            half_floats: routed(held.half_floats),
        }
    }
    pub(in crate::gl) fn selected_slots(&self) -> u8 {
        if self.draw == 0 {
            u8::from(self.default_draw != Some(NONE))
        } else {
            self.frame(DRAW).map_or(0, |f| f.routes.active)
        }
    }
    pub(in crate::gl) fn draw_slots(&self) -> u8 {
        if self.draw == 0 {
            u8::from(self.default_draw != Some(NONE))
        } else {
            self.frame(DRAW)
                .map_or(0, |f| f.attached() & f.routes.active)
        }
    }
    pub(in crate::gl) fn all_slots(&self) -> u8 {
        if self.draw == 0 {
            1
        } else {
            self.frame(DRAW).map_or(0, Frame::attached)
        }
    }
}
impl Binding {
    pub(in crate::gl) fn apply_read_buffer(&mut self, mode: u32) -> Result<()> {
        let slot = selector(mode, self.frames.read == 0)?;
        if self.frames.read == 0 {
            self.frames.default_read = Some(mode);
        } else {
            self.frames.frame_mut(READ)?.routes.read = slot;
        }
        Ok(())
    }

    pub(in crate::gl) fn apply_draw_buffers(&mut self, modes: &[u32], plural: bool) -> Result<()> {
        if plural && self.client == Client::Desktop {
            // The plural API only accepts individual window buffers, never
            // selectors that may refer to more than one stereo image.
            if modes.iter().any(|m| matches!(m, 0x404..=0x408)) {
                return Err(INVALID_ENUM);
            }
            if self.frames.draw == 0
                && modes.first() == Some(&0x402)
                && modes[1..].iter().all(|&m| m == NONE)
            {
                self.frames.default_draw = Some(0x402);
                return Ok(());
            }
        }

        update(self, modes)
    }
}
pub(super) extern "C" fn read(mode: u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if c.compatibility {
            super::super::legacy::read_buffer(c, mode)
        } else {
            c.apply_read_buffer(mode)
        }
    })
}
fn update(c: &mut Binding, modes: &[u32]) -> Result<()> {
    if c.frames.draw == 0 {
        if c.client == Client::Es && modes.len() != 1 || modes.len() > 1 {
            return Err(INVALID_OPERATION);
        }
        let mode = modes.first().copied().unwrap_or(NONE);
        selector(mode, true)?;
        c.frames.default_draw = Some(mode);
    } else {
        let old = c.frames.frame(DRAW)?.routes;
        let new = old.with_draw(c.client, modes)?;
        vertex::flush_copy_target(c, true)?;
        if vertex::has_work(c) {
            let f = c.frames.frame(DRAW)?;
            let prior = vertex::written_slots(c);
            // Even a stable permutation needs a pass boundary if two
            // successive slots select different names for the same image.
            if old.map != new.map || prior != 0 && f.aliases(prior | new.active) {
                flush_current(c)?
            }
        }
        let f = c.frames.frame_mut(DRAW)?;
        f.routes = new;
        f.refresh_attached();
    }
    Ok(())
}
pub(super) extern "C" fn draw(mode: u32) {
    current(|c| {
        if c.client != Client::Desktop || c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if c.compatibility {
            super::super::legacy::draw_buffer(c, mode)
        } else {
            c.apply_draw_buffers(&[mode], false)
        }
    })
}
pub(super) unsafe extern "C" fn draw_many(count: i32, names: *const u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if !(0..=8).contains(&count) || count > 0 && names.is_null() {
            return Err(INVALID_VALUE);
        }
        let mut modes = [NONE; 8];
        for (i, mode) in modes[..count as usize].iter_mut().enumerate() {
            // SAFETY: count is bounded and the application supplies count GLenum values.
            *mode = unsafe { names.add(i).read_unaligned() };
        }
        let modes = &modes[..count as usize];
        if c.compatibility {
            super::super::legacy::draw_buffers(c, modes)
        } else {
            c.apply_draw_buffers(modes, true)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_permutation_is_stable_across_holes_and_rejects_duplicates() {
        let r = Routes::default();
        let route = [COLOR7, NONE, COLOR0];
        let d = r.with_draw(Client::Desktop, &route).unwrap();
        assert_eq!(d.map, [7, 1, 0, 3, 4, 5, 6, 2]);
        assert_eq!(d.active, 5);
        assert_eq!(d.with_draw(Client::Desktop, &[]).unwrap().map, d.map);
        assert_eq!(r.with_draw(Client::Es, &route), Err(INVALID_OPERATION));
        assert_eq!(
            d.with_draw(Client::Desktop, &[COLOR7, COLOR7]),
            Err(INVALID_OPERATION)
        );
        assert_eq!(
            r.with_draw(Client::Es, &[NONE, COLOR0 + 1]).unwrap().active,
            2
        );
    }
    #[test]
    fn independent_routes_are_preserved_when_rebinding_the_same_fbo() {
        let mut f = Bindings::default();
        assert_eq!(f.selection(false, 0), BACK as i32);
        f.default_read = Some(NONE);
        for i in [1, 2] {
            f.names.map.insert(i, Some(Frame::default()));
        }
        f.draw = 1;
        f.read = 2;
        f.frame_mut(DRAW).unwrap().routes.active = 0;
        f.frame_mut(READ).unwrap().routes.read = 7;
        assert_eq!(f.selection(true, 0), COLOR7 as i32);
        assert_eq!(f.selection(false, 0), 0);
        f.draw = 2;
        f.read = 1;
        assert_eq!(f.selection(true, 0), COLOR0 as i32);
        assert_eq!(f.selection(false, 0), COLOR0 as i32);
        assert_eq!(selector(BACK, false), Err(INVALID_OPERATION));
        assert_eq!(selector(COLOR0, true), Err(INVALID_OPERATION));
        f.read = 0;
        assert!(!f.read_color());
    }
}
