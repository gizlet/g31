//! The selected read and draw buffers are framebuffer state. A recorded
//! command keeps the active routing even if the application switches it.
use super::*;

const BACK: u32 = 0x0405;
const NONE: u32 = 0;

impl Bindings {
    fn route(&self, point: u32) -> u32 {
        if self.id(point) == Ok(0) {
            let selected = if point == READ {
                self.default_read
            } else {
                self.default_draw
            };
            selected.unwrap_or(BACK)
        } else {
            self.frame(point).map_or(NONE, |f| {
                let disabled = if point == READ {
                    f.read_none
                } else {
                    f.draw_none
                };
                if disabled { NONE } else { COLOR0 }
            })
        }
    }
    pub(in crate::gl) fn read_color(&self) -> bool {
        self.route(READ) != NONE
    }
    pub(in crate::gl) fn draw_color(&self) -> bool {
        self.route(DRAW) != NONE
    }
    pub(in crate::gl) fn selection(&self, read: bool) -> i32 {
        self.route(if read { READ } else { DRAW }) as i32
    }
    fn route_to(&mut self, point: u32, mode: u32) -> Result<()> {
        let default = self.id(point)? == 0;
        // One color attachment, with BACK denoting the vendor's current
        // default image. A valid selector used on the wrong target is
        // distinct from a token outside the attachment namespace.
        if !matches!(mode, NONE | BACK | COLOR0) {
            return Err(INVALID_ENUM);
        }
        if matches!((default, mode), (true, COLOR0) | (false, BACK)) {
            return Err(INVALID_OPERATION);
        }
        if default {
            if point == READ {
                self.default_read = Some(mode);
            } else {
                self.default_draw = Some(mode);
            }
        } else {
            let frame = self.frame_mut(point)?;
            if point == READ {
                frame.read_none = mode == NONE;
            } else {
                frame.draw_none = mode == NONE;
            }
        }
        Ok(())
    }
}
pub(super) extern "C" fn read(mode: u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        c.frames.route_to(READ, mode)
    })
}
pub(super) extern "C" fn draw(mode: u32) {
    current(|c| {
        if c.client != Client::Desktop || c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        c.frames.route_to(DRAW, mode)
    })
}
pub(super) unsafe extern "C" fn draw_many(count: i32, names: *const u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        if !(0..=1).contains(&count) || count == 1 && names.is_null() {
            return Err(INVALID_VALUE);
        }
        if count == 0 && c.frames.draw == 0 && c.client == Client::Es {
            return Err(INVALID_OPERATION);
        }
        // SAFETY: the one-buffer limit is checked before reading the sole selector.
        let mode = if count == 0 {
            NONE
        } else {
            unsafe { names.read_unaligned() }
        };
        c.frames.route_to(DRAW, mode)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_routes_are_preserved_when_rebinding_the_same_fbo() {
        let mut f = Bindings::default();
        assert_eq!(f.route(DRAW), BACK);
        f.route_to(READ, NONE).unwrap();
        for i in [1, 2] {
            f.names.map.insert(i, Some(Frame::default()));
        }
        f.draw = 1;
        f.read = 2;
        f.route_to(DRAW, NONE).unwrap();
        assert!(!f.draw_color() && f.read_color());
        f.draw = 2;
        f.read = 1;
        assert_eq!(f.route(READ), COLOR0);
        assert!(f.draw_color());
        f.route_to(READ, NONE).unwrap();
        assert_eq!(f.route_to(READ, BACK), Err(INVALID_OPERATION));
        assert_eq!(f.route_to(DRAW, COLOR0 + 1), Err(INVALID_ENUM));
        f.draw = 1;
        assert!(!f.draw_color() && !f.read_color());
        f.read = 0;
        f.draw = 0;
        assert!(!f.read_color() && f.draw_color());
        assert_eq!(f.route_to(DRAW, COLOR0), Err(INVALID_OPERATION));
        assert_eq!(f.route(DRAW), BACK);
    }
}
