//! A synchronous framebuffer-to-texture transfer. The source rectangle is
//! in GL coordinates, independent of the client's pixel pack/unpack state.

/// Apply one already resolved command. Never stored by the core.
pub type Apply = extern "C" fn(Request);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub target: u32,
    pub level: i32,
    pub internal: u32,
    pub border: i32,
    pub rect: [i32; 4],
    pub dst: [i32; 2],
    pub sub: bool,
}

impl Request {
    /// Check arguments before acquiring a default image. Source coordinates
    /// can be negative. Only the intersection with that image may be read.
    pub fn validate(&self) -> Result<(), u32> {
        // GL_TEXTURE_2D or one face of the cube map.
        if !matches!(self.target, 0x0de1 | 0x8515..=0x851a) {
            return Err(0x500);
        }
        if !(0..=14).contains(&self.level) || self.border != 0 {
            return Err(0x501);
        }
        let max = 16_384 >> self.level;
        for (i, &dst) in self.dst.iter().enumerate() {
            let n = self.rect[i + 2];
            if dst < 0 || n < 0 || dst.checked_add(n).is_none_or(|end| end > max) {
                return Err(0x501);
            }
        }
        if self.sub && self.internal != 0 || !self.sub && self.dst != [0; 2] {
            return Err(0x502);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_destination_extents_are_bounded_by_the_mip_level() {
        let req = Request {
            target: 0xde1,
            level: 14,
            internal: 0,
            border: 0,
            rect: [i32::MIN, i32::MAX, 1, 1],
            dst: [0, 0],
            sub: true,
        };
        assert_eq!(req.validate(), Ok(()));
        for dst in [[0, -1], [i32::MAX, 0], [1, 0], [0, 1]] {
            assert_eq!(Request { dst, ..req }.validate(), Err(0x501));
        }
        for level in [-1, 15, i32::MAX] {
            assert_eq!(Request { level, ..req }.validate(), Err(0x501));
        }
        for target in 0x8515..=0x851a {
            assert_eq!(Request { target, ..req }.validate(), Ok(()));
        }
        for target in [0, 0x8513, 0x8514, 0x851b] {
            assert_eq!(Request { target, ..req }.validate(), Err(0x500));
        }
        assert_eq!(Request { internal: 1, ..req }.validate(), Err(0x502));
    }
}
