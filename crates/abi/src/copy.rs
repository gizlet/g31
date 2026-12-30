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
    /// The layer of an array or the slice of a volume. Has no meaning for other
    /// targets, where an older library leaves these bytes undefined.
    pub layer: u16,
}

/// GL_TEXTURE_2D_ARRAY and GL_TEXTURE_3D.
const fn has_layers(target: u32) -> bool {
    matches!(target, 0x8c1a | 0x806f)
}

impl Request {
    /// `glCopyTexSubImage2D`. A target of the other command is refused later,
    /// like an unknown one.
    pub fn part(target: u32, level: i32, dst: [i32; 2], rect: [i32; 4]) -> Self {
        Self {
            target: if has_layers(target) { 0 } else { target },
            level,
            internal: 0,
            border: 0,
            rect,
            dst,
            sub: true,
            layer: 0,
        }
    }

    /// `glCopyTexSubImage3D`.
    pub fn part_of_layer(target: u32, level: i32, dst: [i32; 3], rect: [i32; 4]) -> Self {
        let [x, y, layer] = dst;
        Self {
            target: if has_layers(target) { target } else { 0 },
            // No texture has a layer with the highest number.
            layer: u16::try_from(layer).unwrap_or(u16::MAX),
            ..Self::part(0, level, [x, y], rect)
        }
    }

    /// The layer to write, if the target has any.
    pub fn layer(&self) -> Option<u16> {
        has_layers(self.target).then_some(self.layer)
    }

    /// Check arguments before acquiring a default image. Source coordinates
    /// can be negative. Only the intersection with that image may be read.
    pub fn validate(&self) -> Result<(), u32> {
        // GL_TEXTURE_2D or one face of the cube map.
        let layered = self.sub && has_layers(self.target);
        if !matches!(self.target, 0x0de1 | 0x8515..=0x851a) && !layered {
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
            layer: 0,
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

    #[test]
    fn each_command_takes_its_own_targets() {
        // Libraries that do not know the layer pass the same number of bytes.
        assert_eq!(size_of::<Request>(), 44);
        let rect = [0, 0, 1, 1];
        for target in [0x8c1a, 0x806f] {
            let flat = Request::part(target, 0, [0; 2], rect);
            assert_eq!((flat.validate(), flat.layer()), (Err(0x500), None));
            let deep = Request::part_of_layer(target, 0, [2, 3, 4], rect);
            assert_eq!((deep.validate(), deep.layer()), (Ok(()), Some(4)));
            assert_eq!((deep.dst, deep.sub), ([2, 3], true));
            let define = Request {
                sub: false,
                dst: [0; 2],
                ..deep
            };
            assert_eq!(define.validate(), Err(0x500));
            for layer in [-1, i32::MIN, 1 << 16, i32::MAX] {
                let none = Request::part_of_layer(target, 0, [0, 0, layer], rect);
                assert_eq!(none.layer(), Some(u16::MAX));
            }
        }
        for target in [0xde1, 0x8515, 0x8513, 0] {
            let deep = Request::part_of_layer(target, 0, [0; 3], rect);
            assert_eq!((deep.validate(), deep.layer()), (Err(0x500), None));
        }
        assert_eq!(Request::part(0xde1, 0, [0; 2], rect).validate(), Ok(()));
    }
}
