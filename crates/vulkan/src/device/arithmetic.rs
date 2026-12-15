//! Shader input and layout features are enabled per logical device.
use super::*;

#[derive(Default, Clone, Copy)]
pub(super) struct Enabled {
    pub standard_layout: bool,
    pub dot: bool,
    pub int8: bool,
    pub int16: bool,
}
impl Enabled {
    // Scalar packed bytes need no shaderInt8. True byte/halfword vectors
    // do, even though their push and storage interfaces contain only u32.
    pub(super) fn dot_bytes(self, info: g31_abi::DotInfo, maintenance4: bool) -> Result<usize> {
        if !matches!(info.width, 8 | 16 | 32)
            || !(2..=4).contains(&info.components)
            || info.packed > 1
            || info.maintenance4 > 1
            || info.packed == 1 && (info.width, info.components) != (8, 4)
        {
            return Err(INVALID);
        }
        if !self.dot
            || info.maintenance4 == 1 && !maintenance4
            || info.width == 8 && info.packed == 0 && !self.int8
            || info.width == 16 && !self.int16
        {
            return Err(UNSUPPORTED);
        }
        let words = (info.width * info.components).div_ceil(32);
        Ok(((2 * words + 1) * 4) as usize)
    }
}
