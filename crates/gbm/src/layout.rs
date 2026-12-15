//! Checked, linear single-plane layouts. Reject modifiers we cannot describe.
use std::ffi::c_void;

const XR24: u32 = u32::from_le_bytes(*b"XR24");
const AR24: u32 = u32::from_le_bytes(*b"AR24");
const AB24: u32 = u32::from_le_bytes(*b"AB24");
const XB24: u32 = u32::from_le_bytes(*b"XB24");
const RG16: u32 = u32::from_le_bytes(*b"RG16");
const R8: u32 = u32::from_le_bytes(*b"R8  ");
const GR88: u32 = u32::from_le_bytes(*b"GR88");

pub const SCANOUT: u32 = 1;
pub const RENDERING: u32 = 4;
pub const WRITE: u32 = 8;
pub const LINEAR: u32 = 16;
pub const FD: u32 = 0x5503;
pub const FD_MODIFIER: u32 = 0x5504;

pub fn canonical(format: u32) -> u32 {
    match format {
        0 => XR24,
        1 => AR24,
        f => f,
    }
}

pub fn bpp(format: u32) -> Option<u32> {
    match canonical(format) {
        R8 => Some(8),
        RG16 | GR88 => Some(16),
        XR24 | AR24 | XB24 | AB24 => Some(32),
        _ => None,
    }
}

pub fn supported(format: u32, flags: u32, display: bool) -> bool {
    bpp(format).is_some()
        && flags & !(SCANOUT | RENDERING | WRITE | LINEAR) == 0
        && (flags & RENDERING == 0 || matches!(canonical(format), XR24 | AR24 | XB24 | AB24))
        && (flags & SCANOUT == 0
            || display && matches!(canonical(format), XR24 | AR24 | XB24 | AB24 | RG16))
}

pub unsafe fn accepts_linear(modifiers: *const u64, count: u32, flags: u32) -> bool {
    if modifiers.is_null() {
        return count == 0;
    }
    if count == 0 || flags & LINEAR != 0 || count as usize > isize::MAX as usize / 8 {
        return false;
    }
    // SAFETY: GBM callers provide count live u64 entries for this call.
    unsafe { std::slice::from_raw_parts(modifiers, count as usize) }.contains(&0)
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Import {
    pub fd: i32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: u32,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ImportModifier {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub num_fds: u32,
    pub fds: [i32; 4],
    pub strides: [i32; 4],
    pub offsets: [i32; 4],
    pub modifier: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct Layout {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub stride: u32,
    pub offset: u32,
    pub flags: u32,
    pub bytes: u32,
    pub cpp: u32,
}

impl Layout {
    pub fn linear(width: u32, height: u32, format: u32, flags: u32, display: bool) -> Option<Self> {
        if !supported(format, flags, display) || width == 0 || height == 0 {
            return None;
        }
        let cpp = bpp(format)? / 8;
        let stride = width.checked_mul(cpp)?.checked_next_multiple_of(64)?;
        Some(Self {
            width,
            height,
            format: canonical(format),
            stride,
            offset: 0,
            flags,
            bytes: stride.checked_mul(height)?,
            cpp,
        })
    }

    pub fn with_pitch(mut self, stride: u32, offset: u32) -> Option<Self> {
        let row = self.width.checked_mul(self.cpp)?;
        if stride < row || !stride.is_multiple_of(self.cpp) || !offset.is_multiple_of(self.cpp) {
            return None;
        }
        if self.flags & RENDERING != 0 && (!stride.is_multiple_of(64) || !offset.is_multiple_of(64))
        {
            return None;
        }
        self.stride = stride;
        self.offset = offset;
        self.bytes = stride.checked_mul(self.height)?;
        offset.checked_add(self.bytes)?;
        Some(self)
    }

    pub unsafe fn imported(
        kind: u32,
        data: *const c_void,
        flags: u32,
        display: bool,
    ) -> Option<(Self, i32)> {
        if data.is_null() {
            return None;
        }
        let (fd, w, h, format, stride, offset) = match kind {
            FD => {
                // SAFETY: FD selects the C gbm_import_fd_data type.
                let d = unsafe { data.cast::<Import>().read() };
                (d.fd, d.width, d.height, d.format, d.stride, 0)
            }
            FD_MODIFIER => {
                // SAFETY: FD_MODIFIER selects gbm_import_fd_modifier_data.
                let d = unsafe { data.cast::<ImportModifier>().read() };
                if d.num_fds != 1 || d.modifier != 0 {
                    return None;
                }
                (
                    d.fds[0],
                    d.width,
                    d.height,
                    d.format,
                    d.strides[0].try_into().ok()?,
                    d.offsets[0].try_into().ok()?,
                )
            }
            _ => return None,
        };
        if fd < 0 {
            return None;
        }
        Some((
            Self::linear(w, h, format, flags, display)?.with_pitch(stride, offset)?,
            fd,
        ))
    }
}
