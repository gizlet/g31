//! Private import records. Descriptors borrow fds only during import.
//! Description queries write -1 for fds. Each export transfers a fresh fd.
use super::Handle;

pub const NV12: u32 = u32::from_le_bytes(*b"NV12");
pub const FORMATS: [u32; 5] = [
    u32::from_le_bytes(*b"XR24"),
    u32::from_le_bytes(*b"AR24"),
    u32::from_le_bytes(*b"XB24"),
    u32::from_le_bytes(*b"AB24"),
    NV12,
];
pub const INVALID: u64 = 0x00ff_ffff_ffff_ffff;
/// Sentinel passed to `Interop::create_fence` by `g31-egl` to snapshot the
/// current thread's already-submitted detached GL fences without blocking.
pub const CURRENT_FENCE_FD: i32 = -2;
/// Sentinel timeout passed to `Interop::wait_fence` by `g31-egl` to attach a
/// published native fence as a GPU-side server wait on the current GL context.
pub const ATTACH_SERVER_WAIT: u64 = u64::MAX - 1;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plane {
    pub fd: i32,
    pub offset: u32,
    pub stride: u32,
    pub pad: u32,
    pub modifier: u64,
}
impl Default for Plane {
    fn default() -> Self {
        Self {
            fd: -1,
            offset: 0,
            stride: 0,
            pad: 0,
            modifier: INVALID,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ImageDesc {
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub count: u32,
    pub colorspace: u32,
    pub range: u32,
    pub horizontal: u32,
    pub vertical: u32,
    pub planes: [Plane; 4],
}

impl ImageDesc {
    /// End of the last accessed row. Each plane has its own base and pitch.
    pub fn end(&self, index: usize) -> Option<u64> {
        if self.width == 0
            || self.height == 0
            || !FORMATS.contains(&self.format)
            || self.count != if self.format == NV12 { 2 } else { 1 }
            || index >= self.count as usize
        {
            return None;
        }
        let p = self.planes[index];
        let (row, rows, alignment) = match (self.format, index) {
            (NV12, 0) => (self.width, self.height, 1),
            (NV12, 1) => (
                self.width.div_ceil(2).checked_mul(2)?,
                self.height.div_ceil(2),
                2,
            ),
            _ => (self.width.checked_mul(4)?, self.height, 4),
        };
        if p.pad != 0
            || p.stride < row
            || !p.offset.is_multiple_of(alignment)
            || !p.stride.is_multiple_of(alignment)
        {
            return None;
        }
        u64::from(p.offset)
            .checked_add(u64::from(rows - 1) * u64::from(p.stride))?
            .checked_add(u64::from(row))
    }
}

#[repr(C)]
pub struct Interop {
    pub render_fd: unsafe extern "C" fn(Handle) -> i32,
    pub import_image: unsafe extern "C" fn(Handle, *const ImageDesc) -> Handle,
    pub describe_image: unsafe extern "C" fn(Handle, *mut ImageDesc) -> bool,
    pub export_image: extern "C" fn(Handle, u32) -> i32,
    pub destroy_image: extern "C" fn(Handle) -> bool,
    pub create_fence: unsafe extern "C" fn(Handle, i32) -> Handle,
    pub export_fence: extern "C" fn(Handle) -> i32,
    pub wait_fence: extern "C" fn(Handle, u64) -> i32,
    pub destroy_fence: extern "C" fn(Handle) -> bool,
    pub tag_linear: unsafe extern "C" fn(i32, *const ImageDesc) -> Handle,
    pub untag_linear: extern "C" fn(Handle) -> bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_chroma_layout_and_lp64() {
        assert_eq!(size_of::<Plane>(), 24);
        assert_eq!(size_of::<ImageDesc>(), 128);
        assert_eq!(size_of::<Interop>(), 88);
        let mut d = ImageDesc {
            width: 641,
            height: 481,
            format: NV12,
            count: 2,
            ..Default::default()
        };
        d.planes[0].stride = 704;
        d.planes[0].offset = 128;
        d.planes[1].stride = 768;
        d.planes[1].offset = 4096;
        assert_eq!(d.end(0), Some(128 + 704 * 480 + 641));
        assert_eq!(d.end(1), Some(4096 + 768 * 240 + 642));
        d.planes[1].stride = 641;
        assert_eq!(d.end(1), None);
        assert_eq!(d.end(2), None);
    }
}
