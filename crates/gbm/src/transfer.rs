//! Rectangular CPU staging maps. A partial write never touches row padding
//! or pixels outside the requested region, even after concurrent disjoint maps.
use super::{Bo, abi, layout, reject};
use std::{ffi::c_void, ptr::null_mut};

const READ: u32 = 1;
const WRITE: u32 = 2;

struct Map {
    owner: *mut Bo,
    start: u64,
    row: u32,
    write: bool,
    data: Vec<u8>,
}

impl Map {
    fn new(bo: *mut Bo, layout: layout::Layout, rect: [u32; 4], flags: u32) -> Option<Self> {
        let [x, y, w, h] = rect;
        if flags == 0
            || flags & !(READ | WRITE) != 0
            || w == 0
            || h == 0
            || x.checked_add(w)? > layout.width
            || y.checked_add(h)? > layout.height
        {
            return None;
        }
        let row = w.checked_mul(layout.cpp)?;
        let bytes = row.checked_mul(h)? as usize;
        let start = u64::from(layout.offset)
            + u64::from(y) * u64::from(layout.stride)
            + u64::from(x) * u64::from(layout.cpp);
        let mut data = Vec::new();
        data.try_reserve_exact(bytes).ok()?;
        data.resize(bytes, 0);
        Some(Self {
            owner: bo,
            start,
            row,
            write: flags & WRITE != 0,
            data,
        })
    }

    fn transfer(&mut self, bo: &Bo, write: bool) -> bool {
        let stride = bo.layout.stride;
        let chunk = if self.row == stride {
            self.data.len()
        } else {
            self.row as usize
        };
        for (i, row) in self.data.chunks_mut(chunk).enumerate() {
            let offset = self.start + i as u64 * u64::from(stride);
            // SAFETY: one checked row (or contiguous block), map retained for the copy.
            if unsafe { (bo.core.transfer)(bo.storage, offset, row.as_mut_ptr(), row.len(), write) }
                != 0
            {
                return false;
            }
        }
        true
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_map(
    bo: *mut Bo,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    flags: u32,
    stride: *mut u32,
    map_data: *mut *mut c_void,
) -> *mut c_void {
    // SAFETY: live borrowed BO; caller supplies writable stride and map_data.
    let Some(b) = (unsafe { bo.as_ref() }) else {
        return reject(null_mut(), libc::EINVAL);
    };
    if map_data.is_null() || stride.is_null() {
        return reject(null_mut(), libc::EINVAL);
    }
    let Some(mut map) = Map::new(bo, b.layout, [x, y, width, height], flags) else {
        return reject(null_mut(), libc::EINVAL);
    };
    if flags & READ != 0 && !map.transfer(b, false) {
        return reject(null_mut(), libc::EIO);
    }
    let row = map.row;
    let ptr = map.data.as_mut_ptr();
    let raw = abi::allocate(map);
    if raw.is_null() {
        return reject(null_mut(), libc::ENOMEM);
    }
    // SAFETY: only publish a complete mapping after all transfers succeeded.
    unsafe {
        stride.write(row);
        map_data.write(raw.cast());
    }
    ptr.cast()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_unmap(bo: *mut Bo, map_data: *mut c_void) {
    let raw = map_data.cast::<Map>();
    // SAFETY: matching map_data token is returned exactly once by its owner.
    let (Some(map), Some(b)) = (unsafe { raw.as_mut() }, unsafe { bo.as_ref() }) else {
        return;
    };
    if map.owner != bo {
        return reject((), libc::EINVAL);
    }
    if map.write && !map.transfer(b, true) {
        reject((), libc::EIO);
    }
    // SAFETY: this map has no remaining caller references after unmap.
    unsafe { abi::release(raw) }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn gbm_bo_write(bo: *mut Bo, src: *const c_void, count: usize) -> i32 {
    // SAFETY: source remains readable and the BO live through this copy.
    let Some(b) = (unsafe { bo.as_ref() }) else {
        return reject(-1, libc::EINVAL);
    };
    if b.layout.flags & layout::WRITE == 0
        || src.is_null()
        || count == 0
        || count > b.layout.bytes as usize
    {
        return reject(-1, libc::EINVAL);
    }
    unsafe {
        (b.core.transfer)(
            b.storage,
            b.layout.offset.into(),
            src.cast_mut().cast(),
            count,
            true,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn subrectangle_staging_excludes_adjacent_pixels() {
        let layout = layout::Layout::linear(17, 4, 0, 0, false)
            .unwrap()
            .with_pitch(128, 64)
            .unwrap();
        let map = Map::new(null_mut(), layout, [3, 1, 4, 2], READ | WRITE).unwrap();
        assert_eq!((map.start, map.row, map.data.len()), (204, 16, 32));
        for rect in [
            [17, 0, 1, 1],
            [1, 0, u32::MAX, 1],
            [0, 0, 1, 0],
            [0, 3, 17, 2],
        ] {
            assert!(Map::new(null_mut(), layout, rect, READ).is_none());
        }
        for flags in [0, 4, u32::MAX] {
            assert!(Map::new(null_mut(), layout, [0, 0, 1, 1], flags).is_none());
        }
    }
}
