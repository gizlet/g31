//! Non-persistent mapping and copies of the GL upload store. Commands have
//! already captured their inputs, so a mapping never aliases a queued draw.
//! Explicit mappings publish only the ranges the client flushes.
use super::*;
use std::ops::Range;

const READ: u32 = 1;
const WRITE: u32 = 2;
const INVALIDATE_RANGE: u32 = 4;
const INVALIDATE_BUFFER: u32 = 8;
const EXPLICIT: u32 = 16;
const UNSYNCHRONIZED: u32 = 32;
const READ_ONLY: u32 = 0x88b8;
const WRITE_ONLY: u32 = 0x88b9;
const READ_WRITE: u32 = 0x88ba;

static MAPPED_BUFFERS: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub(super) fn any_mapped() -> bool {
    MAPPED_BUFFERS.load(Ordering::Acquire) != 0
}

pub(super) struct Mapping {
    staging: Vec<u8>,
    budget_len: usize,
    start: usize,
    offset: usize,
    len: usize,
    access: u32,
    budget: Arc<AtomicUsize>,
}
impl Drop for Mapping {
    fn drop(&mut self) {
        MAPPED_BUFFERS.fetch_sub(1, Ordering::AcqRel);
        self.budget.fetch_sub(self.budget_len, Ordering::AcqRel);
    }
}
fn range(offset: isize, len: isize, capacity: usize) -> Result<Range<usize>> {
    let start = usize::try_from(offset).map_err(|_| INVALID_VALUE)?;
    let n = usize::try_from(len).map_err(|_| INVALID_VALUE)?;
    let end = start
        .checked_add(n)
        .filter(|&end| end <= capacity)
        .ok_or(INVALID_VALUE)?;
    Ok(start..end)
}

impl Mapping {
    fn new(store: &mut Bytes, r: Range<usize>, access: u32) -> Result<Self> {
        if access
            & !(READ | WRITE | INVALIDATE_RANGE | INVALIDATE_BUFFER | EXPLICIT | UNSYNCHRONIZED)
            != 0
        {
            return Err(INVALID_VALUE);
        }
        if r.is_empty()
            || access & (READ | WRITE) == 0
            || store.mapping.is_some()
            || access & READ != 0
                && access & (INVALIDATE_RANGE | INVALIDATE_BUFFER | UNSYNCHRONIZED) != 0
            || access & EXPLICIT != 0 && access & WRITE == 0
        {
            return Err(INVALID_OPERATION);
        }
        // GL requires an aligned base (mapped pointer minus byte offset).
        // Include alignment slack in the same bounded share-group budget.
        let size = r.len().checked_add(63).ok_or(OUT_OF_MEMORY)?;
        let budget = store.budget.clone();
        budget
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                n.checked_add(size).filter(|&total| total <= LIMIT)
            })
            .map_err(|_| OUT_OF_MEMORY)?;
        // Reuse this buffer's own staging allocation across map/unmap cycles
        // to avoid per-frame mmap/munmap + demand-zero page faults while never
        // exposing bytes from another buffer.
        let mut staging = std::mem::take(&mut store.cached_staging);
        if staging.capacity() < size {
            let need = size - staging.len();
            if staging.try_reserve_exact(need).is_err() {
                budget.fetch_sub(size, Ordering::AcqRel);
                store.cached_staging = staging;
                return Err(OUT_OF_MEMORY);
            }
        }
        if staging.len() < size {
            staging.resize(size, 0);
        } else {
            staging.truncate(size);
        }
        let start = r.start.wrapping_sub(staging.as_ptr() as usize) & 63;
        if access & (INVALIDATE_RANGE | INVALIDATE_BUFFER) == 0 {
            staging[start..start + r.len()].copy_from_slice(&store.data[r.clone()]);
        }
        MAPPED_BUFFERS.fetch_add(1, Ordering::AcqRel);
        Ok(Self {
            staging,
            budget_len: size,
            start,
            offset: r.start,
            len: r.len(),
            access,
            budget,
        })
    }
    fn pointer(&mut self) -> Handle {
        self.staging.as_mut_ptr().wrapping_add(self.start).cast()
    }
    fn publish(&self, bytes: &mut [u8], r: Range<usize>) {
        bytes[self.offset + r.start..self.offset + r.end]
            .copy_from_slice(&self.staging[self.start + r.start..self.start + r.end]);
    }
}

impl Bytes {
    /// What `unmap` is going to write, and where, if it does not have to look
    /// at the rest of the buffer.
    fn written_by_unmap(&self) -> Option<(usize, &[u8])> {
        let map = self.mapping.as_ref()?;
        let bytes = &map.staging[map.start..map.start + map.len];
        (map.access & (WRITE | EXPLICIT) == WRITE).then_some((map.offset, bytes))
    }
    pub(super) fn unmap(&mut self, upload: Option<uploads::Upload<'_>>) -> Result<()> {
        const MAX_CACHED_STAGING: usize = 8 << 20;
        const STATIC_DRAW: u32 = 0x88e4;
        let mut map = self.mapping.take().ok_or(INVALID_OPERATION)?;
        if map.access & (WRITE | EXPLICIT) == WRITE {
            self.overwrite(map.offset..map.offset + map.len)?;
            let whole = map.offset == 0 && map.len == self.data.len() && map.start == 0;
            if whole && upload.is_none() {
                self.clear_overlays();
                let mut bytes = std::mem::take(&mut map.staging);
                bytes.truncate(map.len);
                if self.usage != STATIC_DRAW && map.len >= 2048 {
                    self.push_shared(0, bytes);
                } else {
                    std::mem::swap(&mut self.data, &mut bytes);
                    map.staging = bytes;
                }
            } else {
                let src = &map.staging[map.start..map.start + map.len];
                self.write(map.offset, src, upload);
            }
            self.bump();
        }
        if map.staging.capacity() <= MAX_CACHED_STAGING
            && map.staging.capacity() > self.cached_staging.capacity()
        {
            self.cached_staging = std::mem::take(&mut map.staging);
        }
        Ok(())
    }
    fn check_copy(&self, r: Range<usize>) -> Result<Range<usize>> {
        if self.mapping.is_some() {
            return Err(INVALID_OPERATION);
        }
        if r.end > self.data.len() {
            return Err(INVALID_VALUE);
        }
        Ok(r)
    }
    fn map(&mut self, r: Range<usize>, flags: u32) -> Result<Handle> {
        // What the program writes comes back in one piece, or never.
        if flags & EXPLICIT != 0 {
            self.sync_range(r.clone())?;
        } else if flags & (INVALIDATE_RANGE | INVALIDATE_BUFFER) == 0 {
            self.read_range(r.clone())?;
        }
        let mapping = Mapping::new(self, r, flags)?;
        Ok(self.mapping.insert(mapping).pointer())
    }
}

fn bound(c: &mut Binding, target: u32) -> Result<Store> {
    c.inputs
        .target(target, c.client)?
        .clone()
        .ok_or(INVALID_OPERATION)
}

extern "C" fn map_range(target: u32, offset: isize, len: isize, flags: u32) -> Handle {
    vertices(|c| {
        let store = bound(c, target)?;
        let mut data = if flags & READ == 0 && flags & (INVALIDATE_RANGE | INVALIDATE_BUFFER) != 0 {
            let mut g = lock_raw(&store);
            if flags & INVALIDATE_BUFFER != 0 {
                g.clear_overlays();
            }
            g
        } else {
            lock(&store)
        };
        let r = range(offset, len, data.data.len())?;
        data.map(r, flags)
    })
}
extern "C" fn map(target: u32, access: u32) -> Handle {
    vertices(|c| {
        let flags = match access {
            READ_ONLY if c.client == Client::Desktop => READ,
            READ_WRITE if c.client == Client::Desktop => READ | WRITE,
            WRITE_ONLY => WRITE,
            _ => return Err(INVALID_ENUM),
        };
        let store = bound(c, target)?;
        let mut b = lock(&store);
        let n = b.data.len();
        b.map(0..n, flags)
    })
}
extern "C" fn unmap(target: u32) -> u8 {
    vertices(|c| {
        uploads::make_room(c);
        let store = bound(c, target)?;
        let mut data = lock_raw(&store);
        let kept = match data.written_by_unmap() {
            Some((at, bytes)) => storage::write_resident(c, &data, at, bytes)?,
            None => None,
        };
        if let Some(write) = kept {
            data.writes.clear();
            data.unmap(None)?;
            data.writes.push_back(write);
            return Ok(1);
        }
        let written = data.mapping.as_ref().map_or(0, |m| m.len);
        let gpu = uploads::place(c, &data, target, written);
        data.unmap(gpu)?;
        uploads::written(c, &store, &data);
        Ok(1)
    })
}

extern "C" fn flush_range(target: u32, offset: isize, len: isize) {
    vertices(|c| {
        let store = bound(c, target)?;
        let mut b = lock(&store);
        let Bytes {
            mapping,
            data,
            version,
            ..
        } = &mut *b;
        let m = mapping
            .as_ref()
            .filter(|m| m.access & EXPLICIT != 0)
            .ok_or(INVALID_OPERATION)?;
        let r = range(offset, len, m.len)?;
        m.publish(data, r);
        *version = version.wrapping_add(1);
        Ok(())
    })
}
unsafe extern "C" fn pointer(target: u32, key: u32, out: *mut Handle) {
    command(|c| {
        if key != 0x88bd {
            return Err(INVALID_ENUM);
        }
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        let store = bound(c, target)?;
        let mut b = lock(&store);
        let ptr = b
            .mapping
            .as_mut()
            .map_or(std::ptr::null_mut(), Mapping::pointer);
        // SAFETY: exactly one output slot. The mapped pointer remains live
        // until storage replacement, deletion, or the next successful unmap.
        unsafe { out.write(ptr) }
        Ok(())
    })
}

unsafe extern "C" fn parameter<T: From<i32>>(target: u32, key: u32, out: *mut T) {
    command(|c| {
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        let store = bound(c, target)?;
        let b = lock(&store);
        let m = b.mapping.as_ref();
        let value = match key {
            0x8764 => b.data.len() as i32,
            0x8765 => b.usage as i32,
            0x88bb => match m.map(|m| m.access & (READ | WRITE)) {
                Some(READ) => READ_ONLY as i32,
                Some(WRITE) => WRITE_ONLY as i32,
                None if c.client == Client::Es => WRITE_ONLY as i32,
                _ => READ_WRITE as i32,
            },
            0x88bc => i32::from(m.is_some()),
            0x911f => m.map_or(0, |m| m.access as i32),
            0x9120 => m.map_or(0, |m| m.len as i32),
            0x9121 => m.map_or(0, |m| m.offset as i32),
            _ => return Err(INVALID_ENUM),
        };
        // SAFETY: both query variants return one word of the declared type.
        unsafe { out.write(T::from(value)) }
        Ok(())
    })
}
unsafe extern "C" fn readback(target: u32, offset: isize, len: isize, out: Handle) {
    command(|c| {
        if c.client == Client::Es {
            return Err(INVALID_OPERATION);
        }
        let store = bound(c, target)?;
        let mut b = lock(&store);
        let r = b.check_copy(range(offset, len, b.data.len())?)?;
        if !r.is_empty() {
            if out.is_null() {
                return Err(INVALID_VALUE);
            }
            b.sync_range(r.clone())?;
            // SAFETY: contiguous validated store bytes and a client-owned
            // destination of the requested length. An active map is rejected.
            unsafe {
                std::ptr::copy_nonoverlapping(b.data[r.clone()].as_ptr(), out.cast(), r.len())
            }
        }
        Ok(())
    })
}

extern "C" fn copy(src: u32, dst: u32, from: isize, to: isize, len: isize) {
    command(|c| {
        let src = bound(c, src)?;
        let dst = bound(c, dst)?;
        let from = range(from, len, LIMIT)?;
        let to = range(to, len, LIMIT)?;
        if Arc::ptr_eq(&src, &dst) {
            let mut b = lock(&src);
            let from = b.check_copy(from)?;
            let to = b.check_copy(to)?;
            if from.start < to.end && to.start < from.end {
                return Err(INVALID_VALUE);
            }
            b.read_range(from.clone())?;
            b.overwrite(to.clone())?;
            b.data.copy_within(from, to.start);
            b.bump();
        } else {
            // Other sharing contexts can perform the reverse copy. Lock
            // in one stable allocation order independent of the two names.
            let (mut a, mut b) = if Arc::as_ptr(&src) < Arc::as_ptr(&dst) {
                let a = lock(&src);
                (a, lock(&dst))
            } else {
                let b = lock(&dst);
                (lock(&src), b)
            };
            let from = a.check_copy(from)?;
            let to = b.check_copy(to)?;
            a.read_range(from.clone())?;
            b.overwrite(to.clone())?;
            b.data[to].copy_from_slice(&a.data[from]);
            b.bump();
        }
        Ok(())
    })
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glGetBufferParameteriv" | b"glGetBufferParameterivARB" => parameter::<i32> as _,
        b"glGetBufferParameteri64v" => parameter::<i64> as _,
        b"glGetBufferPointerv" | b"glGetBufferPointervOES" | b"glGetBufferPointervARB" => {
            pointer as _
        }
        b"glGetBufferSubData" | b"glGetBufferSubDataARB" => readback as _,
        b"glCopyBufferSubData" => copy as _,
        b"glMapBufferRange" | b"glMapBufferRangeEXT" => map_range as _,
        b"glUnmapBuffer" | b"glUnmapBufferOES" | b"glUnmapBufferARB" => unmap as _,
        b"glFlushMappedBufferRange" | b"glFlushMappedBufferRangeEXT" => flush_range as _,
        b"glMapBuffer" | b"glMapBufferOES" | b"glMapBufferARB" => map as _,
        _ => null(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::dispatch::table;
    use super::*;
    use std::ptr::null_mut;

    fn error(api: &g31_abi::GlApi) -> u32 {
        // SAFETY: resident core returns a GL ABI entry point for this static name.
        let get = unsafe {
            std::mem::transmute::<*const c_void, extern "C" fn() -> u32>((api.get_proc)(
                c"glGetError".as_ptr(),
            ))
        };
        get()
    }

    #[test]
    fn deleting_names_supplied_by_the_first_deleted_mapping_reads_the_complete_array() {
        // SAFETY: the input mapping is readable on entry. Delete consumes
        // the array before automatically invalidating its backing store.
        unsafe {
            let api = &*table();
            let context = (api.create)(0x30a0, null_mut());
            assert!((api.bind)(context));
            let mut names = [0u32; 4];
            generate(4, names.as_mut_ptr());
            for name in names {
                bind_buffer(ARRAY, name);
                assert_eq!(is_buffer(name), 1);
            }
            bind_buffer(ARRAY, names[0]);
            let list = [names[0], 0, names[0], names[1], names[2], names[3]];
            let size = size_of_val(&list) as isize;
            data(ARRAY, size, list.as_ptr().cast(), 0x88e4);
            let input = map_range(ARRAY, 0, size, READ);
            assert!(!input.is_null());
            delete(list.len() as i32, input.cast());
            for name in names {
                assert_eq!(is_buffer(name), 0);
            }
            assert_eq!(error(api), 0);
            assert_eq!(
                current(|c| Ok(lock(&c.objects).buffers.budget.load(Ordering::Acquire))),
                0
            );
            assert!((api.unbind)(context));
            (api.destroy)(context);
        }
    }

    #[test]
    fn explicit_flush_is_relative_and_does_not_overwrite_adjacent_bytes() {
        // SAFETY: all GL arrays and mapping lifetimes stay within the CPU test.
        unsafe {
            let api = &*table();
            let context = (api.create)(0x30a0, null_mut());
            assert!((api.bind)(context));
            let mut name = 0;
            generate(1, &mut name);
            bind_buffer(ARRAY, name);
            data(ARRAY, 18, [0x55u8; 18].as_ptr().cast(), 0x88e8);
            attribute(0, 2, 0x1401, 0, 0, null());
            enabled(0);
            let pointer0 = map_range(ARRAY, 3, 8, WRITE | EXPLICIT);
            assert!(!pointer0.is_null());
            assert_eq!((pointer0 as usize - 3) % 64, 0);
            let mut observed = null_mut();
            pointer(ARRAY, 0x88bd, &mut observed);
            assert_eq!(observed, pointer0);
            for (key, expected) in [
                (0x8764, 18i64),
                (0x8765, 0x88e8),
                (0x88bc, 1),
                (0x911f, 18),
                (0x9120, 8),
                (0x9121, 3),
            ] {
                let mut out = [-1i64; 2];
                parameter(ARRAY, key, out.as_mut_ptr());
                assert_eq!(out, [expected, -1]);
            }
            assert_eq!(
                current(|c| c.inputs.capture(0, 3, None)),
                Vec::<[[f32; 2]; 3]>::new()
            );
            assert_eq!(error(api), INVALID_OPERATION);
            // The linked input is location zero. An unrelated enabled
            // location still references this non-persistent mapping.
            disabled(0);
            attribute(7, 2, 0x1401, 0, 0, null());
            enabled(7);
            assert!(current(|c| c.inputs.capture(0, 3, None)).is_empty());
            assert_eq!(error(api), INVALID_OPERATION);
            disabled(7);
            assert_eq!(current(|c| c.inputs.capture(0, 3, None)).len(), 1);
            assert_eq!(error(api), 0);
            std::ptr::write_bytes(pointer0, 0x77, 8);
            assert!(map_range(ARRAY, 0, 1, READ).is_null());
            assert_eq!(error(api), INVALID_OPERATION);
            subdata(ARRAY, 0, 1, [1u8].as_ptr().cast());
            assert_eq!(error(api), INVALID_OPERATION);
            flush_range(ARRAY, 7, 2);
            assert_eq!(error(api), INVALID_VALUE);
            flush_range(ARRAY, 2, 4);
            assert_eq!(unmap(ARRAY), 1);
            pointer(ARRAY, 0x88bd, &mut observed);
            assert!(observed.is_null());
            let read = map_range(ARRAY, 0, 18, READ);
            assert!(!read.is_null());
            let mut expected = [0x55u8; 18];
            expected[5..9].fill(0x77);
            assert_eq!(std::slice::from_raw_parts(read.cast::<u8>(), 18), expected);
            assert_eq!(unmap(ARRAY), 1);
            assert_eq!(error(api), 0);
            assert_eq!(unmap(ARRAY), 0);
            assert_eq!(error(api), INVALID_OPERATION);
            delete(1, &name);
            assert_eq!(
                current(|c| Ok(lock(&c.objects).buffers.budget.load(Ordering::Acquire))),
                0
            );
            assert!((api.unbind)(context));
            (api.destroy)(context);
        }
    }

    #[test]
    fn copy_handles_aliases_overlap_bounds_and_orphaned_mappings() {
        // SAFETY: use two live buffer names and client-sized output arrays.
        unsafe {
            let api = &*table();
            let context = (api.create)(0x30a2, null_mut());
            assert!((api.bind)(context));
            let mut names = [0; 2];
            generate(2, names.as_mut_ptr());
            let src = 0x8f36;
            let dst = 0x8f37;
            bind_buffer(src, names[0]);
            bind_buffer(dst, names[1]);
            let bytes = [1u8, 2, 3, 4, 5, 6, 7, 8];
            data(src, 8, bytes.as_ptr().cast(), 0x88e4);
            data(dst, 8, null(), 0x88e4);
            copy(src, dst, 1, 3, 4);
            let mut actual = [0u8; 8];
            readback(dst, 0, 8, actual.as_mut_ptr().cast());
            assert_eq!(actual, [0, 0, 0, 2, 3, 4, 5, 0]);
            copy(src, dst, isize::MAX, 0, 1);
            assert_eq!(error(api), INVALID_VALUE);
            bind_buffer(dst, names[0]);
            copy(src, dst, 1, 2, 4);
            assert_eq!(error(api), INVALID_VALUE);
            copy(src, dst, 0, 4, 4);
            readback(dst, 0, 8, actual.as_mut_ptr().cast());
            assert_eq!(actual, [1, 2, 3, 4, 1, 2, 3, 4]);
            let window = map(src, READ_WRITE);
            assert!(!window.is_null());
            copy(src, dst, 0, 4, 4);
            assert_eq!(error(api), INVALID_OPERATION);
            std::ptr::write_bytes(window, 0x99, 4);
            // Redefinition consumes the old mapping, keeping it alive until
            // its source span is copied. Both binding points see new storage.
            data(src, 4, window, 0x88e4);
            let mut value = -1i32;
            parameter(dst, 0x88bc, &mut value);
            assert_eq!(value, 0);
            readback(dst, 0, 4, actual.as_mut_ptr().cast());
            assert_eq!(actual, [0x99, 0x99, 0x99, 0x99, 1, 2, 3, 4]);
            assert_eq!(error(api), 0);
            delete(2, names.as_ptr());
            assert!((api.unbind)(context));
            (api.destroy)(context);
        }
    }

    #[test]
    fn failed_maps_never_charge_or_change_storage() {
        let mut names = Names::default();
        let store = names.bind(4, true).unwrap().unwrap();
        let mut bo = lock(&store);
        bo.resize(12).unwrap();
        for (flags, err) in [
            (0, INVALID_OPERATION),
            (READ | INVALIDATE_RANGE, INVALID_OPERATION),
            (READ | EXPLICIT, INVALID_OPERATION),
            (READ | UNSYNCHRONIZED, INVALID_OPERATION),
            (0x40 | WRITE, INVALID_VALUE),
        ] {
            assert_eq!(bo.map(0..12, flags), Err(err));
        }
        assert_eq!(bo.map(0..0, READ), Err(INVALID_OPERATION));
        assert_eq!(names.budget.load(Ordering::Acquire), 12);
        assert!(bo.mapping.is_none());
        assert_eq!(range(-1, 2, 12), Err(INVALID_VALUE));
        assert_eq!(range(2, -1, 12), Err(INVALID_VALUE));
        assert_eq!(range(10, 3, 12), Err(INVALID_VALUE));
    }
}
