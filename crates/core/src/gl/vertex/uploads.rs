//! The way of new vertices and indices to the GPU.
//!
//! What a program writes into a buffer that it keeps changing goes into a ring
//! of slabs at once, where the GPU can read it. It stays there as an overlay
//! of the buffer until the program writes to the same place again. Overlays
//! never overlap each other.
use super::*;
use g31_linux::{Buffer, GeneralMesh, SharedBuf};
use std::ops::Range;
use std::sync::Weak;

const STATIC_DRAW: u32 = 0x88e4;
/// Smaller writes go into the data of the buffer.
const RING_MIN_BYTES: usize = 256;
const CPU_MIN_BYTES: usize = 2048;
const MAX_BYTES: usize = 4 << 20;
/// Programs that fill a large buffer piece by piece have many overlays. To
/// drop one can mean to read back what the GPU has, which is slow.
const MAX_OVERLAYS: usize = 512;
const MAX_OVERLAY_BYTES: usize = 16 << 20;
/// Bytes between two pieces of a buffer that one overlay covers.
const MAX_GAP: usize = 256;

/// Contents of a part of a buffer that are newer than its data, or where the
/// GPU can read them.
struct Overlay {
    start: usize,
    place: Place,
}

enum Place {
    /// Memory that draws can share.
    Cpu(SharedBuf),
    /// If `mirrored`, the data of the buffer are the same.
    Ring {
        slab: Buffer,
        at: u64,
        len: usize,
        mirrored: bool,
    },
}

impl Overlay {
    fn end(&self) -> usize {
        self.start
            + match &self.place {
                Place::Cpu(bytes) => bytes.len(),
                Place::Ring { len, .. } => *len,
            }
    }
    /// Whether the data of the buffer are older.
    fn stale(&self) -> bool {
        !matches!(self.place, Place::Ring { mirrored: true, .. })
    }
    fn overlaps(&self, range: &Range<usize>) -> bool {
        self.start < range.end && self.end() > range.start
    }
    fn covers(&self, range: &Range<usize>) -> bool {
        self.start <= range.start && range.end <= self.end()
    }
}

#[derive(Default)]
pub(super) struct Overlays {
    /// The oldest first.
    list: Vec<Overlay>,
    bytes: usize,
    /// Draws that read an overlay in the ring, and those for which it had to
    /// be read back.
    hits: std::sync::atomic::AtomicU32,
    readbacks: u32,
    /// The ring does not help this buffer.
    avoid_ring: bool,
}

impl Overlays {
    pub(super) fn any_in_ring(&self) -> bool {
        let in_ring = |o: &Overlay| matches!(o.place, Place::Ring { .. });
        self.list.iter().any(in_ring)
    }
    fn record_readback(&mut self) {
        self.readbacks = self.readbacks.saturating_add(1);
        let hits = self.hits.load(Ordering::Relaxed);
        if self.readbacks >= 16 && self.readbacks > hits.saturating_mul(3) {
            self.avoid_ring = true;
        }
    }
    /// The bytes of `range`, which is a part of the overlay, go to `data`.
    fn bring_back(&mut self, overlay: &Overlay, range: Range<usize>, data: &mut [u8]) {
        if range.is_empty() || !overlay.stale() || range.end > data.len() {
            return;
        }
        let from = range.start - overlay.start;
        match &overlay.place {
            Place::Cpu(bytes) => {
                let bytes = &bytes.as_slice()[from..from + range.len()];
                data[range].copy_from_slice(bytes);
            }
            Place::Ring { slab, at, .. } => {
                let _ = slab.read(at + from as u64, &mut data[range]);
                self.record_readback();
            }
        }
    }
    /// Room for one more overlay with `n` bytes.
    fn evict(&mut self, n: usize, data: &mut [u8]) {
        let mut gone = 0;
        if self.list.len() >= MAX_OVERLAYS {
            gone = MAX_OVERLAYS / 8;
        }
        let mut left = self.bytes - self.list[..gone].iter().map(length).sum::<usize>();
        while left + n > MAX_OVERLAY_BYTES && gone < self.list.len() {
            left -= length(&self.list[gone]);
            gone += 1;
        }
        self.bytes = left;
        for overlay in self.list.drain(..gone).collect::<Vec<_>>() {
            self.bring_back(&overlay, overlay.start..overlay.end(), data);
        }
    }
}

fn length(overlay: &Overlay) -> usize {
    overlay.end() - overlay.start
}

/// Where a write to a buffer can go besides its data.
pub(super) struct Upload<'a> {
    to: vao::Uploads<'a>,
    /// The CPU keeps the bytes as well, to look at them for a draw.
    mirrored: bool,
}

impl Bytes {
    /// Forgets them, since all of the buffer changes.
    #[inline]
    pub(super) fn clear_overlays(&mut self) {
        self.overlays.list.clear();
        self.overlays.bytes = 0;
    }

    /// Makes the data of the buffer the newest, and the only ones.
    #[inline]
    pub(super) fn flush_overlays(&mut self) {
        if !self.overlays.list.is_empty() {
            for overlay in std::mem::take(&mut self.overlays.list) {
                let range = overlay.start..overlay.end();
                self.overlays.bring_back(&overlay, range, &mut self.data);
            }
            self.overlays.bytes = 0;
        }
    }

    pub(super) fn has_overlays(&self) -> bool {
        !self.overlays.list.is_empty()
    }

    /// Makes the data the newest in a range.
    pub(super) fn settle(&mut self, range: Range<usize>) {
        let mut i = 0;
        while i < self.overlays.list.len() {
            let overlay = &self.overlays.list[i];
            if !overlay.stale() || !overlay.overlaps(&range) {
                i += 1;
                continue;
            }
            let mut overlay = self.overlays.list.remove(i);
            let all = overlay.start..overlay.end();
            self.overlays.bring_back(&overlay, all, &mut self.data);
            if let Place::Ring { mirrored, .. } = &mut overlay.place {
                *mirrored = true;
                self.overlays.list.insert(i, overlay);
                i += 1;
            } else {
                self.overlays.bytes -= length(&overlay);
            }
        }
    }

    /// Takes a range out of the overlays, whose bytes are about to change.
    fn make_way(&mut self, range: &Range<usize>) {
        let mut i = 0;
        while i < self.overlays.list.len() {
            let overlay = &mut self.overlays.list[i];
            if !overlay.overlaps(range) {
                i += 1;
                continue;
            }
            let (start, end) = (overlay.start, overlay.end());
            let before = range.start.saturating_sub(start);
            let after = end.saturating_sub(range.end);
            self.overlays.bytes -= end - start;
            match &mut overlay.place {
                Place::Ring {
                    slab,
                    at,
                    len,
                    mirrored,
                } if before + after != 0 => {
                    let tail = Overlay {
                        start: end - after,
                        place: Place::Ring {
                            slab: slab.clone(),
                            at: *at + (end - after - start) as u64,
                            len: after,
                            mirrored: *mirrored,
                        },
                    };
                    self.overlays.bytes += before + after;
                    if before == 0 {
                        *overlay = tail;
                    } else {
                        *len = before;
                        if after != 0 {
                            self.overlays.list.insert(i + 1, tail);
                            i += 1;
                        }
                    }
                    i += 1;
                }
                _ => {
                    let overlay = self.overlays.list.remove(i);
                    let data = &mut self.data;
                    self.overlays
                        .bring_back(&overlay, start..start + before, data);
                    self.overlays.bring_back(&overlay, end - after..end, data);
                }
            }
        }
    }

    /// Writes `src` at `from`, where the buffer has room for it.
    pub(super) fn write(&mut self, from: usize, src: &[u8], upload: Option<Upload<'_>>) {
        let range = from..from + src.len();
        self.make_way(&range);
        if let Some(Upload { to, mirrored }) = upload {
            if mirrored {
                self.data[range.clone()].copy_from_slice(src);
            }
            if self.extend(&range, src, &mut *to.ring, mirrored) {
                return;
            }
            if let Some((slab, at)) = to.ring.alloc_write(to.device, src) {
                self.push(Overlay {
                    start: from,
                    place: Place::Ring {
                        slab,
                        at,
                        len: src.len(),
                        mirrored,
                    },
                });
                return;
            }
            if mirrored {
                return;
            }
        }
        if (CPU_MIN_BYTES..=MAX_BYTES).contains(&src.len())
            && let Ok(mut bytes) = GeneralMesh::take_staged_buf(src.len())
        {
            bytes.extend_from_slice(src);
            self.push_shared(from, bytes);
            return;
        }
        self.data[range].copy_from_slice(src);
    }

    /// Goes on with the last overlay if `src` comes right behind it, in the
    /// buffer as well as in the ring.
    fn extend(
        &mut self,
        range: &Range<usize>,
        src: &[u8],
        ring: &mut g31_linux::UploadRing,
        mirror: bool,
    ) -> bool {
        let Some((last, others)) = self.overlays.list.split_last_mut() else {
            return false;
        };
        let (start, end) = (last.start, last.end());
        let Place::Ring {
            slab,
            at,
            len,
            mirrored,
        } = &mut last.place
        else {
            return false;
        };
        let gap = end..range.start;
        if *mirrored != mirror
            || gap.start > gap.end
            || gap.len() > if mirror { MAX_GAP } else { 0 }
            || !gap.is_empty() && others.iter().any(|o| o.overlaps(&gap))
        {
            return false;
        }
        let bytes = match gap.is_empty() {
            true => src,
            false => &self.data[end..range.end],
        };
        if !ring.extend(slab, *at + *len as u64, bytes) {
            return false;
        }
        self.overlays.bytes += bytes.len();
        *len = range.end - start;
        true
    }

    /// Adds an overlay that draws can share, for a range without others.
    pub(super) fn push_shared(&mut self, start: usize, bytes: Vec<u8>) {
        let place = Place::Cpu(SharedBuf::from_vec(bytes));
        self.push(Overlay { start, place });
    }

    fn push(&mut self, overlay: Overlay) {
        let n = length(&overlay);
        if self.overlays.list.len() >= MAX_OVERLAYS || self.overlays.bytes + n > MAX_OVERLAY_BYTES {
            self.overlays.evict(n, &mut self.data);
        }
        self.overlays.bytes += n;
        self.overlays.list.push(overlay);
    }

    /// Memory of the CPU with the bytes `lo..hi`, for draws to share.
    #[inline]
    pub(super) fn find_overlay(&self, lo: usize, hi: usize) -> Option<(SharedBuf, usize)> {
        let covering = |o: &&Overlay| o.covers(&(lo..hi));
        let overlay = self.overlays.list.iter().rev().find(covering)?;
        match &overlay.place {
            Place::Cpu(bytes) => Some((bytes.clone(), lo - overlay.start)),
            Place::Ring { .. } => None,
        }
    }

    /// Where the ring has the bytes `lo..hi`, and the bytes if the CPU has
    /// them as well.
    #[inline]
    pub(super) fn find_in_ring(
        &self,
        lo: usize,
        hi: usize,
    ) -> Option<(&Buffer, u64, Option<&[u8]>)> {
        let covering = |o: &&Overlay| o.covers(&(lo..hi));
        let overlay = self.overlays.list.iter().rev().find(covering)?;
        let Place::Ring {
            slab, at, mirrored, ..
        } = &overlay.place
        else {
            return None;
        };
        let bytes = mirrored.then(|| &self.data[lo..hi]);
        Some((slab, at + (lo - overlay.start) as u64, bytes))
    }

    /// Notes that a draw reads the ring.
    #[inline]
    pub(super) fn record_hit(&self) {
        self.record_hits(1);
    }

    #[inline]
    pub(super) fn record_hits(&self, count: u32) {
        let hits = self.overlays.hits.load(Ordering::Relaxed);
        self.overlays
            .hits
            .store(hits.saturating_add(count), Ordering::Relaxed);
    }

    /// The bytes that the GPU has in one piece with `range`, if a draw has just
    /// found that there.
    pub(super) fn around(&self, range: Range<usize>) -> Range<usize> {
        let ring = |o: &&Overlay| matches!(o.place, Place::Ring { .. }) && o.covers(&range);
        match self.overlays.list.iter().rev().find(ring) {
            Some(overlay) => overlay.start..overlay.end(),
            None if self.gpu_cache.is_some() => 0..self.data.len(),
            None => range,
        }
    }

    /// Reads `lo..hi` from the ring if nothing else has the newest bytes. The
    /// overlay stays for draws that can use it.
    pub(super) fn read_ring(&mut self, lo: usize, hi: usize, dst: &mut Vec<u8>) -> bool {
        let Some((slab, at, None)) = self.find_in_ring(lo, hi) else {
            return false;
        };
        let slab = slab.clone();
        dst.clear();
        if dst.try_reserve(hi - lo).is_err() {
            return false;
        }
        dst.resize(hi - lo, 0);
        self.overlays.record_readback();
        slab.read(at, dst).is_ok()
    }

    /// Where the CPU finds the newest bytes `lo..hi`, for `slice_for`: in an
    /// overlay, whose start comes with it, or in the data. None if they are in
    /// several places or only in the ring.
    #[inline]
    pub(super) fn resolve_range(&self, lo: usize, hi: usize) -> Option<(Option<usize>, usize)> {
        let range = lo..hi;
        for (i, overlay) in self.overlays.list.iter().enumerate().rev() {
            if !overlay.stale() || !overlay.overlaps(&range) {
                continue;
            }
            let shared = matches!(overlay.place, Place::Cpu(_)) && overlay.covers(&range);
            return shared.then_some((Some(i), overlay.start));
        }
        Some((None, 0))
    }

    #[inline]
    pub(super) fn slice_for(&self, overlay: Option<usize>) -> &[u8] {
        match overlay.map(|i| &self.overlays.list[i].place) {
            Some(Place::Cpu(bytes)) => bytes.as_slice(),
            Some(Place::Ring { .. }) => &[],
            None => &self.data,
        }
    }

    /// Starts to judge the ring anew, since the buffer has another size.
    pub(super) fn forget_ring(&mut self) {
        self.overlays.hits.store(0, Ordering::Relaxed);
        self.overlays.readbacks = 0;
        self.overlays.avoid_ring = false;
    }

    /// Takes everything out of a slab.
    fn leave(&mut self, slab: u32) {
        let inside =
            |o: &mut Overlay| matches!(&o.place, Place::Ring { slab: s, .. } if s.handle() == slab);
        for overlay in self
            .overlays
            .list
            .extract_if(.., inside)
            .collect::<Vec<_>>()
        {
            let range = overlay.start..overlay.end();
            self.overlays.bytes -= range.len();
            self.overlays.bring_back(&overlay, range, &mut self.data);
        }
    }
}

/// The buffers with overlays in the ring of a context.
#[derive(Default)]
pub(super) struct Users {
    stores: Vec<Weak<StoreCell>>,
    /// The turn of the ring in which they last left a slab.
    left_at: u64,
}

/// Where a write of `n` bytes can go. None if they are better off with the CPU
/// alone.
pub(super) fn place<'a>(
    c: &'a mut Binding,
    b: &Bytes,
    target: u32,
    n: usize,
) -> Option<Upload<'a>> {
    if cfg!(any(test, debug_assertions))
        || indexed::strict_audit()
        || b.overlays.avoid_ring
        || b.usage == STATIC_DRAW
        || !matches!(target, ARRAY | ELEMENT)
        || !(RING_MIN_BYTES..=MAX_BYTES).contains(&n)
    {
        return None;
    }
    let mirrored = (target == ARRAY && n <= 4096)
        || (!handoff::mt_app_heavy() && target == ELEMENT && n <= 131_072);
    let device = c.frames.device.as_ref()?;
    let ring = &mut c.inputs.upload_ring;
    Some(Upload {
        to: vao::Uploads { device, ring },
        mirrored,
    })
}

/// Remembers a buffer after a write if that made its first overlay.
pub(super) fn written(c: &mut Binding, store: &Store, b: &Bytes) {
    // The flag still tells what was there before the write.
    if !store.has_gpu_overlay.load(Ordering::Acquire) && b.overlays.any_in_ring() {
        let stores = &mut c.inputs.ring_users.stores;
        if stores.len() >= 1024 && stores.len().is_power_of_two() {
            stores.retain(|s| s.strong_count() != 0);
        }
        stores.push(Arc::downgrade(store));
    }
}

/// An overlay keeps its slab from being used again, and there are only a few.
/// When they run short, everything leaves the oldest one. No buffer may be
/// locked.
pub(super) fn make_room(c: &mut Binding) {
    let Some((slab, turn)) = c.inputs.upload_ring.oldest() else {
        return;
    };
    if std::mem::replace(&mut c.inputs.ring_users.left_at, turn) == turn {
        return;
    }
    let slab = slab.handle();
    c.inputs.ring_users.stores.retain(|store| {
        store.upgrade().is_some_and(|store| {
            let mut b = lock_raw(&store);
            b.leave(slab);
            b.overlays.any_in_ring()
        })
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_newest_bytes_win_whatever_the_order_of_writes_is() {
        const SIZE: usize = 200_000;
        let mut b = Bytes::for_tests(0x88e8);
        b.resize(SIZE).unwrap();
        let mut expected = vec![0u8; SIZE];
        let mut seed = 7u32;
        let mut random = |n: usize| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 8) as usize % n
        };
        for step in 0..4000 {
            // Some are too small for an overlay.
            let limit = [100, 3000, 9000][random(3)];
            let n = 1 + random(limit);
            let from = random(SIZE - n);
            let bytes = vec![(step % 255) as u8 + 1; n];
            b.write(from, &bytes, None);
            expected[from..from + n].copy_from_slice(&bytes);
            let (lo, n) = (random(SIZE - 500), 1 + random(499));
            match b.resolve_range(lo, lo + n) {
                Some((overlay, start)) => {
                    let found = &b.slice_for(overlay)[lo - start..][..n];
                    assert_eq!(found, &expected[lo..lo + n]);
                }
                None => {
                    b.settle(lo..lo + n);
                    assert_eq!(b.data[lo..lo + n], expected[lo..lo + n]);
                }
            }
            if let Some((shared, at)) = b.find_overlay(lo, lo + n) {
                assert_eq!(shared.as_slice()[at..at + n], expected[lo..lo + n]);
            }
            let list = &b.overlays.list;
            assert_eq!(b.overlays.bytes, list.iter().map(length).sum::<usize>());
            for (i, o) in list.iter().enumerate() {
                assert!(list[..i].iter().all(|p| !p.overlaps(&(o.start..o.end()))));
            }
        }
        b.flush_overlays();
        assert!(!b.has_overlays());
        assert_eq!(b.data, expected);
    }

    #[test]
    fn many_overlays_go_back_into_the_data() {
        let mut b = Bytes::for_tests(0x88e8);
        let pieces = MAX_OVERLAYS + 20;
        b.resize(pieces * CPU_MIN_BYTES).unwrap();
        for i in 0..pieces {
            b.write(i * CPU_MIN_BYTES, &[i as u8; CPU_MIN_BYTES], None);
            assert!(b.overlays.list.len() <= MAX_OVERLAYS);
        }
        assert_eq!(b.data[0], 0);
        assert_eq!(b.data[3 * CPU_MIN_BYTES], 3);
        let last = (pieces - 1) * CPU_MIN_BYTES;
        assert_eq!(b.data[last], 0, "the last one is still an overlay");
        b.settle(last..last + 1);
        assert_eq!(b.data[last], (pieces - 1) as u8);
    }

    #[test]
    fn a_buffer_that_is_mostly_read_back_leaves_the_ring() {
        let mut b = Bytes::for_tests(0x88e0);
        for _ in 0..40 {
            b.record_hit();
        }
        for _ in 0..20 {
            b.overlays.record_readback();
        }
        assert!(!b.overlays.avoid_ring);
        // Another size can be another use.
        b.resize(4096).unwrap();
        b.record_hit();
        b.record_hit();
        for _ in 0..16 {
            assert!(!b.overlays.avoid_ring);
            b.overlays.record_readback();
        }
        assert!(b.overlays.avoid_ring);
        b.resize(8192).unwrap();
        assert!(!b.overlays.avoid_ring);
    }
}
