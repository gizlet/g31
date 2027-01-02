//! Memory that all passes of some contexts have in common: a ring for what the CPU writes for
//! each of them, and the shaders with their descriptors, which are there once for all.
//!
//! No job names these buffers. For each one that a job names, the kernel takes about 8 µs, and
//! the job waits for all others that name it. Whoever submits a job has to keep them until it
//! has ended.
use super::direct::{Descriptors, Key, Memory, Mix, Placed};
use crate::{Buffer, Device, MemoryKind, invalid};
use std::collections::{HashMap, VecDeque};
use std::hash::BuildHasherDefault;
use std::io;
use std::ptr::NonNull;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

#[derive(Default)]
pub(super) struct Store {
    ring: Mutex<Ring>,
    sheets: Mutex<Sheets>,
    /// For the threads of compute jobs, of which only one runs at a time.
    scratch: Mutex<Option<Buffer>>,
}

/// Bytes of the first block of the ring. Each new one is twice as large, up to `LARGEST`. The
/// kernel takes more than 2 ms for a new MiB.
const SMALLEST: usize = 256 << 10;
const LARGEST: usize = 1 << 20;
/// If the GPU has so much of it, the CPU gives it a moment before it takes more.
const MUCH: usize = 48 << 20;
/// A block goes if the ring has come round without it for so long.
const IDLE: Duration = Duration::from_secs(2);

struct Block {
    buffer: Buffer,
    bytes: NonNull<[u8]>,
    gpu: u64,
    /// When it was full.
    since: Instant,
}

// SAFETY: the mapping stays where it is as long as the buffer, which every thread can have. The
// ring gives each part of it to one thread at a time.
unsafe impl Send for Block {}

impl Block {
    fn new(device: &Device, bytes: usize) -> io::Result<Self> {
        let bytes = u32::try_from(bytes).map_err(|_| invalid("too much memory for a pass"))?;
        let mut buffer = device.allocate(bytes, MemoryKind::Data)?;
        let bytes = buffer.private_bytes()?;
        // Nobody asks the kernel whether a job uses it.
        buffer.set_client_ordered();
        Ok(Self {
            gpu: buffer.gpu_va(),
            buffer,
            bytes,
            since: Instant::now(),
        })
    }

    /// Whether all jobs that had a part of it have ended.
    fn is_free(&self) -> bool {
        self.buffer.is_unshared()
    }
}

/// Blocks in the order in which they come round. The last one is in use.
#[derive(Default)]
struct Ring {
    blocks: VecDeque<Block>,
    /// Bytes of the last block that are taken.
    used: usize,
    /// Bytes of all blocks.
    all: usize,
}

/// Memory of a block for the CPU to fill, on a line of the cache.
pub(super) struct Piece {
    pub bytes: NonNull<[u8]>,
    pub gpu: u64,
    /// Keeps it.
    pub block: Buffer,
}

impl Ring {
    fn cut(&mut self, bytes: usize) -> Option<Piece> {
        let block = self.blocks.back()?;
        let end = self.used + bytes;
        if end > block.bytes.len() {
            return None;
        }
        // SAFETY: a part of the block that nobody else has.
        let start = unsafe { block.bytes.cast::<u8>().add(self.used) };
        let piece = Piece {
            bytes: NonNull::slice_from_raw_parts(start, bytes),
            gpu: block.gpu + self.used as u64,
            block: block.buffer.clone(),
        };
        self.used = end;
        Some(piece)
    }

    fn drop_first(&mut self) {
        if let Some(block) = self.blocks.pop_front() {
            self.all -= block.bytes.len();
        }
    }

    /// Go on with a block that has room for `bytes`.
    fn advance(&mut self, device: &Device, bytes: usize) -> io::Result<()> {
        if let Some(full) = self.blocks.back_mut() {
            full.since = Instant::now();
        }
        let foreign = |block: &Block| block.buffer.file_id() != device.id();
        while self.blocks.front().is_some_and(foreign) {
            self.drop_first();
        }
        // A program that has needed more once gives it back.
        while let (Some(first), Some(next)) = (self.blocks.front(), self.blocks.get(1))
            && first.is_free()
            && next.is_free()
            && first.since.elapsed() > IDLE
        {
            self.drop_first();
        }
        if self.all >= MUCH {
            self.wait_for_first();
        }
        while let Some(first) = self.blocks.front()
            && first.is_free()
        {
            if first.bytes.len() < bytes {
                self.drop_first();
                continue;
            }
            self.blocks.rotate_left(1);
            self.used = 0;
            return Ok(());
        }
        let last = self.blocks.back().map_or(0, |block| block.bytes.len());
        let size = (2 * last).clamp(SMALLEST, LARGEST).max(bytes);
        let block = Block::new(device, size.next_multiple_of(SMALLEST))?;
        self.all += block.bytes.len();
        self.blocks.push_back(block);
        self.used = 0;
        Ok(())
    }

    fn wait_for_first(&self) {
        const MOMENT: Duration = Duration::from_millis(20);
        let begin = Instant::now();
        // The jobs that have it can be those of this thread.
        crate::OwnJobs::leave();
        while self.blocks.front().is_some_and(|first| !first.is_free()) && begin.elapsed() < MOMENT
        {
            std::thread::sleep(Duration::from_micros(100));
        }
    }
}

/// Bytes of a buffer with the code of several shaders.
const SHEET: usize = 256 << 10;
/// Programs come and go. With more code than this all of it goes, and that of programs that are
/// still in use comes back.
const MOST_CODE: usize = 8 << 20;

/// Bytes of a buffer with descriptors, and of all of them. Programs can have a new state for each
/// draw.
const DESCRIPTORS: usize = 64 << 10;
const MOST_DESCRIPTORS: usize = 1 << 20;

/// Descriptors, and the buffers that have them and the code.
struct State {
    placed: Placed,
    keeps: Vec<Buffer>,
}

/// What is written once for all passes.
#[derive(Default)]
struct Sheets {
    /// The device that has the buffers.
    device: u64,
    /// The code of shaders by their identities.
    code: HashMap<u64, (u64, Buffer)>,
    /// The last buffer, and how many bytes of it are taken.
    sheet: Option<(Buffer, usize)>,
    /// Bytes of all buffers with code.
    all: usize,
    shaders: HashMap<Key, State, BuildHasherDefault<Mix>>,
    descriptors: Option<(Block, usize)>,
    /// Bytes of all buffers with descriptors.
    described: usize,
}

impl Sheets {
    /// Forget all that belongs to another device.
    fn of(&mut self, device: &Device) -> &mut Self {
        if self.device != device.id() {
            *self = Self {
                device: device.id(),
                ..Self::default()
            };
        }
        self
    }

    fn add(&mut self, device: &Device, id: u64, code: &[u8]) -> io::Result<&(u64, Buffer)> {
        // No line of the cache has the code of two shaders. The GPU could have one from before
        // the second of them was there.
        let bytes = code.len().next_multiple_of(64);
        let room = |(sheet, used): &(Buffer, usize)| used + bytes <= sheet.size() as usize;
        let (sheet, used) = match self.sheet.take().filter(room) {
            Some(found) => found,
            None => {
                if self.all >= MOST_CODE {
                    // The descriptors keep the code that they refer to.
                    *self = Self {
                        device: self.device,
                        ..Self::default()
                    };
                }
                let size = u32::try_from(bytes.max(SHEET)).map_err(io::Error::other)?;
                let sheet = device.allocate(size, MemoryKind::Code)?;
                sheet.set_client_ordered();
                self.all += sheet.size() as usize;
                (sheet, 0)
            }
        };
        sheet.write_code(used as u64, code)?;
        let place = (sheet.gpu_va() + used as u64, sheet.clone());
        self.sheet = Some((sheet, used + bytes));
        Ok(self.code.entry(id).insert_entry(place).into_mut())
    }

    /// Write descriptors. Returns the buffer that has them as well.
    fn describe(&mut self, device: &Device, new: &Descriptors) -> io::Result<(Placed, Buffer)> {
        let bytes = new.bytes();
        let room = |(block, used): &(Block, usize)| used + bytes <= block.bytes.len();
        let (block, used) = match self.descriptors.take().filter(room) {
            Some(found) => found,
            None => {
                if self.described >= MOST_DESCRIPTORS {
                    self.shaders.clear();
                    self.described = 0;
                }
                let block = Block::new(device, bytes.max(DESCRIPTORS))?;
                self.described += block.bytes.len();
                (block, 0)
            }
        };
        // SAFETY: a part of the block that nobody else has, and which stays with it.
        let placed = unsafe {
            let start = block.bytes.cast::<u8>().add(used);
            let part = NonNull::slice_from_raw_parts(start, bytes);
            new.write(&mut Memory::block(part, block.gpu + used as u64))
        };
        let buffer = block.buffer.clone();
        self.descriptors = Some((block, used + bytes));
        Ok((placed, buffer))
    }
}

/// Keep a buffer, once.
pub(super) fn keep(kept: &mut Vec<Buffer>, buffer: &Buffer) {
    // The last one is nearly always the same.
    let same = |known: &Buffer| known.handle() == buffer.handle();
    if !kept.iter().rev().any(same) {
        kept.push(buffer.clone());
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Store {
    /// So many bytes that are on a line of the cache.
    pub fn take(&self, device: &Device, bytes: usize) -> io::Result<Piece> {
        let bytes = bytes.next_multiple_of(64);
        let mut ring = lock(&self.ring);
        if let Some(piece) = ring.cut(bytes) {
            return Ok(piece);
        }
        ring.advance(device, bytes)?;
        ring.cut(bytes)
            .ok_or_else(|| invalid("no room in a new block"))
    }

    /// Nobody needs what the last piece has from `gpu` on. `end` is its end.
    pub fn shorten(&self, gpu: u64, end: u64) {
        let mut ring = lock(&self.ring);
        if let Some(start) = ring.blocks.back().map(|block| block.gpu)
            && start + ring.used as u64 == end
        {
            ring.used = (gpu - start).next_multiple_of(64) as usize;
        }
    }

    /// Where the code of a shader is. The buffer with it is among those that are `kept` then.
    pub fn code(
        &self,
        device: &Device,
        id: u64,
        code: &[u8],
        kept: &mut Vec<Buffer>,
    ) -> io::Result<u64> {
        let mut sheets = lock(&self.sheets);
        let sheets = sheets.of(device);
        let (gpu, sheet) = match sheets.code.contains_key(&id) {
            true => &sheets.code[&id],
            false => sheets.add(device, id, code)?,
        };
        keep(kept, sheet);
        Ok(*gpu)
    }

    /// The descriptors of shaders that a pass has had before.
    pub fn shaders(&self, device: &Device, key: &Key, kept: &mut Vec<Buffer>) -> Option<Placed> {
        let mut sheets = lock(&self.sheets);
        let state = sheets.of(device).shaders.get(key)?;
        for buffer in &state.keeps {
            keep(kept, buffer);
        }
        Some(state.placed)
    }

    /// Write descriptors for this pass and all that follow. It has asked for the code with these
    /// identities, and keeps it.
    pub fn add_shaders(
        &self,
        device: &Device,
        key: &Key,
        new: &Descriptors,
        code: &[u64],
        kept: &mut Vec<Buffer>,
    ) -> io::Result<Placed> {
        let mut sheets = lock(&self.sheets);
        let sheets = sheets.of(device);
        let (placed, buffer) = sheets.describe(device, new)?;
        keep(kept, &buffer);
        let mut keeps = vec![buffer];
        for id in code {
            // Another thread may have had to throw it away meanwhile.
            let Some((_, sheet)) = sheets.code.get(id) else {
                return Ok(placed);
            };
            keep(&mut keeps, sheet);
        }
        sheets.shaders.insert(key.clone(), State { placed, keeps });
        Ok(placed)
    }

    /// Memory for the threads of a job without triangles, `bytes` of it at least.
    pub fn scratch(&self, device: &Device, bytes: u32) -> io::Result<Buffer> {
        let mut known = lock(&self.scratch);
        let fits = |b: &&Buffer| b.size() >= u64::from(bytes) && b.file_id() == device.id();
        if let Some(found) = known.as_ref().filter(fits) {
            return Ok(found.clone());
        }
        let size = bytes.checked_next_power_of_two();
        let size = size.ok_or_else(|| invalid("too much memory for threads"))?;
        let new = device.allocate(size, MemoryKind::Data)?;
        new.set_client_ordered();
        Ok(known.insert(new).clone())
    }

    /// Give back what no job has. Returns whether there was anything.
    pub fn purge(&self) -> bool {
        let Ok(mut ring) = self.ring.try_lock() else {
            return false;
        };
        let before = ring.all;
        ring.blocks.retain(|block| !block.is_free());
        ring.all = ring.blocks.iter().map(|block| block.bytes.len()).sum();
        // The last block can be one that was full.
        ring.used = ring.blocks.back().map_or(0, |block| block.bytes.len());
        ring.all != before
    }
}

#[cfg(test)]
impl Store {
    /// One with an empty block of so many bytes.
    pub fn with_block(device: &Device, bytes: usize) -> Self {
        let mut ring = tests::ring(device, &[bytes]);
        ring.used = 0;
        Self {
            ring: Mutex::new(ring),
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::submit::faults;

    fn block(device: &Device, handle: u32, bytes: usize) -> Block {
        let buffer = Buffer::batch_fixture(device, handle, MemoryKind::Data, bytes as u32);
        let memory = Box::leak(vec![0u8; bytes].into_boxed_slice());
        Block {
            gpu: buffer.gpu_va(),
            buffer,
            bytes: NonNull::from(memory),
            since: Instant::now(),
        }
    }

    pub(super) fn ring(device: &Device, sizes: &[usize]) -> Ring {
        let blocks = sizes.iter().zip(50..);
        let blocks: VecDeque<_> = blocks.map(|(&n, i)| block(device, i, n)).collect();
        Ring {
            all: blocks.iter().map(|block| block.bytes.len()).sum(),
            used: blocks.back().map_or(0, |block| block.bytes.len()),
            blocks,
        }
    }

    #[test]
    fn pieces_follow_each_other_and_come_back_with_their_block() {
        let device = faults::fixture();
        let store = Store {
            ring: Mutex::new(ring(&device, &[4096, 4096])),
            ..Store::default()
        };
        let first = store.take(&device, 100).unwrap();
        let second = store.take(&device, 64).unwrap();
        assert_eq!(second.gpu, first.gpu + 128);
        assert_eq!(first.bytes.len(), 128);
        // The end of the last piece can go to another one, that of others not.
        store.shorten(first.gpu + 10, first.gpu + 128);
        store.shorten(second.gpu + 10, second.gpu + 64);
        let third = store.take(&device, 4096 - 192).unwrap();
        assert_eq!(third.gpu, second.gpu + 64);
        store.shorten(third.gpu, third.gpu + 4096 - 192);
        let whole = store.take(&device, 4096 - 192).unwrap();
        assert_eq!(whole.gpu, third.gpu);
        // The other block is free, and this one is when nobody has a piece any more.
        let other = store.take(&device, 64).unwrap();
        assert_ne!(other.block.handle(), first.block.handle());
        let handle = first.block.handle();
        drop((first, second, third, whole));
        let _rest = store.take(&device, 4032).unwrap();
        assert_eq!(store.take(&device, 64).unwrap().block.handle(), handle);
    }

    #[test]
    fn descriptors_are_written_once_and_keep_the_code_that_they_name() {
        let device = faults::fixture();
        let sheet = Buffer::batch_fixture(&device, 60, MemoryKind::Code, 4096);
        let sheets = Sheets {
            device: device.id(),
            code: [7, 8].map(|id| (id, (64 * id, sheet.clone()))).into(),
            descriptors: Some((block(&device, 61, 1024), 0)),
            ..Sheets::default()
        };
        let store = Store {
            sheets: Mutex::new(sheets),
            ..Store::default()
        };
        // Their hashes are the same.
        let [first, second] = [2, 4].map(Key::fixture);
        let handles = |kept: &[Buffer]| kept.iter().map(Buffer::handle).collect::<Vec<_>>();
        let mut kept = Vec::new();
        assert!(store.shaders(&device, &first, &mut kept).is_none());
        let mut add = |key: &Key, byte: u8, code: &[u64]| {
            let new = Descriptors::fixture(byte);
            store.add_shaders(&device, key, &new, code, &mut kept)
        };
        let one = add(&first, 1, &[7, 8]).unwrap();
        let other = add(&second, 2, &[8]).unwrap();
        assert_eq!(other.vertex, one.vertex + 256);
        assert_eq!(
            [one.fragment, one.varyings],
            [64, 192].map(|n| one.vertex + n)
        );
        // The pass had the code already, from where it asked for it.
        assert_eq!(handles(&kept), [61]);

        let mut kept = Vec::new();
        assert_eq!(store.shaders(&device, &first, &mut kept), Some(one));
        assert_eq!(store.shaders(&device, &second, &mut kept), Some(other));
        assert_eq!(handles(&kept), [61, 60]);

        // Somebody has thrown the code away.
        lock(&store.sheets).code.remove(&7);
        let third = Key::fixture(6);
        let new = Descriptors::fixture(3);
        let placed = store.add_shaders(&device, &third, &new, &[7], &mut kept);
        assert_eq!(placed.unwrap().vertex, other.vertex + 256);
        assert!(store.shaders(&device, &third, &mut kept).is_none());

        let another = faults::fixture();
        assert!(store.shaders(&another, &first, &mut Vec::new()).is_none());
        assert!(lock(&store.sheets).code.is_empty());
    }

    #[test]
    fn a_ring_gives_back_what_it_has_not_needed_for_long() {
        let device = faults::fixture();
        let mut ring = ring(&device, &[4096; 5]);
        let long = Instant::now().checked_sub(2 * IDLE).unwrap();
        ring.blocks.iter_mut().take(3).for_each(|b| b.since = long);
        let handles: Vec<u32> = ring.blocks.iter().map(|b| b.buffer.handle()).collect();
        // Somebody still has the third one.
        let held = ring.blocks[2].buffer.clone();
        ring.advance(&device, 64).unwrap();
        let left: Vec<u32> = ring.blocks.iter().map(|b| b.buffer.handle()).collect();
        assert_eq!(left, [&handles[2..], &handles[1..2]].concat());
        assert_eq!((ring.used, ring.all), (0, 4 * 4096));
        drop(held);
    }
}
