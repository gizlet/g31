//! Image validity follows a live BO, including PRIME aliases in other
//! render files in this process. This is separate from kernel fences and
//! acquire/release. Readers never block on a GL writer while holding locks.
use super::{Buffer, Device, MemoryKind};
use std::{
    collections::HashMap,
    fs::File,
    io,
    os::{
        fd::{AsFd, OwnedFd},
        unix::fs::MetadataExt,
    },
    sync::{
        Arc, LazyLock, Mutex, OnceLock, Weak,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

// A writer sets this flag. While it is set, the low bits count GPU readers
// chained behind that exact writer's fence; they become ordinary readers
// when the writer completes, and a later writer still waits for them.
const WRITING: usize = 1 << (usize::BITS - 2);
const FAILED: usize = usize::MAX;

type Key = (u64, u64);
type Aliases = HashMap<Key, Weak<Access>>;
static ALIASES: LazyLock<Mutex<Aliases>> = LazyLock::new(Mutex::default);

#[derive(Debug)]
struct Pin {
    key: Key,
    // Retain the actual file, so the inode cannot be reused while the
    // record is visible. A foreign fd surviving all local registrations
    // is outside this process's validity history.
    _file: Arc<File>,
}

#[derive(Debug)]
struct CrcSlot {
    device_id: u64,
    extent: [u32; 2],
    stride: u32,
    row_stride: u32,
    bo: Buffer,
}

#[derive(Debug, Default)]
struct CrcState {
    slot: Option<CrcSlot>,
    /// Last depth attachment identity + `(clear_depth.to_bits(), clear_stencil)`
    /// recorded by a CRC pass, so changing depth target or clear value forces
    /// a fresh writeback pass (`read = false`).
    depth_key: Option<(u64, u32, u8)>,
    valid: bool,
    pending_prev: bool,
    epoch: u64,
}

#[derive(Debug, Default)]
pub(super) struct Access {
    // Identified PRIME aliases share this domain across render files.
    // Keep the first observed, process-unique BO generation as its key
    // even if the original handle is dropped or the BO is exported later.
    reservation: OnceLock<u64>,
    pin: OnceLock<Pin>,
    state: AtomicUsize,
    // Fence id of the accepted GPU job holding the write, or 0.
    writer: AtomicU64,
    crc: Mutex<CrcState>,
}
impl Drop for Access {
    fn drop(&mut self) {
        if let Some(pin) = self.pin.get() {
            let mut table = ALIASES.lock().unwrap_or_else(|e| e.into_inner());
            if table
                .get(&pin.key)
                .is_some_and(|entry| std::ptr::eq(entry.as_ptr(), self))
            {
                table.remove(&pin.key);
            }
        }
    }
}

impl Access {
    pub(super) fn private_idle(&self) -> bool {
        self.pin.get().is_none() && self.state.load(Ordering::Acquire) == 0
    }

    // Called only after PRIME has authenticated an import, or on the fd
    // returned by PRIME export. File metadata alone cannot admit a BO.
    fn register(self: &Arc<Self>, file: Arc<File>) -> io::Result<Arc<Self>> {
        let meta = file.metadata()?;
        let key = (meta.dev(), meta.ino());
        let mut table = ALIASES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(access) = table.get(&key).and_then(Weak::upgrade) {
            return Ok(access);
        }
        table.try_reserve(1).map_err(io::Error::other)?;
        self.pin
            .set(Pin { key, _file: file })
            .map_err(|_| io::Error::other("inconsistent PRIME object identity"))?;
        self.invalidate_crc();
        table.insert(key, Arc::downgrade(self));
        Ok(self.clone())
    }

    pub(super) fn import(file: Arc<File>) -> io::Result<Arc<Self>> {
        let shared = Arc::<Self>::default().register(file)?;
        shared.check_history()?;
        Ok(shared)
    }
    pub(super) fn attach(self: &Arc<Self>, file: Arc<File>) -> io::Result<()> {
        // Drop a conflicting strong reference only after releasing ALIASES.
        let alias = self.register(file)?;
        if !Arc::ptr_eq(&alias, self) {
            return Err(io::Error::other("conflicting PRIME image ownership"));
        }
        self.check_history()
    }

    pub(super) fn duplicate(self: &Arc<Self>, file: &File) -> io::Result<OwnedFd> {
        let _read = self.read()?;
        // The caller's Storage pairs this fd with the identity recorded at
        // PRIME import. try_clone_to_owned sets CLOEXEC atomically.
        file.as_fd().try_clone_to_owned()
    }

    // Importing a live writer may precede waiting on its acquire fence.
    // Admit the handle in that case, but never reopen a failed image.
    fn check_history(&self) -> io::Result<()> {
        if self.state.load(Ordering::Acquire) == FAILED {
            return Err(io::Error::other("previous image write did not complete"));
        }
        Ok(())
    }

    fn acquire(self: &Arc<Self>, write: bool) -> io::Result<()> {
        self.state
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                if write {
                    (n == 0).then_some(WRITING)
                } else if n < WRITING - 1 {
                    Some(n + 1)
                } else {
                    None
                }
            })
            .map(|_| ())
            .map_err(|n| {
                if n == FAILED {
                    io::Error::other("previous image write did not complete")
                } else {
                    io::ErrorKind::WouldBlock.into()
                }
            })
    }
    fn read(self: &Arc<Self>) -> io::Result<ImageRead> {
        self.acquire(false)?;
        Ok(ImageRead(self.clone()))
    }

    /// Join a GPU write in flight as a reader ordered after `writer` by the
    /// caller's own submission. Only the job tagged with that exact fence
    /// admits it; any other writer, a host write or a failure still blocks.
    fn read_after(self: &Arc<Self>, writer: u64) -> io::Result<ImageRead> {
        if writer == 0 || self.writer.load(Ordering::SeqCst) != writer {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        self.state
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
                (n != FAILED && n & WRITING != 0 && (n & !WRITING) + 1 < WRITING).then_some(n + 1)
            })
            .map_err(|_| io::Error::from(io::ErrorKind::WouldBlock))?;
        let read = ImageRead(self.clone());
        // The tagged writer clears its id before releasing the flag. A
        // successor sets its flag before its id. So an unchanged id here
        // proves the counted flag belonged to `writer`.
        if self.writer.load(Ordering::SeqCst) != writer {
            drop(read);
            return Err(io::ErrorKind::WouldBlock.into());
        }
        Ok(read)
    }
    fn invalidate_crc(&self) {
        let mut s = self.crc.lock().unwrap_or_else(|e| e.into_inner());
        s.valid = false;
        s.pending_prev = false;
        s.depth_key = None;
        s.epoch = s.epoch.wrapping_add(1);
    }

    pub(super) fn host_write(self: &Arc<Self>) -> io::Result<ImageWrite> {
        self.acquire(true)?;
        self.invalidate_crc();
        // The old contents are still valid if range checks, WAIT_BO,
        // mapping or the initial cache acquisition fail before copying.
        Ok(ImageWrite {
            color: self.clone(),
            depth: None,
            completed: true,
        })
    }
    fn write(self: &Arc<Self>, depth: Option<&Arc<Self>>) -> io::Result<ImageWrite> {
        self.acquire(true)?;
        if let Some(other) = depth
            && let Err(e) = other.acquire(true)
        {
            self.state.store(0, Ordering::Release);
            return Err(e);
        }
        {
            let mut s = self.crc.lock().unwrap_or_else(|e| e.into_inner());
            s.pending_prev = s.valid;
            s.valid = false;
            s.epoch = s.epoch.wrapping_add(1);
        }
        if let Some(other) = depth {
            other.invalidate_crc();
        }
        Ok(ImageWrite {
            color: self.clone(),
            depth: depth.cloned(),
            completed: false,
        })
    }
}

/// Held by a prepared texture through the final dependent fragment job.
#[must_use]
pub struct ImageRead(Arc<Access>);
impl Drop for ImageRead {
    fn drop(&mut self) {
        // A chained reader can outlive a failed writer. Never revive it.
        let _ = self
            .0
            .state
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n != FAILED).then(|| n - 1)
            });
    }
}

/// Mark all writeback planes unusable after a partial GPU write or
/// after a host store whose final cache synchronization failed.
#[must_use]
pub struct ImageWrite {
    color: Arc<Access>,
    depth: Option<Arc<Access>>,
    completed: bool,
}
impl ImageWrite {
    pub(super) fn begin_host_copy(&mut self) {
        debug_assert!(self.completed && self.depth.is_none());
        self.completed = false;
    }

    pub fn complete(mut self) {
        self.completed = true;
    }

    // Only the holder of a pending writer may initialize or inspect
    // its own private output without acquiring a conflicting read lease.
    pub fn owns(&self, output: &Buffer) -> bool {
        !self.completed && self.depth.is_none() && Arc::ptr_eq(&self.color, &output.0.image)
    }

    pub fn reservation(&self) -> Option<u64> {
        (!self.completed && self.depth.is_none())
            .then(|| self.color.reservation.get().copied())
            .flatten()
    }

    /// Record the accepted job's fence so that a same-file GPU reader that
    /// depends on exactly this fence may chain behind the write.
    pub(crate) fn tag(&self, fence: u64) {
        if !self.completed {
            self.color.writer.store(fence, Ordering::SeqCst);
        }
    }
}
impl Drop for ImageWrite {
    fn drop(&mut self) {
        let failed = !self.completed;
        for plane in self.depth.iter().chain([&self.color]) {
            plane.writer.store(0, Ordering::SeqCst);
            if failed {
                plane.state.store(FAILED, Ordering::SeqCst);
            } else {
                // Chained readers become ordinary readers of the result.
                let _ = plane
                    .state
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
                        (n != FAILED).then_some(n & !WRITING)
                    });
            }
        }
    }
}

impl Buffer {
    pub(crate) fn reservation_id(&self) -> u64 {
        *self.0.image.reservation.get_or_init(|| self.generation())
    }

    /// Returns the reservation ID if this image has ever been registered as a
    /// tracked GPU write output, without mutating the `OnceLock`.
    pub fn image_reservation(&self) -> Option<u64> {
        self.0.image.reservation.get().copied()
    }

    /// True when no active GPU reader or writer lease is held on this image.
    pub fn is_image_idle(&self) -> bool {
        self.0.image.state.load(Ordering::Acquire) == 0
    }

    /// Terminal status only. A live producer can still complete normally,
    /// so metadata and acquire-fence setup may proceed while it is active.
    pub fn image_failed(&self) -> bool {
        self.0.image.state.load(Ordering::Acquire) == FAILED
    }

    /// Distinct render files can import the same dma-buf under unrelated
    /// GEM handles. Their image leases still refer to one write domain.
    pub fn shares_image(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0.image, &other.0.image)
    }

    pub fn image_read(&self) -> io::Result<ImageRead> {
        self.0.image.read()
    }
    /// A read lease for a GPU job that has `writer` among its in_syncs.
    /// Without a live tagged writer this is exactly `image_read`.
    pub(crate) fn image_read_after(&self, writers: &[&crate::Fence]) -> io::Result<ImageRead> {
        match self.0.image.read() {
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => writers
                .iter()
                .filter(|w| w.file_id() == self.file_id())
                .find_map(|w| self.0.image.read_after(w.id()).ok())
                .ok_or(e),
            other => other,
        }
    }
    pub fn begin_image_write(&self, depth: Option<&Self>) -> io::Result<ImageWrite> {
        self.0.image.write(depth.map(|buffer| &buffer.0.image))
    }

    pub(crate) fn crc_eligible(&self) -> bool {
        self.private_image()
    }
    /// Neither imported nor exported via PRIME. Shared GL contexts must
    /// still separately account for their common texture namespace.
    pub fn private_image(&self) -> bool {
        !self.is_imported() && self.0.image.pin.get().is_none()
    }

    /// Drop any cached CRC validity so the next CRC pass performs a full
    /// writeback and repopulates its CRC buffer.
    pub(crate) fn invalidate_crc(&self) {
        self.0.image.invalidate_crc();
    }

    /// Lazily allocate (or reuse) the private CRC BO attached to this color
    /// image and return `(crc_bo, row_stride, read_enable)`.
    pub(crate) fn acquire_crc(
        &self,
        device: &Device,
        extent: [u32; 2],
        stride: u32,
        depth_key: Option<(u64, u32, u8)>,
    ) -> io::Result<(Buffer, u32, bool)> {
        let (row_stride, size) = g31_bifrost::crc_layout(extent).map_err(io::Error::other)?;
        {
            let mut s = self.0.image.crc.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = &s.slot
                && slot.device_id == device.id()
                && slot.extent == extent
                && slot.stride == stride
            {
                let read = (s.valid || s.pending_prev) && s.depth_key == depth_key;
                let bo = slot.bo.clone();
                let rs = slot.row_stride;
                if !read {
                    s.valid = false;
                    s.pending_prev = false;
                }
                return Ok((bo, rs, read));
            }
        }
        let bo = device.allocate(size, MemoryKind::Data)?;
        let mut s = self.0.image.crc.lock().unwrap_or_else(|e| e.into_inner());
        s.slot = Some(CrcSlot {
            device_id: device.id(),
            extent,
            stride,
            row_stride,
            bo: bo.clone(),
        });
        s.depth_key = None;
        s.valid = false;
        s.pending_prev = false;
        s.epoch = s.epoch.wrapping_add(1);
        Ok((bo, row_stride, false))
    }

    /// Record that a full-frame CRC write pass for `depth_key` was accepted by
    /// Panfrost. Invalidates CRC if the fence finishes with an error.
    pub(crate) fn mark_crc_submitted(
        &self,
        depth_key: Option<(u64, u32, u8)>,
        finish: &crate::Fence,
    ) {
        let access = self.0.image.clone();
        {
            let mut s = access.crc.lock().unwrap_or_else(|e| e.into_inner());
            s.valid = true;
            s.pending_prev = true;
            s.depth_key = depth_key;
            s.epoch = s.epoch.wrapping_add(1);
        }
        finish.on_complete(move |ok| {
            if !ok {
                access.invalidate_crc();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;

    #[test]
    fn publish_only_after_final_success_or_invalidate_both_planes() {
        let color = Arc::<Access>::default();
        let depth = Arc::<Access>::default();
        let cached = color.clone();
        let writer = color.write(Some(&depth)).unwrap();
        assert!(cached.read().is_err());
        assert!(depth.read().is_err());
        assert!(depth.host_write().is_err());
        writer.complete();
        drop(cached.read().unwrap());
        drop(depth.read().unwrap());
        // Simulate the two failure exits: a prefix was accepted but a
        // later submit returned Err, or the final wait timed out.
        drop(color.write(Some(&depth)).unwrap());
        for plane in [cached, color, depth] {
            assert!(plane.read().is_err());
            assert!(plane.write(None).is_err());
            assert!(plane.host_write().is_err());
        }
    }

    #[test]
    fn gpu_reader_chains_only_behind_the_tagged_writer_and_blocks_war() {
        let a = Arc::<Access>::default();
        // No live writer: an ordinary reader, never a chained one.
        assert_eq!(
            a.read_after(7).err().unwrap().kind(),
            io::ErrorKind::WouldBlock
        );
        let w = a.write(None).unwrap();
        // Untagged (host or not yet accepted) writes admit no reader.
        assert!(a.read().is_err());
        assert!(a.read_after(7).is_err());
        w.tag(7);
        // A different fence, or no fence, must still block.
        assert!(a.read_after(8).is_err());
        assert!(a.read_after(0).is_err());
        assert!(a.read().is_err());
        let r1 = a.read_after(7).unwrap();
        let r2 = a.read_after(7).unwrap();
        // While chained readers are live no other writer or host write starts.
        assert!(a.write(None).is_err());
        assert!(a.host_write().is_err());
        assert!(!a.private_idle());
        drop(r2);
        w.complete();
        // The remaining chained reader is now an ordinary reader of the
        // result: plain reads are admitted, every writer waits for it (WAR).
        assert_eq!(a.writer.load(Ordering::SeqCst), 0);
        drop(a.read().unwrap());
        assert_eq!(
            a.write(None).err().unwrap().kind(),
            io::ErrorKind::WouldBlock
        );
        assert!(a.host_write().is_err());
        assert!(a.read_after(7).is_err());
        drop(r1);
        assert!(a.private_idle());
        a.write(None).unwrap().complete();
    }

    #[test]
    fn failed_writer_poisons_chained_readers_without_revival() {
        let a = Arc::<Access>::default();
        let w = a.write(None).unwrap();
        w.tag(3);
        let r = a.read_after(3).unwrap();
        // Writer dropped without completion: its submit failed or the job
        // retired with an error. The plane must stay failed.
        drop(w);
        assert!(a.read_after(3).is_err());
        drop(r);
        assert_eq!(a.state.load(Ordering::SeqCst), FAILED);
        assert!(a.read().is_err());
        assert!(a.write(None).is_err());
        assert!(a.host_write().is_err());
    }

    #[test]
    fn successor_writer_never_inherits_a_stale_chain() {
        let a = Arc::<Access>::default();
        let w = a.write(None).unwrap();
        w.tag(5);
        w.complete();
        // A new writer has the flag but is not yet tagged (or has another
        // fence). A reader that only waits on the old fence must block.
        let next = a.write(None).unwrap();
        assert!(a.read_after(5).is_err());
        next.tag(6);
        assert!(a.read_after(5).is_err());
        let r = a.read_after(6).unwrap();
        next.complete();
        drop(r);
        assert!(a.private_idle());
    }

    #[test]
    fn failed_host_publication_rejects_aliases_but_acquisition_is_retryable() {
        use super::super::host_transfer;
        use std::{cell::Cell, os::unix::net::UnixStream};
        for failure in [Some(true), Some(false), None] {
            // Distinct, live identities for testing the alias registry only.
            let fd: OwnedFd = UnixStream::pair().unwrap().0.into();
            let file = Arc::new(File::from(fd));
            let access = Access::import(file.clone()).unwrap();
            let alias = Access::import(Arc::new(file.try_clone().unwrap())).unwrap();
            let mut bytes = [0x55; 8192];
            let copied = Cell::new(false);
            let result = host_transfer(
                Some(access.host_write().unwrap()),
                |start| {
                    assert_eq!(copied.get(), !start);
                    assert_eq!(
                        alias.read().err().unwrap().kind(),
                        io::ErrorKind::WouldBlock
                    );
                    if failure == Some(start) {
                        return Err(io::Error::from_raw_os_error(libc::EIO));
                    }
                    Ok(())
                },
                || {
                    bytes[4095..4097].copy_from_slice(&[1, 2]);
                    copied.set(true);
                },
            );
            assert_eq!(result.is_err(), failure.is_some());
            assert_eq!(copied.get(), failure != Some(true));
            assert_eq!(
                &bytes[4094..4098],
                if copied.get() {
                    &[0x55, 1, 2, 0x55]
                } else {
                    &[0x55; 4]
                }
            );
            let valid = failure != Some(false);
            assert_eq!(alias.read().is_ok(), valid);
            assert_eq!(alias.duplicate(&file).is_ok(), valid);
            assert_eq!(Access::import(file.clone()).is_ok(), valid);
            assert_eq!(access.host_write().is_ok(), valid);
        }
    }

    #[test]
    fn private_host_copy_cannot_complete_the_outer_writer() {
        let image = Arc::<Access>::default();
        let owner = image.write(None).unwrap();
        super::super::host_transfer(None, |_| Ok(()), || {}).unwrap();
        assert_eq!(
            image.read().err().unwrap().kind(),
            io::ErrorKind::WouldBlock
        );
        owner.complete();
        drop(image.read().unwrap());
    }

    #[test]
    fn failed_second_reservation_rolls_back_without_poisoning_color() {
        let color = Arc::<Access>::default();
        let depth = Arc::<Access>::default();
        assert!(color.write(Some(&color)).is_err());
        let readers = [depth.read().unwrap(), depth.read().unwrap()];
        assert!(color.write(Some(&depth)).is_err());
        drop(color.host_write().unwrap());
        drop(readers);
        color.write(Some(&depth)).unwrap().complete();
        drop(depth.write(None).unwrap());
        assert!(color.write(Some(&depth)).is_err());
        drop(color.read().unwrap());
    }

    #[test]
    fn outstanding_sample_blocks_a_concurrent_writer_without_waiting() {
        let a = Arc::<Access>::default();
        let reader = a.read().unwrap();
        std::thread::scope(|s| {
            s.spawn(|| {
                drop(a.read().unwrap());
                assert!(a.write(None).is_err());
                assert!(a.host_write().is_err());
            })
            .join()
            .unwrap();
        });
        drop(reader);
        let write = a.write(None).unwrap();
        std::thread::scope(|s| {
            s.spawn(|| assert!(a.read().is_err())).join().unwrap();
        });
        write.complete();
        drop(a.read().unwrap());
    }

    // Only test the private identity table here. These ordinary files
    // never enter Device::import or stand in for valid DRM devices.
    #[test]
    fn reservation_contract_survives_export_and_reimport_across_files() {
        use crate::submit::faults::fixture;
        let first = fixture();
        let second = fixture();
        let native = Buffer::retirement_fixture_at(&first, 21);
        let before = native.mapping();
        // Exercise only the identity handoff after successful PRIME
        // export/import. No test descriptor is passed to Device::import.
        let fd: OwnedFd = std::os::unix::net::UnixStream::pair().unwrap().0.into();
        let file = Arc::new(File::from(fd));
        native.0.image.attach(file.clone()).unwrap();
        let import = |handle| {
            let mut b = Buffer::retirement_fixture_at(&second, handle);
            Arc::get_mut(&mut b.0).unwrap().image =
                Access::import(Arc::new(file.try_clone().unwrap())).unwrap();
            b
        };
        let alias = import(22);
        assert_eq!(before, native.mapping());
        assert_ne!(before.file, alias.mapping().file);
        assert_ne!(before.generation, alias.generation());
        assert!(native.shares_image(&alias));
        let read = alias.image_read().unwrap();
        assert!(
            matches!(native.begin_image_write(None), Err(e) if e.kind() == io::ErrorKind::WouldBlock)
        );
        drop(read);
        drop(native);
        assert_eq!(alias.mapping().reservation, before.reservation);
        assert_eq!(import(23).mapping().reservation, before.reservation);
        // An unrelated allocation on the second file may reuse the
        // native handle number, including while its alias is pinned.
        let other = Buffer::retirement_fixture_at(&second, before.handle);
        assert!(!other.shares_image(&alias));
        assert_ne!(other.mapping().reservation, alias.mapping().reservation);
    }

    #[test]
    fn duplicate_fds_share_failure_but_recycled_fd_numbers_do_not() {
        let first = Arc::new(File::open(std::env::current_exe().unwrap()).unwrap());
        let duplicate = Arc::new(first.try_clone().unwrap());
        let replacement = File::open(".").unwrap();
        let native = Arc::<Access>::default();
        native.attach(first.clone()).unwrap();
        let identity = native.pin.get().unwrap().key;
        let write = native.write(None).unwrap();
        let other = Access::import(duplicate.clone()).unwrap();
        assert!(Arc::ptr_eq(&native, &other));
        assert!(other.read().is_err());
        drop(write);
        drop(native);
        assert!(Access::import(first.clone()).is_err());
        assert!(other.read().is_err());
        let number = duplicate.as_raw_fd();
        // SAFETY: both open descriptors are owned exclusively by this test.
        // dup2 replaces only the file behind our own live descriptor.
        assert_eq!(
            unsafe { libc::dup2(replacement.as_raw_fd(), number) },
            number
        );
        let fresh = Access::import(duplicate).unwrap();
        assert!(!Arc::ptr_eq(&other, &fresh));
        drop(fresh.read().unwrap());
        assert!(Access::import(first).is_err());
        drop(other);
        assert!(!ALIASES.lock().unwrap().contains_key(&identity));
    }

    #[test]
    fn exported_descriptor_is_cloexec_and_outlives_the_original_file() {
        use std::io::Read;
        let file = Arc::new(File::open("/dev/zero").unwrap());
        let access = Access::import(file.clone()).unwrap();
        let key = access.pin.get().unwrap().key;
        let write = access.write(None).unwrap();
        assert!(access.duplicate(&file).is_err());
        write.complete();
        let mut output = File::from(access.duplicate(&file).unwrap());
        assert_ne!(file.as_raw_fd(), output.as_raw_fd());
        // SAFETY: F_GETFD only queries the flags of this live descriptor.
        let flags = unsafe { libc::fcntl(output.as_raw_fd(), libc::F_GETFD) };
        assert!(flags >= 0 && flags & libc::FD_CLOEXEC != 0);
        drop(access.write(None).unwrap());
        assert!(access.duplicate(&file).is_err());
        drop(file);
        drop(access);
        assert!(!ALIASES.lock().unwrap().contains_key(&key));
        let meta = output.metadata().unwrap();
        assert_eq!((meta.dev(), meta.ino()), key);
        let mut data = [0xff; 4];
        output.read_exact(&mut data).unwrap();
        assert_eq!(data, [0; 4]);
    }

    #[test]
    fn last_reader_pins_identity_and_reclaims_the_registry_entry_on_drop() {
        let first = Arc::new(File::open("/dev/null").unwrap());
        let access = Access::import(first.clone()).unwrap();
        let key = access.pin.get().unwrap().key;
        let pin = access.read().unwrap();
        drop(access);
        drop(first);
        assert!(ALIASES.lock().unwrap().contains_key(&key));
        assert_eq!(
            pin.0.pin.get().unwrap()._file.metadata().unwrap().ino(),
            key.1
        );
        drop(pin);
        assert!(!ALIASES.lock().unwrap().contains_key(&key));
    }
}
