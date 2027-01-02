//! Native GEM and PRIME buffer ownership. A handle names one object in one
//! open DRM file. PRIME can return an existing handle without adding a ref.
mod cache;
mod image;
mod later;
mod meshes;
mod rows;
use super::{Device, Render, drm, invalid, next_id, unsupported};
pub(crate) use cache::Cache;
use cache::Idle;
pub(crate) use image::CrcShape;
pub use image::{ImageRead, ImageWrite};
pub(crate) use later::Later;
pub(crate) use meshes::Slabs;
use std::{
    collections::HashMap,
    fs::File,
    io,
    os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd},
    ptr::NonNull,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, Weak,
        atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering},
    },
};

const NOEXEC: u32 = 1;
const HEAP: u32 = 2;
const WB: u32 = 4;
const HEAP_PAGE: u32 = 2 << 20;
const PC_SEGMENT: u64 = 16 << 20;
const DMA_BUF_READ: u64 = 1;
const DMA_BUF_WRITE: u64 = 2;
const DMA_BUF_END: u64 = 4;
// Match the GL group's texture budget. This is also the aggregate
// allowance for uncharged destinations on each render file.
const IMAGE_SCRATCH_LIMIT: usize = 96 << 20;

impl Drop for Render {
    fn drop(&mut self) {
        let cache = self.cache.get_mut().unwrap_or_else(|e| e.into_inner());
        for idle in cache.empty() {
            idle.free(&self.fd);
        }
    }
}

impl Idle {
    fn free(self, fd: &File) {
        drop(self.map);
        close(fd, self.handle);
    }
}

/// What new memory has in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Contents {
    Zero,
    /// What another buffer had there, for callers that fill all of it.
    Any,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryKind {
    /// Non-executable, normally write-combined on RK3326.
    Data,
    /// Request native write-back memory with explicit cache maintenance.
    Cached,
    /// A single power-of-two block constrained by the 24-bit instruction PC.
    Code,
    /// VA reservation with 2 MiB on-demand backing and no CPU mapping.
    TilerHeap,
    /// The colors of passes that have no image for them. Nobody stores them, so
    /// that this is a range of addresses without any memory.
    Unseen,
}

impl MemoryKind {
    fn layout(self, bytes: u32, page: u32) -> io::Result<(u32, u32)> {
        if bytes == 0 || !page.is_power_of_two() {
            return Err(invalid("empty buffer or invalid page size"));
        }
        let (align, flags) = match self {
            Self::Data => (page, NOEXEC),
            Self::Cached => (page, NOEXEC | WB),
            Self::Code => {
                let size = bytes
                    .max(page)
                    .checked_next_power_of_two()
                    .filter(|size| u64::from(*size) < PC_SEGMENT)
                    .ok_or_else(|| invalid("code BO must be smaller than a 16 MiB PC segment"))?;
                return Ok((size, 0));
            }
            Self::TilerHeap | Self::Unseen => (HEAP_PAGE, NOEXEC | HEAP),
        };
        let size = bytes
            .checked_next_multiple_of(align)
            .ok_or_else(|| invalid("page aligned BO size overflow"))?;
        Ok((size, flags))
    }
}

fn validate_va(va: u64, size: u32, flags: u32, page: u32) -> io::Result<()> {
    let end = va
        .checked_add(u64::from(size))
        .ok_or_else(|| invalid("VA overflow"))?;
    if size == 0 || va < 32 << 20 || end > 1 << 32 || !va.is_multiple_of(u64::from(page)) {
        return Err(invalid("outside Panfrost GPU VA range"));
    }
    if flags & NOEXEC == 0
        && (!size.is_power_of_two()
            || u64::from(size) >= PC_SEGMENT
            || !va.is_multiple_of(u64::from(size))
            || va / PC_SEGMENT != (end - 1) / PC_SEGMENT)
    {
        return Err(invalid("invalid Bifrost executable placement"));
    }
    if flags & HEAP != 0
        && (!va.is_multiple_of(u64::from(HEAP_PAGE))
            || !size.is_multiple_of(HEAP_PAGE)
            || flags & NOEXEC == 0)
    {
        return Err(invalid("invalid tiler heap placement"));
    }
    Ok(())
}

pub(super) type Registry = Mutex<HashMap<u32, Weak<Storage>>>;

/// A single page-rounded texture or sampler-view allocation. Tokens hold
/// only the byte counter and, for a rebound view, the original texel token.
/// They cannot keep a buffer, renderer or caller callback alive.
#[derive(Debug)]
pub struct TextureCharge {
    budget: Arc<AtomicUsize>,
    limit: usize,
    bytes: u32,
    page: u32,
    backing: Option<Arc<Self>>,
    attached: AtomicBool,
}
impl TextureCharge {
    pub fn reserve(
        budget: &Arc<AtomicUsize>,
        limit: usize,
        bytes: u32,
        page: u32,
    ) -> io::Result<Arc<Self>> {
        Self::new(budget, limit, bytes, page, None)
    }
    pub fn descriptor(self: &Arc<Self>, page: u32) -> io::Result<Arc<Self>> {
        if self.page != page {
            return Err(invalid("sampler view changed page size"));
        }
        let root = self.backing.as_ref().unwrap_or(self);
        Self::new(
            &root.budget,
            root.limit,
            g31_bifrost::texture::TEXTURE_BYTES as u32,
            page,
            Some(root.clone()),
        )
    }
    fn new(
        budget: &Arc<AtomicUsize>,
        limit: usize,
        bytes: u32,
        page: u32,
        backing: Option<Arc<Self>>,
    ) -> io::Result<Arc<Self>> {
        if page < 4096 {
            return Err(invalid("invalid texture allocation page size"));
        }
        let (bytes, _) = MemoryKind::Data.layout(bytes, page)?;
        budget
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                n.checked_add(bytes as usize)
                    .filter(|&amount| amount <= limit)
            })
            .map_err(|_| io::ErrorKind::OutOfMemory)?;
        Ok(Arc::new(Self {
            budget: budget.clone(),
            limit,
            bytes,
            page,
            backing,
            attached: AtomicBool::new(false),
        }))
    }
}
impl Drop for TextureCharge {
    fn drop(&mut self) {
        self.budget.fetch_sub(self.bytes as usize, Ordering::AcqRel);
    }
}

/// Storage layout of a private GPU render target or depth attachment BO.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum StorageLayout {
    #[default]
    Linear = 0,
    UTiled = 1,
    AfbcColor = 2,
    AfbcDepth = 3,
}

impl StorageLayout {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::UTiled,
            2 => Self::AfbcColor,
            3 => Self::AfbcDepth,
            _ => Self::Linear,
        }
    }
    pub fn is_afbc(self) -> bool {
        matches!(self, Self::AfbcColor | Self::AfbcDepth)
    }
    pub fn is_utiled(self) -> bool {
        self == Self::UTiled
    }
    pub fn ytr(self) -> bool {
        self == Self::AfbcColor
    }
    pub fn to_bifrost(self, pitch: u32) -> g31_bifrost::Layout {
        match self {
            Self::Linear => g31_bifrost::Layout::Linear { pitch },
            Self::UTiled => g31_bifrost::Layout::UTiled { pitch },
            Self::AfbcColor => g31_bifrost::Layout::AfbcTiled { ytr: true },
            Self::AfbcDepth => g31_bifrost::Layout::AfbcTiled { ytr: false },
        }
    }
}

#[derive(Debug, Clone)]
pub struct Buffer(pub(super) Arc<Storage>);

#[derive(Debug)]
pub(super) struct Storage {
    image: Arc<image::Access>,
    device: Arc<Render>,
    handle: u32,
    generation: u64,
    size: u32,
    va: u64,
    flags: u32,
    dma_buf: Option<Arc<File>>,
    map: Mutex<Option<Mapping>>,
    // A distinct VMA for a client using persistent WC host memory. Dropping
    // this mapping never revokes an internal transfer's pointer.
    client_map: Mutex<Option<Mapping>>,
    // The final owner may be an accepted/unknown GPU job. Storage::drop
    // closes GEM before Rust drops this field. Buffer clones stay one Arc.
    texture_charge: OnceLock<Arc<TextureCharge>>,
    // The last job that may still use this BO, by the number of its fence, or 0 if there is none.
    // Jobs that name a BO run one after the other, so the others have ended with it. Saves a
    // WAIT_BO ioctl. Imported memory has users that nobody knows.
    user: AtomicU64,
    // Set for client memory whose host and device access the client API
    // orders explicitly (Vulkan fences and barriers). GPU reads of it in
    // place never make internal CPU accesses wait for or refuse it.
    client_ordered: AtomicBool,
    // True once a `PANFROST_BO_HEAP` BO has completed at least one GPU pass
    // (its initial 2 MiB granule is faulted into the GPU MMU).
    heap_warm: AtomicBool,
    // True once an immutable read-only BO (e.g. cached shader code or texture
    // descriptor view) is fully populated; refuses further CPU writes and lets
    // submit skip `map.lock()`.
    sealed: AtomicBool,
    // See `MemoryKind::Unseen`.
    unseen: AtomicBool,
    // Storage layout of this private render target / depth plane (Linear, UTiled, or AFBC).
    storage_layout: AtomicU8,
    // Render-target pixel encoding format (`TargetFormat`, defaults to `Rgba8`).
    target_format: AtomicU8,
}

fn close(fd: &File, handle: u32) {
    let _ = drm::CLOSE.call(fd, &mut drm::Handle { handle, flags: 0 });
}

impl Buffer {
    fn listed(storage: Storage, table: &mut HashMap<u32, Weak<Storage>>) -> Self {
        let storage = Arc::new(storage);
        table.insert(storage.handle, Arc::downgrade(&storage));
        Self(storage)
    }
}

impl Storage {
    fn new(
        device: Arc<Render>,
        a: Allocation,
        generation: u64,
        map: Option<Mapping>,
        image: Arc<image::Access>,
    ) -> Self {
        Self {
            image,
            device,
            handle: a.handle,
            generation,
            size: a.size,
            va: a.va,
            flags: a.flags,
            user: AtomicU64::new(if a.dma_buf.is_some() { u64::MAX } else { 0 }),
            dma_buf: a.dma_buf,
            map: Mutex::new(map),
            client_map: Mutex::new(None),
            texture_charge: OnceLock::new(),
            client_ordered: AtomicBool::new(false),
            heap_warm: AtomicBool::new(a.flags & HEAP == 0),
            sealed: AtomicBool::new(false),
            unseen: AtomicBool::new(false),
            storage_layout: AtomicU8::new(StorageLayout::Linear as u8),
            target_format: AtomicU8::new(crate::TargetFormat::Rgba8.to_u8()),
        }
    }

    /// Whether nobody outside of this process and none of its other parts can
    /// know the memory any more. The GPU is done with it: jobs own what they
    /// use, except for memory that the client orders itself.
    fn is_reusable(&mut self) -> bool {
        !cfg!(any(test, debug_assertions))
            && !crate::triangle::batch::strict_audit()
            && self.dma_buf.is_none()
            && self.flags == NOEXEC
            && self.size <= cache::MAX_SIZE
            && !self.client_ordered.load(Ordering::Acquire)
            && self
                .client_map
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .is_none()
            && self.image.private_idle()
            && !self.device.lost.load(Ordering::Acquire)
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        let map = self.map.get_mut().unwrap_or_else(|e| e.into_inner()).take();
        if self.is_reusable() {
            self.texture_charge.take();
            let idle = Idle {
                handle: self.handle,
                size: self.size,
                va: self.va,
                map,
            };
            let mut table = self
                .device
                .buffers
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            table.remove(&self.handle);
            drop(table);
            let gone = {
                let cache = self.device.cache.lock();
                let mut cache = cache.unwrap_or_else(|e| e.into_inner());
                cache.put(idle, std::time::Instant::now())
            };
            for idle in gone {
                idle.free(&self.device.fd);
            }
            return;
        }
        drop(map);
        self.client_map
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let mut table = self
            .device
            .buffers
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        table.remove(&self.handle);
        close(&self.device.fd, self.handle);
    }
}

struct Allocation {
    handle: u32,
    size: u32,
    flags: u32,
    va: u64,
    dma_buf: Option<Arc<File>>,
}

impl Device {
    pub(crate) fn with_buffer_table<R>(
        &self,
        f: impl FnOnce(&mut HashMap<u32, Weak<Storage>>) -> R,
    ) -> Option<R> {
        let mut table = self.0.buffers.lock().ok()?;
        Some(f(&mut table))
    }

    /// Whether there is `MemoryKind::Cached`.
    pub fn has_cached_memory(&self) -> bool {
        self.info().drm_version[1] >= 6
    }

    pub fn allocate(&self, bytes: u32, kind: MemoryKind) -> io::Result<Buffer> {
        if kind == MemoryKind::Cached && !self.has_cached_memory() {
            return Err(unsupported("WB cache management needs Panfrost 1.6"));
        }
        let (size, flags) = kind.layout(bytes, self.0.info.page_size)?;
        let mut arg = drm::CreateBo {
            size,
            flags,
            ..Default::default()
        };
        let _fault_guard = self.0.pass_gate();
        let mut table = self.0.buffers.lock().unwrap_or_else(|e| e.into_inner());
        if drm::CREATE_BO.call(&self.0.fd, &mut arg).is_err() {
            // There is memory that only waits for its next use.
            let idle = {
                let cache = self.0.cache.lock();
                cache.unwrap_or_else(|e| e.into_inner()).empty()
            };
            for idle in idle {
                idle.free(&self.0.fd);
            }
            drm::CREATE_BO.call(&self.0.fd, &mut arg)?;
        }
        let buffer = self.register(
            &mut table,
            Allocation {
                handle: arg.handle,
                size,
                flags,
                va: arg.offset,
                dma_buf: None,
            },
        )?;
        let unseen = kind == MemoryKind::Unseen;
        buffer.0.unseen.store(unseen, Ordering::Relaxed);
        Ok(buffer)
    }

    /// Data memory that the caller fills before anybody reads it. Until then
    /// it can have what another buffer had.
    pub(crate) fn allocate_unzeroed(&self, bytes: u32) -> io::Result<Buffer> {
        let (size, flags) = MemoryKind::Data.layout(bytes, self.0.info.page_size)?;
        let found = {
            let mut cache = self.0.cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.take(size)
        };
        let Some(idle) = found else {
            return self.allocate(bytes, MemoryKind::Data);
        };
        let known = Allocation {
            handle: idle.handle,
            size,
            flags,
            va: idle.va,
            dma_buf: None,
        };
        let storage = Storage::new(self.0.clone(), known, next_id()?, idle.map, Arc::default());
        let mut table = self.0.buffers.lock().unwrap_or_else(|e| e.into_inner());
        Ok(Buffer::listed(storage, &mut table))
    }

    /// Retain our own fd reference, leaving ownership of the caller's fd intact.
    pub fn import(&self, fd: BorrowedFd<'_>) -> io::Result<Buffer> {
        let dma_buf = Arc::new(File::from(fd.try_clone_to_owned()?));
        let size = u32::try_from(dma_buf.metadata()?.len())
            .ok()
            .filter(|n| *n > 0)
            .ok_or_else(|| invalid("invalid dma-buf size"))?;
        let mut arg = drm::Prime {
            fd: dma_buf.as_raw_fd(),
            ..Default::default()
        };
        let mut table = self.0.buffers.lock().unwrap_or_else(|e| e.into_inner());
        drm::PRIME_IMPORT.call(&self.0.fd, &mut arg)?;
        let handle = arg.handle;
        if let Some(entry) = table.get(&handle) {
            // The last strong ref might already be gone with Drop blocked
            // behind this lock. Never close a GEM handle owned by that Drop.
            let buffer = entry
                .upgrade()
                .map(Buffer)
                .ok_or(io::ErrorKind::WouldBlock)?;
            // This may now be the last strong reference. On an identity
            // error Storage::drop must be free to lock the handle table.
            drop(table);
            buffer.0.image.attach(dma_buf)?;
            return Ok(buffer);
        }
        let mut address = drm::MapBo {
            handle,
            ..Default::default()
        };
        if let Err(e) = drm::GET_BO_OFFSET.call(&self.0.fd, &mut address) {
            close(&self.0.fd, handle);
            return Err(e);
        }
        self.register(
            &mut table,
            Allocation {
                handle,
                size,
                flags: NOEXEC,
                va: address.offset,
                dma_buf: Some(dma_buf),
            },
        )
    }

    fn register(
        &self,
        table: &mut HashMap<u32, Weak<Storage>>,
        a: Allocation,
    ) -> io::Result<Buffer> {
        if a.handle == 0 || table.contains_key(&a.handle) {
            return Err(invalid("invalid GEM handle returned"));
        }
        let create = || {
            let mut flags = a.flags;
            if self.info().drm_version[1] >= 6
                && (a.dma_buf.is_some()
                    || a.flags & WB != 0
                    || crate::triangle::batch::strict_audit())
            {
                let mut info = drm::QueryBo {
                    handle: a.handle,
                    ..Default::default()
                };
                drm::QUERY_BO.call(&self.0.fd, &mut info)?;
                if a.dma_buf.is_none() {
                    if info.extra != 0
                        || (info.flags & (HEAP | NOEXEC)) != (a.flags & (HEAP | NOEXEC))
                        || (a.flags & WB != 0 && info.flags & WB == 0)
                    {
                        return Err(invalid("unexpected effective Panfrost BO flags"));
                    }
                    flags = info.flags;
                }
            }
            validate_va(a.va, a.size, flags, self.0.info.page_size)?;
            let image = match &a.dma_buf {
                Some(fd) => image::Access::import(fd.clone())?,
                None => Arc::default(),
            };
            Ok((next_id()?, flags, image))
        };
        let (generation, flags, image) = create().inspect_err(|_| close(&self.0.fd, a.handle))?;
        let a = Allocation { flags, ..a };
        let storage = Storage::new(self.0.clone(), a, generation, None, image);
        Ok(Buffer::listed(storage, table))
    }
}

#[derive(Debug)]
pub(super) struct Mapping {
    ptr: NonNull<u8>,
    size: usize,
}

// SAFETY: the mapping owner is protected by its Storage mutex. Client access
// is explicitly synchronized by the FFI caller. No Rust slices escape.
unsafe impl Send for Mapping {}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: Mapping::new owns this mapping exactly once.
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast(), self.size);
        }
    }
}

impl Mapping {
    fn new(storage: &Storage) -> io::Result<Self> {
        let (file, offset) = if let Some(dma) = &storage.dma_buf {
            (dma.as_ref(), 0)
        } else {
            let mut map = drm::MapBo {
                handle: storage.handle,
                ..Default::default()
            };
            drm::MMAP_BO.call(&storage.device.fd, &mut map)?;
            (
                &storage.device.fd,
                map.offset
                    .try_into()
                    .map_err(|_| invalid("invalid mmap offset"))?,
            )
        };
        let size = storage.size as usize;
        // SAFETY: No fixed address, nonempty length, owned fd. Check MAP_FAILED
        // and reject zero to preserve Rust's pointer validity requirement.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                offset,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let Some(ptr) = NonNull::new(raw.cast::<u8>()) else {
            // SAFETY: mmap returned success at address zero.
            unsafe {
                libc::munmap(raw, size);
            }
            return Err(io::Error::other("zero-address mapping"));
        };
        Ok(Self { ptr, size })
    }
}

impl Buffer {
    #[cfg(test)]
    pub(super) fn retirement_fixture(device: &Device) -> Self {
        Self::retirement_fixture_at(device, 1)
    }
    #[cfg(test)]
    pub(super) fn retirement_alias(&self, device: &Device, handle: u32) -> Self {
        let mut alias = Self::retirement_fixture_at(device, handle);
        Arc::get_mut(&mut alias.0).unwrap().image = self.0.image.clone();
        alias
    }
    #[cfg(test)]
    pub(crate) fn batch_fixture(
        device: &Device,
        handle: u32,
        kind: MemoryKind,
        bytes: u32,
    ) -> Self {
        let mut b = Self::retirement_fixture_at(device, handle);
        let storage = Arc::get_mut(&mut b.0).unwrap();
        (storage.size, storage.flags) = kind.layout(bytes, device.info().page_size).unwrap();
        storage.va = u64::from(handle) << 24;
        assert!(
            device
                .0
                .buffers
                .lock()
                .unwrap()
                .insert(handle, Arc::downgrade(&b.0))
                .is_none()
        );
        b
    }
    #[cfg(test)]
    pub(super) fn retirement_fixture_at(device: &Device, handle: u32) -> Self {
        let a = Allocation {
            handle,
            size: 4096,
            flags: NOEXEC,
            va: (32 << 20) + u64::from(handle - 1) * 4096,
            dma_buf: None,
        };
        // Real buffers have a generation of their own even when two DRM files
        // happen to return the same number for them.
        let generation = next_id().unwrap();
        let storage = Storage::new(device.0.clone(), a, generation, None, Arc::default());
        Self(Arc::new(storage))
    }
    /// The job with this fence is going to use it.
    pub(crate) fn mark_submitted(&self, job: &crate::Fence) {
        if !self.0.client_ordered.load(Ordering::Acquire) {
            self.0.user.store(job.id(), Ordering::Release);
        }
    }
    /// Whether a job may still use it, as far as this process knows.
    #[cfg(test)]
    pub(crate) fn has_user(&self) -> bool {
        self.0.user.load(Ordering::Acquire) != 0
    }
    /// The job with this number has ended, as all those that used it before.
    pub(crate) fn mark_ended(&self, job: u64) {
        if self.0.user.load(Ordering::Relaxed) == job {
            self.forget_user(job);
        }
    }
    fn forget_user(&self, job: u64) {
        let user = &self.0.user;
        if self.0.dma_buf.is_none() {
            // Another job may have got it meanwhile.
            let _ = user.compare_exchange(job, 0, Ordering::AcqRel, Ordering::Relaxed);
        }
    }
    /// Data that never change.
    pub fn with_bytes(device: &Device, bytes: &[u8]) -> Option<Self> {
        let size = u32::try_from(bytes.len()).ok()?;
        let buffer = device.allocate(size, MemoryKind::Data).ok()?;
        buffer.write(0, bytes).ok()?;
        buffer.seal();
        Some(buffer)
    }
    /// Permanently mark this BO as read-only after populating immutable shader
    /// code, static vertex/index buffers, or texture view descriptors. Refuses
    /// later CPU writes and allows submit to skip per-BO `map` mutex locking.
    pub fn seal(&self) {
        self.0.sealed.store(true, Ordering::Release);
    }
    pub(crate) fn is_sealed(&self) -> bool {
        self.0.sealed.load(Ordering::Acquire)
    }
    pub(crate) fn is_client_ordered(&self) -> bool {
        self.0.client_ordered.load(Ordering::Acquire)
    }
    /// Native, non-imported client memory only. The caller's API orders
    /// all host and device accesses, so in-place GPU reads need no implicit
    /// WAIT_BO before later internal CPU accesses.
    pub(crate) fn set_client_ordered(&self) -> bool {
        if self.0.dma_buf.is_some() || self.is_imported() || self.is_heap() {
            return false;
        }
        if !self.0.client_ordered.load(Ordering::Relaxed) {
            self.0.client_ordered.store(true, Ordering::Release);
        }
        true
    }
    /// Write only if that takes no waiting. Returns false if a job has it.
    pub fn write_idle(&self, offset: u64, src: &[u8]) -> io::Result<bool> {
        if !self.is_free(usize::MAX) {
            return Ok(false);
        }
        match self.write(offset, src) {
            // The kernel knows that the last job has ended, but the thread that
            // gives back what it held has not got there yet.
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => Ok(false),
            done => done.map(|()| true),
        }
    }
    /// The caller knows from their fences that all jobs with it have ended, and that nobody
    /// hands over others meanwhile. So nobody has to ask the kernel.
    pub fn mark_retired(&self) {
        if self.0.dma_buf.is_none() {
            self.0.user.store(0, Ordering::Release);
        }
    }
    pub fn handle(&self) -> u32 {
        self.0.handle
    }
    pub fn generation(&self) -> u64 {
        self.0.generation
    }
    /// A pooled BO is never a client allocation. Check actual uniqueness
    /// rather than a racy strong-count sample. While holding the registry
    /// lock, detach only its own weak pointer. Arc::get_mut now rejects
    /// external Weak handles too, and the table is restored before unlock.
    pub(crate) fn is_unshared(&self) -> bool {
        Arc::strong_count(&self.0) == 1 && !self.is_imported()
    }

    pub(crate) fn private_batch_storage(
        &mut self,
        device: &Device,
        bytes: u32,
        kind: MemoryKind,
    ) -> bool {
        self.0.texture_charge.get().is_none() && self.private_storage(device, bytes, kind)
    }

    /// Reuse an unpublished, fully superseded linear image. The original
    /// page charge stays attached. A descriptor, imported alias, live GPU
    /// job, host map or even a weak external BO reference prevents reuse.
    pub fn reusable_image_store(
        &mut self,
        device: &Device,
        bytes: u32,
        budget: &Arc<AtomicUsize>,
    ) -> bool {
        !device.is_lost()
            && self.storage_layout() == StorageLayout::Linear
            && self.0.texture_charge.get().is_some_and(|charge| {
                Arc::ptr_eq(&charge.budget, budget)
                    && charge.backing.is_none()
                    && Arc::strong_count(charge) == 1
            })
            && self.private_storage(device, bytes, MemoryKind::Data)
    }

    fn private_storage(&mut self, device: &Device, bytes: u32, kind: MemoryKind) -> bool {
        let Ok((size, flags)) = kind.layout(bytes, device.info().page_size) else {
            return false;
        };
        if !Arc::ptr_eq(&self.0.device, &device.0)
            || self.0.flags != flags
            || self.0.size != size
            || self.is_imported()
            || self.image_failed()
            || self.0.map.is_poisoned()
        {
            return false;
        }
        let Ok(mut table) = device.0.buffers.lock() else {
            return false;
        };
        let Some(entry) = table.get_mut(&self.handle()) else {
            return false;
        };
        if entry.as_ptr() != Arc::as_ptr(&self.0) {
            return false;
        }
        *entry = Weak::new();
        let private = Arc::get_mut(&mut self.0).is_some_and(|s| {
            s.client_map.get_mut().is_ok_and(|map| map.is_none())
                && Arc::get_mut(&mut s.image).is_some_and(|image| image.private_idle())
        });
        *entry = Arc::downgrade(&self.0);
        private
    }

    pub(crate) fn private_batch_storage_at_least(
        &mut self,
        device: &Device,
        min_bytes: u32,
        max_bytes: u32,
        kind: MemoryKind,
    ) -> bool {
        device
            .with_buffer_table(|table| {
                self.check_private_batch_in_table(device, table, min_bytes, max_bytes, kind)
            })
            .unwrap_or(false)
    }

    pub(crate) fn check_private_batch_in_table(
        &mut self,
        device: &Device,
        table: &mut HashMap<u32, Weak<Storage>>,
        min_bytes: u32,
        max_bytes: u32,
        kind: MemoryKind,
    ) -> bool {
        let Ok((min_size, flags)) = kind.layout(min_bytes, device.info().page_size) else {
            return false;
        };
        if !Arc::ptr_eq(&self.0.device, &device.0)
            || self.0.flags != flags
            || self.0.size < min_size
            || self.0.size > max_bytes.max(min_size)
            || self.is_imported()
            || self.0.texture_charge.get().is_some()
            || self.image_failed()
            || self.0.map.is_poisoned()
        {
            return false;
        }
        let Some(entry) = table.get_mut(&self.handle()) else {
            return false;
        };
        if entry.as_ptr() != Arc::as_ptr(&self.0) {
            return false;
        }
        *entry = Weak::new();
        let private = Arc::get_mut(&mut self.0).is_some_and(|s| {
            s.client_map.get_mut().is_ok_and(|map| map.is_none())
                && Arc::get_mut(&mut s.image).is_some_and(|image| image.private_idle())
        });
        *entry = Arc::downgrade(&self.0);
        private
    }

    pub fn file_id(&self) -> u64 {
        self.0.device.id
    }
    pub fn gpu_va(&self) -> u64 {
        self.0.va
    }
    pub fn size(&self) -> u64 {
        self.0.size.into()
    }
    /// Whether this is for the lists of a tiler.
    pub fn is_heap(&self) -> bool {
        self.0.flags & HEAP != 0 && !self.is_unseen()
    }
    /// Whether these are colors that no pass stores.
    pub fn is_unseen(&self) -> bool {
        self.0.unseen.load(Ordering::Relaxed)
    }
    pub(crate) fn is_heap_warm(&self) -> bool {
        self.0.heap_warm.load(Ordering::Acquire)
    }
    pub(crate) fn mark_heap_warm(&self) {
        self.0.heap_warm.store(true, Ordering::Release);
    }
    pub(super) fn transfer_data(&self) -> bool {
        self.0.flags & (HEAP | NOEXEC) == NOEXEC && !self.image_failed()
    }
    pub(super) fn address_data(&self) -> bool {
        self.transfer_data()
            && self.0.texture_charge.get().is_none()
            && self.0.handle != 0
            && self.0.generation != 0
            && validate_va(
                self.0.va,
                self.0.size,
                self.0.flags,
                self.0.device.info.page_size,
            )
            .is_ok()
    }
    pub(super) fn image_identity(&self) -> usize {
        Arc::as_ptr(&self.0.image).addr()
    }
    pub fn is_imported(&self) -> bool {
        self.0.dma_buf.is_some()
    }
    pub fn storage_layout(&self) -> StorageLayout {
        StorageLayout::from_u8(self.0.storage_layout.load(Ordering::Relaxed))
    }
    pub fn set_storage_layout(&self, layout: StorageLayout) {
        self.0.storage_layout.store(layout as u8, Ordering::Relaxed);
    }
    pub fn target_format(&self) -> crate::TargetFormat {
        crate::TargetFormat::from_u8(self.0.target_format.load(Ordering::Relaxed))
    }
    pub fn set_target_format(&self, format: crate::TargetFormat) {
        self.0
            .target_format
            .store(format.to_u8(), Ordering::Relaxed);
    }
    pub fn set_utiled(&self, tiled: bool) {
        self.set_storage_layout(if tiled {
            StorageLayout::UTiled
        } else {
            StorageLayout::Linear
        });
    }
    pub fn is_utiled(&self) -> bool {
        self.storage_layout().is_utiled()
    }
    pub fn is_afbc(&self) -> bool {
        self.storage_layout().is_afbc()
    }
    pub fn owner_device(&self) -> Device {
        Device(self.0.device.clone(), crate::View::default())
    }

    /// Charge redirected image stores independently of the destination.
    /// Only share its accounting domain. A live destination must not pin
    /// a retired sink, and a private sink must not pin a GL level.
    pub(super) fn image_scratch_charge(
        &self,
        bytes: u64,
    ) -> io::Result<Option<(u32, Arc<TextureCharge>)>> {
        if bytes == 0 {
            return Ok(None);
        }
        let device = &self.0.device;
        let page = device.info.page_size;
        let rounded = bytes
            .checked_next_multiple_of(u64::from(page))
            .filter(|n| *n <= IMAGE_SCRATCH_LIMIT as u64)
            .ok_or(io::ErrorKind::OutOfMemory)? as u32;
        let (budget, limit) = self
            .0
            .texture_charge
            .get()
            .map_or((&device.image_scratch, IMAGE_SCRATCH_LIMIT), |source| {
                (&source.budget, source.limit)
            });
        let token = TextureCharge::reserve(budget, limit, rounded, page)?;
        Ok(Some((rounded, token)))
    }
    pub(super) fn charge_texture(
        &mut self,
        token: &Arc<TextureCharge>,
        source: Option<&Buffer>,
    ) -> io::Result<()> {
        let owned = match (source, token.backing.as_ref()) {
            (None, None) => true,
            (Some(src), Some(root)) => src
                .0
                .texture_charge
                .get()
                .is_some_and(|p| Arc::ptr_eq(p, root)),
            _ => false,
        };
        if !owned
            || self.0.device.info.page_size != token.page
            || self.0.size != token.bytes
            || !self.transfer_data()
            || self.is_imported()
            || Arc::strong_count(&self.0) != 1
            || self.0.texture_charge.get().is_some()
        {
            return Err(invalid(
                "texture budget does not match the private allocation",
            ));
        }
        if token.attached.swap(true, Ordering::AcqRel) {
            return Err(invalid("texture budget token already in use"));
        }
        self.0
            .texture_charge
            .set(token.clone())
            .map_err(|_| invalid("texture already accounted"))
    }
    pub fn is_write_back(&self) -> bool {
        self.0.flags & WB != 0 && !self.is_heap()
    }

    /// Expose only native data memory. The explicit mapping API never
    /// bypasses dma-buf acquire/release. With write-back memory the caller
    /// says with `sync_client` when the caches have to agree with it.
    ///
    /// # Safety
    /// The caller keeps this BO alive, synchronizes host and device writes,
    /// and stops all pointer use before unmap_client or final release.
    pub unsafe fn map_client(&self, offset: u64, bytes: usize) -> io::Result<*mut u8> {
        if self.0.flags & !WB != NOEXEC
            || self.is_imported()
            || bytes == 0
            || offset
                .checked_add(bytes as u64)
                .is_none_or(|end| end > self.size())
        {
            return Err(invalid("invalid native map range"));
        }
        let mut guard = self
            .0
            .client_map
            .lock()
            .map_err(|_| io::Error::other("client map poisoned"))?;
        if guard.is_some() {
            return Err(io::ErrorKind::ResourceBusy.into());
        }
        let mapping = Mapping::new(&self.0)?;
        // SAFETY: the whole requested byte range lies inside this mapping.
        let ptr = unsafe { mapping.ptr.as_ptr().add(offset as usize) };
        *guard = Some(mapping);
        self.0.image.set_client_mapped(true);
        memory_barrier();
        Ok(ptr)
    }
    /// # Safety
    /// No pointer from map_client may be used concurrently or afterwards.
    pub unsafe fn unmap_client(&self) {
        memory_barrier();
        let mut map = self.0.client_map.lock().unwrap_or_else(|p| p.into_inner());
        map.take();
        self.0.image.set_client_mapped(false);
    }

    /// Bring what the CPU has written through `map_client` into the memory. With `again` the
    /// CPU also forgets what it has read there.
    pub fn sync_client(&self, offset: u64, bytes: u64, again: bool) -> io::Result<()> {
        let end = offset.checked_add(bytes).filter(|&end| end <= self.size());
        let (Some(_), Ok(offset), Ok(bytes)) = (end, offset.try_into(), bytes.try_into()) else {
            return Err(invalid("invalid range of a mapping"));
        };
        memory_barrier();
        let map = self.0.client_map.lock().unwrap_or_else(|p| p.into_inner());
        let map = map
            .as_ref()
            .ok_or_else(|| invalid("a range without a mapping"))?;
        self.sync_native(map, offset, bytes, again)
    }

    pub fn export(&self) -> io::Result<OwnedFd> {
        if self.is_heap() {
            return Err(invalid("tiler heaps cannot be exported"));
        }
        if let Some(file) = &self.0.dma_buf {
            // A scanout import retains the exact file the display supplied.
            // Duplicate it without asking another DRM driver to re-export.
            return self.0.image.duplicate(file);
        }
        let _read = self.image_read()?;
        let mut req = drm::Prime {
            handle: self.handle(),
            fd: -1,
            flags: (libc::O_RDWR | libc::O_CLOEXEC) as u32,
        };
        drm::PRIME_EXPORT.call(&self.0.device.fd, &mut req)?;
        if req.fd < 0 {
            return Err(io::Error::other("DRM PRIME failed to return an fd"));
        }
        // SAFETY: PRIME_HANDLE_TO_FD transferred a new fd on success.
        let file = unsafe { File::from_raw_fd(req.fd) };
        self.0.image.attach(Arc::new(file.try_clone()?))?;
        Ok(file.into())
    }

    pub(super) fn lock(&self) -> io::Result<MutexGuard<'_, Option<Mapping>>> {
        self.0
            .map
            .lock()
            .map_err(|_| io::Error::other("buffer map poisoned"))
    }

    /// Caller resolves explicit dependencies first. WAIT_BO additionally
    /// refuses pending implicit GPU accesses without stalling a worker.
    pub fn write(&self, offset: u64, src: &[u8]) -> io::Result<()> {
        self.write_with(offset, src, None)
    }

    /// Populate a freshly bump-allocated, 64-byte-aligned disjoint slice of a
    /// private write-combined read-only mesh slab without waiting on earlier
    /// GPU reads from unrelated slices of the same BO.
    pub(crate) fn write_arena_slice(&self, offset: u64, src: &[u8]) -> io::Result<()> {
        if !offset.is_multiple_of(64) {
            return Err(invalid("invalid mesh arena slice write"));
        }
        self.write_slab(offset, src)
    }
    /// The same at any offset.
    pub(crate) fn write_slab(&self, offset: u64, src: &[u8]) -> io::Result<()> {
        self.slab(offset, src.len(), |to| {
            // SAFETY: a range of the mapping, which no job uses.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), to, src.len()) };
            memory_barrier();
        })
    }
    /// Read what a job has left in a part of a slab. The caller knows from its
    /// fence that it is done. Others can use the rest of the slab.
    pub(crate) fn read_slab(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        self.slab(offset, dst.len(), |from| {
            memory_barrier();
            // SAFETY: a range of the mapping, which no job changes.
            unsafe { read_uncached(from, dst) }
        })
    }
    /// The same for a part of a buffer with code that no job has used yet.
    pub(crate) fn write_code(&self, offset: u64, code: &[u8]) -> io::Result<()> {
        if self.0.flags != 0 {
            return Err(invalid("code in a buffer for data"));
        }
        self.part(offset, code.len(), |to| {
            // SAFETY: a range of the mapping, which no job uses.
            unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), to, code.len()) };
            memory_barrier();
        })
    }
    /// Access a part of a private write-combined slab without waiting for the
    /// jobs that use other parts of it.
    fn slab(&self, offset: u64, bytes: usize, access: impl FnOnce(*mut u8)) -> io::Result<()> {
        if !self.transfer_data() {
            return Err(invalid("invalid access to a slab"));
        }
        self.part(offset, bytes, access)
    }
    fn part(&self, offset: u64, bytes: usize, access: impl FnOnce(*mut u8)) -> io::Result<()> {
        if self.is_imported()
            || self.is_write_back()
            || self.is_sealed()
            || offset
                .checked_add(bytes as u64)
                .is_none_or(|end| end > self.size())
        {
            return Err(invalid("invalid access to a slab"));
        }
        if bytes == 0 {
            return Ok(());
        }
        let mut guard = self.lock()?;
        let map = match &*guard {
            Some(map) => map,
            None => guard.insert(Mapping::new(&self.0)?),
        };
        // SAFETY: the range lies in the mapping, and the lock keeps that.
        access(unsafe { map.ptr.as_ptr().add(offset as usize) });
        Ok(())
    }
    pub(super) fn write_with(
        &self,
        offset: u64,
        src: &[u8],
        writer: Option<&ImageWrite>,
    ) -> io::Result<()> {
        self.access(offset, src.len(), true, writer, |ptr| {
            // SAFETY: checked mapping range; no other host view is exposed.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len()) }
        })
    }

    /// Initialize a fresh or exclusively retired private GEM allocation.
    /// Only descriptor and input ranges need to be populated by the CPU.
    pub(super) fn initialize_data(
        &mut self,
        len: u32,
        encode: impl FnOnce(&mut [u8]),
    ) -> io::Result<()> {
        self.check_private_data()?;
        self.access(0, len as usize, true, None, |ptr| {
            // SAFETY: access bounds and exclusively locks the mapped range.
            // The private data BO has not escaped to any client.
            encode(unsafe { std::slice::from_raw_parts_mut(ptr, len as usize) })
        })
    }

    fn check_private_data(&mut self) -> io::Result<()> {
        let map = self.0.client_map.lock();
        let map = map.map_err(|_| io::Error::other("client mapping poisoned"))?;
        if !self.transfer_data()
            || self.is_imported()
            || Arc::strong_count(&self.0) != 1
            || map.is_some()
        {
            return Err(invalid("expected private data allocation"));
        }
        Ok(())
    }

    /// All bytes of such an allocation. They stay mapped as long as somebody
    /// has the buffer. The caller is the only one to write there, and no longer
    /// once a job can read them.
    pub(super) fn private_bytes(&mut self) -> io::Result<NonNull<[u8]>> {
        self.check_private_data()?;
        let size = self.size() as usize;
        let mut start = None;
        self.access(0, size, true, None, |ptr| start = NonNull::new(ptr))?;
        let start = start.ok_or_else(|| invalid("a buffer without a mapping"))?;
        Ok(NonNull::slice_from_raw_parts(start, size))
    }

    /// Whether no job uses it, also if somebody else orders the accesses.
    pub fn is_idle(&self) -> bool {
        if self.0.device.submit_users(self.handle()).is_err() {
            return false;
        }
        let mut wait = drm::WaitBo {
            handle: self.handle(),
            ..Default::default()
        };
        drm::WAIT_BO.call(&self.0.device.fd, &mut wait).is_ok()
    }

    /// Whether there are no more than `handles` of it, and no job uses it.
    pub(super) fn is_free(&self, handles: usize) -> bool {
        if Arc::strong_count(&self.0) > handles || self.is_imported() {
            return false;
        }
        let user = self.0.user.load(Ordering::Acquire);
        if user != 0 {
            if self.0.device.submit_users(self.handle()).is_err() {
                return false;
            }
            let mut wait = drm::WaitBo {
                handle: self.handle(),
                ..Default::default()
            };
            if drm::WAIT_BO.call(&self.0.device.fd, &mut wait).is_err() {
                return false;
            }
            self.forget_user(user);
        }
        true
    }

    /// Change private data. The caller knows from `is_free` that nobody reads
    /// them, and nobody else can by now.
    pub(super) fn change(
        &self,
        offset: u64,
        len: u32,
        change: impl FnOnce(&mut [u8]),
    ) -> io::Result<()> {
        if !self.transfer_data() || self.is_imported() {
            return Err(invalid("expected private data"));
        }
        self.access(offset, len as usize, true, None, |ptr| {
            // SAFETY: a checked range of the mapping, which is locked.
            change(unsafe { std::slice::from_raw_parts_mut(ptr, len as usize) })
        })
    }

    pub fn read(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        self.read_with(offset, dst, None)
    }

    pub fn read_owned(&self, offset: u64, dst: &mut [u8], owned: &[ImageWrite]) -> io::Result<()> {
        let owner = owned.iter().find(|w| w.owns(self));
        self.read_with(offset, dst, owner)
    }
    pub(super) fn read_with(
        &self,
        offset: u64,
        dst: &mut [u8],
        writer: Option<&ImageWrite>,
    ) -> io::Result<()> {
        self.access(offset, dst.len(), false, writer, |ptr| {
            // SAFETY: the source is within the mapping of the BO.
            unsafe { read_uncached(ptr, dst) }
        })
    }

    fn access(
        &self,
        offset: u64,
        len: usize,
        write: bool,
        writer: Option<&ImageWrite>,
        copy: impl FnOnce(*mut u8),
    ) -> io::Result<()> {
        let (_read, host) = if let Some(owner) = writer {
            if !owner.owns(self) {
                return Err(invalid("foreign writeback lease"));
            }
            (None, None)
        } else if write {
            (None, Some(self.0.image.host_write()?))
        } else {
            (Some(self.image_read()?), None)
        };
        if (write && self.is_sealed())
            || self.is_heap()
            || offset
                .checked_add(len as u64)
                .is_none_or(|end| end > self.size())
        {
            return Err(invalid("unmappable BO range"));
        }
        if len == 0 {
            return Ok(());
        }
        let asks = self.0.dma_buf.is_some()
            || (self.0.user.load(Ordering::Acquire) != 0
                && !self.0.client_ordered.load(Ordering::Acquire));
        if asks {
            self.0.device.submit_users(self.handle())?;
        }
        let mut guard = self.lock()?;
        if asks {
            let mut wait = drm::WaitBo {
                handle: self.handle(),
                ..Default::default()
            };
            // No job can get it as long as the lock is held.
            let user = self.0.user.load(Ordering::Acquire);
            drm::WAIT_BO.call(&self.0.device.fd, &mut wait)?;
            self.forget_user(user);
        }
        let map = match &*guard {
            Some(map) => map,
            None => guard.insert(Mapping::new(&self.0)?),
        };
        let direction = if write { DMA_BUF_WRITE } else { DMA_BUF_READ };
        host_transfer(
            host,
            |start| {
                if let Some(file) = &self.0.dma_buf {
                    dma_sync(
                        file,
                        if start {
                            direction
                        } else {
                            direction | DMA_BUF_END
                        },
                    )
                } else if start || write {
                    // A partial WB store can refill stale neighboring GPU bytes.
                    // Invalidate before both directions, flush only after writes.
                    self.sync_native(map, offset as u32, len as u32, start)
                } else {
                    Ok(())
                }
            },
            || {
                // SAFETY: verified nonempty access fits map, held until after copy.
                copy(unsafe { map.ptr.as_ptr().add(offset as usize) });
            },
        )
    }

    /// Bring what the caches of the CPU have of these bytes into the memory, and with
    /// `invalidate` have them forget it. `map` is one of its mappings.
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    fn sync_native(
        &self,
        map: &Mapping,
        offset: u32,
        len: u32,
        invalidate: bool,
    ) -> io::Result<()> {
        if !self.is_write_back() || self.0.device.info.coherent || len == 0 {
            return Ok(());
        }
        let end = u64::from(offset) + u64::from(len);
        if end > map.size as u64 {
            return Err(invalid("cache maintenance outside of a mapping"));
        }
        // SAFETY: the bytes belong to this mapping.
        unsafe {
            sync_lines(
                map.ptr.as_ptr().add(offset as usize),
                len as usize,
                invalidate,
            )
        };
        Ok(())
    }

    #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
    fn sync_native(&self, _: &Mapping, offset: u32, len: u32, invalidate: bool) -> io::Result<()> {
        if !self.is_write_back() || self.0.device.info.coherent {
            return Ok(());
        }
        let (offset, size) = cache_range(offset, len, self.0.device.info.page_size)?;
        let op = drm::SyncOp {
            handle: self.handle(),
            op: u32::from(invalidate),
            offset,
            size,
        };
        drm::SYNC_BO.call(
            &self.0.device.fd,
            &mut drm::SyncBo {
                ops: std::ptr::from_ref(&op) as u64,
                count: 1,
                pad: 0,
            },
        )
    }
}

// Only standalone host stores own a lease here. A private transfer made
// under an outer GPU writer must leave that writer pending.
fn host_transfer(
    mut host: Option<ImageWrite>,
    sync: impl Fn(bool) -> io::Result<()>,
    copy: impl FnOnce(),
) -> io::Result<()> {
    sync(true)?;
    if let Some(writer) = &mut host {
        writer.begin_host_copy();
    }
    memory_barrier();
    copy();
    memory_barrier();
    sync(false)?;
    if let Some(writer) = host {
        writer.complete();
    }
    Ok(())
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_os = "linux"))))]
fn cache_range(offset: u32, len: u32, page: u32) -> io::Result<(u32, u32)> {
    // Whole-page isolation also covers devices with different cache line
    // lengths. Access to the entire BO is serialized until the copy completes.
    let end = offset
        .checked_add(len)
        .and_then(|n| n.checked_next_multiple_of(page))
        .ok_or_else(|| invalid("cache maintenance range overflow"))?;
    let start = offset & !(page - 1);
    Ok((start, end - start))
}

/// Write the lines of the caches with these bytes to the memory, and with `forget` leave
/// nothing of them in the caches. Linux lets programs do this themselves, which takes a
/// fraction of the time of `SYNC_BO`.
///
/// # Safety
/// The bytes belong to a mapping.
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
unsafe fn sync_lines(start: *const u8, bytes: usize, forget: bool) {
    use std::arch::asm;
    let kind: usize;
    // SAFETY: programs can read this register, and it has no other effect.
    unsafe { asm!("mrs {}, ctr_el0", out(reg) kind, options(nomem, nostack, preserves_flags)) };
    // The shortest line of all data caches, as a power of two of words.
    let line = 4usize << (kind >> 16 & 15);
    let end = start.addr() + bytes;
    let mut at = start.addr() & !(line - 1);
    while at < end {
        // SAFETY: a line of the mapping. What it has stays the same.
        unsafe {
            match forget {
                true => asm!("dc civac, {}", in(reg) at, options(nostack, preserves_flags)),
                false => asm!("dc cvac, {}", in(reg) at, options(nostack, preserves_flags)),
            }
        }
        at += line;
    }
    // SAFETY: this waits until all of that has reached the memory.
    unsafe { asm!("dsb sy", options(nostack, preserves_flags)) };
}

fn dma_sync(file: &File, flags: u64) -> io::Result<()> {
    let mut req = drm::DmaBufSync { flags };
    loop {
        match drm::DMA_BUF_SYNC.call(file, &mut req) {
            Err(e)
                if e.kind() == io::ErrorKind::Interrupted
                    || e.kind() == io::ErrorKind::WouldBlock =>
            {
                continue;
            }
            result => return result,
        }
    }
}

/// Copy from the mapping of a BO, which bypasses the caches of the CPU. A load
/// from there is a trip to the memory of its own, and one of 32 bytes takes no
/// longer than one of 8. On a Cortex-A35 this is 1.5 times as fast as `memcpy`,
/// whose loads are mostly not aligned to their size.
///
/// # Safety
/// `src` is valid for as many bytes as `dst` has. The mapping it belongs to
/// starts and ends at a multiple of 32 bytes.
#[cfg(target_arch = "aarch64")]
unsafe fn read_uncached(src: *const u8, dst: &mut [u8]) {
    #[repr(align(32))]
    struct Block([u8; 32]);
    let load = |from: *const u8, to: *mut u8| {
        // SAFETY: the callers below pass 32 readable and 32 writable bytes.
        unsafe {
            std::arch::asm!(
                "ldp {a:q}, {b:q}, [{from}]",
                "stp {a:q}, {b:q}, [{to}]",
                from = in(reg) from,
                to = in(reg) to,
                a = out(vreg) _,
                b = out(vreg) _,
                options(nostack, preserves_flags),
            );
        }
    };
    let mut block = Block([0; 32]);
    let mut done = 0;
    while done < dst.len() {
        // SAFETY: at most `dst.len()` bytes past `src`. The block around that
        // byte belongs to the mapping as a whole.
        let from = unsafe { src.add(done) };
        let before = from.addr() % 32;
        let rest = &mut dst[done..];
        if before == 0 && rest.len() >= 32 {
            load(from, rest.as_mut_ptr());
            done += 32;
        } else {
            load(from.wrapping_sub(before), block.0.as_mut_ptr());
            let count = rest.len().min(32 - before);
            rest[..count].copy_from_slice(&block.0[before..before + count]);
            done += count;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn read_uncached(src: *const u8, dst: &mut [u8]) {
    // SAFETY: as promised by the caller, and `dst` is borrowed uniquely.
    unsafe { std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len()) }
}

pub(crate) fn memory_barrier() {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: dmb osh orders mapped CPU and DMA accesses across outer-shareable devices.
    unsafe {
        std::arch::asm!("dmb osh", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

/// Bump-allocated pool of client-ordered write-combined GPU slabs for zero-copy
/// streaming vertex/index uploads (`GeneralMesh::new_direct`). Every allocated
/// slice is 64-byte aligned and immutable once written; slabs recycle strictly
/// once `Buffer::is_unshared()` (no live overlays, meshes, or in-flight GPU jobs).
#[derive(Default)]
pub struct UploadRing {
    device_id: u64,
    active: Option<(Buffer, u64)>,
    /// The oldest first.
    retired: Vec<Buffer>,
    /// The indices for each kind of strip.
    orders: [Option<Buffer>; 3],
    /// The numbers from zero on.
    numbers: Option<Buffer>,
    /// How often the ring has gone on to another slab.
    turns: u64,
    /// The number of the last frames, and of the slabs that were free at the
    /// end of each of them.
    idle: (u32, usize),
    /// Bytes that this frame has written so far, and how many a frame with
    /// much to write had lately.
    frame: u64,
    pace: u64,
}

/// The slab that was filled first, while all others are in use as well.
pub struct OldestSlab<'a> {
    pub slab: &'a Buffer,
    /// A number for the present one.
    pub turn: u64,
    /// How many bytes whoever keeps something there should have taken out by
    /// now, to be done long before the present one is full.
    pub due: u64,
    /// The ring can have another one instead.
    pub grows: bool,
}

/// Vertices that belong to more than one primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strip {
    Triangles,
    Fan,
    Lines,
}

impl Strip {
    /// Vertices of each primitive.
    const fn corners(self) -> usize {
        match self {
            Self::Triangles | Self::Fan => 3,
            Self::Lines => 2,
        }
    }

    const fn bytes(self, vertices: usize) -> usize {
        2 * self.indices_of(vertices)
    }

    /// How many indices a list of these primitives has.
    pub const fn indices_of(self, vertices: usize) -> usize {
        self.corners() * (vertices + 1).saturating_sub(self.corners())
    }

    /// The vertices of all primitives in a list. The last one of each is the
    /// provoking vertex.
    pub fn indices(self, vertices: usize) -> impl Iterator<Item = u16> {
        let corners = self.corners();
        let primitives = 0..(vertices + 1).saturating_sub(corners) as u16;
        primitives.flat_map(move |i| {
            let odd = i % 2;
            let primitive = match self {
                Self::Triangles => [i + odd, i + 1 - odd, i + 2],
                Self::Fan => [0, i + 1, i + 2],
                Self::Lines => [i, i + 1, 0],
            };
            primitive.into_iter().take(corners)
        })
    }

    fn order(self, vertices: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.bytes(vertices));
        bytes.extend(self.indices(vertices).flat_map(u16::to_le_bytes));
        bytes
    }
}

/// The kernel needs 20 ms to make the largest slab, longer than a frame, and
/// most programs do well with small ones.
const MIN_UPLOAD_SLAB: u64 = 1 << 20;
const MAX_UPLOAD_SLAB: u64 = 8 << 20;
/// Each slab should last for so many frames. The vertices of a draw are in
/// several of them where the ring goes on to the next one.
const UPLOAD_SLAB_FRAMES: u64 = 8;
/// All slabs together.
const MAX_UPLOAD_BYTES: u64 = 40 << 20;
/// After that many frames slabs that none of them needed go back.
const UPLOAD_IDLE_FRAMES: u32 = 120;

/// A part of the ring that its owner fills step by step, while jobs read what is
/// there already.
#[derive(Debug)]
pub struct Reserved {
    slab: Buffer,
    start: u64,
    bytes: usize,
}

impl Reserved {
    pub fn slab(&self) -> &Buffer {
        &self.slab
    }
    /// Where it begins in the slab.
    pub fn start(&self) -> u64 {
        self.start
    }
    /// Write to places that no job reads yet. False if the memory is gone.
    pub fn fill(&self, write: impl FnOnce(&mut Filling)) -> bool {
        let bytes = self.bytes;
        let all = |to| {
            write(&mut Filling { to, bytes });
            memory_barrier();
        };
        self.slab.slab(self.start, bytes, all).is_ok()
    }
}

/// Writes to a part of the ring.
pub struct Filling {
    to: *mut u8,
    bytes: usize,
}

impl Filling {
    fn place(&mut self, at: usize, bytes: usize) -> *mut u8 {
        let end = at.checked_add(bytes);
        assert!(end.is_some_and(|end| end <= self.bytes), "no room for that");
        // SAFETY: the range is in the part, which is mapped as long as this is here.
        unsafe { self.to.add(at) }
    }
    pub fn put(&mut self, at: usize, src: &[u8]) {
        let to = self.place(at, src.len());
        // SAFETY: nobody else writes to the part.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), to, src.len()) };
    }
    /// `count` numbers with 16 bits. What the list does not have becomes zero.
    pub fn put_numbers(&mut self, at: usize, count: usize, list: impl Iterator<Item = u16>) {
        assert!(at.is_multiple_of(2));
        let to = self.place(at, 2 * count).cast::<u16>();
        let all = list.map(u16::to_le).chain(std::iter::repeat(0));
        for (i, number) in all.take(count).enumerate() {
            // SAFETY: as above, and the part begins at a multiple of 64 bytes.
            unsafe { to.add(i).write(number) };
        }
    }
}

impl UploadRing {
    pub fn alloc_write(&mut self, device: &Device, src: &[u8]) -> Option<(Buffer, u64)> {
        let (slab, start) = self.take(device, src.len())?;
        slab.write_arena_slice(start, src).ok()?;
        Some((slab, start))
    }

    /// Memory for data that come later.
    pub fn reserve(&mut self, device: &Device, bytes: usize) -> Option<Reserved> {
        let (slab, start) = self.take(device, bytes)?;
        Some(Reserved { slab, start, bytes })
    }

    /// Whether the next data may come into this slab.
    pub fn is_active(&self, slab: &Buffer) -> bool {
        let active = self.active.as_ref();
        active.is_some_and(|(bo, _)| bo.handle() == slab.handle())
    }

    /// The next `bytes` of the present slab, or the first ones of another.
    fn take(&mut self, device: &Device, bytes: usize) -> Option<(Buffer, u64)> {
        let need = (bytes as u64).next_multiple_of(64);
        if device.is_lost() || bytes == 0 || need > MAX_UPLOAD_SLAB {
            return None;
        }
        self.belong_to(device);
        self.frame += need;
        if let Some((bo, cursor)) = &mut self.active
            && cursor.checked_add(need).is_some_and(|end| end <= bo.size())
        {
            let start = *cursor;
            *cursor = start + need;
            return Some((bo.clone(), start));
        }
        if let Some((old, _)) = self.active.take() {
            self.retired.push(old);
        }
        let least = need.max(self.wanted());
        let fits = |bo: &Buffer| bo.is_unshared() && bo.size() >= least;
        let bo = if let Some(idx) = self.retired.iter().position(fits) {
            self.retired.remove(idx)
        } else {
            // Smaller ones are of no use any more.
            self.retired.retain(|bo| !bo.is_unshared());
            let bytes = self.next_slab(need)? as u32;
            let fresh = device.allocate(bytes, MemoryKind::Data).ok()?;
            if !fresh.set_client_ordered() {
                return None;
            }
            fresh
        };
        self.active = Some((bo.clone(), need));
        self.turns += 1;
        Some((bo, 0))
    }

    /// Writes on at `end`, the end of a slice of `slab`, if nothing else has
    /// come behind it.
    pub fn extend(&mut self, slab: &Buffer, end: u64, src: &[u8]) -> bool {
        let Some((bo, cursor)) = &mut self.active else {
            return false;
        };
        let stop = end + src.len() as u64;
        if bo.handle() != slab.handle()
            || end.next_multiple_of(64) != *cursor
            || stop > bo.size()
            || bo.write_slab(end, src).is_err()
        {
            return false;
        }
        *cursor = stop.next_multiple_of(64);
        self.frame += src.len() as u64;
        true
    }

    /// How large the slabs of this program should be.
    fn wanted(&self) -> u64 {
        let bytes = UPLOAD_SLAB_FRAMES * self.pace.max(self.frame);
        bytes
            .next_power_of_two()
            .clamp(MIN_UPLOAD_SLAB, MAX_UPLOAD_SLAB)
    }

    /// The size of another slab with room for `need` bytes, if the ring may
    /// have one.
    fn next_slab(&self, need: u64) -> Option<u64> {
        let slabs = self.active.iter().map(|(bo, _)| bo).chain(&self.retired);
        let all: u64 = slabs.map(Buffer::size).sum();
        let bytes = need.next_power_of_two().max(self.wanted());
        (all + bytes <= MAX_UPLOAD_BYTES).then_some(bytes)
    }

    /// The oldest slab, if the ring has no free one to go on with after the
    /// present one.
    pub fn oldest(&self) -> Option<OldestSlab<'_>> {
        let grows = self.next_slab(0).is_some();
        let least = if grows { self.wanted() } else { 0 };
        let mut large = self.retired.iter().filter(|bo| bo.size() >= least);
        if large.clone().any(Buffer::is_unshared) {
            return None;
        }
        let slab = large.next()?;
        let all = 2 * slab.size();
        let active = self.active.as_ref();
        Some(OldestSlab {
            slab,
            turn: self.turns,
            due: active.map_or(all, |(bo, cursor)| all * cursor / bo.size()),
            grows,
        })
    }

    fn belong_to(&mut self, device: &Device) {
        let id = device.id();
        if self.device_id != id {
            self.active = None;
            self.retired.clear();
            self.orders = [const { None }; 3];
            self.numbers = None;
            self.device_id = id;
        }
    }

    /// The 16-bit indices of the primitives in every strip of this kind with
    /// up to `vertices` vertices.
    pub fn order(&mut self, device: &Device, strip: Strip, vertices: usize) -> Option<Buffer> {
        const LEAST: usize = 1024;
        if device.is_lost() || !(strip.corners()..=1 << 16).contains(&vertices) {
            return None;
        }
        self.belong_to(device);
        let order = &mut self.orders[strip as usize];
        if let Some(bo) = order
            && bo.size() >= strip.bytes(vertices) as u64
        {
            return Some(bo.clone());
        }
        let bytes = strip.order(vertices.next_power_of_two().max(LEAST));
        *order = Buffer::with_bytes(device, &bytes);
        order.clone()
    }

    /// The numbers from zero to at least `count`, without it, as floats. They
    /// are the attribute of shaders that read the number of the vertex.
    pub fn numbers(&mut self, device: &Device, count: usize) -> Option<Buffer> {
        const LEAST: usize = 1024;
        if device.is_lost() || !(1..=1 << 20).contains(&count) {
            return None;
        }
        self.belong_to(device);
        if let Some(bo) = &self.numbers
            && bo.size() >= 4 * count as u64
        {
            return Some(bo.clone());
        }
        let all = 0..count.next_power_of_two().max(LEAST) as u32;
        let bytes: Vec<u8> = all.flat_map(|n| (n as f32).to_le_bytes()).collect();
        self.numbers = Buffer::with_bytes(device, &bytes);
        self.numbers.clone()
    }

    /// Proactively rotate a nearly-full slab at frame swap boundaries so the
    /// next frame's VBOs and EBOs land in a single GPU BO for `new_direct`.
    pub fn end_frame(&mut self) {
        let before = self.pace.saturating_sub(self.pace / 64 + 1);
        self.pace = std::mem::take(&mut self.frame).max(before);
        let should_rotate = self
            .active
            .as_ref()
            .is_some_and(|(bo, cursor)| *cursor > bo.size() / 8 * 5);
        if should_rotate && let Some((old, _)) = self.active.take() {
            self.retired.push(old);
        }
        let free = self.retired.iter().filter(|b| b.is_unshared()).count();
        let (frames, spare) = match self.idle {
            (0, _) => (1, free),
            (frames, spare) => (frames + 1, spare.min(free)),
        };
        self.idle = (frames, spare);
        if frames >= UPLOAD_IDLE_FRAMES {
            self.idle.0 = 0;
            // A program that goes on to write needs one of them.
            let kept = usize::from(self.pace != 0);
            let wanted = self.wanted();
            for _ in kept..spare {
                let slabs = self.retired.iter().enumerate();
                let free = slabs.filter(|(_, bo)| bo.is_unshared());
                // Those that are too small go first, and then the largest.
                let use_of = |bo: &Buffer| (bo.size() >= wanted, u64::MAX - bo.size());
                if let Some((i, _)) = free.min_by_key(|(_, bo)| use_of(bo)) {
                    self.retired.remove(i);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn address_query_rejects_exec_heap_and_private_texture_allocations() {
        let d = crate::submit::faults::fixture();
        for flags in [0, NOEXEC | HEAP, NOEXEC, NOEXEC | WB] {
            let mut bo = Buffer::retirement_fixture(&d);
            Arc::get_mut(&mut bo.0).unwrap().flags = flags;
            d.0.buffers
                .lock()
                .unwrap()
                .insert(bo.handle(), Arc::downgrade(&bo.0));
            assert_eq!(
                d.buffer_address(&bo).is_ok(),
                flags == NOEXEC || flags == (NOEXEC | WB)
            );
        }
        let mut private = Buffer::retirement_fixture(&d);
        let charge = TextureCharge::reserve(&Arc::default(), 4096, 64, 4096).unwrap();
        private.charge_texture(&charge, None).unwrap();
        d.0.buffers
            .lock()
            .unwrap()
            .insert(private.handle(), Arc::downgrade(&private.0));
        assert!(d.buffer_address(&private).is_err());
    }
    #[test]
    fn strips_have_the_order_of_their_primitives() {
        let order = |strip: Strip, vertices| -> Vec<u16> {
            let bytes = strip.order(vertices);
            assert_eq!(bytes.len(), strip.bytes(vertices));
            let words = bytes.as_chunks::<2>().0.iter();
            words.map(|w| u16::from_le_bytes(*w)).collect()
        };
        assert_eq!(order(Strip::Triangles, 5), [0, 1, 2, 2, 1, 3, 2, 3, 4]);
        assert_eq!(order(Strip::Fan, 5), [0, 1, 2, 0, 2, 3, 0, 3, 4]);
        assert_eq!(order(Strip::Lines, 5), [0, 1, 1, 2, 2, 3, 3, 4]);
        assert_eq!(order(Strip::Lines, 2), [0, 1]);
        let last = |strip: Strip| order(strip, 1 << 16).split_off(strip.bytes((1 << 16) - 1) / 2);
        assert_eq!(last(Strip::Triangles), [65_534, 65_533, 65_535]);
        assert_eq!(last(Strip::Fan), [0, 65_534, 65_535]);
        assert_eq!(last(Strip::Lines), [65_534, 65_535]);
    }
    #[test]
    fn upload_slabs_go_back_when_no_frame_needs_them() {
        let d = crate::submit::faults::fixture();
        let slab = |i, mib: u32| Buffer::batch_fixture(&d, i, MemoryKind::Data, mib << 20);
        let mut ring = UploadRing {
            retired: vec![slab(1, 1), slab(2, 4), slab(3, 2)],
            ..UploadRing::default()
        };
        // One of them has a reader at the end of a single frame.
        for frame in 1..UPLOAD_IDLE_FRAMES {
            let reader = (frame == 50).then(|| ring.retired[2].clone());
            ring.end_frame();
            drop(reader);
            assert_eq!(ring.retired.len(), 3);
        }
        ring.end_frame();
        let left =
            |ring: &UploadRing| -> Vec<u32> { ring.retired.iter().map(Buffer::handle).collect() };
        assert_eq!(left(&ring), [1]);
        // One stays while the program writes: the smallest that is enough.
        ring.retired.extend([slab(4, 8), slab(5, 4)]);
        for (pace, stays) in [(400 << 10, vec![5]), (0, vec![])] {
            for _ in 0..UPLOAD_IDLE_FRAMES {
                ring.pace = pace;
                ring.end_frame();
            }
            assert_eq!(left(&ring), stays);
        }
    }
    #[test]
    fn upload_slabs_have_room_for_some_frames_until_somebody_has_to_leave_one() {
        let d = crate::submit::faults::fixture();
        let slab = |i, mib: u32| Buffer::batch_fixture(&d, i, MemoryKind::Data, mib << 20);
        let mut ring = UploadRing::default();
        assert_eq!(ring.next_slab(64), Some(1 << 20));
        assert_eq!(ring.next_slab(3 << 20), Some(4 << 20));
        ring.frame = 200 << 10;
        assert_eq!(ring.next_slab(64), Some(2 << 20));
        // A frame with much to write is not forgotten at once.
        for (frame, bytes) in [(500 << 10, 4), (10 << 10, 4), (3 << 20, 8)] {
            ring.frame = frame;
            ring.end_frame();
            assert_eq!(ring.next_slab(64), Some(bytes << 20));
        }
        ring.retired = vec![slab(1, 1), slab(2, 8), slab(3, 8), slab(4, 8)];
        assert!(ring.oldest().is_none(), "any that is free will do");
        let mut readers = ring.retired.clone();
        let oldest = ring.oldest().unwrap();
        assert_eq!((oldest.slab.handle(), oldest.grows), (2, true));
        // The present one has a quarter of its 8 MiB in use.
        ring.active = Some((slab(5, 8), 2 << 20));
        assert_eq!(ring.next_slab(0), None);
        let oldest = ring.oldest().unwrap();
        assert_eq!((oldest.slab.handle(), oldest.grows), (1, false));
        assert_eq!(oldest.due, 512 << 10);
        // The small one is free, but too small as long as there can be more.
        readers.remove(0);
        assert!(ring.oldest().is_none());
        ring.active = None;
        assert_eq!(ring.oldest().unwrap().slab.handle(), 2);
        // For a light program the small one is enough.
        ring.pace = 0;
        assert!(ring.oldest().is_none());
    }
    #[test]
    fn heap_and_code_are_distinct() {
        assert_eq!(
            MemoryKind::TilerHeap.layout(1, 4096).unwrap(),
            (HEAP_PAGE, HEAP | NOEXEC)
        );
        assert_eq!(MemoryKind::Data.layout(1, 4096).unwrap(), (4096, NOEXEC));
        assert_eq!(
            MemoryKind::Cached.layout(8193, 4096).unwrap(),
            (12288, NOEXEC | WB)
        );
        assert_eq!(MemoryKind::Code.layout(5000, 4096).unwrap(), (8192, 0));
        assert!(MemoryKind::Data.layout(0, 4096).is_err());
        assert!(MemoryKind::Code.layout(8 * 1024 * 1024 + 1, 4096).is_err());
        assert!(MemoryKind::TilerHeap.layout(u32::MAX, 4096).is_err());
    }
    #[test]
    fn va_constraints_cover_last_byte() {
        assert!(validate_va(32 << 20, 4096, NOEXEC, 4096).is_ok());
        assert!(validate_va(0xffff_f000, 4096, NOEXEC, 4096).is_ok());
        assert!(validate_va(0xffff_f000, 8192, NOEXEC, 4096).is_err());
        assert!(validate_va(0x02ff_f000, 8192, 0, 4096).is_err());
        assert!(validate_va(0x0280_0000, 8 << 20, 0, 4096).is_ok());
        assert!(validate_va(0x0210_0000, HEAP_PAGE, NOEXEC | HEAP, 4096).is_err());
        assert!(validate_va(u64::MAX, 4096, NOEXEC, 4096).is_err());
    }
    #[test]
    fn cache_ranges_cover_both_ends() {
        assert_eq!(cache_range(4095, 2, 4096).unwrap(), (0, 8192));
        assert_eq!(cache_range(4096, 4096, 4096).unwrap(), (4096, 4096));
        assert!(cache_range(u32::MAX, 1, 4096).is_err());
    }
    #[test]
    fn uncached_reads_take_exactly_the_bytes_they_are_asked_for() {
        #[repr(align(64))]
        struct Memory([u8; 256]);
        let memory = Memory(std::array::from_fn(|i| i as u8));
        for start in 0..70 {
            for len in 0..140 {
                let mut out = [0xa5; 142];
                // SAFETY: the array is larger than any range of these.
                unsafe { read_uncached(memory.0[start..].as_ptr(), &mut out[1..1 + len]) };
                assert_eq!(out[1..1 + len], memory.0[start..start + len]);
                assert!(out[0] == 0xa5 && out[1 + len..].iter().all(|&b| b == 0xa5));
            }
        }
    }

    #[test]
    fn seal_and_client_ordered_flags_behave_as_expected() {
        let d = crate::submit::faults::fixture();
        let bo = Buffer::retirement_fixture(&d);
        assert!(!bo.is_sealed());
        assert!(!bo.is_client_ordered());
        assert!(bo.set_client_ordered());
        assert!(bo.is_client_ordered());
        bo.seal();
        assert!(bo.is_sealed());
        assert!(bo.write_arena_slice(0, &[1, 2, 3, 4]).is_err());
    }
}
