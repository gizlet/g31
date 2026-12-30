//! Panfrost job manager interface for Linux AArch64. Each opened render node
//! owns a distinct handle space and GPU virtual address space.
mod address;
mod blit;
mod compute;
mod countdown;
mod feedback;
mod gather;
mod image;
pub mod kms;
mod memory;
mod mip;
mod probe;
mod records;
mod report;
mod submit;
mod tiled;
mod timing;
pub mod trace;
mod triangle;
mod uapi;
mod visibility;
pub use address::MAX_ADDRESS_BUFFERS;
pub use blit::{BatchCopy, BufferTransfer};
pub use countdown::Countdown;
pub use feedback::{MAX_FEEDBACK_VERTICES, Vertex};
pub use g31_bifrost::Dispatch1D;
pub use g31_bifrost::Samples;
pub use g31_bifrost::address::Operation as AddressOperation;
pub use g31_bifrost::afbc_tiled_layout;
pub use g31_bifrost::atomic::{Operation as AtomicOperation, Program as AtomicProgram};
pub use g31_bifrost::ballot::Operation as BallotOperation;
pub use g31_bifrost::blend::{Advanced, Arithmetic, Channel, Equation, Factor, LogicOp};
pub use g31_bifrost::blit::WordConversion;
pub use g31_bifrost::dot::Shape as DotShape;
pub use g31_bifrost::image::{Grid as ImageStoreGrid, Kernel as ImageStoreKernel};
pub use g31_bifrost::mip::MipFormat;
pub use g31_bifrost::raster::{
    BlendMode, Compare, DepthBias, DepthTest, MAX_LINE_WIDTH, MAX_POINT_SIZE, Primitive,
    RasterState, StencilOp, StencilTest, TargetFormat,
};
pub use g31_bifrost::scatter;
pub use g31_bifrost::texel::{Class as TexelClass, Format as TexelFormat};
pub use g31_bifrost::texture::{
    BlockFormat, Filter, Format as TextureFormat, MAX_LOD_BIAS, Sampler, SamplerParams, Wrap,
};
pub use g31_bifrost::triangle::Triangle;
pub use g31_bifrost::word::Program as ImageWord;
pub use gather::VertexGather;
pub use image::VectorKernel;
pub use image::{ImageStoreSource, indirect::IndirectImageResult};
pub use memory::{
    Buffer, ImageRead, ImageWrite, MemoryKind, StorageLayout, TextureCharge, UploadRing,
};
pub use mip::MipStep;
pub use records::robust::RobustProgram;
pub use report::{out_of_memory, report};
pub use submit::{
    Fence, RetireWaitGuard, Stage, Status, StreamPermit, SubmittedHook, set_submitted_hook,
};
pub use timing::{ClockReport, SYSTEM_TIMESTAMP_BITS, Timestamp, TimestampGuard};
pub use triangle::batch::{
    BatchDraw, BatchPool, Corners, DirectBuf, DrawState, DrawTarget, DrawTargets, GeneralMesh,
    HostBatch, IndexType, IndexedMesh, IndirectBatch, ListDraw, ListSubmitOpts, MAX_ATTRIBUTES,
    MAX_DIRECT_BUFFERS, MAX_MESH_PASS_TRIANGLES, MAX_PACKED_DRAWS, MAX_PACKED_PASS_TRIANGLES,
    MAX_PACKED_TRIANGLES, MeshFrame, OpaqueBudget, PackedClearOp, PassOp, PassWaits,
    PreparedFastSubmit, PreparedLists, RawAttrFmt, RawAttrSpec, RawBuf, RawMesh, SharedBuf,
    TriangleArrays, clear_quad_program, color_preload_program, decode_raw_attr_bits,
    depth_only_restore_program, depth_restore_program, f16_to_f32, is_packable_draw,
    is_packable_draw_state, is_packable_program,
};
pub use triangle::geometry::GeometryOutput;
pub use triangle::input::{
    MAX_BATCH_DRAWS, indexed_pairs, indexed_positions, vertex_pairs, vertex_positions,
};
pub use triangle::mrt::{MrtColor, MrtOp};
pub use triangle::occlusion::Occlusion;
pub use triangle::pass::{
    ColorAttachment, ColorLoad, RectClear, RenderOp, ResolveRegion, StreamCursor,
};
pub use triangle::polygon::Expanded;
pub use triangle::raster::{
    BlockSupport, DepthFormat, DepthStencil, LinearMip, RasterDraw, SampledImage,
    afbc_texture_bytes, texture_bytes, utiled_texture_bytes, validate_mips,
};
pub use triangle::vertices::{PreparedIndirectGroup, VertexBatch, validate_gles_indirect};
pub use triangle::{MarkedTriangle, TriangleCode, TriangleTiming};

use std::{
    fs::File,
    io,
    os::fd::BorrowedFd,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};
use uapi as drm;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coherency {
    Unknown,
    None,
    AceLite,
    Ace,
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub drm_version: [u32; 3],
    pub gpu_id: u32,
    pub gpu_revision: u32,
    pub shader_present: u64,
    pub js_present: u64,
    pub js_features: [u64; 16],
    pub texture_features: [u64; 4],
    pub page_size: u32,
    pub tiler_features: u64,
    pub thread_tls_alloc: u64,
    pub max_threads: u64,
    pub afbc_features: u64,
    pub coherent: bool,
    pub coherency: Coherency,
    pub syncobj: bool,
    pub timeline: bool,
    pub timestamp_frequency: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct Device(Arc<Render>, View);

/// Per-caller policies travel with the view, including through queued
/// continuations. The underlying render file remains shared.
#[derive(Clone, Debug, Default)]
struct View {
    encoder: Option<BatchEncoder>,
    pool: Option<BatchPool>,
    forward_pixels: bool,
    leased_samples: bool,
    clip_budget: bool,
    corner_budget: bool,
    trace: Option<Arc<trace::Scope>>,
}

pub use g31_execution::BatchEncoder;

#[derive(Debug)]
struct MeshSlab {
    buffer: Buffer,
    used: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ViewKey {
    pub(crate) gpu_va: u64,
    pub(crate) bo_size: u64,
    pub(crate) offset: u32,
    pub(crate) size: [u32; 2],
    pub(crate) stride: u32,
    pub(crate) format: g31_bifrost::texture::Format,
    pub(crate) srgb: bool,
    pub(crate) layout: StorageLayout,
    pub(crate) sampler: g31_bifrost::texture::Sampler,
    pub(crate) depth_pair: bool,
}

#[derive(Debug)]
struct Render {
    fd: File,
    id: u64,
    info: DeviceInfo,
    workgroup: Option<records::workgroup::Limits>,
    timestamp: Option<g31_abi::TimestampInfo>,
    buffers: memory::Registry,
    // Uncharged Rust destinations share this bounded image-store sink
    // counter across every Device clone of the same render file.
    image_scratch: Arc<std::sync::atomic::AtomicUsize>,
    progress: std::sync::Mutex<Option<Arc<submit::Progress>>>,
    syncobj_pool: std::sync::Mutex<Vec<u32>>,
    /// Small already-mapped `MemoryKind::Data` BOs recycled across short-lived
    /// texture uploads and sampler view rebinds (`<= 64 KiB`, release non-strict).
    tex_bo_pool: std::sync::Mutex<Vec<memory::PooledBo>>,
    /// Up to 3 active fragment-chain tips used to gate JS1 submissions onto an
    /// earlier JS0 completion so Panfrost `mmu->as_count` stays `<= 3` (avoiding
    /// `panfrost_mmu_as_get` `WARN_ON` while keeping JS0 and JS1 overlapped).
    slot_gate: submit::SlotGate,
    /// Serializes a brand-new unfaulted `PANFROST_BO_HEAP`'s one-time initial
    /// 2 MiB MMU page fault against concurrent submits, BO maps, and worker
    /// unmaps (avoids Panfrost 7.x `panfrost_mmu_map_fault_addr` vs
    /// `AS_COMMAND_FLUSH_PT` races that wedge `JS1` with `Soft-stop failed`).
    heap_fault_gate: std::sync::RwLock<()>,
    mesh_arena: std::sync::Mutex<Vec<MeshSlab>>,
    mip_code: std::sync::Mutex<Option<(Buffer, [u32; g31_bifrost::mip::KERNEL_COUNT], usize)>>,
    copy4_code: std::sync::Mutex<Option<Buffer>>,
    linear_scratch: std::sync::Mutex<Option<Buffer>>,
    linear_pool: std::sync::OnceLock<BatchPool>,
    view_cache: std::sync::Mutex<Vec<(ViewKey, Buffer)>>,
    /// Number of threads currently blocked inside `Fence::wait()` on this
    /// render file; disables `g31-retire` batching so callers wake immediately.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    waiters: std::sync::atomic::AtomicUsize,
    lost: std::sync::atomic::AtomicBool,
}

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

fn unsupported(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, msg)
}

fn next_id() -> io::Result<u64> {
    static ID: AtomicU64 = AtomicU64::new(1);
    ID.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .map_err(|_| io::Error::other("DRM identity space exhausted"))
}

impl Device {
    /// Require a Panfrost render node. Never issue GPU-specific ioctls to a
    /// display node, even when the display also advertises DRM sync objects.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let fd = open_render(path.as_ref())?;
        Self::from_file(fd)
    }

    /// Duplicate the caller’s render fd. Use Device::clone when sharing a file.
    pub fn from_fd(fd: BorrowedFd<'_>) -> io::Result<Self> {
        Self::from_file(File::from(fd.try_clone_to_owned()?))
    }

    fn from_file(fd: File) -> io::Result<Self> {
        validate_render(&fd)?;
        static FILES: g31_abi::open_file::Files<Render> = g31_abi::open_file::Files::new();
        FILES
            .get_or_open(
                fd,
                |d| &d.fd,
                |fd| {
                    let info = DeviceInfo::query(&fd)?;
                    // Missing optional thread properties disable only WLS.
                    let workgroup = records::workgroup::Limits::query(&info, |key| param(&fd, key));
                    let timestamp = timing::clock(&info, || param(&fd, 41));
                    Ok(Render {
                        info,
                        workgroup,
                        timestamp,
                        fd,
                        id: next_id()?,
                        buffers: Default::default(),
                        image_scratch: Default::default(),
                        progress: Default::default(),
                        syncobj_pool: Default::default(),
                        tex_bo_pool: Default::default(),
                        slot_gate: Default::default(),
                        heap_fault_gate: std::sync::RwLock::new(()),
                        mesh_arena: Default::default(),
                        mip_code: Default::default(),
                        copy4_code: Default::default(),
                        linear_scratch: Default::default(),
                        linear_pool: std::sync::OnceLock::new(),
                        view_cache: Default::default(),
                        waiters: std::sync::atomic::AtomicUsize::new(0),
                        lost: Default::default(),
                    })
                },
            )
            .map(|render| Self(render, View::default()))
    }

    /// Select an encoder only for the caller's GL pass. Other clients of
    /// the same DRM file, in particular Vulkan queues, keep their own mode.
    pub fn with_batch_encoder(&self, encoder: &BatchEncoder) -> Self {
        let mut view = self.clone();
        view.1.encoder = Some(encoder.clone());
        view
    }

    /// Dedicated pooled view for internal helper passes (AFBC readback/upload)
    /// so they get 100% pool hits without evicting the application's BatchPool.
    pub(crate) fn linear_device(&self) -> Self {
        let pool = self
            .0
            .linear_pool
            .get_or_init(|| BatchPool::new().with_fast_cache());
        self.with_batch_pool(pool)
    }

    pub fn id(&self) -> u64 {
        self.0.id
    }
    /// Borrow the validated DRM file for device identity checks. Its lifetime
    /// is bound to this device and no ownership is transferred.
    pub fn render_fd(&self) -> BorrowedFd<'_> {
        std::os::fd::AsFd::as_fd(&self.0.fd)
    }
    pub fn info(&self) -> &DeviceInfo {
        &self.0.info
    }

    pub fn timestamp(&self) -> io::Result<u64> {
        if self.info().timestamp_frequency.is_none() {
            return Err(unsupported("no Panfrost GPU timestamp clock"));
        }
        param(&self.0.fd, 41)
    }

    /// Sub-allocate an immutable read-only vertex/index buffer from a shared
    /// 4 MiB write-combined slab BO so multi-mesh frames pin 1–2 slab handles
    /// instead of dozens of per-mesh GEM BOs in every DRM submit ioctl.
    pub(crate) fn allocate_mesh_slice(&self, bytes: &[u8]) -> io::Result<(Buffer, u64)> {
        const SLAB_BYTES: u32 = 4 << 20;
        const MAX_SLAB_ITEM: usize = 2 << 20;
        if bytes.is_empty() {
            return Err(invalid("empty mesh allocation"));
        }
        if bytes.len() > MAX_SLAB_ITEM {
            let size = u32::try_from(bytes.len())
                .map_err(|_| invalid("general mesh exceeds GPU allocation limit"))?;
            let bo = self.allocate(size, MemoryKind::Data)?;
            bo.write(0, bytes)?;
            return Ok((bo, 0));
        }
        let aligned = (bytes.len() as u32).next_multiple_of(64);
        let (bo, offset) = {
            let mut slabs = self.0.mesh_arena.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slab) = slabs
                .iter_mut()
                .rev()
                .find(|s| SLAB_BYTES.saturating_sub(s.used) >= aligned)
            {
                let off = u64::from(slab.used);
                slab.used += aligned;
                (slab.buffer.clone(), off)
            } else {
                drop(slabs);
                let bo = self.allocate(SLAB_BYTES, MemoryKind::Data)?;
                let mut slabs = self.0.mesh_arena.lock().unwrap_or_else(|e| e.into_inner());
                slabs.push(MeshSlab {
                    buffer: bo.clone(),
                    used: aligned,
                });
                (bo, 0u64)
            }
        };
        bo.write_arena_slice(offset, bytes)?;
        Ok((bo, offset))
    }
}

#[cfg(target_os = "linux")]
fn open_render(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    if !cfg!(all(target_pointer_width = "64", target_endian = "little")) {
        return Err(unsupported("requires little endian Linux LP64"));
    }
    File::options()
        .read(true)
        .write(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_NONBLOCK | libc::O_NOCTTY)
        .open(path)
}

#[cfg(target_os = "linux")]
fn validate_render(fd: &File) -> io::Result<()> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let stat = fd.metadata()?;
    if !stat.file_type().is_char_device()
        || libc::major(stat.rdev()) != 226
        || !(128..=191).contains(&libc::minor(stat.rdev()))
    {
        return Err(invalid("expected a DRM render node"));
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn open_render(_: &Path) -> io::Result<File> {
    Err(unsupported("the Panfrost kernel interface requires Linux"))
}

fn param(fd: &File, param: u32) -> io::Result<u64> {
    let mut arg = drm::Param {
        param,
        ..Default::default()
    };
    drm::GET_PARAM.call(fd, &mut arg)?;
    Ok(arg.value)
}

fn cap(fd: &File, id: u64) -> io::Result<bool> {
    let mut arg = drm::Capability { id, value: 0 };
    drm::GET_CAP.call(fd, &mut arg)?;
    Ok(arg.value != 0)
}

fn require_g31(id: u64, js: u64, shaders: u64) -> io::Result<()> {
    // panfrost_model_cmp masks legacy product version bits for Bifrost.
    if id > 0xffff || id & 0xf00f != 0x7003 {
        return Err(unsupported("expected Mali-G31"));
    }
    if js & 3 != 3 || shaders == 0 {
        return Err(invalid("missing G31 job slots or shader cores"));
    }
    Ok(())
}

impl DeviceInfo {
    pub fn shader_count(&self) -> u32 {
        self.shader_present.count_ones()
    }
    /// Number of per-core slots, including holes in a sparse SHADER_PRESENT mask.
    pub fn shader_span(&self) -> u32 {
        u64::BITS - self.shader_present.leading_zeros()
    }
    /// True when the silicon implements AFBC compression/decompression.
    /// Bifrost `GPU_AFBC_FEATURES` (`DRM_PANFROST_PARAM_AFBC_FEATURES`) is `0`
    /// when AFBC is present (e.g. RK3326) and non-zero (e.g. `0x10001` on
    /// Allwinner H616/H700) when AFBC blocks are fused off.
    pub fn has_afbc(&self) -> bool {
        self.afbc_features == 0
    }

    fn query(fd: &File) -> io::Result<Self> {
        let mut name = [0u8; 64];
        let mut v = drm::Version {
            name_len: name.len() as u64,
            name: name.as_mut_ptr() as u64,
            ..Default::default()
        };
        drm::VERSION.call(fd, &mut v)?;
        if name.get(..v.name_len as usize) != Some(b"panfrost".as_slice())
            || v.major != 1
            || v.minor < 1
            || v.patchlevel < 0
        {
            return Err(unsupported("expected Panfrost DRM 1.1 or newer 1.x"));
        }
        let syncobj = cap(fd, 0x13)?;
        if !syncobj {
            return Err(unsupported("DRM binary sync objects unavailable"));
        }
        let gpu_id = param(fd, 0)?;
        let js_present = param(fd, 7)?;
        let shader_present = param(fd, 2)?;
        require_g31(gpu_id, js_present, shader_present)?;
        let mut js_features = [0; 16];
        for (index, features) in js_features.iter_mut().enumerate() {
            if js_present & (1 << index) != 0 {
                *features = param(fd, 22 + index as u32)?;
            }
        }
        // SAFETY: sysconf returns the immutable page size, without writing through pointers.
        let page_size = u32::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
            .ok()
            .filter(|n| n.is_power_of_two())
            .ok_or_else(|| unsupported("invalid page size"))?;
        let coherency = if v.minor < 6 {
            Coherency::Unknown
        } else {
            match param(fd, 44)? {
                0 => Coherency::AceLite,
                1 => Coherency::Ace,
                31 => Coherency::None,
                _ => return Err(unsupported("unknown GPU coherency mode")),
            }
        };
        Ok(Self {
            gpu_id: gpu_id as u32,
            drm_version: [1, v.minor as u32, v.patchlevel as u32],
            gpu_revision: param(fd, 1)?
                .try_into()
                .map_err(|_| invalid("invalid GPU revision"))?,
            shader_present,
            js_present,
            js_features,
            texture_features: [
                param(fd, 18)?,
                param(fd, 19)?,
                param(fd, 20)?,
                param(fd, 21)?,
            ],
            page_size,
            tiler_features: param(fd, 10)?,
            thread_tls_alloc: param(fd, 39)?,
            max_threads: param(fd, 14)?,
            afbc_features: param(fd, 40).unwrap_or(0),
            coherent: matches!(coherency, Coherency::AceLite | Coherency::Ace),
            coherency,
            syncobj,
            timeline: cap(fd, 0x14)?,
            timestamp_frequency: if v.minor >= 3 {
                param(fd, 42).ok().filter(|hz| *hz > 0)
            } else {
                None
            },
        })
    }
}

#[cfg(not(target_os = "linux"))]
fn validate_render(_: &File) -> io::Result<()> {
    Err(unsupported("the Panfrost kernel interface requires Linux"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn product_is_g31_and_both_slots_work() {
        for id in [0x7003, 0x7093, 0x7213] {
            require_g31(id, 7, 1).unwrap();
        }
        for id in [0x7002, 0x6003, 0x17003, 0x9003] {
            assert!(require_g31(id, 7, 1).is_err());
        }
        assert!(require_g31(0x7003, 1, 1).is_err());
        assert!(require_g31(0x7003, 3, 0).is_err());
    }

    #[test]
    fn non_render_file_is_rejected() {
        assert!(Device::open("/dev/null").is_err());
    }

    #[test]
    fn afbc_capability_requires_zero_afbc_features() {
        let mut info = submit::faults::fixture().info().clone();
        info.afbc_features = 0;
        assert!(info.has_afbc());
        for disabled in [0x1, 0x1_0000, 0x1_0001] {
            info.afbc_features = disabled;
            assert!(!info.has_afbc());
        }
    }
}
