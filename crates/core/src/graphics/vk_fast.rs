//! General Vulkan graphics fast path backed by `g31-compiler`'s SPIR-V -> GLSL
//! ES 3.00 optimizing frontend and `g31-linux`'s pooled/chained render passes.
use crate::preload::two_tris_cover_unit_square;
use g31_abi::{Handle, allocate, release, vk as abi};
use g31_compiler::graphics::{
    PUSH_SET, Program, SamplerKind, SpirvProgram, SpirvSampler, SpirvTextureSize, SpirvUniformCopy,
    VERTEX_INDEX, compile_sampled_fragment, compile_uv_vertex, link, link_spirv_general,
};
use g31_linux::ClearColor;
use g31_linux::{
    Arithmetic, BatchPool, BlendMode, Buffer, Channel, ColorAttachment, ColorLoad, ColorState,
    Compare, DepthBias, DepthFormat, DepthStencil, DepthTest, Device, DrawPlace, DrawTargets,
    Equation, Factor, Fence, Filter, GeneralMesh, ImageWrite, IndexType, Layers, ListDraw,
    ListSubmitOpts, MemoryKind, MrtColor, Occlusion, PassClear, Primitive, RasterState, RectClear,
    SampledImage, Sampler, SamplerParams, Status, StencilOp, StencilTest, StorageLayout, Texels,
    TextureCharge, TextureFormat, TriangleArrays, Wrap, afbc_tiled_layout, color_preload_program,
    report, utiled_texture_bytes,
};
use std::{
    collections::{HashMap, VecDeque},
    ffi::{CStr, c_char},
    hash::{BuildHasherDefault, Hasher},
    io,
    ptr::null_mut,
    sync::{Arc, Mutex, OnceLock, atomic::AtomicUsize},
    time::{Duration, Instant},
};

/// An error that names its place in this file.
macro_rules! refused {
    () => {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            concat!("not valid, ", file!(), ":", line!()),
        )
    };
}
macro_rules! unsupported {
    () => {
        io::Error::new(
            io::ErrorKind::Unsupported,
            concat!("not supported, ", file!(), ":", line!()),
        )
    };
}

#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let (chunks, rem) = bytes.as_chunks::<8>();
        for c in chunks {
            h = (h.rotate_left(5) ^ u64::from_ne_bytes(*c)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        for &b in rem {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

use crate::{compress::Smaller, preload};

/// Passes and copies that the GPU has not finished yet.
const MAX_INFLIGHT: usize = 32;
const WAIT_TIMEOUT: Duration = Duration::from_secs(5);
const TEX_BUDGET_BYTES: usize = 96 << 20;
const TEX_CACHE_CAP: usize = 512;
const MULTI_TEX_CACHE_CAP: usize = 128;
const RT_VIEW_CACHE_CAP: usize = 512;
const DIRECT_MESH_CACHE_CAP: usize = 16;
const MESH_CACHE_CAP: usize = 256;
const MAX_MESH_SNAPSHOT_BYTES: usize = 2 << 20;
/// Vertices whose number a direct mesh can read from the table of the session.
const NUMBERED_VERTICES: usize = 1 << 16;

const VK_FMT_R4G4B4A4_UNORM_PACK16: u32 = 2;
const VK_FMT_B4G4R4A4_UNORM_PACK16: u32 = 3;
const VK_FMT_R5G6B5_UNORM_PACK16: u32 = 4;
const VK_FMT_A1R5G5B5_UNORM_PACK16: u32 = 8;
const VK_FMT_R8_UNORM: u32 = 9;
const VK_FMT_R8_SNORM: u32 = 10;
const VK_FMT_R8_USCALED: u32 = 11;
const VK_FMT_R8_SSCALED: u32 = 12;
const VK_FMT_R8_UINT: u32 = 13;
const VK_FMT_R8_SINT: u32 = 14;
const VK_FMT_R8G8_UNORM: u32 = 16;
const VK_FMT_R8G8_SNORM: u32 = 17;
const VK_FMT_R8G8_USCALED: u32 = 18;
const VK_FMT_R8G8_SSCALED: u32 = 19;
const VK_FMT_R8G8_UINT: u32 = 20;
const VK_FMT_R8G8_SINT: u32 = 21;
const VK_FMT_R8G8B8_UNORM: u32 = 23;
const VK_FMT_R8G8B8_SNORM: u32 = 24;
const VK_FMT_R8G8B8_USCALED: u32 = 25;
const VK_FMT_R8G8B8_SSCALED: u32 = 26;
const VK_FMT_R8G8B8_UINT: u32 = 27;
const VK_FMT_R8G8B8_SINT: u32 = 28;
const VK_FMT_R8G8B8A8_UNORM: u32 = 37;
const VK_FMT_R8G8B8A8_SNORM: u32 = 38;
const VK_FMT_R8G8B8A8_USCALED: u32 = 39;
const VK_FMT_R8G8B8A8_SSCALED: u32 = 40;
const VK_FMT_R8G8B8A8_UINT: u32 = 41;
const VK_FMT_R8G8B8A8_SINT: u32 = 42;
const VK_FMT_R8G8B8A8_SRGB: u32 = 43;
const VK_FMT_B8G8R8A8_UNORM: u32 = 44;
const VK_FMT_B8G8R8A8_SRGB: u32 = 50;
const VK_FMT_A8B8G8R8_UNORM_PACK32: u32 = 51;
const VK_FMT_A8B8G8R8_SNORM_PACK32: u32 = 52;
const VK_FMT_A8B8G8R8_UINT_PACK32: u32 = 55;
const VK_FMT_A8B8G8R8_SINT_PACK32: u32 = 56;
const VK_FMT_A8B8G8R8_SRGB_PACK32: u32 = 57;
const VK_FMT_A2B10G10R10_UNORM_PACK32: u32 = 64;
const VK_FMT_A2B10G10R10_SNORM_PACK32: u32 = 65;
const VK_FMT_A2B10G10R10_USCALED_PACK32: u32 = 66;
const VK_FMT_A2B10G10R10_SSCALED_PACK32: u32 = 67;
const VK_FMT_A2B10G10R10_UINT_PACK32: u32 = 68;
const VK_FMT_A2B10G10R10_SINT_PACK32: u32 = 69;
const INLINE_CLEAR_TOPOLOGY: u32 = 0x7FFF_0001;
const VK_FMT_R16_UNORM: u32 = 70;
const VK_FMT_R16_SNORM: u32 = 71;
const VK_FMT_R16_USCALED: u32 = 72;
const VK_FMT_R16_SSCALED: u32 = 73;
const VK_FMT_R16_UINT: u32 = 74;
const VK_FMT_R16_SINT: u32 = 75;
const VK_FMT_R16_SFLOAT: u32 = 76;
const VK_FMT_R16G16_UNORM: u32 = 77;
const VK_FMT_R16G16_SNORM: u32 = 78;
const VK_FMT_R16G16_USCALED: u32 = 79;
const VK_FMT_R16G16_SSCALED: u32 = 80;
const VK_FMT_R16G16_UINT: u32 = 81;
const VK_FMT_R16G16_SINT: u32 = 82;
const VK_FMT_R16G16_SFLOAT: u32 = 83;
const VK_FMT_R16G16B16_UNORM: u32 = 84;
const VK_FMT_R16G16B16_SNORM: u32 = 85;
const VK_FMT_R16G16B16_USCALED: u32 = 86;
const VK_FMT_R16G16B16_SSCALED: u32 = 87;
const VK_FMT_R16G16B16_UINT: u32 = 88;
const VK_FMT_R16G16B16_SINT: u32 = 89;
const VK_FMT_R16G16B16_SFLOAT: u32 = 90;
const VK_FMT_R16G16B16A16_UNORM: u32 = 91;
const VK_FMT_R16G16B16A16_SNORM: u32 = 92;
const VK_FMT_R16G16B16A16_USCALED: u32 = 93;
const VK_FMT_R16G16B16A16_SSCALED: u32 = 94;
const VK_FMT_R16G16B16A16_UINT: u32 = 95;
const VK_FMT_R16G16B16A16_SINT: u32 = 96;
const VK_FMT_R16G16B16A16_SFLOAT: u32 = 97;
const VK_FMT_R32_UINT: u32 = 98;
const VK_FMT_R32_SINT: u32 = 99;
const VK_FMT_R32_SFLOAT: u32 = 100;
const VK_FMT_R32G32_UINT: u32 = 101;
const VK_FMT_R32G32_SINT: u32 = 102;
const VK_FMT_R32G32_SFLOAT: u32 = 103;
const VK_FMT_R32G32B32_UINT: u32 = 104;
const VK_FMT_R32G32B32_SINT: u32 = 105;
const VK_FMT_R32G32B32_SFLOAT: u32 = 106;
const VK_FMT_R32G32B32A32_UINT: u32 = 107;
const VK_FMT_R32G32B32A32_SINT: u32 = 108;
const VK_FMT_R32G32B32A32_SFLOAT: u32 = 109;
const VK_FMT_B10G11R11_UFLOAT_PACK32: u32 = 122;
const VK_FMT_E5B9G9R9_UFLOAT_PACK32: u32 = 123;
const VK_FMT_D16_UNORM: u32 = 124;
const VK_FMT_X8_D24_UNORM_PACK32: u32 = 125;
const VK_FMT_D32_SFLOAT: u32 = 126;
const VK_FMT_D24_UNORM_S8_UINT: u32 = 129;

/// A uniform buffer of a program.
struct UboUse {
    /// Its set and its binding.
    place: (u32, u32),
    /// Up to where the program reads it. Nothing of the push constants, which
    /// are in the list as well.
    bytes: usize,
}

struct VkProgram {
    inner: SpirvProgram,
    ubos: Vec<UboUse>,
    /// The words that come from push constants.
    push: Vec<SpirvUniformCopy>,
    /// `input_mask` bitmask of active vertex input locations.
    input_mask: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SamplerKey {
    min: u8,
    mag: u8,
    mip: u8,
    wu: u8,
    wv: u8,
    ww: u8,
    compare: Option<u8>,
    border: u8,
    min_lod: u32,
    max_lod: u32,
    bias: u32,
    /// The bits behind the first byte of `SamplerDesc::mipmap_mode`.
    more: u32,
    swizzle: [u8; 4],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TexImageKey {
    uid: u64,
    generation: u64,
    base_offset: u64,
    width: u32,
    height: u32,
    mip_count: u32,
    base_layer: u32,
    layer_count: u32,
    format: u32,
    view_type: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TexKey {
    image: TexImageKey,
    sampler: SamplerKey,
}

struct CachedTex {
    view: SampledImage,
    _charge: Option<Arc<TextureCharge>>,
    last_used: u64,
}

struct CachedMultiTex {
    keys: Vec<TexKey>,
    view: SampledImage,
}

struct CachedMultiView {
    gens: [u64; 8],
    len: u8,
    view: SampledImage,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct RtViewKey {
    bo_gen: u64,
    offset: u32,
    width: u32,
    height: u32,
    stride: u32,
    mip_count: u32,
    view_type: u32,
    layer_count: u32,
    layer_stride: u32,
    format: u32,
    layout: StorageLayout,
    sampler: SamplerKey,
}

struct CachedRtView {
    view: SampledImage,
    last_used: u64,
}

/// Strips and fans with more vertices get indices of their own.
const ASSEMBLED_VERTICES: usize = 4096;
/// What the vertices of a draw become.
fn primitive_of(topology: u32) -> Primitive {
    match topology {
        0 => Primitive::Points,
        1 | 2 => Primitive::Lines,
        _ => Primitive::Triangles,
    }
}

/// The vertices of primitive `i` of a strip or a fan, without the last one for
/// lines. The first one is that which gives a flat input its value.
fn assembled(topology: u32, i: u16) -> [u16; 3] {
    match topology {
        2 => [i, i + 1, 0],
        5 => [i + 1, i + 2, 0],
        _ => [i, i + 1 + i % 2, i + 2 - i % 2],
    }
}

/// The items of a list that has room for more of them.
#[derive(Clone)]
struct Few<T, const N: usize> {
    items: [T; N],
    count: usize,
}

impl<T: Copy + Default, const N: usize> Few<T, N> {
    fn new() -> Self {
        Self {
            items: [T::default(); N],
            count: 0,
        }
    }

    /// The first items, as many as there is room for.
    fn of(items: impl Iterator<Item = T>) -> Self {
        let mut few = Self::new();
        for (to, item) in few.items.iter_mut().zip(items) {
            *to = item;
            few.count += 1;
        }
        few
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.items[..self.count]
    }
}

impl<T: PartialEq, const N: usize> PartialEq for Few<T, N> {
    fn eq(&self, other: &Self) -> bool {
        self[..] == other[..]
    }
}

/// What a mesh has taken from a vertex buffer.
#[derive(Clone, Copy, Default, PartialEq)]
struct Stream {
    generation: u64,
    offset: u64,
    end: u64,
    stride: u32,
    binding: u32,
    /// Instances that read the same element, or zero if each vertex has its own.
    divisor: u32,
}

impl Stream {
    fn of(vb: &abi::BoundVb) -> Self {
        let buffer = vb.bo.cast::<Buffer>();
        let buffer = match buffer.is_aligned() {
            // SAFETY: the caller keeps the buffers that are there during submission.
            true => unsafe { buffer.as_ref() },
            false => None,
        };
        Self {
            generation: buffer.map_or(0, Buffer::generation),
            offset: vb.offset,
            end: vb.end,
            stride: vb.stride,
            binding: vb.binding,
            divisor: if vb.rate == 0 { 0 } else { vb.divisor.max(1) },
        }
    }
}

type Attributes = Few<abi::VertexAttr, { abi::MAX_VERTEX_INPUTS }>;

#[derive(Clone, PartialEq)]
struct DirectMeshCacheKey {
    prog_id: u64,
    topology: u32,
    streams: Few<Stream, { g31_linux::MAX_DIRECT_BUFFERS }>,
    attrs: Attributes,
    ib_gen: u64,
    ib_offset: u64,
    ib_end: u64,
    index_width: u32,
    count: u32,
    first: u32,
    vertex_offset: i32,
    instances: u32,
    first_instance: u32,
}

/// Values by the hash of their key, the most recently used first. They are
/// large, so only pointers move.
struct Recent<T> {
    list: Vec<(u64, Box<T>)>,
    cap: usize,
}

impl<T> Recent<T> {
    const fn new(cap: usize) -> Self {
        Self {
            list: Vec::new(),
            cap,
        }
    }

    fn find(&self, hash: u64, is: impl Fn(&T) -> bool) -> Option<usize> {
        self.list.iter().position(|(h, v)| *h == hash && is(v))
    }

    fn get(&self, at: usize) -> &T {
        &self.list[at].1
    }

    /// Move a value to the front.
    fn touch(&mut self, at: usize) -> &mut T {
        self.list[..=at].rotate_right(1);
        &mut self.list[0].1
    }

    fn insert(&mut self, hash: u64, value: T) {
        self.list.truncate(self.cap - 1);
        self.list.insert(0, (hash, Box::new(value)));
    }

    fn remove(&mut self, at: usize) {
        self.list.remove(at);
    }

    fn clear(&mut self) {
        self.list.clear();
    }
}

/// Uniform data that the last draws have read.
struct UniformBlock {
    buffer: u64,
    offset: u64,
    bytes: Vec<u8>,
}

/// The blocks of uniforms that the CPU has read last. Draws often share one, and the CPU reads
/// the memory of the GPU slowly.
#[derive(Default)]
struct UniformBlocks(VecDeque<UniformBlock>);

impl UniformBlocks {
    /// `load` reads the bytes at `offset` if they are not here.
    fn read(
        &mut self,
        bo: &Buffer,
        offset: u64,
        dst: &mut [u8],
        load: impl FnOnce(&mut [u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        const BLOCKS: usize = 8;
        const MOST: usize = 1024;
        let buffer = bo.generation();
        let is = |b: &&UniformBlock| b.offset == offset && b.buffer == buffer;
        let mut known = self.0.iter().filter(is);
        if let Some(block) = known.find(|b| b.bytes.len() >= dst.len()) {
            dst.copy_from_slice(&block.bytes[..dst.len()]);
            return Ok(());
        }
        load(dst)?;
        if dst.len() <= MOST {
            let mut bytes = match self.0.len() {
                BLOCKS => self.0.pop_front().unwrap().bytes,
                _ => Vec::with_capacity(MOST),
            };
            bytes.clear();
            bytes.extend_from_slice(dst);
            self.0.push_back(UniformBlock {
                buffer,
                offset,
                bytes,
            });
        }
        Ok(())
    }
}

struct CachedDirectMesh {
    key: DirectMeshCacheKey,
    mesh: Arc<GeneralMesh>,
    ib_snap: [u8; 64],
    ib_snap_len: u8,
}

fn direct_mesh_cache_hash(k: &DirectMeshCacheKey) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, k.prog_id);
    let first = k.streams.first().copied().unwrap_or_default();
    mix(&mut h, first.generation);
    mix(&mut h, first.offset);
    mix(&mut h, k.ib_gen);
    mix(&mut h, k.ib_offset);
    mix(&mut h, (u64::from(k.count) << 32) | u64::from(k.first));
    mix(
        &mut h,
        (u64::from(k.instances) << 32) | u64::from(k.first_instance),
    );
    mix(&mut h, k.vertex_offset as u64);
    h
}

#[derive(Clone, PartialEq)]
struct MeshKey {
    // The allocator can reuse a destroyed VkProgram's address while its
    // vertex interpretation and coverage proof remain cached.
    prog_id: u64,
    streams: Few<Stream, { abi::MAX_VERTEX_INPUTS }>,
    attrs: Attributes,
    ib_gen: u64,
    ib_offset: u64,
    ib_end: u64,
    index_width: u32,
    topology: u32,
    primitive_restart: u32,
    count: u32,
    instances: u32,
    first: u32,
    vertex_offset: i32,
    first_instance: u32,
}

struct MeshSnapshot {
    /// `(slot_kind: 0=vb, 1=ib, slot_idx, byte_offset, expected_bytes)`
    spans: Vec<(u8, u8, u64, Vec<u8>)>,
    /// When the bytes were last compared: the submission, and how often
    /// buffers may have changed until then.
    epoch: (u64, u64),
}

struct CachedMesh {
    key: MeshKey,
    mesh: Arc<GeneralMesh>,
    /// Derived from the same validated vertex snapshot as the cached mesh.
    coverage: Option<keep::Coverage>,
    snapshot: MeshSnapshot,
}

fn mesh_key_hash(k: &MeshKey) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, k.prog_id);
    let first = k.streams.first().copied().unwrap_or_default();
    mix(&mut h, first.generation);
    mix(&mut h, first.offset);
    mix(&mut h, k.ib_gen);
    mix(&mut h, k.ib_offset);
    mix(&mut h, (u64::from(k.count) << 32) | u64::from(k.instances));
    mix(
        &mut h,
        (u64::from(k.first) << 32) | u64::from(k.first_instance),
    );
    h
}

#[allow(clippy::large_enum_variant)]
enum InlineBuf {
    Stack([u8; 512], usize),
    Heap(Vec<u8>),
}

impl InlineBuf {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Stack(a, n) => &a[..*n],
            Self::Heap(v) => v.as_slice(),
        }
    }
    fn read_from(bo: &Buffer, off: u64, len: usize, st: &mut SessionState) -> io::Result<Self> {
        Self::read_with(&mut |bo, at, dst| st.read_bo(bo, at, dst), bo, off, len)
    }
    fn read_with(read: &mut Reader<'_>, bo: &Buffer, off: u64, len: usize) -> io::Result<Self> {
        if len <= 512 {
            let mut a = [0u8; 512];
            if len > 0 {
                read(bo, off, &mut a[..len])?;
            }
            Ok(Self::Stack(a, len))
        } else {
            let mut v = vec![0u8; len];
            read(bo, off, &mut v)?;
            Ok(Self::Heap(v))
        }
    }
}

/// Reads bytes of a buffer that the GPU no longer writes.
type Reader<'a> = dyn FnMut(&Buffer, u64, &mut [u8]) -> io::Result<()> + 'a;

struct PendingMip {
    src: Buffer,
    src_offset: u64,
    src_stride: u32,
    dst: Buffer,
    dst_offset: u64,
    dst_stride: u32,
    dst_size: [u32; 2],
    format: g31_linux::MipFormat,
    dep_prev: bool,
}

struct PendingCopy {
    src: Buffer,
    src_offset: u64,
    dst: Buffer,
    dst_offset: u64,
    bytes: u64,
}

struct SessionState {
    inflight: VecDeque<Fence>,
    active_writes: Vec<ImageWrite>,
    active_write_dirty: Vec<bool>,
    last_fence: FastMap<u64, Fence>,
    /// BOs with an in-flight GPU `transfer_buffer` write lease (not held in `active_writes`).
    pending_transfers: Vec<(u64, Fence)>,
    /// Buffers that dispatches in flight use, by their reservations.
    kernels: Vec<(u64, Fence)>,
    /// Zeros for the blocks of compute shaders that have no buffer.
    nothing: Option<Buffer>,
    /// Deferred 2x2 linear mip blits coalesced into a single JS1 compute submission.
    pending_mips: Vec<PendingMip>,
    /// Deferred 4-byte-aligned linear uploads coalesced into a single JS1 transfer submission.
    pending_copies: Vec<PendingCopy>,
    /// The uploads since the last mark that have been submitted.
    staged: Vec<PendingCopy>,
    /// Small copies since the last mark that nobody has made yet, and those before it.
    asked: Vec<Arc<Asked>>,
    marked: Vec<Arc<Asked>>,
    /// Tracks exact uniform `(clear_depth_bits, clear_stencil)` for depth BOs
    /// when no draw has modified depth/stencil since the clear.
    depth_uniform: HashMap<u64, (u32, u8)>,
    /// Reusable temporary linear planes (size-keyed, cap 8) for overlapping same-BO blits/copies.
    blit_tmp: Vec<([u32; 2], Buffer, u32)>,
    cache_tick: u64,
    tex_cache: FastMap<TexKey, CachedTex>,
    tex_base_cache: FastMap<TexImageKey, SampledImage>,
    multi_tex_cache: Vec<CachedMultiTex>,
    multi_view_cache: Vec<CachedMultiView>,
    settling: textures::Settling,
    /// Compressed copies that may come, and `None` where there will be none.
    smaller: FastMap<TexImageKey, Option<Arc<Smaller>>>,
    rt_view_cache: FastMap<RtViewKey, CachedRtView>,
    direct_mesh_cache: Recent<CachedDirectMesh>,
    mesh_cache: Recent<CachedMesh>,
    mesh_seen: VecDeque<u64>,
    /// How often commands other than draws may have written to buffers.
    buffer_changes: u64,
    /// Valid until the next of these changes.
    uniform_blocks: UniformBlocks,
    /// The floats 0, 1, 2, ... for shaders that read the number of the vertex.
    numbers: Option<Buffer>,
    /// Indices that turn a line strip, a triangle strip and a fan into separate
    /// primitives.
    assembled: [Option<Buffer>; 3],
    scratch: Vec<u8>,
    /// The clear colors of the next pass, if the caller has set them.
    clear_words: Option<[ClearColor; abi::MAX_COLOR_ATTACHMENTS]>,
}

struct VkSession {
    device: Device,
    pool: BatchPool,
    pooled: Device,
    pooled_fpk: Device,
    budget: Arc<AtomicUsize>,
    state: Mutex<SessionState>,
}

impl Drop for VkSession {
    fn drop(&mut self) {
        if let Ok(mut st) = self.state.lock() {
            let _ = st.flush_pending_work(self);
            let _ = st.drain_all();
        }
    }
}

impl SessionState {
    fn numbers(&mut self, device: &Device) -> io::Result<Buffer> {
        if let Some(bo) = &self.numbers {
            return Ok(bo.clone());
        }
        let bytes: Vec<u8> = (0..NUMBERED_VERTICES)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect();
        let bo = device.allocate(bytes.len() as u32, MemoryKind::Data)?;
        bo.write(0, &bytes)?;
        Ok(self.numbers.insert(bo).clone())
    }

    fn assembled(&mut self, device: &Device, topology: u32) -> io::Result<Buffer> {
        let place = match topology {
            2 => 0,
            4 => 1,
            _ => 2,
        };
        let place = &mut self.assembled[place];
        if let Some(bo) = place {
            return Ok(bo.clone());
        }
        let corners = primitive_of(topology).vertices();
        let bytes: Vec<u8> = (0..(ASSEMBLED_VERTICES + 1 - corners) as u16)
            .flat_map(|i| assembled(topology, i).into_iter().take(corners))
            .flat_map(u16::to_le_bytes)
            .collect();
        let bo = device.allocate(bytes.len() as u32, MemoryKind::Data)?;
        bo.write(0, &bytes)?;
        Ok(place.insert(bo).clone())
    }

    fn blit_tmp_target(&mut self, device: &Device, size: [u32; 2]) -> io::Result<(Buffer, u32)> {
        if let Some((_, bo, stride)) = self
            .blit_tmp
            .iter()
            .find(|(extent, bo, _)| *extent == size && !bo.image_failed())
        {
            return Ok((bo.clone(), *stride));
        }
        if self.blit_tmp.len() >= 8 {
            self.blit_tmp.remove(0);
        }
        let (bo, stride) = device.allocate_color(size)?;
        self.blit_tmp.push((size, bo.clone(), stride));
        Ok((bo, stride))
    }

    fn next_tick(&mut self) -> u64 {
        self.cache_tick = self.cache_tick.wrapping_add(1);
        self.cache_tick
    }

    fn insert_rt_view(&mut self, key: RtViewKey, view: SampledImage) {
        if self.rt_view_cache.len() >= RT_VIEW_CACHE_CAP
            && let Some(oldest) = self
                .rt_view_cache
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(&k, _)| k)
        {
            self.rt_view_cache.remove(&oldest);
        }
        let tick = self.next_tick();
        self.rt_view_cache.insert(
            key,
            CachedRtView {
                view,
                last_used: tick,
            },
        );
    }

    fn insert_tex(&mut self, key: TexKey, view: SampledImage, charge: Option<Arc<TextureCharge>>) {
        if self.tex_cache.len() >= TEX_CACHE_CAP
            && let Some(oldest) = self
                .tex_cache
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(&k, _)| k)
        {
            self.tex_cache.remove(&oldest);
            if !self.tex_cache.keys().any(|k| k.image == oldest.image) {
                self.tex_base_cache.remove(&oldest.image);
            }
        }
        let tick = self.next_tick();
        self.tex_base_cache
            .entry(key.image)
            .or_insert_with(|| view.clone());
        self.tex_cache.insert(
            key,
            CachedTex {
                view,
                _charge: charge,
                last_used: tick,
            },
        );
    }

    fn release_writes(&mut self, ok: bool) {
        for (w, dirty) in self
            .active_writes
            .drain(..)
            .zip(self.active_write_dirty.drain(..))
        {
            if ok || !dirty {
                w.complete();
            }
        }
    }

    fn clear_fences(&mut self) {
        self.last_fence.clear();
        self.kernels.clear();
    }

    fn has_fence(&self, res: u64) -> bool {
        self.last_fence.contains_key(&res)
    }

    fn push_unique_fence(out: &mut Vec<Fence>, f: &Fence) {
        let fid = f.id();
        if !out.iter().any(|w| w.id() == fid) {
            out.push(f.clone());
        }
    }

    fn collect_waits(&self, reads: &[u64], writes: &[u64], out: &mut Vec<Fence>) {
        for &r in reads.iter().chain(writes.iter()) {
            if let Some(f) = self.last_fence.get(&r) {
                Self::push_unique_fence(out, f);
            }
        }
    }

    fn poll_completed(&mut self) -> io::Result<()> {
        while let Some(front) = self.inflight.front() {
            match front.status() {
                Status::Active => break,
                Status::Success => {
                    self.inflight.pop_front();
                }
                other => {
                    self.inflight.pop_front();
                    self.release_writes(false);
                    self.clear_fences();
                    return Err(io::Error::other(format!("vk fence failed: {other:?}")));
                }
            }
        }
        // Keep `active_writes` across the passes of a submission, see `retire()`,
        // so ring-buffered render targets are not repeatedly released and
        // re-locked by `SampleReads::acquire_except`.
        self.pending_transfers
            .retain(|(_, f)| f.status() == Status::Active);
        if self.inflight.is_empty() {
            self.clear_fences();
            self.pending_transfers.clear();
        }
        Ok(())
    }

    fn wait_pending_transfer(&mut self, res: u64) -> io::Result<()> {
        let mut i = 0;
        while i < self.pending_transfers.len() {
            if self.pending_transfers[i].0 == res {
                let (_, f) = self.pending_transfers.swap_remove(i);
                if f.status() == Status::Active
                    && let Err(e) = f.wait(WAIT_TIMEOUT)
                {
                    let _ = self.drain_all();
                    return Err(e);
                }
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    /// Whether no job in flight and none that waits writes to the memory of a buffer.
    fn is_quiet(&self, bo: &Buffer) -> bool {
        let res = bo.mapping().reservation;
        !self.last_fence.contains_key(&res)
            && self.kernels.iter().all(|(used, _)| *used != res)
            && self.pending_transfers.iter().all(|(used, _)| *used != res)
            && (self.pending_copies.iter()).all(|copy| copy.dst.mapping().reservation != res)
            && (self.pending_mips.iter()).all(|mip| mip.dst.mapping().reservation != res)
    }

    fn read_bo(&mut self, bo: &Buffer, off: u64, dst: &mut [u8]) -> io::Result<()> {
        self.settle_kernels(bo)?;
        match bo.read_owned(off, dst, &self.active_writes) {
            Err(e) if e.raw_os_error() == Some(16) || e.kind() == io::ErrorKind::WouldBlock => {
                self.settle(bo)?;
                bo.read_owned(off, dst, &self.active_writes)
            }
            result => result,
        }
    }

    fn read_uniforms(&mut self, bo: &Buffer, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let mut blocks = std::mem::take(&mut self.uniform_blocks);
        let read = blocks.read(bo, offset, dst, |dst| self.read_bo(bo, offset, dst));
        self.uniform_blocks = blocks;
        read
    }

    fn read_scratch(&mut self, bo: &Buffer, off: u64, len: usize) -> io::Result<&[u8]> {
        let mut scratch = std::mem::take(&mut self.scratch);
        if scratch.len() < len {
            scratch.resize(len, 0);
        }
        let read = self.read_bo(bo, off, &mut scratch[..len]);
        self.scratch = scratch;
        read.map(|()| &self.scratch[..len])
    }

    fn flush_pending_copies(&mut self, pooled: &Device) -> io::Result<()> {
        if self.pending_copies.is_empty() {
            return Ok(());
        }
        let batch = std::mem::take(&mut self.pending_copies);
        if self.inflight.len() >= MAX_INFLIGHT {
            self.poll_completed()?;
        }
        let old_writes = self.active_writes.len();
        let mut wait_fences: Vec<Fence> = Vec::with_capacity(batch.len() * 2);
        let mut read_res: Vec<u64> = Vec::with_capacity(batch.len());
        let mut write_res: Vec<u64> = Vec::with_capacity(batch.len());
        for c in &batch {
            let src_res = c.src.mapping().reservation;
            let dst_res = c.dst.mapping().reservation;
            self.wait_pending_transfer(src_res)?;
            self.wait_pending_transfer(dst_res)?;
            if let Err(e) = self.ensure_write(&c.dst, true) {
                self.rollback_new_writes(old_writes);
                return Err(e);
            }
            if !read_res.contains(&src_res) {
                read_res.push(src_res);
            }
            if !write_res.contains(&dst_res) {
                write_res.push(dst_res);
            }
        }
        self.collect_waits(&read_res, &write_res, &mut wait_fences);
        let copies: Vec<g31_linux::BatchCopy<'_>> = batch
            .iter()
            .map(|c| g31_linux::BatchCopy {
                src: &c.src,
                src_offset: c.src_offset,
                dst: &c.dst,
                dst_offset: c.dst_offset,
                bytes: c.bytes,
            })
            .collect();
        let wait_refs: Vec<&Fence> = wait_fences.iter().collect();
        let fence = match pooled.transfer_buffers_batch(&copies, &wait_refs, &self.active_writes) {
            Ok(f) => f,
            Err(e) => {
                self.rollback_new_writes(old_writes);
                return Err(e);
            }
        };
        self.record_rw_fence(fence, &read_res, &write_res);
        self.staged.extend(batch);
        Ok(())
    }

    fn flush_pending_mips(&mut self, pooled: &Device) -> io::Result<()> {
        if self.pending_mips.is_empty() {
            return Ok(());
        }
        let batch = std::mem::take(&mut self.pending_mips);
        self.throttle()?;
        let old_writes = self.active_writes.len();
        let mut wait_fences: Vec<Fence> = Vec::with_capacity(batch.len() * 2);
        let mut read_res: Vec<u64> = Vec::with_capacity(batch.len());
        let mut write_res: Vec<u64> = Vec::with_capacity(batch.len());
        for m in &batch {
            let src_res = m.src.mapping().reservation;
            let dst_res = m.dst.mapping().reservation;
            self.wait_pending_transfer(src_res)?;
            self.wait_pending_transfer(dst_res)?;
            if let Err(e) = self.ensure_write(&m.dst, true) {
                self.rollback_new_writes(old_writes);
                return Err(e);
            }
            self.try_hold_rt(&m.src);
            if !read_res.contains(&src_res) {
                read_res.push(src_res);
            }
            if !write_res.contains(&dst_res) {
                write_res.push(dst_res);
            }
        }
        self.collect_waits(&read_res, &write_res, &mut wait_fences);
        // If `batch` consists of 2+ independent mip chains on mutually disjoint
        // BOs (e.g. 4 FBO textures × 3 levels), interleave them breadth-first
        // by level so all level-k jobs overlap without barriers, reducing
        // pipeline-draining JS1 barriers from `chains * (levels - 1)` down to
        // `levels - 1`.
        let mut chains: Vec<(usize, usize)> = Vec::new();
        for (idx, m) in batch.iter().enumerate() {
            if !m.dep_prev || chains.is_empty() {
                chains.push((idx, idx + 1));
            } else if let Some(last) = chains.last_mut() {
                last.1 = idx + 1;
            }
        }
        let can_bfs = chains.len() >= 2
            && chains.iter().any(|&(s, e)| e - s >= 2)
            && chains.iter().enumerate().all(|(ci, &(s0, e0))| {
                chains[ci + 1..].iter().all(|&(s1, e1)| {
                    batch[s0..e0].iter().all(|a| {
                        batch[s1..e1].iter().all(|b| {
                            a.dst.handle() != b.dst.handle()
                                && a.dst.handle() != b.src.handle()
                                && a.src.handle() != b.dst.handle()
                        })
                    })
                })
            });
        let steps: Vec<g31_linux::MipStep<'_>> = if can_bfs {
            let max_depth = chains.iter().map(|&(s, e)| e - s).max().unwrap_or(0);
            let mut ordered = Vec::with_capacity(batch.len());
            for depth in 0..max_depth {
                let mut first_in_level = true;
                for &(s, e) in &chains {
                    if s + depth < e {
                        let m = &batch[s + depth];
                        ordered.push(g31_linux::MipStep {
                            src: &m.src,
                            src_offset: m.src_offset,
                            src_stride: m.src_stride,
                            dst: &m.dst,
                            dst_offset: m.dst_offset,
                            dst_stride: m.dst_stride,
                            dst_size: m.dst_size,
                            format: m.format,
                            dep_prev: depth > 0 && first_in_level,
                        });
                        first_in_level = false;
                    }
                }
            }
            ordered
        } else {
            batch
                .iter()
                .map(|m| g31_linux::MipStep {
                    src: &m.src,
                    src_offset: m.src_offset,
                    src_stride: m.src_stride,
                    dst: &m.dst,
                    dst_offset: m.dst_offset,
                    dst_stride: m.dst_stride,
                    dst_size: m.dst_size,
                    format: m.format,
                    dep_prev: m.dep_prev,
                })
                .collect()
        };
        let wait_refs: Vec<&Fence> = wait_fences.iter().collect();
        let fence = match pooled.downsample_mips(&steps, &wait_refs, &self.active_writes) {
            Ok(f) => f,
            Err(e) => {
                self.rollback_new_writes(old_writes);
                return Err(e);
            }
        };
        self.record_rw_fence(fence, &read_res, &write_res);
        Ok(())
    }

    fn flush_pending_copies_if_touched(
        &mut self,
        pooled: &Device,
        handles: &[u32],
    ) -> io::Result<()> {
        if self.pending_copies.is_empty() {
            return Ok(());
        }
        let touched = self
            .pending_copies
            .iter()
            .any(|c| handles.contains(&c.src.handle()) || handles.contains(&c.dst.handle()));
        if touched {
            self.flush_pending_copies(pooled)?;
        }
        Ok(())
    }

    fn flush_pending_mips_if_touched(
        &mut self,
        pooled: &Device,
        handles: &[u32],
    ) -> io::Result<()> {
        if self.pending_mips.is_empty() {
            return Ok(());
        }
        let touched = self
            .pending_mips
            .iter()
            .any(|m| handles.contains(&m.src.handle()) || handles.contains(&m.dst.handle()));
        if touched {
            self.flush_pending_mips(pooled)?;
        }
        Ok(())
    }

    /// Everything that was left for later goes to the GPU, before another command.
    fn flush_pending_work(&mut self, session: &VkSession) -> io::Result<()> {
        self.flush_but_asked(session)?;
        self.settle_asked(session)
    }

    /// The same without the small copies.
    fn flush_but_asked(&mut self, session: &VkSession) -> io::Result<()> {
        self.flush_pending_copies(&session.pooled)?;
        self.flush_pending_mips(&session.pooled)
    }

    fn drain_all(&mut self) -> io::Result<()> {
        // Wait newest-to-oldest so a chained GPU batch wakes the CPU once at
        // completion instead of once per intermediate pass.
        let mut first_err: Option<io::Error> = None;
        while let Some(f) = self.inflight.pop_back() {
            if let Err(e) = f.wait(WAIT_TIMEOUT)
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        self.clear_fences();
        self.pending_transfers.clear();
        match first_err {
            None => {
                self.release_writes(true);
                Ok(())
            }
            Some(e) => {
                self.release_writes(false);
                Err(e)
            }
        }
    }

    /// Wait for a place among the passes in flight.
    fn throttle(&mut self) -> io::Result<()> {
        if self.inflight.len() < MAX_INFLIGHT {
            return Ok(());
        }
        self.poll_completed()?;
        while self.inflight.len() >= MAX_INFLIGHT {
            if let Some(f) = self.inflight.pop_front()
                && let Err(e) = f.wait(WAIT_TIMEOUT)
            {
                let _ = self.drain_all();
                return Err(e);
            }
        }
        self.poll_completed()
    }

    fn try_hold_rt(&mut self, bo: &Buffer) {
        if self.active_writes.iter().any(|w| w.owns(bo)) {
            return;
        }
        if let Ok(w) = bo.begin_image_write(None) {
            self.active_writes.push(w);
            self.active_write_dirty.push(false);
        }
    }

    fn ensure_write(&mut self, bo: &Buffer, dirty: bool) -> io::Result<bool> {
        if let Some(pos) = self.active_writes.iter().position(|w| w.owns(bo)) {
            if dirty {
                self.active_write_dirty[pos] = true;
            }
            return Ok(false);
        }
        match bo.begin_image_write(None) {
            Ok(w) => {
                self.active_writes.push(w);
                self.active_write_dirty.push(dirty);
                return Ok(true);
            }
            Err(e) if e.kind() != io::ErrorKind::WouldBlock => return Err(e),
            Err(_) => {}
        }
        // A prior pass may still hold an `ImageRead` on this BO (or its retirement
        // thread is dropping it right after setting fence status). Retire only the
        // oldest in-flight fence(s) needed without dropping unrelated `active_writes`.
        while let Some(f) = self.inflight.pop_front() {
            if let Err(e) = f.wait(WAIT_TIMEOUT) {
                let _ = self.drain_all();
                return Err(e);
            }
            for attempt in 0u32..16 {
                match bo.begin_image_write(None) {
                    Ok(w) => {
                        self.active_writes.push(w);
                        self.active_write_dirty.push(dirty);
                        return Ok(true);
                    }
                    Err(e) if e.kind() != io::ErrorKind::WouldBlock => return Err(e),
                    Err(_) if attempt < 4 => std::thread::yield_now(),
                    Err(_) => std::thread::sleep(Duration::from_micros(50)),
                }
            }
        }
        self.clear_fences();
        g31_linux::OwnJobs::leave();
        let start = Instant::now();
        for attempt in 0u32..200 {
            match bo.begin_image_write(None) {
                Ok(w) => {
                    self.active_writes.push(w);
                    self.active_write_dirty.push(dirty);
                    return Ok(true);
                }
                Err(e) if e.kind() != io::ErrorKind::WouldBlock => return Err(e),
                Err(_) => {
                    if start.elapsed() > Duration::from_millis(250) {
                        return Err(io::ErrorKind::WouldBlock.into());
                    }
                    if attempt < 8 {
                        std::thread::yield_now();
                    } else {
                        std::thread::sleep(Duration::from_micros(50));
                    }
                }
            }
        }
        Err(io::ErrorKind::WouldBlock.into())
    }

    /// Give back the leases of a command that was refused. Its images keep
    /// what they hold.
    fn rollback_new_writes(&mut self, old_len: usize) {
        self.active_write_dirty.truncate(old_len);
        for w in self.active_writes.drain(old_len..) {
            w.complete();
        }
    }

    fn record_rw_fence(&mut self, fence: Fence, reads: &[u64], writes: &[u64]) {
        for &res in reads.iter().chain(writes.iter()) {
            self.last_fence.insert(res, fence.clone());
        }
        for &res in writes {
            self.depth_uniform.remove(&res);
        }
        // Passes of one chain share their fence.
        if self
            .inflight
            .back()
            .is_none_or(|last| last.id() != fence.id())
        {
            self.inflight.push_back(fence);
        }
    }
}

fn copy_uv_shader() -> io::Result<&'static Program> {
    static COPY_UV: OnceLock<Program> = OnceLock::new();
    if let Some(p) = COPY_UV.get() {
        return Ok(p);
    }
    let mut vs = compile_uv_vertex(
        "#version 300 es\nlayout(location=0) in vec2 position; layout(location=1) in vec2 coords; out vec2 uv; void main(){uv=coords;gl_Position=vec4(position,0.0,1.0);}",
    )
    .map_err(io::Error::other)?;
    let mut fs = compile_sampled_fragment(
        "#version 300 es\nprecision highp float; in vec2 uv; uniform highp sampler2D source; layout(location=0) out vec4 color; void main(){color=texture(source,uv);}",
    )
    .map_err(io::Error::other)?;
    if !cfg!(any(test, debug_assertions)) {
        vs.enable_fast_opt();
        fs.enable_fast_opt();
    }
    let program = link(&vs, &fs).map_err(io::Error::other)?;
    Ok(COPY_UV.get_or_init(|| program))
}

/// How passes and blits write texels of this format. Copies of depths write words with
/// four channels.
fn vk_target_format(fmt: u32) -> g31_linux::TargetFormat {
    targets::format(fmt).unwrap_or_default()
}

fn vk_attr_to_raw_fmt(fmt: u32, is_int: bool) -> Option<g31_linux::RawAttrFmt> {
    use g31_linux::RawAttrFmt as F;
    Some(if is_int {
        match fmt {
            VK_FMT_R8_UINT => F::U8I1,
            VK_FMT_R8G8_UINT => F::U8I2,
            VK_FMT_R8G8B8_UINT => F::U8I3,
            VK_FMT_R8G8B8A8_UINT | VK_FMT_A8B8G8R8_UINT_PACK32 => F::U8I4,
            VK_FMT_R8_SINT => F::I8I1,
            VK_FMT_R8G8_SINT => F::I8I2,
            VK_FMT_R8G8B8_SINT => F::I8I3,
            VK_FMT_R8G8B8A8_SINT | VK_FMT_A8B8G8R8_SINT_PACK32 => F::I8I4,
            VK_FMT_R16_UINT => F::U16I1,
            VK_FMT_R16G16_UINT => F::U16I2,
            VK_FMT_R16G16B16_UINT => F::U16I3,
            VK_FMT_R16G16B16A16_UINT => F::U16I4,
            VK_FMT_R16_SINT => F::I16I1,
            VK_FMT_R16G16_SINT => F::I16I2,
            VK_FMT_R16G16B16_SINT => F::I16I3,
            VK_FMT_R16G16B16A16_SINT => F::I16I4,
            VK_FMT_R32_UINT => F::U32I1,
            VK_FMT_R32G32_UINT => F::U32I2,
            VK_FMT_R32G32B32_UINT => F::U32I3,
            VK_FMT_R32G32B32A32_UINT => F::U32I4,
            VK_FMT_R32_SINT => F::I32I1,
            VK_FMT_R32G32_SINT => F::I32I2,
            VK_FMT_R32G32B32_SINT => F::I32I3,
            VK_FMT_R32G32B32A32_SINT => F::I32I4,
            VK_FMT_A2B10G10R10_UINT_PACK32 => F::Rgb10A2Uint,
            VK_FMT_A2B10G10R10_SINT_PACK32 => F::Rgb10A2Sint,
            _ => return None,
        }
    } else {
        match fmt {
            VK_FMT_R32_SFLOAT => F::F32_1,
            VK_FMT_R32G32_SFLOAT => F::F32_2,
            VK_FMT_R32G32B32_SFLOAT => F::F32_3,
            VK_FMT_R32G32B32A32_SFLOAT => F::F32_4,
            VK_FMT_R16_SFLOAT => F::F16_1,
            VK_FMT_R16G16_SFLOAT => F::F16_2,
            VK_FMT_R16G16B16_SFLOAT => F::F16_3,
            VK_FMT_R16G16B16A16_SFLOAT => F::F16_4,
            VK_FMT_R8_UNORM => F::U8N1,
            VK_FMT_R8G8_UNORM => F::U8N2,
            VK_FMT_R8G8B8_UNORM => F::U8N3,
            VK_FMT_R8G8B8A8_UNORM | VK_FMT_A8B8G8R8_UNORM_PACK32 => F::U8N4,
            VK_FMT_B8G8R8A8_UNORM => F::Bgra8Unorm,
            VK_FMT_R8_SNORM => F::I8N1,
            VK_FMT_R8G8_SNORM => F::I8N2,
            VK_FMT_R8G8B8_SNORM => F::I8N3,
            VK_FMT_R8G8B8A8_SNORM | VK_FMT_A8B8G8R8_SNORM_PACK32 => F::I8N4,
            VK_FMT_R8_USCALED => F::U8S1,
            VK_FMT_R8G8_USCALED => F::U8S2,
            VK_FMT_R8G8B8_USCALED => F::U8S3,
            VK_FMT_R8G8B8A8_USCALED => F::U8S4,
            VK_FMT_R8_SSCALED => F::I8S1,
            VK_FMT_R8G8_SSCALED => F::I8S2,
            VK_FMT_R8G8B8_SSCALED => F::I8S3,
            VK_FMT_R8G8B8A8_SSCALED => F::I8S4,
            VK_FMT_R16_UNORM => F::U16N1,
            VK_FMT_R16G16_UNORM => F::U16N2,
            VK_FMT_R16G16B16_UNORM => F::U16N3,
            VK_FMT_R16G16B16A16_UNORM => F::U16N4,
            VK_FMT_R16_SNORM => F::I16N1,
            VK_FMT_R16G16_SNORM => F::I16N2,
            VK_FMT_R16G16B16_SNORM => F::I16N3,
            VK_FMT_R16G16B16A16_SNORM => F::I16N4,
            VK_FMT_R16_USCALED => F::U16S1,
            VK_FMT_R16G16_USCALED => F::U16S2,
            VK_FMT_R16G16B16_USCALED => F::U16S3,
            VK_FMT_R16G16B16A16_USCALED => F::U16S4,
            VK_FMT_R16_SSCALED => F::I16S1,
            VK_FMT_R16G16_SSCALED => F::I16S2,
            VK_FMT_R16G16B16_SSCALED => F::I16S3,
            VK_FMT_R16G16B16A16_SSCALED => F::I16S4,
            VK_FMT_A2B10G10R10_UNORM_PACK32 => F::Rgb10A2Unorm,
            VK_FMT_A2B10G10R10_SNORM_PACK32 => F::Rgb10A2Snorm,
            VK_FMT_A2B10G10R10_USCALED_PACK32 => F::Rgb10A2Uscaled,
            VK_FMT_A2B10G10R10_SSCALED_PACK32 => F::Rgb10A2Sscaled,
            _ => return None,
        }
    })
}

fn attr_size(fmt: u32) -> io::Result<usize> {
    vk_attr_to_raw_fmt(fmt, false)
        .or_else(|| vk_attr_to_raw_fmt(fmt, true))
        .map(|f| f.hw().1)
        .ok_or_else(|| unsupported!())
}

#[inline]
fn decode_attr_bytes(fmt: u32, src: &[u8], is_int: bool) -> [u8; 16] {
    let words = if let Some(raw_fmt) = vk_attr_to_raw_fmt(fmt, is_int) {
        g31_linux::decode_raw_attr_bits(raw_fmt, src)
    } else if is_int {
        [0, 0, 0, 1u32.to_le()]
    } else {
        [0, 0, 0, 1.0f32.to_bits().to_le()]
    };
    let mut out = [0u8; 16];
    for (i, w) in words.into_iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn map_compare(v: u32) -> Compare {
    match v {
        0 => Compare::Never,
        1 => Compare::Less,
        2 => Compare::Equal,
        3 => Compare::LessEqual,
        4 => Compare::Greater,
        5 => Compare::NotEqual,
        6 => Compare::GreaterEqual,
        _ => Compare::Always,
    }
}

fn map_stencil_op(v: u32) -> StencilOp {
    match v {
        0 => StencilOp::Keep,
        1 => StencilOp::Zero,
        2 => StencilOp::Replace,
        3 => StencilOp::IncrementClamp,
        4 => StencilOp::DecrementClamp,
        5 => StencilOp::Invert,
        6 => StencilOp::IncrementWrap,
        7 => StencilOp::DecrementWrap,
        _ => StencilOp::Keep,
    }
}

fn map_factor(v: u8) -> Factor {
    match v {
        0 => Factor::Zero,
        1 => Factor::One,
        2 => Factor::SrcColor,
        3 => Factor::OneMinusSrcColor,
        4 => Factor::DstColor,
        5 => Factor::OneMinusDstColor,
        6 => Factor::SrcAlpha,
        7 => Factor::OneMinusSrcAlpha,
        8 => Factor::DstAlpha,
        9 => Factor::OneMinusDstAlpha,
        10 => Factor::ConstantColor,
        11 => Factor::OneMinusConstantColor,
        12 => Factor::ConstantAlpha,
        13 => Factor::OneMinusConstantAlpha,
        14 => Factor::SrcAlphaSaturate,
        15 => Factor::Src1Color,
        16 => Factor::OneMinusSrc1Color,
        17 => Factor::Src1Alpha,
        18 => Factor::OneMinusSrc1Alpha,
        _ => Factor::One,
    }
}

fn map_blend_op(v: u8) -> Equation {
    match v {
        0 => Equation::Add,
        1 => Equation::Subtract,
        2 => Equation::ReverseSubtract,
        3 => Equation::Min,
        4 => Equation::Max,
        _ => Equation::Add,
    }
}

fn map_blend(b: abi::BlendDesc, constants: [f32; 4]) -> BlendMode {
    match arithmetic(b, constants.map(|v| v.clamp(0.0, 1.0))) {
        None => BlendMode::Replace,
        Some(a) => BlendMode::from_channels_const(a.rgb, a.alpha, a.constant)
            .unwrap_or(BlendMode::Arithmetic(a)),
    }
}

/// How an image with this format gets the color of a draw.
fn color_state(b: abi::BlendDesc, constants: [f32; 4], format: u32) -> ColorState {
    let mask = b.mask & 0xf;
    let target = vk_target_format(format);
    if let Some(raw) = target.raw() {
        return ColorState::for_raw(raw, arithmetic(b, constants), mask);
    }
    let blend = map_blend(b, constants);
    let blend = if targets::lacks_alpha(format) {
        blend.for_opaque_target()
    } else {
        blend
    };
    ColorState { blend, mask }
}

/// What a target gets if blending is on.
fn arithmetic(b: abi::BlendDesc, constants: [f32; 4]) -> Option<Arithmetic> {
    if b.enable == 0 {
        return None;
    }
    let rgb = Channel {
        src: map_factor(b.src_rgb),
        dst: map_factor(b.dst_rgb),
        equation: map_blend_op(b.op_rgb),
    };
    let alpha = Channel {
        src: map_factor(b.src_a),
        dst: map_factor(b.dst_a),
        equation: map_blend_op(b.op_a),
    };
    Some(Arithmetic {
        rgb,
        alpha,
        constant: constants.map(f32::to_bits),
    })
}

const _: () = assert!(abi::PUSH_SET == PUSH_SET);

/// The first bytes of a uniform buffer or of the push constants. What lies
/// behind their end stays as it is.
/// The vertices of all primitives one after the other, and the largest one.
fn read_primitives(
    draw: &abi::DrawDesc,
    count: u32,
    ib_bytes: Option<&[u8]>,
) -> io::Result<(Vec<u32>, u32)> {
    let mut raw: Vec<u32> = Vec::with_capacity(count as usize);
    let restart_val = if draw.index_width == 2 {
        u32::from(u16::MAX)
    } else {
        u32::MAX
    };
    if let Some(bytes) = ib_bytes {
        let w = draw.index_width as usize;
        if w != 2 && w != 4 {
            return Err(refused!());
        }
        let need = (count as usize) * w;
        if bytes.len() < need {
            return Err(refused!());
        }
        if w == 2 {
            for i in 0..count as usize {
                raw.push(u32::from(u16::from_le_bytes([
                    bytes[i * 2],
                    bytes[i * 2 + 1],
                ])));
            }
        } else {
            for i in 0..count as usize {
                raw.push(u32::from_le_bytes([
                    bytes[i * 4],
                    bytes[i * 4 + 1],
                    bytes[i * 4 + 2],
                    bytes[i * 4 + 3],
                ]));
            }
        }
    } else {
        for i in 0..count {
            raw.push(draw.first.wrapping_add(i));
        }
    }
    let is_indexed = ib_bytes.is_some();
    let restart = is_indexed && draw.primitive_restart != 0;
    if draw.topology == 3 && !restart {
        // Ordinary triangle lists are already in draw order. Discard the
        // incomplete tail, just as the restart-aware assembler does for its
        // last incomplete run.
        raw.truncate(raw.len() / 3 * 3);
        if is_indexed && draw.vertex_offset != 0 {
            for v in &mut raw {
                *v = v.wrapping_add_signed(draw.vertex_offset);
            }
        }
        let max = raw.iter().copied().max().unwrap_or(0);
        return Ok((raw, max));
    }
    let mut list: Vec<u32> = Vec::new();
    let mut max_v: u32 = 0;
    let push_v = |v: u32, list: &mut Vec<u32>, max_v: &mut u32| {
        let vi = if is_indexed {
            v.wrapping_add_signed(draw.vertex_offset)
        } else {
            v
        };
        *max_v = vi.max(*max_v);
        list.push(vi);
    };
    match draw.topology {
        0 => {
            // POINT_LIST
            for v in raw {
                if restart && v == restart_val {
                    continue;
                }
                push_v(v, &mut list, &mut max_v);
            }
        }
        1 => {
            // LINE_LIST
            let mut prev = None;
            for v in raw {
                if restart && v == restart_val {
                    prev = None;
                    continue;
                }
                if let Some(p0) = prev.take() {
                    push_v(p0, &mut list, &mut max_v);
                    push_v(v, &mut list, &mut max_v);
                } else {
                    prev = Some(v);
                }
            }
        }
        2 => {
            // LINE_STRIP
            let mut prev = None;
            for v in raw {
                if restart && v == restart_val {
                    prev = None;
                    continue;
                }
                if let Some(p0) = prev {
                    push_v(p0, &mut list, &mut max_v);
                    push_v(v, &mut list, &mut max_v);
                }
                prev = Some(v);
            }
        }
        3 => {
            // TRIANGLE_LIST
            let mut run = [0u32; 3];
            let mut rlen = 0usize;
            for v in raw {
                if restart && v == restart_val {
                    rlen = 0;
                    continue;
                }
                run[rlen] = v;
                rlen += 1;
                if rlen == 3 {
                    push_v(run[0], &mut list, &mut max_v);
                    push_v(run[1], &mut list, &mut max_v);
                    push_v(run[2], &mut list, &mut max_v);
                    rlen = 0;
                }
            }
        }
        4 => {
            // TRIANGLE_STRIP (Vulkan §21.1.5: odd triangle flips (i, i+2, i+1))
            let mut prev0 = 0u32;
            let mut prev1 = 0u32;
            let mut rlen = 0usize;
            for v in raw {
                if restart && v == restart_val {
                    rlen = 0;
                    continue;
                }
                if rlen < 2 {
                    if rlen == 0 {
                        prev0 = v;
                    } else {
                        prev1 = v;
                    }
                    rlen += 1;
                } else {
                    let tri_idx = rlen - 2;
                    if (tri_idx & 1) == 0 {
                        push_v(prev0, &mut list, &mut max_v);
                        push_v(prev1, &mut list, &mut max_v);
                        push_v(v, &mut list, &mut max_v);
                    } else {
                        push_v(prev0, &mut list, &mut max_v);
                        push_v(v, &mut list, &mut max_v);
                        push_v(prev1, &mut list, &mut max_v);
                    }
                    prev0 = prev1;
                    prev1 = v;
                    rlen += 1;
                }
            }
        }
        5 => {
            // TRIANGLE_FAN: (prev_v, v, first_v), with the provoking vertex first.
            let mut first_v = 0u32;
            let mut prev_v = 0u32;
            let mut rlen = 0usize;
            for v in raw {
                if restart && v == restart_val {
                    rlen = 0;
                    continue;
                }
                if rlen == 0 {
                    first_v = v;
                    rlen = 1;
                } else if rlen == 1 {
                    prev_v = v;
                    rlen = 2;
                } else {
                    push_v(prev_v, &mut list, &mut max_v);
                    push_v(v, &mut list, &mut max_v);
                    push_v(first_v, &mut list, &mut max_v);
                    prev_v = v;
                    rlen += 1;
                }
            }
        }
        _ => return Err(unsupported!()),
    }
    Ok((list, max_v))
}

fn validate_snapshot(
    draw: &draws::Drawn<'_>,
    snap: &MeshSnapshot,
    scratch: &mut Vec<u8>,
    owned: &[ImageWrite],
) -> bool {
    for (kind, slot, off, expected) in &snap.spans {
        let bo_h = if *kind == 0 {
            draw.vbs[*slot as usize].bo
        } else {
            draw.ib_bo
        };
        if bo_h.is_null() {
            return false;
        }
        // SAFETY: caller keeps BO live during submission.
        let bo = unsafe { &*bo_h.cast::<Buffer>() };
        if scratch.len() < expected.len() {
            scratch.resize(expected.len(), 0);
        }
        if bo
            .read_owned(*off, &mut scratch[..expected.len()], owned)
            .is_err()
        {
            return false;
        }
        if &scratch[..expected.len()] != expected.as_slice() {
            return false;
        }
    }
    true
}

mod count;
mod draws;
mod keep;
mod kernel;
mod mark;
mod mix;
mod pass;
mod steps;
mod targets;
mod textures;
mod transfers;
pub(super) use count::{create_vk_counter, destroy_vk_counter, read_vk_counter};
use draws::{index_range, most_vertices, put_sizes};
pub(super) use kernel::{
    compile_vk_kernel, destroy_vk_kernel, dispatch_vk, read_vk_buffer, vk_kernel_info,
};
pub(super) use mark::{destroy_vk_mark, mark_vk_session, poll_vk_mark};
pub(super) use mix::mix_vk_image;
pub(super) use steps::{
    set_vk_clear_words, submit_vk_counted_pass, submit_vk_depth_clears, submit_vk_pass,
    submit_vk_pass_msaa4, submit_vk_steps, submit_vk_tile_resolve4,
};
use textures::resolve_draw_texture;
use transfers::Asked;
pub(super) use transfers::transfer_vk;

type XyPair = [[[f32; 2]; 3]; 2];
type MeshResult = Option<(Arc<GeneralMesh>, Option<keep::Coverage>)>;

// An ordinary u16 list in the captured index buffer needs no expansion. The
// checked base-vertex shift changes the VB read range, but cancels when
// converting each index back to a relative vertex ID.
enum MeshIndices<'a> {
    Words(&'a [[u8; 2]], u16),
    Assembled(Vec<u32>, u32),
}

impl<'a> MeshIndices<'a> {
    /// The primitives of the first `count` indices, with the lowest and the
    /// highest vertex.
    fn capture(
        draw: &abi::DrawDesc,
        count: u32,
        ib: Option<&'a [u8]>,
    ) -> io::Result<Option<(Self, u32, u32)>> {
        if matches!(draw.topology, 0 | 1 | 3)
            && draw.primitive_restart == 0
            && draw.index_width == 2
            && let Some(bytes) = ib
        {
            let words = bytes
                .as_chunks::<2>()
                .0
                .get(..count as usize)
                .ok_or_else(|| refused!())?;
            let corners = primitive_of(draw.topology).vertices();
            let words = &words[..words.len() / corners * corners];
            if words.is_empty() {
                return Ok(None);
            }
            let (mut lo, mut hi) = (u16::MAX, 0u16);
            for &word in words {
                let v = u16::from_le_bytes(word);
                lo = lo.min(v);
                hi = hi.max(v);
            }
            // Vertex numbers wrap around. Assemble a range that does.
            let shift = |v: u16| u32::from(v).wrapping_add_signed(draw.vertex_offset);
            if shift(lo) <= shift(hi) {
                return Ok(Some((Self::Words(words, lo), shift(lo), shift(hi))));
            }
        }
        let (list, max_v) = read_primitives(draw, count, ib)?;
        Ok(list
            .iter()
            .copied()
            .min()
            .map(|min_v| (Self::Assembled(list, min_v), min_v, max_v)))
    }

    fn len(&self) -> usize {
        match self {
            Self::Words(v, _) => v.len(),
            Self::Assembled(v, _) => v.len(),
        }
    }
    fn relative(&self, i: usize) -> usize {
        match self {
            Self::Words(v, lo) => usize::from(u16::from_le_bytes(v[i]) - lo),
            Self::Assembled(v, lo) => (v[i] - lo) as usize,
        }
    }
    fn append_bytes(&self, dst: &mut Vec<u8>) {
        if let Self::Words(words, 0) = self {
            dst.extend_from_slice(words.as_flattened());
        } else {
            for i in 0..self.len() {
                dst.extend_from_slice(&(self.relative(i) as u16).to_le_bytes());
            }
        }
    }
}

#[test]
fn compact_vk_indices_match_assembly_with_unaligned_inputs_and_trailing_words() {
    // SAFETY: DrawDesc contains scalar fields and raw pointers. The fixture
    // does not pass any of these pointers to the device.
    let mut draw: abi::DrawDesc = unsafe { std::mem::zeroed() };
    draw.topology = 3;
    draw.index_width = 2;
    for start in [0u16, 9, 3000, 65525] {
        let mut bytes = vec![0xaa];
        for i in [1, 3, 2, 0, 4, 7, 2, 3, 9, 1, 0] {
            bytes.extend_from_slice(&(start + i).to_le_bytes());
        }
        for count in 0..=11 {
            draw.count = count;
            for base in [-12, 0, 1, 4000, i32::MAX] {
                draw.vertex_offset = base;
                let src = Some(&bytes[1..]);
                let (v, max) = read_primitives(&draw, count, src).unwrap();
                let Some((ids, lo, hi)) = MeshIndices::capture(&draw, count, src).unwrap() else {
                    assert!(v.is_empty());
                    continue;
                };
                // Vertices below zero wrap around to the largest numbers.
                let wraps = v.iter().any(|&v| v < 100) && v.iter().any(|&v| v > u32::MAX - 100);
                assert_eq!(matches!(ids, MeshIndices::Assembled(..)), wraps);
                assert_eq!(
                    (lo, hi, ids.len()),
                    (*v.iter().min().unwrap(), max, v.len())
                );
                let mut out = vec![42];
                ids.append_bytes(&mut out);
                for (i, value) in v.iter().enumerate() {
                    let rel = value - lo;
                    assert_eq!(ids.relative(i), rel as usize);
                    assert_eq!(&out[1 + 2 * i..3 + 2 * i], &(rel as u16).to_le_bytes());
                }
                assert_eq!(out.len(), v.len() * 2 + 1);
                assert_eq!(out[0], 42);
            }
            if count > 0 {
                let short = Some(&bytes[1..count as usize * 2]);
                assert!(MeshIndices::capture(&draw, count, short).is_err());
            }
        }
    }
    draw.count = 4;
    draw.vertex_offset = 0;
    for (topology, restart, width) in [(4, 0, 2), (3, 1, 2), (3, 0, 4)] {
        draw.topology = topology;
        draw.primitive_restart = restart;
        draw.index_width = width;
        let (ids, _, _) = MeshIndices::capture(&draw, 4, Some(&[0; 16]))
            .unwrap()
            .unwrap();
        assert!(matches!(ids, MeshIndices::Assembled(..)));
    }
}

/// Let the vertex and tiler jobs read an ordinary list and its vertex buffers
/// in place, as recorded by the client. The CPU reads only the index range, for
/// the number of shaded vertices. Strips and fans without indices get those of a
/// table. Formats, layouts and ranges that the hardware cannot fetch directly
/// keep the copying path.
fn direct_mesh(
    st: &mut SessionState,
    device: &Device,
    prog: &VkProgram,
    draw: &draws::Drawn<'_>,
) -> io::Result<Option<Arc<GeneralMesh>>> {
    use g31_linux::{DirectBuf, MAX_ATTRIBUTES, MAX_DIRECT_BUFFERS, RawAttrFmt, RawAttrSpec};
    /// Stands for the table of vertex numbers among the vertex buffers.
    const NUMBERS: usize = usize::MAX;
    let n_attrs = prog.inner.inputs.len();
    let indexed = !draw.ib_bo.is_null();
    let instances = draw.instances as usize;
    let index_type = if indexed {
        let Some(ity) = IndexType::from_byte_width(draw.index_width as usize) else {
            return Ok(None);
        };
        if ity == IndexType::None
            || !draw.ib_bo.cast::<Buffer>().is_aligned()
            || draw.vertex_offset < 0
        {
            return Ok(None);
        }
        ity
    } else {
        if draw.index_width != 0 {
            return Ok(None);
        }
        IndexType::None
    };
    let list = matches!(draw.topology, 0 | 1 | 3);
    let assembled = !indexed && matches!(draw.topology, 2 | 4 | 5);
    let primitive = primitive_of(draw.topology);
    let corners = primitive.vertices();
    if !(list || assembled)
        || instances == 0
        || indexed && draw.primitive_restart != 0
        || !prog.inner.program.is_general()
        || !(1..=MAX_ATTRIBUTES).contains(&n_attrs)
    {
        return Ok(None);
    }
    let mut specs = [RawAttrSpec {
        fmt: RawAttrFmt::Const([0; 4]),
        buf_idx: 0,
        offset: 0,
        stride: 0,
    }; MAX_ATTRIBUTES];
    let mut ends = [0usize; MAX_ATTRIBUTES];
    let mut bindings = [0usize; MAX_DIRECT_BUFFERS];
    let mut divisors = [0u32; MAX_DIRECT_BUFFERS];
    let mut n_bufs = 0usize;
    for (slot, &(loc, _, _, is_int)) in prog.inner.inputs.iter().enumerate() {
        if loc == VERTEX_INDEX {
            if n_bufs == bindings.len() {
                return Ok(None);
            }
            bindings[n_bufs] = NUMBERS;
            specs[slot] = RawAttrSpec {
                fmt: RawAttrFmt::F32_1,
                buf_idx: n_bufs as u8,
                offset: 0,
                stride: 4,
            };
            ends[slot] = 4;
            n_bufs += 1;
            continue;
        }
        let Some(attr) = draw.attrs.iter().find(|a| a.location == loc) else {
            return Ok(None);
        };
        let Some(vb_idx) = draw.vbs.iter().position(|v| v.binding == attr.binding) else {
            return Ok(None);
        };
        let vb = &draw.vbs[vb_idx];
        let Some(fmt) = vk_attr_to_raw_fmt(attr.format, is_int) else {
            return Ok(None);
        };
        let (hw, elem_bytes) = fmt.hw();
        let align = hw.comp_align() as u32;
        let end = attr.offset as usize + elem_bytes;
        let div = if vb.rate == 0 { 0 } else { vb.divisor.max(1) };
        if (div > 0 && instances == 1)
            || (div > 1 && draw.first_instance != 0)
            || vb.bo.is_null()
            || !vb.bo.cast::<Buffer>().is_aligned()
            || vb.stride == 0
            || !attr.offset.is_multiple_of(align)
            || end > vb.stride as usize
        {
            return Ok(None);
        }
        let b = match bindings[..n_bufs].iter().position(|&i| i == vb_idx) {
            Some(b) => b,
            None if n_bufs < bindings.len() => {
                bindings[n_bufs] = vb_idx;
                divisors[n_bufs] = div;
                n_bufs += 1;
                n_bufs - 1
            }
            None => return Ok(None),
        };
        specs[slot] = RawAttrSpec {
            fmt,
            buf_idx: b as u8,
            offset: attr.offset as usize,
            stride: vb.stride as usize,
        };
        ends[slot] = end;
    }

    let streams = bindings[..n_bufs].iter().map(|&vb| match vb {
        NUMBERS => Stream::default(),
        _ => Stream::of(&draw.vbs[vb]),
    });
    let ib_gen = if indexed {
        // SAFETY: validated aligned non-null BO above.
        unsafe { &*draw.ib_bo.cast::<Buffer>() }.generation()
    } else {
        0
    };
    let cache_key = DirectMeshCacheKey {
        prog_id: prog.inner.program.id(),
        topology: draw.topology,
        streams: Few::of(streams),
        attrs: Few::of(draw.attrs.iter().copied()),
        ib_gen,
        ib_offset: draw.ib_offset,
        ib_end: draw.ib_end,
        index_width: draw.index_width,
        count: draw.count,
        first: draw.first,
        vertex_offset: draw.vertex_offset,
        instances: draw.instances,
        first_instance: draw.first_instance,
    };
    let cache_hash = direct_mesh_cache_hash(&cache_key);
    if let Some(pos) = st
        .direct_mesh_cache
        .find(cache_hash, |e| e.key == cache_key)
    {
        let valid = if !indexed {
            true
        } else {
            let snap_len = usize::from(st.direct_mesh_cache.get(pos).ib_snap_len);
            if snap_len == 0 {
                false
            } else {
                let ib_bo = unsafe { &*draw.ib_bo.cast::<Buffer>() };
                let start = draw.ib_offset + u64::from(draw.first) * index_type.byte_width() as u64;
                let mut cur = [0u8; 64];
                st.read_bo(ib_bo, start, &mut cur[..snap_len]).is_ok()
                    && cur[..snap_len] == st.direct_mesh_cache.get(pos).ib_snap[..snap_len]
            }
        };
        if valid {
            return Ok(Some(st.direct_mesh_cache.touch(pos).mesh.clone()));
        } else {
            st.direct_mesh_cache.remove(pos);
        }
    }

    let mut bos: [Option<Buffer>; 8] = Default::default();
    let mut n_bos = 0usize;
    let mut intern_bo = |bo: &Buffer| -> Option<u8> {
        let h = bo.handle();
        if let Some(pos) = bos[..n_bos]
            .iter()
            .position(|e| e.as_ref().is_some_and(|prev| prev.handle() == h))
        {
            return Some(pos as u8);
        }
        if n_bos >= 8 {
            return None;
        }
        let pos = n_bos;
        bos[pos] = Some(bo.clone());
        n_bos += 1;
        Some(pos as u8)
    };

    let mut ib_snap = [0u8; 64];
    let mut ib_snap_len = 0u8;
    let mut cacheable = true;
    // The index of the first vertex that the GPU gets to see.
    let mut first_index = 0;
    let (vertices, base_vertex, index_arg) = if indexed {
        // SAFETY: the caller keeps every bound BO live during submission.
        let ib_bo = unsafe { &*draw.ib_bo.cast::<Buffer>() };
        let count = draw.count as usize / corners * corners;
        let iw = index_type.byte_width() as u64;
        let start = draw.ib_offset + u64::from(draw.first) * iw;
        let ib_end = start + count as u64 * iw;
        if count == 0
            || (iw > 1 && !start.is_multiple_of(iw))
            || ib_end > draw.ib_end
            || ib_end > ib_bo.size()
        {
            return Ok(None);
        }
        let ib_len = count * iw as usize;
        let ib = InlineBuf::read_from(ib_bo, start, ib_len, st)?;
        if ib_len <= 64 {
            ib_snap[..ib_len].copy_from_slice(ib.as_slice());
            ib_snap_len = ib_len as u8;
        } else {
            cacheable = false;
        }
        let Some((lo, hi)) = index_range(index_type, ib.as_slice()) else {
            return Ok(None);
        };
        let max_v = most_vertices(index_type);
        // A draw has at least the vertices of one primitive.
        let first = lo.min((hi + 1).saturating_sub(corners));
        let vertices = (hi - first + 1).max(corners);
        if vertices > max_v || GeneralMesh::is_sparse(hi - lo + 1, count, instances) {
            return Ok(None);
        }
        let Some(ib_slot) = intern_bo(ib_bo) else {
            return Ok(None);
        };
        first_index = first as u32;
        (
            vertices,
            draw.vertex_offset as u64 + first as u64,
            Some((ib_slot, start, count, index_type)),
        )
    } else if assembled {
        let vertices = draw.count as usize;
        if !(corners..=ASSEMBLED_VERTICES).contains(&vertices) {
            return Ok(None);
        }
        let Some(slot) = intern_bo(&st.assembled(device, draw.topology)?) else {
            return Ok(None);
        };
        let count = corners * (vertices + 1 - corners);
        let indices = Some((slot, 0, count, IndexType::U16));
        (vertices, u64::from(draw.first), indices)
    } else {
        let vertices = draw.count as usize / corners * corners;
        if !(corners..=6 * g31_linux::MAX_MESH_PASS_TRIANGLES).contains(&vertices) {
            return Ok(None);
        }
        (vertices, u64::from(draw.first), None)
    };

    let mut buf_slots = [(
        0u8,
        DirectBuf {
            offset: 0,
            stride: 0,
            bytes: 0,
        },
    ); MAX_DIRECT_BUFFERS];
    for (b, &vb_idx) in bindings[..n_bufs].iter().enumerate() {
        if vb_idx == NUMBERS {
            if base_vertex + vertices as u64 > NUMBERED_VERTICES as u64 {
                return Ok(None);
            }
            let Some(bo_slot) = intern_bo(&st.numbers(device)?) else {
                return Ok(None);
            };
            let table = DirectBuf {
                offset: base_vertex * 4,
                stride: 4,
                bytes: vertices as u32 * 4,
            };
            buf_slots[b] = (bo_slot, table);
            continue;
        }
        let vb = &draw.vbs[vb_idx];
        // SAFETY: validated aligned non-null BO above.
        let vb_bo = unsafe { &*vb.bo.cast::<Buffer>() };
        let stride = u64::from(vb.stride);
        let max_end = (0..n_attrs)
            .filter(|&s| usize::from(specs[s].buf_idx) == b)
            .map(|s| ends[s])
            .max()
            .unwrap_or(0) as u64;
        let div = divisors[b];
        let (elem_first, elem_count) = if div == 0 {
            (base_vertex, vertices as u64)
        } else {
            (
                u64::from(draw.first_instance) / u64::from(div),
                ((instances - 1) / div as usize) as u64 + 1,
            )
        };
        let Some(offset) = elem_first
            .checked_mul(stride)
            .and_then(|o| o.checked_add(vb.offset))
        else {
            return Ok(None);
        };
        let need = (elem_count - 1) * stride + max_end;
        if offset
            .checked_add(need)
            .is_none_or(|e| e > vb.end || e > vb_bo.size())
            || need > u64::from(u32::MAX - 64)
        {
            return Ok(None);
        }
        let Some(bo_slot) = intern_bo(vb_bo) else {
            return Ok(None);
        };
        buf_slots[b] = (
            bo_slot,
            DirectBuf {
                offset,
                stride: vb.stride,
                bytes: need as u32,
            },
        );
    }

    match GeneralMesh::new_direct_dedup_ext(
        device,
        primitive,
        bos,
        n_bos,
        index_arg,
        buf_slots,
        divisors,
        n_bufs,
        &specs[..n_attrs],
        vertices,
        instances,
        None,
    )
    .and_then(|mesh| mesh.starting_at(first_index))
    {
        Ok(mesh) => {
            let numbers = bindings[..n_bufs].iter().enumerate();
            let numbers = numbers.filter(|(_, from)| **from == NUMBERS);
            let numbers = numbers.fold(0, |bits, (buffer, _)| bits | 1 << buffer);
            let mesh = Arc::new(mesh.with_settled(numbers));
            if cacheable {
                st.direct_mesh_cache.insert(
                    cache_hash,
                    CachedDirectMesh {
                        key: cache_key,
                        mesh: mesh.clone(),
                        ib_snap,
                        ib_snap_len,
                    },
                );
            }
            Ok(Some(mesh))
        }
        Err(_) => Ok(None),
    }
}

/// Indices and vertex numbers that one draw may expand on the CPU.
const MAX_EXPANDED_COUNT: u32 = 1 << 22;
/// Bytes of the vertices that the CPU copies for one draw.
const MAX_COPIED_BYTES: usize = 64 << 20;

/// The bytes of a vertex buffer that feed one input of the vertex shader.
#[derive(Clone, Copy)]
struct Field {
    vb: usize,
    format: u32,
    offset: usize,
    bytes: usize,
    int: bool,
}

/// The fields of a program's inputs in the order of its streams. `None` stands
/// for the number of the vertex.
fn bind_inputs(prog: &VkProgram, draw: &draws::Drawn<'_>) -> io::Result<Vec<Option<Field>>> {
    let (vbs, attrs) = (draw.vbs, draw.attrs);
    prog.inner
        .inputs
        .iter()
        .map(|&(location, _, _, int)| {
            if location == VERTEX_INDEX {
                return Ok(None);
            }
            let attr = attrs
                .iter()
                .find(|a| a.location == location)
                .ok_or_else(|| refused!())?;
            let vb = vbs
                .iter()
                .position(|v| v.binding == attr.binding)
                .ok_or_else(|| refused!())?;
            if vbs[vb].bo.is_null() || !vbs[vb].bo.cast::<Buffer>().is_aligned() {
                return Err(refused!());
            }
            Ok(Some(Field {
                vb,
                format: attr.format,
                offset: attr.offset as usize,
                bytes: attr_size(attr.format)?,
                int,
            }))
        })
        .collect()
}

/// What an input reads that wants the number of the vertex.
fn vertex_number(vertex: u32) -> [u8; 16] {
    let mut value = [0; 16];
    value[..4].copy_from_slice(&(vertex as f32).to_le_bytes());
    value[12..].copy_from_slice(&1f32.to_le_bytes());
    value
}

fn floats(value: [u8; 16]) -> [f32; 4] {
    std::array::from_fn(|i| f32::from_le_bytes(value[4 * i..4 * i + 4].try_into().unwrap()))
}

/// Elements of a vertex buffer that follow each other. Vulkan lets reads past
/// the end of a buffer give zeros, so the bytes can stop early.
struct Elements {
    stride: usize,
    bytes: InlineBuf,
    /// Position of the bytes in the buffer.
    start: u64,
    /// Nothing is missing.
    whole: bool,
}

impl Elements {
    fn read(
        read: &mut Reader<'_>,
        vb: &abi::BoundVb,
        first: u32,
        count: usize,
        end_of_last: usize,
    ) -> io::Result<Self> {
        // SAFETY: `bind_inputs` has checked the pointer, and the caller keeps
        // the BO live during submission.
        let bo = unsafe { &*vb.bo.cast::<Buffer>() };
        let stride = u64::from(vb.stride);
        let start = vb.offset + u64::from(first) * stride;
        let want = (count as u64 - 1) * stride + end_of_last as u64;
        let have = vb.end.min(bo.size()).saturating_sub(start).min(want);
        Ok(Self {
            stride: vb.stride as usize,
            bytes: InlineBuf::read_with(read, bo, start, have as usize)?,
            start,
            whole: have == want,
        })
    }

    fn get(&self, element: usize, field: &Field) -> [u8; 16] {
        let at = element * self.stride + field.offset;
        match self.bytes.as_slice().get(at..at + field.bytes) {
            Some(raw) => decode_attr_bytes(field.format, raw, field.int),
            None => [0; 16],
        }
    }
}

/// First instance element, and how many, that a draw reads with `divisor`.
/// The number of the first instance is not divided.
fn instance_elements(draw: &abi::DrawDesc, divisor: u32) -> (u32, usize) {
    let count = (draw.instances - 1) / divisor + 1;
    (draw.first_instance, count as usize)
}

/// Read the indices of a draw, without those past the end of the buffer.
fn read_indices(
    read: &mut Reader<'_>,
    draw: &abi::DrawDesc,
) -> io::Result<(u32, Option<(u64, InlineBuf)>)> {
    let count = if draw.ib_bo.is_null() {
        draw.count
    } else {
        // SAFETY: caller keeps BO live during submission.
        let bo = unsafe { &*draw.ib_bo.cast::<Buffer>() };
        let width = u64::from(draw.index_width);
        let start = draw.ib_offset + u64::from(draw.first) * width;
        let room = draw.ib_end.min(bo.size()).saturating_sub(start);
        let count = room
            .checked_div(width)
            .map_or(0, |n| n.min(u64::from(draw.count)) as u32);
        if count <= MAX_EXPANDED_COUNT {
            let bytes = InlineBuf::read_with(read, bo, start, count as usize * width as usize)?;
            return Ok((count, Some((start, bytes))));
        }
        count
    };
    if count > MAX_EXPANDED_COUNT {
        return Err(unsupported!());
    }
    Ok((count, None))
}

/// The buffer data behind a mesh, kept to notice changes.
struct Spans {
    list: Vec<(u8, u8, u64, Vec<u8>)>,
    bytes: usize,
    /// The mesh may enter the cache.
    keep: bool,
}

impl Spans {
    fn add(&mut self, kind: u8, slot: usize, start: u64, bytes: &[u8]) {
        if !self.keep {
            return;
        }
        self.bytes += bytes.len();
        if self.bytes <= MAX_MESH_SNAPSHOT_BYTES {
            self.list.push((kind, slot as u8, start, bytes.to_vec()));
        } else {
            self.keep = false;
            self.list.clear();
        }
    }
}

/// Copy the elements `unique` of a vertex buffer next to each other.
fn gather_elements(
    read: &mut Reader<'_>,
    vb: &abi::BoundVb,
    slot: usize,
    unique: &[u32],
    end_of_last: usize,
    spans: &mut Spans,
) -> io::Result<Elements> {
    // Runs of neighbors, the last one included.
    let mut sorted = unique.to_vec();
    sorted.sort_unstable();
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for id in sorted {
        match runs.last_mut() {
            Some(run) if id - run.1 <= 16 => run.1 = id,
            _ => runs.push((id, id)),
        }
    }
    let mut parts = Vec::with_capacity(runs.len());
    for (first, last) in runs {
        let part = Elements::read(read, vb, first, (last - first) as usize + 1, end_of_last)?;
        spans.add(0, slot, part.start, part.bytes.as_slice());
        parts.push((first, last, part));
    }
    let stride = (vb.stride as usize).max(end_of_last);
    let mut packed = vec![0u8; unique.len() * stride];
    for (row, &id) in packed.chunks_exact_mut(stride).zip(unique) {
        let part = parts.partition_point(|&(_, last, _)| last < id);
        let (first, _, part) = &parts[part];
        let bytes = part.bytes.as_slice();
        let from = ((id - first) as usize * part.stride).min(bytes.len());
        let to = (from + end_of_last).min(bytes.len());
        row[..to - from].copy_from_slice(&bytes[from..to]);
    }
    Ok(Elements {
        stride,
        bytes: InlineBuf::Heap(packed),
        start: 0,
        whole: false,
    })
}

fn build_or_get_mesh(
    st: &mut SessionState,
    device: &Device,
    submit_id: u64,
    prog: &VkProgram,
    draw: &draws::Drawn<'_>,
    first_load: bool,
) -> io::Result<MeshResult> {
    let n_attrs = prog.inner.inputs.len();
    let primitive = primitive_of(draw.topology);
    let corners = primitive.vertices();
    if draw.instances == 0
        || (draw.count as usize) < corners
        || !(1..=g31_linux::MAX_ATTRIBUTES).contains(&n_attrs)
    {
        return Ok(None);
    }
    if !first_load && let Some(mesh) = direct_mesh(st, device, prog, draw)? {
        return Ok(Some((mesh, None)));
    }
    let ib_gen = if !draw.ib_bo.is_null() && draw.ib_bo.cast::<Buffer>().is_aligned() {
        // SAFETY: caller keeps BO live during submission.
        unsafe { &*draw.ib_bo.cast::<Buffer>() }.generation()
    } else {
        0
    };
    let key = MeshKey {
        prog_id: prog.inner.program.id(),
        streams: Few::of(draw.vbs.iter().map(Stream::of)),
        attrs: Few::of(draw.attrs.iter().copied()),
        ib_gen,
        ib_offset: draw.ib_offset,
        ib_end: draw.ib_end,
        index_width: draw.index_width,
        topology: draw.topology,
        primitive_restart: draw.primitive_restart,
        count: draw.count,
        instances: draw.instances,
        first: draw.first,
        vertex_offset: draw.vertex_offset,
        first_instance: draw.first_instance,
    };
    let key_hash = mesh_key_hash(&key);
    let epoch = (submit_id, st.buffer_changes);
    let mut evicted_dynamic = false;
    if let Some(pos) = st.mesh_cache.find(key_hash, |e| e.key == key) {
        let entry = st.mesh_cache.get(pos);
        let valid = entry.snapshot.epoch == epoch
            || validate_snapshot(draw, &entry.snapshot, &mut st.scratch, &st.active_writes);
        if valid {
            let e = st.mesh_cache.touch(pos);
            e.snapshot.epoch = epoch;
            return Ok(Some((e.mesh.clone(), e.coverage)));
        } else {
            st.mesh_cache.remove(pos);
            st.mesh_seen.retain(|&h| h != key_hash);
            evicted_dynamic = true;
        }
    }
    // Read index buffer if indexed. Use a 2-hit admission filter so one-shot
    // streaming vertex buffers do not churn `mesh_cache` or clone snapshots.
    let seen_before = !evicted_dynamic && st.mesh_seen.contains(&key_hash);
    if !seen_before && !evicted_dynamic {
        if st.mesh_seen.len() >= MESH_CACHE_CAP {
            st.mesh_seen.pop_front();
        }
        st.mesh_seen.push_back(key_hash);
    }
    let bound = bind_inputs(prog, draw)?;
    let mut spans = Spans {
        list: Vec::new(),
        bytes: 0,
        keep: seen_before,
    };
    let mut read = |bo: &Buffer, at: u64, dst: &mut [u8]| st.read_bo(bo, at, dst);
    let (count, indices) = read_indices(&mut read, draw)?;
    if let Some((start, bytes)) = &indices {
        spans.add(1, 0, *start, bytes.as_slice());
    }
    let index_bytes = indices.as_ref().map(|(_, bytes)| bytes.as_slice());
    let Some((list, min_v, max_v)) = MeshIndices::capture(draw, count, index_bytes)? else {
        return Ok(None);
    };
    // Copy only the vertices that the indices name if these are far apart. Without indices if
    // there are too many of them for 16 bits: each corner has a vertex of its own then.
    let mut unique: Vec<u32> = Vec::new();
    let range = (max_v - min_v) as usize;
    let sparse = range >= usize::from(u16::MAX)
        || GeneralMesh::is_sparse(range + 1, list.len(), draw.instances as usize);
    let mut indices_len = list.len();
    let list = if sparse {
        let mut map: HashMap<u32, u32> = HashMap::with_capacity(list.len().min(4096));
        let mut remapped: Vec<u32> = Vec::with_capacity(list.len());
        for i in 0..list.len() {
            let vertex = list.relative(i) as u32 + min_v;
            let next = unique.len() as u32;
            let id = *map.entry(vertex).or_insert(next);
            if id == next {
                unique.push(vertex);
            }
            remapped.push(id);
        }
        if unique.len() > usize::from(u16::MAX) {
            indices_len = 0;
            unique = (0..list.len())
                .map(|i| list.relative(i) as u32 + min_v)
                .collect();
            remapped = (0..corners as u32).collect();
        }
        MeshIndices::Assembled(remapped, 0)
    } else {
        list
    };
    let count_v = if sparse {
        unique.len()
    } else {
        (max_v - min_v) as usize + 1
    };
    let number_of = |v: usize| unique.get(v).map_or_else(|| min_v + v as u32, |&id| id);
    let n_verts = count_v.max(corners);
    let instances = draw.instances as usize;
    let steps = |f: &Field| draw.vbs[f.vb].rate == 1;
    let mut inst_mask = 0;
    for (slot, input) in bound.iter().enumerate() {
        if instances > 1 && input.as_ref().is_some_and(steps) {
            inst_mask |= 1 << slot;
        }
    }

    let mut data: [Option<Elements>; abi::MAX_VERTEX_INPUTS] = std::array::from_fn(|_| None);
    let mut whole = true;
    for field in bound.iter().flatten() {
        if data[field.vb].is_some() {
            continue;
        }
        let vb = &draw.vbs[field.vb];
        let end_of_last = bound
            .iter()
            .flatten()
            .filter(|f| f.vb == field.vb)
            .map(|f| f.offset + f.bytes)
            .max()
            .unwrap_or(0);
        let elements = if sparse && !steps(field) {
            gather_elements(&mut read, vb, field.vb, &unique, end_of_last, &mut spans)?
        } else {
            let (first, count) = if steps(field) {
                instance_elements(draw, vb.divisor.max(1))
            } else {
                (min_v, count_v)
            };
            let elements = Elements::read(&mut read, vb, first, count, end_of_last)?;
            spans.add(0, field.vb, elements.start, elements.bytes.as_slice());
            elements
        };
        whole &= elements.whole;
        data[field.vb] = Some(elements);
    }
    let elements = |f: &Field| data[f.vb].as_ref().expect("buffer that was read");
    let cacheable = spans.keep;
    let snapshot = MeshSnapshot {
        spans: spans.list,
        epoch,
    };
    // Fast compact hardware-format `RawMesh` path: skip CPU float unpacking for
    // single-instance draws whose attributes map directly to native Bifrost v7
    // hardware attribute formats. Only a pair of triangles needs decoded
    // vertices for the fullscreen proof.
    let triangles = primitive == Primitive::Triangles;
    let need_pair = first_load && triangles && indices_len == 6;
    if !sparse && whole && instances == 1 && !need_pair && triangles && count_v >= 3 {
        use g31_linux::{RawAttrFmt, RawAttrSpec, RawBuf, RawMesh};
        let mut raw_ok = true;
        let mut raw_attrs = [RawAttrSpec {
            fmt: RawAttrFmt::Const([0; 4]),
            buf_idx: 0,
            offset: 0,
            stride: 0,
        }; g31_linux::MAX_ATTRIBUTES];
        // The vertex buffer behind each raw buffer, `None` for the numbers.
        let mut sources: Vec<Option<usize>> = Vec::with_capacity(n_attrs);
        for (slot, input) in bound.iter().enumerate() {
            let (fmt, offset, stride) = match input {
                None => (Some(RawAttrFmt::F32_1), 0, 4),
                Some(f) => (
                    (!f.int && !steps(f))
                        .then(|| vk_attr_to_raw_fmt(f.format, false))
                        .flatten(),
                    f.offset,
                    draw.vbs[f.vb].stride as usize,
                ),
            };
            let Some(fmt) = fmt else {
                raw_ok = false;
                break;
            };
            let source = input.as_ref().map(|f| f.vb);
            let buf_idx = sources
                .iter()
                .position(|&s| s == source)
                .unwrap_or_else(|| {
                    sources.push(source);
                    sources.len() - 1
                });
            raw_attrs[slot] = RawAttrSpec {
                fmt,
                buf_idx: buf_idx as u8,
                offset,
                stride,
            };
        }
        if raw_ok
            && let Ok((_, _, _, idx_off, input_bytes)) = GeneralMesh::staged_layout_instanced(
                Primitive::Triangles,
                n_verts,
                indices_len,
                1,
                n_attrs as u8,
                0,
            )
        {
            let mut bufs: Vec<RawBuf> = Vec::with_capacity(sources.len());
            for source in sources {
                let bytes = source.map(|vb| data[vb].as_ref().unwrap().bytes.as_slice());
                let mut v = GeneralMesh::take_staged_buf(bytes.map_or(4 * count_v, <[u8]>::len))?;
                match bytes {
                    Some(bytes) => v.extend_from_slice(bytes),
                    None => {
                        v.extend((0..count_v).flat_map(|i| (number_of(i) as f32).to_le_bytes()))
                    }
                }
                bufs.push(RawBuf::Owned(v));
            }
            let mut idx_bytes = GeneralMesh::take_staged_buf(indices_len * 2)?;
            list.append_bytes(&mut idx_bytes);
            let mut first_tri = g31_linux::Corners::default();
            for (corners, input) in first_tri.iter_mut().zip(&bound) {
                for (v, corner) in corners.iter_mut().enumerate() {
                    let vertex = list.relative(v);
                    *corner = floats(match input {
                        Some(f) => elements(f).get(vertex, f),
                        None => vertex_number(number_of(vertex)),
                    });
                }
            }
            let mut raw = RawMesh {
                bufs,
                raw_indices: RawBuf::Owned(idx_bytes),
                min_id: 0,
                unique: Vec::new(),
                attrs: raw_attrs,
                n_attrs: n_attrs as u8,
                n_verts,
                indices_len,
                index_offset: idx_off,
                input_bytes,
                compact: None,
            };
            let coverage = if first_load {
                keep::Coverage::from_mesh(&prog.inner.program, &raw)
            } else {
                None
            };
            if raw.enable_compact()
                && let Ok(mesh) = GeneralMesh::new_raw_with_mode(raw, first_tri, !cacheable)
            {
                let mesh = Arc::new(mesh);
                if cacheable {
                    st.mesh_cache.insert(
                        key_hash,
                        CachedMesh {
                            key,
                            mesh: mesh.clone(),
                            coverage,
                            snapshot,
                        },
                    );
                }
                return Ok(Some((mesh, coverage)));
            }
        }
    }
    let staged_attrs = n_attrs as u8;
    let Ok((v_stride, i_stride, i_off, idx_off, total_bytes)) =
        GeneralMesh::staged_layout_instanced(
            primitive,
            n_verts,
            indices_len,
            instances,
            staged_attrs,
            inst_mask,
        )
    else {
        return Ok(None);
    };
    if total_bytes > MAX_COPIED_BYTES {
        return Ok(None);
    }
    let mut staged = GeneralMesh::take_staged_buf(total_bytes)?;
    staged.resize(total_bytes, 0);

    let mut v_slot = 0usize;
    let mut i_slot = 0usize;
    for (slot, input) in bound.iter().enumerate() {
        let mut put = |at: usize, value: [u8; 16]| staged[at..at + 16].copy_from_slice(&value);
        let vertex_at = |v: usize| v * v_stride + v_slot * 16;
        match input {
            Some(f) if steps(f) => {
                let div = draw.vbs[f.vb].divisor.max(1) as usize;
                let value = |instance: usize| elements(f).get(instance / div, f);
                if inst_mask & (1 << slot) != 0 {
                    for instance in 0..instances {
                        put(i_off + instance * i_stride + i_slot * 16, value(instance));
                    }
                    i_slot += 1;
                    continue;
                }
                // `instances == 1`: replicate instance attribute into every vertex.
                let value = value(0);
                for v in 0..n_verts {
                    put(vertex_at(v), value);
                }
            }
            Some(f) => {
                for v in 0..count_v {
                    put(vertex_at(v), elements(f).get(v, f));
                }
            }
            None => {
                for v in 0..count_v {
                    put(vertex_at(v), vertex_number(number_of(v)));
                }
            }
        }
        v_slot += 1;
    }

    // Write rebased u16 indices (`vi - min_v`).
    for i in 0..indices_len {
        let off = idx_off + i * 2;
        staged[off..off + 2].copy_from_slice(&(list.relative(i) as u16).to_le_bytes());
    }

    let mut first_tri = g31_linux::Corners::default();
    for (v, vi) in (0..corners).map(|i| list.relative(i)).enumerate() {
        let mut vs = 0usize;
        let mut is_ = 0usize;
        for (slot, input) in bound.iter().enumerate() {
            let at = if (inst_mask & (1 << slot)) != 0 {
                let a = i_off + is_ * 16;
                is_ += 1;
                a
            } else {
                let a = vi * v_stride + vs * 16;
                vs += 1;
                a
            };
            if !input.is_some_and(|f| f.int)
                && let Some(corners) = first_tri.get_mut(slot)
            {
                corners[v] = floats(staged[at..at + 16].try_into().unwrap());
            }
        }
    }

    let coverage = if need_pair && instances == 1 {
        let aff_slot = prog
            .inner
            .program
            .affine_pos2d()
            .map(|a| usize::from(a.attr))
            .unwrap_or(0);
        if aff_slot < n_attrs && (inst_mask & (1 << aff_slot)) == 0 {
            let vslot = (0..aff_slot).filter(|s| inst_mask & (1 << s) == 0).count();
            let mut pair = [[[0.0f32; 2]; 3]; 2];
            for (ti, triangle) in pair.iter_mut().enumerate() {
                for (vi, point) in triangle.iter_mut().enumerate() {
                    let idx = list.relative(ti * 3 + vi);
                    let at = idx * v_stride + vslot * 16;
                    *point = [
                        f32::from_le_bytes(staged[at..at + 4].try_into().unwrap()),
                        f32::from_le_bytes(staged[at + 4..at + 8].try_into().unwrap()),
                    ];
                }
            }
            Some(keep::Coverage::Pair(pair))
        } else {
            None
        }
    } else {
        None
    };

    let mesh = Arc::new(GeneralMesh::new_instanced(
        primitive,
        n_verts,
        instances,
        staged_attrs,
        inst_mask,
        indices_len,
        staged,
        first_tri,
        !cacheable,
    )?);
    if cacheable {
        st.mesh_cache.insert(
            key_hash,
            CachedMesh {
                key,
                mesh: mesh.clone(),
                coverage,
                snapshot,
            },
        );
    }
    Ok(Some((mesh, coverage)))
}

fn out_of_memory(e: &io::Error) -> bool {
    // ENOMEM and ENOSPC, the second one for GPU addresses.
    e.kind() == io::ErrorKind::OutOfMemory || matches!(e.raw_os_error(), Some(12 | 28))
}

impl VkSession {
    /// Carry out a command. If memory runs out, try again without the caches.
    fn attempt<T>(&self, mut command: impl FnMut(bool) -> io::Result<T>) -> io::Result<T> {
        match command(false) {
            Err(e) if out_of_memory(&e) && !self.device.is_lost() => {
                self.free_caches();
                command(true)
            }
            result => result,
        }
    }

    fn free_caches(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let _ = st.drain_all();
        st.tex_cache.clear();
        st.tex_base_cache.clear();
        st.smaller.clear();
        st.multi_tex_cache.clear();
        st.multi_view_cache.clear();
        st.rt_view_cache.clear();
        st.direct_mesh_cache.clear();
        st.mesh_cache.clear();
        st.mesh_seen.clear();
        st.blit_tmp.clear();
        drop(st);
        self.pool.purge();
    }

    /// A refused command leaves the GPU and this session intact, and the
    /// program is better off without the command than without its device.
    fn outcome<T>(&self, command: &str, result: io::Result<T>) -> i32 {
        if let Err(e) = result {
            report(format_args!("{command} was left out: {e}"));
        }
        self.health()
    }

    fn health(&self) -> i32 {
        if self.device.is_lost() {
            report(format_args!("the connection to the GPU is gone"));
            return -1;
        }
        0
    }

    fn submit(&self, pass: &draws::Pass<'_>) -> i32 {
        let declined = pass.resolve.is_some();
        match self.attempt(|again| pass::submit(self, pass, again)) {
            Ok(false) if declined => return g31_abi::VK_RESOLVE_LAYERED,
            Ok(_) => return 0,
            Err(e) => {
                self.outcome("a render pass", Err::<(), _>(e));
            }
        }
        // Later passes count on the clears at least.
        let empty = draws::Pass {
            steps: &[],
            clears: &[],
            resolve: None,
            ..*pass
        };
        let _ = pass::submit(self, &empty, true);
        match self.health() {
            0 if declined => g31_abi::VK_RESOLVE_LAYERED,
            health => health,
        }
    }
}

fn blit_inner(session: &VkSession, b: &abi::BlitDesc) -> io::Result<()> {
    if b.src_bo.is_null()
        || b.dst_bo.is_null()
        || b.src_width == 0
        || b.src_height == 0
        || b.dst_width == 0
        || b.dst_height == 0
    {
        return Err(refused!());
    }
    let src_bo = unsafe { &*b.src_bo.cast::<Buffer>() };
    let dst_bo = unsafe { &*b.dst_bo.cast::<Buffer>() };
    // Fast path: coalesce consecutive 2x2 linear box-filter mip downsamples
    // across one or many textures into a single JS1 compute submission.
    let compute_mip_fmt = if b.extra_count == 0
        && b.filter == 1
        && b.src_format == b.dst_format
        && !src_bo.is_afbc()
        && !dst_bo.is_afbc()
        && b.src_rect == [0, 0, b.src_width as i32, b.src_height as i32]
        && b.dst_rect == [0, 0, b.dst_width as i32, b.dst_height as i32]
        && b.src_width == b.dst_width.saturating_mul(2)
        && b.src_height == b.dst_height.saturating_mul(2)
        && b.dst_width <= 4096
        && b.dst_height <= 4096
        && !cfg!(debug_assertions)
        && std::env::var_os("G31_STRICT_AUDIT").is_none()
    {
        match b.src_format {
            VK_FMT_R8_UNORM => Some(g31_linux::MipFormat::R8),
            VK_FMT_R8G8_UNORM => Some(g31_linux::MipFormat::Rg8),
            VK_FMT_R5G6B5_UNORM_PACK16 => Some(g31_linux::MipFormat::Rgb565),
            VK_FMT_R8G8B8A8_UNORM | VK_FMT_B8G8R8A8_UNORM => Some(g31_linux::MipFormat::Rgba8),
            VK_FMT_R8G8B8A8_SRGB => Some(g31_linux::MipFormat::Srgb8Alpha8),
            _ => None,
        }
    } else {
        None
    };
    if let Some(mip_fmt) = compute_mip_fmt {
        let bpp = mip_fmt.bytes_per_pixel();
        let src_align_ok =
            bpp == 1 || (b.src_offset.is_multiple_of(4) && b.src_stride.is_multiple_of(4));
        let dst_align_ok =
            bpp < 4 || (b.dst_offset.is_multiple_of(4) && b.dst_stride.is_multiple_of(4));
        let src_row = u64::from(b.src_width) * u64::from(bpp);
        let dst_row = u64::from(b.dst_width) * u64::from(bpp);
        let src_span = u64::from(b.src_height - 1)
            .checked_mul(u64::from(b.src_stride))
            .and_then(|v| v.checked_add(src_row));
        let dst_span = u64::from(b.dst_height - 1)
            .checked_mul(u64::from(b.dst_stride))
            .and_then(|v| v.checked_add(dst_row));
        let disjoint_ok = src_bo.handle() != dst_bo.handle()
            || src_span.zip(dst_span).is_some_and(|(ss, ds)| {
                let s_end = b.src_offset.saturating_add(ss);
                let d_end = b.dst_offset.saturating_add(ds);
                s_end <= b.dst_offset || d_end <= b.src_offset
            });
        let bounds_ok = src_span.is_some_and(|ss| {
            u64::from(b.src_stride) >= src_row
                && b.src_offset
                    .checked_add(ss)
                    .is_some_and(|e| e <= src_bo.size())
        }) && dst_span.is_some_and(|ds| {
            u64::from(b.dst_stride) >= dst_row
                && b.dst_offset
                    .checked_add(ds)
                    .is_some_and(|e| e <= dst_bo.size())
        });
        if src_align_ok && dst_align_ok && disjoint_ok && bounds_ok {
            let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
            let sh = src_bo.handle();
            let dh = dst_bo.handle();
            st.settle_asked(session)?;
            st.flush_pending_copies_if_touched(&session.pooled, &[sh, dh])?;
            let len = st.pending_mips.len();
            let touches = |m: &PendingMip| {
                m.dst.handle() == sh || m.dst.handle() == dh || m.src.handle() == dh
            };
            let non_adj_hazard = len >= 2
                && !touches(&st.pending_mips[len - 1])
                && st.pending_mips[..len - 1].iter().any(touches);
            if non_adj_hazard || len >= 16 {
                st.flush_pending_mips(&session.pooled)?;
            }
            let dep_prev = st.pending_mips.last().is_some_and(touches);
            st.pending_mips.push(PendingMip {
                src: src_bo.clone(),
                src_offset: b.src_offset,
                src_stride: b.src_stride,
                dst: dst_bo.clone(),
                dst_offset: b.dst_offset,
                dst_stride: b.dst_stride,
                dst_size: [b.dst_width, b.dst_height],
                format: mip_fmt,
                dep_prev,
            });
            return Ok(());
        }
    }
    let same_bo_disjoint = if b.src_bo == b.dst_bo {
        let src_span = u64::from(b.src_stride).checked_mul(u64::from(b.src_height));
        let dst_span = u64::from(b.dst_stride).checked_mul(u64::from(b.dst_height));
        !src_bo.is_afbc()
            && !dst_bo.is_afbc()
            && b.src_offset.is_multiple_of(64)
            && b.dst_offset.is_multiple_of(64)
            && b.src_stride.is_multiple_of(64)
            && b.dst_stride.is_multiple_of(64)
            && src_span.zip(dst_span).is_some_and(|(ss, ds)| {
                let s_end = b.src_offset.saturating_add(ss);
                let d_end = b.dst_offset.saturating_add(ds);
                s_end <= b.dst_offset || d_end <= b.src_offset
            })
    } else {
        false
    };
    if b.src_bo == b.dst_bo && !same_bo_disjoint {
        // Overlapping same-BO blit/copy: bounce through a size-keyed linear
        // scratch plane fully pipelined on GPU.
        let (tmp_bo, tmp_stride) = {
            let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
            st.flush_pending_work(session)?;
            let words = vk_target_format(b.dst_format).bytes_per_pixel().div_ceil(4);
            st.blit_tmp_target(&session.device, [b.src_width * words, b.src_height])?
        };
        let tmp_handle: Handle = std::ptr::from_ref(&tmp_bo).cast_mut().cast();
        // Its texels keep all that the target can take.
        let between = match b.dst_format {
            VK_FMT_R8G8B8A8_SRGB => b.dst_format,
            other if !targets::is_simple(other) => other,
            _ => VK_FMT_R8G8B8A8_UNORM,
        };
        let to_tmp = abi::BlitDesc {
            src_bo: b.src_bo,
            src_offset: b.src_offset,
            src_width: b.src_width,
            src_height: b.src_height,
            src_stride: b.src_stride,
            src_format: b.src_format,
            dst_bo: tmp_handle,
            dst_offset: 0,
            dst_width: b.src_width,
            dst_height: b.src_height,
            dst_stride: tmp_stride,
            dst_format: between,
            src_rect: [0, 0, b.src_width as i32, b.src_height as i32],
            dst_rect: [0, 0, b.src_width as i32, b.src_height as i32],
            filter: 0,
            extra_rects: std::ptr::null(),
            extra_count: 0,
        };
        blit_inner(session, &to_tmp)?;
        let from_tmp = abi::BlitDesc {
            src_bo: tmp_handle,
            src_offset: 0,
            src_stride: tmp_stride,
            src_format: between,
            ..*b
        };
        blit_inner(session, &from_tmp)?;
        return Ok(());
    }
    let linear = b.filter & 1 == 1;
    let filter = if linear {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let writes = 15 & !(b.filter >> abi::BLIT_KEEPS) as u8;
    let state = RasterState {
        color_mask: writes,
        ..RasterState::default()
    };
    let sampler = Sampler {
        min: filter,
        mag: filter,
        mip: None,
        wrap: [Wrap::Clamp; 2],
    };
    let skey = SamplerKey {
        min: u8::from(linear),
        mag: u8::from(linear),
        mip: 0,
        wu: 2,
        wv: 2,
        ww: 2,
        compare: None,
        border: 0,
        min_lod: 0,
        max_lod: 0,
        bias: 0,
        more: 0,
        swizzle: [0, 1, 2, 3],
    };
    let prog = copy_uv_shader()?;
    let sw = b.src_width as f32;
    let sh = b.src_height as f32;
    let dw = b.dst_width as f32;
    let dh = b.dst_height as f32;
    let extra_rects: &[abi::BlitRect] = if b.extra_count > 0 {
        if b.extra_rects.is_null() || !b.extra_rects.is_aligned() || b.extra_count > 4096 {
            return Err(refused!());
        }
        // SAFETY: caller supplies `extra_count` valid `BlitRect` items.
        unsafe { std::slice::from_raw_parts(b.extra_rects, b.extra_count as usize) }
    } else {
        &[]
    };
    let full_direct = extra_rects.is_empty()
        && b.src_rect == [0, 0, b.src_width as i32, b.src_height as i32]
        && b.dst_rect == [0, 0, b.dst_width as i32, b.dst_height as i32];
    const FULL_TRI_PTS: [[[f32; 2]; 3]; 1] = [[[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]]];
    const FULL_TRI_UVS: [[[f32; 2]; 3]; 1] = [[[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]]];
    let mut pts_vec: Vec<[[f32; 2]; 3]> = Vec::new();
    let mut uvs_vec: Vec<[[f32; 2]; 3]> = Vec::new();
    let mut ux0 = i32::MAX;
    let mut uy0 = i32::MAX;
    let mut ux1 = i32::MIN;
    let mut uy1 = i32::MIN;
    let mut any_full = full_direct;
    type TriSlice<'a> = &'a [[[f32; 2]; 3]];
    let (pts, uvs): (TriSlice<'_>, TriSlice<'_>) = if full_direct {
        ux0 = 0;
        uy0 = 0;
        ux1 = b.dst_width as i32;
        uy1 = b.dst_height as i32;
        (&FULL_TRI_PTS, &FULL_TRI_UVS)
    } else {
        let n_rects = 1 + extra_rects.len();
        pts_vec.reserve(n_rects * 2);
        uvs_vec.reserve(n_rects * 2);
        let mut push_rect = |sr: [i32; 4], dr: [i32; 4]| {
            let u0 = sr[0] as f32 / sw;
            let v0 = sr[1] as f32 / sh;
            let u1 = sr[2] as f32 / sw;
            let v1 = sr[3] as f32 / sh;
            let x0 = dr[0] as f32 / dw * 2.0 - 1.0;
            let y0 = dr[1] as f32 / dh * 2.0 - 1.0;
            let x1 = dr[2] as f32 / dw * 2.0 - 1.0;
            let y1 = dr[3] as f32 / dh * 2.0 - 1.0;
            pts_vec.push([[x0, y0], [x1, y0], [x0, y1]]);
            pts_vec.push([[x1, y0], [x1, y1], [x0, y1]]);
            uvs_vec.push([[u0, v0], [u1, v0], [u0, v1]]);
            uvs_vec.push([[u1, v0], [u1, v1], [u0, v1]]);
            let rx0 = dr[0].min(dr[2]);
            let ry0 = dr[1].min(dr[3]);
            let rx1 = dr[0].max(dr[2]);
            let ry1 = dr[1].max(dr[3]);
            ux0 = ux0.min(rx0);
            uy0 = uy0.min(ry0);
            ux1 = ux1.max(rx1);
            uy1 = uy1.max(ry1);
            if rx0 <= 0 && ry0 <= 0 && rx1 >= b.dst_width as i32 && ry1 >= b.dst_height as i32 {
                any_full = true;
            }
        };
        push_rect(b.src_rect, b.dst_rect);
        for er in extra_rects {
            push_rect(er.src_rect, er.dst_rect);
        }
        (&pts_vec, &uvs_vec)
    };
    // What the target has shines through otherwise.
    let any_full = any_full && writes == 15;
    let dst_size = [b.dst_width, b.dst_height];
    dst_bo.set_target_format(vk_target_format(b.dst_format));
    let target = ColorAttachment {
        buffer: dst_bo,
        size: dst_size,
        stride: b.dst_stride,
        bgra: targets::blue_first(b.dst_format),
    };

    let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
    st.flush_pending_work(session)?;
    let src_off_u32 = u32::try_from(b.src_offset).map_err(|_| refused!())?;
    let rt_key = RtViewKey {
        bo_gen: src_bo.generation(),
        offset: src_off_u32,
        width: b.src_width,
        height: b.src_height,
        stride: b.src_stride,
        mip_count: 1,
        view_type: abi::VIEW_TYPE_2D,
        layer_count: 1,
        layer_stride: 0,
        format: b.src_format,
        layout: src_bo.storage_layout(),
        sampler: skey,
    };
    let view = if st.rt_view_cache.contains_key(&rt_key) {
        let tick = st.next_tick();
        let e = st.rt_view_cache.get_mut(&rt_key).unwrap();
        e.last_used = tick;
        e.view.clone()
    } else {
        let size = [b.src_width, b.src_height];
        // Images of one allocation are rows of texels, and so are all in formats that
        // no pass can draw to.
        let plane = textures::words_of_plane(b.src_format, src_bo.is_afbc());
        let plane = plane.filter(|_| !same_bo_disjoint);
        let v = match plane {
            Some(plane) => session.device.sample_linear_with_sampler(
                src_bo,
                src_off_u32,
                size,
                b.src_stride,
                plane,
                sampler,
            )?,
            None => {
                let format = textures::words_of_texels(b.src_format);
                let (format, srgb) = format.ok_or_else(|| unsupported!())?;
                let level = g31_linux::LinearMip {
                    offset: src_off_u32,
                    row_pitch: b.src_stride,
                };
                let params = SamplerParams::default();
                session
                    .device
                    .sample_mips(src_bo, size, &[level], format, srgb, sampler, params)?
            }
        };
        st.insert_rt_view(rt_key, v.clone());
        v
    };
    st.throttle()?;
    st.wait_pending_transfer(src_bo.mapping().reservation)?;
    st.wait_pending_transfer(dst_bo.mapping().reservation)?;
    let old_writes = st.active_writes.len();
    if let Err(e) = st.ensure_write(dst_bo, true) {
        st.rollback_new_writes(old_writes);
        return Err(e);
    }
    st.try_hold_rt(src_bo);
    let src_res = src_bo.mapping().reservation;
    let dst_res = dst_bo.mapping().reservation;
    let result = (|| {
        let simple = targets::is_simple(b.dst_format);
        let tiles = preload::tile_bounds(dst_size, [ux0, uy0, ux1, uy1]);
        // The draws replace colors, and discard none. Nobody has to read the texels that they
        // overwrite.
        let around = match simple && !any_full {
            true if writes == 15 => {
                preload::Geometry::new(dst_size, tiles, b.dst_rect, extra_rects)
            }
            true => preload::Geometry::new(dst_size, tiles, [0; 4], &[]),
            false => preload::Geometry::default(),
        };
        let blit = targets::Blit {
            device: &session.pooled_fpk,
            view: &view,
            color: MrtColor {
                target,
                opaque: false,
                format: vk_target_format(b.dst_format),
                offset: b.dst_offset,
                load: match simple || any_full {
                    true => ColorLoad::Clear(ClearColor::default()),
                    false => ColorLoad::Keep,
                },
            },
            tiles,
            waits: &st.last_of([src_res, dst_res]),
            writes: &st.active_writes,
        };
        if !simple {
            let first = abi::BlitRect {
                src_rect: b.src_rect,
                dst_rect: b.dst_rect,
            };
            let rects = [&[first], extra_rects].concat();
            return blit.run(pts, uvs, &rects, [b.src_width, b.src_height]);
        }
        let main = targets::triangles(prog, &view, state, pts, uvs);
        if around.points.is_empty() {
            return blit.submit(&[main]);
        }
        let offset = u32::try_from(b.dst_offset).map_err(|_| refused!())?;
        let old = target.load_view(&session.device, offset)?;
        let state = RasterState::default();
        let program = color_preload_program()?;
        let others = targets::triangles(program, &old, state, &around.points, &around.uv);
        blit.submit(&[others, main])
    })();
    match result {
        Ok(fence) => {
            st.record_rw_fence(fence, &[src_res], &[dst_res]);
            Ok(())
        }
        Err(e) => {
            st.rollback_new_writes(old_writes);
            Err(e)
        }
    }
}

fn copy_image_buffer_inner(session: &VkSession, c: &abi::ImageBufferCopy) -> io::Result<()> {
    if c.buffer_bo.is_null() || c.image_bo.is_null() || c.width == 0 || c.height == 0 || c.bpp == 0
    {
        return Err(refused!());
    }
    let buf_bo = unsafe { &*c.buffer_bo.cast::<Buffer>() };
    let img_bo = unsafe { &*c.image_bo.cast::<Buffer>() };
    let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
    if c.upload == 0 {
        st.buffers_changed();
    } else {
        st.depth_uniform.remove(&img_bo.mapping().reservation);
    }
    let row_bytes = (c.width as usize) * (c.bpp as usize);
    let h = c.height as usize;
    let bp = c.buffer_row_pitch as usize;
    let ip = c.image_row_pitch as usize;
    let buf_res = buf_bo.mapping().reservation;
    let img_res = img_bo.mapping().reservation;
    let linear_upload = c.upload != 0 && !img_bo.is_afbc();
    let buf_owned_active = st.active_writes.iter().any(|w| w.owns(buf_bo));
    let owned_active = buf_owned_active || st.active_writes.iter().any(|w| w.owns(img_bo));
    let total = (row_bytes * h) as u64;
    let dst_off = c.image_offset + u64::from(c.y) * ip as u64 + u64::from(c.x) * c.bpp as u64;
    // Depths and stencils come apart, and each of them leaves the other as it is.
    let packs_depth = c.format == VK_FMT_D24_UNORM_S8_UINT;
    let half = c.upload != 0 && packs_depth;
    // The CPU is quicker with little, unless it has to wait for the image. The
    // pitches do not matter for a single row.
    let by_gpu = linear_upload
        && !half
        && (h == 1 || (bp == row_bytes && ip == row_bytes))
        && (total >= 4096
            || st
                .last_fence
                .get(&img_res)
                .is_some_and(|f| f.status() == Status::Active))
        && buf_bo.handle() != img_bo.handle();
    // Coalesce consecutive 4-byte-aligned linear uploads into a single JS1 transfer ioctl.
    if by_gpu
        && !buf_owned_active
        && (c.buffer_offset | dst_off | total).is_multiple_of(4)
        && !cfg!(debug_assertions)
        && std::env::var_os("G31_STRICT_AUDIT").is_none()
    {
        let sh = buf_bo.handle();
        let dh = img_bo.handle();
        st.settle_asked(session)?;
        st.flush_pending_mips_if_touched(&session.pooled, &[sh, dh])?;
        let conflict = st.pending_copies.len() >= 16
            || st
                .pending_copies
                .iter()
                .any(|p| p.dst.handle() == sh || p.dst.handle() == dh || p.src.handle() == dh);
        if conflict {
            st.flush_pending_copies(&session.pooled)?;
        }
        st.pending_copies.push(PendingCopy {
            src: buf_bo.clone(),
            src_offset: c.buffer_offset,
            dst: img_bo.clone(),
            dst_offset: dst_off,
            bytes: total,
        });
        return Ok(());
    }
    st.flush_pending_work(session)?;
    // GPU-pipelined contiguous buffer-to-linear-image upload via JS1 compute transfer:
    // avoids CPU stall (`f.wait`) AND avoids slow CPU reads from uncached WC staging memory.
    if by_gpu && !owned_active {
        if st.inflight.len() >= MAX_INFLIGHT {
            st.poll_completed()?;
        }
        let mut wait_fences: Vec<Fence> = Vec::with_capacity(4);
        st.collect_waits(&[buf_res], &[img_res], &mut wait_fences);
        let wait_refs_vec: Vec<&Fence> = wait_fences.iter().collect();
        let wait_refs: &[&Fence] = &wait_refs_vec;
        if let Ok(fence) = session.pooled.transfer_buffer(
            g31_linux::BufferTransfer::Copy {
                buffer: buf_bo,
                offset: c.buffer_offset,
            },
            img_bo,
            dst_off,
            total,
            wait_refs,
        ) {
            st.pending_transfers.push((img_res, fence.clone()));
            st.record_rw_fence(fence, &[buf_res], &[img_res]);
            return Ok(());
        }
    }
    if !img_bo.is_afbc() && !half && !(c.upload == 0 && c.bpp == 1 && packs_depth) {
        drop(st);
        return transfers::copy_rows(session, c, buf_bo, img_bo);
    }
    if c.bpp == 4 && !(c.upload == 0 && packs_depth) {
        drop(st);
        return transfers::copy_packed(session, c, buf_bo);
    }
    // The CPU writes to the buffer or reads it. Passes that read it in place leave no record.
    st.drain_all()?;
    if c.upload != 0 {
        // Only the stencil. The depths stay as they are.
        if !half || c.bpp != 1 {
            return Err(unsupported!());
        }
        let size = [c.width, c.height];
        let (plane, pitch) = st.blit_tmp_target(&session.device, size)?;
        let mut words = vec![0; 4 * row_bytes];
        for y in 0..h {
            let row = st.read_scratch(buf_bo, c.buffer_offset + (y * bp) as u64, row_bytes)?;
            for (word, &stencil) in words.as_chunks_mut::<4>().0.iter_mut().zip(row) {
                word[3] = stencil;
            }
            plane.write(y as u64 * u64::from(pitch), &words)?;
        }
        drop(st);
        transfers::blit_packed(session, c, (&plane, 0, pitch), 0b0111)
    } else {
        // Depths of a compressed image, or the last byte of each texel, which is the stencil.
        let part = [c.x, c.y, c.width, c.height];
        let (texels, pitch) = if img_bo.is_afbc() {
            let pooled = session.device.with_batch_pool(&session.pool);
            let source = ColorAttachment {
                buffer: img_bo,
                size: [c.image_width, c.image_height],
                stride: c.image_row_pitch,
                bgra: false,
            };
            pooled.linearize_rect(source, c.image_offset as u32, part)?
        } else {
            let at = c.image_offset + u64::from(c.y) * ip as u64 + 4 * u64::from(c.x);
            let bytes = (h - 1) * ip + 4 * c.width as usize;
            let texels = st.read_scratch(img_bo, at, bytes)?.to_vec();
            (texels, c.image_row_pitch)
        };
        for y in 0..h {
            let row = &texels[y * pitch as usize..][..4 * c.width as usize];
            let to = c.buffer_offset + (y * bp) as u64;
            if c.bpp == 4 {
                buf_bo.write(to, row)?;
            } else {
                let stencils: Vec<u8> = row.as_chunks::<4>().0.iter().map(|t| t[3]).collect();
                buf_bo.write(to, &stencils)?;
            }
        }
        Ok(())
    }
}

pub(super) unsafe extern "C" fn compile_vk(
    vs: *const u32,
    vwords: usize,
    ventry: *const c_char,
    fs: *const u32,
    fwords: usize,
    fentry: *const c_char,
) -> Handle {
    if vs.is_null()
        || fs.is_null()
        || !vs.is_aligned()
        || !fs.is_aligned()
        || !(5..=65536).contains(&vwords)
        || !(5..=65536).contains(&fwords)
        || ventry.is_null()
        || fentry.is_null()
    {
        return null_mut();
    }
    let (Ok(vertex), Ok(fragment)) = (unsafe {
        (
            CStr::from_ptr(ventry).to_str(),
            CStr::from_ptr(fentry).to_str(),
        )
    }) else {
        return null_mut();
    };
    let vs = unsafe { std::slice::from_raw_parts(vs, vwords) };
    let fs = unsafe { std::slice::from_raw_parts(fs, fwords) };
    let Ok(inner) = link_spirv_general(vs, vertex, fs, fragment) else {
        return null_mut();
    };
    let mut ubos: Vec<UboUse> = Vec::new();
    let mut push = Vec::new();
    for c in &inner.uniform_copies {
        let place = (c.set, c.binding);
        let mut bytes = (c.src_word as usize + c.words as usize) * 4;
        if c.set == PUSH_SET {
            push.push(*c);
            bytes = 0;
        }
        match ubos.iter_mut().find(|ubo| ubo.place == place) {
            Some(ubo) => ubo.bytes = ubo.bytes.max(bytes),
            None => ubos.push(UboUse { place, bytes }),
        }
    }
    if ubos.len() > abi::MAX_UBOS || inner.samplers.len() > abi::MAX_SAMPLERS {
        return null_mut();
    }
    let mut input_mask = 0u32;
    for &(loc, _, _, _) in &inner.inputs {
        if loc < 32 {
            input_mask |= 1u32 << loc;
        }
    }
    allocate(VkProgram {
        inner,
        ubos,
        push,
        input_mask,
    })
    .cast()
}

pub(super) unsafe extern "C" fn vk_program_buffers(
    program: Handle,
    out: *mut abi::ProgramBuffers,
) -> bool {
    if program.is_null() || !program.cast::<VkProgram>().is_aligned() {
        return false;
    }
    // SAFETY: the caller keeps the program.
    let own = unsafe { &(*program.cast::<VkProgram>()).inner.buffers };
    let mut all = abi::ProgramBuffers {
        count: own.len() as u32,
        buffers: [abi::KernelBuffer::default(); abi::MAX_KERNEL_BUFFERS],
    };
    if out.is_null() || !out.is_aligned() || own.len() > all.buffers.len() {
        return false;
    }
    for (to, from) in all.buffers.iter_mut().zip(own) {
        *to = abi::KernelBuffer {
            set: from.set,
            binding: from.binding,
            uniform: from.uniform.into(),
            changed: 0,
        };
    }
    // SAFETY: there is room for one.
    unsafe { out.write(all) };
    true
}

pub(super) unsafe extern "C" fn destroy_vk_program(program: Handle) {
    unsafe { release(program.cast::<VkProgram>()) }
}

fn sampler_binding(s: &SpirvSampler) -> abi::SamplerBinding {
    let kind = match s.kind {
        SamplerKind::Tex2DMS if s.input_attachment.is_some() => abi::KIND_INPUT_SAMPLES,
        _ if s.input_attachment.is_some() => abi::KIND_INPUT_ATTACHMENT,
        SamplerKind::Tex2D => 0,
        SamplerKind::Tex2DArray => 1,
        SamplerKind::Cube => 2,
        SamplerKind::Tex3D => 3,
        SamplerKind::Tex2DShadow => 4,
        SamplerKind::Tex2DArrayShadow => 6,
        SamplerKind::CubeShadow => 7,
        SamplerKind::Buffer => abi::KIND_TEXEL_BUFFER,
        SamplerKind::Tex2DMS => abi::KIND_SAMPLES,
        SamplerKind::Tex2DMSArray => abi::KIND_SAMPLES_ARRAY,
        SamplerKind::CubeArray => abi::KIND_CUBE_ARRAY,
        SamplerKind::CubeArrayShadow => abi::KIND_CUBE_ARRAY_SHADOW,
    };
    abi::SamplerBinding {
        img_set: s.img_set,
        img_binding: s.img_binding,
        smp_set: s.smp_set,
        smp_binding: s.input_attachment.unwrap_or(s.smp_binding),
        has_sampler: u32::from(s.has_sampler),
        kind,
    }
}

pub(super) unsafe extern "C" fn program_vk_info(
    program: Handle,
    out: *mut abi::ProgramInfo,
) -> bool {
    if program.is_null()
        || !program.cast::<VkProgram>().is_aligned()
        || out.is_null()
        || !out.is_aligned()
    {
        return false;
    }
    let p = unsafe { &*program.cast::<VkProgram>() };
    let mut info = abi::ProgramInfo {
        output_mask: u32::from(p.inner.program.output_mask()),
        input_mask: p.input_mask,
        sampler_count: p.inner.samplers.len() as u32,
        ubo_count: p.ubos.len() as u32,
        ..Default::default()
    };
    for (to, from) in info.samplers.iter_mut().zip(&p.inner.samplers) {
        *to = sampler_binding(from);
    }
    for (to, ubo) in info.ubos.iter_mut().zip(&p.ubos) {
        let (set, binding) = ubo.place;
        *to = abi::UboBinding { set, binding };
    }
    unsafe { out.write(info) };
    true
}

pub(super) unsafe extern "C" fn create_vk_session(device: Handle) -> Handle {
    if device.is_null() || !device.cast::<Device>().is_aligned() {
        return null_mut();
    }
    let dev = unsafe { &*device.cast::<Device>() }.clone();
    let pool = BatchPool::with_retained_heaps()
        .with_sparse_upload()
        .with_fast_cache();
    let pooled = dev.with_batch_pool(&pool);
    let pooled_fpk = dev.with_forward_pixel_kill().with_batch_pool(&pool);
    let pooled_fpk = pooled_fpk.with_helpers();
    allocate(VkSession {
        device: dev,
        pool,
        pooled,
        pooled_fpk,
        budget: Arc::new(AtomicUsize::new(0)),
        state: Mutex::new(SessionState {
            inflight: VecDeque::with_capacity(MAX_INFLIGHT),
            active_writes: Vec::new(),
            active_write_dirty: Vec::new(),
            last_fence: FastMap::with_capacity_and_hasher(32, Default::default()),
            pending_transfers: Vec::new(),
            kernels: Vec::new(),
            nothing: None,
            pending_mips: Vec::new(),
            pending_copies: Vec::new(),
            staged: Vec::new(),
            asked: Vec::new(),
            marked: Vec::new(),
            depth_uniform: HashMap::new(),
            blit_tmp: Vec::new(),
            cache_tick: 0,
            tex_cache: FastMap::with_capacity_and_hasher(TEX_CACHE_CAP, Default::default()),
            tex_base_cache: FastMap::with_capacity_and_hasher(TEX_CACHE_CAP, Default::default()),
            multi_tex_cache: Vec::new(),
            multi_view_cache: Vec::with_capacity(64),
            settling: textures::Settling::default(),
            smaller: FastMap::default(),
            rt_view_cache: FastMap::with_capacity_and_hasher(RT_VIEW_CACHE_CAP, Default::default()),
            direct_mesh_cache: Recent::new(DIRECT_MESH_CACHE_CAP),
            mesh_cache: Recent::new(MESH_CACHE_CAP),
            mesh_seen: VecDeque::with_capacity(MESH_CACHE_CAP),
            buffer_changes: 0,
            uniform_blocks: UniformBlocks::default(),
            numbers: None,
            assembled: [const { None }; 3],
            scratch: Vec::new(),
            clear_words: None,
        }),
    })
    .cast()
}

pub(super) unsafe extern "C" fn destroy_vk_session(session: Handle) {
    unsafe { release(session.cast::<VkSession>()) }
}

pub(super) unsafe extern "C" fn collect_vk_passes(session: Handle, begin: bool) -> i32 {
    if session.is_null() || !session.cast::<VkSession>().is_aligned() {
        return -1;
    }
    // SAFETY: the caller keeps its session alive.
    let s = unsafe { &*session.cast::<VkSession>() };
    if begin {
        s.pooled.collect_passes();
        return s.health();
    }
    s.outcome("a chain of render passes", s.pooled.submit_collected())
}

pub(super) unsafe extern "C" fn wait_vk_session(session: Handle) -> i32 {
    if session.is_null() || !session.cast::<VkSession>().is_aligned() {
        return -1;
    }
    let s = unsafe { &*session.cast::<VkSession>() };
    let mut st = s.state.lock().unwrap_or_else(|e| e.into_inner());
    // Transfers and compute jobs follow.
    st.buffers_changed();
    let flushed = st.flush_but_asked(s);
    let mut drained = st.drain_all();
    // The CPU can make these now, if nobody else uses their buffers.
    let flushed = flushed.and(st.settle_asked(s));
    if !st.inflight.is_empty() {
        drained = drained.and(st.drain_all());
    }
    drop(st);
    s.outcome("a copy", flushed);
    s.outcome("part of a render pass", drained)
}

pub(super) unsafe extern "C" fn blit_vk_image(session: Handle, blit: *const abi::BlitDesc) -> i32 {
    if session.is_null()
        || !session.cast::<VkSession>().is_aligned()
        || blit.is_null()
        || !blit.is_aligned()
    {
        return -1;
    }
    let s = unsafe { &*session.cast::<VkSession>() };
    let b = unsafe { &*blit };
    s.outcome("a blit", s.attempt(|_| blit_inner(s, b)))
}

pub(super) unsafe extern "C" fn copy_vk_image_buffer(
    session: Handle,
    copy: *const abi::ImageBufferCopy,
) -> i32 {
    if session.is_null()
        || !session.cast::<VkSession>().is_aligned()
        || copy.is_null()
        || !copy.is_aligned()
    {
        return -1;
    }
    let s = unsafe { &*session.cast::<VkSession>() };
    let c = unsafe { &*copy };
    s.outcome(
        "a copy between an image and a buffer",
        s.attempt(|_| copy_image_buffer_inner(s, c)),
    )
}

pub(super) unsafe extern "C" fn afbc_bytes(width: u32, height: u32) -> u32 {
    afbc_tiled_layout([width, height], 4).map_or(0, |l| l.total_bytes)
}

pub(super) unsafe extern "C" fn mark_image_afbc(
    bo: Handle,
    width: u32,
    height: u32,
    depth: u32,
) -> i32 {
    if bo.is_null() || !bo.cast::<Buffer>().is_aligned() {
        return -1;
    }
    let Ok(layout) = afbc_tiled_layout([width, height], 4) else {
        return -1;
    };
    let buf = unsafe { &*bo.cast::<Buffer>() };
    if !buf.owner_device().info().has_afbc() || buf.size() < u64::from(layout.total_bytes) {
        return -1;
    }
    buf.set_storage_layout(if depth != 0 {
        StorageLayout::AfbcDepth
    } else {
        StorageLayout::AfbcColor
    });
    0
}

pub(super) unsafe extern "C" fn compressed_depths(width: u32, height: u32, texel: u32) -> u32 {
    afbc_tiled_layout([width, height], texel).map_or(0, |layout| layout.total_bytes)
}

pub(super) unsafe extern "C" fn mark_compressed_depths(
    bo: Handle,
    width: u32,
    height: u32,
    texel: u32,
) -> bool {
    if bo.is_null() || !bo.cast::<Buffer>().is_aligned() {
        return false;
    }
    let Ok(layout) = afbc_tiled_layout([width, height], texel) else {
        return false;
    };
    // SAFETY: the caller keeps the buffer for this call.
    let buffer = unsafe { &*bo.cast::<Buffer>() };
    let fits =
        buffer.owner_device().info().has_afbc() && u64::from(layout.total_bytes) <= buffer.size();
    if fits {
        buffer.set_storage_layout(StorageLayout::AfbcDepth);
    }
    fits
}

pub(super) unsafe extern "C" fn image_to_rows(session: Handle, image: *const abi::Rows) -> i32 {
    // SAFETY: the caller keeps the description and the buffer for this call.
    let Some(image) = (unsafe { image.as_ref() }) else {
        return -1;
    };
    if image.bo.is_null() || !image.bo.cast::<Buffer>().is_aligned() {
        return -1;
    }
    let buffer = unsafe { &*image.bo.cast::<Buffer>() };
    if session.is_null() {
        buffer.set_storage_layout(StorageLayout::Linear);
        return 0;
    }
    // SAFETY: a handle of this table, which the caller keeps.
    let s = unsafe { &*session.cast::<VkSession>() };
    s.outcome(
        "an image without compression",
        s.attempt(|_| rows_inner(s, buffer, image)),
    )
}

/// Copy a compressed image somewhere else, and back as rows of texels.
fn rows_inner(session: &VkSession, buffer: &Buffer, image: &abi::Rows) -> io::Result<()> {
    if !buffer.is_afbc() {
        return Ok(());
    }
    let size = [image.width, image.height];
    let (between, stride) = {
        let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
        st.blit_tmp_target(&session.device, size)?
    };
    let whole = [0, 0, size[0] as i32, size[1] as i32];
    // No pass has these depths as its colors, but numbers that are just the same.
    let between_format = match image.format {
        VK_FMT_D16_UNORM => VK_FMT_R16_UNORM,
        VK_FMT_D32_SFLOAT => VK_FMT_R32_SFLOAT,
        other => other,
    };
    let there = abi::BlitDesc {
        src_bo: image.bo,
        src_offset: 0,
        src_width: size[0],
        src_height: size[1],
        src_stride: image.stride,
        src_format: image.format,
        dst_bo: std::ptr::from_ref(&between).cast_mut().cast(),
        dst_offset: 0,
        dst_width: size[0],
        dst_height: size[1],
        dst_stride: stride,
        dst_format: between_format,
        src_rect: whole,
        dst_rect: whole,
        filter: 0,
        extra_rects: std::ptr::null(),
        extra_count: 0,
    };
    blit_inner(session, &there)?;
    buffer.set_storage_layout(StorageLayout::Linear);
    let back = abi::BlitDesc {
        src_bo: there.dst_bo,
        src_stride: stride,
        src_format: between_format,
        dst_bo: image.bo,
        dst_stride: image.stride,
        ..there
    };
    blit_inner(session, &back)
}

#[test]
fn strips_and_fans_become_triangles_with_the_same_first_vertex() {
    // As the specification lists them.
    let strip = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4]];
    let fan = [[1, 2, 0], [2, 3, 0], [3, 4, 0], [4, 5, 0]];
    for i in 0..4 {
        assert_eq!(assembled(4, i), strip[usize::from(i)]);
        assert_eq!(assembled(5, i), fan[usize::from(i)]);
        assert_eq!(assembled(2, i)[..2], [i, i + 1]);
    }
}

#[test]
fn reads_past_the_end_of_a_vertex_buffer_give_zeros() {
    let words = [9.0f32, 1.0, 2.0, 9.0, 3.0, 4.0, 9.0, 5.0];
    let elements = Elements {
        stride: 12,
        bytes: InlineBuf::Heap(words.iter().flat_map(|v| v.to_le_bytes()).collect()),
        start: 0,
        whole: false,
    };
    let field = Field {
        vb: 0,
        format: VK_FMT_R32G32_SFLOAT,
        offset: 4,
        bytes: 8,
        int: false,
    };
    assert_eq!(floats(elements.get(0, &field)), [1.0, 2.0, 0.0, 1.0]);
    assert_eq!(floats(elements.get(1, &field)), [3.0, 4.0, 0.0, 1.0]);
    // The last element starts in the buffer, the next one behind it.
    assert_eq!(elements.get(2, &field), [0; 16]);
    assert_eq!(elements.get(9, &field), [0; 16]);
    assert_eq!(floats(vertex_number(70_000)), [70_000.0, 0.0, 0.0, 1.0]);
}

#[test]
fn instance_data_starts_at_the_first_instance() {
    // SAFETY: DrawDesc consists of integers, floats and raw pointers.
    let mut draw: abi::DrawDesc = unsafe { std::mem::zeroed() };
    draw.first_instance = 5;
    for (instances, divisor, count) in [(1, 1, 1), (4, 1, 4), (4, 2, 2), (5, 2, 3), (4, 9, 1)] {
        draw.instances = instances;
        assert_eq!(instance_elements(&draw, divisor), (5, count));
    }
}

#[test]
fn ordinary_indices_keep_tail_offsets_and_restart_semantics() {
    // SAFETY: DrawDesc consists exclusively of integer, float and raw pointer
    // fields. The index assembler only reads scalar fields of this fixture.
    let mut draw: abi::DrawDesc = unsafe { std::mem::zeroed() };
    draw.topology = 3;
    for width in [2, 4] {
        draw.index_width = width;
        let vals = [6u32, 4, 5, 4, 6, 7, 0, 1];
        let bytes: Vec<_> = vals
            .iter()
            .flat_map(|v| v.to_le_bytes().into_iter().take(width as usize))
            .collect();
        for count in 0..=8 {
            draw.count = count;
            draw.vertex_offset = -4;
            let result = read_primitives(&draw, draw.count, Some(&bytes)).unwrap();
            let n = count as usize / 3 * 3;
            assert_eq!(result.0, &[2, 0, 1, 0, 2, 3][..n]);
            assert_eq!(result.1, result.0.iter().copied().max().unwrap_or(0));
            draw.primitive_restart = 1;
            assert_eq!(
                read_primitives(&draw, draw.count, Some(&bytes)).unwrap(),
                result
            );
            draw.primitive_restart = 0;
        }
        assert!(read_primitives(&draw, draw.count, Some(&bytes[..bytes.len() - 1])).is_err());
        // Vertex numbers wrap around, as in the index 4 here.
        draw.vertex_offset = -5;
        assert_eq!(
            read_primitives(&draw, draw.count, Some(&bytes)).unwrap(),
            (vec![1, u32::MAX, 0, u32::MAX, 1, 2], u32::MAX)
        );
        draw.first = 2;
        assert_eq!(
            read_primitives(&draw, draw.count, None).unwrap(),
            (vec![2, 3, 4, 5, 6, 7], 7)
        );
    }
    draw.count = 3;
    draw.vertex_offset = 1;
    assert_eq!(
        read_primitives(&draw, draw.count, Some(&[255; 12])).unwrap(),
        (vec![0; 3], 0)
    );
    draw.vertex_offset = 0;
    draw.index_width = 2;
    assert_eq!(
        read_primitives(&draw, draw.count, Some(&[255; 6])).unwrap(),
        (vec![65535; 3], 65535)
    );
    draw.primitive_restart = 1;
    assert_eq!(
        read_primitives(&draw, draw.count, Some(&[255; 6])).unwrap(),
        (vec![], 0)
    );
    draw.topology = 4;
    draw.count = 4;
    assert_eq!(
        read_primitives(&draw, draw.count, Some(&[0, 0, 1, 0, 2, 0, 3, 0])).unwrap(),
        (vec![0, 1, 2, 1, 3, 2], 3)
    );
    // TRIANGLE_FAN (topology = 5) with primitive restart.
    draw.topology = 5;
    draw.primitive_restart = 1;
    let fan: Vec<u8> = [0u16, 1, 2, 3, 0xFFFF, 4, 5, 6]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    draw.count = 8;
    assert_eq!(
        read_primitives(&draw, draw.count, Some(&fan)).unwrap(),
        (vec![1, 2, 0, 2, 3, 0, 5, 6, 4], 6)
    );
    // POINT_LIST (0), LINE_LIST (1), LINE_STRIP (2).
    draw.primitive_restart = 0;
    draw.topology = 0;
    draw.count = 2;
    assert_eq!(
        read_primitives(&draw, draw.count, Some(&[1, 0, 3, 0])).unwrap(),
        (vec![1, 3], 3)
    );
    draw.topology = 1;
    draw.count = 4;
    assert_eq!(
        read_primitives(&draw, draw.count, Some(&[0, 0, 1, 0, 2, 0, 3, 0])).unwrap(),
        (vec![0, 1, 2, 3], 3)
    );
    draw.topology = 2;
    draw.count = 3;
    assert_eq!(
        read_primitives(&draw, draw.count, Some(&[0, 0, 1, 0, 2, 0])).unwrap(),
        (vec![0, 1, 1, 2], 2)
    );
}

#[cfg(test)]
mod table_tests {
    use std::ptr;

    #[test]
    fn four_sample_callback_requires_the_complete_prefix_and_preserves_single_sample_abi() {
        let mut old = unsafe { ptr::read(&crate::TABLE) };
        let current = unsafe { old.graphics_vk_msaa().unwrap() };
        let tile = unsafe { old.graphics_vk_tile_resolve().unwrap() };
        assert!(ptr::eq(&tile.base, current));
        assert!(ptr::eq(&current.base, unsafe {
            old.graphics_vk().unwrap()
        }));
        old.header.features &= !g31_abi::GRAPHICS_VK_TILE_RESOLVE;
        assert!(unsafe { old.graphics_vk_tile_resolve() }.is_none());
        assert!(unsafe { old.graphics_vk_msaa() }.is_some());
        old.header.features |= g31_abi::GRAPHICS_VK_TILE_RESOLVE;
        old.header.features &= !g31_abi::GRAPHICS_VK_MSAA;
        assert!(unsafe { old.graphics_vk_tile_resolve() }.is_none());
        assert!(unsafe { old.graphics_vk_msaa() }.is_none());
        assert!(unsafe { old.graphics_vk() }.is_some());
        old.header.features |= g31_abi::GRAPHICS_VK_MSAA;
        old.header.features &= !g31_abi::GRAPHICS_VK;
        assert!(unsafe { old.graphics_vk_msaa() }.is_none());
    }

    #[test]
    fn marks_require_the_complete_table() {
        // SAFETY: TABLE owns its immutable function pointers for process life.
        unsafe {
            let mut root = ptr::read(&crate::TABLE);
            let marks = root.graphics_vk_mark().unwrap();
            assert!(ptr::eq(
                &marks.base,
                root.graphics_vk_depth_clear().unwrap()
            ));
            extern "C" fn never(_: *mut std::ffi::c_void) {
                panic!("no mark to announce");
            }
            assert!((marks.mark_vk_session)(ptr::null_mut()).is_null());
            assert_eq!(
                (marks.poll_vk_mark)(ptr::null_mut(), ptr::null_mut(), never, ptr::null_mut()),
                -1
            );
            (marks.destroy_vk_mark)(ptr::null_mut());
            for feature in [
                g31_abi::GRAPHICS_VK_MARK,
                g31_abi::GRAPHICS_VK_DEPTH_CLEAR,
                g31_abi::GRAPHICS_VK,
            ] {
                root.header.features &= !feature;
                assert!(root.graphics_vk_mark().is_none());
                root.header.features |= feature;
            }
        }
    }

    #[test]
    fn ordered_depth_clears_require_the_complete_table() {
        // SAFETY: TABLE owns its immutable function pointers for process life.
        unsafe {
            let mut root = ptr::read(&crate::TABLE);
            let tail = root.graphics_vk_depth_clear().unwrap();
            assert!(ptr::eq(
                &tail.base,
                root.graphics_vk_tile_resolve().unwrap()
            ));
            for feature in [
                g31_abi::GRAPHICS_VK_DEPTH_CLEAR,
                g31_abi::GRAPHICS_VK_D16,
                g31_abi::GRAPHICS_VK_DEPTH_ONLY,
                g31_abi::GRAPHICS_VK_VOLUME,
                g31_abi::GRAPHICS_VK_TILE_RESOLVE,
                g31_abi::GRAPHICS_VK_MSAA,
                g31_abi::GRAPHICS_VK,
            ] {
                root.header.features &= !feature;
                assert!(root.graphics_vk_depth_clear().is_none());
                root.header.features |= feature;
            }
        }
    }
}

#[cfg(test)]
mod texture_tests {
    use super::*;

    #[test]
    fn vk_attr_matrix_covers_sfloat_sscaled_unorm_and_packed_formats() {
        use g31_linux::RawAttrFmt as F;
        assert_eq!(
            vk_attr_to_raw_fmt(VK_FMT_R16G16B16A16_SFLOAT, false),
            Some(F::F16_4)
        );
        assert_eq!(
            vk_attr_to_raw_fmt(VK_FMT_R16G16B16A16_SSCALED, false),
            Some(F::I16S4)
        );
        assert_eq!(vk_attr_to_raw_fmt(VK_FMT_R8G8_UNORM, false), Some(F::U8N2));
        assert_eq!(
            vk_attr_to_raw_fmt(VK_FMT_R8G8B8_USCALED, false),
            Some(F::U8S3)
        );
        assert_eq!(
            vk_attr_to_raw_fmt(VK_FMT_A2B10G10R10_UNORM_PACK32, false),
            Some(F::Rgb10A2Unorm)
        );
        assert_eq!(
            vk_attr_to_raw_fmt(VK_FMT_A2B10G10R10_UINT_PACK32, true),
            Some(F::Rgb10A2Uint)
        );
        assert_eq!(attr_size(VK_FMT_R16G16B16A16_SSCALED).unwrap(), 8);
        assert_eq!(attr_size(VK_FMT_R8G8B8_UNORM).unwrap(), 3);
        assert_eq!(attr_size(VK_FMT_R16G16B16_SFLOAT).unwrap(), 6);

        let sscaled = [-10i16, 20, -30, 40]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect::<Vec<_>>();
        let decoded = decode_attr_bytes(VK_FMT_R16G16B16A16_SSCALED, &sscaled, false);
        let vals: [f32; 4] = std::array::from_fn(|i| {
            f32::from_le_bytes(decoded[i * 4..i * 4 + 4].try_into().unwrap())
        });
        assert_eq!(vals, [-10.0, 20.0, -30.0, 40.0]);
        let rg8 = decode_attr_bytes(VK_FMT_R8G8_UNORM, &[0, 255], false);
        let rg8_f: [f32; 4] =
            std::array::from_fn(|i| f32::from_le_bytes(rg8[i * 4..i * 4 + 4].try_into().unwrap()));
        assert_eq!(rg8_f, [0.0, 1.0, 0.0, 1.0]);
    }
}
