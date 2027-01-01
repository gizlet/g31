//! General Vulkan graphics fast path backed by `g31-compiler`'s SPIR-V -> GLSL
//! ES 3.00 optimizing frontend and `g31-linux`'s pooled/chained render passes.
use crate::preload::two_tris_cover_unit_square;
use g31_abi::{Handle, allocate, release, vk as abi};
use g31_compiler::graphics::{
    PUSH_SET, Program, SamplerKind, SpirvProgram, SpirvSampler, SpirvTextureSize, VERTEX_INDEX,
    compile_sampled_fragment, compile_uv_vertex, link, link_spirv_general,
};
use g31_linux::ClearColor;
use g31_linux::{
    Arithmetic, BatchDraw, BatchPool, BlendMode, Buffer, Channel, ColorAttachment, ColorLoad,
    ColorState, Compare, DepthBias, DepthFormat, DepthLoad, DepthStencil, DepthTest, Device,
    DrawState, DrawTarget, DrawTargets, Equation, Factor, Fence, Filter, GeneralMesh, ImageWrite,
    IndexType, Layers, ListDraw, ListSubmitOpts, MAX_MESH_PASS_TRIANGLES, MAX_PACKED_DRAWS,
    MemoryKind, MrtColor, MrtOp, Occlusion, PassOp, PreparedLists, Primitive, RasterDraw,
    RasterState, RectClear, RenderOp, SampledImage, Sampler, SamplerParams, Status, StencilOp,
    StencilTest, StorageLayout, Texels, TextureCharge, TextureFormat, Triangle, TriangleArrays,
    Wrap, afbc_tiled_layout, clear_quad_program, color_preload_program, report,
    utiled_texture_bytes,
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

use crate::preload;

/// Passes and copies that the GPU has not finished yet.
const MAX_INFLIGHT: usize = 32;
const WAIT_TIMEOUT: Duration = Duration::from_secs(5);
const TEX_BUDGET_BYTES: usize = 96 << 20;
const TEX_CACHE_CAP: usize = 512;
const MULTI_TEX_CACHE_CAP: usize = 128;
const RT_VIEW_CACHE_CAP: usize = 64;
const DIRECT_MESH_CACHE_CAP: usize = 16;
const MESH_CACHE_CAP: usize = 256;
const MAX_MESH_SNAPSHOT_BYTES: usize = 2 << 20;
/// Vertices whose number a direct mesh can read from the table of the session.
const NUMBERED_VERTICES: usize = 1 << 16;

const VK_FMT_R4G4B4A4_UNORM_PACK16: u32 = 2;
const VK_FMT_R5G6B5_UNORM_PACK16: u32 = 4;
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
const VK_FMT_A8B8G8R8_UNORM_PACK32: u32 = 51;
const VK_FMT_A8B8G8R8_SNORM_PACK32: u32 = 52;
const VK_FMT_A8B8G8R8_UINT_PACK32: u32 = 55;
const VK_FMT_A8B8G8R8_SINT_PACK32: u32 = 56;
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
const VK_FMT_D16_UNORM: u32 = 124;
const VK_FMT_D24_UNORM_S8_UINT: u32 = 129;

struct VkProgram {
    inner: SpirvProgram,
    /// Distinct `(set, binding)` UBO pairs referenced by `uniform_copies`.
    ubos: Vec<(u32, u32)>,
    /// Maximum end byte (`(src_word + words) * 4`) read from each UBO.
    ubo_max_bytes: Vec<usize>,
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
    format: u32,
    layout: StorageLayout,
    sampler: SamplerKey,
}

struct CachedRtView {
    view: SampledImage,
    last_used: u64,
}

#[cfg(test)]
#[derive(Clone, PartialEq, Eq)]
struct DirectMeshKey {
    prog_id: u64,
    bo_gen: u64,
    vb_offsets: [u64; 3],
    vb_strides: [u32; 3],
    vb_ends: [u64; 3],
    vb_bindings: [u32; 3],
    vb_count: u8,
    attrs: [abi::VertexAttr; abi::MAX_VERTEX_ATTRS],
    attr_count: u8,
    ib_offset: u64,
    ib_end: u64,
    count: u32,
    first: u32,
    vertex_offset: i32,
}

#[cfg(test)]
fn direct_mesh_key_hash(k: &DirectMeshKey) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, k.prog_id);
    mix(&mut h, k.bo_gen);
    mix(&mut h, k.vb_offsets[0]);
    mix(&mut h, k.ib_offset);
    mix(&mut h, (u64::from(k.count) << 32) | u64::from(k.first));
    mix(&mut h, k.vertex_offset as u64);
    h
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

#[derive(Clone, PartialEq, Eq)]
struct DirectMeshCacheKey {
    prog_id: u64,
    topology: u32,
    n_bufs: u8,
    vb_gens: [u64; g31_linux::MAX_DIRECT_BUFFERS],
    vb_offsets: [u64; g31_linux::MAX_DIRECT_BUFFERS],
    vb_strides: [u32; g31_linux::MAX_DIRECT_BUFFERS],
    vb_ends: [u64; g31_linux::MAX_DIRECT_BUFFERS],
    vb_bindings: [u32; g31_linux::MAX_DIRECT_BUFFERS],
    divisors: [u32; g31_linux::MAX_DIRECT_BUFFERS],
    attr_count: u8,
    attrs: [abi::VertexAttr; abi::MAX_VERTEX_ATTRS],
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
    mix(&mut h, k.vb_gens[0]);
    mix(&mut h, k.vb_offsets[0]);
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

#[allow(clippy::large_enum_variant)]
enum InlineUniforms {
    Inline([f32; 16], u8),
    Heap(Vec<f32>),
}

impl InlineUniforms {
    fn zeroed(n: usize) -> Self {
        if n <= 16 {
            Self::Inline([0.0; 16], n as u8)
        } else {
            Self::Heap(vec![0.0; n])
        }
    }

    fn truncate(&mut self, n: usize) {
        match self {
            Self::Inline(_, len) => *len = (*len).min(n as u8),
            Self::Heap(v) => v.truncate(n),
        }
    }
}

impl std::ops::Deref for InlineUniforms {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        match self {
            Self::Inline(a, n) => &a[..usize::from(*n)],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

impl std::ops::DerefMut for InlineUniforms {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] {
        match self {
            Self::Inline(a, n) => &mut a[..usize::from(*n)],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct MeshKey {
    // The allocator can reuse a destroyed VkProgram's address while its
    // vertex interpretation and coverage proof remain cached.
    prog_id: u64,
    vb_gens: [u64; abi::MAX_VERTEX_BINDINGS],
    vb_offsets: [u64; abi::MAX_VERTEX_BINDINGS],
    vb_ends: [u64; abi::MAX_VERTEX_BINDINGS],
    vb_strides: [u32; abi::MAX_VERTEX_BINDINGS],
    vb_rates: [u32; abi::MAX_VERTEX_BINDINGS],
    vb_divisors: [u32; abi::MAX_VERTEX_BINDINGS],
    vb_count: u32,
    attrs: [abi::VertexAttr; abi::MAX_VERTEX_ATTRS],
    attr_count: u32,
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
    mix(&mut h, k.vb_gens[0]);
    mix(&mut h, k.vb_offsets[0]);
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
    /// Tracks exact uniform `(clear_depth_bits, clear_stencil)` for depth BOs
    /// when no draw has modified depth/stencil since the clear.
    depth_uniform: HashMap<u64, (u32, u8)>,
    /// One private, masked color plane for single-sample depth-only passes.
    depth_only_color: Option<([u32; 2], Buffer, u32)>,
    /// Reusable temporary linear planes (size-keyed, cap 8) for overlapping same-BO blits/copies.
    blit_tmp: Vec<([u32; 2], Buffer, u32)>,
    cache_tick: u64,
    tex_cache: FastMap<TexKey, CachedTex>,
    tex_base_cache: FastMap<TexImageKey, SampledImage>,
    multi_tex_cache: Vec<CachedMultiTex>,
    multi_view_cache: Vec<CachedMultiView>,
    rt_view_cache: FastMap<RtViewKey, CachedRtView>,
    direct_mesh_cache: Recent<CachedDirectMesh>,
    mesh_cache: Recent<CachedMesh>,
    mesh_seen: VecDeque<u64>,
    /// How often commands other than draws may have written to buffers.
    buffer_changes: u64,
    /// Valid until the next of these changes, the oldest is replaced first.
    uniform_blocks: VecDeque<UniformBlock>,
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
            let _ = st.flush_pending_work(&self.pooled);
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

    fn depth_only_target(&mut self, device: &Device, size: [u32; 2]) -> io::Result<(Buffer, u32)> {
        if let Some((extent, bo, stride)) = &self.depth_only_color {
            if *extent == size && !bo.image_failed() {
                return Ok((bo.clone(), *stride));
            }
            // Passes in flight keep the old plane.
            self.depth_only_color = None;
        }
        let (bo, stride) = device.allocate_color(size)?;
        self.depth_only_color = Some((size, bo.clone(), stride));
        Ok((bo, stride))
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

    fn wait_inflight(&mut self) -> io::Result<()> {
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
            None => Ok(()),
            Some(e) => {
                self.release_writes(false);
                Err(e)
            }
        }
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

    /// Draws often share a block of uniforms, and the CPU reads the memory of
    /// the GPU slowly.
    fn read_uniforms(&mut self, bo: &Buffer, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        const BLOCKS: usize = 8;
        const MOST: usize = 1024;
        let buffer = bo.generation();
        let known = self
            .uniform_blocks
            .iter()
            .find(|b| b.offset == offset && b.buffer == buffer && b.bytes.len() >= dst.len());
        if let Some(block) = known {
            dst.copy_from_slice(&block.bytes[..dst.len()]);
            return Ok(());
        }
        self.read_bo(bo, offset, dst)?;
        if dst.len() <= MOST {
            let mut bytes = match self.uniform_blocks.len() {
                BLOCKS => self.uniform_blocks.pop_front().unwrap().bytes,
                _ => Vec::with_capacity(MOST),
            };
            bytes.clear();
            bytes.extend_from_slice(dst);
            self.uniform_blocks.push_back(UniformBlock {
                buffer,
                offset,
                bytes,
            });
        }
        Ok(())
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

    fn flush_pending_work(&mut self, pooled: &Device) -> io::Result<()> {
        self.flush_pending_copies(pooled)?;
        self.flush_pending_mips(pooled)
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
        self.inflight.push_back(fence);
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

fn levels_for(size: [u32; 2]) -> u32 {
    size[0].max(size[1]).checked_ilog2().map_or(0, |n| n + 1)
}

fn map_sampler(tex: &abi::BoundTexture) -> io::Result<(Sampler, SamplerParams, SamplerKey)> {
    if tex.has_sampler == 0 {
        let has_mips = tex.mip_count > 1;
        let params = SamplerParams {
            swizzle: tex.swizzle,
            min_lod: if has_mips { 0.0 } else { -1000.0 },
            max_lod: if has_mips {
                tex.mip_count.saturating_sub(1) as f32
            } else {
                1000.0
            },
            ..SamplerParams::default()
        };
        let sampler = Sampler {
            min: Filter::Nearest,
            mag: Filter::Nearest,
            mip: has_mips.then_some(Filter::Nearest),
            wrap: [Wrap::Clamp; 2],
        };
        let key = SamplerKey {
            min: 0,
            mag: 0,
            mip: u8::from(has_mips),
            wu: 2,
            wv: 2,
            ww: 2,
            compare: None,
            border: 0,
            min_lod: params.min_lod.to_bits(),
            max_lod: params.max_lod.to_bits(),
            bias: params.bias.to_bits(),
            swizzle: tex.swizzle,
        };
        return Ok((sampler, params, key));
    }
    let s = &tex.sampler;
    let filter = |v: u32| match v {
        0 => Ok(Filter::Nearest),
        1 => Ok(Filter::Linear),
        _ => Err(refused!()),
    };
    let wrap = |v: u32| match v {
        0 => Ok(Wrap::Repeat),
        1 => Ok(Wrap::Mirrored),
        2 => Ok(Wrap::Clamp),
        3 => Ok(Wrap::Border),
        _ => Err(refused!()),
    };
    let border = match s.border_color {
        0 => [0.0; 4],
        2 => [0.0, 0.0, 0.0, 1.0],
        4 => [1.0; 4],
        _ => [0.0; 4],
    };
    let wrap_r = if tex.view_type == abi::VIEW_TYPE_3D {
        wrap(u32::from(s.address_w))?
    } else {
        Wrap::Clamp
    };
    let compare = match s.compare_enable {
        0 => None,
        1 if s.compare_op <= 7
            && tex.view_type != abi::VIEW_TYPE_3D
            && matches!(tex.format, VK_FMT_D16_UNORM | VK_FMT_D24_UNORM_S8_UINT) =>
        {
            Some(s.compare_op)
        }
        _ => return Err(refused!()),
    };
    let wrap = [wrap(s.address_u)?, wrap(u32::from(s.address_v))?];
    let sampler = Sampler {
        min: filter(s.min_filter)?,
        mag: filter(s.mag_filter)?,
        mip: (tex.mip_count > 1).then_some(filter(s.mipmap_mode)?),
        wrap,
    };
    let border = if wrap.contains(&Wrap::Border) || wrap_r == Wrap::Border {
        border
    } else {
        [0.0; 4]
    };
    let params = SamplerParams {
        // They also say which of the filters a texture with one level gets.
        min_lod: s.min_lod,
        max_lod: s.max_lod,
        bias: s.mip_lod_bias,
        border,
        wrap_r,
        compare: compare.map(|v| map_compare(u32::from(v))),
        swizzle: tex.swizzle,
        ..SamplerParams::default()
    };
    params.validate().map_err(|_| refused!())?;
    let key = SamplerKey {
        min: s.min_filter as u8,
        mag: s.mag_filter as u8,
        mip: if sampler.mip.is_some() {
            s.mipmap_mode as u8 + 1
        } else {
            0
        },
        wu: s.address_u as u8,
        wv: s.address_v,
        ww: s.address_w,
        compare,
        border: s.border_color as u8,
        min_lod: s.min_lod.to_bits(),
        max_lod: s.max_lod.to_bits(),
        bias: s.mip_lod_bias.to_bits(),
        swizzle: tex.swizzle,
    };
    Ok((sampler, params, key))
}

fn format_src_bpp(fmt: u32) -> io::Result<usize> {
    match fmt {
        VK_FMT_R8_UNORM => Ok(1),
        VK_FMT_R8G8_UNORM | VK_FMT_R5G6B5_UNORM_PACK16 | VK_FMT_R4G4B4A4_UNORM_PACK16 => Ok(2),
        VK_FMT_R8G8B8A8_UNORM
        | VK_FMT_A8B8G8R8_UNORM_PACK32
        | VK_FMT_R8G8B8A8_SRGB
        | VK_FMT_B8G8R8A8_UNORM
        | VK_FMT_R16G16_SFLOAT => Ok(4),
        VK_FMT_R16G16B16A16_SFLOAT => Ok(8),
        _ => Err(unsupported!()),
    }
}

fn convert_texels(fmt: u32, src: &[u8], w: usize, h: usize, pitch: usize) -> io::Result<Vec<u8>> {
    match fmt {
        VK_FMT_R8_UNORM => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let r = src[y * pitch + x];
                    let d = (y * w + x) * 4;
                    out[d] = r;
                    out[d + 3] = 255;
                }
            }
            Ok(out)
        }
        VK_FMT_R8G8_UNORM => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let s = y * pitch + x * 2;
                    let d = (y * w + x) * 4;
                    out[d] = src[s];
                    out[d + 1] = src[s + 1];
                    out[d + 3] = 255;
                }
            }
            Ok(out)
        }
        VK_FMT_R5G6B5_UNORM_PACK16 => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let s = y * pitch + x * 2;
                    let v = u16::from_le_bytes([src[s], src[s + 1]]);
                    let r = ((v >> 11) & 0x1f) as u8;
                    let g = ((v >> 5) & 0x3f) as u8;
                    let b = (v & 0x1f) as u8;
                    let d = (y * w + x) * 4;
                    out[d] = (r << 3) | (r >> 2);
                    out[d + 1] = (g << 2) | (g >> 4);
                    out[d + 2] = (b << 3) | (b >> 2);
                    out[d + 3] = 255;
                }
            }
            Ok(out)
        }
        VK_FMT_R4G4B4A4_UNORM_PACK16 => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let s = y * pitch + x * 2;
                    let v = u16::from_le_bytes([src[s], src[s + 1]]);
                    let r = ((v >> 12) & 0xf) as u8;
                    let g = ((v >> 8) & 0xf) as u8;
                    let b = ((v >> 4) & 0xf) as u8;
                    let a = (v & 0xf) as u8;
                    let d = (y * w + x) * 4;
                    out[d] = r * 17;
                    out[d + 1] = g * 17;
                    out[d + 2] = b * 17;
                    out[d + 3] = a * 17;
                }
            }
            Ok(out)
        }
        VK_FMT_B8G8R8A8_UNORM => {
            let mut out = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let s = y * pitch + x * 4;
                    let d = (y * w + x) * 4;
                    out[d] = src[s + 2];
                    out[d + 1] = src[s + 1];
                    out[d + 2] = src[s];
                    out[d + 3] = src[s + 3];
                }
            }
            Ok(out)
        }
        VK_FMT_R8G8B8A8_UNORM
        | VK_FMT_A8B8G8R8_UNORM_PACK32
        | VK_FMT_R8G8B8A8_SRGB
        | VK_FMT_R16G16_SFLOAT
        | VK_FMT_R16G16B16A16_SFLOAT => {
            let bpp = format_src_bpp(fmt)?;
            let row = w * bpp;
            if pitch == row && src.len() >= row * h {
                Ok(src[..row * h].to_vec())
            } else {
                let mut out = vec![0u8; row * h];
                for y in 0..h {
                    out[y * row..y * row + row].copy_from_slice(&src[y * pitch..y * pitch + row]);
                }
                Ok(out)
            }
        }
        _ => Err(unsupported!()),
    }
}

/// Blending sees an alpha of one in the pixels of such an image.
fn lacks_alpha(fmt: u32) -> bool {
    matches!(
        fmt,
        VK_FMT_R8_UNORM | VK_FMT_R8G8_UNORM | VK_FMT_R5G6B5_UNORM_PACK16 | VK_FMT_R16G16_SFLOAT
    )
}

fn vk_target_format(fmt: u32) -> g31_linux::TargetFormat {
    match fmt {
        VK_FMT_R8_UNORM => g31_linux::TargetFormat::R8,
        VK_FMT_R8G8_UNORM => g31_linux::TargetFormat::Rg8,
        VK_FMT_R5G6B5_UNORM_PACK16 => g31_linux::TargetFormat::Rgb565,
        VK_FMT_R8G8B8A8_SRGB => g31_linux::TargetFormat::Srgb8Alpha8,
        VK_FMT_R16G16_SFLOAT => g31_linux::TargetFormat::Rg16Float,
        _ => g31_linux::TargetFormat::Rgba8,
    }
}

fn direct_linear_format(fmt: u32) -> Option<(TextureFormat, bool)> {
    match fmt {
        VK_FMT_R8_UNORM => Some((TextureFormat::R8Unorm, false)),
        VK_FMT_R8G8_UNORM => Some((TextureFormat::Rg8Unorm, false)),
        VK_FMT_R5G6B5_UNORM_PACK16 => Some((TextureFormat::Rgb565, false)),
        VK_FMT_R4G4B4A4_UNORM_PACK16 => Some((TextureFormat::Rgba4444, false)),
        VK_FMT_R8G8B8A8_UNORM | VK_FMT_A8B8G8R8_UNORM_PACK32 => Some((TextureFormat::Rgba8, false)),
        VK_FMT_B8G8R8A8_UNORM => Some((TextureFormat::Bgra8, false)),
        VK_FMT_R8G8B8A8_SRGB => Some((TextureFormat::Rgba8, true)),
        VK_FMT_R16G16_SFLOAT => Some((TextureFormat::Rg16Float, false)),
        VK_FMT_R16G16B16A16_SFLOAT => Some((TextureFormat::Rgba16Float, false)),
        _ => None,
    }
}

fn target_tex_format(fmt: u32) -> io::Result<(TextureFormat, bool)> {
    match fmt {
        VK_FMT_R8_UNORM
        | VK_FMT_R8G8_UNORM
        | VK_FMT_R5G6B5_UNORM_PACK16
        | VK_FMT_R4G4B4A4_UNORM_PACK16
        | VK_FMT_R8G8B8A8_UNORM
        | VK_FMT_A8B8G8R8_UNORM_PACK32
        | VK_FMT_B8G8R8A8_UNORM => Ok((TextureFormat::Rgba8, false)),
        VK_FMT_R8G8B8A8_SRGB => Ok((TextureFormat::Rgba8, true)),
        VK_FMT_R16G16_SFLOAT => Ok((TextureFormat::Rg16Float, false)),
        VK_FMT_R16G16B16A16_SFLOAT => Ok((TextureFormat::Rgba16Float, false)),
        _ => Err(unsupported!()),
    }
}

/// How a buffer keeps texels of this format.
fn buffer_format(fmt: u32) -> Option<TextureFormat> {
    use TextureFormat as F;
    use g31_linux::TexelFormat as T;
    Some(match fmt {
        VK_FMT_R8_UNORM => F::R8Unorm,
        VK_FMT_R8_SNORM => F::R8Snorm,
        VK_FMT_R8_UINT => F::Texel(T::R8Uint),
        VK_FMT_R8_SINT => F::Texel(T::R8Sint),
        VK_FMT_R8G8_UNORM => F::Rg8Unorm,
        VK_FMT_R8G8_SNORM => F::Rg8Snorm,
        VK_FMT_R8G8_UINT => F::Texel(T::Rg8Uint),
        VK_FMT_R8G8_SINT => F::Texel(T::Rg8Sint),
        VK_FMT_R8G8B8A8_UNORM | VK_FMT_A8B8G8R8_UNORM_PACK32 => F::Rgba8,
        VK_FMT_R8G8B8A8_SNORM | VK_FMT_A8B8G8R8_SNORM_PACK32 => F::Rgba8Snorm,
        VK_FMT_R8G8B8A8_UINT | VK_FMT_A8B8G8R8_UINT_PACK32 => F::Texel(T::Rgba8Uint),
        VK_FMT_R8G8B8A8_SINT | VK_FMT_A8B8G8R8_SINT_PACK32 => F::Texel(T::Rgba8Sint),
        VK_FMT_B8G8R8A8_UNORM => F::Bgra8,
        VK_FMT_A2B10G10R10_UNORM_PACK32 => F::Rgb10A2Unorm,
        VK_FMT_A2B10G10R10_UINT_PACK32 => F::Rgb10A2Uint,
        VK_FMT_R16_UNORM => F::R16Unorm,
        VK_FMT_R16_SNORM => F::R16Snorm,
        VK_FMT_R16_UINT => F::Texel(T::R16Uint),
        VK_FMT_R16_SINT => F::Texel(T::R16Sint),
        VK_FMT_R16_SFLOAT => F::R16Float,
        VK_FMT_R16G16_UNORM => F::Rg16Unorm,
        VK_FMT_R16G16_SNORM => F::Rg16Snorm,
        VK_FMT_R16G16_UINT => F::Texel(T::Rg16Uint),
        VK_FMT_R16G16_SINT => F::Texel(T::Rg16Sint),
        VK_FMT_R16G16_SFLOAT => F::Rg16Float,
        VK_FMT_R16G16B16A16_UNORM => F::Texel(T::Rgba16Unorm),
        VK_FMT_R16G16B16A16_UINT => F::Texel(T::Rgba16Uint),
        VK_FMT_R16G16B16A16_SINT => F::Texel(T::Rgba16Sint),
        VK_FMT_R16G16B16A16_SFLOAT => F::Rgba16Float,
        VK_FMT_R32_UINT => F::Texel(T::R32Uint),
        VK_FMT_R32_SINT => F::Texel(T::R32Sint),
        VK_FMT_R32_SFLOAT => F::R32Float,
        VK_FMT_R32G32_UINT => F::Texel(T::Rg32Uint),
        VK_FMT_R32G32_SINT => F::Texel(T::Rg32Sint),
        VK_FMT_R32G32_SFLOAT => F::Rg32Float,
        VK_FMT_R32G32B32A32_UINT => F::Texel(T::Rgba32Uint),
        VK_FMT_R32G32B32A32_SINT => F::Texel(T::Rgba32Sint),
        VK_FMT_R32G32B32A32_SFLOAT => F::Rgba32Float,
        VK_FMT_B10G11R11_UFLOAT_PACK32 => F::R11fG11fB10f,
        _ => return None,
    })
}

/// The Vulkan image already contains aligned block rows. Point the v7
/// descriptor at those same rows, including a possible nonzero base layer.
/// The image binding supplied the base mip offset but not the layer offset.
fn block_mips(
    tex: &abi::BoundTexture,
) -> io::Result<([g31_linux::LinearMip; abi::MAX_MIPS], usize)> {
    let count = tex.mip_count as usize;
    if tex.view_type != abi::VIEW_TYPE_2D
        || tex.layer_count != 1
        || !(1..=abi::MAX_MIPS).contains(&count)
    {
        return Err(unsupported!());
    }
    let layer = u64::from(tex.base_layer)
        .checked_mul(tex.layer_stride)
        .ok_or_else(|| refused!())?;
    let mut levels = [g31_linux::LinearMip::default(); abi::MAX_MIPS];
    for (i, level) in levels[..count].iter_mut().enumerate() {
        level.offset = tex.mip_offsets[i]
            .checked_add(layer)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| refused!())?;
        level.row_pitch = tex.mip_pitches[i];
    }
    Ok((levels, count))
}

/// Read what the commands so far have put into an image. A fresh upload is
/// still where it came from, with no need to wait for the copy.
fn read_texels(st: &mut SessionState, bo: &Buffer, off: u64, dst: &mut [u8]) -> io::Result<()> {
    if let Some((source, at)) = st.staged_source(bo, off, dst.len() as u64)
        && source.read_owned(at, dst, &st.active_writes).is_ok()
    {
        return Ok(());
    }
    let res = bo.mapping().reservation;
    if st.has_fence(res) || st.active_writes.iter().any(|w| w.owns(bo)) {
        st.settle(bo)?;
    }
    st.read_bo(bo, off, dst)
}

/// Whether the GPU reads the texels of such an image where they are.
fn samples_blocks(tex: &abi::BoundTexture) -> bool {
    matches!(
        g31_blocks::vulkan_format(tex.format),
        Some((TextureFormat::Block(_), _))
    )
}

/// Texels in a buffer, which the GPU reads where they are.
fn sample_row(
    device: &Device,
    st: &mut SessionState,
    tex: &abi::BoundTexture,
    bo: &Buffer,
    format: TextureFormat,
    (sampler, params, key): (Sampler, SamplerParams, SamplerKey),
) -> io::Result<SampledImage> {
    let offset = u32::try_from(tex.mip_offsets[0]).map_err(|_| refused!())?;
    let key = RtViewKey {
        bo_gen: bo.generation(),
        offset,
        width: tex.width,
        height: tex.height,
        stride: tex.mip_pitches[0],
        mip_count: 1,
        format: tex.format,
        layout: bo.storage_layout(),
        sampler: key,
    };
    st.cache_tick = st.cache_tick.wrapping_add(1);
    if let Some(known) = st.rt_view_cache.get_mut(&key) {
        known.last_used = st.cache_tick;
        return Ok(known.view.clone());
    }
    let row = g31_linux::LinearMip {
        offset,
        row_pitch: tex.mip_pitches[0],
    };
    let size = [tex.width, tex.height];
    let view = device.sample_mips(bo, size, &[row], format, false, sampler, params)?;
    st.insert_rt_view(key, view.clone());
    Ok(view)
}

fn resolve_single_texture(
    device: &Device,
    budget: &Arc<AtomicUsize>,
    st: &mut SessionState,
    tex: &abi::BoundTexture,
) -> io::Result<(SampledImage, TexKey, Option<u64>)> {
    if tex.bo.is_null() || !tex.bo.cast::<Buffer>().is_aligned() {
        return Err(refused!());
    }
    // SAFETY: caller keeps BO handle live across the FFI call.
    let bo = unsafe { &*tex.bo.cast::<Buffer>() };
    let (sampler, params, skey) = map_sampler(tex)?;
    let ikey = TexImageKey {
        uid: tex.image_uid,
        generation: tex.image_gen,
        base_offset: tex.mip_offsets[0],
        width: tex.width,
        height: tex.height,
        mip_count: tex.mip_count,
        base_layer: tex.base_layer,
        layer_count: tex.layer_count,
        format: tex.format,
        view_type: tex.view_type,
    };
    let key = TexKey {
        image: ikey,
        sampler: skey,
    };
    if tex.view_type == abi::VIEW_TYPE_BUFFER {
        let format = buffer_format(tex.format).ok_or_else(|| unsupported!())?;
        let view = sample_row(device, st, tex, bo, format, (sampler, params, skey))?;
        return Ok((view, key, Some(bo.mapping().reservation)));
    }
    let rt_direct = (tex.is_render_target != 0
        || matches!(tex.format, VK_FMT_D16_UNORM | VK_FMT_D24_UNORM_S8_UINT))
        && (tex.view_type == abi::VIEW_TYPE_2D
            || (tex.view_type == abi::VIEW_TYPE_2D_ARRAY && tex.layer_count == 1))
        && tex.mip_count == 1
        && tex.layer_count == 1
        && tex.base_layer == 0
        && matches!(
            tex.format,
            VK_FMT_R8_UNORM
                | VK_FMT_R8G8_UNORM
                | VK_FMT_R5G6B5_UNORM_PACK16
                | VK_FMT_R8G8B8A8_UNORM
                | VK_FMT_A8B8G8R8_UNORM_PACK32
                | VK_FMT_B8G8R8A8_UNORM
                | VK_FMT_R8G8B8A8_SRGB
                | VK_FMT_R16G16_SFLOAT
                | VK_FMT_D16_UNORM
                | VK_FMT_D24_UNORM_S8_UINT
        );
    if rt_direct {
        let offset = u32::try_from(tex.mip_offsets[0]).map_err(|_| refused!())?;
        let rt_key = RtViewKey {
            bo_gen: bo.generation(),
            offset,
            width: tex.width,
            height: tex.height,
            stride: tex.mip_pitches[0],
            mip_count: 1,
            format: tex.format,
            layout: bo.storage_layout(),
            sampler: skey,
        };
        let next_tick = st.cache_tick.wrapping_add(1);
        if let Some(e) = st.rt_view_cache.get_mut(&rt_key) {
            e.last_used = next_tick;
            let view = e.view.clone();
            st.cache_tick = next_tick;
            return Ok((view, key, Some(bo.mapping().reservation)));
        }
        let fourcc = match tex.format {
            VK_FMT_R8_UNORM => u32::from_le_bytes(*b"R8  "),
            VK_FMT_R8G8_UNORM => u32::from_le_bytes(*b"GR88"),
            VK_FMT_R5G6B5_UNORM_PACK16 => u32::from_le_bytes(*b"RG16"),
            VK_FMT_R8G8B8A8_SRGB => u32::from_le_bytes(*b"SB24"),
            VK_FMT_B8G8R8A8_UNORM => u32::from_le_bytes(*b"AR24"),
            VK_FMT_R16G16_SFLOAT => u32::from_le_bytes(*b"RF16"),
            VK_FMT_D16_UNORM => u32::from_le_bytes(*b"Z16 "),
            VK_FMT_D24_UNORM_S8_UINT => u32::from_le_bytes(*b"Z24X"),
            _ => u32::from_le_bytes(*b"AB24"),
        };
        let mut view = device.sample_linear_with_sampler(
            bo,
            offset,
            [tex.width, tex.height],
            tex.mip_pitches[0],
            fourcc,
            sampler,
        )?;
        if params != SamplerParams::default() {
            view = device.resample(&view, sampler, params)?;
        }
        st.insert_rt_view(rt_key, view.clone());
        return Ok((view, key, Some(bo.mapping().reservation)));
    }
    // Zero-copy direct GPU sampling for multi-mip render targets (e.g.
    // mipmapped FBOs) and dynamically re-uploaded linear textures (`image_gen > 1`),
    // avoiding GPU->CPU readback, conversion, and u-tiled re-upload every frame.
    // Static textures (`image_gen <= 1 && is_render_target == 0`) keep the
    // u-tiled upload cache for maximum repeated L2 sampling bandwidth.
    let linear_direct = (tex.is_render_target != 0 || tex.image_gen > 1)
        && !bo.is_afbc()
        && (tex.view_type == abi::VIEW_TYPE_2D
            || (tex.view_type == abi::VIEW_TYPE_2D_ARRAY && tex.layer_count == 1))
        && tex.layer_count == 1
        && tex.base_layer == 0
        && (1..=abi::MAX_MIPS as u32).contains(&tex.mip_count);
    if linear_direct && let Some((fmt, srgb)) = direct_linear_format(tex.format) {
        let count = tex.mip_count as usize;
        if let Ok(offset) = u32::try_from(tex.mip_offsets[0]) {
            let rt_key = RtViewKey {
                bo_gen: bo.generation(),
                offset,
                width: tex.width,
                height: tex.height,
                stride: tex.mip_pitches[0],
                mip_count: tex.mip_count,
                format: tex.format,
                layout: bo.storage_layout(),
                sampler: skey,
            };
            let next_tick = st.cache_tick.wrapping_add(1);
            if let Some(e) = st.rt_view_cache.get_mut(&rt_key) {
                e.last_used = next_tick;
                let view = e.view.clone();
                st.cache_tick = next_tick;
                return Ok((view, key, Some(bo.mapping().reservation)));
            }
            let mut levels = [g31_linux::LinearMip::default(); abi::MAX_MIPS];
            let mut ok = true;
            for i in 0..count {
                if let Ok(off) = u32::try_from(tex.mip_offsets[i]) {
                    levels[i] = g31_linux::LinearMip {
                        offset: off,
                        row_pitch: tex.mip_pitches[i],
                    };
                } else {
                    ok = false;
                    break;
                }
            }
            if ok
                && let Ok(view) = device.sample_mips(
                    bo,
                    [tex.width, tex.height],
                    &levels[..count],
                    fmt,
                    srgb,
                    sampler,
                    params,
                )
            {
                st.insert_rt_view(rt_key, view.clone());
                return Ok((view, key, Some(bo.mapping().reservation)));
            }
        }
    }
    // Check exact cache hit.
    let next_tick = st.cache_tick.wrapping_add(1);
    if let Some(e) = st.tex_cache.get_mut(&key) {
        e.last_used = next_tick;
        let view = e.view.clone();
        st.cache_tick = next_tick;
        return Ok((view, key, None));
    }
    // Check same-image hit with different sampler (resample shares texel BO,
    // which already carries `base_view`'s texture charge).
    let base = st.tex_base_cache.get(&ikey);
    if let Some(base_view) = base.filter(|v| v.serves(sampler)).cloned() {
        let view = device.resample(&base_view, sampler, params)?;
        st.insert_tex(key, view.clone(), None);
        return Ok((view, key, None));
    }
    let (view, charge) = if let Some((format @ TextureFormat::Block(_), srgb)) =
        g31_blocks::vulkan_format(tex.format)
    {
        // The GPU reads the blocks in place, behind the fences of the image.
        let (levels, count) = block_mips(tex)?;
        let view = device.sample_mips(
            bo,
            [tex.width, tex.height],
            &levels[..count],
            format,
            srgb,
            sampler,
            params,
        )?;
        (view, None)
    } else if matches!(
        tex.view_type,
        abi::VIEW_TYPE_2D_ARRAY | abi::VIEW_TYPE_CUBE | abi::VIEW_TYPE_3D
    ) {
        let (fmt, srgb) = target_tex_format(tex.format)?;
        let count = u16::try_from(tex.layer_count).map_err(|_| refused!())?;
        let layers = match tex.view_type {
            abi::VIEW_TYPE_3D => Layers::Volume(count),
            abi::VIEW_TYPE_CUBE if count == 6 => Layers::Cube,
            abi::VIEW_TYPE_CUBE => return Err(refused!()),
            _ => Layers::Array(count),
        };
        let volume = tex.view_type == abi::VIEW_TYPE_3D;
        let levels = tex.mip_count as usize;
        if count == 0
            || !(1..=abi::MAX_MIPS).contains(&levels)
            || volume && (tex.base_layer != 0 || levels != 1)
        {
            return Err(refused!());
        }
        let mut owned = Vec::with_capacity(usize::from(count) * levels);
        let mut rows = Vec::new();
        for layer in 0..count {
            for level in 0..levels {
                let [w, h] = [tex.width, tex.height].map(|n| (n >> level).max(1) as usize);
                let pitch = tex.mip_pitches[level] as usize;
                let bytes = pitch.checked_mul(h).ok_or_else(|| refused!())?;
                let least = w.checked_mul(format_src_bpp(tex.format)?);
                let fits = tex.width != 0 && tex.height != 0 && least.is_some_and(|n| pitch >= n);
                if !fits || volume && tex.layer_stride != bytes as u64 {
                    return Err(refused!());
                }
                let at = u64::from(tex.base_layer)
                    .checked_add(layer.into())
                    .and_then(|layer| layer.checked_mul(tex.layer_stride))
                    .and_then(|at| at.checked_add(tex.mip_offsets[level]))
                    .filter(|at| {
                        let end = at.checked_add(bytes as u64);
                        end.is_some_and(|end| end <= bo.mapping().size)
                    })
                    .ok_or_else(|| refused!())?;
                rows.resize(bytes, 0u8);
                read_texels(st, bo, at, &mut rows)?;
                owned.push(convert_texels(tex.format, &rows, w, h, pitch)?);
            }
        }
        let img = device.upload_images(
            [tex.width, tex.height],
            layers,
            levels,
            Texels::Rows(fmt),
            |image, level| Ok(&owned[image * levels + level]),
            sampler,
            params,
            srgb,
        )?;
        (img, None)
    } else {
        let (fmt, srgb) = target_tex_format(tex.format)?;
        let mips = tex.mip_count as usize;
        if !(1..=abi::MAX_MIPS).contains(&mips) {
            return Err(refused!());
        }
        let mut owned = Vec::with_capacity(mips);
        for m in 0..mips {
            let w = (tex.width >> m).max(1) as usize;
            let h = (tex.height >> m).max(1) as usize;
            let pitch = tex.mip_pitches[m] as usize;
            let plane_bytes = pitch * h;
            let off = tex.mip_offsets[m] + u64::from(tex.base_layer) * tex.layer_stride;
            let mut plane_buf = vec![0u8; plane_bytes];
            read_texels(st, bo, off, &mut plane_buf)?;
            owned.push(convert_texels(tex.format, &plane_buf, w, h, pitch)?);
        }
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let use_utiled = fmt == TextureFormat::Rgba8
            && tex.width >= 32
            && tex.height >= 32
            && (tex.mip_count == 1 || tex.mip_count == levels_for([tex.width, tex.height]));
        let border = sampler.wrap.contains(&g31_linux::Wrap::Border);
        let packing = if use_utiled && !srgb && !border {
            g31_linux::Packing::smallest(&refs)
        } else {
            g31_linux::Packing::RGBA8
        };
        if use_utiled
            && let Ok(bytes) = utiled_texture_bytes([tex.width, tex.height], mips, packing)
            && let Ok(charge) =
                TextureCharge::reserve(budget, TEX_BUDGET_BYTES, bytes, device.info().page_size)
            && let Ok(img) = device.upload_utiled(
                [tex.width, tex.height],
                &refs,
                packing,
                sampler,
                params,
                srgb,
                &charge,
            )
        {
            (img, Some(charge))
        } else {
            let img = device.upload_levels_with_format(
                [tex.width, tex.height],
                &refs,
                sampler,
                params,
                fmt,
                srgb,
            )?;
            (img, None)
        }
    };
    // Evict stale generations for the same `uid`.
    st.tex_cache
        .retain(|k, _| k.image.uid != tex.image_uid || k.image.generation == tex.image_gen);
    st.tex_base_cache
        .retain(|k, _| k.uid != tex.image_uid || k.generation == tex.image_gen);
    st.insert_tex(key, view.clone(), charge);
    Ok((view, key, None))
}

fn combine_cached_multi_view(
    device: &Device,
    st: &mut SessionState,
    refs: &[&SampledImage],
) -> io::Result<SampledImage> {
    if refs.len() == 1 {
        return Ok(refs[0].clone());
    }
    if refs.len() <= 8 {
        let mut gens = [0u64; 8];
        for (i, v) in refs.iter().enumerate() {
            gens[i] = v.descriptor_generation();
        }
        let len = refs.len() as u8;
        if let Some(pos) = st
            .multi_view_cache
            .iter()
            .position(|e| e.len == len && e.gens[..refs.len()] == gens[..refs.len()])
        {
            if pos != 0 {
                st.multi_view_cache[..=pos].rotate_right(1);
            }
            return Ok(st.multi_view_cache[0].view.clone());
        }
        let combined = device.sample_multi(refs)?;
        if st.multi_view_cache.len() >= 64 {
            st.multi_view_cache.pop();
        }
        st.multi_view_cache.insert(
            0,
            CachedMultiView {
                gens,
                len,
                view: combined.clone(),
            },
        );
        return Ok(combined);
    }
    device.sample_multi(refs)
}

fn resolve_draw_texture(
    device: &Device,
    budget: &Arc<AtomicUsize>,
    st: &mut SessionState,
    textures: &[abi::BoundTexture],
    sampled_rt_res: &mut Vec<(u64, Handle)>,
    sampler_map: Option<&[usize]>,
) -> io::Result<Option<SampledImage>> {
    if let Some(slots) = sampler_map {
        // Resolve every original resource before compacting the sampler table.
        // Even inactive views retain the original RAW/WAR reservation fences.
        if textures.len() <= 8 && slots.len() <= 8 {
            let mut views_buf: [Option<SampledImage>; 8] = std::array::from_fn(|_| None);
            for (idx, t) in textures.iter().enumerate() {
                let (view, _, rt) = resolve_single_texture(device, budget, st, t)?;
                if let Some(res) = rt {
                    sampled_rt_res.push((res, t.bo));
                }
                views_buf[idx] = Some(view);
            }
            if slots.is_empty() {
                return Ok(None);
            }
            if slots.len() == 1 {
                let v = views_buf
                    .get_mut(slots[0])
                    .and_then(Option::take)
                    .ok_or_else(|| refused!())?;
                return Ok(Some(v));
            }
            let mut refs_buf = [std::mem::MaybeUninit::<&SampledImage>::uninit(); 8];
            for (out_i, &src_i) in slots.iter().enumerate() {
                let v = views_buf
                    .get(src_i)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| refused!())?;
                refs_buf[out_i].write(v);
            }
            // SAFETY: `0..slots.len()` initialized above.
            let refs: &[&SampledImage] = unsafe {
                std::slice::from_raw_parts(refs_buf.as_ptr().cast::<&SampledImage>(), slots.len())
            };
            return combine_cached_multi_view(device, st, refs).map(Some);
        }
        let mut views = Vec::with_capacity(textures.len());
        for t in textures {
            let (view, _, rt) = resolve_single_texture(device, budget, st, t)?;
            if let Some(res) = rt {
                sampled_rt_res.push((res, t.bo));
            }
            views.push(view);
        }
        if slots.is_empty() {
            return Ok(None);
        }
        let selected = slots
            .iter()
            .map(|&i| views.get(i).ok_or(io::ErrorKind::InvalidInput))
            .collect::<Result<Vec<_>, _>>()?;
        return combine_cached_multi_view(device, st, &selected).map(Some);
    }
    if textures.is_empty() {
        return Ok(None);
    }
    if textures.len() == 1 {
        let (view, _, rt) = resolve_single_texture(device, budget, st, &textures[0])?;
        if let Some(r) = rt {
            sampled_rt_res.push((r, textures[0].bo));
        }
        return Ok(Some(view));
    }
    if textures.len() <= 8 {
        let mut keys_buf = [std::mem::MaybeUninit::<TexKey>::uninit(); 8];
        if textures
            .iter()
            .all(|t| t.is_render_target == 0 && t.image_gen <= 1)
        {
            let mut keys_ok = true;
            for (idx, t) in textures.iter().enumerate() {
                if let Ok((_, _, skey)) = map_sampler(t) {
                    keys_buf[idx].write(TexKey {
                        image: TexImageKey {
                            uid: t.image_uid,
                            generation: t.image_gen,
                            base_offset: t.mip_offsets[0],
                            width: t.width,
                            height: t.height,
                            mip_count: t.mip_count,
                            base_layer: t.base_layer,
                            layer_count: t.layer_count,
                            format: t.format,
                            view_type: t.view_type,
                        },
                        sampler: skey,
                    });
                } else {
                    keys_ok = false;
                    break;
                }
            }
            if keys_ok {
                // SAFETY: all `textures.len()` entries were initialized above and `TexKey: Copy`.
                let keys_slice: &[TexKey] = unsafe {
                    std::slice::from_raw_parts(keys_buf.as_ptr().cast::<TexKey>(), textures.len())
                };
                if let Some(pos) = st
                    .multi_tex_cache
                    .iter()
                    .position(|e| e.keys.as_slice() == keys_slice)
                {
                    if pos != 0 {
                        st.multi_tex_cache[..=pos].rotate_right(1);
                    }
                    return Ok(Some(st.multi_tex_cache[0].view.clone()));
                }
            }
        }
        let mut views_buf: [Option<SampledImage>; 8] = std::array::from_fn(|_| None);
        let mut all_static = true;
        for (idx, t) in textures.iter().enumerate() {
            let (v, k, rt) = resolve_single_texture(device, budget, st, t)?;
            if let Some(r) = rt {
                sampled_rt_res.push((r, t.bo));
                all_static = false;
            }
            views_buf[idx] = Some(v);
            keys_buf[idx].write(k);
        }
        // SAFETY: `0..textures.len()` were initialized in the loop above and `TexKey: Copy`.
        let keys_slice: &[TexKey] = unsafe {
            std::slice::from_raw_parts(keys_buf.as_ptr().cast::<TexKey>(), textures.len())
        };
        if all_static
            && let Some(pos) = st
                .multi_tex_cache
                .iter()
                .position(|e| e.keys.as_slice() == keys_slice)
        {
            if pos != 0 {
                st.multi_tex_cache[..=pos].rotate_right(1);
            }
            return Ok(Some(st.multi_tex_cache[0].view.clone()));
        }
        let mut refs_buf = [std::mem::MaybeUninit::<&SampledImage>::uninit(); 8];
        for idx in 0..textures.len() {
            refs_buf[idx].write(views_buf[idx].as_ref().unwrap());
        }
        // SAFETY: `0..textures.len()` initialized above.
        let refs: &[&SampledImage] = unsafe {
            std::slice::from_raw_parts(refs_buf.as_ptr().cast::<&SampledImage>(), textures.len())
        };
        let combined = combine_cached_multi_view(device, st, refs)?;
        if all_static {
            if st.multi_tex_cache.len() >= MULTI_TEX_CACHE_CAP {
                st.multi_tex_cache.pop();
            }
            st.multi_tex_cache.insert(
                0,
                CachedMultiTex {
                    keys: keys_slice.to_vec(),
                    view: combined.clone(),
                },
            );
        }
        return Ok(Some(combined));
    }
    let mut views = Vec::with_capacity(textures.len());
    let mut keys = Vec::with_capacity(textures.len());
    let mut all_static = true;
    for t in textures {
        let (v, k, rt) = resolve_single_texture(device, budget, st, t)?;
        if let Some(r) = rt {
            sampled_rt_res.push((r, t.bo));
            all_static = false;
        }
        views.push(v);
        keys.push(k);
    }
    if all_static && let Some(pos) = st.multi_tex_cache.iter().position(|e| e.keys == keys) {
        if pos != 0 {
            st.multi_tex_cache[..=pos].rotate_right(1);
        }
        return Ok(Some(st.multi_tex_cache[0].view.clone()));
    }
    let refs: Vec<&SampledImage> = views.iter().collect();
    let combined = device.sample_multi(&refs)?;
    if all_static {
        if st.multi_tex_cache.len() >= MULTI_TEX_CACHE_CAP {
            st.multi_tex_cache.pop();
        }
        st.multi_tex_cache.insert(
            0,
            CachedMultiTex {
                keys,
                view: combined.clone(),
            },
        );
    }
    Ok(Some(combined))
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
    let blend = if lacks_alpha(format) {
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
fn read_bound(bound: &abi::BoundUbo, out: &mut [u8], st: &mut SessionState) -> io::Result<()> {
    let len = out
        .len()
        .min(usize::try_from(bound.range).unwrap_or(usize::MAX));
    if bound.set == PUSH_SET {
        if len != 0 {
            if bound.bo.is_null() {
                return Err(refused!());
            }
            // SAFETY: the caller keeps `range` bytes there during submission.
            let bytes = unsafe { std::slice::from_raw_parts(bound.bo.cast::<u8>(), len) };
            out[..len].copy_from_slice(bytes);
        }
        return Ok(());
    }
    if bound.bo.is_null() || !bound.bo.cast::<Buffer>().is_aligned() {
        return Err(refused!());
    }
    // SAFETY: caller keeps BO live during submission.
    let bo = unsafe { &*bound.bo.cast::<Buffer>() };
    let len = len.min(bo.size().saturating_sub(bound.offset) as usize);
    if len != 0 {
        st.read_uniforms(bo, bound.offset, &mut out[..len])?;
    }
    Ok(())
}

fn build_uniforms(
    prog: &VkProgram,
    ubos: &[abi::BoundUbo],
    st: &mut SessionState,
) -> io::Result<InlineUniforms> {
    let n_words = prog.inner.program.uniform_words();
    let mut words = InlineUniforms::zeroed(n_words);
    if prog.ubos.is_empty() {
        return Ok(words);
    }
    // Read each buffer once, up to the last byte that the program needs.
    // Most programs need little enough for the stack.
    let total: usize = prog.ubo_max_bytes.iter().sum();
    let mut small = [0u8; 512];
    let mut large = Vec::new();
    let bytes = if total <= small.len() {
        &mut small[..total]
    } else {
        large = std::mem::take(&mut st.scratch);
        large.clear();
        large.resize(total, 0);
        &mut large[..]
    };
    let mut starts = [0usize; abi::MAX_UBOS];
    let mut at = 0;
    let mut read = Ok(());
    for (i, (&(set, binding), &len)) in prog.ubos.iter().zip(&prog.ubo_max_bytes).enumerate() {
        starts[i] = at;
        read = match ubos.iter().find(|u| u.set == set && u.binding == binding) {
            Some(bound) => read_bound(bound, &mut bytes[at..at + len], st),
            None => Err(refused!()),
        };
        if read.is_err() {
            break;
        }
        at += len;
    }
    if read.is_ok() {
        // The copies are in the order of their buffers.
        let mut i = 0;
        for copy in &prog.inner.uniform_copies {
            if prog.ubos[i] != (copy.set, copy.binding) {
                let of = |b: &(u32, u32)| *b == (copy.set, copy.binding);
                i = prog.ubos.iter().position(of).expect("a buffer per copy");
            }
            let from = starts[i] + copy.src_word as usize * 4;
            let to = copy.dst_word as usize;
            let len = copy.words as usize;
            let words = words.get_mut(to..to + len).ok_or_else(|| refused!())?;
            let (values, _) = bytes[from..from + len * 4].as_chunks::<4>();
            for (word, &value) in words.iter_mut().zip(values) {
                *word = f32::from_bits(u32::from_le_bytes(value));
            }
        }
    }
    if total > small.len() {
        st.scratch = large;
    }
    read.map(|()| words)
}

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

struct PreparedDraw<'a> {
    ordinal: u32,
    desc: &'a abi::DrawDesc,
    mesh: Option<Arc<GeneralMesh>>,
    coverage: Option<keep::Coverage>,
    shared: &'a Shared<'a>,
}

/// A draw while the states of those behind it are still collected.
struct ListedDraw<'a> {
    ordinal: u32,
    desc: &'a abi::DrawDesc,
    mesh: Option<Arc<GeneralMesh>>,
    coverage: Option<keep::Coverage>,
    /// The number of its state.
    shared: usize,
}

impl<'a> ListedDraw<'a> {
    fn with(self, states: &'a [Shared<'a>]) -> PreparedDraw<'a> {
        PreparedDraw {
            ordinal: self.ordinal,
            desc: self.desc,
            mesh: self.mesh,
            coverage: self.coverage,
            shared: &states[self.shared],
        }
    }
}

/// What a draw has in common with those behind it that only read other vertices.
struct Shared<'a> {
    prog: &'a VkProgram,
    shader: &'a Program,
    uniforms: InlineUniforms,
    texture: Option<SampledImage>,
    state: RasterState,
    blends: [BlendMode; 8],
    masks: [u8; 8],
    /// Where the samples are counted.
    counter: Option<&'a Occlusion>,
    /// The mesh of the first of them, if the GPU reads its vertices in place.
    base: Option<Base>,
}

struct Base {
    mesh: Arc<GeneralMesh>,
    /// The first vertex in the buffers of the application.
    vertex: i64,
}

impl<'a> std::ops::Deref for PreparedDraw<'a> {
    type Target = Shared<'a>;
    fn deref(&self) -> &Shared<'a> {
        self.shared
    }
}

/// Whether two draws differ at most in which vertices and instances they have.
fn same_state(a: &abi::DrawDesc, b: &abi::DrawDesc) -> bool {
    let lists = |d: &abi::DrawDesc| (d.ubos, d.ubo_count, d.textures, d.texture_count);
    let inputs = |d: &abi::DrawDesc| {
        let counts = (d.vb_count, d.attr_count, d.topology, d.primitive_restart);
        (counts, d.ib_bo, d.ib_offset, d.ib_end, d.index_width)
    };
    let raster = |d: &abi::DrawDesc| {
        let place = (d.viewport, d.depth_range, d.scissor);
        (place, d.cull_mode, d.front_face, d.blend_count)
    };
    let depth = |d: &abi::DrawDesc| {
        let test = (d.depth_test, d.depth_write, d.depth_compare, d.stencil_test);
        (test, d.depth_bias_enable, d.depth_bias)
    };
    // Compare only those entries that are in use.
    let vbs = (a.vb_count as usize).min(abi::MAX_VERTEX_BINDINGS);
    let attrs = (a.attr_count as usize).min(abi::MAX_VERTEX_ATTRS);
    let blends = (a.blend_count as usize).min(abi::MAX_COLOR_ATTACHMENTS);
    a.program == b.program
        && lists(a) == lists(b)
        && inputs(a) == inputs(b)
        && a.vbs[..vbs] == b.vbs[..vbs]
        && a.attrs[..attrs] == b.attrs[..attrs]
        && raster(a) == raster(b)
        && depth(a) == depth(b)
        && a.stencil == b.stencil
        && a.stencil_back == b.stencil_back
        && a.blends[..blends] == b.blends[..blends]
        && a.blend_constants == b.blend_constants
}

/// The smallest and the largest index.
fn index_range(kind: IndexType, bytes: &[u8]) -> Option<(usize, usize)> {
    let of = |(lo, hi): (u32, u32)| (lo as usize, hi as usize);
    let ends = |(lo, hi): (u32, u32), v: u32| (lo.min(v), hi.max(v));
    let start = (u32::MAX, 0);
    match kind {
        IndexType::U8 => {
            let (mut lo, mut hi) = (u8::MAX, 0);
            for &v in bytes {
                (lo, hi) = (lo.min(v), hi.max(v));
            }
            Some((usize::from(lo), usize::from(hi)))
        }
        IndexType::U16 => {
            let (mut lo, mut hi) = (u16::MAX, 0);
            for &v in bytes.as_chunks::<2>().0 {
                let v = u16::from_le_bytes(v);
                (lo, hi) = (lo.min(v), hi.max(v));
            }
            Some((usize::from(lo), usize::from(hi)))
        }
        IndexType::U32 => {
            let words = bytes.as_chunks::<4>().0.iter();
            Some(of(words.fold(start, |r, &v| ends(r, u32::from_le_bytes(v)))))
        }
        IndexType::None => None,
    }
}

/// Vertices of a direct mesh whose indices have this width.
fn most_vertices(kind: IndexType) -> usize {
    match kind {
        IndexType::U8 => usize::from(u8::MAX) + 1,
        IndexType::U16 => usize::from(u16::MAX),
        IndexType::U32 | IndexType::None => 6 * g31_linux::MAX_MESH_PASS_TRIANGLES,
    }
}

/// Which vertices and indices of the buffers of another draw a draw reads.
#[derive(Debug, PartialEq, Eq)]
struct Part {
    /// Vertices from the first one of the other draw to the first one here.
    by: i32,
    vertices: usize,
    /// The number of the first vertex in the indices, and where these start.
    first: u32,
    at: u64,
    indices: usize,
}

/// `draw` has the state of a draw that starts at `vertex` and whose indices are
/// of this `kind`, in a buffer of `size` bytes. `range` finds the ends of them.
/// None if the draw takes a closer look.
fn part_of(
    draw: &abi::DrawDesc,
    vertex: i64,
    kind: IndexType,
    size: u64,
    range: impl FnOnce(u64, usize) -> io::Result<Option<(usize, usize)>>,
) -> io::Result<Option<Part>> {
    let corners = primitive_of(draw.topology).vertices();
    if draw.instances != 1 {
        return Ok(None);
    }
    let count = draw.count as usize;
    let (vertices, start, first, at, indices) = if !draw.ib_bo.is_null() {
        let width = kind.byte_width();
        let count = count / corners * corners;
        let at = draw.ib_offset + u64::from(draw.first) * width as u64;
        let len = count * width;
        if count == 0 || at + len as u64 > draw.ib_end.min(size) {
            return Ok(None);
        }
        let Some((lo, hi)) = range(at, len)? else {
            return Ok(None);
        };
        let first = lo.min((hi + 1).saturating_sub(corners));
        let vertices = (hi - first + 1).max(corners);
        if vertices > most_vertices(kind) || GeneralMesh::is_sparse(hi - lo + 1, count, 1) {
            return Ok(None);
        }
        let start = i64::from(draw.vertex_offset) + first as i64;
        (vertices, start, first as u32, at, count)
    } else if matches!(draw.topology, 2 | 4 | 5) {
        let indices = corners * (count + 1).saturating_sub(corners);
        if count > ASSEMBLED_VERTICES {
            return Ok(None);
        }
        (count, i64::from(draw.first), 0, 0, indices)
    } else {
        let vertices = count / corners * corners;
        if vertices > most_vertices(IndexType::None) {
            return Ok(None);
        }
        (vertices, i64::from(draw.first), 0, 0, 0)
    };
    if vertices == 0 || start < 0 {
        return Ok(None);
    }
    // A vertex at the very end of its buffer can be shorter than the others.
    let end = |vb: &abi::BoundVb| {
        let bytes = (start + vertices as i64).checked_mul(vb.stride.into())?;
        vb.offset.checked_add_signed(bytes)
    };
    let used = &draw.vbs[..(draw.vb_count as usize).min(abi::MAX_VERTEX_BINDINGS)];
    if !used
        .iter()
        .all(|vb| end(vb).is_some_and(|end| end <= vb.end))
    {
        return Ok(None);
    }
    Ok(i32::try_from(start - vertex).ok().map(|by| Part {
        by,
        vertices,
        first,
        at,
        indices,
    }))
}

/// The mesh of `draw`, which has the state of the draws of `base`. None if that
/// takes a closer look.
fn mesh_like(
    st: &mut SessionState,
    base: &Base,
    draw: &abi::DrawDesc,
) -> io::Result<Option<Arc<GeneralMesh>>> {
    let kind = base.mesh.index_type();
    // SAFETY: the mesh of `base` has the same buffer with indices, if there is
    // one, and the caller keeps it.
    let buffer = unsafe { draw.ib_bo.cast::<Buffer>().as_ref() };
    let size = buffer.map_or(0, Buffer::size);
    let range = |at, len| {
        let buffer = buffer.ok_or_else(|| refused!())?;
        let bytes = InlineBuf::read_from(buffer, at, len, st)?;
        Ok(index_range(kind, bytes.as_slice()))
    };
    let Some(part) = part_of(draw, base.vertex, kind, size, range)? else {
        return Ok(None);
    };
    let Part {
        by,
        vertices,
        first,
        at,
        indices,
    } = part;
    let part = g31_linux::MeshPart {
        primitive: base.mesh.primitive(),
        by,
        vertices,
        indices: (indices != 0).then_some(g31_linux::PartIndices {
            offset: at,
            count: indices,
            first,
        }),
    };
    Ok(GeneralMesh::shifted(&base.mesh, part).map(Arc::new))
}

fn validate_snapshot(
    draw: &abi::DrawDesc,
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
mod keep;
mod kernel;
mod mark;
mod whole;
pub(super) use count::{
    create_vk_counter, destroy_vk_counter, read_vk_counter, submit_vk_counted_pass,
};
pub(super) use kernel::{
    compile_vk_kernel, destroy_vk_kernel, dispatch_vk, read_vk_buffer, vk_kernel_info,
};
pub(super) use mark::{destroy_vk_mark, mark_vk_session, poll_vk_mark};
use whole::Whole;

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
    draw: &abi::DrawDesc,
) -> io::Result<Option<Arc<GeneralMesh>>> {
    use g31_linux::{DirectBuf, MAX_DIRECT_BUFFERS, RawAttrFmt, RawAttrSpec};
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
        || !(1..=8).contains(&n_attrs)
    {
        return Ok(None);
    }
    let vb_count = (draw.vb_count as usize).min(abi::MAX_VERTEX_BINDINGS);
    let attr_count = (draw.attr_count as usize).min(abi::MAX_VERTEX_ATTRS);
    let mut specs = [RawAttrSpec {
        fmt: RawAttrFmt::Const([0; 4]),
        buf_idx: 0,
        offset: 0,
        stride: 0,
    }; 8];
    let mut ends = [0usize; 8];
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
        let Some(attr) = draw.attrs[..attr_count].iter().find(|a| a.location == loc) else {
            return Ok(None);
        };
        let Some(vb_idx) = (0..vb_count).find(|&i| draw.vbs[i].binding == attr.binding) else {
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

    let mut vb_gens = [0u64; MAX_DIRECT_BUFFERS];
    let mut vb_offsets = [0u64; MAX_DIRECT_BUFFERS];
    let mut vb_strides = [0u32; MAX_DIRECT_BUFFERS];
    let mut vb_ends = [0u64; MAX_DIRECT_BUFFERS];
    let mut vb_bindings = [0u32; MAX_DIRECT_BUFFERS];
    for (b, &vb_idx) in bindings[..n_bufs].iter().enumerate() {
        if vb_idx == NUMBERS {
            continue;
        }
        let vb = &draw.vbs[vb_idx];
        // SAFETY: validated aligned non-null BO above.
        vb_gens[b] = unsafe { &*vb.bo.cast::<Buffer>() }.generation();
        vb_offsets[b] = vb.offset;
        vb_strides[b] = vb.stride;
        vb_ends[b] = vb.end;
        vb_bindings[b] = vb.binding;
    }
    let ib_gen = if indexed {
        // SAFETY: validated aligned non-null BO above.
        unsafe { &*draw.ib_bo.cast::<Buffer>() }.generation()
    } else {
        0
    };
    let mut attrs_norm = [abi::VertexAttr::default(); abi::MAX_VERTEX_ATTRS];
    attrs_norm[..attr_count].copy_from_slice(&draw.attrs[..attr_count]);
    let cache_key = DirectMeshCacheKey {
        prog_id: prog.inner.program.id(),
        topology: draw.topology,
        n_bufs: n_bufs as u8,
        vb_gens,
        vb_offsets,
        vb_strides,
        vb_ends,
        vb_bindings,
        divisors,
        attr_count: attr_count as u8,
        attrs: attrs_norm,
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
            let mesh = Arc::new(mesh);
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
/// Primitives that one draw may turn into on the CPU, over all instances.
const MAX_EXPANDED_PRIMITIVES: usize = 1 << 18;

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
fn bind_inputs(prog: &VkProgram, draw: &abi::DrawDesc) -> io::Result<Vec<Option<Field>>> {
    let vbs = &draw.vbs[..(draw.vb_count as usize).min(abi::MAX_VERTEX_BINDINGS)];
    let attrs = &draw.attrs[..(draw.attr_count as usize).min(abi::MAX_VERTEX_ATTRS)];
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
    draw: &abi::DrawDesc,
    first_load: bool,
) -> io::Result<MeshResult> {
    let n_attrs = prog.inner.inputs.len();
    let primitive = primitive_of(draw.topology);
    let corners = primitive.vertices();
    if draw.instances == 0 || (draw.count as usize) < corners || !(1..=8).contains(&n_attrs) {
        return Ok(None);
    }
    if !first_load && let Some(mesh) = direct_mesh(st, device, prog, draw)? {
        return Ok(Some((mesh, None)));
    }
    let vb_count = (draw.vb_count as usize).min(abi::MAX_VERTEX_BINDINGS);
    let attr_count = (draw.attr_count as usize).min(abi::MAX_VERTEX_ATTRS);
    let mut vb_gens = [0u64; abi::MAX_VERTEX_BINDINGS];
    let mut vb_offsets = [0u64; abi::MAX_VERTEX_BINDINGS];
    let mut vb_ends = [0u64; abi::MAX_VERTEX_BINDINGS];
    let mut vb_strides = [0u32; abi::MAX_VERTEX_BINDINGS];
    let mut vb_rates = [0u32; abi::MAX_VERTEX_BINDINGS];
    let mut vb_divisors = [0u32; abi::MAX_VERTEX_BINDINGS];
    for i in 0..vb_count {
        let vb = &draw.vbs[i];
        if !vb.bo.is_null() && vb.bo.cast::<Buffer>().is_aligned() {
            // SAFETY: caller keeps BO live during submission.
            vb_gens[i] = unsafe { &*vb.bo.cast::<Buffer>() }.generation();
        }
        vb_offsets[i] = vb.offset;
        vb_ends[i] = vb.end;
        vb_strides[i] = vb.stride;
        vb_rates[i] = vb.rate;
        vb_divisors[i] = vb.divisor.max(1);
    }
    let ib_gen = if !draw.ib_bo.is_null() && draw.ib_bo.cast::<Buffer>().is_aligned() {
        // SAFETY: caller keeps BO live during submission.
        unsafe { &*draw.ib_bo.cast::<Buffer>() }.generation()
    } else {
        0
    };
    let mut attrs_norm = [abi::VertexAttr::default(); abi::MAX_VERTEX_ATTRS];
    attrs_norm[..attr_count].copy_from_slice(&draw.attrs[..attr_count]);
    let key = MeshKey {
        prog_id: prog.inner.program.id(),
        vb_gens,
        vb_offsets,
        vb_ends,
        vb_strides,
        vb_rates,
        vb_divisors,
        vb_count: vb_count as u32,
        attrs: attrs_norm,
        attr_count: attr_count as u32,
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
    // Compact sparse `u32` (or wide `u16`) indices into `0..distinct` so
    // draws referencing e.g. `0..256` and `65536..65792` run on the fast
    // hardware `GeneralMesh` path (preserving `r62` `gl_InstanceIndex`)
    // instead of falling back to CPU `expand_draw_tris`.
    let mut unique: Vec<u32> = Vec::new();
    let range = (max_v - min_v) as usize;
    let sparse = range >= usize::from(u16::MAX)
        || GeneralMesh::is_sparse(range + 1, list.len(), draw.instances as usize);
    let list = if sparse {
        let mut map: HashMap<u32, u32> = HashMap::with_capacity(list.len().min(4096));
        let mut remapped: Vec<u32> = Vec::with_capacity(list.len());
        for i in 0..list.len() {
            let vertex = list.relative(i) as u32 + min_v;
            let next = unique.len() as u32;
            let id = *map.entry(vertex).or_insert(next);
            if id == next {
                if unique.len() >= usize::from(u16::MAX) {
                    return Ok(None);
                }
                unique.push(vertex);
            }
            remapped.push(id);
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

    let mut data: [Option<Elements>; abi::MAX_VERTEX_BINDINGS] = std::array::from_fn(|_| None);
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
    let indices_len = list.len();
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
    for i in 0..list.len() {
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

#[derive(Default)]
struct ExpandedTris {
    points: Vec<[[f32; 2]; 3]>,
    z: Vec<[f32; 3]>,
    w: Vec<[f32; 3]>,
    extra: Vec<[[[f32; 4]; 3]; 3]>,
    /// Primitives of one instance.
    per_instance: usize,
}

impl ExpandedTris {
    /// The instance that primitive `i` belongs to, if the shader reads it.
    fn instance(&self, p: &PreparedDraw<'_>, i: usize) -> u32 {
        if p.shader.reads_instance_id() {
            p.desc
                .first_instance
                .wrapping_add((i / self.per_instance) as u32)
        } else {
            0
        }
    }
}

/// The primitives of each draw, none for one that this path cannot make.
fn expand_draws(draws: &[PreparedDraw<'_>], owned: &[ImageWrite]) -> Vec<ExpandedTris> {
    draws
        .iter()
        .map(|p| {
            expand_draw_tris(p.prog, p.desc, owned).unwrap_or_else(|e| {
                report(format_args!("a draw was left out: {e}"));
                ExpandedTris::default()
            })
        })
        .collect()
}

fn expand_draw_tris(
    prog: &VkProgram,
    draw: &abi::DrawDesc,
    owned: &[ImageWrite],
) -> io::Result<ExpandedTris> {
    let n_attrs = prog.inner.inputs.len();
    if n_attrs > 4 {
        return Err(unsupported!());
    }
    let bound = bind_inputs(prog, draw)?;
    let mut read = |bo: &Buffer, at: u64, dst: &mut [u8]| bo.read_owned(at, dst, owned);
    let (count, indices) = read_indices(&mut read, draw)?;
    let corners = primitive_of(draw.topology).vertices();
    let (list, max_v) = read_primitives(draw, count, indices.as_ref().map(|(_, b)| b.as_slice()))?;
    let min_v = list.iter().copied().min().unwrap_or(0);
    let mut out = ExpandedTris {
        points: Vec::new(),
        z: Vec::new(),
        w: Vec::new(),
        extra: Vec::new(),
        per_instance: (list.len() / corners).max(1),
    };
    if list.is_empty() || draw.instances == 0 {
        return Ok(out);
    }
    let steps = |f: &Field| draw.vbs[f.vb].rate == 1;
    let mut data: [Option<Elements>; abi::MAX_VERTEX_BINDINGS] = std::array::from_fn(|_| None);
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
        let (first, count) = if steps(field) {
            instance_elements(draw, vb.divisor.max(1))
        } else {
            (min_v, (max_v - min_v) as usize + 1)
        };
        data[field.vb] = Some(Elements::read(&mut read, vb, first, count, end_of_last)?);
    }
    let n_tris = out
        .per_instance
        .checked_mul(draw.instances as usize)
        .filter(|&n| n <= MAX_EXPANDED_PRIMITIVES)
        .ok_or_else(|| unsupported!())?;
    let want_extra = n_attrs > 1;
    out.points.reserve(n_tris);
    out.z.reserve(n_tris);
    out.w.reserve(n_tris);
    out.extra.reserve(if want_extra { n_tris } else { 0 });
    for instance in 0..draw.instances {
        for primitive in list.chunks_exact(corners) {
            // Points and lines have their last vertex several times.
            let vertices: [u32; 3] = std::array::from_fn(|i| primitive[i.min(corners - 1)]);
            let mut p = [[0.0f32; 2]; 3];
            let mut pz = [0.0f32; 3];
            let mut pw = [1.0f32; 3];
            let mut ex = [[[0.0f32; 4]; 3]; 3];
            for (vi, vertex) in vertices.into_iter().enumerate() {
                for (slot, input) in bound.iter().enumerate() {
                    let f = floats(match input {
                        None => vertex_number(vertex),
                        Some(f) => {
                            let element = if steps(f) {
                                instance / draw.vbs[f.vb].divisor.max(1)
                            } else {
                                vertex - min_v
                            };
                            data[f.vb].as_ref().unwrap().get(element as usize, f)
                        }
                    });
                    if slot == 0 {
                        p[vi] = [f[0], f[1]];
                        pz[vi] = f[2];
                        pw[vi] = f[3];
                    } else {
                        ex[slot - 1][vi] = f;
                    }
                }
            }
            out.points.push(p);
            out.z.push(pz);
            out.w.push(pw);
            if want_extra {
                out.extra.push(ex);
            }
        }
    }
    Ok(out)
}

fn try_promote_clear(first: &PreparedDraw<'_>, size: [u32; 2], color_count: usize) -> bool {
    let prog = first.shader;
    let slots = ((1u16 << color_count) - 1) as u8;
    if prog.may_discard()
        || prog.restores_depth()
        || prog.writes_depth()
        || prog.reads_tile()
        || (prog.output_mask() & slots) != slots
    {
        return false;
    }
    if first.state.primitive != Primitive::Triangles
        || first.state.depth.is_some()
        || first.state.stencil.is_some()
        || first.state.cull_front
        || first.state.cull_back
        || first.state.alpha_to_coverage
    {
        return false;
    }
    for i in 0..color_count {
        if first.blends[i] != BlendMode::Replace || (first.masks[i] & 0xf) != 0xf {
            return false;
        }
    }
    let full = [0, 0, size[0] as i32, size[1] as i32];
    if first.state.viewport.is_some_and(|v| v != full)
        || first
            .state
            .scissor
            .is_some_and(|s| s[0] > 0 || s[1] > 0 || s[2] < full[2] || s[3] < full[3])
    {
        return false;
    }
    let Some(keep::Coverage::Pair(raw)) = first.coverage else {
        return false;
    };
    let Some(aff) = prog.affine_pos2d() else {
        return false;
    };
    if !aff
        .z
        .eval(&first.uniforms)
        .is_some_and(|z| (z * aff.inv_w).abs() <= 1.)
    {
        return false;
    }
    let mut out = [[[0.0f32; 2]; 3]; 2];
    for ti in 0..2 {
        for vi in 0..3 {
            let Some(p) = aff.eval(raw[ti][vi], &first.uniforms) else {
                return false;
            };
            out[ti][vi] = p;
        }
    }
    two_tris_cover_unit_square(out)
}

fn depth_format(d: &abi::DepthAttachment, msaa: bool) -> io::Result<DepthFormat> {
    if d.reserved == [0; 2]
        && d.offset.is_multiple_of(64)
        && d.load_op <= abi::LOAD_OP_DONT_CARE
        && d.stencil_load_op <= abi::LOAD_OP_DONT_CARE
        && (0.0..=1.0).contains(&d.clear_depth)
    {
        match d.format {
            abi::DEPTH_D24S8 => return Ok(DepthFormat::D24S8),
            abi::DEPTH_D16
                if !msaa && d.stencil_load_op == abi::LOAD_OP_DONT_CARE && d.clear_stencil == 0 =>
            {
                return Ok(DepthFormat::D16);
            }
            _ => (),
        }
    }
    Err(refused!())
}

// Validate the exact suballocation before acquiring any image leases. Depth
// sampling and writeback must agree even for odd widths and the last row.
fn d16_span(d: &abi::DepthAttachment, size: [u32; 2], layout: StorageLayout, bytes: u64) -> bool {
    layout == StorageLayout::Linear
        && size.into_iter().all(|n| (1..=16384).contains(&n))
        && d.stride.is_multiple_of(64)
        && d.stride >= 2 * size[0]
        && d.stride
            .checked_mul(size[1])
            .and_then(|plane| d.offset.checked_add(u64::from(plane)))
            .is_some_and(|end| end <= bytes)
}

fn valid_msaa4(
    size: [u32; 2],
    colors: &[abi::ColorAttachment],
    depth: Option<&abi::DepthAttachment>,
    coverage: &[abi::Coverage4],
) -> bool {
    let [c] = colors else { return false };
    [c.width, c.height] == size
        && matches!(c.format, VK_FMT_R8G8B8A8_UNORM | VK_FMT_B8G8R8A8_UNORM)
        && c.load_op <= abi::LOAD_OP_DONT_CARE
        && depth.is_none_or(|d| depth_format(d, true).is_ok())
        && coverage
            .iter()
            .all(|s| s.mask <= 15 && s.alpha_to_coverage <= 1)
}

/// Try the direct `Device::try_submit_fast_draws` path for 1-2 draw
/// single-sample Vulkan passes (bypassing `PreparedLists`, `Lists`, `Plan`,
/// and `CodeBudget`). Returns `Ok(None)` without mutating leases so callers
/// fall back cleanly to `packed_draws` + `submit_lists_deferred_waits_opts`.
#[allow(clippy::too_many_arguments)]
fn try_fast_packed_draws(
    pooled: &Device,
    prepared: &[PreparedDraw<'_>],
    size: [u32; 2],
    stride: u32,
    clear: ClearColor,
    prior: Option<&SampledImage>,
    target: ColorAttachment<'_>,
    offset: u64,
    ds: Option<DepthStencil<'_>>,
    wait_refs: &[&Fence],
    owned_writes: &[ImageWrite],
    opts: ListSubmitOpts,
) -> io::Result<Option<Fence>> {
    let total = prepared.len() + usize::from(prior.is_some());
    if total > 2 {
        return Ok(None);
    }
    let submit = |draws: &[ListDraw<'_>]| {
        pooled.try_submit_fast_draws(
            size,
            stride,
            clear,
            draws,
            target,
            offset,
            ds,
            &[],
            wait_refs,
            None,
            owned_writes,
            None,
            opts,
        )
    };
    match list_of(prepared, prior) {
        Some(draws) => submit(&draws),
        None => Ok(None),
    }
}

/// All draws of a pass, if they have meshes. In front of them one that reads
/// every pixel of the earlier picture, so that the store keeps those that no
/// draw touches.
fn list_of<'a>(
    prepared: &'a [PreparedDraw<'_>],
    prior: Option<&'a SampledImage>,
) -> Option<Vec<ListDraw<'a>>> {
    if prepared.is_empty() {
        return None;
    }
    let mut draws = Vec::with_capacity(prepared.len() + 1);
    if let Some(view) = prior {
        let program = color_preload_program().ok()?;
        let state = RasterState::default();
        draws.push(whole::cover(program, &[], Some(view), state));
    }
    for draw in whole::meshes(prepared) {
        draws.push(draw?);
    }
    Some(draws)
}

/// The same with clears between the draws, for several images or samples.
fn ops_of<'a>(
    prepared: &'a [PreparedDraw<'_>],
    before: Option<RectClear>,
    clears: &[InlineClear],
) -> Option<Vec<PassOp<'a>>> {
    let clear = |slot: Option<u8>, clear: RectClear| {
        let mut masks = [0; 8];
        if let Some(mask) = slot.and_then(|slot| masks.get_mut(usize::from(slot))) {
            *mask = clear.color_mask;
        }
        PassOp::Clear { clear, masks }
    };
    let mut clears = clears
        .iter()
        .filter(|c| c.2.scissor.is_none_or(|r| r[2] > 0 && r[3] > 0))
        .peekable();
    let mut ops = Vec::with_capacity(prepared.len() + 1);
    ops.extend(before.map(|c| clear(None, c)));
    for (p, draw) in prepared.iter().zip(whole::meshes(prepared)) {
        while let Some(&(_, slot, c)) = clears.next_if(|c| c.0 <= p.ordinal) {
            ops.push(clear(slot, c));
        }
        ops.push(PassOp::Draw {
            draw: draw?,
            blend: &p.blends,
            masks: p.masks,
        });
    }
    ops.extend(clears.map(|&(_, slot, c)| clear(slot, c)));
    Some(ops)
}

fn packed_draws<'a>(
    prepared: &'a [PreparedDraw<'_>],
    size: [u32; 2],
    stride: u32,
    clear: ClearColor,
    depth: bool,
    prior: Option<&'a SampledImage>,
) -> Option<PreparedLists<'a>> {
    if prepared.len() + usize::from(prior.is_some()) > MAX_PACKED_DRAWS
        || prepared.iter().any(|p| p.counter.is_some())
    {
        return None;
    }
    let list_draws = list_of(prepared, prior)?;
    PreparedLists::prepare_draws(size, stride, clear, &list_draws, depth)
        .ok()
        .flatten()
}

// The native pass keeps its initial load and final store. Rectangle positions
// refer to original draws, even when zero-count draws disappear in preparation.
fn check_depth_clears(
    clears: &[abi::DepthClear],
    size: [u32; 2],
    draws: u32,
    d16: bool,
) -> io::Result<()> {
    if !clears.is_empty()
        && (!d16
            || clears.len() > abi::MAX_DEPTH_CLEARS
            || size.into_iter().any(|n| !(1..=16384).contains(&n))
            || !clears.is_sorted_by_key(|c| c.before_draw)
            || clears.iter().any(|c| {
                c.before_draw > draws
                    || !(0.0..=1.0).contains(&c.depth)
                    || !g31_abi::rect_fits(c.rect, size)
            }))
    {
        return Err(refused!());
    }
    Ok(())
}

/// A clear of a rectangle in front of the draw with this number, and the slot
/// of the color that it clears.
type InlineClear = (u32, Option<u8>, RectClear);

/// Put the clears of the depth between the others.
fn with_depth_clears(others: &mut Vec<InlineClear>, clears: &[abi::DepthClear]) {
    others.extend(clears.iter().map(|c| {
        let clear = RectClear {
            depth: Some(c.depth),
            scissor: Some(c.rect.map(|n| n as i32)),
            ..Default::default()
        };
        (c.before_draw, None, clear)
    }));
    others.sort_by_key(|c| c.0);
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
        st.multi_tex_cache.clear();
        st.multi_view_cache.clear();
        st.rt_view_cache.clear();
        st.direct_mesh_cache.clear();
        st.mesh_cache.clear();
        st.mesh_seen.clear();
        st.blit_tmp.clear();
        st.depth_only_color = None;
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

    fn submit(
        &self,
        pass: &abi::PassDesc,
        coverage: Option<&[abi::Coverage4]>,
        resolve: Option<&abi::ColorAttachment>,
        clears: &[abi::DepthClear],
        counters: &[Option<&Occlusion>],
    ) -> i32 {
        let result = self.submit_or_clear(pass, coverage, resolve, clears, counters);
        // They were for this pass only.
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.clear_words = None;
        result
    }

    fn submit_or_clear(
        &self,
        pass: &abi::PassDesc,
        coverage: Option<&[abi::Coverage4]>,
        resolve: Option<&abi::ColorAttachment>,
        clears: &[abi::DepthClear],
        counters: &[Option<&Occlusion>],
    ) -> i32 {
        let result = self.attempt(|again| {
            submit_pass_inner(self, pass, coverage, resolve, clears, counters, again)
        });
        match result {
            Ok(false) if resolve.is_some() => return g31_abi::VK_RESOLVE_LAYERED,
            Ok(_) => return 0,
            Err(e) => {
                self.outcome("a render pass", Err::<(), _>(e));
            }
        }
        // Later passes count on the clears at least.
        let empty = abi::PassDesc {
            draw_count: 0,
            draws: std::ptr::null(),
            ..*pass
        };
        let samples = coverage.map(|_| &[][..]);
        let _ = submit_pass_inner(self, &empty, samples, None, &[], &[], true);
        match self.health() {
            0 if resolve.is_some() => g31_abi::VK_RESOLVE_LAYERED,
            health => health,
        }
    }
}

/// The sizes of textures that a shader asks for.
fn put_sizes(
    sizes: &[SpirvTextureSize],
    samplers: &[SpirvSampler],
    textures: &[abi::BoundTexture],
    uniforms: &mut [f32],
) {
    for size in sizes {
        let image = |s: &SpirvSampler| (s.img_set, s.img_binding);
        let slot = samplers
            .iter()
            .position(|s| image(s) == (size.img_set, size.img_binding));
        let Some(t) = slot.and_then(|slot| textures.get(slot)) else {
            continue;
        };
        let dims = match size.levels {
            true => [t.mip_count; 3],
            false => [t.width, t.height, t.layer_count.max(1)],
        };
        let to = uniforms.iter_mut().skip(size.dst_word as usize);
        for (to, dim) in to.zip(dims).take(size.components.into()) {
            *to = f32::from_bits(dim);
        }
    }
}

/// `counters` has one entry for each draw if some of them count samples, else
/// none at all. `again` marks the second attempt after memory ran out.
fn submit_pass_inner(
    session: &VkSession,
    pass: &abi::PassDesc,
    coverage: Option<&[abi::Coverage4]>,
    resolve: Option<&abi::ColorAttachment>,
    clears: &[abi::DepthClear],
    counters: &[Option<&Occlusion>],
    again: bool,
) -> io::Result<bool> {
    let depth_only = pass.color_count == 0;
    if pass.color_count as usize > abi::MAX_COLOR_ATTACHMENTS
        || (!depth_only && (pass.colors.is_null() || !pass.colors.is_aligned()))
        || (depth_only && (pass.depth.is_null() || coverage.is_some()))
        || !pass.draws.is_aligned()
        || !pass.depth.is_aligned()
    {
        return Err(refused!());
    }
    // SAFETY: the caller borrows every non-null attachment for this call.
    let depth = unsafe { pass.depth.as_ref() };
    let format = depth
        .map(|d| depth_format(d, coverage.is_some()))
        .transpose()?;
    let d16 = format == Some(DepthFormat::D16);
    if let Some(d) = depth
        && (d.bo.is_null() || !d.bo.cast::<Buffer>().is_aligned())
    {
        return Err(refused!());
    }
    let draws = if pass.draw_count == 0 {
        &[][..]
    } else {
        if pass.draws.is_null() {
            return Err(refused!());
        }
        unsafe { std::slice::from_raw_parts(pass.draws, pass.draw_count as usize) }
    };
    let size = [pass.width, pass.height];
    let msaa = coverage.is_some();
    let counted = !counters.is_empty();
    if counted && (counters.len() != draws.len() || resolve.is_some()) {
        return Err(refused!());
    }
    check_depth_clears(clears, size, pass.draw_count, d16)?;
    if d16 && draws.iter().any(|draw| draw.stencil_test != 0) {
        return Err(refused!());
    }

    let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
    if !st.pending_copies.is_empty() || !st.pending_mips.is_empty() {
        let mut pass_handles = [0u32; 48];
        let mut ph_len = 0usize;
        let mut overflow = false;
        let mut push_h = |bo_ptr: Handle| {
            if !bo_ptr.is_null() && bo_ptr.cast::<Buffer>().is_aligned() {
                // SAFETY: caller keeps BO live during submission.
                let h = unsafe { &*bo_ptr.cast::<Buffer>() }.handle();
                if !pass_handles[..ph_len].contains(&h) {
                    if ph_len < pass_handles.len() {
                        pass_handles[ph_len] = h;
                        ph_len += 1;
                    } else {
                        overflow = true;
                    }
                }
            }
        };
        if !depth_only {
            let cs = unsafe { std::slice::from_raw_parts(pass.colors, pass.color_count as usize) };
            for c in cs {
                push_h(c.bo);
            }
        }
        if let Some(d) = depth {
            push_h(d.bo);
        }
        if let Some(r) = resolve {
            push_h(r.bo);
        }
        for d in draws {
            if d.texture_count > 0 && !d.textures.is_null() {
                let ts =
                    unsafe { std::slice::from_raw_parts(d.textures, d.texture_count as usize) };
                for t in ts {
                    push_h(t.bo);
                }
            }
        }
        drop(push_h);
        if overflow {
            st.flush_pending_work(&session.pooled)?;
        } else {
            let hs = &pass_handles[..ph_len];
            st.flush_pending_copies_if_touched(&session.pooled, hs)?;
            st.flush_pending_mips_if_touched(&session.pooled, hs)?;
        }
    }
    st.throttle()?;

    // The Linux single-target path requires a color plane even when every
    // color write is disabled. Bind private storage and submit the actual
    // shader, geometry, depth tests and depth writeback without a client RT.
    let private;
    let masked;
    let colors = if depth_only {
        let (bo, stride) = st.depth_only_target(&session.device, size)?;
        private = bo;
        masked = abi::ColorAttachment {
            bo: std::ptr::from_ref(&private).cast_mut().cast(),
            offset: 0,
            width: size[0],
            height: size[1],
            stride,
            format: VK_FMT_R8G8B8A8_UNORM,
            load_op: abi::LOAD_OP_DONT_CARE,
            clear_rgba: [0; 4],
            image_uid: 0,
        };
        std::slice::from_ref(&masked)
    } else {
        // SAFETY: validated non-null, non-empty attachment array.
        unsafe { std::slice::from_raw_parts(pass.colors, pass.color_count as usize) }
    };
    let color_count = colors.len();
    let clear_colors = st.clear_words.unwrap_or_else(|| {
        std::array::from_fn(|i| {
            colors
                .get(i)
                .map_or(Default::default(), |c| c.clear_rgba.into())
        })
    });
    if let Some(samples) = coverage
        && (samples.len() != draws.len() || !valid_msaa4(size, colors, depth, samples))
    {
        return Err(refused!());
    }
    let mut sampled_rt_res: Vec<(u64, Handle)> = Vec::new();
    let mut read_res: Vec<u64> = Vec::new();
    let mut listed: Vec<ListedDraw<'_>> = Vec::with_capacity(draws.len());
    let mut states: Vec<Shared<'_>> = Vec::with_capacity(draws.len());
    let mut inline_clears: Vec<InlineClear> = Vec::new();
    let mut any_zs_used = depth_only;
    let mut any_zs_written = false;
    let whole_passes = Whole::enabled(&session.pooled_fpk);

    let left_out = |e: &io::Error| report(format_args!("a draw was left out: {e}"));
    // Do without a draw that fails, unless more memory can help.
    macro_rules! or_without {
        ($result:expr) => {
            match $result {
                Ok(value) => value,
                Err(e) if !again && out_of_memory(&e) => return Err(e),
                Err(e) => {
                    left_out(&e);
                    continue;
                }
            }
        };
    }
    for (index, d) in draws.iter().enumerate() {
        let sample = coverage.map(|samples| samples[index]);
        if d.program.is_null() && d.topology == INLINE_CLEAR_TOPOLOGY {
            let (color_idx, color, color_mask) = if d.blend_count > 0 && d.blends[0].enable != 0 {
                let b0 = d.blends[0];
                let color = match b0.enable {
                    abi::CLEAR_WORDS => ClearColor::words(d.blend_constants.map(f32::to_bits)),
                    _ => [b0.src_rgb, b0.dst_rgb, b0.op_rgb, b0.src_a].into(),
                };
                (Some(b0.dst_a), color, b0.mask & 0xf)
            } else {
                (None, ClearColor::default(), 0)
            };
            let clear_depth = (d.depth_write != 0).then_some(d.depth_range[0].clamp(0.0, 1.0));
            let clear_stencil =
                (d.stencil_test != 0).then_some((d.stencil.reference, d.stencil.write_mask));
            if clear_depth.is_some() || clear_stencil.is_some() {
                any_zs_used = true;
                any_zs_written = true;
            }
            inline_clears.push((
                index as u32,
                color_idx,
                g31_linux::RectClear {
                    color,
                    color_mask,
                    scissor: Some(d.scissor),
                    depth: clear_depth,
                    stencil: clear_stencil,
                    ..Default::default()
                },
            ));
            continue;
        }
        if d.program.is_null() || !d.program.cast::<VkProgram>().is_aligned() {
            return Err(refused!());
        }
        let min_verts = primitive_of(d.topology).vertices();
        if d.instances == 0 || (d.count as usize) < min_verts || sample.is_some_and(|s| s.mask == 0)
        {
            continue;
        }
        let di = listed.len();
        let one = color_count == 1 && colors[0].format != VK_FMT_R16G16_SFLOAT;
        let packs = clears.is_empty()
            && one
            && (!msaa
                || (inline_clears.is_empty()
                    && colors[0].load_op != abi::LOAD_OP_LOAD
                    && depth.is_none_or(|d| {
                        d.load_op != abi::LOAD_OP_LOAD && d.stencil_load_op != abi::LOAD_OP_LOAD
                    })));
        let needs_mesh = whole_passes || packs && d.topology >= 3;
        let counter = counters.get(index).copied().flatten();
        let like = listed.last().filter(|last| {
            let address = |c: Option<&Occlusion>| c.map(Occlusion::address);
            let shared = &states[last.shared];
            same_state(last.desc, d)
                && address(shared.counter) == address(counter)
                && (last.desc.first_instance == d.first_instance
                    || !shared.shader.reads_instance_id())
                && coverage.is_none_or(|all| all[last.ordinal as usize] == all[index])
        });
        if let Some(last) = like {
            let number = last.shared;
            let shared = &states[number];
            let near = match &shared.base {
                Some(base) if needs_mesh => or_without!(mesh_like(&mut st, base, d)),
                _ => None,
            };
            let (mesh, coverage) = match near {
                None if needs_mesh => {
                    let (device, id) = (&session.device, pass.submit_id);
                    let found = build_or_get_mesh(&mut st, device, id, shared.prog, d, false);
                    or_without!(found).unzip()
                }
                mesh => (mesh, None),
            };
            listed.push(ListedDraw {
                ordinal: index as u32,
                desc: d,
                mesh,
                coverage: coverage.flatten(),
                shared: number,
            });
            continue;
        }
        let prog = unsafe { &*d.program.cast::<VkProgram>() };
        let ubos = if d.ubo_count == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(d.ubos, d.ubo_count as usize) }
        };
        let mut uniforms = or_without!(build_uniforms(prog, ubos, &mut st));
        let tex_slice = if d.texture_count == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(d.textures, d.texture_count as usize) }
        };
        put_sizes(
            &prog.inner.texture_sizes,
            &prog.inner.samplers,
            tex_slice,
            &mut uniforms,
        );
        let (shader, sampler_map, new_len) = prog.inner.select_fragment_in_place(&mut uniforms);
        uniforms.truncate(new_len);
        // The last ones are there for their size only.
        let count = prog.inner.program.sampler_count().min(tex_slice.len());
        let tex_slice = &tex_slice[..count];
        let texture = or_without!(resolve_draw_texture(
            &session.device,
            &session.budget,
            &mut st,
            tex_slice,
            &mut sampled_rt_res,
            sampler_map,
        ));
        for t in tex_slice {
            if !t.bo.is_null() && samples_blocks(t) {
                // SAFETY: caller keeps the BO live, resolving checked the handle.
                let res = unsafe { &*t.bo.cast::<Buffer>() }.mapping().reservation;
                if !read_res.contains(&res) {
                    read_res.push(res);
                }
            }
        }
        let depth_test = if depth.is_some() && d.depth_test != 0 {
            any_zs_used = true;
            if d.depth_write != 0 {
                any_zs_written = true;
            }
            Some(DepthTest {
                compare: map_compare(d.depth_compare),
                write: d.depth_write != 0,
            })
        } else {
            None
        };
        let mk_stencil = |s: abi::StencilDesc| StencilTest {
            compare: map_compare(s.compare),
            reference: s.reference,
            compare_mask: s.compare_mask,
            write_mask: s.write_mask,
            fail: map_stencil_op(s.fail),
            depth_fail: map_stencil_op(s.depth_fail),
            pass: map_stencil_op(s.pass),
        };
        let (stencil_test, stencil_back) = if depth.is_some() && d.stencil_test != 0 {
            any_zs_used = true;
            for s in [d.stencil, d.stencil_back] {
                if s.write_mask != 0 && (s.fail != 0 || s.depth_fail != 0 || s.pass != 0) {
                    any_zs_written = true;
                }
            }
            let front = mk_stencil(d.stencil);
            let back = mk_stencil(d.stencil_back);
            (Some(front), (back != front).then_some(back))
        } else {
            (None, None)
        };
        let mut blends = [BlendMode::Replace; 8];
        let mut masks = if depth_only { [0; 8] } else { [0xfu8; 8] };
        if depth_only && d.blend_count != 0 {
            return Err(refused!());
        }
        let bc = (d.blend_count as usize).min(8);
        for i in 0..bc {
            let format = colors.get(i).map_or(VK_FMT_R8G8B8A8_UNORM, |c| c.format);
            let state = color_state(d.blends[i], d.blend_constants, format);
            (blends[i], masks[i]) = (state.blend, state.mask);
            // The blend unit has one constant for all targets.
            let constants = d.blend_constants.map(|v| v.clamp(0.0, 1.0));
            if let Some(constant) = state.blend.unit_constant()
                && let Some(first) = blends[..i].iter().find_map(|b| b.unit_constant())
                && first != constant
                && let Some(a) = arithmetic(d.blends[i], constants)
            {
                let opaque = lacks_alpha(format);
                blends[i] = BlendMode::Arithmetic(if opaque { a.for_opaque_target() } else { a });
            }
        }
        if prog.inner.program.written_colors() == 0 {
            masks = [0; 8];
        }
        let vp = [
            d.viewport[0].round() as i32,
            d.viewport[1].round() as i32,
            d.viewport[2].round() as i32,
            d.viewport[3].round() as i32,
        ];
        let full = [0, 0, size[0] as i32, size[1] as i32];
        let sc = [
            d.scissor[0].max(0),
            d.scissor[1].max(0),
            d.scissor[2].max(0),
            d.scissor[3].max(0),
        ];
        let primitive = primitive_of(d.topology);
        let state = RasterState {
            primitive,
            counter: counter.map_or(0, Occlusion::address),
            flip_y: false,
            front_ccw: d.front_face == 0,
            cull_front: (d.cull_mode & 1) != 0,
            cull_back: (d.cull_mode & 2) != 0,
            viewport: (vp != full).then_some(vp),
            scissor: (sc[0] > 0 || sc[1] > 0 || sc[0] + sc[2] < full[2] || sc[1] + sc[3] < full[3])
                .then_some(sc),
            depth_range: [
                d.depth_range[0].clamp(0.0, 1.0),
                d.depth_range[1].clamp(0.0, 1.0),
            ],
            // It is only for polygons.
            depth_bias: (d.depth_bias_enable != 0 && d.topology >= 3).then_some(DepthBias {
                factor: d.depth_bias[1],
                units: d.depth_bias[0],
            }),
            blend: blends[0],
            color_mask: masks[0],
            sample_mask: sample.map_or(u16::MAX, |s| u16::from(s.mask)),
            alpha_to_coverage: sample.is_some_and(|s| s.alpha_to_coverage != 0),
            depth: depth_test,
            stencil: stencil_test,
            stencil_back,
            first_provoking: true,
            // The hardware counts the instances of a mesh from zero.
            instance_id: if shader.reads_instance_id() {
                d.first_instance
            } else {
                0
            },
            ..RasterState::default()
        };
        // The first draw may cover all of a picture that would be read back,
        // or tell which part of it is drawn at all. To find that out takes a
        // look at the vertices, which pays for a few of a flat drawing.
        let want_xy = one
            && !msaa
            && d.topology >= 3
            && di == 0
            && colors[0].load_op == abi::LOAD_OP_LOAD
            && d.count <= 96
            && prog.inner.program.affine_pos2d().is_some();
        let mesh_res = if needs_mesh {
            or_without!(build_or_get_mesh(
                &mut st,
                &session.device,
                pass.submit_id,
                prog,
                d,
                want_xy
            ))
        } else {
            None
        };
        let (mesh, coverage) = match mesh_res {
            Some((m, xy)) => (Some(m), xy),
            None => (None, None),
        };
        let direct = mesh.as_ref().filter(|m| m.is_direct() && d.instances == 1);
        let base = direct.map(|mesh| Base {
            mesh: mesh.clone(),
            vertex: if d.ib_bo.is_null() {
                i64::from(d.first)
            } else {
                i64::from(d.vertex_offset) + i64::from(mesh.first_index())
            },
        });
        listed.push(ListedDraw {
            ordinal: index as u32,
            desc: d,
            mesh,
            coverage,
            shared: states.len(),
        });
        states.push(Shared {
            prog,
            shader,
            uniforms,
            texture,
            state,
            blends,
            masks,
            counter,
            base,
        });
    }
    let prepared: Vec<_> = listed.into_iter().map(|draw| draw.with(&states)).collect();
    with_depth_clears(&mut inline_clears, clears);

    // Collect color & depth buffers and acquire/reuse `ImageWrite` leases.
    let mut color_bos: Vec<&Buffer> = Vec::with_capacity(color_count);
    let mut write_res: Vec<u64> = Vec::with_capacity(color_count + 2);
    for c in colors {
        if c.bo.is_null() || !c.bo.cast::<Buffer>().is_aligned() {
            return Err(refused!());
        }
        let bo = unsafe { &*c.bo.cast::<Buffer>() };
        if msaa && bo.storage_layout() != StorageLayout::Linear {
            return Err(refused!());
        }
        bo.set_target_format(vk_target_format(c.format));
        color_bos.push(bo);
        write_res.push(bo.mapping().reservation);
    }
    let depth_offset = u32::try_from(depth.map_or(0, |d| d.offset)).map_err(|_| refused!())?;
    let depth_bo = if let Some(d) = depth {
        if d.bo.is_null() || !d.bo.cast::<Buffer>().is_aligned() {
            return Err(refused!());
        }
        let bo = unsafe { &*d.bo.cast::<Buffer>() };
        let own = bo.mapping().reservation;
        // Only the encoder for whole passes looks at what an image covers.
        let shared = || {
            color_bos.iter().any(|c| c.mapping().reservation == own)
                || sampled_rt_res.iter().any(|(res, _)| *res == own)
        };
        if (msaa && bo.storage_layout() != StorageLayout::Linear)
            || (d16
                && (!d16_span(d, size, bo.storage_layout(), bo.size())
                    || !whole_passes && shared()))
        {
            return Err(refused!());
        }
        Some(bo)
    } else {
        None
    };
    for &(res, _) in &sampled_rt_res {
        if !read_res.contains(&res) {
            read_res.push(res);
        }
    }
    for &res in &read_res {
        st.wait_pending_transfer(res)?;
    }

    // Exact depth elision: if depth is already known to hold `(clear_depth, clear_stencil)`
    // and this pass neither tests nor writes depth/stencil, omit the D24S8 attachment.
    let mut restore_depth = false;
    let mut elide_depth = false;
    if let (Some(d), Some(dbo)) = (depth, depth_bo) {
        let generation = dbo.generation();
        let d_bits = d.clear_depth.clamp(0.0, 1.0).to_bits();
        let s_val = d.clear_stencil;
        if msaa || d16 {
            // Only single-sample D24S8 entries participate in the uniform-clear cache.
            restore_depth =
                d.load_op == abi::LOAD_OP_LOAD || d.stencil_load_op == abi::LOAD_OP_LOAD;
        } else if d.load_op == abi::LOAD_OP_LOAD || d.stencil_load_op == abi::LOAD_OP_LOAD {
            if !any_zs_used && !any_zs_written {
                elide_depth = true;
            } else {
                restore_depth = true;
            }
        } else if !any_zs_used
            && !any_zs_written
            && depth_offset == 0
            && st.depth_uniform.get(&generation) == Some(&(d_bits, s_val))
        {
            elide_depth = true;
        }
        if !elide_depth {
            write_res.push(dbo.mapping().reservation);
        }
    }

    // Decide before leasing the resolve target. A declined pack retains the
    // ordinary layered pass and its separately recorded resolve. A GPU error
    // after submission is terminal and must never replay the draw list.
    let tile = if let Some(dst) = resolve {
        if !msaa
            || dst.bo.is_null()
            || !dst.bo.cast::<Buffer>().is_aligned()
            || [dst.width, dst.height] != size
            || dst.format != colors[0].format
            || !dst.offset.is_multiple_of(64)
            || dst.load_op != abi::LOAD_OP_DONT_CARE
        {
            return Err(refused!());
        }
        // SAFETY: the matched attachment reference pins this native BO
        // through the callback, then the session retains its image lease.
        let bo = unsafe { &*dst.bo.cast::<Buffer>() };
        let clear = match colors[0].load_op {
            abi::LOAD_OP_CLEAR => Some(clear_colors[0]),
            abi::LOAD_OP_DONT_CARE => Some(ClearColor::default()),
            _ => None,
        };
        clear
            .filter(|_| {
                !restore_depth
                    && !bo.shares_image(color_bos[0])
                    && depth_bo.is_none_or(|z| !bo.shares_image(z))
                    && !sampled_rt_res
                        .iter()
                        .any(|&(res, _)| res == bo.mapping().reservation)
                    && matches!(
                        bo.storage_layout(),
                        StorageLayout::Linear | StorageLayout::AfbcColor
                    )
            })
            .and_then(|rgba| packed_draws(&prepared, size, dst.stride, rgba, depth.is_some(), None))
            .map(|batch| (dst, bo, batch))
    } else {
        None
    };
    let resolved = tile.is_some();
    if let Some((_, bo, _)) = &tile {
        write_res.push(bo.mapping().reservation);
    }
    let old_writes = st.active_writes.len();
    for &bo in color_bos.iter().chain(tile.iter().map(|(_, bo, _)| bo)) {
        if let Err(e) = st.ensure_write(bo, true) {
            st.rollback_new_writes(old_writes);
            return Err(e);
        }
    }
    if !elide_depth
        && let Some(dbo) = depth_bo
        && let Err(e) = st.ensure_write(dbo, true)
    {
        st.rollback_new_writes(old_writes);
        return Err(e);
    }
    // The GPU can write to them later without a wait for this pass.
    for &(_, bo) in &sampled_rt_res {
        // SAFETY: caller keeps the BO live, resolving checked the handle.
        st.try_hold_rt(unsafe { &*bo.cast::<Buffer>() });
    }
    let mut wait_stack: [Option<&Fence>; 16] = [None; 16];
    let mut wait_len = 0usize;
    let mut wait_overflow: Vec<&Fence> = Vec::new();
    fn push_wait<'a>(
        f: &'a Fence,
        wait_stack: &mut [Option<&'a Fence>; 16],
        wait_len: &mut usize,
        wait_overflow: &mut Vec<&'a Fence>,
    ) {
        let fid = f.id();
        let dup = if wait_overflow.is_empty() {
            wait_stack[..*wait_len]
                .iter()
                .any(|w| w.is_some_and(|w| w.id() == fid))
        } else {
            wait_overflow.iter().any(|w| w.id() == fid)
        };
        if !dup {
            if wait_overflow.is_empty() && *wait_len < wait_stack.len() {
                wait_stack[*wait_len] = Some(f);
                *wait_len += 1;
            } else {
                if wait_overflow.is_empty() {
                    wait_overflow.extend(wait_stack[..*wait_len].iter().flatten().copied());
                }
                wait_overflow.push(f);
            }
        }
    }
    for &res in read_res.iter().chain(write_res.iter()) {
        if let Some(f) = st.last_fence.get(&res) {
            push_wait(f, &mut wait_stack, &mut wait_len, &mut wait_overflow);
        }
    }
    let wait_inline: [&Fence; 16];
    let wait_refs: &[&Fence] = if !wait_overflow.is_empty() {
        &wait_overflow
    } else if wait_len == 0 {
        &[]
    } else {
        let first = wait_stack[0].unwrap();
        wait_inline = std::array::from_fn(|i| wait_stack[i].unwrap_or(first));
        &wait_inline[..wait_len]
    };

    let ds = if elide_depth {
        None
    } else {
        depth
            .zip(depth_bo)
            .zip(format)
            .map(|((d, bo), format)| DepthStencil {
                format,
                buffer: bo,
                offset: depth_offset,
                stride: d.stride,
                clear_depth: d.clear_depth.clamp(0.0, 1.0),
                clear_stencil: d.clear_stencil,
            })
    };

    let pooled = &session.pooled_fpk;
    let owned_writes = &st.active_writes;
    let mut extra_fences: Vec<Fence> = Vec::new();
    let mut queries: Vec<&Occlusion> = prepared.iter().filter_map(|p| p.counter).collect();
    queries.dedup_by_key(|counter| counter.address());
    let whole = Whole {
        device: pooled,
        waits: wait_refs,
        writes: owned_writes,
        queries: &queries,
    };
    // Reading depth and stencil back restores both.
    let half_clear = depth
        .filter(|d| {
            restore_depth
                && (d.load_op == abi::LOAD_OP_CLEAR || d.stencil_load_op == abi::LOAD_OP_CLEAR)
        })
        .map(|d| RectClear {
            depth: (d.load_op == abi::LOAD_OP_CLEAR).then_some(d.clear_depth),
            stencil: (d.stencil_load_op == abi::LOAD_OP_CLEAR).then_some((d.clear_stencil, 255)),
            ..RectClear::default()
        });

    let fence_res = 'pass: {
        // The ways that only a single image can go do not count samples.
        if color_count == 1 && colors[0].format != VK_FMT_R16G16_SFLOAT && (msaa || !counted) {
            let c = &colors[0];
            let target = ColorAttachment {
                buffer: color_bos[0],
                size,
                stride: c.stride,
                bgra: c.format == VK_FMT_B8G8R8A8_UNORM,
            };
            let mut load = match c.load_op {
                abi::LOAD_OP_CLEAR => ColorLoad::Clear(clear_colors[0]),
                abi::LOAD_OP_DONT_CARE => ColorLoad::Clear(ClearColor::default()),
                _ => ColorLoad::Keep,
            };
            if !msaa
                && inline_clears.is_empty()
                && matches!(load, ColorLoad::Keep)
                && let Some(first) = prepared.first()
                && try_promote_clear(first, size, 1)
            {
                load = ColorLoad::Clear(ClearColor::default());
            }

            // Keep mesh order and fence dependencies across all packed paths.
            let mut submitted = None;
            if let Some((dst, bo, batch)) = tile {
                let output = ColorAttachment {
                    buffer: bo,
                    stride: dst.stride,
                    ..target
                };
                submitted = Some(pooled.submit_lists_tile_resolve4(
                    batch,
                    target,
                    c.offset,
                    output,
                    dst.offset,
                    ds,
                    wait_refs,
                    owned_writes,
                ));
            } else if msaa
                && whole_passes
                && let Some(ops) = ops_of(&prepared, half_clear, &inline_clears)
            {
                let colors = [Some(MrtColor {
                    target,
                    opaque: false,
                    format: vk_target_format(c.format),
                    offset: c.offset,
                    load,
                })];
                let targets = DrawTargets {
                    colors: &colors,
                    depth: ds,
                    restore: restore_depth,
                    samples: 4,
                };
                submitted = whole.ops(&targets, &ops);
            } else if let ColorLoad::Clear(clear_rgba) = load
                && inline_clears.is_empty()
                && !restore_depth
            {
                if !msaa {
                    match try_fast_packed_draws(
                        pooled,
                        &prepared,
                        size,
                        c.stride,
                        clear_rgba,
                        None,
                        target,
                        c.offset,
                        ds,
                        wait_refs,
                        owned_writes,
                        ListSubmitOpts::default(),
                    ) {
                        Ok(Some(fence)) => {
                            submitted = Some(Ok(fence));
                        }
                        Ok(None) => {}
                        Err(e) => submitted = Some(Err(e)),
                    }
                }
                if submitted.is_none()
                    && !msaa
                    && let Some(draws) = list_of(&prepared, None)
                {
                    let target = DrawTarget {
                        color: target,
                        offset: c.offset,
                        clear: clear_rgba,
                        depth: ds,
                        opts: ListSubmitOpts::default(),
                    };
                    submitted = whole.draws(&target, &draws);
                }
                if submitted.is_none()
                    && let Some(batch) =
                        packed_draws(&prepared, size, c.stride, clear_rgba, ds.is_some(), None)
                {
                    submitted = Some(if msaa {
                        // The first job must see all preceding writers, including
                        // the sampled render targets still owned by this session.
                        pooled.submit_lists_msaa4(
                            batch,
                            target,
                            c.offset,
                            ds,
                            wait_refs,
                            owned_writes,
                        )
                    } else {
                        pooled.submit_lists_deferred_waits(
                            batch,
                            target,
                            c.offset,
                            ds,
                            &[],
                            wait_refs,
                            None,
                            owned_writes,
                            None,
                        )
                    });
                }
            } else if keep::eligible(load, msaa, ds.is_some())
                && inline_clears.is_empty()
                && !prepared.is_empty()
                && prepared.iter().all(|p| p.mesh.is_some())
                && let Ok(offset) = u32::try_from(c.offset)
                && let Ok(prior) = target.load_view(&session.device, offset)
            {
                // LOAD preserves all channels throughout the selected tiles, even
                // with masked writes or blending. Neither CLEAR nor depth/stencil
                // initialization can be restricted to the user scissors this way.
                let options = keep::options(
                    size,
                    prepared
                        .iter()
                        .map(|p| keep::draw_bounds(size, &p.state, p.shader, p.coverage)),
                );
                match try_fast_packed_draws(
                    pooled,
                    &prepared,
                    size,
                    c.stride,
                    ClearColor::default(),
                    Some(&prior),
                    target,
                    c.offset,
                    None,
                    wait_refs,
                    owned_writes,
                    options,
                ) {
                    Ok(Some(fence)) => submitted = Some(Ok(fence)),
                    Ok(None) => {}
                    Err(e) => submitted = Some(Err(e)),
                }
                if submitted.is_none()
                    && let Some(draws) = list_of(&prepared, Some(&prior))
                {
                    let target = DrawTarget {
                        color: target,
                        offset: c.offset,
                        clear: ClearColor::default(),
                        depth: None,
                        opts: options,
                    };
                    submitted = whole.draws(&target, &draws);
                }
                if submitted.is_none()
                    && let Some(batch) = packed_draws(
                        &prepared,
                        size,
                        c.stride,
                        ClearColor::default(),
                        false,
                        Some(&prior),
                    )
                {
                    submitted = Some(pooled.submit_lists_deferred_waits_opts(
                        batch,
                        target,
                        c.offset,
                        None,
                        &[],
                        wait_refs,
                        None,
                        owned_writes,
                        None,
                        options,
                    ));
                }
            }
            // General chunked packed GeneralMesh path: handles ColorLoad::Keep + depth,
            // depth/stencil LOAD restore, inline clears, >MAX_PACKED_DRAWS draws, and
            // shaders with 5..=8 vertex attributes without falling back to CPU expansion.
            if submitted.is_none()
                && !msaa
                && (!d16 || whole_passes)
                && !(prepared.is_empty() && inline_clears.is_empty())
                && prepared.iter().all(|p| p.mesh.is_some())
                && let Ok(c_off_u32) = u32::try_from(c.offset)
            {
                let preload_prog = color_preload_program().ok();
                let clear_prog = clear_quad_program().ok();
                let mut prior_view: Option<SampledImage> = None;
                let mut depth_loads: Vec<DepthLoad> = Vec::new();
                let can_pack = (!matches!(load, ColorLoad::Keep) || preload_prog.is_some())
                    && (inline_clears.is_empty() || clear_prog.is_some());
                if can_pack {
                    let mut clear_ops: Vec<(u32, [f32; 4], RasterState)> = Vec::new();
                    let mut clear_ok = true;
                    if let Some(rc) = half_clear {
                        match rc.state(ds.is_some()) {
                            Ok(st_clear) => clear_ops.push((0, [0.0; 4], st_clear)),
                            Err(_) => clear_ok = false,
                        }
                    }
                    for &(ord, _, rc) in &inline_clears {
                        if rc.color_mask == 0 && rc.depth.is_none() && rc.stencil.is_none() {
                            continue;
                        }
                        if rc.scissor.is_some_and(|r| r[2] <= 0 || r[3] <= 0) {
                            continue;
                        }
                        match rc.state(ds.is_some()) {
                            Ok(st_clear) => clear_ops.push((ord, rc.color.to_floats(), st_clear)),
                            Err(_) => clear_ok = false,
                        }
                    }
                    if clear_ok {
                        let mut chunk_start = 0usize;
                        let mut ic_cursor = 0usize;
                        let mut prev_fence: Option<Fence> = None;
                        let mut chunk_err: Option<io::Error> = None;
                        let mut all_ok = true;
                        let mut in_one_piece = whole_passes;
                        while chunk_start < prepared.len() || ic_cursor < clear_ops.len() {
                            let first_chunk = chunk_start == 0;
                            let chunk_keep = !first_chunk || matches!(load, ColorLoad::Keep);
                            let chunk_restore = ds.is_some() && (!first_chunk || restore_depth);
                            if chunk_keep && prior_view.is_none() {
                                prior_view = target.load_view(&session.device, c_off_u32).ok();
                            }
                            if chunk_restore
                                && depth_loads.is_empty()
                                && let Some(d_att) = ds.as_ref()
                                && let Ok(loads) = session.device.depth_loads(d_att, size)
                            {
                                depth_loads = loads;
                            }
                            if (chunk_keep && (prior_view.is_none() || preload_prog.is_none()))
                                || (chunk_restore && depth_loads.is_empty())
                            {
                                all_ok = false;
                                break;
                            }
                            let clear_rgba = if !first_chunk {
                                ClearColor::default()
                            } else {
                                match load {
                                    ColorLoad::Clear(rgba) => rgba,
                                    _ => ClearColor::default(),
                                }
                            };
                            let restores: &[DepthLoad] = match chunk_restore {
                                true => &depth_loads,
                                false => &[],
                            };
                            let overhead = usize::from(chunk_keep) + restores.len();
                            let limit = if in_one_piece {
                                whole::MAX_DRAWS
                            } else {
                                MAX_PACKED_DRAWS
                            };
                            let max_draws = limit - overhead;
                            let mut chunk_end = chunk_start;
                            let mut draw_slots = 0usize;
                            let mut tri_budget = overhead;
                            let mut scan_ic = ic_cursor;
                            while chunk_end < prepared.len() {
                                let p = &prepared[chunk_end];
                                let mut ic_here = 0usize;
                                while scan_ic < clear_ops.len() && clear_ops[scan_ic].0 <= p.ordinal
                                {
                                    ic_here += 1;
                                    scan_ic += 1;
                                }
                                let p_tris = p.mesh.as_ref().map_or(1, |m| m.primitives().max(1));
                                if chunk_end > chunk_start
                                    && (draw_slots + ic_here + 1 > max_draws
                                        || tri_budget + ic_here + p_tris > MAX_MESH_PASS_TRIANGLES)
                                {
                                    break;
                                }
                                draw_slots += ic_here + 1;
                                tri_budget += ic_here + p_tris;
                                chunk_end += 1;
                            }
                            let is_last = chunk_end == prepared.len();
                            let mut list_draws: Vec<ListDraw<'_>> =
                                Vec::with_capacity(overhead + draw_slots + 8);
                            if chunk_keep {
                                let state = RasterState::default();
                                let program = preload_prog.unwrap();
                                list_draws.push(whole::cover(
                                    program,
                                    &[],
                                    prior_view.as_ref(),
                                    state,
                                ));
                            }
                            list_draws.extend(restores.iter().map(|load| {
                                whole::cover(load.program, &[], Some(&load.image), load.state)
                            }));
                            let mut local_ic = ic_cursor;
                            let clear = |i: usize| {
                                let (_, color, state) = &clear_ops[i];
                                whole::cover(clear_prog.unwrap(), color, None, state)
                            };
                            let chunk = &prepared[chunk_start..chunk_end];
                            for (p, draw) in chunk.iter().zip(whole::meshes(chunk)) {
                                while local_ic < clear_ops.len()
                                    && clear_ops[local_ic].0 <= p.ordinal
                                {
                                    list_draws.push(clear(local_ic));
                                    local_ic += 1;
                                }
                                list_draws.extend(draw);
                            }
                            if is_last {
                                while local_ic < clear_ops.len() && list_draws.len() < limit {
                                    list_draws.push(clear(local_ic));
                                    local_ic += 1;
                                }
                            }
                            let chunk_ds = ds.map(|d| {
                                if chunk_restore {
                                    DepthStencil {
                                        clear_depth: 1.0,
                                        clear_stencil: 0,
                                        ..d
                                    }
                                } else {
                                    d
                                }
                            });
                            let opts = ListSubmitOpts {
                                store_zs: true,
                                allow_crc: !chunk_keep && !chunk_restore && clear_ops.is_empty(),
                                tile_bounds: None,
                            };
                            let prev_one;
                            let chunk_waits: &[&Fence] = match &prev_fence {
                                Some(f) => {
                                    prev_one = [f];
                                    &prev_one
                                }
                                None => wait_refs,
                            };
                            let fast = pooled.try_submit_fast_draws(
                                size,
                                c.stride,
                                clear_rgba,
                                &list_draws,
                                target,
                                c.offset,
                                chunk_ds,
                                &[],
                                chunk_waits,
                                None,
                                owned_writes,
                                None,
                                opts,
                            );
                            let chunk_fence = match fast {
                                Ok(Some(f)) => Ok(f),
                                Ok(None) if in_one_piece => {
                                    let target = DrawTarget {
                                        color: target,
                                        offset: c.offset,
                                        clear: clear_rgba,
                                        depth: chunk_ds,
                                        opts,
                                    };
                                    let piece = Whole {
                                        waits: chunk_waits,
                                        ..whole
                                    };
                                    match piece.draws(&target, &list_draws) {
                                        Some(result) => result,
                                        // Again, in pieces for the other encoder,
                                        // which has no lists with 16 bits of depth.
                                        None if !d16 => {
                                            in_one_piece = false;
                                            continue;
                                        }
                                        None if prev_fence.is_none() => {
                                            all_ok = false;
                                            break;
                                        }
                                        None => Err(refused!()),
                                    }
                                }
                                Ok(None) => match PreparedLists::prepare_draws(
                                    size,
                                    c.stride,
                                    clear_rgba,
                                    &list_draws,
                                    chunk_ds.is_some(),
                                ) {
                                    Ok(Some(batch)) => pooled.submit_lists_deferred_waits_opts(
                                        batch,
                                        target,
                                        c.offset,
                                        chunk_ds,
                                        &[],
                                        chunk_waits,
                                        None,
                                        owned_writes,
                                        None,
                                        opts,
                                    ),
                                    Ok(None) => {
                                        if prev_fence.is_none() {
                                            all_ok = false;
                                        } else {
                                            chunk_err = Some(io::Error::other(
                                                "chunked packed draw preparation declined",
                                            ));
                                        }
                                        break;
                                    }
                                    Err(e) => Err(e),
                                },
                                Err(e) => Err(e),
                            };
                            match chunk_fence {
                                Ok(fence) => {
                                    if let Some(old) = prev_fence.replace(fence) {
                                        extra_fences.push(old);
                                    }
                                    chunk_start = chunk_end;
                                    ic_cursor = local_ic;
                                }
                                Err(e) => {
                                    chunk_err = Some(e);
                                    break;
                                }
                            }
                        }
                        if let Some(e) = chunk_err {
                            submitted = Some(Err(e));
                        } else if all_ok && let Some(f) = prev_fence {
                            submitted = Some(Ok(f));
                        }
                    }
                }
            }
            match submitted {
                Some(r) => r,
                None => {
                    // Streamed per-triangle fallback (`Keep`, `restore_depth`, or `>128` draws / blend shader).
                    let expanded = expand_draws(&prepared, owned_writes);
                    let total_tris: usize = expanded.iter().map(|e| e.points.len()).sum();
                    let mut ops: Vec<RenderOp<'_>> =
                        Vec::with_capacity(total_tris + inline_clears.len());
                    // A packed D24S8 LOAD restores both aspects. Apply an independent
                    // clear of the other aspect before any of the user's geometry.
                    ops.extend(half_clear.map(RenderOp::Clear));
                    let mut ic_idx = 0usize;
                    for (p, ex) in prepared.iter().zip(&expanded) {
                        while ic_idx < inline_clears.len() && inline_clears[ic_idx].0 <= p.ordinal {
                            ops.push(RenderOp::Clear(inline_clears[ic_idx].2));
                            ic_idx += 1;
                        }
                        let pos_c = p.shader.position_components();
                        let has_extra = p.shader.general_attributes().len() > 1;
                        for ti in 0..ex.points.len() {
                            ops.push(RenderOp::Draw(RasterDraw {
                                extra: has_extra.then(|| &ex.extra[ti]),
                                occlusion: p.counter,
                                draw: BatchDraw {
                                    program: p.shader,
                                    uniforms: &p.uniforms,
                                    triangle: Triangle {
                                        size,
                                        stride: c.stride,
                                        clear: ClearColor::default(),
                                        points: ex.points[ti],
                                        color: [0; 4],
                                    },
                                },
                                state: RasterState {
                                    position_z: (pos_c >= 3).then_some(ex.z[ti]),
                                    position_w: (pos_c == 4).then_some(ex.w[ti]),
                                    instance_id: ex.instance(p, ti),
                                    ..p.state
                                },
                                texture: p.texture.as_ref(),
                            }));
                        }
                    }
                    while ic_idx < inline_clears.len() {
                        ops.push(RenderOp::Clear(inline_clears[ic_idx].2));
                        ic_idx += 1;
                    }
                    if msaa {
                        pooled.render_pass_streamed_msaa4_chained(
                            target,
                            c.offset,
                            load,
                            &ops,
                            ds,
                            restore_depth,
                            wait_refs,
                            owned_writes,
                        )
                    } else {
                        pooled.render_pass_streamed_chained(
                            target,
                            c.offset,
                            load,
                            &ops,
                            ds,
                            restore_depth,
                            &[],
                            wait_refs,
                            owned_writes,
                        )
                    }
                }
            }
        } else {
            // MRT (or single RG16F target) path.
            let mut targets: [Option<MrtColor<'_>>; 8] = [None; 8];
            for (i, (c, &bo)) in colors.iter().zip(&color_bos).enumerate() {
                let load = match c.load_op {
                    abi::LOAD_OP_CLEAR => ColorLoad::Clear(clear_colors[i]),
                    abi::LOAD_OP_DONT_CARE => ColorLoad::Clear(ClearColor::default()),
                    _ => ColorLoad::Keep,
                };
                targets[i] = Some(MrtColor {
                    target: ColorAttachment {
                        buffer: bo,
                        size,
                        stride: c.stride,
                        bgra: c.format == VK_FMT_B8G8R8A8_UNORM,
                    },
                    opaque: false,
                    format: vk_target_format(c.format),
                    offset: c.offset,
                    load,
                });
            }
            let whole_targets = DrawTargets {
                colors: &targets[..color_count],
                depth: ds,
                restore: restore_depth,
                samples: 0,
            };
            if whole_passes
                && let Some(ops) = ops_of(&prepared, half_clear, &inline_clears)
                && let Some(result) = whole.ops(&whole_targets, &ops)
            {
                break 'pass result;
            }
            let expanded = expand_draws(&prepared, owned_writes);
            let total_tris: usize = expanded.iter().map(|e| e.points.len()).sum();
            let stride0 = colors[0].stride;
            let mut ops: Vec<MrtOp<'_>> = Vec::with_capacity(total_tris + inline_clears.len());
            let depth_only_clear = |clear| MrtOp::Clear {
                clear,
                masks: [0; 8],
            };
            let to_mrt_clear = |(color_idx, clear): (Option<u8>, g31_linux::RectClear)| {
                let mut masks = [0u8; 8];
                if let Some(ci) = color_idx
                    && (ci as usize) < 8
                {
                    masks[ci as usize] = clear.color_mask;
                }
                MrtOp::Clear { clear, masks }
            };
            ops.extend(half_clear.map(depth_only_clear));
            let mut ic_idx = 0usize;
            for (p, ex) in prepared.iter().zip(&expanded) {
                while ic_idx < inline_clears.len() && inline_clears[ic_idx].0 <= p.ordinal {
                    ops.push(to_mrt_clear((
                        inline_clears[ic_idx].1,
                        inline_clears[ic_idx].2,
                    )));
                    ic_idx += 1;
                }
                let pos_c = p.shader.position_components();
                let has_extra = p.shader.general_attributes().len() > 1;
                for ti in 0..ex.points.len() {
                    ops.push(MrtOp::Draw {
                        draw: RasterDraw {
                            extra: has_extra.then(|| &ex.extra[ti]),
                            occlusion: p.counter,
                            draw: BatchDraw {
                                program: p.shader,
                                uniforms: &p.uniforms,
                                triangle: Triangle {
                                    size,
                                    stride: stride0,
                                    clear: ClearColor::default(),
                                    points: ex.points[ti],
                                    color: [0; 4],
                                },
                            },
                            state: RasterState {
                                position_z: (pos_c >= 3).then_some(ex.z[ti]),
                                position_w: (pos_c == 4).then_some(ex.w[ti]),
                                instance_id: ex.instance(p, ti),
                                ..p.state
                            },
                            texture: p.texture.as_ref(),
                        },
                        blend: &p.blends,
                        masks: p.masks,
                    });
                }
            }
            while ic_idx < inline_clears.len() {
                ops.push(to_mrt_clear((
                    inline_clears[ic_idx].1,
                    inline_clears[ic_idx].2,
                )));
                ic_idx += 1;
            }
            pooled.render_pass_streamed_mrt_ordered_chained(
                &targets[..color_count],
                &ops,
                ds,
                restore_depth,
                0,
                &[],
                &[],
                wait_refs,
                owned_writes,
            )
        }
    };

    match fence_res {
        Ok(fence) => {
            if let (Some(d), Some(dbo)) = (depth, depth_bo) {
                let generation = dbo.generation();
                if msaa || d16 || any_zs_written || depth_offset != 0 || depth_only {
                    st.depth_uniform.remove(&generation);
                } else if !elide_depth
                    && d.load_op == abi::LOAD_OP_CLEAR
                    && d.stencil_load_op == abi::LOAD_OP_CLEAR
                {
                    st.depth_uniform.insert(
                        generation,
                        (d.clear_depth.clamp(0.0, 1.0).to_bits(), d.clear_stencil),
                    );
                }
            }
            for f in extra_fences {
                st.inflight.push_back(f);
            }
            st.record_rw_fence(fence, &read_res, &write_res);
            Ok(resolved)
        }
        Err(e) => {
            // The GPU may still be busy with the first part of the pass.
            if !extra_fences.is_empty() {
                st.inflight.extend(extra_fences);
                let _ = st.wait_inflight();
            }
            st.rollback_new_writes(old_writes);
            Err(e)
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
            st.flush_pending_work(&session.pooled)?;
            st.blit_tmp_target(&session.device, [b.src_width, b.src_height])?
        };
        let tmp_handle: Handle = std::ptr::from_ref(&tmp_bo).cast_mut().cast();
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
            dst_format: VK_FMT_R8G8B8A8_UNORM,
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
            src_format: VK_FMT_R8G8B8A8_UNORM,
            ..*b
        };
        blit_inner(session, &from_tmp)?;
        return Ok(());
    }
    let filter = if b.filter == 1 {
        Filter::Linear
    } else {
        Filter::Nearest
    };
    let sampler = Sampler {
        min: filter,
        mag: filter,
        mip: None,
        wrap: [Wrap::Clamp; 2],
    };
    let skey = SamplerKey {
        min: u8::from(b.filter == 1),
        mag: u8::from(b.filter == 1),
        mip: 0,
        wu: 2,
        wv: 2,
        ww: 2,
        compare: None,
        border: 0,
        min_lod: 0,
        max_lod: 0,
        bias: 0,
        swizzle: [0, 1, 2, 3],
    };
    let fourcc = match b.src_format {
        VK_FMT_R8_UNORM => u32::from_le_bytes(*b"R8  "),
        VK_FMT_R8G8_UNORM => u32::from_le_bytes(*b"GR88"),
        VK_FMT_R5G6B5_UNORM_PACK16 => u32::from_le_bytes(*b"RG16"),
        VK_FMT_R4G4B4A4_UNORM_PACK16 => u32::from_le_bytes(*b"RA44"),
        VK_FMT_R8G8B8A8_SRGB => u32::from_le_bytes(*b"SB24"),
        VK_FMT_B8G8R8A8_UNORM => u32::from_le_bytes(*b"AR24"),
        VK_FMT_R16G16_SFLOAT => u32::from_le_bytes(*b"RF16"),
        _ => u32::from_le_bytes(*b"AB24"),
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
    let dst_size = [b.dst_width, b.dst_height];
    dst_bo.set_target_format(vk_target_format(b.dst_format));
    let target = ColorAttachment {
        buffer: dst_bo,
        size: dst_size,
        stride: b.dst_stride,
        bgra: b.dst_format == VK_FMT_B8G8R8A8_UNORM,
    };

    let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
    st.flush_pending_work(&session.pooled)?;
    let src_off_u32 = u32::try_from(b.src_offset).map_err(|_| refused!())?;
    let rt_key = RtViewKey {
        bo_gen: src_bo.generation(),
        offset: src_off_u32,
        width: b.src_width,
        height: b.src_height,
        stride: b.src_stride,
        mip_count: 1,
        format: b.src_format,
        layout: src_bo.storage_layout(),
        sampler: skey,
    };
    let view = if st.rt_view_cache.contains_key(&rt_key) {
        let tick = st.next_tick();
        let e = st.rt_view_cache.get_mut(&rt_key).unwrap();
        e.last_used = tick;
        e.view.clone()
    } else if same_bo_disjoint {
        let (fmt, srgb) = match b.src_format {
            VK_FMT_R8_UNORM => (TextureFormat::R8Unorm, false),
            VK_FMT_R8G8_UNORM => (TextureFormat::Rg8Unorm, false),
            VK_FMT_R5G6B5_UNORM_PACK16 => (TextureFormat::Rgb565, false),
            VK_FMT_R4G4B4A4_UNORM_PACK16 => (TextureFormat::Rgba4444, false),
            VK_FMT_B8G8R8A8_UNORM => (TextureFormat::Bgra8, false),
            VK_FMT_R16G16_SFLOAT => (TextureFormat::Rg16Float, false),
            VK_FMT_R8G8B8A8_SRGB => (TextureFormat::Rgba8, true),
            _ => (TextureFormat::Rgba8, false),
        };
        let level = g31_linux::LinearMip {
            offset: src_off_u32,
            row_pitch: b.src_stride,
        };
        let v = session.device.sample_mips(
            src_bo,
            [b.src_width, b.src_height],
            &[level],
            fmt,
            srgb,
            sampler,
            SamplerParams::default(),
        )?;
        st.insert_rt_view(rt_key, v.clone());
        v
    } else {
        let v = session.device.sample_linear_with_sampler(
            src_bo,
            src_off_u32,
            [b.src_width, b.src_height],
            b.src_stride,
            fourcc,
            sampler,
        )?;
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
    let mut wait_fences: Vec<Fence> = Vec::with_capacity(4);
    st.collect_waits(&[src_res], &[dst_res], &mut wait_fences);
    let wait_refs_vec: Vec<&Fence> = wait_fences.iter().collect();
    let wait_refs: &[&Fence] = &wait_refs_vec;
    let pooled = &session.pooled;
    // Pack all sub-rect quads into ONE single render pass (with 32x32-aligned
    // tile_bounds for partial Keep copies) to eliminate per-rect pass/AFBC overhead.
    let mut submitted = None;
    if b.dst_format != VK_FMT_R16G16_SFLOAT && b.dst_offset <= u64::from(u32::MAX) {
        let tile_bounds = preload::tile_bounds(dst_size, [ux0, uy0, ux1, uy1]);
        // Copy draws use complete color replacement, no depth and no discard.
        // Avoid reading old texels in tiles they unconditionally overwrite.
        let preload = if any_full {
            preload::Geometry::default()
        } else {
            preload::Geometry::new(dst_size, tile_bounds, b.dst_rect, extra_rects)
        };
        let preload_view = if !preload.points.is_empty() {
            Some(target.load_view(&session.device, b.dst_offset as u32)?)
        } else {
            None
        };
        let main_draw = ListDraw::arrays(TriangleArrays {
            program: prog,
            uniforms: &[],
            texture: Some(&view),
            state: RasterState::default().into(),
            per_instance: pts.len(),
            points: pts,
            z: None,
            uv: Some(uvs),
            colors: None,
            extra: None,
        });
        let draws_pair: [ListDraw<'_>; 2];
        let draws: &[ListDraw<'_>] = if let Some(pv) = preload_view.as_ref() {
            let pprog = color_preload_program()?;
            let preload_draw = ListDraw::arrays(TriangleArrays {
                program: pprog,
                uniforms: &[],
                texture: Some(pv),
                state: RasterState::default().into(),
                per_instance: preload.points.len(),
                points: &preload.points,
                z: None,
                uv: Some(&preload.uv),
                colors: None,
                extra: None,
            });
            draws_pair = [preload_draw, main_draw];
            &draws_pair
        } else {
            std::slice::from_ref(&main_draw)
        };
        let opts = ListSubmitOpts {
            store_zs: false,
            allow_crc: any_full,
            tile_bounds,
        };
        match pooled.try_submit_fast_draws(
            dst_size,
            b.dst_stride,
            ClearColor::default(),
            draws,
            target,
            b.dst_offset,
            None,
            &[],
            wait_refs,
            None,
            &st.active_writes,
            None,
            opts,
        ) {
            Ok(Some(fence)) => {
                submitted = Some(Ok(fence));
            }
            Ok(None) => {
                if let Ok(Some(batch)) = PreparedLists::prepare_draws(
                    dst_size,
                    b.dst_stride,
                    ClearColor::default(),
                    draws,
                    false,
                ) {
                    submitted = Some(pooled.submit_lists_deferred_waits_opts(
                        batch,
                        target,
                        b.dst_offset,
                        None,
                        &[],
                        wait_refs,
                        None,
                        &st.active_writes,
                        None,
                        opts,
                    ));
                }
            }
            Err(e) => submitted = Some(Err(e)),
        }
    }
    let fence_res = match submitted {
        Some(r) => r,
        None => {
            let load = if any_full {
                ColorLoad::Clear(ClearColor::default())
            } else {
                ColorLoad::Keep
            };
            let ops: Vec<RenderOp<'_>> = pts
                .iter()
                .zip(uvs.iter())
                .map(|(&p, &u)| {
                    RenderOp::Draw(RasterDraw {
                        extra: None,
                        occlusion: None,
                        draw: BatchDraw {
                            program: prog,
                            uniforms: &[],
                            triangle: Triangle {
                                size: dst_size,
                                stride: b.dst_stride,
                                clear: ClearColor::default(),
                                points: p,
                                color: [0; 4],
                            },
                        },
                        state: RasterState {
                            uv: Some(u),
                            ..RasterState::default()
                        },
                        texture: Some(&view),
                    })
                })
                .collect();
            pooled.render_pass_streamed_chained(
                target,
                b.dst_offset,
                load,
                &ops,
                None,
                false,
                &[],
                wait_refs,
                &st.active_writes,
            )
        }
    };
    match fence_res {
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
    // The CPU is quicker with little, unless it has to wait for the image. The
    // pitches do not matter for a single row.
    let by_gpu = linear_upload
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
    st.flush_pending_work(&session.pooled)?;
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
    if c.upload == 0 {
        // Vertex fetches may read the buffer in place, which leaves no record.
        st.drain_all()?;
    } else if linear_upload {
        st.settle(img_bo)?;
    }
    if c.upload != 0 {
        if img_bo.is_afbc() {
            if c.bpp != 4 {
                return Err(unsupported!());
            }
            let (tmp_bo, tmp_stride) = session.device.allocate_color([c.width, c.height])?;
            let ts = tmp_stride as usize;
            if bp == row_bytes && ts == row_bytes {
                let source = st.read_scratch(buf_bo, c.buffer_offset, row_bytes * h)?;
                tmp_bo.write(0, source)?;
            } else {
                let src_span = (h - 1) * bp + row_bytes;
                let src_tmp = st.read_scratch(buf_bo, c.buffer_offset, src_span)?;
                for y in 0..h {
                    let s0 = y * bp;
                    tmp_bo.write((y * ts) as u64, &src_tmp[s0..s0 + row_bytes])?;
                }
            }
            drop(st);
            let tmp_handle: Handle = std::ptr::from_ref(&tmp_bo).cast_mut().cast();
            let desc = abi::BlitDesc {
                src_bo: tmp_handle,
                src_offset: 0,
                src_width: c.width,
                src_height: c.height,
                src_stride: tmp_stride,
                src_format: c.format,
                dst_bo: c.image_bo,
                dst_offset: c.image_offset,
                dst_width: c.image_width,
                dst_height: c.image_height,
                dst_stride: c.image_row_pitch,
                dst_format: c.format,
                src_rect: [0, 0, c.width as i32, c.height as i32],
                dst_rect: [
                    c.x as i32,
                    c.y as i32,
                    (c.x + c.width) as i32,
                    (c.y + c.height) as i32,
                ],
                filter: 0,
                extra_rects: std::ptr::null(),
                extra_count: 0,
            };
            let blitted = blit_inner(session, &desc);
            // The blit keeps the plane for as long as it needs it.
            let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
            let plane = tmp_bo.generation();
            st.rt_view_cache.retain(|k, _| k.bo_gen != plane);
            return blitted;
        }
        if bp == row_bytes && ip == row_bytes {
            let source = st.read_scratch(buf_bo, c.buffer_offset, row_bytes * h)?;
            img_bo.write(dst_off, source)?;
        } else {
            let src_span = (h - 1) * bp + row_bytes;
            let src_tmp = st.read_scratch(buf_bo, c.buffer_offset, src_span)?;
            for y in 0..h {
                let s0 = y * bp;
                let dst_off = c.image_offset
                    + (u64::from(c.y) + y as u64) * ip as u64
                    + u64::from(c.x) * c.bpp as u64;
                img_bo.write(dst_off, &src_tmp[s0..s0 + row_bytes])?;
            }
        }
    } else if c.format == VK_FMT_D24_UNORM_S8_UINT && c.bpp == 1 {
        // Stencil-only readback from linear packed Z24S8: extract byte 3 of each 32-bit texel.
        let src_row_bytes = (c.width as usize) * 4;
        if st.scratch.len() < src_row_bytes {
            st.scratch.resize(src_row_bytes, 0);
        }
        let mut dst_row = vec![0u8; c.width as usize];
        for y in 0..h {
            let src_off =
                c.image_offset + (u64::from(c.y) + y as u64) * ip as u64 + u64::from(c.x) * 4;
            img_bo.read(src_off, &mut st.scratch[..src_row_bytes])?;
            for (x, out) in dst_row.iter_mut().enumerate() {
                *out = st.scratch[x * 4 + 3];
            }
            buf_bo.write(c.buffer_offset + (y * bp) as u64, &dst_row)?;
        }
    } else if img_bo.is_afbc() {
        let (lin, lin_stride) = if matches!(
            c.format,
            VK_FMT_R8G8B8A8_UNORM | VK_FMT_A8B8G8R8_UNORM_PACK32
        ) && let Ok(off) = u32::try_from(c.image_offset)
            && let Some(decoded) = crate::afbc::try_read_rect(
                img_bo,
                off,
                [c.image_width, c.image_height],
                [c.x, c.y, c.width, c.height],
            )? {
            decoded
        } else {
            let pooled = session.device.with_batch_pool(&session.pool);
            let src = ColorAttachment {
                buffer: img_bo,
                size: [c.image_width, c.image_height],
                stride: c.image_row_pitch,
                bgra: c.format == VK_FMT_B8G8R8A8_UNORM,
            };
            pooled.linearize_rect(src, c.image_offset as u32, [c.x, c.y, c.width, c.height])?
        };
        let ls = lin_stride as usize;
        if bp == row_bytes && ls == row_bytes {
            buf_bo.write(c.buffer_offset, &lin[..row_bytes * h])?;
        } else if bp == row_bytes {
            let total = row_bytes * h;
            if st.scratch.len() < total {
                st.scratch.resize(total, 0);
            }
            for y in 0..h {
                st.scratch[y * row_bytes..(y + 1) * row_bytes]
                    .copy_from_slice(&lin[y * ls..y * ls + row_bytes]);
            }
            buf_bo.write(c.buffer_offset, &st.scratch[..total])?;
        } else {
            for y in 0..h {
                buf_bo.write(
                    c.buffer_offset + (y * bp) as u64,
                    &lin[y * ls..y * ls + row_bytes],
                )?;
            }
        }
    } else if bp == row_bytes && ip == row_bytes {
        let total = row_bytes * h;
        if st.scratch.len() < total {
            st.scratch.resize(total, 0);
        }
        let src_off = c.image_offset + u64::from(c.y) * ip as u64 + u64::from(c.x) * c.bpp as u64;
        img_bo.read(src_off, &mut st.scratch[..total])?;
        buf_bo.write(c.buffer_offset, &st.scratch[..total])?;
    } else {
        if st.scratch.len() < row_bytes {
            st.scratch.resize(row_bytes, 0);
        }
        for y in 0..h {
            let src_off = c.image_offset
                + (u64::from(c.y) + y as u64) * ip as u64
                + u64::from(c.x) * c.bpp as u64;
            img_bo.read(src_off, &mut st.scratch[..row_bytes])?;
            buf_bo.write(c.buffer_offset + (y * bp) as u64, &st.scratch[..row_bytes])?;
        }
    }
    Ok(())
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
    let mut ubos: Vec<(u32, u32)> = Vec::new();
    let mut ubo_max_bytes: Vec<usize> = Vec::new();
    for c in &inner.uniform_copies {
        let end_b = (c.src_word as usize + c.words as usize) * 4;
        if let Some(pos) = ubos.iter().position(|&sb| sb == (c.set, c.binding)) {
            ubo_max_bytes[pos] = ubo_max_bytes[pos].max(end_b);
        } else {
            ubos.push((c.set, c.binding));
            ubo_max_bytes.push(end_b);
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
        ubo_max_bytes,
        input_mask,
    })
    .cast()
}

pub(super) unsafe extern "C" fn destroy_vk_program(program: Handle) {
    unsafe { release(program.cast::<VkProgram>()) }
}

fn sampler_binding(s: &SpirvSampler) -> abi::SamplerBinding {
    let kind = match s.kind {
        _ if s.input_attachment.is_some() => abi::KIND_INPUT_ATTACHMENT,
        SamplerKind::Tex2D => 0,
        SamplerKind::Tex2DArray => 1,
        SamplerKind::Cube => 2,
        SamplerKind::Tex3D => 3,
        SamplerKind::Tex2DShadow => 4,
        SamplerKind::Tex2DArrayShadow => 6,
        SamplerKind::CubeShadow => 7,
        SamplerKind::Buffer => abi::KIND_TEXEL_BUFFER,
        // No shader that has been compiled has one.
        SamplerKind::Tex2DMS => u32::MAX,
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
    for (i, &(set, binding)) in p.ubos.iter().enumerate() {
        info.ubos[i] = abi::UboBinding { set, binding };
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
            depth_uniform: HashMap::new(),
            depth_only_color: None,
            blit_tmp: Vec::new(),
            cache_tick: 0,
            tex_cache: FastMap::with_capacity_and_hasher(TEX_CACHE_CAP, Default::default()),
            tex_base_cache: FastMap::with_capacity_and_hasher(TEX_CACHE_CAP, Default::default()),
            multi_tex_cache: Vec::new(),
            multi_view_cache: Vec::with_capacity(64),
            rt_view_cache: FastMap::with_capacity_and_hasher(RT_VIEW_CACHE_CAP, Default::default()),
            direct_mesh_cache: Recent::new(DIRECT_MESH_CACHE_CAP),
            mesh_cache: Recent::new(MESH_CACHE_CAP),
            mesh_seen: VecDeque::with_capacity(MESH_CACHE_CAP),
            buffer_changes: 0,
            uniform_blocks: VecDeque::new(),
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

pub(super) unsafe extern "C" fn wait_vk_session(session: Handle) -> i32 {
    if session.is_null() || !session.cast::<VkSession>().is_aligned() {
        return -1;
    }
    let s = unsafe { &*session.cast::<VkSession>() };
    let mut st = s.state.lock().unwrap_or_else(|e| e.into_inner());
    // Transfers and compute jobs follow.
    st.buffers_changed();
    let flushed = st.flush_pending_work(&s.pooled);
    let drained = st.drain_all();
    drop(st);
    s.outcome("a copy", flushed);
    s.outcome("part of a render pass", drained)
}

pub(super) unsafe extern "C" fn set_vk_clear_words(
    session: Handle,
    colors: *const [u32; 4],
    count: u32,
) {
    if session.is_null()
        || !session.cast::<VkSession>().is_aligned()
        || colors.is_null()
        || !colors.is_aligned()
        || count as usize > abi::MAX_COLOR_ATTACHMENTS
    {
        return;
    }
    // SAFETY: the caller keeps the session and lends `count` colors.
    let (s, colors) = unsafe {
        let colors = std::slice::from_raw_parts(colors, count as usize);
        (&*session.cast::<VkSession>(), colors)
    };
    let color = |i| colors.get(i).copied().map(ClearColor::words);
    let mut st = s.state.lock().unwrap_or_else(|e| e.into_inner());
    st.clear_words = Some(std::array::from_fn(|i| color(i).unwrap_or_default()));
}

pub(super) unsafe extern "C" fn submit_vk_pass(session: Handle, pass: *const abi::PassDesc) -> i32 {
    if session.is_null()
        || !session.cast::<VkSession>().is_aligned()
        || pass.is_null()
        || !pass.is_aligned()
    {
        return -1;
    }
    let s = unsafe { &*session.cast::<VkSession>() };
    let p = unsafe { &*pass };
    s.submit(p, None, None, &[], &[])
}

pub(super) unsafe extern "C" fn submit_vk_depth_clears(
    session: Handle,
    pass: *const abi::PassDesc,
    clears: *const abi::DepthClear,
    count: u32,
) -> i32 {
    if session.is_null()
        || !session.cast::<VkSession>().is_aligned()
        || pass.is_null()
        || !pass.is_aligned()
        || clears.is_null()
        || !clears.is_aligned()
        || !(1..=abi::MAX_DEPTH_CLEARS).contains(&(count as usize))
    {
        return -1;
    }
    // SAFETY: the negotiated callback borrows the session, pass and ordered
    // rectangle list until the synchronous submission has copied all state.
    let (s, p, ops) = unsafe {
        (
            &*session.cast::<VkSession>(),
            &*pass,
            std::slice::from_raw_parts(clears, count as usize),
        )
    };
    s.submit(p, None, None, ops, &[])
}

pub(super) unsafe extern "C" fn submit_vk_pass_msaa4(
    session: Handle,
    pass: *const abi::PassDesc,
    coverage: *const abi::Coverage4,
) -> i32 {
    unsafe { submit_msaa4(session, pass, coverage, None) }
}

pub(super) unsafe extern "C" fn submit_vk_tile_resolve4(
    session: Handle,
    pass: *const abi::PassDesc,
    coverage: *const abi::Coverage4,
    dst: *const abi::ColorAttachment,
) -> i32 {
    if dst.is_null() || !dst.is_aligned() {
        return -1;
    }
    // SAFETY: the gated callback borrows the resolve descriptor for this call.
    unsafe { submit_msaa4(session, pass, coverage, Some(&*dst)) }
}

unsafe fn submit_msaa4(
    session: Handle,
    pass: *const abi::PassDesc,
    coverage: *const abi::Coverage4,
    dst: Option<&abi::ColorAttachment>,
) -> i32 {
    if session.is_null()
        || !session.cast::<VkSession>().is_aligned()
        || pass.is_null()
        || !pass.is_aligned()
    {
        return -1;
    }
    // SAFETY: the negotiated callback borrows the pass and its parallel
    // per-draw coverage array until it has captured all raster state.
    let s = unsafe { &*session.cast::<VkSession>() };
    let p = unsafe { &*pass };
    let samples = if p.draw_count == 0 {
        &[][..]
    } else if coverage.is_null() || !coverage.is_aligned() {
        return -1;
    } else {
        unsafe { std::slice::from_raw_parts(coverage, p.draw_count as usize) }
    };
    s.submit(p, Some(samples), dst, &[], &[])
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
fn formats_without_alpha_are_known() {
    for (format, expected) in [
        (VK_FMT_R5G6B5_UNORM_PACK16, true),
        (VK_FMT_R8G8B8A8_UNORM, false),
        (VK_FMT_B8G8R8A8_UNORM, false),
        (VK_FMT_R16G16B16A16_SFLOAT, false),
        (VK_FMT_R16G16_SFLOAT, true),
    ] {
        assert_eq!(lacks_alpha(format), expected, "{format}");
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
    assert_eq!(format_src_bpp(VK_FMT_A8B8G8R8_UNORM_PACK32).unwrap(), 4);
    assert_eq!(
        target_tex_format(VK_FMT_A8B8G8R8_UNORM_PACK32).unwrap(),
        (TextureFormat::Rgba8, false)
    );
}

#[cfg(test)]
mod msaa_tests {
    use super::*;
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
    fn ordered_depth_clears_require_the_complete_table_and_preserve_skipped_draws() {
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
        let first = abi::DepthClear {
            before_draw: 0,
            rect: [3, 5, 41, 33],
            depth: 0.25,
        };
        let last = abi::DepthClear {
            before_draw: 3,
            rect: [22, 9, 21, 35],
            depth: 0.625,
        };
        let patches = [
            first,
            abi::DepthClear {
                before_draw: 1,
                ..last
            },
            abi::DepthClear {
                before_draw: 1,
                ..first
            },
            last,
        ];
        check_depth_clears(&patches, [64; 2], 3, true).unwrap();
        // They come between the clears of colors, those of one place in order.
        let color = |at| {
            let clear = RectClear {
                color: [at; 4].into(),
                color_mask: 15,
                ..RectClear::default()
            };
            (u32::from(at), Some(2), clear)
        };
        let mut all = vec![color(0), color(2)];
        with_depth_clears(&mut all, &patches);
        let order: Vec<_> = all
            .iter()
            .map(|&(at, slot, c)| (at, slot, c.depth))
            .collect();
        assert_eq!(
            order,
            [
                (0, Some(2), None),
                (0, None, Some(0.25)),
                (1, None, Some(0.625)),
                (1, None, Some(0.25)),
                (2, Some(2), None),
                (3, None, Some(0.625)),
            ]
        );
        let depth = all[1].2;
        assert_eq!((depth.color_mask, depth.stencil), (0, None));
        assert_eq!(depth.scissor, Some([3, 5, 41, 33]));
        assert!(check_depth_clears(&[first], [64; 2], 0, true).is_ok());
        assert!(check_depth_clears(&[first], [64; 2], 0, false).is_err());
        assert!(check_depth_clears(&[last, first], [64; 2], 3, true).is_err());
        for bad in [
            last,
            abi::DepthClear {
                rect: [0, 0, 0, 1],
                ..first
            },
            abi::DepthClear {
                rect: [u32::MAX, 0, 1, 1],
                ..first
            },
            abi::DepthClear {
                rect: [0, 62, 1, 3],
                ..first
            },
            abi::DepthClear {
                depth: f32::NAN,
                ..first
            },
            abi::DepthClear {
                depth: 1.1,
                ..first
            },
        ] {
            assert!(check_depth_clears(&[first, bad], [64; 2], 2, true).is_err());
        }
    }

    #[test]
    fn negotiated_d16_descriptor_constrains_storage_and_has_no_stencil_or_msaa() {
        let d = abi::DepthAttachment {
            bo: null_mut(),
            offset: 128,
            stride: 64,
            load_op: abi::LOAD_OP_LOAD,
            stencil_load_op: abi::LOAD_OP_DONT_CARE,
            clear_depth: 0.75,
            clear_stencil: 0,
            format: abi::DEPTH_D16,
            reserved: [0; 2],
        };
        assert_ne!(crate::TABLE.header.features & g31_abi::GRAPHICS_VK_D16, 0);
        for op in [
            abi::LOAD_OP_CLEAR,
            abi::LOAD_OP_DONT_CARE,
            abi::LOAD_OP_LOAD,
        ] {
            let z = abi::DepthAttachment { load_op: op, ..d };
            assert_eq!(depth_format(&z, false).unwrap(), DepthFormat::D16);
            assert!(depth_format(&z, true).is_err());
        }
        let d24 = abi::DepthAttachment { format: 0, ..d };
        for msaa in [false, true] {
            assert_eq!(depth_format(&d24, msaa).unwrap(), DepthFormat::D24S8);
        }
        for bad in [
            abi::DepthAttachment { format: 2, ..d },
            abi::DepthAttachment {
                reserved: [1, 0],
                ..d
            },
            abi::DepthAttachment {
                reserved: [0, 1],
                ..d
            },
            abi::DepthAttachment { offset: 127, ..d },
            abi::DepthAttachment { load_op: 3, ..d },
            abi::DepthAttachment {
                stencil_load_op: abi::LOAD_OP_LOAD,
                ..d
            },
            abi::DepthAttachment {
                stencil_load_op: abi::LOAD_OP_CLEAR,
                ..d
            },
            abi::DepthAttachment {
                clear_depth: f32::NAN,
                ..d
            },
            abi::DepthAttachment {
                clear_depth: -0.01,
                ..d
            },
            abi::DepthAttachment {
                clear_stencil: 1,
                ..d
            },
        ] {
            assert!(depth_format(&bad, false).is_err());
        }
        let size = [17, 3];
        let exact = 128 + 3 * 64;
        let linear = StorageLayout::Linear;
        assert!(d16_span(&d, size, linear, exact));
        assert!(!d16_span(&d, size, linear, exact - 1));
        for other in [[33, 3], [17, 4], [0, 3], [17, 0], [u32::MAX, 1]] {
            assert!(!d16_span(&d, other, linear, exact));
        }
        for layout in [
            StorageLayout::AfbcDepth,
            StorageLayout::AfbcColor,
            StorageLayout::UTiled,
        ] {
            assert!(!d16_span(&d, size, layout, exact));
        }
        for bad in [
            abi::DepthAttachment { stride: 34, ..d },
            abi::DepthAttachment {
                stride: u32::MAX - 63,
                ..d
            },
            abi::DepthAttachment {
                offset: u64::MAX - 63,
                ..d
            },
        ] {
            assert!(!d16_span(&bad, size, linear, u64::MAX));
        }
    }

    #[test]
    fn four_sample_descriptors_reject_wrong_format_dimensions_and_coverage() {
        let color = abi::ColorAttachment {
            bo: null_mut(),
            offset: 64,
            width: 31,
            height: 9,
            stride: 128,
            format: VK_FMT_R8G8B8A8_UNORM,
            load_op: abi::LOAD_OP_CLEAR,
            clear_rgba: [0; 4],
            image_uid: 1,
        };
        let depth = abi::DepthAttachment {
            bo: null_mut(),
            offset: 128,
            stride: 128,
            load_op: abi::LOAD_OP_CLEAR,
            stencil_load_op: abi::LOAD_OP_LOAD,
            clear_depth: 1.,
            clear_stencil: 0,
            format: abi::DEPTH_D24S8,
            reserved: [0; 2],
        };
        let state = abi::Coverage4 {
            mask: 5,
            alpha_to_coverage: 1,
        };
        let valid =
            |colors: &[abi::ColorAttachment], z: abi::DepthAttachment, s: abi::Coverage4| {
                valid_msaa4([31, 9], colors, Some(&z), &[s])
            };
        assert!(valid(&[color], depth, state));
        assert!(!valid(&[color, color], depth, state));
        assert!(!valid(
            &[abi::ColorAttachment { width: 30, ..color }],
            depth,
            state
        ));
        assert!(!valid(
            &[abi::ColorAttachment {
                format: VK_FMT_R16G16_SFLOAT,
                ..color
            }],
            depth,
            state
        ));
        assert!(!valid(
            &[color],
            abi::DepthAttachment {
                clear_depth: f32::NAN,
                ..depth
            },
            state
        ));
        assert!(!valid(
            &[color],
            depth,
            abi::Coverage4 { mask: 16, ..state }
        ));
        assert!(!valid(
            &[color],
            depth,
            abi::Coverage4 {
                alpha_to_coverage: 2,
                ..state
            }
        ));
    }
}

#[cfg(test)]
mod repeat_tests {
    use super::*;

    fn draw(topology: u32, count: u32, first: u32) -> abi::DrawDesc {
        // SAFETY: null pointers and numbers, for which zero is a value.
        let mut draw: abi::DrawDesc = unsafe { std::mem::zeroed() };
        (draw.count, draw.first, draw.instances) = (count, first, 1);
        (draw.topology, draw.vb_count, draw.attr_count) = (topology, 2, 2);
        draw.blend_count = 1;
        // Room for 100 vertices behind an offset, and for 60 in the second one.
        for (i, vertices) in [100, 60].into_iter().enumerate() {
            draw.vbs[i] = abi::BoundVb {
                binding: i as u32,
                stride: 12,
                offset: 48,
                end: 48 + 12 * vertices,
                ..draw.vbs[i]
            };
        }
        draw
    }
    fn part(by: i32, vertices: usize, first: u32, at: u64, indices: usize) -> Option<Part> {
        Some(Part {
            by,
            vertices,
            first,
            at,
            indices,
        })
    }

    #[test]
    fn only_the_numbers_of_a_draw_may_differ() {
        let first = draw(3, 6, 0);
        let same = |change: &dyn Fn(&mut abi::DrawDesc)| {
            let mut next = first;
            change(&mut next);
            same_state(&first, &next)
        };
        assert!(same(&|_| ()));
        assert!(same(&|d| {
            (d.count, d.first, d.vertex_offset) = (3, 9, -4);
            (d.instances, d.first_instance) = (7, 2);
        }));
        // Entries that no draw uses do not matter.
        assert!(same(&|d| {
            d.vbs[2].stride = 4;
            d.attrs[2].offset = 8;
            d.blends[1].enable = 1;
        }));
        let other = std::ptr::dangling_mut::<u64>().cast();
        let changes: [&dyn Fn(&mut abi::DrawDesc); 30] = [
            &|d| d.program = other,
            &|d| d.topology = 4,
            &|d| d.primitive_restart ^= 1,
            &|d| d.vb_count = 1,
            &|d| d.vbs[0].bo = other,
            &|d| d.vbs[0].stride = 16,
            &|d| d.vbs[1].offset = 60,
            &|d| d.vbs[1].end -= 1,
            &|d| d.attr_count = 1,
            &|d| d.attrs[1].offset = 4,
            &|d| d.ib_bo = other,
            &|d| d.ib_offset = 2,
            &|d| d.ib_end = 2,
            &|d| d.index_width = 2,
            &|d| d.ubos = other.cast(),
            &|d| d.ubo_count = 1,
            &|d| d.textures = other.cast(),
            &|d| d.texture_count = 1,
            &|d| d.viewport[2] = 5.,
            &|d| d.depth_range[1] = 0.5,
            &|d| d.scissor[3] = 5,
            &|d| d.cull_mode ^= 1,
            &|d| d.front_face ^= 1,
            &|d| d.blends[0].enable ^= 1,
            &|d| d.blend_constants[1] = 0.5,
            &|d| d.depth_test ^= 1,
            &|d| d.depth_bias[0] = 2.,
            &|d| d.stencil_test ^= 1,
            &|d| d.stencil.reference ^= 1,
            &|d| d.stencil_back.reference ^= 1,
        ];
        for (i, change) in changes.into_iter().enumerate() {
            assert!(!same(change), "change {i}");
        }
    }

    #[test]
    fn a_repeated_draw_knows_its_vertices() {
        let find = |draw: &abi::DrawDesc| {
            let none = |_, _| -> io::Result<_> { panic!("there are no indices") };
            part_of(draw, 10, IndexType::None, 0, none).unwrap()
        };
        // Lists end with a whole primitive.
        assert_eq!(find(&draw(3, 8, 25)), part(15, 6, 0, 0, 0));
        assert_eq!(find(&draw(1, 5, 0)), part(-10, 4, 0, 0, 0));
        assert_eq!(find(&draw(0, 5, 10)), part(0, 5, 0, 0, 0));
        // Strips and fans get their indices from the driver.
        assert_eq!(find(&draw(4, 5, 12)), part(2, 5, 0, 0, 9));
        assert_eq!(find(&draw(5, 6, 12)), part(2, 6, 0, 0, 12));
        assert_eq!(find(&draw(2, 6, 12)), part(2, 6, 0, 0, 10));
        // The second buffer has 60 vertices.
        assert_eq!(find(&draw(3, 6, 54)), part(44, 6, 0, 0, 0));
        assert_eq!(find(&draw(3, 6, 55)), None);
        assert_eq!(find(&draw(3, 6, u32::MAX)), None);
        assert_eq!(find(&draw(3, 2, 0)), None);
        assert_eq!(find(&draw(4, 0, 0)), None);
        for instances in [0, 2] {
            let several = abi::DrawDesc {
                instances,
                ..draw(3, 6, 0)
            };
            assert_eq!(find(&several), None);
        }
    }

    #[test]
    fn a_repeated_draw_with_indices_reads_only_the_vertices_they_name() {
        let indices: Vec<u16> = vec![20, 22, 21, 20, 23, 22, 0, 1, 2, 0, 50, 1, 5, 5, 5];
        let bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let find = |count, first, vertex_offset, end| {
            let draw = abi::DrawDesc {
                vertex_offset,
                ib_bo: std::ptr::dangling_mut::<u64>().cast(),
                ib_offset: 0,
                ib_end: end,
                index_width: 2,
                ..draw(3, count, first)
            };
            let kind = IndexType::U16;
            let range = |at: u64, len: usize| {
                let at = at as usize;
                Ok(index_range(kind, &bytes[at..at + len]))
            };
            part_of(&draw, 10, kind, bytes.len() as u64, range).unwrap()
        };
        let end = bytes.len() as u64;
        assert_eq!(find(6, 0, 0, end), part(10, 4, 20, 0, 6));
        assert_eq!(find(5, 0, -20, end), part(-10, 3, 20, 0, 3));
        assert_eq!(find(3, 6, 7, end), part(-3, 3, 0, 12, 3));
        // A mesh has at least the vertices of one triangle.
        assert_eq!(find(3, 12, 0, end), part(-7, 3, 3, 24, 3));
        // In front of the buffer, behind it, and behind the indices.
        assert_eq!(find(6, 0, -21, end), None);
        assert_eq!(find(6, 0, 37, end), None);
        assert!(find(6, 0, 36, end).is_some());
        assert_eq!(find(6, 0, 0, 11), None);
        assert_eq!(find(6, 12, 0, end), None);
        assert_eq!(find(6, 12, 0, u64::MAX), None);
        assert_eq!(find(2, 0, 0, end), None);
    }

    #[test]
    fn the_ends_of_indices_of_every_width() {
        assert_eq!(index_range(IndexType::U8, &[7, 3, 255]), Some((3, 255)));
        let short: Vec<u8> = [700u16, 3, 65535]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        assert_eq!(index_range(IndexType::U16, &short), Some((3, 65535)));
        let wide: Vec<u8> = [70000u32, 9, 90000]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        assert_eq!(index_range(IndexType::U32, &wide), Some((9, 90000)));
        assert_eq!(index_range(IndexType::None, &[]), None);
    }
}

#[cfg(test)]
mod block_tests {
    use super::*;
    #[test]
    fn compressed_mips_keep_padding_and_check_the_full_source_span() {
        let mut t = abi::BoundTexture {
            width: 17,
            height: 9,
            mip_count: 2,
            base_layer: 1,
            layer_count: 1,
            layer_stride: 512,
            ..Default::default()
        };
        t.mip_offsets[..2].copy_from_slice(&[64, 448]);
        t.mip_pitches[..2].copy_from_slice(&[128, 64]);
        for token in [147, 148, 151, 152, 157, 158, 183, 184] {
            let (format, _) = g31_blocks::vulkan_format(token).unwrap();
            let (levels, n) = block_mips(&t).unwrap();
            assert_eq!((n, levels[0].offset, levels[1].offset), (2, 576, 960));
            assert!(g31_linux::validate_mips([17, 9], &levels[..n], format, 1024).is_ok());
            assert!(g31_linux::validate_mips([17, 9], &levels[..n], format, 1023).is_err());
        }
        t.mip_count = 0;
        assert!(block_mips(&t).is_err());
        t.mip_count = 1;
        t.layer_stride = u64::MAX;
        assert!(block_mips(&t).is_err());
        t.layer_stride = u64::from(u32::MAX);
        assert!(block_mips(&t).is_err());
    }
}

#[cfg(test)]
mod texture_tests {
    use super::*;

    #[test]
    fn volume_wrap_and_compare_samplers_have_distinct_cache_keys() {
        let mut texture = abi::BoundTexture {
            format: VK_FMT_R8G8B8A8_UNORM,
            view_type: abi::VIEW_TYPE_3D,
            has_sampler: 1,
            sampler: abi::SamplerDesc {
                min_filter: 1,
                mag_filter: 1,
                address_w: 0,
                ..Default::default()
            },
            ..Default::default()
        };
        let (_, p, repeat) = map_sampler(&texture).unwrap();
        assert_eq!(p.wrap_r, Wrap::Repeat);
        texture.sampler.address_w = 2;
        let (_, p, clamp) = map_sampler(&texture).unwrap();
        assert_eq!(p.wrap_r, Wrap::Clamp);
        assert!(repeat != clamp);
        texture.sampler.compare_enable = 1;
        texture.sampler.compare_op = 3;
        assert!(map_sampler(&texture).is_err());
        texture.view_type = abi::VIEW_TYPE_2D;
        assert!(map_sampler(&texture).is_err());
        for fmt in [VK_FMT_D16_UNORM, VK_FMT_D24_UNORM_S8_UINT] {
            texture.format = fmt;
            texture.sampler.compare_op = 3;
            let (sampler, p, le) = map_sampler(&texture).unwrap();
            assert_eq!(sampler.min, Filter::Linear);
            assert_eq!(p.compare, Some(Compare::LessEqual));
            texture.sampler.compare_op = 6;
            let (_, p, ge) = map_sampler(&texture).unwrap();
            assert_eq!(p.compare, Some(Compare::GreaterEqual));
            assert!(le != ge);
        }
    }

    #[test]
    fn rt_view_and_direct_mesh_keys_distinguish_layout_and_offsets() {
        let (_, _, skey) = map_sampler(&abi::BoundTexture {
            format: VK_FMT_R8G8B8A8_UNORM,
            view_type: abi::VIEW_TYPE_2D,
            ..Default::default()
        })
        .unwrap();
        let k_lin = RtViewKey {
            bo_gen: 7,
            offset: 0,
            width: 640,
            height: 480,
            stride: 2560,
            mip_count: 1,
            format: VK_FMT_R8G8B8A8_UNORM,
            layout: StorageLayout::Linear,
            sampler: skey,
        };
        let k_afbc = RtViewKey {
            layout: StorageLayout::AfbcColor,
            ..k_lin
        };
        assert!(k_lin != k_afbc);

        let d0 = DirectMeshKey {
            prog_id: 1,
            bo_gen: 42,
            vb_offsets: [0, 0, 0],
            vb_strides: [16, 0, 0],
            vb_ends: [64, 0, 0],
            vb_bindings: [0, 0, 0],
            vb_count: 1,
            attrs: [abi::VertexAttr::default(); abi::MAX_VERTEX_ATTRS],
            attr_count: 2,
            ib_offset: 64,
            ib_end: 76,
            count: 6,
            first: 0,
            vertex_offset: 0,
        };
        let d1 = DirectMeshKey {
            ib_offset: 128,
            ..d0.clone()
        };
        assert!(d0 != d1);
        assert_ne!(direct_mesh_key_hash(&d0), direct_mesh_key_hash(&d1));
    }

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
