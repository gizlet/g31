//! Header-only types shared by the five DSOs. No device state lives here.
pub mod blit;
pub mod commands;
pub mod copy;
pub mod interop;
pub mod occlusion;
pub mod open_file;
pub mod pixel;
pub mod surface;
pub mod vk;
use std::ffi::c_void;
use std::ptr;

/// In a driver that records which code runs, see tools/pgo/README.md. Each
/// library counts for itself.
#[cfg(all(g31_profile, target_os = "linux"))]
mod record {
    use std::{thread, time::Duration};

    unsafe extern "C" {
        static __llvm_profile_runtime: i32;
        fn __llvm_profile_write_file() -> i32;
    }

    /// Brings in what sets the counters up.
    #[used]
    static RUNTIME: &i32 = unsafe { &__llvm_profile_runtime };

    /// Write them down now and then, as many programs do not end by themselves.
    extern "C" fn start() {
        thread::spawn(|| {
            loop {
                thread::sleep(Duration::from_secs(5));
                // SAFETY: the function takes a lock of its own.
                unsafe { __llvm_profile_write_file() };
            }
        });
    }

    #[used]
    #[unsafe(link_section = ".init_array")]
    static START: extern "C" fn() = start;
}

pub const MAJOR: u16 = 1;
pub const MINOR: u16 = 0;
pub const LINEAR: u64 = 1;
pub const PRIME: u64 = 2;
pub const CLEAR_RGBA8: u64 = 4;
pub const SURFACES: u64 = 8;
pub const DEVICE_PINS: u64 = 32;
pub const SHADER_OBJECTS: u64 = 64;
pub const CONDITIONAL_BIND: u64 = 128;
pub const LINEAR_DRAWS: u64 = 256;
pub const INTEROP: u64 = 512;
pub const RASTER: u64 = 1024;
pub const COMPUTE: u64 = 2048;
pub const FRAMEBUFFER: u64 = 4096;
pub const SURFACE_DEPTH: u64 = 8192;
pub const LEGACY_STATE: u64 = 16384;
pub const BUFFER_TRANSFER: u64 = 32768;
pub const GRAPHICS: u64 = 65536;
/// The GL dispatch table appends a wait for submitted SSBO writes.
pub const GL_COMPUTE: u64 = 1 << 17;
/// Appends kernel dimensions, range-checked submission and indirect reads.
pub const COMPUTE_1D: u64 = 1 << 18;
/// Appends synchronous packed framebuffer readback to the GL table.
pub const GL_PIXEL_TRANSFER: u64 = 1 << 19;
pub const GL_FRAME_BLIT: u64 = 1 << 20;
/// The graphics table has the four-sample draw and resolve tail.
pub const GRAPHICS_MSAA4: u64 = 1 << 21;
pub const GRAPHICS_RESOLVE_REGIONS: u64 = 1 << 22;
/// A combined 2D image/sampler descriptor and sampled blits.
pub const GRAPHICS_SAMPLED: u64 = 1 << 23;
/// The graphics table appends the revision of the opened GPU.
pub const GRAPHICS_REVISION: u64 = 1 << 24;
/// The compute subtable carries the uniform reflection and BO read tail.
pub const COMPUTE_UNIFORMS: u64 = 1 << 25;
pub const COMPUTE_ADDRESS: u64 = 1 << 26;
pub const COMPUTE_VISIBILITY: u64 = 1 << 27;
pub const COMPUTE_SUBGROUP: u64 = 1 << 28;
pub const COMPUTE_BALLOT: u64 = 1 << 29;
pub const COMPUTE_LAYOUT: u64 = 1 << 30;
pub const COMPUTE_DOT: u64 = 1 << 31;
pub const COMPUTE_ROBUST: u64 = 1 << 32;
pub const ROBUST_FEATURES: u64 = DOT_FEATURES | COMPUTE_ROBUST;
pub const COMPUTE_WORKGROUP: u64 = 1 << 33;
pub const WORKGROUP_FEATURES: u64 = ROBUST_FEATURES | COMPUTE_WORKGROUP;
pub const COMPUTE_TIMESTAMP: u64 = 1 << 34;
pub const GRAPHICS_PARAMETERS: u64 = 1 << 35;
pub const COMPUTE_INDIRECT: u64 = 1 << 36;
pub const GRAPHICS_INDEXED: u64 = 1 << 37;
pub const GRAPHICS_INDIRECT: u64 = 1 << 38;
pub const GRAPHICS_INDIRECT_FEATURES: u64 = GRAPHICS_INDEXED_FEATURES | GRAPHICS_INDIRECT;
pub const GRAPHICS_COUNT: u64 = 1 << 39;
/// A framebuffer table with a synchronous texture copy tail.
pub const GL_COPY_TEX: u64 = 1 << 40;
/// A copy callback loaned for one legacy display list execution.
pub const GL_COPY_LIST: u64 = 1 << 41;
pub const COMPUTE_ATOMIC: u64 = 1 << 42;
/// The GL table appends a submission predicate and poll for occlusion queries.
pub const GL_OCCLUSION: u64 = 1 << 43;
/// The framebuffer replay table appends an optional FBO binding operation.
pub const GL_FRAME_HANDOFF: u64 = 1 << 44;
pub const COMPUTE_SCATTER: u64 = 1 << 45;
/// Optional direct vector dispatch on the private compute table.
pub const COMPUTE_VECTOR: u64 = 1 << 52;
pub const GRAPHICS_CLEAR: u64 = 1 << 46;
pub const GRAPHICS_SCISSOR: u64 = 1 << 47;
pub const GRAPHICS_VK: u64 = 1 << 48;
/// The Vulkan table appends four-sample color and D24S8 pass submission.
pub const GRAPHICS_VK_MSAA: u64 = 1 << 49;
/// Native 3D image views and comparison sampler fields in `vk::SamplerDesc`.
pub const GRAPHICS_VK_VOLUME: u64 = 1 << 50;
/// Vulkan shader reflection distinguishes SubpassData from sampled images.
pub const GRAPHICS_VK_INPUT: u64 = 1 << 51;
/// `vk::PassDesc` accepts zero colors with one single-sample depth attachment.
pub const GRAPHICS_VK_DEPTH_ONLY: u64 = 1 << 53;
/// A transient four-sample color pass can consume its own attachment resolve.
pub const GRAPHICS_VK_TILE_RESOLVE: u64 = 1 << 54;
/// `vk::DepthAttachment::format` accepts linear, single-sample Z16 storage.
pub const GRAPHICS_VK_D16: u64 = 1 << 55;
/// Ordered, single-sample D16 depth clears in a native Vulkan pass.
pub const GRAPHICS_VK_DEPTH_CLEAR: u64 = 1 << 56;
/// The Vulkan table appends marks, which tell when earlier work has ended.
pub const GRAPHICS_VK_MARK: u64 = 1 << 57;
/// The Vulkan table appends counters of samples, and passes that use them.
pub const GRAPHICS_VK_COUNT: u64 = 1 << 58;
/// The Vulkan table appends clear colors that keep all their bits.
pub const GRAPHICS_VK_CLEAR_WORDS: u64 = 1 << 59;
/// The Vulkan table appends compute shaders of the general compiler.
pub const GRAPHICS_VK_KERNELS: u64 = 1 << 60;
/// The Vulkan table appends passes whose draws refer to tables.
pub const GRAPHICS_VK_STEPS: u64 = 1 << 61;
/// No binding change or submission. Use the ordinary vendor flush and bind.
pub const FRAME_DECLINED: i32 = 1;
/// Sentinel target for `FrameHandoff::try_bind` requesting an asynchronous
/// flush of the currently bound user framebuffer without changing bindings.
pub const FRAME_FLUSH_ASYNC: u32 = 0;
/// The name that goes with it if the caller will wait for the pass right afterwards. A core
/// can decline then, if nothing else is on its way.
pub const FRAME_WAITS: u32 = 1;
/// Sentinel target for `FrameHandoff::try_bind` that says that the window is
/// going to show what has been drawn. Its depth and stencil have no meaning
/// after that. Always declined.
pub const FRAME_END: u32 = 1;
/// Submitted, with completion and attachment publication still outstanding.
pub const OCCLUSION_PENDING: i32 = 1;
/// No new batch accepted. Keep the recorded commands for another poll.
pub const OCCLUSION_RETRY: i32 = 2;
pub const ATOMIC_FEATURES: u64 = INDIRECT_FEATURES | COMPUTE_ATOMIC;
pub const SCATTER_FEATURES: u64 = ATOMIC_FEATURES | COMPUTE_SCATTER;
pub const VECTOR_FEATURES: u64 = SCATTER_FEATURES | COMPUTE_VECTOR;
pub const VECTOR_UNIFORM: u32 = 1;
pub const VECTOR_IMAGE: u32 = 2;
pub const GRAPHICS_COUNT_FEATURES: u64 = GRAPHICS_INDIRECT_FEATURES | GRAPHICS_COUNT;
pub const GRAPHICS_CLEAR_FEATURES: u64 = GRAPHICS_COUNT_FEATURES | GRAPHICS_CLEAR;
pub const GRAPHICS_SCISSOR_FEATURES: u64 = GRAPHICS_CLEAR_FEATURES | GRAPHICS_SCISSOR;
pub const GRAPHICS_VK_FEATURES: u64 = GRAPHICS_SCISSOR_FEATURES | GRAPHICS_VK;
/// Static limits of the diagnostic per-command expansion.
pub const INDIRECT_VERTICES: u32 = 3072;
pub const INDIRECT_INSTANCES: u32 = 4;
pub const INDIRECT_DRAWS: u32 = 64;
pub const INDIRECT_FEATURES: u64 = TIMESTAMP_FEATURES | COMPUTE_INDIRECT;
pub const GRAPHICS_PARAMETERS_FEATURES: u64 = GRAPHICS_TABLE_FEATURES | GRAPHICS_PARAMETERS;
pub const GRAPHICS_INDEXED_FEATURES: u64 = GRAPHICS_PARAMETERS_FEATURES | GRAPHICS_INDEXED;
pub const GATHER_BYTES: u64 = 40_960;
pub const GATHER_OFFSET: u64 = 64;
pub const TIMESTAMP_FEATURES: u64 = WORKGROUP_FEATURES | COMPUTE_TIMESTAMP;
pub const WORKGROUP_STRIDE: u64 = 8;
pub const LAYOUT_FEATURES: u64 = BALLOT_FEATURES | COMPUTE_LAYOUT;
pub const DOT_FEATURES: u64 = LAYOUT_FEATURES | COMPUTE_DOT;
pub const DOT_STRIDE: u64 = 32;
pub const BALLOT_FEATURES: u64 = SUBGROUP_FEATURES | COMPUTE_BALLOT;
/// Per-program feature requirements, independent of the ABI negotiation bits.
pub const BALLOT_DYNAMIC: u32 = 1;
pub const BALLOT_EXTENDED: u32 = 2;
pub const BALLOT_INT8: u32 = 4;
pub const BALLOT_INT16: u32 = 8;
pub const BALLOT_FLOAT16: u32 = 16;
pub const BALLOT_INT64: u32 = 32;
pub const BALLOT_MAINTENANCE4: u32 = 64;
pub const SUBGROUP_FEATURES: u64 = VISIBILITY_FEATURES | COMPUTE_SUBGROUP;
pub const SUBGROUP_SIZE: u32 = 4;
pub const SUBGROUP_STRIDE: u64 = 32;
pub const VISIBILITY_FEATURES: u64 = ADDRESS_FEATURES | COMPUTE_VISIBILITY;
pub const ADDRESS_FEATURES: u64 = COMPUTE | COMPUTE_1D | COMPUTE_UNIFORMS | COMPUTE_ADDRESS;
pub const ADDRESS_PUBLISH: u32 = 1;
pub const ADDRESS_DIRECT: u32 = 2;
pub const ADDRESS_INDIRECT: u32 = 3;
/// Negotiate the complete current subtable before constructing &Graphics.
/// The size of the root API does not encode the size of a subtable.
pub const GRAPHICS_TABLE_FEATURES: u64 =
    GRAPHICS | GRAPHICS_MSAA4 | GRAPHICS_RESOLVE_REGIONS | GRAPHICS_SAMPLED | GRAPHICS_REVISION;
/// Private selector for legacy desktop state. Do not pass to EGL.
pub const DESKTOP_COMPAT: u32 = 0x10030a2;
/// What a program asks for when it makes a context, added to the selector of the client:
/// messages about errors from the start, robust accesses, to hear of resets, and no errors.
pub const CONTEXT_DEBUG: u32 = 1 << 28;
pub const CONTEXT_ROBUST: u32 = 1 << 29;
pub const CONTEXT_RESETS: u32 = 1 << 30;
pub const CONTEXT_NO_ERROR: u32 = 1 << 31;
pub const CONTEXT_WISHES: u32 = 15 << 28;

/// Select state after validating the requested API, version, profile and flags.
/// A plain 3.1 request (including Xwayland's first attempt) uses Core state.
/// Profile masks have no effect before 3.2. This does not advertise a version.
pub fn context_selector(client: u32, major: u32, minor: u32) -> u32 {
    if client == 0x30a2 && (major, minor) <= (3, 0) {
        DESKTOP_COMPAT
    } else {
        client
    }
}

#[test]
fn desktop_state_selection_preserves_es_and_xwayland_fallback() {
    for version in [(1, 0), (2, 1), (3, 0)] {
        assert_eq!(
            context_selector(0x30a2, version.0, version.1),
            DESKTOP_COMPAT
        );
    }
    for minor in 1..=3 {
        assert_eq!(context_selector(0x30a2, 3, minor), 0x30a2);
    }
    assert_eq!(context_selector(0x30a0, 2, 0), 0x30a0);
}
pub const BUSY: i32 = -2;
pub const NO_MEMORY: i32 = -3;
pub const INVALID_LAYOUT: i32 = -4;
pub const ASYNC_CLEAR: u64 = 16;
pub type Handle = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Header {
    pub major: u16,
    pub minor: u16,
    pub bytes: u32,
    pub features: u64,
}
#[repr(C)]
pub struct Api {
    pub header: Header,
    pub open: unsafe extern "C" fn(i32) -> Handle,
    pub close: unsafe extern "C" fn(Handle),
    pub create: unsafe extern "C" fn(Handle, u32) -> Handle,
    pub import: unsafe extern "C" fn(Handle, i32, u64) -> Handle,
    pub destroy: unsafe extern "C" fn(Handle),
    pub handle: unsafe extern "C" fn(Handle) -> u32,
    pub export: unsafe extern "C" fn(Handle) -> i32,
    pub transfer: unsafe extern "C" fn(Handle, u64, *mut u8, usize, bool) -> i32,
    pub clear: unsafe extern "C" fn(Handle, Handle, u32, u32, u32, u32) -> i32,
    pub surfaces: extern "C" fn() -> *const surface::SurfaceRegistry,
    pub clear_async: unsafe extern "C" fn(Handle, Handle, u32, u32, u32, u32) -> Handle,
    pub fence_status: unsafe extern "C" fn(Handle) -> i32,
    pub fence_destroy: unsafe extern "C" fn(Handle),
    pub gl: extern "C" fn() -> *const GlApi,
    pub interop: extern "C" fn() -> *const interop::Interop,
    pub compute: extern "C" fn() -> *const Compute,
    /// Asynchronous copy (src), update (data) or fill (neither). Returns
    /// an ordinary core fence on acceptance, or null on failure.
    pub transfer_buffer: unsafe extern "C" fn(
        device: Handle,
        src: Handle,
        src_offset: u64,
        dst: Handle,
        dst_offset: u64,
        bytes: u64,
        pattern: u32,
        data: *const u8,
    ) -> Handle,
    pub graphics: extern "C" fn() -> *const Graphics,
}
#[repr(C)]
pub struct Graphics {
    pub compile: unsafe extern "C" fn(
        vs: *const u32,
        vwords: usize,
        ventry: *const std::ffi::c_char,
        fs: *const u32,
        fwords: usize,
        fentry: *const std::ffi::c_char,
    ) -> Handle,
    pub destroy: unsafe extern "C" fn(Handle),
    pub submit: unsafe extern "C" fn(Handle, Handle, *const GraphicsDraw) -> Handle,
    pub submit4: unsafe extern "C" fn(Handle, Handle, *const GraphicsDraw, u32, u32) -> Handle,
    pub resolve4:
        unsafe extern "C" fn(Handle, *const GraphicsTarget, *const GraphicsTarget) -> Handle,
    pub resolve_region4: unsafe extern "C" fn(
        Handle,
        *const GraphicsTarget,
        *const GraphicsTarget,
        *const GraphicsRegion,
    ) -> Handle,
    /// Returns 1 and writes both indices, 0 for an untextured program,
    /// or -1 on invalid arguments. Borrowed handles remain caller-owned.
    pub sampled_binding: unsafe extern "C" fn(Handle, *mut u32, *mut u32) -> i32,
    pub submit_sampled: unsafe extern "C" fn(
        Handle,
        Handle,
        *const GraphicsDraw,
        *const GraphicsSampling,
    ) -> Handle,
    pub blit_sampled: unsafe extern "C" fn(
        Handle,
        *const GraphicsSampling,
        *const GraphicsTarget,
        *const GraphicsBlit,
    ) -> Handle,
    /// A borrowed device handle. Returns the raw kernel revision, or 0 for NULL.
    pub gpu_revision: unsafe extern "C" fn(Handle) -> u32,
}

/// Per-draw bit patterns. A batch's vertex_offset is a byte address and
/// must never be used to reconstruct the original BaseVertex value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct DrawValues {
    pub base_vertex: u32,
    pub base_instance: u32,
    pub draw_index: u32,
    pub samples: u32,
    pub sample_mask: u32,
    pub alpha_to_coverage: u32,
}

#[repr(C)]
pub struct GraphicsParameters {
    pub base: Graphics,
    pub compile_draw: unsafe extern "C" fn(
        *const u32,
        usize,
        *const std::ffi::c_char,
        *const u32,
        usize,
        *const std::ffi::c_char,
    ) -> Handle,
    pub submit_draw: unsafe extern "C" fn(
        Handle,
        Handle,
        *const GraphicsDraw,
        *const DrawValues,
        *const GraphicsSampling,
    ) -> Handle,
}

/// All offsets and lengths are bytes. The index offset already includes
/// firstIndex and any preceding batches. Keep the signed base independent
/// from the original vertex binding and attribute offsets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct VertexGather {
    pub index_offset: u64,
    pub vertex_offset: u64,
    pub vertex_bytes: u64,
    pub width: u32,
    pub count: u32,
    pub base: i32,
    pub attribute: u32,
    pub stride: u32,
    pub robust: u32,
}

#[repr(C)]
pub struct GraphicsIndexed {
    pub base: GraphicsParameters,
    pub gather: unsafe extern "C" fn(Handle, Handle, Handle, Handle, *const VertexGather) -> Handle,
}

/// One physical batch of a GPU-consumed draw. GraphicsDraw contains
/// the original vertex binding with vertex_count zero. Its clear is present
/// only on the first batch that owns the load operation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct IndirectDraw {
    pub arguments: Handle,
    pub argument_offset: u64,
    pub indices: Handle,
    pub index_offset: u64,
    pub index_bytes: u64,
    pub vertex_bytes: u64,
    pub attribute: u32,
    pub index_width: u32,
    pub draw_index: u32,
    pub robust: u32,
    /// Whether a nonzero indirect firstInstance is permitted.
    pub first_instance: u32,
    pub samples: u32,
    pub sample_mask: u32,
    pub alpha_to_coverage: u32,
    pub first_lane: u32,
    pub count: u32,
    pub instance: u32,
    pub reserved: u32,
}

#[repr(C)]
pub struct GraphicsIndirect {
    pub base: GraphicsIndexed,
    pub submit_indirect: unsafe extern "C" fn(
        Handle,
        Handle,
        *const GraphicsDraw,
        *const IndirectDraw,
        *const GraphicsSampling,
    ) -> Handle,
}

/// A single reserved draw. Only the device evaluates base.draw_index
/// against the live u32 count, including when attachments need clearing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct CountDraw {
    pub base: IndirectDraw,
    pub count_buffer: Handle,
    pub count_offset: u64,
}

#[repr(C)]
pub struct GraphicsCount {
    pub base: GraphicsIndirect,
    pub submit_count: unsafe extern "C" fn(
        Handle,
        Handle,
        *const GraphicsDraw,
        *const CountDraw,
        *const GraphicsSampling,
    ) -> Handle,
}

/// Storage coordinates [x,y,width,height] and logical RGBA bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct AttachmentClear {
    pub rect: [u32; 4],
    pub color: [u8; 4],
    pub samples: u32,
}

pub fn rect_fits(rect: [u32; 4], size: [u32; 2]) -> bool {
    (0..2).all(|i| {
        rect[i + 2] != 0
            && rect[i]
                .checked_add(rect[i + 2])
                .is_some_and(|v| v <= size[i])
    })
}

impl AttachmentClear {
    pub fn fits(self, size: [u32; 2]) -> bool {
        matches!(self.samples, 1 | 4) && rect_fits(self.rect, size)
    }
}

#[repr(C)]
pub struct GraphicsClear {
    pub base: GraphicsCount,
    pub clear_attachment:
        unsafe extern "C" fn(Handle, *const GraphicsTarget, *const AttachmentClear) -> Handle,
}

/// Dynamic or static scissor in framebuffer coordinates, [x,y,width,height].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScissoredDraw {
    pub values: DrawValues,
    pub rect: [u32; 4],
}

#[repr(C)]
pub struct GraphicsScissor {
    pub base: GraphicsClear,
    pub submit_scissored: unsafe extern "C" fn(
        Handle,
        Handle,
        *const GraphicsDraw,
        *const ScissoredDraw,
        *const GraphicsSampling,
    ) -> Handle,
}

#[repr(C)]
pub struct GraphicsVk {
    pub base: GraphicsScissor,
    pub compile_vk: unsafe extern "C" fn(
        vs: *const u32,
        vwords: usize,
        ventry: *const std::ffi::c_char,
        fs: *const u32,
        fwords: usize,
        fentry: *const std::ffi::c_char,
    ) -> Handle,
    pub destroy_vk_program: unsafe extern "C" fn(Handle),
    pub program_vk_info: unsafe extern "C" fn(Handle, *mut vk::ProgramInfo) -> bool,
    pub create_vk_session: unsafe extern "C" fn(Handle) -> Handle,
    pub destroy_vk_session: unsafe extern "C" fn(Handle),
    pub wait_vk_session: unsafe extern "C" fn(Handle) -> i32,
    pub submit_vk_pass: unsafe extern "C" fn(Handle, *const vk::PassDesc) -> i32,
    pub blit_vk_image: unsafe extern "C" fn(Handle, *const vk::BlitDesc) -> i32,
    pub copy_vk_image_buffer: unsafe extern "C" fn(Handle, *const vk::ImageBufferCopy) -> i32,
    pub afbc_bytes: unsafe extern "C" fn(width: u32, height: u32) -> u32,
    pub mark_image_afbc:
        unsafe extern "C" fn(bo: Handle, width: u32, height: u32, depth: u32) -> i32,
}

/// The original Vulkan table and its pass/draw descriptors keep their
/// layout. The tail borrows one coverage record per draw, in draw order.
#[repr(C)]
pub struct GraphicsVkMsaa {
    pub base: GraphicsVk,
    pub submit_vk_pass_msaa4:
        unsafe extern "C" fn(Handle, *const vk::PassDesc, *const vk::Coverage4) -> i32,
}

/// Only full, discarded transient attachments may use this callback. Zero
/// confirms that the destination was written directly. VK_RESOLVE_LAYERED
/// confirms the source was rendered and the ordinary resolve must run next.
#[repr(C)]
pub struct GraphicsVkTileResolve {
    pub base: GraphicsVkMsaa,
    pub submit_vk_tile_resolve4: unsafe extern "C" fn(
        Handle,
        *const vk::PassDesc,
        *const vk::Coverage4,
        *const vk::ColorAttachment,
    ) -> i32,
}

pub const VK_RESOLVE_LAYERED: i32 = 1;

/// The previous Vulkan callbacks and every pass and draw retain their layout.
#[repr(C)]
pub struct GraphicsVkDepthClear {
    pub base: GraphicsVkTileResolve,
    pub submit_vk_depth_clears:
        unsafe extern "C" fn(Handle, *const vk::PassDesc, *const vk::DepthClear, u32) -> i32,
}

/// Called once, from any thread and possibly before `poll_vk_mark` returns.
pub type MarkWake = unsafe extern "C" fn(*mut c_void);

/// A session can take the next commands while the GPU still works on the last.
#[repr(C)]
pub struct GraphicsVkMark {
    pub base: GraphicsVkDepthClear,
    /// Submit everything that is still held back, and mark this place. Null if
    /// that fails, wait for the session then.
    pub mark_vk_session: unsafe extern "C" fn(Handle) -> Handle,
    /// 1 if everything before the mark has ended, negative if the device is
    /// lost. On 0 the callback follows as soon as asking again makes sense.
    pub poll_vk_mark:
        unsafe extern "C" fn(session: Handle, mark: Handle, MarkWake, *mut c_void) -> i32,
    pub destroy_vk_mark: unsafe extern "C" fn(mark: Handle),
}

/// Counters of the samples that draws leave behind.
#[repr(C)]
pub struct GraphicsVkCount {
    pub base: GraphicsVkMark,
    /// A counter at zero, or null without memory.
    pub create_vk_counter: unsafe extern "C" fn(session: Handle) -> Handle,
    /// A pass with a counter for each draw, some of which can be null. One with
    /// four samples has a coverage for each draw, the others have null there.
    pub submit_vk_counted_pass: unsafe extern "C" fn(
        session: Handle,
        pass: *const vk::PassDesc,
        coverage: *const vk::Coverage4,
        clears: *const vk::DepthClear,
        clear_count: u32,
        counters: *const Handle,
    ) -> i32,
    /// 1 and the number if no pass that counts here is on its way, 0 if there
    /// is one, negative if the number will never be known.
    pub read_vk_counter: unsafe extern "C" fn(counter: Handle, samples: *mut u64) -> i32,
    /// Passes on their way keep what they need.
    pub destroy_vk_counter: unsafe extern "C" fn(counter: Handle),
}

/// Clear colors as `VkClearColorValue` has them.
#[repr(C)]
pub struct GraphicsVkClearWords {
    pub base: GraphicsVkCount,
    /// One color for each attachment of the next pass of the session, which
    /// then stand in for `vk::ColorAttachment::clear_rgba`.
    pub set_vk_clear_words:
        unsafe extern "C" fn(session: Handle, colors: *const [u32; 4], count: u32),
}

/// Compute shaders, with any buffers, textures and control flow.
#[repr(C)]
pub struct GraphicsVkKernels {
    pub base: GraphicsVkClearWords,
    /// Null if the shader is not valid, or needs what this core does not have.
    pub compile_vk_kernel: unsafe extern "C" fn(
        words: *const u32,
        count: usize,
        entry: *const std::ffi::c_char,
    ) -> Handle,
    pub vk_kernel_info: unsafe extern "C" fn(kernel: Handle, info: *mut vk::KernelInfo) -> bool,
    /// Dispatches on their way keep what they need.
    pub destroy_vk_kernel: unsafe extern "C" fn(kernel: Handle),
    /// Run them one after the other. Each finds what everything before it has
    /// written, and so do the commands that come later. Returns before they end.
    pub dispatch_vk: unsafe extern "C" fn(
        session: Handle,
        dispatches: *const vk::DispatchDesc,
        count: u32,
    ) -> i32,
    /// Copy out what a buffer holds after everything so far.
    pub read_vk_buffer: unsafe extern "C" fn(
        session: Handle,
        buffer: Handle,
        offset: u64,
        data: *mut u8,
        bytes: usize,
    ) -> i32,
}

/// Passes of all kinds, with draws that have their states, buffers and textures
/// in common.
#[repr(C)]
pub struct GraphicsVkSteps {
    pub base: GraphicsVkKernels,
    /// 0, `VK_RESOLVE_LAYERED` if the samples are still to be resolved, or a
    /// negative number without a device.
    pub submit_vk_steps: unsafe extern "C" fn(session: Handle, pass: *const vk::Steps) -> i32,
    /// Carry out transfers one after the other. Each finds what everything
    /// before it has written, and so do the commands that come later. Returns
    /// before they end.
    pub transfer_vk:
        unsafe extern "C" fn(session: Handle, transfers: *const vk::Transfer, count: u32) -> i32,
    /// Take back `mark_image_afbc`. What the commands so far have put into the image stays
    /// there. Without a session nothing is in it yet.
    pub image_to_rows: unsafe extern "C" fn(session: Handle, image: *const vk::Rows) -> i32,
    /// Neither storage buffers nor more uniform buffers than `ProgramInfo` has room for are
    /// in that structure.
    pub vk_program_buffers:
        unsafe extern "C" fn(program: Handle, buffers: *mut vk::ProgramBuffers) -> bool,
    /// A blit that takes more than a place in a plane.
    pub mix_vk_image: unsafe extern "C" fn(session: Handle, mix: *const vk::Mix) -> i32,
    /// From a call with true to the matching one with false, the calling thread itself sees
    /// to the end of the jobs that it submits, when it waits for the session. Others that wait
    /// for them have to be patient until the second call.
    pub own_vk_jobs: extern "C" fn(begin: bool),
    /// From a call with true to the matching one with false, small passes may wait for others,
    /// to go to the kernel together. 0 if all went well.
    pub collect_vk_passes: unsafe extern "C" fn(session: Handle, begin: bool) -> i32,
    /// What an image with compressed depths of so many bytes takes, which have no stencil. 0 if
    /// there is none.
    pub compressed_depths: unsafe extern "C" fn(width: u32, height: u32, texel: u32) -> u32,
    /// Have the only image of a buffer be like that. False if this is not possible.
    pub mark_compressed_depths:
        unsafe extern "C" fn(bo: Handle, width: u32, height: u32, texel: u32) -> bool,
    /// Whether there is memory that the CPU reads through its caches.
    pub has_cached_memory: unsafe extern "C" fn(device: Handle) -> bool,
    /// Like `Api::create`, with such memory.
    pub create_cached: unsafe extern "C" fn(device: Handle, bytes: u32) -> Handle,
    /// Bring what the CPU has written through its mapping into the memory. With `again` it also
    /// forgets what it has read there.
    pub sync_cached:
        unsafe extern "C" fn(memory: Handle, offset: u64, bytes: u64, again: bool) -> i32,
}

impl Api {
    /// # Safety
    /// The provider holds a valid table for every negotiated feature.
    pub unsafe fn graphics_vk_steps(&self) -> Option<&GraphicsVkSteps> {
        unsafe { self.graphics_vk_kernels()? };
        if self.header.features & GRAPHICS_VK_STEPS == 0 {
            return None;
        }
        // SAFETY: the check above covers the alignment and the prefix.
        unsafe { (self.graphics)().cast::<GraphicsVkSteps>().as_ref() }
    }

    /// # Safety
    /// The provider holds a valid table for every negotiated feature.
    pub unsafe fn graphics_vk_kernels(&self) -> Option<&GraphicsVkKernels> {
        unsafe { self.graphics_vk_clear_words()? };
        if self.header.features & GRAPHICS_VK_KERNELS == 0 {
            return None;
        }
        // SAFETY: the check above covers the alignment and the prefix.
        unsafe { (self.graphics)().cast::<GraphicsVkKernels>().as_ref() }
    }

    /// # Safety
    /// The provider holds a valid table for every negotiated feature.
    pub unsafe fn graphics_vk_clear_words(&self) -> Option<&GraphicsVkClearWords> {
        unsafe { self.graphics_vk_count()? };
        if self.header.features & GRAPHICS_VK_CLEAR_WORDS == 0 {
            return None;
        }
        // SAFETY: the check above covers the alignment and the prefix.
        unsafe { (self.graphics)().cast::<GraphicsVkClearWords>().as_ref() }
    }

    /// # Safety
    /// The provider holds a valid table for every negotiated feature.
    pub unsafe fn graphics_vk_count(&self) -> Option<&GraphicsVkCount> {
        unsafe { self.graphics_vk_mark()? };
        if self.header.features & GRAPHICS_VK_COUNT == 0 {
            return None;
        }
        // SAFETY: the check above covers the alignment and the prefix.
        unsafe { (self.graphics)().cast::<GraphicsVkCount>().as_ref() }
    }

    /// # Safety
    /// The provider holds a valid table for every negotiated feature.
    pub unsafe fn graphics_vk_mark(&self) -> Option<&GraphicsVkMark> {
        unsafe { self.graphics_vk_depth_clear()? };
        if self.header.features & GRAPHICS_VK_MARK == 0 {
            return None;
        }
        // SAFETY: the check above covers the alignment and the prefix.
        unsafe { (self.graphics)().cast::<GraphicsVkMark>().as_ref() }
    }

    /// # Safety
    /// The provider holds a valid table for every negotiated feature.
    pub unsafe fn graphics_vk_depth_clear(&self) -> Option<&GraphicsVkDepthClear> {
        if !self.header.supports(
            MAJOR,
            MINOR,
            API_BYTES,
            GRAPHICS_VK_FEATURES
                | GRAPHICS_VK_MSAA
                | GRAPHICS_VK_TILE_RESOLVE
                | GRAPHICS_VK_VOLUME
                | GRAPHICS_VK_DEPTH_ONLY
                | GRAPHICS_VK_D16
                | GRAPHICS_VK_DEPTH_CLEAR,
        ) {
            return None;
        }
        let t = (self.graphics)().cast::<GraphicsVkDepthClear>();
        if !t.is_aligned() {
            return None;
        }
        unsafe { t.as_ref() }
    }

    /// # Safety
    /// The provider holds a valid table for every negotiated feature.
    pub unsafe fn graphics_vk_tile_resolve(&self) -> Option<&GraphicsVkTileResolve> {
        if !self.header.supports(
            MAJOR,
            MINOR,
            API_BYTES,
            GRAPHICS_VK_FEATURES | GRAPHICS_VK_MSAA | GRAPHICS_VK_TILE_RESOLVE,
        ) {
            return None;
        }
        let t = (self.graphics)().cast::<GraphicsVkTileResolve>();
        if !t.is_aligned() {
            return None;
        }
        unsafe { t.as_ref() }
    }

    /// # Safety
    /// The provider holds a valid table for every negotiated feature.
    pub unsafe fn graphics_vk_msaa(&self) -> Option<&GraphicsVkMsaa> {
        if !self.header.supports(
            MAJOR,
            MINOR,
            API_BYTES,
            GRAPHICS_VK_FEATURES | GRAPHICS_VK_MSAA,
        ) {
            return None;
        }
        let t = (self.graphics)().cast::<GraphicsVkMsaa>();
        if !t.is_aligned() {
            return None;
        }
        unsafe { t.as_ref() }
    }

    /// # Safety
    /// The provider holds a valid table for every negotiated feature.
    pub unsafe fn graphics_vk(&self) -> Option<&GraphicsVk> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, GRAPHICS_VK_FEATURES)
        {
            return None;
        }
        let t = (self.graphics)().cast::<GraphicsVk>();
        if !t.is_aligned() {
            return None;
        }
        unsafe { t.as_ref() }
    }
    /// # Safety
    /// The provider holds a valid table for every negotiated feature.
    pub unsafe fn graphics_scissor(&self) -> Option<&GraphicsScissor> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, GRAPHICS_SCISSOR_FEATURES)
        {
            return None;
        }
        let t = (self.graphics)().cast::<GraphicsScissor>();
        if !t.is_aligned() {
            return None;
        }
        unsafe { t.as_ref() }
    }

    /// # Safety
    /// Every advertised prefix and suffix must remain valid through the borrow.
    pub unsafe fn graphics_clear(&self) -> Option<&GraphicsClear> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, GRAPHICS_CLEAR_FEATURES)
        {
            return None;
        }
        let table = (self.graphics)().cast::<GraphicsClear>();
        if !table.is_aligned() {
            return None;
        }
        unsafe { table.as_ref() }
    }

    /// # Safety
    /// The provider retains the complete immutable table for each bit
    /// negotiated in the root header. Never borrow a tail from a prefix.
    pub unsafe fn graphics_count(&self) -> Option<&GraphicsCount> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, GRAPHICS_COUNT_FEATURES)
        {
            return None;
        }
        let p = (self.graphics)().cast::<GraphicsCount>();
        if !p.is_aligned() {
            return None;
        }
        unsafe { p.as_ref() }
    }

    /// # Safety
    /// The provider must retain a valid immutable table for every bit
    /// negotiated in the root header throughout the borrow.
    pub unsafe fn graphics_indirect(&self) -> Option<&GraphicsIndirect> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, GRAPHICS_INDIRECT_FEATURES)
        {
            return None;
        }
        let p = (self.graphics)().cast::<GraphicsIndirect>();
        if !p.is_aligned() {
            return None;
        }
        unsafe { p.as_ref() }
    }

    /// # Safety
    /// The negotiated provider owns an immutable table for the whole
    /// borrow. Never inspect the new tail through a prefix-only provider.
    pub unsafe fn graphics_indexed(&self) -> Option<&GraphicsIndexed> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, GRAPHICS_INDEXED_FEATURES)
        {
            return None;
        }
        let p = (self.graphics)().cast::<GraphicsIndexed>();
        if !p.is_aligned() {
            return None;
        }
        unsafe { p.as_ref() }
    }

    /// # Safety
    /// The graphics table selected by this header must be immutable and
    /// live throughout the borrow, including the negotiated tail.
    pub unsafe fn graphics_parameters(&self) -> Option<&GraphicsParameters> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, GRAPHICS_PARAMETERS_FEATURES)
        {
            return None;
        }
        let p = (self.graphics)().cast::<GraphicsParameters>();
        if !p.is_aligned() {
            return None;
        }
        unsafe { p.as_ref() }
    }
}

/// Absolute suballocation offset and row pitch in bytes, both multiples
/// of 64. Compressed levels use whole rows of blocks. Reserved must be 0.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphicsMip {
    pub offset: u64,
    pub row_pitch: u32,
    pub reserved: u32,
}

/// Vulkan numeric enum values. The single-sample source is a 2D view
/// with 1..=15 consecutive mip levels, largest first. All pointers are
/// borrowed for this call. Coverage fields refer to the draw target.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GraphicsSampling {
    pub source: Handle,
    pub levels: *const GraphicsMip,
    pub level_count: u32,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub min_filter: u32,
    pub mag_filter: u32,
    pub mipmap_mode: u32,
    pub address_mode_u: u32,
    pub address_mode_v: u32,
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub mip_lod_bias: f32,
    pub samples: u32,
    pub sample_mask: u32,
    pub alpha_to_coverage: u32,
}

/// Texel corners [x0,y0,x1,y1], independently reversible on each axis.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphicsBlit {
    pub src: [i32; 4],
    pub dst: [i32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphicsRegion {
    pub src: [u32; 2],
    pub dst: [u32; 2],
    pub extent: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GraphicsTarget {
    pub target: Handle,
    pub target_offset: u64,
    pub row_pitch: u32,
    pub width: u32,
    pub height: u32,
    pub bgra: u32,
}
/// All offsets and strides are in bytes. The optional clear value is a
/// borrowed, logical RGBA8 value. NULL requests a load of the previous color.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GraphicsDraw {
    pub vertices: Handle,
    pub vertex_offset: u64,
    pub vertex_stride: u32,
    pub vertex_count: u32,
    pub target: Handle,
    pub target_offset: u64,
    pub row_pitch: u32,
    pub width: u32,
    pub height: u32,
    pub bgra: u32,
    pub clear: *const u8,
}

#[repr(C)]
pub struct Compute {
    pub compile: unsafe extern "C" fn(
        *const u32,
        usize,
        *const std::ffi::c_char,
        *const u32,
        usize,
    ) -> Handle,
    pub reflect: unsafe extern "C" fn(Handle, *mut u32, *mut u32, *mut u32) -> bool,
    pub destroy: unsafe extern "C" fn(Handle),
    pub submit: unsafe extern "C" fn(Handle, Handle, *const u8, usize, Handle, u64) -> Handle,
    pub map: unsafe extern "C" fn(Handle, u64, usize) -> *mut u8,
    pub unmap: unsafe extern "C" fn(Handle),
    pub gpu_id: unsafe extern "C" fn(Handle) -> u32,
    pub grid: unsafe extern "C" fn(Handle, *mut u32, *mut u32) -> bool,
    pub submit_1d:
        unsafe extern "C" fn(Handle, Handle, *const u8, usize, Handle, u64, u32, u64) -> Handle,
    pub read_dispatch: unsafe extern "C" fn(Handle, Handle, u64, *mut u32) -> bool,
}

/// An active 32-bit UBO component. Offset is in bytes from the start
/// of the descriptor, independent of the VkDeviceMemory binding.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UniformWord {
    pub set: u32,
    pub binding: u32,
    pub offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Uniforms {
    pub count: u32,
    pub words: [UniformWord; 62],
}

impl Default for Uniforms {
    fn default() -> Self {
        Self {
            count: 0,
            words: [UniformWord::default(); 62],
        }
    }
}

/// Compute retains its original layout. When the tail is negotiated,
/// submit and submit_1d take the declared push bytes followed by count
/// little-endian words in reflection order.
#[repr(C)]
pub struct ComputeUniforms {
    pub base: Compute,
    pub uniforms: unsafe extern "C" fn(Handle, *mut Uniforms) -> bool,
    pub read_uniform: unsafe extern "C" fn(Handle, Handle, u64, *mut u32) -> bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AddressInfo {
    pub operation: u32,
    pub local_x: u32,
    pub push_bytes: u32,
}

/// Physical-storage programs have distinct token types and no storage
/// descriptors. Submit borrows the complete live allocation snapshot of
/// one logical device. A successful job separately pins every GPU reference.
#[repr(C)]
pub struct ComputeAddress {
    pub base: ComputeUniforms,
    pub buffer_address: unsafe extern "C" fn(Handle, Handle) -> u64,
    pub compile_address: unsafe extern "C" fn(
        *const u32,
        usize,
        *const std::ffi::c_char,
        *const u32,
        usize,
        *mut AddressInfo,
    ) -> Handle,
    pub destroy_address: unsafe extern "C" fn(Handle),
    pub submit_address:
        unsafe extern "C" fn(Handle, Handle, *const u8, usize, u32, *const Handle, usize) -> Handle,
}
/// Reflected contract for a pair of ordered device jobs. These tokens
/// are separate from both scalar and physical-storage executables.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct VisibilityInfo {
    pub set: u32,
    pub binding: u32,
    pub local_x: u32,
    pub producer: u32,
    pub device_scope: u32,
}
#[repr(C)]
pub struct ComputeVisibility {
    pub base: ComputeAddress,
    pub compile_visibility: unsafe extern "C" fn(
        *const u32,
        usize,
        *const std::ffi::c_char,
        *const u32,
        usize,
        *mut VisibilityInfo,
    ) -> Handle,
    pub destroy_visibility: unsafe extern "C" fn(Handle),
    pub submit_visibility:
        unsafe extern "C" fn(Handle, Handle, *const u8, usize, Handle, u64, u32, u64) -> Handle,
}
/// One invocation writes five 32-bit values to a 32-byte storage record.
/// The core derives the dispatch size from the reflected X dimension.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SubgroupInfo {
    pub set: u32,
    pub binding: u32,
    pub local_x: u32,
}

#[repr(C)]
pub struct ComputeSubgroup {
    pub base: ComputeVisibility,
    pub compile_subgroup: unsafe extern "C" fn(
        *const u32,
        usize,
        *const std::ffi::c_char,
        *const u32,
        usize,
        *mut SubgroupInfo,
    ) -> Handle,
    pub destroy_subgroup: unsafe extern "C" fn(Handle),
    pub submit_subgroup: unsafe extern "C" fn(Handle, Handle, Handle, u64, u32, u64) -> Handle,
}

/// Verified layout of a broadcast program. Stride includes guard words
/// that the shader must leave untouched. The caller enables all requirements
/// on its logical device before using the returned executable.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BallotInfo {
    pub set: u32,
    pub binding: u32,
    pub local_x: u32,
    pub stride: u32,
    pub push_bytes: u32,
    pub requires: u32,
    /// Bit i is set when push word i is statically read.
    pub push_mask: u32,
    /// Every member in the declared block, including dead members.
    pub declared_push_mask: u32,
}

#[repr(C)]
pub struct ComputeBallot {
    pub base: ComputeSubgroup,
    pub compile_ballot: unsafe extern "C" fn(
        *const u32,
        usize,
        *const std::ffi::c_char,
        *const u32,
        usize,
        *mut BallotInfo,
    ) -> Handle,
    pub destroy_ballot: unsafe extern "C" fn(Handle),
    pub submit_ballot:
        unsafe extern "C" fn(Handle, Handle, *const u8, usize, Handle, u64, u32, u64) -> Handle,
}

/// Uses the existing standard executable handle and its original destructor.
/// The last argument receives whether the declared uniform block needs base
/// array or structure alignment instead of extended alignment.
#[repr(C)]
pub struct ComputeLayout {
    pub base: ComputeBallot,
    pub compile_layout: unsafe extern "C" fn(
        *const u32,
        usize,
        *const std::ffi::c_char,
        *const u32,
        usize,
        *mut u32,
    ) -> Handle,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DotInfo {
    pub set: u32,
    pub binding: u32,
    pub local_x: u32,
    pub width: u32,
    pub components: u32,
    pub packed: u32,
    pub maintenance4: u32,
}

#[repr(C)]
pub struct ComputeDot {
    pub base: ComputeLayout,
    pub compile_dot: unsafe extern "C" fn(
        *const u32,
        usize,
        *const std::ffi::c_char,
        *const u32,
        usize,
        *mut DotInfo,
    ) -> Handle,
    pub destroy_dot: unsafe extern "C" fn(Handle),
    pub submit_dot:
        unsafe extern "C" fn(Handle, Handle, *const u8, usize, Handle, u64, u32, u64) -> Handle,
}

/// A range-aware submit for an existing typed executable. The last
/// argument is the effective positive descriptor length in bytes, even
/// when it covers less than a single scalar. Standard includes both
/// scalar and indexed programs, with uniform values after push data.
pub type RobustSubmit =
    unsafe extern "C" fn(Handle, Handle, *const u8, usize, Handle, u64, u32, u64) -> Handle;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct UniformBlock {
    pub set: u32,
    pub binding: u32,
    pub bytes: u32,
}
#[repr(C)]
pub struct ComputeRobust {
    pub base: ComputeDot,
    pub standard: RobustSubmit,
    pub visibility: RobustSubmit,
    pub subgroup: RobustSubmit,
    pub ballot: RobustSubmit,
    pub dot: RobustSubmit,
    pub uniform_block: unsafe extern "C" fn(Handle, u32, *mut UniformBlock) -> i32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct WorkgroupInfo {
    pub set: u32,
    pub binding: u32,
    pub local_x: u32,
    pub maintenance4: u32,
}

#[repr(C)]
pub struct ComputeWorkgroup {
    pub base: ComputeRobust,
    pub workgroup_limit: unsafe extern "C" fn(Handle) -> u32,
    pub compile_workgroup: unsafe extern "C" fn(
        *const u32,
        usize,
        *const std::ffi::c_char,
        *const u32,
        usize,
        *mut WorkgroupInfo,
    ) -> Handle,
    pub destroy_workgroup: unsafe extern "C" fn(Handle),
    pub submit_workgroup: RobustSubmit,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TimestampInfo {
    pub frequency_hz: u64,
    pub valid_bits: u32,
    pub reserved: u32,
}

/// The regular fence and marker token have independent ownership.
/// Read a marker only after the corresponding fence reports success.
#[repr(C)]
pub struct ComputeTimestamp {
    pub base: ComputeWorkgroup,
    pub timestamp_info: unsafe extern "C" fn(Handle, *mut TimestampInfo) -> bool,
    pub write_timestamp: unsafe extern "C" fn(Handle, *mut Handle) -> Handle,
    pub read_timestamp: unsafe extern "C" fn(Handle, *mut u64) -> bool,
    pub destroy_timestamp: unsafe extern "C" fn(Handle),
}

/// Arguments refer to a live 12-byte Vulkan dispatch command. The
/// provider reads the counts on the GPU once the predecessors retire.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IndirectDispatch {
    pub arguments: Handle,
    pub offset: u64,
    pub robust: u32,
    pub reserved: u32,
}

pub type IndirectSubmit = unsafe extern "C" fn(
    Handle,
    Handle,
    *const u8,
    usize,
    Handle,
    u64,
    u64,
    *const IndirectDispatch,
) -> Handle;

#[repr(C)]
pub struct ComputeIndirect {
    pub base: ComputeTimestamp,
    pub standard: IndirectSubmit,
    pub visibility: IndirectSubmit,
    pub subgroup: IndirectSubmit,
    pub ballot: IndirectSubmit,
    pub dot: IndirectSubmit,
    pub workgroup: IndirectSubmit,
    /// The upper bound is the number of workgroups whose addresses are
    /// covered by the logical bindings, independent of the command words.
    pub address: unsafe extern "C" fn(
        Handle,
        Handle,
        *const u8,
        usize,
        u32,
        *const Handle,
        usize,
        *const IndirectDispatch,
    ) -> Handle,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AtomicInfo {
    pub set: u32,
    pub binding: u32,
    pub local_x: u32,
    pub push_bytes: u32,
    pub return_values: u32,
    pub reserved: u32,
    pub push_mask: u64,
}

/// A single counter at word zero, optionally followed by one previous
/// value per invocation. A short robust output must not reduce the grid.
#[repr(C)]
pub struct ComputeAtomic {
    pub base: ComputeIndirect,
    pub compile_atomic: unsafe extern "C" fn(
        *const u32,
        usize,
        *const std::ffi::c_char,
        *const u32,
        usize,
        *mut AtomicInfo,
    ) -> Handle,
    pub submit_atomic: RobustSubmit,
    pub submit_atomic_indirect: IndirectSubmit,
    pub destroy_atomic: unsafe extern "C" fn(Handle),
}

/// One invocation reads and writes disjoint, statically bounded words of
/// a single SSBO. The push mask counts live 32-bit words from offset zero.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScatterInfo {
    pub set: u32,
    pub binding: u32,
    pub push_bytes: u32,
    pub push_mask: u32,
    pub required_bytes: u32,
    pub maintenance4: u32,
}

#[repr(C)]
pub struct ComputeScatter {
    pub base: ComputeAtomic,
    pub compile_scatter: unsafe extern "C" fn(
        *const u32,
        usize,
        *const std::ffi::c_char,
        *const u32,
        usize,
        *mut ScatterInfo,
    ) -> Handle,
    pub submit_scatter: RobustSubmit,
    pub destroy_scatter: unsafe extern "C" fn(Handle),
}

/// Each descriptor is [set, binding]. An inactive optional binding is zero.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VectorInfo {
    pub storage: [u32; 2],
    pub uniform: [u32; 2],
    pub image: [u32; 2],
    pub local: [u32; 2],
    pub shared_bytes: u32,
    pub flags: u32,
}

/// The caller initializes every field. Missing image and uniform bindings
/// have zero sizes. The private program, BOs and device stay live until
/// submission returns. Returned fences own the GPU allocation references.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct VectorDispatch {
    pub storage: Handle,
    pub offset: u64,
    pub range: u64,
    pub image: Handle,
    pub image_offset: u64,
    pub size: [u32; 2],
    pub stride: u32,
    pub groups: [u32; 2],
    pub word_count: u32,
    pub words: [u32; 4],
}
#[repr(C)]
pub struct ComputeVector {
    pub base: ComputeScatter,
    pub compile_vector: unsafe extern "C" fn(
        *const u32,
        usize,
        *const std::ffi::c_char,
        *const u32,
        usize,
        *mut VectorInfo,
    ) -> Handle,
    /// Zero means the launch or its address proof was rejected.
    pub vector_storage_bytes: unsafe extern "C" fn(Handle, u32, u32) -> u64,
    pub submit_vector: unsafe extern "C" fn(Handle, Handle, *const VectorDispatch) -> Handle,
    pub destroy_vector: unsafe extern "C" fn(Handle),
    /// Zero when full-register residency cannot be established.
    pub vector_limit: unsafe extern "C" fn(Handle) -> u32,
}

impl Api {
    /// # Safety
    /// The negotiated table must remain immutable and live for this borrow.
    pub unsafe fn compute_vector(&self) -> Option<&ComputeVector> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, VECTOR_FEATURES)
        {
            return None;
        }
        let table = (self.compute)().cast::<ComputeVector>();
        if !table.is_aligned() {
            return None;
        }
        unsafe { table.as_ref() }
    }

    /// # Safety
    /// The negotiated table must remain immutable and live for this borrow.
    pub unsafe fn compute_scatter(&self) -> Option<&ComputeScatter> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, SCATTER_FEATURES)
        {
            return None;
        }
        let table = (self.compute)().cast::<ComputeScatter>();
        if !table.is_aligned() {
            return None;
        }
        unsafe { table.as_ref() }
    }

    /// # Safety
    /// The negotiated table must remain immutable and live for this borrow.
    pub unsafe fn compute_atomic(&self) -> Option<&ComputeAtomic> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, ATOMIC_FEATURES)
        {
            return None;
        }
        let table = (self.compute)().cast::<ComputeAtomic>();
        if !table.is_aligned() {
            return None;
        }
        unsafe { table.as_ref() }
    }

    /// # Safety
    /// The negotiated table must remain immutable and live for this borrow.
    pub unsafe fn compute_indirect(&self) -> Option<&ComputeIndirect> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, INDIRECT_FEATURES)
        {
            return None;
        }
        let table = (self.compute)().cast::<ComputeIndirect>();
        if !table.is_aligned() {
            return None;
        }
        unsafe { table.as_ref() }
    }

    /// # Safety
    /// The provider keeps the negotiated compute table live and immutable.
    pub unsafe fn compute_timestamp(&self) -> Option<&ComputeTimestamp> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, TIMESTAMP_FEATURES)
        {
            return None;
        }
        let table = (self.compute)().cast::<ComputeTimestamp>();
        if !table.is_aligned() {
            return None;
        }
        unsafe { table.as_ref() }
    }

    /// # Safety
    /// The negotiated compute table must be immutable and live for this borrow.
    pub unsafe fn compute_workgroup(&self) -> Option<&ComputeWorkgroup> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, WORKGROUP_FEATURES)
        {
            return None;
        }
        let p = (self.compute)().cast::<ComputeWorkgroup>();
        if !p.is_aligned() {
            return None;
        }
        unsafe { p.as_ref() }
    }

    /// # Safety
    /// The root and its feature-selected compute prefix must be immutable
    /// and live for this entire borrow. Never cast a short prefix.
    pub unsafe fn compute_robust(&self) -> Option<&ComputeRobust> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, ROBUST_FEATURES)
        {
            return None;
        }
        let p = (self.compute)().cast::<ComputeRobust>();
        if !p.is_aligned() {
            return None;
        }
        unsafe { p.as_ref() }
    }

    /// # Safety
    /// The provider keeps each negotiated table immutable and live for
    /// the lifetime of this root. Check the entire prefix before casting.
    pub unsafe fn compute_dot(&self) -> Option<&ComputeDot> {
        if !self.header.supports(MAJOR, MINOR, API_BYTES, DOT_FEATURES) {
            return None;
        }
        let p = (self.compute)().cast::<ComputeDot>();
        if !p.is_aligned() {
            return None;
        }
        unsafe { p.as_ref() }
    }

    /// # Safety
    /// The feature bits describe the complete layout extension, which
    /// must remain valid through the lifetime of the root.
    pub unsafe fn compute_layout(&self) -> Option<&ComputeLayout> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, LAYOUT_FEATURES)
        {
            return None;
        }
        let p = (self.compute)().cast::<ComputeLayout>();
        if !p.is_aligned() {
            return None;
        }
        unsafe { p.as_ref() }
    }

    /// # Safety
    /// The root advertises this extension only for a complete, immutable
    /// table whose lifetime covers the root. Negotiate before extending.
    pub unsafe fn compute_ballot(&self) -> Option<&ComputeBallot> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, BALLOT_FEATURES)
        {
            return None;
        }
        let p = (self.compute)().cast::<ComputeBallot>();
        if !p.is_aligned() {
            return None;
        }
        unsafe { p.as_ref() }
    }

    /// # Safety
    /// The feature bits must describe a stable repr(C) table for the
    /// lifetime of this API. Do not inspect the tail before negotiation.
    pub unsafe fn compute_subgroup(&self) -> Option<&ComputeSubgroup> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, SUBGROUP_FEATURES)
        {
            return None;
        }
        let p = (self.compute)().cast::<ComputeSubgroup>();
        if !p.is_aligned() {
            return None;
        }
        unsafe { p.as_ref() }
    }
    /// # Safety
    /// The root table must honor its feature mask and return a stable
    /// address for the extended compute table throughout its lifetime.
    pub unsafe fn compute_visibility(&self) -> Option<&ComputeVisibility> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, VISIBILITY_FEATURES)
        {
            return None;
        }
        let p = (self.compute)().cast::<ComputeVisibility>();
        if !p.is_aligned() {
            return None;
        }
        unsafe { p.as_ref() }
    }
    /// # Safety
    /// The provider guarantees the negotiated prefix and immutable tail
    /// live as long as this API. No extended reference precedes negotiation.
    pub unsafe fn compute_address(&self) -> Option<&ComputeAddress> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, ADDRESS_FEATURES)
        {
            return None;
        }
        let p = (self.compute)().cast::<ComputeAddress>();
        if !p.is_aligned() {
            return None;
        }
        unsafe { p.as_ref() }
    }

    /// # Safety
    /// The API provider must honor its negotiated feature mask and keep
    /// the immutable compute table alive for at least the API lifetime.
    pub unsafe fn compute_uniforms(&self) -> Option<&ComputeUniforms> {
        if !self.header.supports(
            MAJOR,
            MINOR,
            API_BYTES,
            COMPUTE | COMPUTE_1D | COMPUTE_UNIFORMS,
        ) {
            return None;
        }
        let p = (self.compute)().cast::<ComputeUniforms>();
        if !p.is_aligned() {
            return None;
        }
        // SAFETY: COMPUTE_UNIFORMS guarantees the full repr(C) object.
        unsafe { p.as_ref() }
    }
}

#[repr(C)]
pub struct GlApi {
    pub create: unsafe extern "C" fn(u32, Handle) -> Handle,
    pub destroy: unsafe extern "C" fn(Handle),
    pub bind: unsafe extern "C" fn(Handle) -> bool,
    pub get_proc: unsafe extern "C" fn(*const std::ffi::c_char) -> *const c_void,
    pub record_error: extern "C" fn(u32),
    pub unbind: unsafe extern "C" fn(Handle) -> bool,
    pub begin: extern "C" fn(u32),
    pub pending: extern "C" fn() -> bool,
    pub flush: unsafe extern "C" fn(Handle, Handle, u32, u32, u32, u32) -> i32,
    pub is_current: unsafe extern "C" fn(Handle) -> bool,
    pub configure: extern "C" fn(u32, u32, bool),
    pub clear_mask: extern "C" fn(u32, u32) -> u32,
    pub framebuffer: extern "C" fn() -> *const FrameApi,
    pub finish_compute: extern "C" fn() -> u32,
    pub read_pixels:
        unsafe extern "C" fn(pixel::Request, pixel::Source, Handle, pixel::Fetch) -> u32,
}

impl GlApi {
    /// Tell the core about the clear color, which is in its queries.
    pub fn clear_color(&self, [r, g, b, a]: [f32; 4]) {
        // SAFETY: the name is NUL-terminated, and the table resident.
        let f = unsafe { (self.get_proc)(c"glClearColor".as_ptr()) };
        if !f.is_null() {
            // SAFETY: the function of this name takes four floats.
            let f: extern "C" fn(f32, f32, f32, f32) = unsafe { std::mem::transmute(f) };
            f(r, g, b, a)
        }
    }
}

#[repr(C)]
pub struct GlOcclusion {
    pub base: GlApi,
    /// A valid result getter for this context and ID must submit pending
    /// raster work. The final flags denote desktop-only and 64-bit getters.
    /// This callback never waits, changes GL state or records an error.
    pub pending: extern "C" fn(u32, bool, bool) -> bool,
    /// Default surface arguments follow FrameApi::flush_depth. For a
    /// bound FBO pass null handles, zero dimensions and false. Return
    /// zero on completion, OCCLUSION_PENDING or OCCLUSION_RETRY without
    /// waiting on the GPU, or a negative ordinary submission error.
    pub poll: unsafe extern "C" fn(Handle, Handle, u32, u32, u32, u32, Handle, bool) -> i32,
}

impl Api {
    /// # Safety
    /// The provider must keep the advertised table resident for this borrow.
    pub unsafe fn gl_occlusion(&self) -> Option<&GlOcclusion> {
        let required = SHADER_OBJECTS
            | CONDITIONAL_BIND
            | LINEAR_DRAWS
            | RASTER
            | FRAMEBUFFER
            | GL_COMPUTE
            | GL_PIXEL_TRANSFER
            | GL_OCCLUSION;
        if !self.header.supports(MAJOR, MINOR, API_BYTES, required) {
            return None;
        }
        // SAFETY: check every prefix feature before fetching or widening
        // the resident GL pointer. Old tables end at read_pixels or earlier.
        let table = (self.gl)().cast::<GlOcclusion>();
        if !table.is_aligned() {
            return None;
        }
        unsafe { table.as_ref() }
    }
}

#[repr(C)]
pub struct FrameHandoff {
    pub base: FrameReplay,
    /// The vendor must have no unresolved markers, external waits, indirect
    /// draw or outstanding poll. Zero completes the bind. A negative flush
    /// status leaves it unchanged and never permits replay.
    pub try_bind: extern "C" fn(u32, u32) -> i32,
}

impl FrameHandoff {
    /// A vendor is linked against one resident, immutable Core. Cache
    /// absence too, so an old provider needs no repeated negotiation.
    pub fn resident() -> Option<&'static Self> {
        static TABLE: std::sync::OnceLock<Option<&'static FrameHandoff>> =
            std::sync::OnceLock::new();
        *TABLE.get_or_init(|| {
            let provider = core(GL_FRAME_HANDOFF)?;
            // SAFETY: the linked provider retains its negotiated prefixes.
            unsafe { provider.frame_handoff() }
        })
    }

    /// Never dispatch a current context through another framebuffer table.
    pub fn switch(&self, current: &FrameApi, target: u32, name: u32) -> Option<i32> {
        if !std::ptr::eq(current, &self.base.base.base) {
            return None;
        }
        let code = (self.try_bind)(target, name);
        (code != FRAME_DECLINED).then_some(code)
    }
}

#[repr(C)]
pub struct FrameReplay {
    pub base: FrameCopy,
    pub copy: extern "C" fn(copy::Request, copy::Apply),
    pub call: extern "C" fn(u32, copy::Apply),
    pub calls: unsafe extern "C" fn(i32, u32, *const c_void, copy::Apply),
}

#[repr(C)]
pub struct FrameCopy {
    pub base: FrameApi,
    /// Pass null for a user framebuffer. The vendor pins the default read
    /// image through the call. No target pointer is retained.
    pub copy_tex: unsafe extern "C" fn(copy::Request, *const blit::Target) -> u32,
}

impl Api {
    /// # Safety
    /// The provider must retain every advertised GL and framebuffer prefix.
    pub unsafe fn frame_handoff(&self) -> Option<&FrameHandoff> {
        if !self.header.supports(
            MAJOR,
            MINOR,
            API_BYTES,
            GL_FRAME_HANDOFF | GL_COMPUTE | GL_OCCLUSION | CONDITIONAL_BIND | LINEAR_DRAWS | RASTER,
        ) {
            return None;
        }
        // SAFETY: validate the nested prefixes before obtaining the pointer
        // from the provider. Only the extended object includes try_bind.
        let required = GL_COPY_LIST | LEGACY_STATE;
        if !self.header.supports(MAJOR, MINOR, API_BYTES, required) {
            return None;
        }
        unsafe { self.copy_table()?.cast::<FrameHandoff>().as_ref() }
    }

    /// # Safety
    /// The provider must retain the negotiated frame and replay tables.
    pub unsafe fn frame_replay(&self) -> Option<&FrameReplay> {
        if !self
            .header
            .supports(MAJOR, MINOR, API_BYTES, GL_COPY_LIST | LEGACY_STATE)
        {
            return None;
        }
        // SAFETY: both extension bits are checked before widening the
        // prefix. The provider retains the complete FrameReplay object.
        let frame = unsafe { self.copy_table()? }.cast::<FrameReplay>();
        unsafe { frame.as_ref() }
    }

    /// # Safety
    /// The provider must keep both negotiated tables live for this borrow.
    pub unsafe fn frame_copy(&self) -> Option<&FrameCopy> {
        // SAFETY: the negotiated provider pins its original table.
        unsafe { self.copy_table()?.as_ref() }
    }

    unsafe fn copy_table(&self) -> Option<*const FrameCopy> {
        let required =
            SHADER_OBJECTS | FRAMEBUFFER | GL_PIXEL_TRANSFER | GL_FRAME_BLIT | GL_COPY_TEX;
        if !self.header.supports(MAJOR, MINOR, API_BYTES, required) {
            return None;
        }
        let gl = (self.gl)();
        if !gl.is_aligned() {
            return None;
        }
        // SAFETY: GL_PIXEL_TRANSFER covers the last field of GlApi.
        let frame = (unsafe { gl.as_ref()? }.framebuffer)().cast::<FrameCopy>();
        if !frame.is_aligned() {
            return None;
        }
        Some(frame)
    }
}

#[repr(C)]
pub struct FrameApi {
    pub associate: unsafe extern "C" fn(Handle, Handle) -> bool,
    pub bound: extern "C" fn(bool) -> bool,
    pub flush: extern "C" fn() -> i32,
    pub read: unsafe extern "C" fn(i32, i32, i32, i32, u32, u32, Handle),
    pub bind: extern "C" fn(u32, u32),
    pub flush_depth: unsafe extern "C" fn(Handle, Handle, u32, u32, u32, u32, Handle, bool) -> i32,
    /// Optional final output receives the GL bits actually written, zero
    /// on error or a successful operation that modified no pixels.
    pub blit: unsafe extern "C" fn(
        blit::Request,
        *const blit::Target,
        *const blit::Target,
        *mut u32,
    ) -> u32,
}

pub const API_BYTES: u32 = size_of::<Api>() as u32;
impl Header {
    pub const fn new(features: u64) -> Self {
        Self {
            major: MAJOR,
            minor: MINOR,
            bytes: API_BYTES,
            features,
        }
    }
    pub const fn supports(&self, major: u16, minor: u16, bytes: u32, features: u64) -> bool {
        self.major == major
            && self.minor >= minor
            && bytes >= size_of::<Header>() as u32
            && self.bytes >= bytes
            && self.features & features == features
    }
}

/// # Safety
/// The provider must return an immutable, process-lifetime table containing at
/// least a valid header. A positive size claim must cover that many valid bytes.
pub unsafe fn resolve(
    query: unsafe extern "C" fn(u16, u16, u32, u64) -> *const Header,
    features: u64,
) -> Option<&'static Api> {
    // SAFETY: query only receives scalar requirements, the prefix is guaranteed above.
    let p = unsafe { query(MAJOR, MINOR, API_BYTES, features) };
    let h = unsafe { p.as_ref() }?;
    if !h.supports(MAJOR, MINOR, API_BYTES, features) {
        return None;
    }
    // SAFETY: full table size, version and feature mask checked before extending the view.
    Some(unsafe { &*p.cast::<Api>() })
}

#[cfg(target_os = "linux")]
pub fn core(features: u64) -> Option<&'static Api> {
    unsafe extern "C" {
        fn g31_get_api_v1(major: u16, minor: u16, bytes: u32, features: u64) -> *const Header;
    }
    // SAFETY: packaging links each consumer against the nodelete core.
    unsafe { resolve(g31_get_api_v1, features) }
}

#[cfg(not(target_os = "linux"))]
pub fn core(_: u64) -> Option<&'static Api> {
    None
}

/// Opaque objects are returned to the module that allocated them for disposal.
/// Return null on allocation failure and immediately drop the supplied value.
pub fn allocate<T>(value: T) -> *mut T {
    if align_of::<T>() > align_of::<libc::max_align_t>() || size_of::<T>() == 0 {
        return ptr::null_mut();
    }
    // SAFETY: checked malloc alignment for T, storage is initialized only on success.
    let p = unsafe { libc::malloc(size_of::<T>()).cast::<T>() };
    if !p.is_null() {
        unsafe { p.write(value) }
    }
    p
}
/// # Safety
/// The caller transfers sole ownership of a live pointer from allocate::<T>, or null.
pub unsafe fn release<T>(p: *mut T) {
    if !p.is_null() {
        // SAFETY: last owner with no other pending users and matched allocator.
        unsafe {
            ptr::drop_in_place(p);
            libc::free(p.cast());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_and_compatibility() {
        assert_eq!(size_of::<Header>(), 16);
        assert_eq!(std::mem::offset_of!(Api, open), 16);
        assert_eq!(std::mem::offset_of!(Api, transfer), 72);
        assert_eq!(std::mem::offset_of!(Api, compute), 136);
        assert_eq!(std::mem::offset_of!(Api, transfer_buffer), 144);
        assert_eq!(std::mem::offset_of!(Api, graphics), 152);
        assert_eq!(API_BYTES, 160);
        assert_eq!(std::mem::offset_of!(Graphics, submit4), 24);
        assert_eq!(std::mem::offset_of!(Graphics, resolve4), 32);
        assert_eq!(std::mem::offset_of!(Graphics, resolve_region4), 40);
        assert_eq!(std::mem::offset_of!(Graphics, sampled_binding), 48);
        assert_eq!(std::mem::offset_of!(Graphics, submit_sampled), 56);
        assert_eq!(std::mem::offset_of!(Graphics, blit_sampled), 64);
        assert_eq!(std::mem::offset_of!(Graphics, gpu_revision), 72);
        assert_eq!(size_of::<Graphics>(), 80);
        assert_eq!(GRAPHICS_COUNT, 1 << 39);
        assert_eq!(size_of::<GraphicsCount>(), 120);
        assert_eq!(std::mem::offset_of!(GraphicsCount, base), 0);
        assert_eq!(std::mem::offset_of!(GraphicsCount, submit_count), 112);
        assert_eq!(GRAPHICS_CLEAR, 1 << 46);
        assert_eq!(GRAPHICS_SCISSOR, 1 << 47);
        assert_eq!(size_of::<ScissoredDraw>(), 40);
        assert_eq!(std::mem::offset_of!(ScissoredDraw, rect), 24);
        assert_eq!(size_of::<GraphicsScissor>(), 136);
        assert_eq!(std::mem::offset_of!(GraphicsScissor, base), 0);
        assert_eq!(std::mem::offset_of!(GraphicsScissor, submit_scissored), 128);
        assert_eq!(size_of::<AttachmentClear>(), 24);
        assert_eq!(std::mem::offset_of!(AttachmentClear, color), 16);
        assert_eq!(std::mem::offset_of!(AttachmentClear, samples), 20);
        assert_eq!(size_of::<GraphicsClear>(), 128);
        assert_eq!(std::mem::offset_of!(GraphicsClear, base), 0);
        assert_eq!(std::mem::offset_of!(GraphicsClear, clear_attachment), 120);
        assert_eq!(size_of::<CountDraw>(), 112);
        assert_eq!(std::mem::offset_of!(CountDraw, base), 0);
        assert_eq!(std::mem::offset_of!(CountDraw, count_buffer), 96);
        assert_eq!(std::mem::offset_of!(CountDraw, count_offset), 104);
        assert_eq!(size_of::<GraphicsIndirect>(), 112);
        assert_eq!(std::mem::offset_of!(GraphicsIndirect, base), 0);
        assert_eq!(std::mem::offset_of!(GraphicsIndirect, submit_indirect), 104);
        assert_eq!(size_of::<IndirectDraw>(), 96);
        assert_eq!(std::mem::offset_of!(IndirectDraw, arguments), 0);
        assert_eq!(std::mem::offset_of!(IndirectDraw, argument_offset), 8);
        assert_eq!(std::mem::offset_of!(IndirectDraw, indices), 16);
        assert_eq!(std::mem::offset_of!(IndirectDraw, index_offset), 24);
        assert_eq!(std::mem::offset_of!(IndirectDraw, index_bytes), 32);
        assert_eq!(std::mem::offset_of!(IndirectDraw, vertex_bytes), 40);
        assert_eq!(std::mem::offset_of!(IndirectDraw, attribute), 48);
        assert_eq!(std::mem::offset_of!(IndirectDraw, index_width), 52);
        assert_eq!(std::mem::offset_of!(IndirectDraw, draw_index), 56);
        assert_eq!(std::mem::offset_of!(IndirectDraw, robust), 60);
        assert_eq!(std::mem::offset_of!(IndirectDraw, first_instance), 64);
        assert_eq!(std::mem::offset_of!(IndirectDraw, samples), 68);
        assert_eq!(std::mem::offset_of!(IndirectDraw, sample_mask), 72);
        assert_eq!(std::mem::offset_of!(IndirectDraw, alpha_to_coverage), 76);
        assert_eq!(std::mem::offset_of!(IndirectDraw, first_lane), 80);
        assert_eq!(std::mem::offset_of!(IndirectDraw, count), 84);
        assert_eq!(std::mem::offset_of!(IndirectDraw, instance), 88);
        assert_eq!(std::mem::offset_of!(IndirectDraw, reserved), 92);
        assert_eq!(size_of::<GraphicsIndexed>(), 104);
        assert_eq!(std::mem::offset_of!(GraphicsIndexed, base), 0);
        assert_eq!(std::mem::offset_of!(GraphicsIndexed, gather), 96);
        assert_eq!(size_of::<VertexGather>(), 48);
        assert_eq!(std::mem::offset_of!(VertexGather, index_offset), 0);
        assert_eq!(std::mem::offset_of!(VertexGather, vertex_offset), 8);
        assert_eq!(std::mem::offset_of!(VertexGather, vertex_bytes), 16);
        assert_eq!(std::mem::offset_of!(VertexGather, width), 24);
        assert_eq!(std::mem::offset_of!(VertexGather, count), 28);
        assert_eq!(std::mem::offset_of!(VertexGather, base), 32);
        assert_eq!(std::mem::offset_of!(VertexGather, attribute), 36);
        assert_eq!(std::mem::offset_of!(VertexGather, stride), 40);
        assert_eq!(std::mem::offset_of!(VertexGather, robust), 44);
        assert_eq!(size_of::<GraphicsParameters>(), 96);
        assert_eq!(std::mem::offset_of!(GraphicsParameters, base), 0);
        assert_eq!(std::mem::offset_of!(GraphicsParameters, compile_draw), 80);
        assert_eq!(std::mem::offset_of!(GraphicsParameters, submit_draw), 88);
        assert_eq!(size_of::<DrawValues>(), 24);
        assert_eq!(std::mem::offset_of!(DrawValues, base_vertex), 0);
        assert_eq!(std::mem::offset_of!(DrawValues, base_instance), 4);
        assert_eq!(std::mem::offset_of!(DrawValues, draw_index), 8);
        assert_eq!(std::mem::offset_of!(DrawValues, samples), 12);
        assert_eq!(std::mem::offset_of!(DrawValues, sample_mask), 16);
        assert_eq!(std::mem::offset_of!(DrawValues, alpha_to_coverage), 20);
        assert_eq!(GRAPHICS_REVISION, 1 << 24);
        let prior = Header::new(GRAPHICS_TABLE_FEATURES & !GRAPHICS_REVISION);
        assert!(!prior.supports(MAJOR, MINOR, API_BYTES, GRAPHICS_TABLE_FEATURES));
        assert!(prior.supports(MAJOR, MINOR, API_BYTES, GRAPHICS_SAMPLED));
        assert_eq!(size_of::<GraphicsMip>(), 16);
        assert_eq!(size_of::<GraphicsSampling>(), 80);
        assert_eq!(std::mem::offset_of!(GraphicsSampling, level_count), 16);
        assert_eq!(std::mem::offset_of!(GraphicsSampling, min_lod), 56);
        assert_eq!(std::mem::offset_of!(GraphicsSampling, samples), 68);
        assert_eq!(size_of::<GraphicsBlit>(), 32);
        assert_eq!(size_of::<GraphicsRegion>(), 24);
        assert_eq!(size_of::<GraphicsTarget>(), 32);
        assert_eq!(std::mem::offset_of!(GraphicsTarget, row_pitch), 16);
        assert_eq!(size_of::<GraphicsDraw>(), 64);
        assert_eq!(std::mem::offset_of!(GraphicsDraw, target), 24);
        assert_eq!(std::mem::offset_of!(GraphicsDraw, clear), 56);
        assert_eq!(std::mem::offset_of!(Compute, grid), 56);
        assert_eq!(size_of::<Compute>(), 80);
        assert_eq!(size_of::<ComputeAddress>(), 128);
        assert_eq!(size_of::<ComputeLayout>(), 208);
        assert_eq!(std::mem::offset_of!(ComputeLayout, base), 0);
        assert_eq!(std::mem::offset_of!(ComputeLayout, compile_layout), 200);
        assert_eq!(size_of::<DotInfo>(), 28);
        assert_eq!(size_of::<TimestampInfo>(), 16);
        assert_eq!(size_of::<IndirectDispatch>(), 24);
        assert_eq!(std::mem::offset_of!(IndirectDispatch, offset), 8);
        assert_eq!(std::mem::offset_of!(IndirectDispatch, robust), 16);
        assert_eq!(std::mem::offset_of!(IndirectDispatch, reserved), 20);
        assert_eq!(size_of::<ComputeIndirect>(), 400);
        assert_eq!(std::mem::offset_of!(ComputeIndirect, base), 0);
        assert_eq!(std::mem::offset_of!(ComputeIndirect, standard), 344);
        assert_eq!(std::mem::offset_of!(ComputeIndirect, visibility), 352);
        assert_eq!(std::mem::offset_of!(ComputeIndirect, subgroup), 360);
        assert_eq!(std::mem::offset_of!(ComputeIndirect, ballot), 368);
        assert_eq!(std::mem::offset_of!(ComputeIndirect, dot), 376);
        assert_eq!(std::mem::offset_of!(ComputeIndirect, workgroup), 384);
        assert_eq!(std::mem::offset_of!(ComputeIndirect, address), 392);
        assert_eq!(COMPUTE_ATOMIC, 1 << 42);
        assert_eq!(size_of::<AtomicInfo>(), 32);
        assert_eq!(std::mem::offset_of!(AtomicInfo, set), 0);
        assert_eq!(std::mem::offset_of!(AtomicInfo, binding), 4);
        assert_eq!(std::mem::offset_of!(AtomicInfo, local_x), 8);
        assert_eq!(std::mem::offset_of!(AtomicInfo, push_bytes), 12);
        assert_eq!(std::mem::offset_of!(AtomicInfo, return_values), 16);
        assert_eq!(std::mem::offset_of!(AtomicInfo, reserved), 20);
        assert_eq!(std::mem::offset_of!(AtomicInfo, push_mask), 24);
        assert_eq!(size_of::<ComputeAtomic>(), 432);
        assert_eq!(std::mem::offset_of!(ComputeAtomic, base), 0);
        assert_eq!(std::mem::offset_of!(ComputeAtomic, compile_atomic), 400);
        assert_eq!(std::mem::offset_of!(ComputeAtomic, submit_atomic), 408);
        assert_eq!(
            std::mem::offset_of!(ComputeAtomic, submit_atomic_indirect),
            416
        );
        assert_eq!(std::mem::offset_of!(ComputeAtomic, destroy_atomic), 424);
        assert_eq!(COMPUTE_VECTOR, 1 << 52);
        assert_eq!(size_of::<VectorInfo>(), 40);
        assert_eq!(size_of::<VectorDispatch>(), 80);
        assert_eq!(std::mem::offset_of!(VectorDispatch, image), 24);
        assert_eq!(std::mem::offset_of!(VectorDispatch, groups), 52);
        assert_eq!(std::mem::offset_of!(VectorDispatch, words), 64);
        assert_eq!(size_of::<ComputeVector>(), 496);
        assert_eq!(std::mem::offset_of!(ComputeVector, vector_limit), 488);
        assert_eq!(std::mem::offset_of!(ComputeVector, base), 0);
        assert_eq!(std::mem::offset_of!(ComputeVector, compile_vector), 456);
        assert_eq!(
            std::mem::offset_of!(ComputeVector, vector_storage_bytes),
            464
        );
        assert_eq!(std::mem::offset_of!(ComputeVector, submit_vector), 472);
        assert_eq!(std::mem::offset_of!(ComputeVector, destroy_vector), 480);
        assert_eq!(COMPUTE_SCATTER, 1 << 45);
        assert_eq!(size_of::<ScatterInfo>(), 24);
        assert_eq!(std::mem::offset_of!(ScatterInfo, set), 0);
        assert_eq!(std::mem::offset_of!(ScatterInfo, binding), 4);
        assert_eq!(std::mem::offset_of!(ScatterInfo, push_bytes), 8);
        assert_eq!(std::mem::offset_of!(ScatterInfo, push_mask), 12);
        assert_eq!(std::mem::offset_of!(ScatterInfo, required_bytes), 16);
        assert_eq!(std::mem::offset_of!(ScatterInfo, maintenance4), 20);
        assert_eq!(size_of::<ComputeScatter>(), 456);
        assert_eq!(std::mem::offset_of!(ComputeScatter, base), 0);
        assert_eq!(std::mem::offset_of!(ComputeScatter, compile_scatter), 432);
        assert_eq!(std::mem::offset_of!(ComputeScatter, submit_scatter), 440);
        assert_eq!(std::mem::offset_of!(ComputeScatter, destroy_scatter), 448);
        assert_eq!(std::mem::offset_of!(TimestampInfo, valid_bits), 8);
        assert_eq!(size_of::<ComputeTimestamp>(), 344);
        assert_eq!(std::mem::offset_of!(ComputeTimestamp, base), 0);
        assert_eq!(std::mem::offset_of!(ComputeTimestamp, timestamp_info), 312);
        assert_eq!(std::mem::offset_of!(ComputeTimestamp, write_timestamp), 320);
        assert_eq!(std::mem::offset_of!(ComputeTimestamp, read_timestamp), 328);
        assert_eq!(
            std::mem::offset_of!(ComputeTimestamp, destroy_timestamp),
            336
        );
        assert_eq!(size_of::<WorkgroupInfo>(), 16);
        assert_eq!(size_of::<ComputeWorkgroup>(), 312);
        assert_eq!(std::mem::offset_of!(ComputeWorkgroup, base), 0);
        assert_eq!(std::mem::offset_of!(ComputeWorkgroup, workgroup_limit), 280);
        assert_eq!(
            std::mem::offset_of!(ComputeWorkgroup, compile_workgroup),
            288
        );
        assert_eq!(
            std::mem::offset_of!(ComputeWorkgroup, destroy_workgroup),
            296
        );
        assert_eq!(
            std::mem::offset_of!(ComputeWorkgroup, submit_workgroup),
            304
        );
        assert_eq!(size_of::<ComputeRobust>(), 280);
        assert_eq!(size_of::<UniformBlock>(), 12);
        assert_eq!(std::mem::offset_of!(ComputeRobust, uniform_block), 272);
        assert_eq!(std::mem::offset_of!(ComputeRobust, base), 0);
        assert_eq!(std::mem::offset_of!(ComputeRobust, standard), 232);
        assert_eq!(std::mem::offset_of!(ComputeRobust, visibility), 240);
        assert_eq!(std::mem::offset_of!(ComputeRobust, subgroup), 248);
        assert_eq!(std::mem::offset_of!(ComputeRobust, ballot), 256);
        assert_eq!(std::mem::offset_of!(ComputeRobust, dot), 264);
        assert_eq!(size_of::<ComputeDot>(), 232);
        assert_eq!(std::mem::offset_of!(ComputeDot, base), 0);
        assert_eq!(std::mem::offset_of!(ComputeDot, compile_dot), 208);
        assert_eq!(std::mem::offset_of!(ComputeDot, destroy_dot), 216);
        assert_eq!(std::mem::offset_of!(ComputeDot, submit_dot), 224);
        assert_eq!(size_of::<BallotInfo>(), 32);
        assert_eq!(std::mem::offset_of!(BallotInfo, declared_push_mask), 28);
        assert_eq!(std::mem::offset_of!(BallotInfo, push_mask), 24);
        assert_eq!(size_of::<ComputeBallot>(), 200);
        assert_eq!(std::mem::offset_of!(ComputeBallot, base), 0);
        assert_eq!(std::mem::offset_of!(ComputeBallot, compile_ballot), 176);
        assert_eq!(std::mem::offset_of!(ComputeBallot, destroy_ballot), 184);
        assert_eq!(std::mem::offset_of!(ComputeBallot, submit_ballot), 192);
        assert_eq!(size_of::<SubgroupInfo>(), 12);
        assert_eq!(size_of::<ComputeSubgroup>(), 176);
        assert_eq!(std::mem::offset_of!(ComputeSubgroup, base), 0);
        assert_eq!(std::mem::offset_of!(ComputeSubgroup, compile_subgroup), 152);
        assert_eq!(std::mem::offset_of!(ComputeSubgroup, destroy_subgroup), 160);
        assert_eq!(std::mem::offset_of!(ComputeSubgroup, submit_subgroup), 168);
        assert_eq!(size_of::<VisibilityInfo>(), 20);
        assert_eq!(size_of::<ComputeVisibility>(), 152);
        assert_eq!(std::mem::offset_of!(ComputeVisibility, base), 0);
        assert_eq!(
            std::mem::offset_of!(ComputeVisibility, compile_visibility),
            128
        );
        assert_eq!(
            std::mem::offset_of!(ComputeVisibility, destroy_visibility),
            136
        );
        assert_eq!(
            std::mem::offset_of!(ComputeVisibility, submit_visibility),
            144
        );
        assert_eq!(size_of::<AddressInfo>(), 12);
        assert_eq!(std::mem::offset_of!(ComputeAddress, base), 0);
        assert_eq!(std::mem::offset_of!(ComputeAddress, buffer_address), 96);
        assert_eq!(std::mem::offset_of!(ComputeAddress, compile_address), 104);
        assert_eq!(std::mem::offset_of!(ComputeAddress, destroy_address), 112);
        assert_eq!(std::mem::offset_of!(ComputeAddress, submit_address), 120);
        assert_eq!(COMPUTE_UNIFORMS, 1 << 25);
        assert_eq!(std::mem::offset_of!(ComputeUniforms, base), 0);
        assert_eq!(std::mem::offset_of!(ComputeUniforms, uniforms), 80);
        assert_eq!(std::mem::offset_of!(ComputeUniforms, read_uniform), 88);
        assert_eq!(size_of::<ComputeUniforms>(), 96);
        assert_eq!(std::mem::offset_of!(UniformWord, offset), 8);
        assert_eq!(size_of::<UniformWord>(), 12);
        assert_eq!(std::mem::offset_of!(Uniforms, words), 4);
        assert_eq!(size_of::<Uniforms>(), 748);
        assert_eq!(size_of::<interop::Interop>(), 88);
        assert_eq!(size_of::<interop::Plane>(), 24);
        assert_eq!(size_of::<interop::ImageDesc>(), 128);
        assert_eq!(std::mem::offset_of!(GlApi, finish_compute), 104);
        assert_eq!(std::mem::offset_of!(GlApi, read_pixels), 112);
        assert_eq!(size_of::<GlApi>(), 120);
        assert_eq!(size_of::<pixel::Request>(), 32);
        assert_eq!(size_of::<pixel::Source>(), 24);
        assert_eq!(std::mem::offset_of!(pixel::Request, data), 24);
        assert_eq!(std::mem::offset_of!(pixel::Source, top_down), 20);
        assert_eq!(std::mem::offset_of!(FrameApi, blit), 48);
        assert_eq!(size_of::<FrameApi>(), 56);
        assert_eq!(GL_OCCLUSION, 1 << 43);
        assert_eq!(std::mem::offset_of!(GlOcclusion, base), 0);
        assert_eq!(std::mem::offset_of!(GlOcclusion, pending), 120);
        assert_eq!(std::mem::offset_of!(GlOcclusion, poll), 128);
        assert_eq!(size_of::<GlOcclusion>(), 136);
        assert_eq!(GL_COPY_TEX, 1 << 40);
        assert_eq!(std::mem::offset_of!(FrameCopy, base), 0);
        assert_eq!(std::mem::offset_of!(FrameCopy, copy_tex), 56);
        assert_eq!(size_of::<FrameCopy>(), 64);
        assert_eq!(std::mem::offset_of!(FrameReplay, base), 0);
        assert_eq!(std::mem::offset_of!(FrameReplay, copy), 64);
        assert_eq!(std::mem::offset_of!(FrameReplay, call), 72);
        assert_eq!(std::mem::offset_of!(FrameReplay, calls), 80);
        assert_eq!(size_of::<FrameReplay>(), 88);
        assert_eq!(std::mem::offset_of!(FrameHandoff, base), 0);
        assert_eq!(std::mem::offset_of!(FrameHandoff, try_bind), 88);
        assert_eq!(size_of::<FrameHandoff>(), 96);
        assert_eq!(size_of::<copy::Request>(), 44);
        assert_eq!(std::mem::offset_of!(copy::Request, sub), 40);
        assert_eq!(size_of::<blit::Request>(), 40);
        assert_eq!(size_of::<blit::Target>(), 32);
        let h = Header::new(PRIME);
        assert!(h.supports(1, 0, 16, PRIME));
        assert!(h.supports(1, 0, 144, PRIME));
        assert!(h.supports(1, 0, 152, PRIME));
        assert!(!h.supports(1, 0, API_BYTES, GRAPHICS));
        assert!(
            !Header {
                bytes: 152,
                ..Header::new(!0)
            }
            .supports(1, 0, API_BYTES, GRAPHICS)
        );
        assert!(!h.supports(1, 0, API_BYTES, BUFFER_TRANSFER));
        let old = Header {
            bytes: 144,
            ..Header::new(!0)
        };
        assert!(!old.supports(1, 0, API_BYTES, BUFFER_TRANSFER));
        for args in [
            (0, 0, 16, 0),
            (1, 1, 16, 0),
            (1, 0, 15, 0),
            (1, 0, API_BYTES + 1, 0),
            (1, 0, 80, LINEAR),
        ] {
            assert!(!h.supports(args.0, args.1, args.2, args.3));
        }
    }
    #[test]
    fn truncated_table_is_never_dereferenced() {
        unsafe extern "C" fn truncated(_: u16, _: u16, _: u32, _: u64) -> *const Header {
            &Header {
                major: 1,
                minor: 0,
                bytes: 16,
                features: !0,
            }
        }
        // SAFETY: the truncated table only promises a static header.
        assert!(unsafe { resolve(truncated, 0) }.is_none());
    }
}
