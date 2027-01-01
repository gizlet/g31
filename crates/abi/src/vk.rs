//! POD descriptor records for the general Vulkan graphics fast path.
//! All pointers are borrowed strictly for the duration of the FFI call.
use crate::Handle;

pub const MAX_SAMPLERS: usize = 16;
pub const MAX_UBOS: usize = 8;
/// What `DrawDesc` has room for.
pub const MAX_VERTEX_BINDINGS: usize = 8;
pub const MAX_VERTEX_ATTRS: usize = 8;
/// What a draw can have with [`VertexLists`].
pub const MAX_VERTEX_INPUTS: usize = 16;
pub const MAX_COLOR_ATTACHMENTS: usize = 8;
pub const MAX_INPUT_ATTACHMENTS: u32 = 8;
/// GRAPHICS_VK_INPUT. No sampler, `smp_binding` holds InputAttachmentIndex.
pub const KIND_INPUT_ATTACHMENT: u32 = 5;
/// A row of texels in a buffer, `VIEW_TYPE_BUFFER`. No sampler. A core without
/// them compiles no program that has any.
pub const KIND_TEXEL_BUFFER: u32 = 8;
/// An image with four samples, one layer for each in the order of the samples. The
/// shader reads single ones.
pub const KIND_SAMPLES: u32 = 9;
/// An input attachment like that.
pub const KIND_INPUT_SAMPLES: u32 = 10;
/// The same as `KIND_SAMPLES` for each layer.
pub const KIND_SAMPLES_ARRAY: u32 = 11;
pub const KIND_CUBE_ARRAY: u32 = 12;
pub const KIND_CUBE_ARRAY_SHADOW: u32 = 13;
pub const MAX_MIPS: usize = 15;

/// The set of the push constants in `UboBinding` and `BoundUbo`, with the
/// binding 0. The latter holds the address of the bytes instead of a buffer.
/// A core without them compiles no program that has any.
pub const PUSH_SET: u32 = u32::MAX;

/// The bindings in these records have the number of an element in their upper bits, which
/// is zero for a descriptor that is in no array.
pub const NEXT_ELEMENT: u32 = 1 << 20;

/// Storage buffers that a shader can have.
pub const MAX_STAGE_BUFFERS: u32 = 16;
/// Storage and uniform buffers of a compute shader.
pub const MAX_KERNEL_BUFFERS: usize = 32;
/// Images of a compute shader that it loads texels from or stores them to.
pub const MAX_KERNEL_IMAGES: usize = 16;
/// Buffers of a compute shader start at multiples of this in their memory.
pub const KERNEL_ALIGNMENT: u64 = 16;
/// Workgroups along each axis, the threads in one of them along each axis and
/// all together, and the bytes that they share.
pub const MAX_KERNEL_GROUPS: u32 = 65535;
pub const MAX_KERNEL_LOCAL: [u32; 3] = [128, 128, 64];
pub const MAX_KERNEL_THREADS: u32 = 128;
pub const MAX_KERNEL_SHARED: u32 = 32768;

pub const LOAD_OP_LOAD: u32 = 0;
pub const LOAD_OP_CLEAR: u32 = 1;
pub const LOAD_OP_DONT_CARE: u32 = 2;

/// Zero preserves the D24S8 ABI of callers that clear the old reserved bytes.
pub const DEPTH_D24S8: u8 = 0;
/// Requires GRAPHICS_VK_D16, one sample and no stencil operations.
pub const DEPTH_D16: u8 = 1;
/// A float for each pixel. A core without `GRAPHICS_VK_STEPS` refuses it.
pub const DEPTH_D32F: u8 = 2;

pub const VIEW_TYPE_2D: u32 = 1;
pub const VIEW_TYPE_3D: u32 = 2;
pub const VIEW_TYPE_CUBE: u32 = 3;
pub const VIEW_TYPE_2D_ARRAY: u32 = 5;
pub const VIEW_TYPE_CUBE_ARRAY: u32 = 6;
/// No number of Vulkan. One level, whose width is the number of the texels.
/// Its height and its layers are 1.
pub const VIEW_TYPE_BUFFER: u32 = 7;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SamplerBinding {
    pub img_set: u32,
    pub img_binding: u32,
    pub smp_set: u32,
    pub smp_binding: u32,
    pub has_sampler: u32,
    /// `0 = 2D, 1 = 2DArray, 2 = Cube, 3 = 3D, 4 = 2DShadow, 5 = input attachment,
    /// 6 = 2DArrayShadow, 7 = CubeShadow, 8 = texel buffer`.
    pub kind: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UboBinding {
    pub set: u32,
    pub binding: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProgramInfo {
    pub output_mask: u32,
    pub input_mask: u32,
    pub sampler_count: u32,
    pub ubo_count: u32,
    pub samplers: [SamplerBinding; MAX_SAMPLERS],
    pub ubos: [UboBinding; MAX_UBOS],
}

/// A buffer that a compute shader uses.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelBuffer {
    pub set: u32,
    pub binding: u32,
    /// Not zero for a uniform buffer.
    pub uniform: u32,
    /// Not zero if the shader can change it.
    pub changed: u32,
}

/// The buffers that the shaders of a graphics program read from memory. Draws have them
/// among their `Lists::ubos`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ProgramBuffers {
    pub count: u32,
    pub buffers: [KernelBuffer; MAX_KERNEL_BUFFERS],
}

/// An image that a compute shader loads texels from or stores them to.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelImage {
    pub set: u32,
    pub binding: u32,
    /// Not zero if its texels are those of a buffer.
    pub buffer: u32,
    /// Of a texel.
    pub bytes: u32,
    /// Not zero if the shader can change it.
    pub changed: u32,
}

/// What a compute shader uses.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelInfo {
    pub local_size: [u32; 3],
    /// The end of the push constants that it reads.
    pub push_bytes: u32,
    pub buffer_count: u32,
    pub image_count: u32,
    pub sampler_count: u32,
    pub buffers: [KernelBuffer; MAX_KERNEL_BUFFERS],
    pub images: [KernelImage; MAX_KERNEL_IMAGES],
    pub samplers: [SamplerBinding; MAX_SAMPLERS],
}

/// For `SamplerDesc::mipmap_mode`. A core without these refuses the sampler.
pub const SAMPLER_IN_TEXELS: u32 = 1 << 8;
pub const SAMPLER_ANISOTROPY: u32 = 16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SamplerDesc {
    /// Vulkan `VkFilter` (`0 = NEAREST, 1 = LINEAR`).
    pub min_filter: u32,
    pub mag_filter: u32,
    /// Vulkan `VkSamplerMipmapMode` (`0 = NEAREST, 1 = LINEAR`) in the first byte. With
    /// `SAMPLER_IN_TEXELS` the coordinates count texels. The bits from
    /// `SAMPLER_ANISOTROPY` on have the largest ratio of an anisotropic lookup, or zero.
    pub mipmap_mode: u32,
    /// Vulkan `VkSamplerAddressMode`.
    pub address_u: u32,
    /// The legacy little-endian `address_v` word held values 0..=3. Its
    /// upper bytes are zero unless GRAPHICS_VK_VOLUME has been negotiated.
    pub address_v: u8,
    pub address_w: u8,
    pub compare_enable: u8,
    pub compare_op: u8,
    /// Vulkan `VkBorderColor`.
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub mip_lod_bias: f32,
}

// `BoundTexture` is passed by array across the core/ICD boundary. Keep
// both its stride and the offsets of fields following `address_v` stable.
const _: () = assert!(
    size_of::<SamplerDesc>() == 36 && std::mem::offset_of!(SamplerDesc, border_color) == 20
);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BoundTexture {
    pub bo: Handle,
    pub base_offset: u64,
    /// Monotonic unique image binding ID (never reused).
    pub image_uid: u64,
    /// Incremented whenever image contents are modified via upload/copy.
    pub image_gen: u64,
    pub width: u32,
    pub height: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    /// Slice count for a 3D view. `layer_stride` is the byte stride in Z.
    pub layer_count: u32,
    pub format: u32,
    /// `VIEW_TYPE_2D`, `VIEW_TYPE_3D`, `VIEW_TYPE_CUBE`, `VIEW_TYPE_2D_ARRAY` or
    /// `VIEW_TYPE_BUFFER`.
    pub view_type: u32,
    /// GPU-written attachment or storage plane. Sample the live BO when eligible.
    pub is_render_target: u32,
    /// Post-sample swizzle (`0=R, 1=G, 2=B, 3=A, 4=ZERO, 5=ONE`).
    pub swizzle: [u8; 4],
    pub has_sampler: u32,
    pub layer_stride: u64,
    /// Offsets relative to `bo` (already includes `backing.offset` and `base_mip`).
    pub mip_offsets: [u64; MAX_MIPS],
    pub mip_pitches: [u32; MAX_MIPS],
    pub sampler: SamplerDesc,
}

impl Default for BoundTexture {
    fn default() -> Self {
        Self {
            bo: std::ptr::null_mut(),
            base_offset: 0,
            image_uid: 0,
            image_gen: 0,
            width: 0,
            height: 0,
            mip_count: 0,
            base_layer: 0,
            layer_count: 0,
            format: 0,
            view_type: VIEW_TYPE_2D,
            is_render_target: 0,
            swizzle: [0, 1, 2, 3],
            has_sampler: 0,
            layer_stride: 0,
            mip_offsets: [0; MAX_MIPS],
            mip_pitches: [0; MAX_MIPS],
            sampler: SamplerDesc::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BoundUbo {
    pub set: u32,
    pub binding: u32,
    /// The bytes themselves for `PUSH_SET`.
    pub bo: Handle,
    pub offset: u64,
    pub range: u64,
}

/// A part of a buffer, or nothing if `bo` is null.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BoundBuffer {
    pub bo: Handle,
    pub offset: u64,
    pub range: u64,
}

/// Bytes that a command puts into a buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Transfer {
    /// The buffer that has them, or null.
    pub from: Handle,
    pub from_offset: u64,
    pub to: Handle,
    pub to_offset: u64,
    pub bytes: u64,
    /// Without a buffer, where they are during the call, or null.
    pub data: *const u8,
    /// Without either of them, four words that repeat.
    pub pattern: [u32; 4],
}

/// [`Mix`] filters between the texels of a volume, and between its slices.
pub const MIX_SLICES: u32 = 0;
/// [`Mix`] takes the mean of four layers, which are the samples of an image. Whole numbers
/// come from the first one.
pub const MIX_SAMPLES: u32 = 1;

/// A copy into a plane whose pixels mix texels of a source that is none.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Mix {
    pub source: BoundTexture,
    /// Without its way to load: what is not in `rect` stays.
    pub target: ColorAttachment,
    /// `[x0, y0, x1, y1]` in the target, the smaller numbers first.
    pub rect: [i32; 4],
    /// A pixel finds its texel at its place times `scale` plus `start`.
    pub scale: [f32; 2],
    /// The last one is the place between the slices.
    pub start: [f32; 3],
    pub how: u32,
}

/// An image with four bytes for each texel, and how far its rows are apart without
/// compression.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Rows {
    pub bo: Handle,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
}

/// The texels that a compute shader finds in an image, in the memory of the image.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BoundImage {
    pub bo: Handle,
    /// Where the first one is.
    pub offset: u64,
    /// What of the memory belongs to the image.
    pub bytes: u64,
    /// The number of texels in a row, of rows, and of layers or slices. None of them is
    /// zero.
    pub size: [u32; 3],
    /// Bytes from one row to the next, and from one layer to the next.
    pub row: u32,
    pub layer: u32,
}

/// A run of a compute shader. The arrays are in the order of `KernelInfo`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DispatchDesc {
    pub kernel: Handle,
    /// Workgroups along each axis, if `arguments` is null.
    pub groups: [u32; 3],
    pub push_bytes: u32,
    pub push: *const u8,
    /// The buffer that has these three numbers.
    pub arguments: Handle,
    pub arguments_offset: u64,
    pub buffers: *const BoundBuffer,
    pub images: *const BoundImage,
    pub textures: *const BoundTexture,
    pub buffer_count: u32,
    pub image_count: u32,
    pub texture_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundVb {
    pub binding: u32,
    pub stride: u32,
    /// `0 = VERTEX, 1 = INSTANCE`.
    pub rate: u32,
    pub divisor: u32,
    pub bo: Handle,
    pub offset: u64,
    pub end: u64,
}

impl Default for BoundVb {
    fn default() -> Self {
        Self {
            binding: 0,
            stride: 0,
            rate: 0,
            divisor: 1,
            bo: std::ptr::null_mut(),
            offset: 0,
            end: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexAttr {
    pub location: u32,
    pub binding: u32,
    /// Vulkan `VkFormat`.
    pub format: u32,
    pub offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StencilDesc {
    /// Vulkan `VkCompareOp`.
    pub compare: u32,
    /// Vulkan `VkStencilOp`.
    pub fail: u32,
    pub depth_fail: u32,
    pub pass: u32,
    pub compare_mask: u8,
    pub write_mask: u8,
    pub reference: u8,
    pub reserved: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlendDesc {
    pub enable: u8,
    pub src_rgb: u8,
    pub dst_rgb: u8,
    pub op_rgb: u8,
    pub src_a: u8,
    pub dst_a: u8,
    pub op_a: u8,
    pub mask: u8,
}

/// `BlendDesc::enable` of a clear between draws, whose color is in
/// `DrawDesc::blend_constants` with all its bits.
pub const CLEAR_WORDS: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ColorAttachment {
    pub bo: Handle,
    pub offset: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    /// Vulkan `VkFormat`.
    pub format: u32,
    pub load_op: u32,
    /// Eight bits of each number, see `GraphicsVkClearWords`.
    pub clear_rgba: [u8; 4],
    pub image_uid: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DepthAttachment {
    pub bo: Handle,
    pub offset: u64,
    pub stride: u32,
    pub load_op: u32,
    pub stencil_load_op: u32,
    pub clear_depth: f32,
    pub clear_stencil: u8,
    pub format: u8,
    pub reserved: [u8; 2],
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(
    size_of::<DepthAttachment>() == 40
        && std::mem::offset_of!(DepthAttachment, clear_stencil) == 32
        && std::mem::offset_of!(DepthAttachment, format) == 33
);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DrawDesc {
    pub program: Handle,
    pub ubos: *const BoundUbo,
    pub ubo_count: u32,
    pub texture_count: u32,
    pub textures: *const BoundTexture,
    pub vb_count: u32,
    pub attr_count: u32,
    pub vbs: [BoundVb; MAX_VERTEX_BINDINGS],
    pub attrs: [VertexAttr; MAX_VERTEX_ATTRS],
    /// Null for non-indexed `vkCmdDraw`.
    pub ib_bo: Handle,
    pub ib_offset: u64,
    pub ib_end: u64,
    pub index_width: u32,
    /// `3 = TRIANGLE_LIST, 4 = TRIANGLE_STRIP`.
    pub topology: u32,
    pub primitive_restart: u32,
    pub count: u32,
    pub instances: u32,
    pub first: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
    pub viewport: [f32; 4],
    pub depth_range: [f32; 2],
    pub scissor: [i32; 4],
    /// Bit 0 = front, bit 1 = back.
    pub cull_mode: u32,
    /// `0 = COUNTER_CLOCKWISE, 1 = CLOCKWISE`.
    pub front_face: u32,
    pub depth_test: u32,
    pub depth_write: u32,
    pub depth_compare: u32,
    pub depth_bias_enable: u32,
    /// The constant and the slope factor.
    pub depth_bias: [f32; 2],
    pub stencil_test: u32,
    pub stencil: StencilDesc,
    pub stencil_back: StencilDesc,
    pub blend_count: u32,
    pub blends: [BlendDesc; MAX_COLOR_ATTACHMENTS],
    pub blend_constants: [f32; 4],
}

impl Default for DrawDesc {
    /// A draw of nothing.
    fn default() -> Self {
        // SAFETY: zero is a value of every field, for pointers it is null.
        unsafe { std::mem::zeroed() }
    }
}

/// Ordered depth-only rectangles in framebuffer coordinates. A clear at
/// `draw_count` runs after the final draw. Equal positions keep array order.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthClear {
    pub before_draw: u32,
    pub rect: [u32; 4],
    pub depth: f32,
}

pub const MAX_DEPTH_CLEARS: usize = 65_536;

/// Per-draw coverage for `GraphicsVkMsaa::submit_vk_pass_msaa4`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coverage4 {
    /// Low four bits, one per sample.
    pub mask: u8,
    /// 0 or 1.
    pub alpha_to_coverage: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PassDesc {
    /// Monotonic queue-submit sequence for validating persistently-mapped mesh caches once per submit.
    pub submit_id: u64,
    pub width: u32,
    pub height: u32,
    /// Zero only for a negotiated GRAPHICS_VK_DEPTH_ONLY pass.
    pub color_count: u32,
    pub draw_count: u32,
    /// May be null when `color_count` is zero.
    pub colors: *const ColorAttachment,
    /// Null when the pass has no depth/stencil attachment.
    pub depth: *const DepthAttachment,
    pub draws: *const DrawDesc,
}

/// A draw of [`Steps`]. Draws that have something in common name the same
/// entries of its tables.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Step {
    /// The number of its state: a description without numbers and lists.
    pub state: u32,
    /// The number of what commands can change between draws with such a state.
    pub dynamic: u32,
    /// The number of its buffers and textures.
    pub lists: u32,
    /// Where its push constants start, in bytes.
    pub push: u32,
    pub count: u32,
    pub instances: u32,
    /// The first vertex or index.
    pub first: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

/// What shaders read beside vertices and push constants.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Lists {
    pub ubos: *const BoundUbo,
    pub textures: *const BoundTexture,
    pub ubo_count: u32,
    pub texture_count: u32,
}

/// All vertex buffers and attributes of a state. Its description has the first ones of them
/// as well, as far as there is room.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VertexLists {
    pub vbs: *const BoundVb,
    pub attrs: *const VertexAttr,
    pub vb_count: u32,
    pub attr_count: u32,
}

/// What [`Dynamic`] and the shaders can ask for. Both start at one pixel.
pub const MAX_POINT_SIZE: f32 = 4094.;
pub const MAX_LINE_WIDTH: f32 = 4095.;

/// The numbers of a side of the triangles for the stencil test.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StencilNumbers {
    pub compare_mask: u8,
    pub write_mask: u8,
    pub reference: u8,
    pub reserved: u8,
}

impl From<StencilDesc> for StencilNumbers {
    fn from(of: StencilDesc) -> Self {
        Self {
            compare_mask: of.compare_mask,
            write_mask: of.write_mask,
            reference: of.reference,
            reserved: 0,
        }
    }
}

/// What commands can change between draws with the same state. The numbers of a pipeline
/// that no command can change are here as well. Those in the description of the state mean
/// nothing, unless it is for a clear.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dynamic {
    pub viewport: [f32; 4],
    pub depth_range: [f32; 2],
    pub scissor: [i32; 4],
    /// The constant factor, the slope factor and the limit: the largest offset of depths, or
    /// the smallest one if it is negative. Zero if there is no limit.
    pub depth_bias: [f32; 3],
    /// How wide lines are, in pixels.
    pub line_width: f32,
    pub blend_constants: [f32; 4],
    /// For the front and for the back.
    pub stencil: [StencilNumbers; 2],
}

impl Default for Dynamic {
    /// A place without any pixel.
    fn default() -> Self {
        Self {
            viewport: [0.; 4],
            depth_range: [0., 1.],
            scissor: [0; 4],
            depth_bias: [0.; 3],
            line_width: 1.,
            blend_constants: [0.; 4],
            stencil: [StencilNumbers::default(); 2],
        }
    }
}

impl From<&DrawDesc> for Dynamic {
    /// The numbers of a whole description.
    fn from(of: &DrawDesc) -> Self {
        let [constant, slope] = of.depth_bias;
        Self {
            viewport: of.viewport,
            depth_range: of.depth_range,
            scissor: of.scissor,
            depth_bias: [constant, slope, 0.],
            line_width: 1.,
            blend_constants: of.blend_constants,
            stencil: [of.stencil.into(), of.stencil_back.into()],
        }
    }
}

/// A pass whose draws lie apart from what they have in common.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Steps {
    /// `draws` has the states here, those of clears as well.
    pub pass: *const PassDesc,
    /// The draws and clears in their order.
    pub steps: *const Step,
    pub lists: *const Lists,
    /// The push constants of all draws, for each of them whole vectors.
    pub push: *const u8,
    pub step_count: u32,
    pub list_count: u32,
    pub push_bytes: u32,
    pub clear_count: u32,
    /// One for each state. Null in a pass without samples.
    pub coverage: *const Coverage4,
    /// One for each state, which can be null, or null for all of them.
    pub counters: *const Handle,
    /// `before_draw` is the number of a step.
    pub clears: *const DepthClear,
    /// All bits of the colors that the attachments start with, or null.
    pub colors: *const [u32; 4],
    /// Where the GPU may put the average of the samples at once, or null.
    pub resolve: *const ColorAttachment,
    /// One for each state, or null if the descriptions have room for all.
    pub vertices: *const VertexLists,
    pub dynamics: *const Dynamic,
    pub dynamic_count: u32,
}

impl Default for Steps {
    /// Nothing at all, not even a pass.
    fn default() -> Self {
        // SAFETY: zero is a value of every field, for pointers it is null.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlitRect {
    /// `[x0, y0, x1, y1]`.
    pub src_rect: [i32; 4],
    pub dst_rect: [i32; 4],
}

/// See [`BlitDesc::filter`].
pub const BLIT_KEEPS: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BlitDesc {
    pub src_bo: Handle,
    pub src_offset: u64,
    pub src_width: u32,
    pub src_height: u32,
    pub src_stride: u32,
    pub src_format: u32,
    pub dst_bo: Handle,
    pub dst_offset: u64,
    pub dst_width: u32,
    pub dst_height: u32,
    pub dst_stride: u32,
    pub dst_format: u32,
    /// `[x0, y0, x1, y1]`.
    pub src_rect: [i32; 4],
    pub dst_rect: [i32; 4],
    /// `0 = NEAREST, 1 = LINEAR`. From bit [`BLIT_KEEPS`] on, four bits name the
    /// bytes of the texels in the target that stay as they are.
    pub filter: u32,
    /// Additional batched rectangles sharing the same src/dst image, mip, and filter.
    pub extra_count: u32,
    pub extra_rects: *const BlitRect,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ImageBufferCopy {
    /// Non-zero for buffer -> image upload, zero for image -> buffer download.
    pub upload: u32,
    pub bpp: u32,
    pub buffer_bo: Handle,
    pub buffer_offset: u64,
    pub buffer_row_pitch: u32,
    pub image_row_pitch: u32,
    pub image_bo: Handle,
    /// Byte offset of `(0, 0)` of the target mip/layer inside `image_bo`.
    pub image_offset: u64,
    pub image_width: u32,
    pub image_height: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub reserved: u32,
}
