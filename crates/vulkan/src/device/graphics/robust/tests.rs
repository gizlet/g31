//! The PFN fixture uses the real shader compiler. Only BO creation, transfer,
//! draw and fence calls are intercepted. No GPU operation is emulated.
use super::*;
use g31_abi::{Api, GraphicsDraw};
use std::sync::OnceLock;
use vk::{ImageLayout as Layout, SampleCountFlags as Samples};

mod gather;

#[test]
fn full_prefix_and_one_boundary_triangle_match_whole_attribute_reads() {
    for stride in [0u32, 4, 8, 12, 2048] {
        for first in [0u32, 1, 7, u32::MAX] {
            let start = 76 + u64::from(first) * u64::from(stride);
            for len in 0..=132 {
                for count in [3u32, 6, 9, 12] {
                    let end = 64 + len;
                    let expected = (0..count)
                        .filter(|&i| start + u64::from(i) * u64::from(stride) + 8 <= end)
                        .count() as u32;
                    let (prefix, tail) = split(start, end, stride, count, true).unwrap();
                    assert_eq!(prefix % 3, 0);
                    assert_eq!(prefix + u32::from(tail.unwrap_or(0)), expected);
                    assert_eq!(tail.is_some(), expected == 0 || !expected.is_multiple_of(3));
                    assert_eq!(
                        split(start, end, stride, count, false).is_ok(),
                        expected == count
                    );
                }
            }
        }
    }
    assert_eq!(split(2, 100, 4, 3, true), Err(INVALID));
    assert_eq!(split(4, 12, 0, u32::MAX, true), Ok((u32::MAX, None)));
    assert_eq!(split(4, 11, 0, u32::MAX, true), Ok((0, Some(0))));
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Call {
    Indirect {
        counter: Option<(usize, u64)>,
        argument: usize,
        at: u64,
        draw: u32,
        enabled: u32,
        robust: u32,
        indices: usize,
        width: u32,
        index_at: u64,
        index_bytes: u64,
        vertex: usize,
        vertex_at: u64,
        vertex_bytes: u64,
        stride: u32,
        lane: u32,
        count: u32,
        instance: u32,
        clear: bool,
    },
    Gather {
        indices: usize,
        vertices: usize,
        scratch: usize,
        request: g31_abi::VertexGather,
    },
    Fill(usize, u64, u64, u32),
    Copy(usize, u64, usize, u64, u64),
    Draw {
        source: usize,
        start: u64,
        stride: u32,
        count: u32,
        clear: Option<u32>,
        mask: u32,
        alpha: u32,
    },
}
#[derive(Default)]
struct Trace {
    calls: Vec<Call>,
    allocations: usize,
    active: usize,
    pending: bool,
    raced: bool,
    fail_alloc: bool,
    fail_step: usize,
    stall: bool,
}
type Log = Arc<Mutex<Trace>>;

fn token(log: Log) -> Token {
    Box::into_raw(Box::new(log)).cast()
}
unsafe extern "C" fn close(t: Token) {
    unsafe { drop(Box::from_raw(t.cast::<Log>())) }
}
unsafe extern "C" fn create(device: Token, size: u32) -> Token {
    let log = unsafe { &*device.cast::<Log>() };
    let mut t = log.lock().unwrap();
    if (size == 24 || u64::from(size) == g31_abi::GATHER_BYTES) && t.fail_alloc {
        return ptr::null_mut();
    }
    t.allocations += 1;
    token(log.clone())
}
unsafe extern "C" fn destroy(bo: Token) {
    let log = unsafe { Box::from_raw(bo.cast::<Log>()) };
    log.lock().unwrap().allocations -= 1;
}
unsafe fn post(device: Token, call: Call) -> Token {
    let log = unsafe { &*device.cast::<Log>() };
    let mut t = log.lock().unwrap();
    t.calls.push(call);
    if t.calls.len() == t.fail_step {
        return ptr::null_mut();
    }
    t.raced |= t.pending;
    t.pending = true;
    t.active += 1;
    token(log.clone())
}
unsafe extern "C" fn transfer(
    device: Token,
    src: Token,
    base: u64,
    dst: Token,
    offset: u64,
    len: u64,
    word: u32,
    data: *const u8,
) -> Token {
    if !data.is_null() {
        return ptr::null_mut();
    }
    let call = if src.is_null() {
        Call::Fill(dst.addr(), offset, len, word)
    } else {
        Call::Copy(src.addr(), base, dst.addr(), offset, len)
    };
    unsafe { post(device, call) }
}
unsafe extern "C" fn draw4(
    device: Token,
    _: Token,
    draw: *const GraphicsDraw,
    mask: u32,
    alpha: u32,
) -> Token {
    let d = unsafe { &*draw };
    let call = Call::Draw {
        source: d.vertices.addr(),
        start: d.vertex_offset,
        stride: d.vertex_stride,
        count: d.vertex_count,
        clear: (!d.clear.is_null())
            .then(|| u32::from_le(unsafe { d.clear.cast::<u32>().read_unaligned() })),
        mask,
        alpha,
    };
    unsafe { post(device, call) }
}
unsafe extern "C" fn draw1(device: Token, program: Token, draw: *const GraphicsDraw) -> Token {
    unsafe { draw4(device, program, draw, 1, 0) }
}
unsafe extern "C" fn poll(fence: Token) -> i32 {
    let mut t = unsafe { &*fence.cast::<Log>() }.lock().unwrap();
    if t.stall {
        return 0;
    }
    t.pending = false;
    1
}
unsafe extern "C" fn drop_fence(fence: Token) {
    let log = unsafe { Box::from_raw(fence.cast::<Log>()) };
    log.lock().unwrap().active -= 1;
}
fn original() -> &'static Api {
    unsafe {
        g31_abi::resolve(
            g31_core::g31_get_api_v1,
            g31_abi::GRAPHICS_TABLE_FEATURES | g31_abi::BUFFER_TRANSFER,
        )
    }
    .unwrap()
}
extern "C" fn graphics_table() -> *const Graphics {
    static TABLE: OnceLock<Graphics> = OnceLock::new();
    TABLE.get_or_init(|| Graphics {
        submit: draw1,
        submit4: draw4,
        ..unsafe { ptr::read((original().graphics)()) }
    })
}

fn host(log: Log, enabled: bool, indexed: bool, indirect: Option<[bool; 3]>) -> ash::Device {
    static TABLE: OnceLock<Api> = OnceLock::new();
    static INDEXED: OnceLock<Api> = OnceLock::new();
    static INDIRECT: OnceLock<Api> = OnceLock::new();
    let table = if indirect.is_some() {
        &INDIRECT
    } else if indexed {
        &INDEXED
    } else {
        &TABLE
    };
    let api = table.get_or_init(|| Api {
        create,
        destroy,
        close,
        transfer_buffer: transfer,
        graphics: if indirect.is_some() {
            gather::indirect::table
        } else if indexed {
            gather::table
        } else {
            graphics_table
        },
        header: if indirect.is_some() {
            g31_abi::Header::new(
                original().header.features
                    & !(g31_abi::GRAPHICS_CLEAR | g31_abi::GRAPHICS_SCISSOR | g31_abi::GRAPHICS_VK),
            )
        } else if indexed {
            g31_abi::Header::new(
                original().header.features
                    & !(g31_abi::GRAPHICS_INDIRECT
                        | g31_abi::GRAPHICS_COUNT
                        | g31_abi::GRAPHICS_CLEAR
                        | g31_abi::GRAPHICS_SCISSOR
                        | g31_abi::GRAPHICS_VK),
            )
        } else {
            g31_abi::Header::new(
                original().header.features
                    & !(g31_abi::GRAPHICS_PARAMETERS
                        | g31_abi::GRAPHICS_INDEXED
                        | g31_abi::GRAPHICS_INDIRECT
                        | g31_abi::GRAPHICS_COUNT
                        | g31_abi::GRAPHICS_CLEAR
                        | g31_abi::GRAPHICS_SCISSOR
                        | g31_abi::GRAPHICS_VK),
            )
        },
        fence_status: poll,
        fence_destroy: drop_fence,
        ..unsafe { ptr::read(original()) }
    });
    let render = Arc::new(Render {
        api,
        device: token(log),
    });
    let queue = queue::Queue::from_render(render, 8).unwrap();
    // SAFETY: fake tokens reach only the fixture callbacks above.
    unsafe {
        let mut logical = Logical::new(queue, &*(api.compute)(), false, false);
        logical.robust = enabled;
        logical.dynamic_rendering = true;
        if let Some([multi, first, count]) = indirect {
            logical.draw_indirect_count = count;
            logical.multi_draw_indirect = multi;
            logical.draw_indirect_first_instance = first;
        }
        let d = vk::Device::new_handle(
            logical,
            Allocator::default(),
            vk::SystemAllocationScope::DEVICE,
        )
        .unwrap();
        ash::Device::load_with(
            |name| proc_addr(d, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            d,
        )
    }
}

const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const AREA: vk::Rect2D = vk::Rect2D {
    offset: vk::Offset2D { x: 0, y: 0 },
    extent: vk::Extent2D {
        width: 16,
        height: 8,
    },
};
const CLEAR: u32 = 0xff00ff00;

fn pipeline(
    d: &ash::Device,
    layout: vk::PipelineLayout,
    stride: u32,
    samples: Samples,
) -> vk::Pipeline {
    pipeline_states(d, layout, stride, samples, &[]).unwrap()
}
fn pipeline_states(
    d: &ash::Device,
    layout: vk::PipelineLayout,
    stride: u32,
    samples: Samples,
    extra: &[vk::DynamicState],
) -> Result<vk::Pipeline> {
    let mut states = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    states.extend_from_slice(extra);
    pipeline_with_dynamic(d, layout, stride, samples, &states)
}
fn pipeline_with_dynamic(
    d: &ash::Device,
    layout: vk::PipelineLayout,
    stride: u32,
    samples: Samples,
    states: &[vk::DynamicState],
) -> Result<vk::Pipeline> {
    // SAFETY: all stage, dynamic and attachment records remain alive until return.
    unsafe {
        let modules = [
            include_bytes!("../../../../../compiler/tests/shaders/vulkan.vert.spv").as_slice(),
            include_bytes!("../../../../../compiler/tests/shaders/vulkan.frag.spv").as_slice(),
        ]
        .map(|b| pipeline::creation::tests::shader(d, b));
        let stages = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT]
            .into_iter()
            .zip(modules)
            .map(|(stage, module)| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(stage)
                    .module(module)
                    .name(c"main")
            })
            .collect::<Vec<_>>();
        let bindings = [vk::VertexInputBindingDescription::default().stride(stride)];
        let attrs = [vk::VertexInputAttributeDescription::default()
            .offset(4)
            .format(vk::Format::R32G32_SFLOAT)];
        let vertex = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attrs);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(states);
        let viewport = [vk::Viewport::default().width(16.).height(8.).max_depth(1.)];
        let scissors = [AREA];
        let mut view = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        if !states.contains(&vk::DynamicState::VIEWPORT) {
            view = view.viewports(&viewport);
        }
        if !states.contains(&vk::DynamicState::SCISSOR) {
            view = view.scissors(&scissors);
        }
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(samples)
            .sample_mask(&[5])
            .alpha_to_coverage_enable(samples == Samples::TYPE_4);
        let write = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&write);
        let mut color =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&[FORMAT]);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .layout(layout)
            .stages(&stages)
            .vertex_input_state(&vertex)
            .input_assembly_state(&assembly)
            .viewport_state(&view)
            .rasterization_state(&raster)
            .multisample_state(&ms)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .push_next(&mut color);
        let pipeline = d.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
        for h in modules {
            d.destroy_shader_module(h, None);
        }
        pipeline
            .map(|handles| handles[0])
            .map_err(|(handles, err)| {
                assert_eq!(handles, [vk::Pipeline::null()]);
                err
            })
    }
}

struct Client {
    d: ash::Device,
    log: Log,
    q: vk::Queue,
    cmd: vk::CommandBuffer,
    pool: vk::CommandPool,
    src: vk::Buffer,
    memory: vk::DeviceMemory,
    dst: vk::Image,
    backing: vk::DeviceMemory,
    view: vk::ImageView,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
}
fn range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(1)
        .layer_count(1)
}
impl Client {
    fn new(enabled: bool, len: u64, stride: u32, samples: Samples, alias: Option<u64>) -> Self {
        Self::configured(enabled, len, stride, samples, alias, false)
    }
    fn configured(
        enabled: bool,
        len: u64,
        stride: u32,
        samples: Samples,
        alias: Option<u64>,
        indexed: bool,
    ) -> Self {
        Self::with_indirect(enabled, len, stride, samples, alias, indexed, None)
    }
    fn with_indirect(
        enabled: bool,
        len: u64,
        stride: u32,
        samples: Samples,
        alias: Option<u64>,
        indexed: bool,
        indirect: Option<[bool; 3]>,
    ) -> Self {
        let log = Log::default();
        let d = host(log.clone(), enabled, indexed, indirect);
        unsafe {
            let q = d.get_device_queue(0, 0);
            let pool = d
                .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
                .unwrap();
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let src = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(len)
                        .usage(vk::BufferUsageFlags::VERTEX_BUFFER),
                    None,
                )
                .unwrap();
            let allocate = |n| {
                d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(n), None)
                    .unwrap()
            };
            let memory = allocate(4096 + alias.unwrap_or(0));
            d.bind_buffer_memory(src, memory, 128).unwrap();
            let tiling = if samples == Samples::TYPE_4 {
                vk::ImageTiling::OPTIMAL
            } else {
                vk::ImageTiling::LINEAR
            };
            let dst = d
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(FORMAT)
                        .extent(vk::Extent3D {
                            width: 16,
                            height: 8,
                            depth: 1,
                        })
                        .samples(samples)
                        .tiling(tiling)
                        .mip_levels(1)
                        .array_layers(1)
                        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT),
                    None,
                )
                .unwrap();
            let backing = if alias.is_some() {
                memory
            } else {
                allocate(4096)
            };
            d.bind_image_memory(dst, backing, alias.unwrap_or(0))
                .unwrap();
            let view = d
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(dst)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(FORMAT)
                        .subresource_range(range()),
                    None,
                )
                .unwrap();
            let layout = d
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
                .unwrap();
            let pipe = pipeline(&d, layout, stride, samples);
            Self {
                d,
                log,
                q,
                cmd,
                pool,
                src,
                memory,
                dst,
                backing,
                view,
                layout,
                pipe,
            }
        }
    }
    fn record(&self, count: u32, first: u32, repeats: usize) -> Result {
        self.commands(|cmd| unsafe {
            for _ in 0..repeats {
                self.d.cmd_draw(cmd, count, 1, first, 0);
            }
        })
    }
    fn commands(&self, encode: impl FnOnce(vk::CommandBuffer)) -> Result {
        let (d, c) = (&self.d, self.cmd);
        unsafe {
            d.begin_command_buffer(
                c,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE),
            )?;
            let barrier = vk::ImageMemoryBarrier::default()
                .image(self.dst)
                .old_layout(Layout::UNDEFINED)
                .new_layout(Layout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .subresource_range(range());
            d.cmd_pipeline_barrier(
                c,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            let attachments = [vk::RenderingAttachmentInfo::default()
                .image_view(self.view)
                .image_layout(Layout::GENERAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0., 1., 0., 1.],
                    },
                })];
            d.cmd_begin_rendering(
                c,
                &vk::RenderingInfo::default()
                    .render_area(AREA)
                    .layer_count(1)
                    .color_attachments(&attachments),
            );
            d.cmd_bind_pipeline(c, vk::PipelineBindPoint::GRAPHICS, self.pipe);
            d.cmd_bind_vertex_buffers(c, 0, &[self.src], &[4]);
            d.cmd_set_viewport(
                c,
                0,
                &[vk::Viewport::default().width(16.).height(8.).max_depth(1.)],
            );
            d.cmd_set_scissor(c, 0, &[AREA]);
            encode(c);
            d.cmd_end_rendering(c);
            d.end_command_buffer(c)
        }
    }
    fn submit(&self) -> Result {
        unsafe {
            self.d.queue_submit(
                self.q,
                &[vk::SubmitInfo::default().command_buffers(&[self.cmd])],
                vk::Fence::null(),
            )
        }
    }
    fn run(&self) -> Result {
        self.submit()?;
        unsafe { self.d.queue_wait_idle(self.q) }
    }
    fn source(&self) -> usize {
        unsafe { self.memory.get().unwrap().bo.addr() }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.log.lock().unwrap().stall = false;
        unsafe {
            let _ = self.d.device_wait_idle();
            self.d.destroy_command_pool(self.pool, None);
            self.d.destroy_pipeline(self.pipe, None);
            self.d.destroy_pipeline_layout(self.layout, None);
            self.d.destroy_image_view(self.view, None);
            self.d.destroy_image(self.dst, None);
            if self.backing != self.memory {
                self.d.free_memory(self.backing, None);
            }
            self.d.destroy_buffer(self.src, None);
            self.d.free_memory(self.memory, None);
            self.d.destroy_device(None);
        }
    }
}

#[test]
fn overlapping_attributes_use_independent_copies_and_a_private_triangle() {
    let c = Client::new(true, 24, 4, Samples::TYPE_1, None);
    c.record(3, 1, 1).unwrap();
    c.run().unwrap();
    let t = c.log.lock().unwrap();
    let Call::Fill(scratch, 0, 24, 0) = t.calls[0] else {
        panic!("{:?}", t.calls)
    };
    assert_ne!(scratch, c.source());
    assert_eq!(
        t.calls,
        [
            Call::Fill(scratch, 0, 24, 0),
            Call::Copy(c.source(), 140, scratch, 0, 8),
            Call::Copy(c.source(), 144, scratch, 8, 8),
            Call::Draw {
                source: scratch,
                start: 0,
                stride: 8,
                count: 3,
                clear: Some(CLEAR),
                mask: 1,
                alpha: 0
            }
        ]
    );
    assert!(!t.raced);
}

#[test]
fn one_msaa_prefix_takes_the_clear_and_a_tail_keeps_coverage() {
    for (len, n) in [(72, 1usize), (76, 2)] {
        let c = Client::new(true, len, 12, Samples::TYPE_4, None);
        c.record(12, 1, 1).unwrap();
        c.run().unwrap();
        let calls = c.log.lock().unwrap().calls.clone();
        let Call::Fill(scratch, 0, 24, 0) = calls[1] else {
            panic!("{calls:?}")
        };
        let mut expected = vec![
            Call::Draw {
                source: c.source(),
                start: 148,
                stride: 12,
                count: 3,
                clear: Some(CLEAR),
                mask: 5,
                alpha: 1,
            },
            Call::Fill(scratch, 0, 24, 0),
            Call::Copy(c.source(), 184, scratch, 0, 8),
        ];
        if n == 2 {
            expected.push(Call::Copy(c.source(), 196, scratch, 8, 8));
        }
        expected.push(Call::Draw {
            source: scratch,
            start: 0,
            stride: 8,
            count: 3,
            clear: None,
            mask: 5,
            alpha: 1,
        });
        assert_eq!(calls, expected);
    }
}

#[test]
fn empty_draw_and_truncated_or_repeated_attributes_are_distinct() {
    for count in [0, 1, 2] {
        let c = Client::new(true, 12, 0, Samples::TYPE_1, None);
        c.record(count, 0, 1).unwrap();
        c.run().unwrap();
        assert_eq!(
            c.log.lock().unwrap().calls.clone(),
            [Call::Draw {
                source: 0,
                start: 0,
                stride: 0,
                count: 0,
                clear: Some(CLEAR),
                mask: 1,
                alpha: 0
            }]
        );
    }
    for (stride, first) in [(0, 0), (12, u32::MAX)] {
        let c = Client::new(true, 12, stride, Samples::TYPE_1, None);
        c.record(u32::MAX, first, 1).unwrap();
        c.run().unwrap();
        let calls = c.log.lock().unwrap().calls.clone();
        let Call::Fill(scratch, 0, 24, 0) = calls[0] else {
            panic!("{calls:?}")
        };
        assert_eq!(
            calls,
            [
                Call::Fill(scratch, 0, 24, 0),
                Call::Draw {
                    source: scratch,
                    start: 0,
                    stride: 8,
                    count: 3,
                    clear: Some(CLEAR),
                    mask: 1,
                    alpha: 0
                }
            ]
        );
    }
    for (stride, len, first, count) in [(0, 16, u32::MAX, 6), (12, 40, 0, 3)] {
        let c = Client::new(true, len, stride, Samples::TYPE_1, None);
        c.record(count, first, 1).unwrap();
        c.run().unwrap();
        assert_eq!(
            c.log.lock().unwrap().calls.clone(),
            [Call::Draw {
                source: c.source(),
                start: 136,
                stride,
                count,
                clear: Some(CLEAR),
                mask: 1,
                alpha: 0
            }]
        );
    }
    let strict = Client::new(false, 39, 12, Samples::TYPE_1, None);
    assert_eq!(strict.record(3, 0, 1), Err(INVALID));
    assert!(strict.log.lock().unwrap().calls.is_empty());
}

#[test]
fn alias_checks_cover_only_live_attributes_and_the_source_must_survive_replay() {
    let conflict = Client::new(true, 24, 4, Samples::TYPE_1, Some(128));
    assert_eq!(conflict.record(3, 1, 1), Err(INVALID));
    let mut c = Client::new(true, 24, 4, Samples::TYPE_1, Some(192));
    c.record(3, 1, 1).unwrap();
    c.run().unwrap();
    unsafe {
        c.d.destroy_buffer(std::mem::take(&mut c.src), None);
    }
    assert!(c.submit().is_err());
    assert_eq!(c.log.lock().unwrap().calls.len(), 4);
}

#[test]
fn scratch_is_private_to_admission_and_reused_only_after_a_draw_fence() {
    let c = Client::new(true, 24, 4, Samples::TYPE_1, None);
    let log = c.log.clone();
    c.record(3, 1, 2).unwrap();
    log.lock().unwrap().stall = true;
    c.submit().unwrap();
    c.submit().unwrap();
    let allocations = log.lock().unwrap().allocations;
    log.lock().unwrap().stall = false;
    assert_eq!(allocations, 4); // output, source and one scratch per admission
    unsafe {
        c.d.queue_wait_idle(c.q).unwrap();
    }
    let calls = log.lock().unwrap().calls.clone();
    assert_eq!(calls.len(), 16);
    let buffers: Vec<_> = calls
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| {
            let Call::Fill(bo, 0, 24, 0) = chunk[0] else {
                panic!()
            };
            assert!(matches!(chunk[3],Call::Draw{source,..} if source==bo));
            bo
        })
        .collect();
    assert_eq!(buffers[0], buffers[1]);
    assert_eq!(buffers[2], buffers[3]);
    assert_ne!(buffers[0], buffers[2]);
    drop(c);
    let t = log.lock().unwrap();
    assert!(!t.raced);
    assert_eq!((t.active, t.allocations), (0, 0));
}

#[test]
fn admission_failure_rolls_back_and_partial_submission_failure_stops_all_following_work() {
    let c = Client::new(true, 24, 4, Samples::TYPE_1, None);
    c.record(3, 1, 1).unwrap();
    c.log.lock().unwrap().fail_alloc = true;
    assert_eq!(c.submit(), Err(OOM));
    assert!(c.log.lock().unwrap().calls.is_empty());
    c.log.lock().unwrap().fail_alloc = false;
    c.run().unwrap();

    for step in 1..=4 {
        let c = Client::new(true, 24, 4, Samples::TYPE_1, None);
        let log = c.log.clone();
        c.record(3, 1, 2).unwrap();
        log.lock().unwrap().fail_step = step;
        assert_eq!(c.run(), Err(LOST));
        drop(c);
        let t = log.lock().unwrap();
        assert_eq!(t.calls.len(), step);
        assert_eq!((t.active, t.allocations), (0, 0));
    }
}

#[test]
fn shared_allocation_disjoint_prefix_and_boundary_keep_only_the_original_clear() {
    // Source starts at 128 + binding 4 + attribute 4 + firstVertex 12.
    // Valid intervals end at 180 for the prefix and 204 for the tail.
    // Both precede the attachment in a separate page of the same BO.
    let c = Client::new(true, 76, 12, Samples::TYPE_1, Some(4096));
    assert_eq!(c.memory, c.backing);
    c.record(6, 1, 1).unwrap();
    c.run().unwrap();
    let calls = c.log.lock().unwrap().calls.clone();
    let Call::Fill(scratch, 0, 24, 0) = calls[1] else {
        panic!("{calls:?}")
    };
    assert_ne!(scratch, c.source());
    assert_eq!(
        calls,
        [
            Call::Draw {
                source: c.source(),
                start: 148,
                stride: 12,
                count: 3,
                clear: Some(CLEAR),
                mask: 1,
                alpha: 0
            },
            Call::Fill(scratch, 0, 24, 0),
            Call::Copy(c.source(), 184, scratch, 0, 8),
            Call::Copy(c.source(), 196, scratch, 8, 8),
            Call::Draw {
                source: scratch,
                start: 0,
                stride: 8,
                count: 3,
                clear: None,
                mask: 1,
                alpha: 0
            },
        ]
    );
    for start in [128, 192] {
        let conflict = Client::new(true, 76, 12, Samples::TYPE_1, Some(start));
        assert_eq!(conflict.record(6, 1, 1), Err(INVALID));
        assert!(conflict.log.lock().unwrap().calls.is_empty());
    }
}

#[test]
fn static_viewport_and_scissor_require_rebinding_after_their_setter() {
    let c = Client::new(false, 128, 12, Samples::TYPE_1, None);
    let pipe = pipeline_with_dynamic(&c.d, c.layout, 12, Samples::TYPE_1, &[]).unwrap();
    for scissor in [true, false] {
        for rebind in [false, true] {
            // SAFETY: the previous recording was rejected or retired before reset.
            unsafe {
                c.d.reset_command_pool(c.pool, vk::CommandPoolResetFlags::empty())
                    .unwrap();
            }
            let result = c.commands(|cmd| unsafe {
                c.d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                // Even a setter using the identical rectangle invalidates
                // the corresponding static state until the next bind.
                if scissor {
                    c.d.cmd_set_scissor(cmd, 0, &[AREA]);
                } else {
                    let viewport = vk::Viewport::default().width(16.).height(8.).max_depth(1.);
                    c.d.cmd_set_viewport(cmd, 0, &[viewport]);
                }
                if rebind {
                    c.d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                }
                c.d.cmd_draw(cmd, 3, 1, 0, 0);
            });
            if rebind {
                result.unwrap();
                c.run().unwrap();
            } else {
                assert_eq!(result, Err(INVALID));
            }
        }
    }
    // SAFETY: the final draw has completed.
    unsafe { c.d.destroy_pipeline(pipe, None) };
}

#[test]
fn an_old_table_requires_full_scissors_but_empty_draws_retain_the_load_clear() {
    let c = Client::new(true, 40, 12, Samples::TYPE_1, None);
    let record = |x, width| {
        // SAFETY: each earlier run is idle or was rejected before submission.
        unsafe {
            c.d.reset_command_pool(c.pool, vk::CommandPoolResetFlags::empty())?;
        }
        c.commands(|cmd| unsafe {
            // SAFETY: the real command path reads the scissor during recording.
            let clip = vk::Rect2D::default()
                .offset(vk::Offset2D { x, y: 0 })
                .extent(vk::Extent2D { width, height: 8 });
            c.d.cmd_set_scissor(cmd, 0, &[clip]);
            c.d.cmd_draw(cmd, 3, 1, 0, 0);
        })
    };
    assert_eq!(record(-1, 4), Err(INVALID));
    assert_eq!(record(3, 4), Err(UNSUPPORTED));
    assert!(c.log.lock().unwrap().calls.is_empty());
    for x in [0, 16] {
        record(x, if x == 0 { 0 } else { 4 }).unwrap();
        c.run().unwrap();
        assert_eq!(
            std::mem::take(&mut c.log.lock().unwrap().calls),
            [Call::Draw {
                source: 0,
                start: 0,
                stride: 0,
                count: 0,
                clear: Some(CLEAR),
                mask: 1,
                alpha: 0
            }]
        );
    }
    record(0, 24).unwrap();
    c.run().unwrap();
    assert!(matches!(
        &*c.log.lock().unwrap().calls,
        [Call::Draw {
            count: 3,
            clear: Some(CLEAR),
            ..
        }]
    ));
}
