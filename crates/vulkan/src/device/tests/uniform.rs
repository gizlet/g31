//! Public Vulkan inline-block and UBO workloads. The recorder checks the
//! resolved dispatch parameters. Only the software ICD executes the shader.
use ash::vk::{self, BufferUsageFlags as B, DescriptorType as T, ShaderStageFlags as Stage};
mod data;
use data::{Storage, update};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Mode {
    Inline,
    InlineLate,
    Ubo,
    UboDynamic,
    UboLate,
    InlineTemplate,
    UboTemplate,
}
pub(super) const MODES: [Mode; 7] = [
    Mode::Inline,
    Mode::InlineLate,
    Mode::Ubo,
    Mode::UboDynamic,
    Mode::UboLate,
    Mode::InlineTemplate,
    Mode::UboTemplate,
];
pub(super) const VALUES: [[u32; 2]; 2] = [[3, 17], [0xffff_fffb, 91]];
pub(super) const GROUPS: u32 = 3;
const OUTPUT: u64 = GROUPS as u64 * 7 * 4;
const BLOCK: u32 = 256;
const GUARD: u32 = 0x9a10_bf42;

impl Mode {
    pub(super) fn inline(self) -> bool {
        matches!(self, Self::Inline | Self::InlineLate | Self::InlineTemplate)
    }
    pub(super) fn late(self) -> bool {
        matches!(self, Self::InlineLate | Self::UboLate)
    }
    fn uniform(self) -> T {
        match self {
            Self::UboDynamic => T::UNIFORM_BUFFER_DYNAMIC,
            Self::Ubo | Self::UboLate | Self::UboTemplate => T::UNIFORM_BUFFER,
            _ => T::INLINE_UNIFORM_BLOCK,
        }
    }
    fn storage(self) -> T {
        if self.late() {
            T::STORAGE_BUFFER_DYNAMIC
        } else {
            T::STORAGE_BUFFER
        }
    }
}

struct Sets {
    layouts: Vec<vk::DescriptorSetLayout>,
    pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
}

impl Sets {
    fn new(d: &ash::Device, mode: Mode, explicit_gaps: bool) -> Self {
        let binding = |at, ty, count| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(at)
                .descriptor_type(ty)
                .descriptor_count(count)
                .stage_flags(Stage::COMPUTE)
        };
        let count = if mode.inline() { BLOCK } else { 1 };
        let storage = binding(0, mode.storage(), 1);
        let uniforms = binding(3, mode.uniform(), count);
        let compact = [storage, uniforms];
        // Keep binding 3 and its full byte range in both descriptions.
        // Mesa 25.0.7 Lavapipe crashes on the sparse, single-set inline
        // workload. Zero-count entries reserve no descriptors or storage.
        let reserved = [
            storage,
            binding(1, T::UNIFORM_BUFFER, 0),
            binding(2, T::UNIFORM_BUFFER, 0),
            uniforms,
        ];
        let copy = matches!(mode, Mode::Inline | Mode::InlineLate);
        let mut layouts = Vec::new();
        unsafe {
            let create = vk::DescriptorSetLayoutCreateInfo::default().bindings(if mode.late() {
                &compact[..1]
            } else if explicit_gaps {
                &reserved
            } else {
                &compact
            });
            layouts.push(d.create_descriptor_set_layout(&create, None).unwrap());
            // Dynamic storage and UPDATE_AFTER_BIND never share a layout.
            if mode.late() {
                let flags = [vk::DescriptorBindingFlags::UPDATE_AFTER_BIND];
                let mut next =
                    vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
                let create = vk::DescriptorSetLayoutCreateInfo::default()
                    .bindings(&compact[1..])
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .push_next(&mut next);
                layouts.push(d.create_descriptor_set_layout(&create, None).unwrap());
            }
            let mut allocation = layouts.clone();
            if copy {
                allocation.push(*layouts.last().unwrap());
            }
            let copies = 1 + u32::from(copy);
            let sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(mode.storage())
                    .descriptor_count(if mode.late() { 1 } else { copies }),
                vk::DescriptorPoolSize::default()
                    .ty(mode.uniform())
                    .descriptor_count(count * copies),
            ];
            let mut inline = vk::DescriptorPoolInlineUniformBlockCreateInfo::default()
                .max_inline_uniform_block_bindings(copies);
            let mut pool = vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&sizes)
                .max_sets(allocation.len() as u32);
            if mode.inline() {
                pool = pool.push_next(&mut inline);
            }
            if mode.late() {
                pool = pool.flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND);
            }
            let pool = d.create_descriptor_pool(&pool, None).unwrap();
            let sets = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&allocation),
                )
                .unwrap();
            Self {
                layouts,
                pool,
                sets,
            }
        }
    }
}

pub(super) fn exercise(
    d: &ash::Device,
    coherent: u32,
    uniform_align: u64,
    storage_align: u64,
    mode: Mode,
    recorder: bool,
    explicit_gaps: bool,
) {
    let ub = 64u64.next_multiple_of(uniform_align);
    let ss = 64u64.next_multiple_of(storage_align);
    let dynamic = if mode.late() {
        Some(2 * ss)
    } else if mode == Mode::UboDynamic {
        Some(2 * ub)
    } else {
        None
    };
    let dyn_offsets = dynamic.map(|x| u32::try_from(x).unwrap());
    let start = if mode.late() { 3 * ss } else { ss };
    let dst = Storage::new(d, coherent, start + OUTPUT + 64, B::STORAGE_BUFFER);
    let source = (!mode.inline()).then(|| {
        Storage::new(
            d,
            coherent,
            3 * ub + 2 * u64::from(BLOCK),
            B::UNIFORM_BUFFER | B::TRANSFER_DST,
        )
    });
    let sets = Sets::new(d, mode, explicit_gaps);
    let spv: &[u8] = if mode.late() {
        include_bytes!("../../../../compiler/tests/shaders/uniform-vk-set1.spv")
    } else {
        include_bytes!("../../../../compiler/tests/shaders/uniform-vk.spv")
    };
    let code: Vec<_> = spv
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    // SAFETY: the device enables this mode. Every resource is kept alive
    // through both fence waits, and update payloads can die after each call.
    unsafe {
        let shader = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
            .unwrap();
        let layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&sets.layouts),
                None,
            )
            .unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .module(shader)
            .stage(Stage::COMPUTE)
            .name(c"main");
        let pipeline = d
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .layout(layout)
                    .stage(stage)],
                None,
            )
            .unwrap()[0];
        d.destroy_shader_module(shader, None);
        let storage = [vk::DescriptorBufferInfo::default()
            .buffer(dst.buffer)
            .offset(ss)
            .range(OUTPUT)];
        d.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(sets.sets[0])
                .dst_binding(0)
                .descriptor_type(mode.storage())
                .buffer_info(&storage)],
            &[],
        );
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        let queue = d.get_device_queue(0, 0);
        let fence = d
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        for (round, values) in VALUES.into_iter().enumerate() {
            dst.fill();
            let at = if round == 1 && mode == Mode::UboLate {
                ub + u64::from(BLOCK).next_multiple_of(ub)
            } else {
                ub
            };
            let write = || update(d, &sets, mode, values, source.as_ref(), at);
            if !mode.late() {
                if round > 0 {
                    d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                        .unwrap();
                }
                write();
            }
            if round == 0 || !mode.late() {
                let mut begin = vk::CommandBufferBeginInfo::default();
                if mode.late() {
                    begin = begin.flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
                }
                d.begin_command_buffer(cmd, &begin).unwrap();
                if mode == Mode::Ubo {
                    source.as_ref().unwrap().transfer(cmd, at, values);
                }
                d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                let mut captured = dyn_offsets;
                d.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    layout,
                    0,
                    &sets.sets[..sets.layouts.len()],
                    captured.as_slice(),
                );
                captured.as_mut_slice().fill(u32::MAX);
                std::hint::black_box(captured);
                d.cmd_dispatch(cmd, GROUPS, 1, 1);
                dst.to_host(cmd, mode.late());
                d.end_command_buffer(cmd).unwrap();
            }
            if mode.late() {
                write();
            }
            if let Some(input) = &source
                && mode != Mode::Ubo
            {
                // Change bytes only after end. Dynamic offsets affect the
                // absolute address but are not part of the descriptor write.
                input.upload(if mode == Mode::UboDynamic { 3 * ub } else { at }, values);
            }
            // These two executable instances share no per-submit patch data.
            // The barrier orders their writes to the same output region.
            let copies = [cmd; 2];
            let commands = &copies[..if mode.late() { 2 } else { 1 }];
            d.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(commands)],
                fence,
            )
            .unwrap();
            d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
            if !recorder {
                dst.verify(start, values, mode);
            }
            if round == 0 {
                d.reset_fences(&[fence]).unwrap();
            }
        }
        d.destroy_fence(fence, None);
        d.destroy_command_pool(pool, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_pipeline_layout(layout, None);
        d.destroy_descriptor_pool(sets.pool, None);
        for schema in sets.layouts {
            d.destroy_descriptor_set_layout(schema, None);
        }
    }
}
