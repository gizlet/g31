//! Execute the Vulkan entry points through ash and inspect admission.
//! The inert buffer handles expose ranges only and never execute GPU work.
use super::*;
use vk::{DescriptorType as Ty, ShaderStageFlags as Stage};

const MIXED: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/uniform-vk-mixed.spv");
const FLOAT: &[u8] = include_bytes!("../../../../../compiler/tests/shaders/uniform-vk-float.spv");
const BASE: u64 = 64;
const LIMIT: u64 = 16384;
const EXTRA: u64 = 2 * LIMIT + 128;
const DELTA: u32 = 32;

fn host(robust: bool) -> ash::Device {
    // SAFETY: use the linked compiler and an inspection-only command queue.
    unsafe {
        let api = g31_abi::resolve(
            g31_core::g31_get_api_v1,
            g31_abi::COMPUTE | g31_abi::COMPUTE_UNIFORMS | g31_abi::COMPUTE_1D,
        )
        .unwrap();
        let mut logical = Logical::new(queue::host_fixture(), &*(api.compute)(), true, true);
        logical.robust = robust;
        logical.inline = true;
        logical.inline_update = true;
        logical.uniform_update = true;
        assert!(logical.uniform_ops.is_some());
        let device = vk::Device::new_handle(
            logical,
            Allocator::default(),
            vk::SystemAllocationScope::DEVICE,
        )
        .unwrap();
        ash::Device::load_with(
            |name| proc_addr(device, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            device,
        )
    }
}

fn binding(name: u32, ty: Ty, count: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(name)
        .descriptor_type(ty)
        .descriptor_count(count)
        .stage_flags(Stage::COMPUTE)
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}
unsafe fn build(
    api: &ash::Device,
    layout: vk::PipelineLayout,
    code: &[u32],
) -> Result<vk::Pipeline> {
    unsafe {
        let shader = api
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
            .unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(Stage::COMPUTE)
            .module(shader)
            .name(c"main");
        let result = api.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)],
            None,
        );
        api.destroy_shader_module(shader, None);
        match result {
            Ok(handles) => Ok(handles[0]),
            Err((handles, error)) => {
                assert_eq!(handles, [vk::Pipeline::null()]);
                Err(error)
            }
        }
    }
}

struct Case {
    api: ash::Device,
    schemas: [vk::DescriptorSetLayout; 2],
    sets: [vk::DescriptorSet; 2],
    pool: vk::DescriptorPool,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    commands: vk::CommandPool,
    cmd: vk::CommandBuffer,
    buffers: [vk::Buffer; 2],
    memory: [vk::DeviceMemory; 2],
}

impl Case {
    fn new() -> Self {
        Self::with_robust(false)
    }
    fn with_robust(robust: bool) -> Self {
        let api = host(robust);
        // SAFETY: all descriptor arrays and extension structures remain
        // available during their calls. Handles belong to this device.
        unsafe {
            // Deliberately declare out of order. The fixed storage binding
            // shares set 0 with the two independently late bindings.
            let bindings = [
                binding(4, Ty::UNIFORM_BUFFER, 1),
                binding(0, Ty::STORAGE_BUFFER, 1),
                binding(3, Ty::INLINE_UNIFORM_BLOCK, 256),
            ];
            let late = vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
            let flags = [late, vk::DescriptorBindingFlags::empty(), late];
            let mut updates =
                vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let first = vk::DescriptorSetLayoutCreateInfo::default()
                .bindings(&bindings)
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .push_next(&mut updates);
            // Dynamic offsets are legal on the separate, fixed set. Its
            // binding 2 is only needed by the floating-point boundary case.
            let second = [
                binding(3, Ty::UNIFORM_BUFFER_DYNAMIC, 1),
                binding(2, Ty::UNIFORM_BUFFER, 1),
            ];
            let schemas = [
                api.create_descriptor_set_layout(&first, None).unwrap(),
                api.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&second),
                    None,
                )
                .unwrap(),
            ];
            let push = [vk::PushConstantRange::default()
                .size(8)
                .stage_flags(Stage::COMPUTE)];
            let layout = api
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&schemas)
                        .push_constant_ranges(&push),
                    None,
                )
                .unwrap();
            let sizes = [
                (Ty::STORAGE_BUFFER, 1),
                (Ty::INLINE_UNIFORM_BLOCK, 256),
                (Ty::UNIFORM_BUFFER, 2),
                (Ty::UNIFORM_BUFFER_DYNAMIC, 1),
            ]
            .map(|(ty, count)| {
                vk::DescriptorPoolSize::default()
                    .ty(ty)
                    .descriptor_count(count)
            });
            let mut inline = vk::DescriptorPoolInlineUniformBlockCreateInfo::default()
                .max_inline_uniform_block_bindings(1);
            let pool = api
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(2)
                        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                        .pool_sizes(&sizes)
                        .push_next(&mut inline),
                    None,
                )
                .unwrap();
            let sets = api
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&schemas),
                )
                .unwrap()
                .try_into()
                .unwrap();
            let pipeline = build(&api, layout, &words(MIXED)).unwrap();
            let commands = api
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            let cmd = api
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(commands)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let sizes = [256, EXTRA + 128];
            let buffers = [0, 1].map(|i| {
                api.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(sizes[i])
                        .usage(if i == 0 {
                            vk::BufferUsageFlags::STORAGE_BUFFER
                        } else {
                            vk::BufferUsageFlags::UNIFORM_BUFFER
                        }),
                    None,
                )
                .unwrap()
            });
            let memory = sizes.map(|size| memory::fixture(size + BASE));
            for i in 0..2 {
                api.bind_buffer_memory(buffers[i], memory[i], BASE).unwrap();
            }
            let result = Self {
                api,
                schemas,
                sets,
                pool,
                layout,
                pipeline,
                commands,
                cmd,
                buffers,
                memory,
            };
            result.bind(0, 0, Ty::STORAGE_BUFFER, 16, 84);
            result.bind(1, 3, Ty::UNIFORM_BUFFER_DYNAMIC, EXTRA, 20);
            result
        }
    }
    fn bind(&self, set: usize, binding: u32, ty: Ty, offset: u64, range: u64) {
        let data = [vk::DescriptorBufferInfo {
            buffer: self.buffers[usize::from(ty != Ty::STORAGE_BUFFER)],
            offset,
            range,
        }];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.sets[set])
            .dst_binding(binding)
            .descriptor_type(ty)
            .buffer_info(&data);
        unsafe {
            self.api.update_descriptor_sets(&[write], &[]);
        }
    }
    fn inline(&self, offset: u32, value: u32) {
        let mut bytes = value.to_ne_bytes();
        let mut block = vk::WriteDescriptorSetInlineUniformBlock::default().data(&bytes);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.sets[0])
            .dst_binding(3)
            .descriptor_type(Ty::INLINE_UNIFORM_BLOCK)
            .descriptor_count(4)
            .dst_array_element(offset)
            .push_next(&mut block);
        unsafe {
            self.api.update_descriptor_sets(&[write], &[]);
        }
        bytes.fill(0);
        std::hint::black_box(bytes);
    }
    fn record(&self) -> Result {
        let d = &self.api;
        let mut shifts = [DELTA];
        let mut push = [13u32, 27u32].map(u32::to_ne_bytes);
        unsafe {
            d.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default())?;
            d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &self.sets,
                &shifts,
            );
            d.cmd_push_constants(
                self.cmd,
                self.layout,
                Stage::COMPUTE,
                0,
                push.as_flattened(),
            );
            shifts.fill(0);
            push.fill([0; 4]);
            d.cmd_dispatch(self.cmd, 3, 1, 1);
            d.end_command_buffer(self.cmd)
        }
    }
    fn inspect(&self) -> std::result::Result<Vec<Invocation>, Error> {
        queue::inspect_dispatches(&unsafe { self.cmd.get().unwrap() }.stream)
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        unsafe {
            let d = &self.api;
            d.destroy_command_pool(self.commands, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            for schema in self.schemas {
                d.destroy_descriptor_set_layout(schema, None);
            }
            for i in 0..2 {
                d.destroy_buffer(self.buffers[i], None);
                d.free_memory(self.memory[i], None);
            }
            d.destroy_device(None);
        }
    }
}

fn snapshot(v: &Invocation, factor: u32, bias: u32, at: u64) {
    assert_eq!(v.groups_x, 3);
    assert_eq!((v.kernel.local_x, v.kernel.bytes), (7, 8));
    assert_eq!((v.output.offset, v.output.range), (BASE + 16, 84));
    assert_eq!(
        v.push,
        [13, 27, factor, bias, 0, 0]
            .map(u32::to_ne_bytes)
            .as_flattened()
    );
    assert_eq!(v.reads.len(), 2);
    let [(a, x), (b, y)] = v.reads.as_slice() else {
        unreachable!()
    };
    assert_eq!((*a, x.offset, x.range), (16, BASE + at + 16380, 4));
    assert_eq!(
        (*b, y.offset, y.range),
        (20, BASE + EXTRA + u64::from(DELTA) + 16, 4)
    );
    assert!(Arc::ptr_eq(&x.memory, &y.memory));
    assert!(!Arc::ptr_eq(&x.memory, &v.output.memory));
}

#[test]
fn mixed_push_inline_and_deferred_uniform_reads_survive_two_admissions() {
    let c = Case::new();
    c.record().unwrap();
    c.inline(4, 0xff00_0107);
    c.inline(252, 0x8000_0011);
    assert!(c.inspect().is_err()); // no late UBO bound yet
    c.bind(0, 4, Ty::UNIFORM_BUFFER, 32, LIMIT);
    let first = c.inspect().unwrap();
    snapshot(&first[0], 0xff00_0107, 0x8000_0011, 32);
    c.inline(4, 3);
    c.inline(252, 99);
    c.bind(0, 4, Ty::UNIFORM_BUFFER, LIMIT + 64, LIMIT);
    let second = c.inspect().unwrap();
    snapshot(&second[0], 3, 99, LIMIT + 64);
    assert_ne!(first[0].push.as_ptr(), second[0].push.as_ptr());
    assert_ne!(first[0].reads.as_ptr(), second[0].reads.as_ptr());
    // Rewriting a fixed sibling invalidates future submissions alone.
    c.bind(0, 0, Ty::STORAGE_BUFFER, 0, 84);
    assert!(c.inspect().is_err());
    snapshot(&first[0], 0xff00_0107, 0x8000_0011, 32);
    snapshot(&second[0], 3, 99, LIMIT + 64);
}

#[test]
fn robust_ubo_zeroes_only_incomplete_words_and_rechecks_late_bindings() {
    let c = Case::with_robust(true);
    c.record().unwrap();
    c.inline(4, 7);
    c.inline(252, 13);
    assert!(c.inspect().is_err());
    c.bind(0, 4, Ty::UNIFORM_BUFFER, 32, LIMIT);
    let complete = c.inspect().unwrap();
    for n in [1, 2, 3, 4, LIMIT - 4, LIMIT - 3, LIMIT - 2, LIMIT - 1] {
        c.bind(0, 4, Ty::UNIFORM_BUFFER, 32, n);
        let actual = c.inspect().unwrap();
        let v = &actual[0];
        assert_eq!(v.reads.len(), 1);
        assert_eq!(
            (v.reads[0].0, v.reads[0].1.offset),
            (20, BASE + EXTRA + u64::from(DELTA) + 16)
        );
        assert_eq!(
            v.push,
            [13u32, 27, 7, 13, 0, 0]
                .map(u32::to_ne_bytes)
                .as_flattened()
        );
        snapshot(&complete[0], 7, 13, 32);
    }
    c.bind(0, 4, Ty::UNIFORM_BUFFER, 32, 1);
    for n in 16..20 {
        c.bind(1, 3, Ty::UNIFORM_BUFFER_DYNAMIC, EXTRA, n);
        c.record().unwrap();
        let v = c.inspect().unwrap();
        assert!(v[0].reads.is_empty());
        assert_eq!(v[0].push[16..], [0; 8]);
    }
    // The shifted descriptor itself still has to fit the binding.
    c.bind(1, 3, Ty::UNIFORM_BUFFER_DYNAMIC, EXTRA + 96, 4);
    assert_eq!(c.record(), Err(INVALID));
}

#[test]
fn the_final_ubo_word_must_fit_the_bound_range_at_admission() {
    let c = Case::new();
    c.record().unwrap();
    c.inline(4, 7);
    c.inline(252, 13);
    for bytes in 16380..=16383 {
        c.bind(0, 4, Ty::UNIFORM_BUFFER, 32, bytes);
        assert!(c.inspect().is_err(), "invalid UBO range {bytes}");
    }
    c.bind(0, 4, Ty::UNIFORM_BUFFER, 32, LIMIT);
    let accepted = c.inspect().unwrap();
    snapshot(&accepted[0], 7, 13, 32);
    c.bind(0, 4, Ty::UNIFORM_BUFFER, 32, LIMIT - 1);
    assert!(c.inspect().is_err());
    snapshot(&accepted[0], 7, 13, 32);
}

#[test]
fn limit_is_checked_against_shader_member_end_at_pipeline_creation() {
    let c = Case::new();
    let mut code = words(FLOAT);
    // Keep the same set 1, binding 2 descriptor throughout. Change only
    // the byte offset of the last field in OpMemberDecorate.
    let mut i = 5;
    while code[i] != (5 << 16) | 72 || code[i + 3] != 35 || code[i + 4] != 16384 {
        i += (code[i] >> 16) as usize;
    }
    unsafe {
        assert_eq!(build(&c.api, c.layout, &code), Err(INVALID));
        code[i + 4] = 16380;
        let valid = build(&c.api, c.layout, &code).unwrap();
        c.api.destroy_pipeline(valid, None);
    }
}

#[test]
fn signed_i32_inline_replay_uses_the_late_word_and_keeps_prior_snapshots() {
    let mut c = Case::with_robust(true);
    // SAFETY: create and destroy the temporary reference pipeline on its device.
    unsafe {
        let code = words(include_bytes!(
            "../../../../../compiler/tests/shaders/signed-vk.spv"
        ));
        let old = c.pipeline;
        c.pipeline = build(&c.api, c.layout, &code).unwrap();
        c.api.destroy_pipeline(old, None);
    }
    c.bind(0, 0, Ty::STORAGE_BUFFER, 16, 35);
    c.inline(16, 0x7f80_0001);
    c.record().unwrap();
    let old = c.inspect().unwrap();
    c.inline(16, 0x8000_0000);
    let new = c.inspect().unwrap();
    for (v, expected) in [(&old[0], 0x7f80_0001u32), (&new[0], 0x8000_0000)] {
        assert_eq!(v.groups_x, 3);
        assert_eq!(v.kernel.local_x, 7);
        assert_eq!(v.output.range, 35);
        assert_eq!(v.output.offset, BASE + 16);
        assert_eq!(v.push, [13, expected].map(u32::to_le_bytes).as_flattened());
        assert!(v.reads.is_empty());
    }
}
