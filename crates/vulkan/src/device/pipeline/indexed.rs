//! Real SPIR-V compilation and descriptor capture without a render node.
use super::*;

mod atomic;
mod liveness;

const SPIRV: &[u8] = include_bytes!("../../../../compiler/tests/shaders/indexed-vk.spv");
const SHADER: vk::ShaderStageFlags = vk::ShaderStageFlags::COMPUTE;
const BASE: u64 = 16;

fn host() -> ash::Device {
    host_features(false, false)
}
fn host_features(maintenance4: bool, robust: bool) -> ash::Device {
    // SAFETY: the test CPU queue exposes the regular ICD PFN table.
    unsafe {
        let api = g31_abi::resolve(
            g31_core::g31_get_api_v1,
            g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
        )
        .unwrap();
        let mut logical = Logical::new(queue::host_fixture(), &*(api.compute)(), true, true);
        logical.maintenance4 = maintenance4;
        logical.robust = robust;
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

#[test]
fn indexed_module_has_one_storage_descriptor_and_two_push_words() {
    let api = host();
    let words: Vec<_> = SPIRV
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    unsafe {
        let shader = api.create_shader_module(&info, None).unwrap();
        let ops = api.handle().get().unwrap().compute;
        let raw = (ops.compile)(
            words.as_ptr(),
            words.len(),
            c"main".as_ptr(),
            ptr::null(),
            0,
        );
        assert!(!raw.is_null());
        let (mut set, mut binding, mut bytes) = (u32::MAX, u32::MAX, 0);
        let (mut local, mut indexed) = (0, 0);
        assert!((ops.reflect)(raw, &mut set, &mut binding, &mut bytes));
        assert!((ops.grid)(raw, &mut local, &mut indexed));
        assert_eq!((set, binding, bytes, local, indexed), (0, 0, 8, 7, 1));
        (ops.destroy)(raw);
        api.destroy_shader_module(shader, None);
        api.destroy_device(None);
    }
}

struct Case {
    api: ash::Device,
    ty: vk::DescriptorType,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    schema: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    commands: vk::CommandPool,
    cmd: vk::CommandBuffer,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl Case {
    fn new(dynamic: bool, late: bool, size: u64) -> Self {
        Self::module(dynamic, late, size, SPIRV, 8)
    }
    fn module(dynamic: bool, late: bool, size: u64, spv: &[u8], push_size: u32) -> Self {
        Self::new_with_features(dynamic, late, size, spv, push_size, false)
    }
    fn new_with_features(
        dynamic: bool,
        late: bool,
        size: u64,
        spv: &[u8],
        push_size: u32,
        maintenance4: bool,
    ) -> Self {
        Self::with_device(
            host_features(maintenance4, false),
            dynamic,
            late,
            size,
            spv,
            push_size,
        )
    }
    fn with_device(
        api: ash::Device,
        dynamic: bool,
        late: bool,
        size: u64,
        spv: &[u8],
        push_size: u32,
    ) -> Self {
        let ty = if dynamic {
            vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
        } else {
            vk::DescriptorType::STORAGE_BUFFER
        };
        // SAFETY: all descriptions borrow local arrays only for the API call.
        // The recorder fixture never submits executable work to a device.
        unsafe {
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(SHADER)];
            let flags = [vk::DescriptorBindingFlags::UPDATE_AFTER_BIND];
            let mut updates =
                vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let mut desc = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            if late {
                desc = desc
                    .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                    .push_next(&mut updates);
            }
            let schema = api.create_descriptor_set_layout(&desc, None).unwrap();
            let schemas = [schema];
            let ranges = [vk::PushConstantRange::default()
                .size(push_size)
                .stage_flags(SHADER)];
            let layout = api
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&schemas)
                        .push_constant_ranges(&ranges),
                    None,
                )
                .unwrap();
            let counts = [vk::DescriptorPoolSize::default().ty(ty).descriptor_count(1)];
            let mut info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&counts);
            if late {
                info = info.flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND);
            }
            let pool = api.create_descriptor_pool(&info, None).unwrap();
            let set = api
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&schemas),
                )
                .unwrap()[0];
            let words: Vec<_> = spv
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect();
            let shader = api
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .module(shader)
                .name(c"main")
                .stage(SHADER);
            let pipeline = api
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)],
                    None,
                )
                .unwrap()[0];
            api.destroy_shader_module(shader, None);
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
            let buffer = api
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                    None,
                )
                .unwrap();
            let memory = memory::fixture(size + BASE);
            api.bind_buffer_memory(buffer, memory, BASE).unwrap();
            Self {
                api,
                ty,
                pool,
                set,
                schema,
                layout,
                pipeline,
                commands,
                cmd,
                buffer,
                memory,
            }
        }
    }

    fn write(&self, offset: u64, range: u64) {
        let mut info = [vk::DescriptorBufferInfo {
            buffer: self.buffer,
            offset,
            range,
        }];
        unsafe {
            self.api.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .descriptor_type(self.ty)
                    .buffer_info(&info)],
                &[],
            );
        }
        info.fill(vk::DescriptorBufferInfo::default());
    }

    fn record(
        &self,
        offsets: &[u32],
        encode: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result {
        let cmd = self.cmd;
        unsafe {
            self.api
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            self.api
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            self.api.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                offsets,
            );
            encode(&self.api, cmd);
            self.api.end_command_buffer(cmd)
        }
    }

    fn dispatch(&self, offsets: &[u32], groups: [u32; 3]) -> Result {
        self.record(offsets, |api, c| unsafe {
            let mut words = [0x11223344u32, 0x99887766];
            for (i, word) in words.iter().enumerate() {
                api.cmd_push_constants(c, self.layout, SHADER, 4 * i as u32, &word.to_ne_bytes());
            }
            words.fill(0);
            api.cmd_dispatch(c, groups[0], groups[1], groups[2]);
        })
    }

    fn inspect(&self) -> std::result::Result<Vec<Invocation>, Error> {
        let cmd = unsafe { self.cmd.get().unwrap() };
        queue::inspect_dispatches(&cmd.stream)
    }

    fn indirect(&self, buffer: vk::Buffer, offset: u64) -> Result {
        self.record(&[], |api, c| unsafe {
            api.cmd_push_constants(c, self.layout, SHADER, 0, &[1, 0, 0, 0, 2, 0, 0, 0]);
            api.cmd_dispatch_indirect(c, buffer, offset);
        })
    }
}
impl Drop for Case {
    fn drop(&mut self) {
        unsafe {
            let api = &self.api;
            api.destroy_command_pool(self.commands, None);
            api.destroy_pipeline(self.pipeline, None);
            api.destroy_pipeline_layout(self.layout, None);
            api.destroy_descriptor_pool(self.pool, None);
            api.destroy_descriptor_set_layout(self.schema, None);
            api.destroy_buffer(self.buffer, None);
            api.free_memory(self.memory, None);
            api.destroy_device(None);
        }
    }
}

#[test]
fn explicit_dynamic_ranges_hold_across_offsets_and_push_overwrites() {
    let case = Case::new(true, false, 224);
    let mut offsets = [132];
    case.write(8, 84);
    case.dispatch(&offsets, [3, 1, 1]).unwrap();
    offsets.fill(0);
    let captured = case.inspect().unwrap();
    assert_eq!(captured.len(), 1);
    let first = &captured[0];
    assert!(first.kernel.indexed);
    assert_eq!((first.groups_x, first.kernel.local_x), (3, 7));
    assert_eq!((first.output.offset, first.output.range), (BASE + 140, 84));
    assert_eq!(first.push, [0x44, 0x33, 0x22, 0x11, 0x66, 0x77, 0x88, 0x99]);
    case.write(12, 84);
    assert!(case.inspect().is_err()); // non-late revision changed
    assert_eq!(first.output.offset, BASE + 140);
    case.write(8, 84);
    for delta in [1, 136, u32::MAX - 3] {
        assert_eq!(case.dispatch(&[delta], [3, 1, 1]), Err(INVALID));
    }
    case.write(8, vk::WHOLE_SIZE);
    assert_eq!(case.dispatch(&[4], [1; 3]), Err(INVALID));
    case.dispatch(&[0], [7, 1, 1]).unwrap();
    assert_eq!(case.inspect().unwrap()[0].output.range, 216);
    for (offset, size) in [(8, 83), (8, 0), (8, 217), (7, 84), (u64::MAX - 3, 84)] {
        case.write(offset, size);
        assert_eq!(case.dispatch(&[0], [3, 1, 1]), Err(INVALID));
    }
}

#[test]
fn robust_storage_keeps_effective_lengths_and_rejects_invalid_bindings() {
    for enabled in [false, true] {
        let c = Case::with_device(host_features(false, enabled), true, false, 224, SPIRV, 8);
        for range in [1, 2, 3, 4, 27, 28, 29, 80, 81, 82, 83, 84, 85] {
            c.write(8, range);
            let result = c.dispatch(&[32], [3, 1, 1]);
            if !enabled && range < 84 {
                assert_eq!(result, Err(INVALID));
                continue;
            }
            result.unwrap();
            let work = c.inspect().unwrap();
            assert_eq!(
                (work[0].output.offset, work[0].output.range),
                (BASE + 40, range)
            );
            assert_eq!(work[0].kernel.layout.robust, enabled);
        }
        for (at, range, shift) in [
            (8, 0, 0),
            (8, 3, 216),
            (8, 16, 2),
            (8, 217, 0),
            (8, vk::WHOLE_SIZE, 4),
        ] {
            c.write(at, range);
            assert_eq!(c.dispatch(&[shift], [3, 1, 1]), Err(INVALID));
        }
    }
}

#[test]
fn robust_storage_update_after_bind_pins_each_admissions_range() {
    let mut c = Case::with_device(host_features(false, true), false, true, 224, SPIRV, 8);
    c.dispatch(&[], [3, 1, 1]).unwrap();
    assert!(c.inspect().is_err());
    c.write(4, 84);
    let full = c.inspect().unwrap();
    for n in [83, 1, 3, 12] {
        c.write(8, n);
        let current = c.inspect().unwrap();
        assert_eq!(
            (current[0].output.offset, current[0].output.range),
            (BASE + 8, n)
        );
        assert_eq!(
            (full[0].output.offset, full[0].output.range),
            (BASE + 4, 84)
        );
    }
    c.write(12, 213);
    assert!(c.inspect().is_err());
    c.write(0, 1);
    let last = c.inspect().unwrap();
    unsafe {
        c.api.destroy_buffer(c.buffer, None);
    }
    c.buffer = vk::Buffer::null();
    assert!(c.inspect().is_err());
    assert_eq!(last[0].output.range, 1);
}

#[test]
fn late_descriptor_selects_only_at_submission_and_rejects_dead_storage() {
    let mut case = Case::new(false, true, 224);
    case.dispatch(&[], [3, 1, 1]).unwrap(); // no write required yet
    assert!(case.inspect().is_err());
    case.write(4, 84);
    let accepted = case.inspect().unwrap();
    assert_eq!(
        (accepted[0].output.offset, accepted[0].output.range),
        (BASE + 4, 84)
    );
    case.write(8, 83); // last invocation would overrun by one byte
    assert!(matches!(case.inspect(), Err(Error::InvalidRange)));
    unsafe {
        let api = &case.api;
        let q = api.get_device_queue(0, 0);
        let fence = api
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .unwrap();
        let submits = [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&case.cmd))];
        assert_eq!(api.queue_submit(q, &submits, fence), Err(INVALID));
        assert!(!api.get_fence_status(fence).unwrap());
        api.queue_wait_idle(q).unwrap();
        api.destroy_fence(fence, None);
    }
    case.write(16, vk::WHOLE_SIZE);
    let next = case.inspect().unwrap();
    assert_eq!(
        (next[0].output.offset, next[0].output.range),
        (BASE + 16, 208)
    );
    assert_eq!(accepted[0].output.offset, BASE + 4);
    assert_ne!(accepted[0].push.as_ptr(), next[0].push.as_ptr());
    unsafe { case.api.destroy_buffer(case.buffer, None) };
    case.buffer = vk::Buffer::null();
    assert!(case.inspect().is_err());
    // Accepted invocations hold the allocation, not the freed buffer identity.
    assert!(Arc::ptr_eq(
        &accepted[0].output.memory,
        &next[0].output.memory
    ));
}

#[test]
fn max_grid_zero_work_and_push_coverage_are_checked_independently() {
    let case = Case::new(false, false, 65535 * 7 * 4);
    case.write(0, vk::WHOLE_SIZE);
    case.dispatch(&[], [65535, 1, 1]).unwrap();
    assert_eq!(case.inspect().unwrap()[0].groups_x, 65535);
    for groups in [[65536, 1, 1], [1, 2, 1], [1, 1, 2]] {
        assert_eq!(case.dispatch(&[], groups), Err(UNSUPPORTED));
    }
    for groups in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
        case.dispatch(&[], groups).unwrap();
        assert!(case.inspect().unwrap().is_empty());
    }
    let result = case.record(&[], |api, c| unsafe {
        api.cmd_push_constants(c, case.layout, SHADER, 0, &1u32.to_ne_bytes());
        api.cmd_dispatch(c, 1, 1, 1);
    });
    assert_eq!(result, Err(INVALID));
}

#[test]
fn maintenance4_accepts_unwritten_push_words_but_still_checks_written_layouts() {
    let c = Case::new_with_features(false, false, 128, SPIRV, 8, true);
    c.write(0, 128);
    c.record(&[], |d, cmd| unsafe { d.cmd_dispatch(cmd, 1, 1, 1) })
        .unwrap();
    assert_eq!(c.inspect().unwrap()[0].push, [0; 8]);
    c.record(&[], |d, cmd| unsafe {
        d.cmd_push_constants(cmd, c.layout, SHADER, 4, &37u32.to_ne_bytes());
        d.cmd_dispatch(cmd, 1, 1, 1)
    })
    .unwrap();
    assert_eq!(c.inspect().unwrap()[0].push, [0, 0, 0, 0, 37, 0, 0, 0]);
    let ranges = [vk::PushConstantRange::default()
        .stage_flags(SHADER)
        .size(12)];
    unsafe {
        let incompatible = c
            .api
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges),
                None,
            )
            .unwrap();
        let result = c.record(&[], |d, cmd| {
            d.cmd_push_constants(cmd, incompatible, SHADER, 4, &37u32.to_ne_bytes());
            d.cmd_dispatch(cmd, 1, 1, 1)
        });
        assert_eq!(result, Err(INVALID));
        c.api.destroy_pipeline_layout(incompatible, None);
    }
}

#[test]
fn indirect_checks_the_command_span_and_original_buffer_lifetime_at_replay() {
    let case = Case::new(false, false, 64);
    case.write(0, 4);
    let make = |api: &ash::Device, size: u64| unsafe {
        api.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::INDIRECT_BUFFER),
            None,
        )
        .unwrap()
    };
    let d = &case.api;
    let input = make(d, 32);
    let short = make(d, 11);
    let mem = memory::fixture(96);
    assert_eq!(case.indirect(input, 0), Err(INVALID)); // no binding
    unsafe {
        d.bind_buffer_memory(input, mem, 32).unwrap();
        d.bind_buffer_memory(short, mem, 0).unwrap();
    }
    assert_eq!(case.indirect(vk::Buffer::null(), 0), Err(INVALID));
    assert_eq!(case.indirect(case.buffer, 0), Err(INVALID)); // storage only
    assert_eq!(case.indirect(short, 0), Err(INVALID));
    for offset in [1, 2, 3, 21, 24, 28, 32, 64, u64::MAX - 3] {
        assert_eq!(case.indirect(input, offset), Err(INVALID));
    }
    for n in 1..=3 {
        case.write(0, n);
        case.indirect(input, 20).unwrap();
        assert_eq!(case.inspect().unwrap()[0].output.range, n);
    }
    case.write(0, 4);
    // Exact 12-byte tail. Only the command descriptor and push constants
    // may be captured here: a previous GPU job may still produce the grid.
    case.indirect(input, 20).unwrap();
    let first = case.inspect().unwrap();
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].groups_x, 0);
    assert_eq!(first[0].push, [1, 0, 0, 0, 2, 0, 0, 0]);
    assert_eq!(first[0].output.range, 4);
    let (pin, at) = first[0].indirect.as_ref().unwrap();
    assert_eq!(*at, 52);
    assert!(Arc::ptr_eq(pin, unsafe { mem.get().unwrap() }));
    unsafe {
        d.destroy_buffer(input, None);
    }
    assert!(case.inspect().is_err());
    let replacement = make(d, 32);
    unsafe {
        d.bind_buffer_memory(replacement, mem, 32).unwrap();
    }
    assert!(case.inspect().is_err());
    case.indirect(replacement, 20).unwrap();
    assert!(case.inspect().is_ok());
    unsafe {
        d.free_memory(mem, None);
    }
    assert!(case.inspect().is_err());
    assert_eq!(*at, 52);
    unsafe {
        d.destroy_buffer(short, None);
        d.destroy_buffer(replacement, None);
    }
}

#[test]
fn foreign_storage_and_indirect_handles_cannot_cross_logical_devices() {
    let case = Case::new(false, true, 64);
    let foreign = host();
    unsafe {
        let buffer = foreign
            .create_buffer(
                &vk::BufferCreateInfo::default().size(64).usage(
                    vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER,
                ),
                None,
            )
            .unwrap();
        let memory = memory::fixture(64);
        foreign.bind_buffer_memory(buffer, memory, 0).unwrap();
        case.write(0, 64);
        assert_eq!(case.indirect(buffer, 0), Err(INVALID));
        case.dispatch(&[], [1; 3]).unwrap();
        let foreign_view = [vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .range(vk::WHOLE_SIZE)];
        case.api.update_descriptor_sets(
            &[vk::WriteDescriptorSet::default()
                .dst_set(case.set)
                .descriptor_type(case.ty)
                .buffer_info(&foreign_view)],
            &[],
        );
        assert!(case.inspect().is_err());
        case.write(0, 64);
        assert!(case.inspect().is_ok());
        foreign.destroy_buffer(buffer, None);
        foreign.free_memory(memory, None);
        foreign.destroy_device(None);
    }
}

#[test]
fn scalar_kernel_cannot_turn_into_a_repeated_indexed_store() {
    let scalar = include_bytes!("../../../../compiler/tests/shaders/mad.spv");
    let case = Case::module(false, false, 4, scalar, 12);
    case.write(0, 4);
    let encode = |x| {
        case.record(&[], |api, c| unsafe {
            api.cmd_push_constants(c, case.layout, SHADER, 0, &[0; 12]);
            api.cmd_dispatch(c, x, 1, 1);
        })
    };
    assert_eq!(encode(2), Err(UNSUPPORTED));
    encode(1).unwrap();
    let work = case.inspect().unwrap();
    assert_eq!(work[0].groups_x, 1);
    assert_eq!(work[0].kernel.local_x, 1);
    assert!(!work[0].kernel.indexed && work[0].indirect.is_none());
}
