//! No render device. The compiler is the real one, and nothing reaches a GPU.
use super::*;
use crate::queue;
use std::sync::OnceLock;
use vk::ShaderStageFlags as Stage;

/// The words of a module that the device checks have as well.
fn stored(name: &str) -> Vec<u32> {
    let text = include_str!("../../../../../../tests/device/modules.h");
    let start = text.find(&format!(" {name}[")).unwrap();
    let (_, words) = text[start..].split_once('{').unwrap();
    let (words, _) = words.split_once('}').unwrap();
    let words = words.split(',').map(str::trim).filter(|w| !w.is_empty());
    let number = |w: &str| u32::from_str_radix(w.strip_prefix("0x").unwrap(), 16).unwrap();
    words.map(number).collect()
}

struct App {
    api: ash::Device,
    render: Arc<Render>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
}

impl App {
    fn new() -> Self {
        // The device and its memory are only tokens.
        unsafe extern "C" fn forget(_: Token) {}
        static API: OnceLock<g31_abi::Api> = OnceLock::new();
        // SAFETY: the static core table remains loaded for the whole test.
        unsafe {
            let api = API.get_or_init(|| {
                let features = g31_abi::GRAPHICS_VK_FEATURES;
                let root = g31_abi::resolve(g31_core::g31_get_api_v1, features).unwrap();
                g31_abi::Api {
                    close: forget,
                    destroy: forget,
                    ..ptr::read(root)
                }
            });
            let render = Arc::new(Render {
                api,
                device: ptr::from_ref(api).cast_mut().cast(),
            });
            let mut queue = queue::host_fixture();
            queue.render = Some(render.clone());
            let mut logical = Logical::new(queue, &*(api.compute)(), false, false);
            logical.vk_fast = true;
            logical.sampled = true;
            logical.kernels = graphics::kernels(&render);
            assert!(logical.kernels.is_some());
            let scope = vk::SystemAllocationScope::DEVICE;
            let device = vk::Device::new_handle(logical, Allocator::default(), scope).unwrap();
            let address = |name: &CStr| {
                proc_addr(device, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void)
            };
            let api = ash::Device::load_with(address, device);
            let info = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let pool = api.create_command_pool(&info, None).unwrap();
            let info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1);
            let cmd = api.allocate_command_buffers(&info).unwrap()[0];
            Self {
                api,
                render,
                pool,
                cmd,
            }
        }
    }

    fn schema(&self, slots: &[(u32, Ty, u32, Stage)]) -> Result<vk::DescriptorSetLayout> {
        let slots: Vec<_> = slots
            .iter()
            .map(|&(binding, ty, count, stages)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(ty)
                    .descriptor_count(count)
                    .stage_flags(stages)
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&slots);
        // SAFETY: valid descriptions.
        unsafe { self.api.create_descriptor_set_layout(&info, None) }
    }

    fn layout(&self, sets: &[vk::DescriptorSetLayout], push: u32) -> Result<vk::PipelineLayout> {
        let range = vk::PushConstantRange::default()
            .stage_flags(Stage::COMPUTE)
            .size(push);
        let ranges = std::slice::from_ref(&range);
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(sets)
            .push_constant_ranges(if push == 0 { &[] } else { ranges });
        // SAFETY: valid descriptions.
        unsafe { self.api.create_pipeline_layout(&info, None) }
    }

    fn pipeline(
        &self,
        words: &[u32],
        layout: vk::PipelineLayout,
        values: &[u32],
    ) -> Result<vk::Pipeline> {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let entry = |i: u32| {
            vk::SpecializationMapEntry::default()
                .constant_id(i)
                .offset(4 * i)
                .size(4)
        };
        let entries: Vec<_> = (0..values.len() as u32).map(entry).collect();
        let values = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&bytes);
        // SAFETY: valid descriptions.
        unsafe {
            let info = vk::ShaderModuleCreateInfo::default().code(words);
            let module = self.api.create_shader_module(&info, None).unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(Stage::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&values);
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout);
            let none = vk::PipelineCache::null();
            let made = self.api.create_compute_pipelines(none, &[info], None);
            self.api.destroy_shader_module(module, None);
            made.map(|all| all[0]).map_err(|(_, e)| e)
        }
    }

    fn record(&self, commands: impl FnOnce(vk::CommandBuffer)) -> Result<Vec<Resolved>> {
        let info = vk::CommandBufferBeginInfo::default();
        // SAFETY: all objects of the commands live on.
        unsafe {
            self.api.begin_command_buffer(self.cmd, &info)?;
            commands(self.cmd);
            self.api.end_command_buffer(self.cmd)?;
            let stream = self.cmd.get()?.stream.clone();
            queue::inspect_vk_dispatches(&stream).map_err(error)
        }
    }
}

impl Drop for App {
    fn drop(&mut self) {
        // SAFETY: nothing uses the device any more.
        unsafe {
            self.api.destroy_command_pool(self.pool, None);
            self.api.destroy_device(None);
        }
    }
}

const STORAGE: Ty = Ty::STORAGE_BUFFER;
const MOVING: Ty = Ty::STORAGE_BUFFER_DYNAMIC;
const BLOCK: Ty = Ty::UNIFORM_BUFFER_DYNAMIC;
const HERE: Stage = Stage::COMPUTE;

#[test]
fn a_dispatch_takes_the_buffers_offsets_and_constants_of_its_time() {
    let app = App::new();
    let d = &app.api;
    let schemas = [
        app.schema(&[(3, MOVING, 1, HERE)]),
        app.schema(&[]),
        app.schema(&[(9, STORAGE, 1, HERE), (0, MOVING, 1, HERE)]),
        app.schema(&[(1, BLOCK, 1, HERE)]),
    ];
    let schemas = schemas.map(Result::unwrap);
    let layout = app.layout(&schemas, 128).unwrap();
    let pipeline = |name, values: &[u32]| app.pipeline(&stored(name), layout, values).unwrap();
    let values = [6, 5, 11, 1, 2.25f32.to_bits(), 7];
    let [first, other, same] = [
        pipeline("SETS_CS", &values),
        pipeline("SETS_CSS", &[4]),
        pipeline("SETS_CS", &values),
    ];
    let program = |p: vk::Pipeline| match unsafe { p.get() } {
        Ok(Pipeline::General(k)) => k.program.clone(),
        _ => panic!("not a general shader"),
    };
    assert!(Arc::ptr_eq(&program(first), &program(same)));
    assert_eq!(program(first).info.local_size, [6, 5, 1]);
    assert_eq!(program(other).info.local_size, [4, 1, 1]);
    assert_eq!(program(first).info.push_bytes, 128);

    // SAFETY: valid objects that live as long as the test.
    unsafe {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER;
        let bos = [0x1000usize, 0x2000, 0x3000, 0x4000];
        let buffers = bos.map(|bo| {
            let info = vk::BufferCreateInfo::default().size(4096).usage(usage);
            let buffer = d.create_buffer(&info, None).unwrap();
            assert_eq!(d.get_buffer_memory_requirements(buffer).alignment, 16);
            // The core never sees it.
            let bo = ptr::without_provenance_mut(bo);
            let memory = memory::fixture_of(Some(app.render.clone()), bo, 8192);
            assert!(d.bind_buffer_memory(buffer, memory, 100).is_err());
            d.bind_buffer_memory(buffer, memory, 64).unwrap();
            (buffer, memory)
        });
        let sizes = [(MOVING, 2), (STORAGE, 1), (BLOCK, 1)]
            .map(|(ty, n)| vk::DescriptorPoolSize::default().ty(ty).descriptor_count(n));
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(4)
            .pool_sizes(&sizes);
        let pool = d.create_descriptor_pool(&info, None).unwrap();
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&schemas);
        let sets = d.allocate_descriptor_sets(&info).unwrap();
        for (i, (set, binding, ty)) in [
            (0, 3, MOVING),
            (2, 0, MOVING),
            (2, 9, STORAGE),
            (3, 1, BLOCK),
        ]
        .into_iter()
        .enumerate()
        {
            let info = [vk::DescriptorBufferInfo::default()
                .buffer(buffers[i].0)
                .offset(256)
                .range(1024)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(sets[set])
                .dst_binding(binding)
                .descriptor_type(ty)
                .buffer_info(&info);
            d.update_descriptor_sets(&[write], &[]);
        }
        let point = vk::PipelineBindPoint::COMPUTE;
        let push: Vec<u8> = (0..128).collect();
        let work = app
            .record(|cmd| {
                d.cmd_bind_pipeline(cmd, point, first);
                d.cmd_bind_descriptor_sets(cmd, point, layout, 0, &sets, &[16, 32, 48]);
                d.cmd_push_constants(cmd, layout, HERE, 0, &push);
                d.cmd_dispatch(cmd, 65535, 65535, 7);
                d.cmd_dispatch(cmd, 0, 1, 1); // nothing
                d.cmd_bind_descriptor_sets(cmd, point, layout, 2, &sets[2..], &[64, 80]);
                d.cmd_push_constants(cmd, layout, HERE, 76, &[1, 2, 3, 4]);
                d.cmd_bind_pipeline(cmd, point, other);
                d.cmd_dispatch_indirect(cmd, buffers[3].0, 24);
            })
            .unwrap();
        assert_eq!(work.len(), 2);
        assert!(!work[0].is_indirect() && work[1].is_indirect());
        assert!(work.iter().all(|w| w.belongs_to(&app.render)));

        let list: Vec<_> = work.iter().collect();
        Resolved::describe(&list, |all| {
            let [a, b] = all else {
                panic!("{} dispatches", all.len())
            };
            assert_eq!(
                (a.kernel, b.kernel),
                (program(first).raw, program(other).raw)
            );
            assert_eq!(a.groups, [65535, 65535, 7]);
            assert!(a.arguments.is_null());
            assert_eq!((b.arguments.addr(), b.arguments_offset), (0x4000, 64 + 24));
            for (all, desc, moved) in [(&work[0], a, [16, 32, 48]), (&work[1], b, [16, 64, 80])] {
                let uses = all.kernel.program.buffers();
                let bound = std::slice::from_raw_parts(desc.buffers, desc.buffer_count as usize);
                assert_eq!(bound.len(), 4);
                for (slot, bound) in uses.iter().zip(bound) {
                    let (bo, moved, uniform) = match (slot.set, slot.binding) {
                        (0, 3) => (0x1000, moved[0], false),
                        (2, 0) => (0x2000, moved[1], false),
                        (2, 9) => (0x3000, 0, false),
                        (3, 1) => (0x4000, moved[2], true),
                        place => panic!("a buffer at {place:?}"),
                    };
                    assert_eq!(bound.bo.addr(), bo);
                    assert_eq!((bound.offset, bound.range), (64 + 256 + moved, 1024));
                    assert_eq!(slot.uniform != 0, uniform);
                    assert_eq!(slot.changed != 0, bo == 0x1000);
                }
                assert_eq!((desc.push_bytes, desc.texture_count), (128, 0));
                let found = std::slice::from_raw_parts(desc.push, 128);
                let mut want = push.clone();
                if std::ptr::eq(desc, b) {
                    want[76..80].copy_from_slice(&[1, 2, 3, 4]);
                }
                assert_eq!(found, want);
            }
            Ok(())
        })
        .unwrap();

        // Commands that cannot run.
        let bound = |cmd| {
            d.cmd_bind_pipeline(cmd, point, first);
            d.cmd_bind_descriptor_sets(cmd, point, layout, 0, &sets, &[0; 3]);
        };
        let refused = |commands: &dyn Fn(vk::CommandBuffer)| app.record(commands).is_err();
        assert!(!refused(&|cmd| {
            bound(cmd);
            d.cmd_dispatch(cmd, 1, 1, 1);
        }));
        assert!(refused(&|cmd| d.cmd_dispatch(cmd, 1, 1, 1)));
        assert!(refused(&|cmd| {
            d.cmd_bind_pipeline(cmd, point, first);
            d.cmd_dispatch(cmd, 1, 1, 1);
        }));
        assert!(refused(&|cmd| {
            bound(cmd);
            d.cmd_dispatch(cmd, 1, 65536, 1);
        }));
        // Without its memory, nobody can use the buffer any more.
        app.record(|cmd| {
            bound(cmd);
            d.cmd_dispatch(cmd, 1, 1, 1);
        })
        .unwrap();
        d.free_memory(buffers[2].1, None);
        let stream = app.cmd.get().unwrap().stream.clone();
        assert!(queue::inspect_vk_dispatches(&stream).is_err());

        for pipeline in [first, other, same] {
            d.destroy_pipeline(pipeline, None);
        }
        for (i, (buffer, memory)) in buffers.into_iter().enumerate() {
            d.destroy_buffer(buffer, None);
            if i != 2 {
                d.free_memory(memory, None);
            }
        }
        d.destroy_descriptor_pool(pool, None);
        d.destroy_pipeline_layout(layout, None);
        for schema in schemas {
            d.destroy_descriptor_set_layout(schema, None);
        }
    }
}

#[test]
fn the_descriptors_have_to_fit_the_shader() {
    let app = App::new();
    let words = stored("SETS_CS");
    let good = [
        vec![(3, MOVING)],
        vec![],
        vec![(9, STORAGE), (0, MOVING)],
        vec![(1, BLOCK)],
    ];
    let build = |sets: &[Vec<(u32, Ty)>]| {
        let schemas: Vec<_> = sets
            .iter()
            .map(|slots| {
                let slots: Vec<_> = slots.iter().map(|&(n, ty)| (n, ty, 1, HERE)).collect();
                app.schema(&slots).unwrap()
            })
            .collect();
        let layout = app.layout(&schemas, 128).unwrap();
        let made = app.pipeline(&words, layout, &[]);
        // SAFETY: nothing uses them.
        unsafe {
            if let Ok(pipeline) = made {
                app.api.destroy_pipeline(pipeline, None);
            }
            app.api.destroy_pipeline_layout(layout, None);
            for schema in schemas {
                app.api.destroy_descriptor_set_layout(schema, None);
            }
        }
        made.map(|_| ())
    };
    assert_eq!(build(&good), Ok(()));
    assert_eq!(build(&good[..3]), Err(INVALID));
    for (set, slots) in [
        (0, vec![(3, Ty::UNIFORM_BUFFER)]),
        (0, vec![(2, STORAGE)]),
        (2, vec![(9, Ty::COMBINED_IMAGE_SAMPLER), (0, STORAGE)]),
        (3, vec![(1, STORAGE)]),
    ] {
        let mut sets = good.clone();
        sets[set] = slots;
        assert_eq!(build(&sets), Err(INVALID), "set {set}");
    }
}

#[test]
fn sets_have_room_for_what_the_limits_say() {
    let app = App::new();
    let sampler = Ty::COMBINED_IMAGE_SAMPLER;
    let draws = Stage::VERTEX | Stage::FRAGMENT;
    let of = |ty, n: u32, stages| (0..n).map(move |i| (i, ty, 1, stages)).collect::<Vec<_>>();
    let known = |slots: &[_]| {
        let schema = app.schema(slots);
        // SAFETY: nothing uses it.
        schema.map(|s| unsafe { app.api.destroy_descriptor_set_layout(s, None) })
    };
    for (ty, n) in [
        (STORAGE, 16),
        (MOVING, 4),
        (BLOCK, 8),
        (Ty::UNIFORM_BUFFER, 12),
        (sampler, 16),
        (Ty::SAMPLED_IMAGE, 16),
        (Ty::SAMPLER, 16),
    ] {
        for stages in [HERE, Stage::ALL] {
            assert_eq!(known(&of(ty, n, stages)), Ok(()), "{n} of {}", ty.as_raw());
            assert!(
                known(&of(ty, n + 1, stages)).is_err(),
                "{} of {}",
                n + 1,
                ty.as_raw()
            );
        }
    }
    // Each stage has its own, and all kinds go together.
    let mut slots = Vec::new();
    for (i, stage) in [Stage::VERTEX, Stage::FRAGMENT, HERE]
        .into_iter()
        .enumerate()
    {
        for (k, (ty, n)) in [(STORAGE, 16), (Ty::UNIFORM_BUFFER, 12), (sampler, 16)]
            .into_iter()
            .enumerate()
        {
            let first = 1000 * i as u32 + 100 * k as u32;
            slots.extend((0..n).map(|n| (first + n, ty, 1, stage)));
        }
    }
    assert_eq!(known(&slots), Ok(()));
    slots.push((5000, STORAGE, 1, draws));
    assert!(known(&slots).is_err());
}

#[test]
fn the_other_compilers_get_what_this_one_does_not_know() {
    let app = App::new();
    let words = |bytes: &[u8]| -> Vec<u32> {
        let words = bytes.as_chunks::<4>().0.iter();
        words.map(|&w| u32::from_le_bytes(w)).collect()
    };
    let schema = app.schema(&[(0, STORAGE, 1, HERE)]).unwrap();
    let layout = app.layout(&[schema], 8).unwrap();
    let plain = include_bytes!("../../../../../compiler/tests/shaders/mad.spv");
    let ballot =
        include_bytes!("../../../../../compiler/tests/shaders/ballot/fixed-vulkan1.2-opt.spv");
    // SAFETY: the device is live, and nothing uses the pipelines.
    unsafe {
        let logical = std::ptr::from_ref(app.api.handle().get().unwrap()).cast_mut();
        (*logical).ballot_mask = g31_abi::BALLOT_DYNAMIC;
        for (bytes, general) in [(&plain[..], true), (&ballot[..], false)] {
            let pipeline = app.pipeline(&words(bytes), layout, &[]).unwrap();
            let found = matches!(pipeline.get(), Ok(Pipeline::General(_)));
            assert_eq!(found, general);
            app.api.destroy_pipeline(pipeline, None);
        }
        app.api.destroy_pipeline_layout(layout, None);
        app.api.destroy_descriptor_set_layout(schema, None);
    }
}
