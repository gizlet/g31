//! Draws name the entries of tables with their state, their buffers and their
//! push constants. What does not change between them is there once.
use super::*;
use g31_abi::vk as abi;

pub(super) struct Test {
    pub app: App,
    pub pipelines: [vk::Pipeline; 2],
    layout: vk::PipelineLayout,
    memory: vk::DeviceMemory,
    pub buffers: [vk::Buffer; 3],
    /// For each draw of the last pass the number of what commands can change.
    numbers: std::cell::RefCell<Vec<u32>>,
}
impl Test {
    pub fn new() -> Self {
        let app = subpass::recorder();
        let d = &app.api;
        let fragment = include_bytes!("../../../../../compiler/tests/shaders/vulkan.frag.spv");
        let words = subpass::words(fragment);
        // SAFETY: valid descriptions of objects that live as long as the test.
        unsafe {
            let layout = d.create_pipeline_layout(&Default::default(), None).unwrap();
            let pipelines =
                [(); 2].map(|()| subpass::pipeline(d, app.pass, 0, layout, &words, true).unwrap());
            // Memory of the driver, as indices need it, but without any bytes.
            let render = d.handle().get().unwrap().queue.backend.render.clone();
            let memory = memory::fixture_of(render, ptr::null_mut(), 4096);
            let usage = vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER;
            let info = vk::BufferCreateInfo::default().size(256).usage(usage);
            let buffers = [1024, 1280, 1536].map(|at| {
                let buffer = d.create_buffer(&info, None).unwrap();
                d.bind_buffer_memory(buffer, memory, at).unwrap();
                buffer
            });
            Self {
                app,
                pipelines,
                layout,
                memory,
                buffers,
                numbers: Default::default(),
            }
        }
    }

    fn pipeline(&self, which: usize) {
        let point = vk::PipelineBindPoint::GRAPHICS;
        let pipeline = self.pipelines[which];
        unsafe { (self.app.api).cmd_bind_pipeline(self.app.cmd, point, pipeline) }
    }
    fn vertices(&self, which: usize, offset: u64) {
        let buffer = [self.buffers[which]];
        unsafe { (self.app.api).cmd_bind_vertex_buffers(self.app.cmd, 0, &buffer, &[offset]) }
    }
    fn indices(&self, offset: u64, kind: vk::IndexType) {
        let buffer = self.buffers[2];
        unsafe { (self.app.api).cmd_bind_index_buffer(self.app.cmd, buffer, offset, kind) }
    }
    fn scissor(&self, width: u32) {
        let area = vk::Rect2D {
            extent: vk::Extent2D { width, ..SIZE },
            ..AREA
        };
        unsafe { self.app.api.cmd_set_scissor(self.app.cmd, 0, &[area]) }
    }
    fn draw(&self, [count, instances, first, first_instance]: [u32; 4]) {
        let (d, cmd) = (&self.app.api, self.app.cmd);
        unsafe { d.cmd_draw(cmd, count, instances, first, first_instance) }
    }

    /// The draws of a pass, and for each the numbers of its parts: the state,
    /// the lists and the push constants.
    fn record(&self, inside: impl FnOnce()) -> (Vec<abi::DrawDesc>, Vec<[u32; 3]>) {
        let (d, cmd) = (&self.app.api, self.app.cmd);
        let record = || {
            let begin = self.app.begin().clear_values(&[COLOR]);
            // SAFETY: valid commands, all objects of which live on.
            unsafe { d.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE) };
            self.pipeline(0);
            self.vertices(0, 0);
            self.scissor(SIZE.width);
            inside();
            unsafe { d.cmd_end_render_pass(cmd) };
        };
        self.app.record(record).unwrap();
        let stream = unsafe { cmd.get().unwrap().stream.clone() };
        let work = queue::inspect_vk_passes(&stream).unwrap();
        let [pass] = work.as_slice() else {
            panic!("{} passes", work.len());
        };
        let draws = pass.with_pass_desc(1, |pass, _| {
            // SAFETY: the arrays live until this returns.
            let draws = unsafe { std::slice::from_raw_parts(pass.draws, pass.draw_count as usize) };
            Ok(draws.to_vec())
        });
        self.numbers.replace(pass.numbers());
        (draws.unwrap(), pass.parts())
    }
}
impl Drop for Test {
    fn drop(&mut self) {
        let d = &self.app.api;
        unsafe {
            for pipeline in self.pipelines {
                d.destroy_pipeline(pipeline, None);
            }
            for buffer in self.buffers {
                d.destroy_buffer(buffer, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.free_memory(self.memory, None);
        }
    }
}

fn numbers(draw: &abi::DrawDesc) -> [u32; 4] {
    [draw.count, draw.instances, draw.first, draw.first_instance]
}

fn states(parts: &[[u32; 3]]) -> Vec<u32> {
    parts.iter().map(|[state, ..]| *state).collect()
}

#[test]
fn draws_share_their_state() {
    let t = Test::new();
    let all = [
        [3, 1, 0, 0],
        [6, 1, 3, 0],
        [3, 1, 0, 0],
        [3, 4, 9, 2],
        [0, 1, 0, 0],
        [9, 1, 12, 0],
    ];
    let (draws, parts) = t.record(|| all.map(|n| t.draw(n)).into_iter().collect());
    assert_eq!(parts, [[0; 3]; 6]);
    assert_eq!(draws.iter().map(numbers).collect::<Vec<_>>(), all);
    for draw in &draws {
        assert_eq!(draw.program, draws[0].program);
        assert_eq!(draw.vbs[0], draws[0].vbs[0]);
        assert_eq!((draw.vb_count, draw.scissor), (1, [0, 0, 17, 3]));
    }
    // To set again what is there already changes nothing.
    let (_, parts) = t.record(|| {
        t.draw(all[0]);
        t.pipeline(0);
        t.vertices(0, 0);
        t.scissor(SIZE.width);
        t.draw(all[1]);
    });
    assert_eq!(parts, [[0; 3]; 2]);
    // The state may be that of a draw further back.
    let (_, parts) = t.record(|| {
        for which in [0, 1, 0, 0, 1] {
            t.pipeline(which);
            t.draw(all[0]);
        }
    });
    let pipeline = |n| [n, n, 0];
    assert_eq!(parts, [0, 1, 0, 0, 1].map(pipeline));
}

#[test]
fn a_change_of_the_state_makes_another_one() {
    let t = Test::new();
    let changes: [(&str, &dyn Fn()); 4] = [
        ("pipeline", &|| t.pipeline(1)),
        ("buffer", &|| t.vertices(1, 0)),
        ("offset", &|| t.vertices(0, 24)),
        ("scissor", &|| t.scissor(5)),
    ];
    for (name, change) in changes {
        let (draws, parts) = t.record(|| {
            t.draw([3, 1, 0, 0]);
            t.draw([3, 1, 3, 0]);
            change();
            t.draw([3, 1, 6, 0]);
            t.draw([3, 1, 9, 0]);
        });
        let other = if name == "scissor" { [0, 1] } else { [1, 0] };
        assert_eq!(states(&parts), [0, 0, other[0], other[0]], "{name}");
        assert_eq!(*t.numbers.borrow(), [0, 0, other[1], other[1]], "{name}");
        let first: Vec<_> = draws.iter().map(|d| d.first).collect();
        assert_eq!(first, [0, 3, 6, 9], "{name}");
        // The new state is that of the last two only. The pipelines are twins.
        let state = |d: &abi::DrawDesc| (d.program, d.vbs[0].offset, d.scissor);
        assert_eq!(state(&draws[0]), state(&draws[1]), "{name}");
        assert_eq!(state(&draws[2]), state(&draws[3]), "{name}");
        let same = state(&draws[1]) == state(&draws[2]);
        assert_eq!(same, name == "pipeline", "{name}");
    }
}

#[test]
fn draws_share_their_indices() {
    let t = Test::new();
    let (d, cmd) = (&t.app.api, t.app.cmd);
    let draw = |count, first, offset| unsafe {
        d.cmd_draw_indexed(cmd, count, 1, first, offset, 0);
    };
    let (draws, parts) = t.record(|| {
        t.indices(0, vk::IndexType::UINT16);
        draw(6, 0, 0);
        draw(3, 6, -2);
        t.draw([3, 1, 0, 0]); // without indices
        draw(3, 9, 5);
        t.indices(64, vk::IndexType::UINT16);
        draw(3, 0, 0);
        t.indices(64, vk::IndexType::UINT32);
        draw(3, 0, 0);
        draw(6, 0, 0);
    });
    assert_eq!(states(&parts), [0, 0, 1, 0, 2, 3, 3]);
    let numbers = |d: &abi::DrawDesc| (d.count, d.first, d.vertex_offset, d.ib_offset);
    let start = draws[0].ib_offset;
    assert_eq!(
        draws.iter().map(numbers).collect::<Vec<_>>(),
        [
            (6, 0, 0, start),
            (3, 6, -2, start),
            (3, 0, 0, 0),
            (3, 9, 5, start),
            (3, 0, 0, start + 64),
            (3, 0, 0, start + 64),
            (6, 0, 0, start + 64),
        ]
    );
    let indexed: Vec<_> = draws.iter().map(|d| d.index_width != 0).collect();
    assert_eq!(indexed, [true, true, false, true, true, true, true]);
    assert_eq!(draws[4].index_width, 2);
    assert_eq!(draws[5].index_width, 4);
}

#[test]
fn a_clear_between_draws_keeps_its_place() {
    let t = Test::new();
    let (d, cmd) = (&t.app.api, t.app.cmd);
    let (draws, parts) = t.record(|| {
        t.draw([3, 1, 0, 0]);
        t.draw([3, 1, 3, 0]);
        let (clear, rect) = clear::input();
        unsafe { d.cmd_clear_attachments(cmd, &[clear], &[rect]) };
        t.draw([3, 1, 6, 0]);
        t.draw([3, 1, 9, 0]);
    });
    assert_eq!(states(&parts), [0, 0, 1, 0, 0]);
    let programs: Vec<_> = draws.iter().map(|d| d.program.is_null()).collect();
    assert_eq!(programs, [false, false, true, false, false]);
}

/// A pipeline with push constants and a uniform buffer that gets an offset with
/// each binding.
struct Tinted {
    pool: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    buffer: vk::Buffer,
}
const BOTH: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw(),
);
impl Tinted {
    fn new(t: &Test) -> Self {
        let d = &t.app.api;
        let kind = vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC;
        // SAFETY: valid descriptions of objects that live as long as the test.
        unsafe {
            let binding = vk::DescriptorSetLayoutBinding::default()
                .descriptor_type(kind)
                .descriptor_count(1)
                .stage_flags(BOTH);
            let info = vk::DescriptorSetLayoutCreateInfo::default();
            let bindings = [binding];
            let set_layout = d
                .create_descriptor_set_layout(&info.bindings(&bindings), None)
                .unwrap();
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(kind)
                .descriptor_count(1)];
            let info = vk::DescriptorPoolCreateInfo::default().max_sets(1);
            let pool = d
                .create_descriptor_pool(&info.pool_sizes(&sizes), None)
                .unwrap();
            let layouts = [set_layout];
            let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool);
            let set = d
                .allocate_descriptor_sets(&info.set_layouts(&layouts))
                .unwrap()[0];
            let info = vk::BufferCreateInfo::default().size(1024);
            let info = info.usage(vk::BufferUsageFlags::UNIFORM_BUFFER);
            let buffer = d.create_buffer(&info, None).unwrap();
            d.bind_buffer_memory(buffer, t.memory, 2048).unwrap();
            let place = [vk::DescriptorBufferInfo::default().buffer(buffer).range(16)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .descriptor_type(kind)
                .buffer_info(&place);
            d.update_descriptor_sets(&[write], &[]);
            let ranges = [vk::PushConstantRange::default().stage_flags(BOTH).size(24)];
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
            let layout = d
                .create_pipeline_layout(&info.push_constant_ranges(&ranges), None)
                .unwrap();
            let shaders = [
                include_bytes!("../../../../../compiler/tests/shaders/pushed.vert.spv").as_slice(),
                include_bytes!("../../../../../compiler/tests/shaders/tinted.frag.spv").as_slice(),
            ]
            .map(subpass::words);
            let shaders = [&shaders[0][..], &shaders[1]];
            let pipeline = subpass::pipeline_of(d, t.app.pass, 0, layout, shaders, true).unwrap();
            Self {
                pool,
                set_layout,
                set,
                layout,
                pipeline,
                buffer,
            }
        }
    }
    fn use_it(&self, t: &Test) {
        let point = vk::PipelineBindPoint::GRAPHICS;
        // SAFETY: the test records.
        unsafe { (t.app.api).cmd_bind_pipeline(t.app.cmd, point, self.pipeline) }
    }
    fn tint(&self, t: &Test, offset: u32) {
        let point = vk::PipelineBindPoint::GRAPHICS;
        // SAFETY: as above.
        unsafe {
            (t.app.api).cmd_bind_descriptor_sets(
                t.app.cmd,
                point,
                self.layout,
                0,
                &[self.set],
                &[offset],
            )
        }
    }
    fn push(&self, t: &Test, start: u32, values: &[f32]) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        // SAFETY: as above.
        unsafe { (t.app.api).cmd_push_constants(t.app.cmd, self.layout, BOTH, start, &bytes) }
    }
    fn destroy(self, t: &Test) {
        let d = &t.app.api;
        // SAFETY: nothing uses them any more.
        unsafe {
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_buffer(self.buffer, None);
        }
    }
}

#[test]
fn draws_that_differ_in_push_constants_share_the_rest() {
    let t = Test::new();
    let tinted = Tinted::new(&t);
    let (_, parts) = t.record(|| {
        tinted.use_it(&t);
        tinted.tint(&t, 0);
        tinted.push(&t, 0, &[1.0; 6]);
        t.draw([3, 1, 0, 0]);
        t.draw([3, 1, 3, 0]);
        tinted.push(&t, 16, &[0.5]);
        t.draw([3, 1, 6, 0]);
        // The same bytes again are no change.
        tinted.push(&t, 0, &[1.0; 4]);
        t.draw([3, 1, 9, 0]);
        // A pipeline without them leaves them as they are.
        t.pipeline(0);
        t.draw([3, 1, 0, 0]);
        tinted.use_it(&t);
        t.draw([3, 1, 0, 0]);
    });
    let own = |push| [0, 0, push];
    assert_eq!(
        parts,
        [own(0), own(0), own(32), own(32), [1, 1, 0], own(64)]
    );
    tinted.destroy(&t);
}

#[test]
fn draws_that_differ_in_descriptors_share_the_state() {
    let t = Test::new();
    let tinted = Tinted::new(&t);
    let (draws, parts) = t.record(|| {
        tinted.use_it(&t);
        tinted.push(&t, 0, &[1.0; 6]);
        for offset in [0, 256, 256, 0, 512] {
            tinted.tint(&t, offset);
            t.draw([3, 1, 0, 0]);
        }
        // Another state with the same pipeline reads the same.
        t.vertices(1, 0);
        t.draw([3, 1, 0, 0]);
    });
    let lists = [0, 1, 1, 0, 2].map(|lists| [0, lists, 0]);
    assert_eq!(parts[..5], lists);
    assert_eq!(parts[5], [1, 2, 0]);
    let ubos: Vec<_> = draws.iter().map(|d| (d.ubos, d.ubo_count)).collect();
    assert_eq!((ubos[0], ubos[1]), (ubos[3], ubos[2]));
    assert_ne!(ubos[0], ubos[1]);
    assert_eq!(ubos[5], ubos[4]);
    assert!(ubos.iter().all(|(_, count)| *count == 1));
    tinted.destroy(&t);
}

#[test]
fn descriptors_are_found_after_many_others() {
    let t = Test::new();
    let tinted = Tinted::new(&t);
    for count in [3, 8, 9, 16, 17, 100] {
        let (_, parts) = t.record(|| {
            tinted.use_it(&t);
            tinted.push(&t, 0, &[1.0; 6]);
            for number in (0..count).chain(0..count).chain([count - 1, 0]) {
                tinted.tint(&t, 8 * number);
                t.draw([3, 1, 0, 0]);
            }
        });
        let lists: Vec<_> = parts.iter().map(|[_, lists, _]| *lists).collect();
        let all: Vec<_> = (0..count).chain(0..count).chain([count - 1, 0]).collect();
        assert_eq!(lists, all);
    }
    tinted.destroy(&t);
}
