//! Draws that follow each other without a change of the state share one item of
//! the pass. The core still gets all of them, in their order.
use super::*;
use g31_abi::vk as abi;

pub(super) struct Test {
    pub app: App,
    pub pipelines: [vk::Pipeline; 2],
    layout: vk::PipelineLayout,
    memory: vk::DeviceMemory,
    pub buffers: [vk::Buffer; 3],
}
impl Test {
    pub fn new() -> Self {
        let app = subpass::recorder();
        let d = &app.api;
        let fragment = include_bytes!("../../../../../compiler/tests/shaders/vulkan.frag.spv");
        let words = fragment.as_chunks::<4>().0.iter();
        let words: Vec<_> = words.map(|&w| u32::from_le_bytes(w)).collect();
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

    /// The draws of a pass, and how many of them each of its items has.
    fn record(&self, inside: impl FnOnce()) -> (Vec<abi::DrawDesc>, Vec<usize>) {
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
        (draws.unwrap(), pass.draws_of_items())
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

#[test]
fn draws_with_the_same_state_are_one_item() {
    let t = Test::new();
    let all = [
        [3, 1, 0, 0],
        [6, 1, 3, 0],
        [3, 1, 0, 0],
        [3, 4, 9, 2],
        [0, 1, 0, 0],
        [9, 1, 12, 0],
    ];
    let (draws, items) = t.record(|| all.map(|n| t.draw(n)).into_iter().collect());
    assert_eq!(items, [all.len()]);
    assert_eq!(draws.iter().map(numbers).collect::<Vec<_>>(), all);
    for draw in &draws {
        assert_eq!(draw.program, draws[0].program);
        assert_eq!(draw.vbs[0], draws[0].vbs[0]);
        assert_eq!((draw.vb_count, draw.scissor), (1, [0, 0, 17, 3]));
    }
    // To set again what is there already changes nothing.
    let (_, items) = t.record(|| {
        t.draw(all[0]);
        t.pipeline(0);
        t.vertices(0, 0);
        t.scissor(SIZE.width);
        t.draw(all[1]);
    });
    assert_eq!(items, [2]);
}

#[test]
fn a_change_of_the_state_starts_another_item() {
    let t = Test::new();
    let changes: [(&str, &dyn Fn()); 4] = [
        ("pipeline", &|| t.pipeline(1)),
        ("buffer", &|| t.vertices(1, 0)),
        ("offset", &|| t.vertices(0, 24)),
        ("scissor", &|| t.scissor(5)),
    ];
    for (name, change) in changes {
        let (draws, items) = t.record(|| {
            t.draw([3, 1, 0, 0]);
            t.draw([3, 1, 3, 0]);
            change();
            t.draw([3, 1, 6, 0]);
            t.draw([3, 1, 9, 0]);
        });
        assert_eq!(items, [2, 2], "{name}");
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
fn draws_with_indices_repeat_if_the_indices_do() {
    let t = Test::new();
    let (d, cmd) = (&t.app.api, t.app.cmd);
    let draw = |count, first, offset| unsafe {
        d.cmd_draw_indexed(cmd, count, 1, first, offset, 0);
    };
    let (draws, items) = t.record(|| {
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
    assert_eq!(items, [2, 1, 1, 1, 2]);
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
    let (draws, items) = t.record(|| {
        t.draw([3, 1, 0, 0]);
        t.draw([3, 1, 3, 0]);
        let (clear, rect) = clear::input();
        unsafe { d.cmd_clear_attachments(cmd, &[clear], &[rect]) };
        t.draw([3, 1, 6, 0]);
        t.draw([3, 1, 9, 0]);
    });
    assert_eq!(items, [2, 1, 2]);
    let programs: Vec<_> = draws.iter().map(|d| d.program.is_null()).collect();
    assert_eq!(programs, [false, false, true, false, false]);
}
