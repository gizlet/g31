//! Secondary command buffers whose commands go into a pass of another one.
use super::{repeats::Test, *};
use g31_abi::vk as abi;

const CONTINUE: vk::CommandBufferUsageFlags = vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE;
const PART: vk::Rect2D = vk::Rect2D {
    offset: vk::Offset2D { x: 2, y: 1 },
    extent: vk::Extent2D {
        width: 9,
        height: 2,
    },
};

fn second(app: &App) -> vk::CommandBuffer {
    let info = vk::CommandBufferAllocateInfo::default()
        .command_pool(app.pool)
        .level(vk::CommandBufferLevel::SECONDARY)
        .command_buffer_count(1);
    // SAFETY: the pool of the test lives longer.
    unsafe { app.api.allocate_command_buffers(&info).unwrap()[0] }
}

impl Test {
    /// Record a secondary command buffer that goes on with the pass.
    fn part(&self, cmd: vk::CommandBuffer, flags: vk::CommandBufferUsageFlags, inside: impl Fn()) {
        let d = &self.app.api;
        let pass = vk::CommandBufferInheritanceInfo::default().render_pass(self.app.pass);
        let info = vk::CommandBufferBeginInfo::default()
            .flags(flags)
            .inheritance_info(&pass);
        // SAFETY: valid commands, all objects of which live on.
        unsafe {
            d.begin_command_buffer(cmd, &info).unwrap();
            inside();
            d.end_command_buffer(cmd).unwrap();
        }
    }
    fn draw_in(&self, cmd: vk::CommandBuffer, first: u32, area: vk::Rect2D) {
        let d = &self.app.api;
        // SAFETY: as above.
        unsafe {
            let point = vk::PipelineBindPoint::GRAPHICS;
            d.cmd_bind_pipeline(cmd, point, self.pipelines[0]);
            d.cmd_bind_vertex_buffers(cmd, 0, &[self.buffers[0]], &[0]);
            d.cmd_set_scissor(cmd, 0, &[area]);
            d.cmd_draw(cmd, 3, 1, first, 0);
        }
    }
    /// A pass with nothing but these command buffers.
    fn pass_of(&self, parts: &[vk::CommandBuffer], area: vk::Rect2D) -> ash::prelude::VkResult<()> {
        let (d, cmd) = (&self.app.api, self.app.cmd);
        self.app.record(|| {
            let begin = self.app.begin().clear_values(&[COLOR]).render_area(area);
            let contents = vk::SubpassContents::SECONDARY_COMMAND_BUFFERS;
            // SAFETY: as above.
            unsafe {
                d.cmd_begin_render_pass(cmd, &begin, contents);
                d.cmd_execute_commands(cmd, parts);
                d.cmd_end_render_pass(cmd);
            }
        })
    }
    fn draws(&self) -> std::result::Result<Vec<abi::DrawDesc>, Error> {
        let stream = unsafe { self.app.cmd.get().unwrap().stream.clone() };
        let work = queue::find_vk_passes(&stream)?;
        let [pass] = work.as_slice() else {
            panic!("{} passes", work.len());
        };
        pass.with_pass_desc(1, |pass, _| {
            // SAFETY: the arrays live until this returns.
            let draws = unsafe { std::slice::from_raw_parts(pass.draws, pass.draw_count as usize) };
            Ok(draws.to_vec())
        })
    }
}

#[test]
fn a_pass_takes_what_secondary_command_buffers_have_recorded() {
    let t = Test::new();
    let d = &t.app.api;
    let [a, b] = [(); 2].map(|()| second(&t.app));
    let wide = vk::Rect2D {
        extent: vk::Extent2D {
            width: 4000,
            height: 4000,
        },
        ..AREA
    };
    let corner = vk::Rect2D {
        extent: vk::Extent2D {
            width: 1,
            height: 1,
        },
        ..AREA
    };
    let again = vk::CommandBufferUsageFlags::SIMULTANEOUS_USE;
    t.part(a, CONTINUE | again, || {
        t.draw_in(a, 0, wide);
        t.draw_in(a, 3, corner);
        let (clear, mut rect) = clear::input();
        rect.rect = PART;
        // SAFETY: valid commands.
        unsafe { d.cmd_clear_attachments(a, &[clear], &[rect]) };
        t.draw_in(a, 6, AREA);
    });
    t.part(b, CONTINUE, || t.draw_in(b, 9, PART));

    t.pass_of(&[a, b, a], AREA).unwrap();
    let draws = t.draws().unwrap();
    let numbers = |draws: &[abi::DrawDesc]| -> Vec<_> {
        let number = |d: &abi::DrawDesc| (!d.program.is_null()).then_some((d.first, d.scissor));
        draws.iter().map(number).collect()
    };
    let whole = [0, 0, 17, 3];
    let part = [2, 1, 9, 2];
    let one = [
        Some((0, whole)),
        Some((3, [0, 0, 1, 1])),
        None,
        Some((6, whole)),
    ];
    let mut all = one.to_vec();
    all.push(Some((9, part)));
    all.extend(one);
    assert_eq!(numbers(&draws), all);

    // The area of the pass limits them, and is cleared before all of them.
    t.pass_of(&[a, b], PART).unwrap();
    let draws = t.draws().unwrap();
    let own = [Some((0, part)), None, Some((6, part)), Some((9, part))];
    assert_eq!(numbers(&draws)[0], None);
    assert_eq!(numbers(&draws)[1..], own);

    // What has been recorded again is not what the pass has taken.
    t.part(b, CONTINUE, || t.draw_in(b, 12, AREA));
    assert!(t.draws().is_err());
}

#[test]
fn secondary_command_buffers_stay_on_their_side_of_a_pass() {
    let t = Test::new();
    let (d, cmd) = (&t.app.api, t.app.cmd);
    let part = second(&t.app);
    let none = vk::CommandBufferUsageFlags::empty();
    t.part(part, none, || ());
    assert_eq!(t.pass_of(&[part], AREA), Err(INVALID));
    t.part(part, CONTINUE, || t.draw_in(part, 0, AREA));
    // SAFETY: valid objects. The commands are what is wrong.
    unsafe {
        let outside = t.app.record(|| d.cmd_execute_commands(cmd, &[part]));
        assert_eq!(outside, Err(INVALID));
        let info = vk::CommandBufferInheritanceInfo::default().render_pass(t.app.pass);
        for subpass in [0, 1] {
            let info = info.subpass(subpass);
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(CONTINUE)
                .inheritance_info(&info);
            let result = d.begin_command_buffer(part, &begin);
            assert_eq!(result.is_ok(), subpass == 0, "{subpass}");
        }
        // A copy does not belong there.
        let region = vk::BufferCopy::default().size(4);
        d.cmd_copy_buffer(part, t.buffers[0], t.buffers[1], &[region]);
        assert!(d.end_command_buffer(part).is_err());
    }

    // The state after them is unknown.
    t.part(part, CONTINUE, || t.draw_in(part, 0, AREA));
    let result = t.app.record(|| unsafe {
        let begin = t.app.begin().clear_values(&[COLOR]);
        d.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE);
        t.draw_in(cmd, 0, AREA);
        d.cmd_execute_commands(cmd, &[part]);
        d.cmd_draw(cmd, 3, 1, 0, 0);
        d.cmd_end_render_pass(cmd);
    });
    assert!(result.is_err());
}
