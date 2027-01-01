//! Clears of an image in front of passes that load it, from the commands to the
//! core.
use super::queries::Test;
use super::*;
use g31_abi::vk::{LOAD_OP_CLEAR as CLEAR, LOAD_OP_LOAD as LOAD};

/// An image that a pass loads. Two buffers have vertices: one that lies in the
/// image, and one behind it.
struct Loaded {
    test: Test,
    image: vk::Image,
    view: vk::ImageView,
    pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    within: vk::Buffer,
}

impl Loaded {
    const AT: u64 = 1024;

    fn new() -> Self {
        let test = Test::new();
        let d = &test.app.api;
        // SAFETY: valid descriptions of objects that live in this memory.
        unsafe {
            let info = image(RGBA).usage(U::COLOR_ATTACHMENT | U::TRANSFER_DST);
            let image = d.create_image(&info, None).unwrap();
            d.bind_image_memory(image, test.app.memory, Self::AT)
                .unwrap();
            let view = d.create_image_view(&view(image, RGBA), None).unwrap();
            let active = L::COLOR_ATTACHMENT_OPTIMAL;
            let loads = attachment(RGBA).load_op(Load::LOAD).initial_layout(active);
            let pass = create_pass(d, loads.final_layout(active), active).unwrap();
            let views = [view];
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(pass)
                .attachments(&views)
                .width(SIZE.width)
                .height(SIZE.height)
                .layers(1);
            let framebuffer = d.create_framebuffer(&info, None).unwrap();
            let info = vk::BufferCreateInfo::default()
                .size(256)
                .usage(vk::BufferUsageFlags::VERTEX_BUFFER);
            let within = d.create_buffer(&info, None).unwrap();
            d.bind_buffer_memory(within, test.app.memory, Self::AT)
                .unwrap();
            Self {
                test,
                image,
                view,
                pass,
                framebuffer,
                within,
            }
        }
    }

    fn clear(&self, red: u8) {
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let color = vk::ClearColorValue {
            float32: [f32::from(red) / 255.0, 0.0, 0.0, 1.0],
        };
        let app = &self.test.app;
        // SAFETY: the image is there while the test runs.
        unsafe {
            app.api.cmd_clear_color_image(
                app.cmd,
                self.image,
                L::TRANSFER_DST_OPTIMAL,
                &color,
                &[range],
            );
        }
    }

    fn draw(&self, vertices: vk::Buffer) {
        let begin = vk::RenderPassBeginInfo::default()
            .framebuffer(self.framebuffer)
            .render_pass(self.pass)
            .render_area(AREA);
        self.test.pass_of(&begin, vertices, |draw| draw(3));
    }

    /// How the passes of a submission start.
    fn starts(&self, record: impl FnOnce()) -> Vec<(u32, [u32; 4])> {
        self.test.app.record(record).unwrap();
        self.test.submit();
        // SAFETY: the queue belongs to this test.
        unsafe { self.test.app.api.device_wait_idle().unwrap() };
        std::mem::take(&mut *self.test.core.starts.lock().unwrap())
    }
}

impl Drop for Loaded {
    fn drop(&mut self) {
        let d = &self.test.app.api;
        // SAFETY: nothing is on its way any more.
        unsafe {
            d.device_wait_idle().unwrap();
            d.destroy_buffer(self.within, None);
            d.destroy_framebuffer(self.framebuffer, None);
            d.destroy_render_pass(self.pass, None);
            d.destroy_image_view(self.view, None);
            d.destroy_image(self.image, None);
        }
    }
}

fn red(red: u8) -> [u32; 4] {
    [f32::from(red) / 255.0, 0.0, 0.0, 1.0].map(f32::to_bits)
}

#[test]
fn a_pass_that_loads_an_image_starts_with_the_last_clear_in_front_of_it() {
    let loaded = Loaded::new();
    let outside = loaded.test.buffer;
    let starts = loaded.starts(|| {
        loaded.clear(10);
        loaded.clear(20);
        loaded.draw(outside);
        loaded.draw(outside);
        loaded.clear(30);
    });
    assert_eq!(starts.len(), 4);
    // The first clear is a pass of its own, as the next one goes to its place.
    assert_eq!(starts[..2], [(CLEAR, red(10)), (CLEAR, red(20))]);
    assert_eq!(starts[2].0, LOAD);
    assert_eq!(starts[3], (CLEAR, red(30)));
}

#[test]
fn a_clear_stays_in_front_of_what_reads_its_image() {
    let loaded = Loaded::new();
    let outside = loaded.test.buffer;
    let starts = loaded.starts(|| {
        loaded.clear(10);
        loaded.draw(loaded.within);
        // Something else between the clear and the pass.
        loaded.clear(20);
        let app = &loaded.test.app;
        // SAFETY: the words lie in the buffer.
        unsafe { app.api.cmd_fill_buffer(app.cmd, outside, 0, 64, 0) };
        loaded.draw(outside);
        // A pass that begins with its own clear does not load the other image.
        loaded.clear(30);
        loaded.test.pass(|draw| draw(3));
    });
    let loads: Vec<_> = starts.iter().map(|start| start.0).collect();
    assert_eq!(loads, [CLEAR, LOAD, CLEAR, LOAD, CLEAR, CLEAR]);
    let colors = [0, 2, 4].map(|n| starts[n].1);
    assert_eq!(colors, [10, 20, 30].map(red));
    assert_eq!(starts[5].1, clear_words(COLOR));
}
