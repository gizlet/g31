//! No render device. Exercise the public handle and command APIs, and
//! inspect captured state without ever sending a graphics job to hardware.
use super::*;
use vk::ImageLayout as L;
mod clear;
mod depth_only;
mod imageless;
mod layers;
mod msaa;
mod queries;
mod repeats;
mod secondary;
mod starts;
mod subpass;
mod transfers;

const SIZE: vk::Extent2D = vk::Extent2D {
    width: 17,
    height: 3,
};
const AREA: vk::Rect2D = vk::Rect2D {
    offset: vk::Offset2D { x: 0, y: 0 },
    extent: SIZE,
};
const COLOR: vk::ClearValue = vk::ClearValue {
    color: vk::ClearColorValue {
        float32: [1., 0.5, -1., 1.],
    },
};
const RGBA: F = F::R8G8B8A8_UNORM;
const BGRA: F = F::B8G8R8A8_UNORM;

fn device(dynamic: bool, sync2: bool, imageless: bool) -> ash::Device {
    // SAFETY: same CPU-only backend and core table as the device tests.
    unsafe {
        let api = g31_abi::resolve(
            g31_core::g31_get_api_v1,
            g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
        )
        .unwrap();
        let mut logical = Logical::new(queue::host_fixture(), &*(api.compute)(), false, false);
        logical.max_buffer_size = 4096;
        logical.dynamic_rendering = dynamic;
        logical.imageless = imageless;
        logical.synchronization2 = sync2;
        logical.queue.synchronization2 = sync2;
        let d = vk::Device::new_handle(
            logical,
            Allocator::default(),
            vk::SystemAllocationScope::DEVICE,
        )
        .unwrap();
        ash::Device::load_with(
            |name| proc_addr(d, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            d,
        )
    }
}

fn image(format: F) -> vk::ImageCreateInfo<'static> {
    vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: SIZE.width,
            height: SIZE.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::LINEAR)
        .usage(U::COLOR_ATTACHMENT | U::TRANSFER_SRC)
}

fn view(image: vk::Image, format: F) -> vk::ImageViewCreateInfo<'static> {
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(vk::REMAINING_MIP_LEVELS)
        .layer_count(vk::REMAINING_ARRAY_LAYERS);
    vk::ImageViewCreateInfo::default()
        .image(image)
        .format(format)
        .view_type(vk::ImageViewType::TYPE_2D)
        .subresource_range(range)
}

fn attachment(format: F) -> vk::AttachmentDescription {
    vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(Load::CLEAR)
        .store_op(Store::STORE)
        .initial_layout(L::UNDEFINED)
        .final_layout(L::TRANSFER_SRC_OPTIMAL)
}

unsafe fn create_pass(
    api: &ash::Device,
    a: vk::AttachmentDescription,
    layout: L,
) -> Result<vk::RenderPass> {
    let colors = [vk::AttachmentReference::default()
        .attachment(0)
        .layout(layout)];
    let sub = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(&colors)];
    let attachments = [a];
    let info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&sub);
    unsafe { api.create_render_pass(&info, None) }
}

struct App {
    api: ash::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    pass: vk::RenderPass,
    fb: vk::Framebuffer,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
}
impl App {
    fn new(format: F, enabled: bool) -> Self {
        Self::configured(format, enabled, false)
    }
    fn configured(format: F, enabled: bool, imageless: bool) -> Self {
        let api = device(enabled, enabled, imageless);
        Self::with_api(format, api)
    }
    fn with_api(format: F, api: ash::Device) -> Self {
        Self::with_memory(format, api, memory::fixture(4096))
    }
    fn with_memory(format: F, api: ash::Device, memory: vk::DeviceMemory) -> Self {
        // SAFETY: all input arrays are valid for the corresponding API call.
        unsafe {
            let image = api.create_image(&image(format), None).unwrap();
            api.bind_image_memory(image, memory, 64).unwrap();
            let view = api.create_image_view(&view(image, format), None).unwrap();
            let pass = create_pass(&api, attachment(format), L::COLOR_ATTACHMENT_OPTIMAL).unwrap();
            let attachments = [view];
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(pass)
                .attachments(&attachments)
                .width(SIZE.width)
                .height(SIZE.height)
                .layers(1);
            let fb = api.create_framebuffer(&info, None).unwrap();
            let pool = api
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            let cmd = api
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            Self {
                api,
                image,
                memory,
                view,
                pass,
                fb,
                pool,
                cmd,
            }
        }
    }
    fn begin(&self) -> vk::RenderPassBeginInfo<'_> {
        vk::RenderPassBeginInfo::default()
            .framebuffer(self.fb)
            .render_pass(self.pass)
            .render_area(AREA)
    }
    fn dynamic(&self) -> vk::RenderingAttachmentInfo<'static> {
        vk::RenderingAttachmentInfo::default()
            .image_view(self.view)
            .image_layout(L::GENERAL)
            .load_op(Load::CLEAR)
            .store_op(Store::STORE)
            .clear_value(COLOR)
    }
    fn record(&self, encode: impl FnOnce()) -> Result {
        unsafe {
            self.api
                .begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default())?;
            encode();
            self.api.end_command_buffer(self.cmd)
        }
    }
}
impl Drop for App {
    fn drop(&mut self) {
        unsafe {
            self.api.destroy_command_pool(self.pool, None);
            self.api.destroy_framebuffer(self.fb, None);
            self.api.destroy_render_pass(self.pass, None);
            self.api.destroy_image_view(self.view, None);
            self.api.destroy_image(self.image, None);
            self.api.free_memory(self.memory, None);
            self.api.destroy_device(None);
        }
    }
}

#[test]
fn views_must_be_bound_single_layer_identity_color_targets_on_their_device() {
    let app = App::new(RGBA, true);
    let api = &app.api;
    unsafe {
        let unbound = api.create_image(&image(RGBA), None).unwrap();
        assert!(api.create_image_view(&view(unbound, RGBA), None).is_err());
        api.destroy_image(unbound, None);
        let other = device(false, false, false);
        let base = view(app.image, RGBA);
        assert!(other.create_image_view(&base, None).is_err());
        other.destroy_device(None);
        for invalid in [
            base.format(BGRA),
            base.format(F::R8G8B8A8_UINT),
            base.view_type(vk::ImageViewType::TYPE_2D_ARRAY),
            base.components(vk::ComponentMapping::default().r(vk::ComponentSwizzle::B)),
            base.subresource_range(base.subresource_range.level_count(2)),
            base.subresource_range(base.subresource_range.base_array_layer(1)),
            base.subresource_range(
                base.subresource_range
                    .aspect_mask(vk::ImageAspectFlags::DEPTH),
            ),
        ] {
            assert!(api.create_image_view(&invalid, None).is_err());
        }
        let ids = [app.view];
        let base = vk::FramebufferCreateInfo::default()
            .attachments(&ids)
            .render_pass(app.pass)
            .width(SIZE.width)
            .height(SIZE.height)
            .layers(1);
        assert!(api.create_framebuffer(&base.layers(2), None).is_err());
        assert!(api.create_framebuffer(&base.width(16), None).is_err());
    }
}

#[test]
fn classic_and_dynamic_copy_the_same_logical_clear_and_partial_area() {
    for format in [RGBA, BGRA] {
        let app = App::new(format, true);
        let d = app.api.handle();
        let small = vk::Rect2D {
            extent: vk::Extent2D { width: 16, ..SIZE },
            ..AREA
        };
        unsafe {
            let mut words = [COLOR];
            let classic = app.begin().clear_values(&words);
            let scope = pass::scope(d, &classic, vk::SubpassContents::INLINE).unwrap();
            assert!(
                pass::scope(d, &classic.render_area(small), vk::SubpassContents::INLINE)
                    .unwrap()
                    .area
                    == [0, 0, 16, SIZE.height]
            );
            assert!(pass::scope(d, &app.begin(), vk::SubpassContents::INLINE).is_err());
            words[0] = vk::ClearValue::default();
            let mut colors = [app.dynamic()];
            let info = vk::RenderingInfo::default()
                .layer_count(1)
                .render_area(AREA)
                .color_attachments(&colors);
            let dynamic = dynamic_scope(app.cmd, &info).unwrap();
            let absent = vk::RenderingAttachmentInfo::default();
            assert!(
                dynamic_scope(
                    app.cmd,
                    &info.depth_attachment(&absent).stencil_attachment(&absent)
                )
                .is_ok()
            );
            assert!(dynamic_scope(app.cmd, &info.depth_attachment(&colors[0])).is_err());
            assert_eq!(
                dynamic_scope(app.cmd, &info.render_area(small))
                    .unwrap()
                    .area,
                [0, 0, 16, SIZE.height]
            );
            for bad in [
                small.offset(vk::Offset2D { x: -1, y: 0 }),
                small.offset(vk::Offset2D { x: 2, y: 0 }),
                small.extent(vk::Extent2D {
                    width: 0,
                    height: 1,
                }),
                small.extent(vk::Extent2D {
                    width: u32::MAX,
                    height: 1,
                }),
            ] {
                assert!(dynamic_scope(app.cmd, &info.render_area(bad)).is_err());
                let values = [COLOR];
                assert!(
                    pass::scope(
                        d,
                        &app.begin().render_area(bad).clear_values(&values),
                        vk::SubpassContents::INLINE
                    )
                    .is_err()
                );
            }
            assert!(dynamic_scope(app.cmd, &info.layer_count(2)).is_err());
            colors[0].clear_value = words[0];
            assert_eq!(clear_word(colors[0].clear_value), 0);
            assert_eq!(dynamic.clear, Some(u32::from_le_bytes([255, 128, 0, 255])));
            assert_eq!(scope.clear, dynamic.clear);
            assert!(Arc::ptr_eq(
                dynamic.image().unwrap(),
                scope.image().unwrap()
            ));
            assert_eq!(
                (
                    scope.image().unwrap().backing.offset,
                    scope.image().unwrap().stride
                ),
                (64, 128)
            );
            let resolves = |scope: &Scope| scope.capture().unwrap().resolve().is_ok();
            assert!(resolves(&scope) && resolves(&dynamic));
            for invalid in [
                app.dynamic().load_op(Load::from_raw(-1)),
                app.dynamic().store_op(Store::from_raw(-1)),
                app.dynamic().resolve_mode(vk::ResolveModeFlags::AVERAGE),
            ] {
                let colors = [invalid];
                let info = vk::RenderingInfo::default()
                    .layer_count(1)
                    .render_area(AREA)
                    .color_attachments(&colors);
                assert!(dynamic_scope(app.cmd, &info).is_err());
            }
        }
    }
}

#[test]
fn render_pass_two_accepts_a_compatible_framebuffer_and_loads_without_clear_values() {
    let app = App::new(RGBA, true);
    unsafe {
        let attachments = [vk::AttachmentDescription2::default()
            .format(RGBA)
            .samples(vk::SampleCountFlags::TYPE_1)
            .initial_layout(L::GENERAL)
            .final_layout(L::GENERAL)
            .load_op(Load::LOAD)
            .store_op(Store::STORE)];
        let colors = [vk::AttachmentReference2::default()
            .attachment(0)
            .layout(L::ATTACHMENT_OPTIMAL)];
        let sub = [vk::SubpassDescription2::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&colors)];
        let info = vk::RenderPassCreateInfo2::default()
            .attachments(&attachments)
            .subpasses(&sub);
        let pass = app.api.create_render_pass2(&info, None).unwrap();
        assert!(pass_format(app.api.handle(), pass).unwrap() == RGBA);
        let begin = app.begin().render_pass(pass);
        let scope = pass::scope(app.api.handle(), &begin, vk::SubpassContents::INLINE).unwrap();
        assert_eq!(scope.clear, None);
        app.record(|| {
            app.api
                .cmd_begin_render_pass2(app.cmd, &begin, &vk::SubpassBeginInfo::default());
            app.api
                .cmd_end_render_pass2(app.cmd, &vk::SubpassEndInfo::default());
        })
        .unwrap();
        let target = scope.capture().unwrap();
        app.api.destroy_render_pass(pass, None);
        assert!(target.resolve().is_err());
    }
}

#[test]
fn empty_load_passes_do_not_hide_dead_views() {
    let mut app = App::new(RGBA, true);
    let api = &app.api;
    // No CLEAR or draw is present. Exercise queue admission and retirement
    // through the real PFNs, including the retained empty-scope reference.
    unsafe {
        let q = api.get_device_queue(0, 0);
        let buffers = [app.cmd];
        let submits = [vk::SubmitInfo::default().command_buffers(&buffers)];
        let submit = || api.queue_submit(q, &submits, vk::Fence::null());
        let colors = [app.dynamic().load_op(Load::LOAD)];
        let info = vk::RenderingInfo::default()
            .layer_count(1)
            .render_area(AREA)
            .color_attachments(&colors);
        let dynamic = || {
            api.cmd_begin_rendering(app.cmd, &info);
            api.cmd_end_rendering(app.cmd);
        };
        // It does not matter that nothing has given the image its layout.
        app.record(dynamic).unwrap();
        submit().unwrap();
        api.queue_wait_idle(q).unwrap();
        let load = attachment(RGBA)
            .load_op(Load::LOAD)
            .initial_layout(L::GENERAL);
        let load = create_pass(api, load, L::COLOR_ATTACHMENT_OPTIMAL).unwrap();
        app.record(|| {
            let begin = app.begin().render_pass(load);
            api.cmd_begin_render_pass(app.cmd, &begin, vk::SubpassContents::INLINE);
            api.cmd_end_render_pass(app.cmd);
        })
        .unwrap();
        submit().unwrap();
        api.queue_wait_idle(q).unwrap();
        api.destroy_render_pass(load, None);
        assert_eq!(submit(), Err(INVALID));

        app.record(dynamic).unwrap();
        api.destroy_framebuffer(app.fb, None);
        app.fb = vk::Framebuffer::null();
        api.destroy_image_view(app.view, None);
        app.view = vk::ImageView::null();
        assert_eq!(submit(), Err(INVALID));
    }
}

#[test]
fn feature_flags_pairing_and_ended_object_lifetimes_are_enforced() {
    let mut app = App::new(RGBA, false);
    let api = &app.api;
    unsafe {
        let colors = [app.dynamic()];
        let info = vk::RenderingInfo::default()
            .layer_count(1)
            .render_area(AREA)
            .color_attachments(&colors);
        assert_eq!(
            app.record(|| api.cmd_begin_rendering(app.cmd, &info)),
            Err(UNSUPPORTED)
        );
        assert!(
            create_pass(
                api,
                attachment(RGBA).samples(vk::SampleCountFlags::TYPE_2),
                L::GENERAL
            )
            .is_err()
        );
        let words = [COLOR];
        let classic = app.begin().clear_values(&words);
        assert!(
            app.record(|| api.cmd_begin_render_pass(
                app.cmd,
                &classic,
                vk::SubpassContents::INLINE
            ))
            .is_err()
        );
        assert!(
            app.record(|| {
                api.cmd_begin_render_pass(app.cmd, &classic, vk::SubpassContents::INLINE);
                api.cmd_end_rendering(app.cmd);
            })
            .is_err()
        );
        let target = pass::scope(api.handle(), &classic, vk::SubpassContents::INLINE)
            .unwrap()
            .capture()
            .unwrap();
        api.destroy_framebuffer(app.fb, None);
        app.fb = vk::Framebuffer::null();
        assert!(target.resolve().is_err());
    }
    let mut app = App::new(BGRA, true);
    unsafe {
        let colors = [app.dynamic().load_op(Load::LOAD)];
        let info = vk::RenderingInfo::default()
            .layer_count(1)
            .render_area(AREA)
            .color_attachments(&colors);
        let scope = dynamic_scope(app.cmd, &info).unwrap();
        assert_eq!(scope.clear, None);
        app.record(|| {
            app.api.cmd_begin_rendering(app.cmd, &info);
            app.api.cmd_end_rendering(app.cmd);
        })
        .unwrap();
        let target = scope.capture().unwrap();
        app.api.destroy_image_view(app.view, None);
        app.view = vk::ImageView::null();
        assert!(target.resolve().is_err());
    }
}

#[test]
fn a_clear_color_can_have_any_number() {
    let float32 = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5];
    let color = vk::ClearColorValue { float32 };
    let word = clear_word(vk::ClearValue { color });
    assert_eq!(word.to_le_bytes(), [0, 255, 0, 128]);
}
