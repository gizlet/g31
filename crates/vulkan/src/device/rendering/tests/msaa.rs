//! Record real render commands against the diagnostic device's CPU-only
//! fixture. Admission checks and access spans are observable without a GPU.
use super::*;
use g31_execution::{Mode, Submit};
use vk::ResolveModeFlags as ResolveMode;

mod depth;

const FOUR: Samples = Samples::TYPE_4;
const ONE: Samples = Samples::TYPE_1;
const ACTIVE: L = L::COLOR_ATTACHMENT_OPTIMAL;
// 17 x 3, stride 128. App's single-sample image occupies [64,448).
const AFTER: u64 = 448;

struct Extra<'a> {
    d: &'a ash::Device,
    image: vk::Image,
    view: vk::ImageView,
}
impl<'a> Extra<'a> {
    fn new(app: &'a App, format: F, samples: Samples, offset: u64) -> Self {
        Self::with_width(app, format, samples, offset, SIZE.width)
    }

    fn with_width(app: &'a App, format: F, samples: Samples, offset: u64, width: u32) -> Self {
        let d = &app.api;
        // SAFETY: the application owns the allocation through this view.
        unsafe {
            let definition = image(format)
                .extent(vk::Extent3D {
                    width,
                    height: SIZE.height,
                    depth: 1,
                })
                .samples(samples)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(U::COLOR_ATTACHMENT);
            let image = d.create_image(&definition, None).unwrap();
            d.bind_image_memory(image, app.memory, offset).unwrap();
            let view = d.create_image_view(&view(image, format), None).unwrap();
            Self { d, image, view }
        }
    }
}
impl Drop for Extra<'_> {
    fn drop(&mut self) {
        // SAFETY: no queued job can execute on this recorder.
        unsafe {
            self.d.destroy_image_view(self.view, None);
            self.d.destroy_image(self.image, None);
        }
    }
}

fn descriptions(format: F) -> [vk::AttachmentDescription; 2] {
    [
        attachment(format)
            .samples(FOUR)
            .store_op(Store::DONT_CARE)
            .final_layout(L::GENERAL),
        attachment(format).load_op(Load::DONT_CARE),
    ]
}

fn pass_handle(
    api: &ash::Device,
    modern: bool,
    a: [vk::AttachmentDescription; 2],
    indices: [u32; 2],
) -> Result<vk::RenderPass> {
    // SAFETY: each pointer in the normalized structures borrows a local
    // array for the duration of its synchronous create call.
    unsafe {
        if modern {
            let attachments = a.map(|v| {
                vk::AttachmentDescription2::default()
                    .format(v.format)
                    .samples(v.samples)
                    .load_op(v.load_op)
                    .store_op(v.store_op)
                    .initial_layout(v.initial_layout)
                    .final_layout(v.final_layout)
            });
            let [color, resolve] = indices.map(|id| {
                [vk::AttachmentReference2::default()
                    .attachment(id)
                    .layout(ACTIVE)]
            });
            let sub = [vk::SubpassDescription2::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&color)
                .resolve_attachments(&resolve)];
            api.create_render_pass2(
                &vk::RenderPassCreateInfo2::default()
                    .attachments(&attachments)
                    .subpasses(&sub),
                None,
            )
        } else {
            let [color, resolve] = indices.map(|id| {
                [vk::AttachmentReference::default()
                    .attachment(id)
                    .layout(ACTIVE)]
            });
            let sub = [vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&color)
                .resolve_attachments(&resolve)];
            api.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&a)
                    .subpasses(&sub),
                None,
            )
        }
    }
}

fn framebuffer(
    api: &ash::Device,
    pass: vk::RenderPass,
    views: &[vk::ImageView],
) -> Result<vk::Framebuffer> {
    let info = vk::FramebufferCreateInfo::default()
        .render_pass(pass)
        .attachments(views)
        .width(SIZE.width)
        .height(SIZE.height)
        .layers(1);
    // SAFETY: all handles belong to the fixture.
    unsafe { api.create_framebuffer(&info, None) }
}

fn stream(app: &App) -> Arc<queue::Buffer> {
    // SAFETY: app's command pool owns this handle.
    unsafe { app.cmd.get().unwrap().stream.clone() }
}

fn check_order(work: &[graphics::Invocation], cleared: bool) {
    assert_eq!(work.len(), 1 + usize::from(cleared));
    let (read, write) = work.last().unwrap().accesses();
    let read = read.unwrap();
    assert_eq!(read.mode, Mode::Read);
    assert_eq!(write.mode, Mode::Write);
    assert_eq!(read.allocation, write.allocation);
    assert_eq!(read.bytes, AFTER..1984);
    assert_eq!(write.bytes, 64..AFTER);
    if cleared {
        let (prior, clear) = work[0].accesses();
        assert!(prior.is_none());
        assert_eq!(clear.mode, Mode::Write);
        assert_eq!(clear.bytes, read.bytes);
        assert_eq!(clear.allocation, read.allocation);
    }
}

#[test]
fn both_pass_apis_resolve_after_clear_for_either_attachment_order() {
    for format in [RGBA, BGRA] {
        let app = App::new(format, true);
        let api = &app.api;
        let source = Extra::new(&app, format, FOUR, AFTER);
        for modern in [false, true] {
            for reversed in [false, true] {
                let mut a = descriptions(format);
                let mut views = [source.view, app.view];
                let mut clears = [COLOR, vk::ClearValue::default()];
                let mut indices = [0, 1];
                if reversed {
                    a.reverse();
                    views.reverse();
                    clears.reverse();
                    indices.reverse();
                }
                let pass = pass_handle(api, modern, a, indices).unwrap();
                assert!(framebuffer(api, pass, &[views[1], views[0]]).is_err());
                let fb = framebuffer(api, pass, &views).unwrap();
                // SAFETY: no submit, and all referenced objects live through recording.
                unsafe {
                    let d = api.handle();
                    assert!(pass_format(d, pass).unwrap() == format);
                    assert!(pass_samples(d, pass).unwrap() == FOUR);
                    let base = app.begin().render_pass(pass).framebuffer(fb);
                    let inline = vk::SubpassContents::INLINE;
                    if reversed {
                        assert!(pass::scope(d, &base.clear_values(&clears[..1]), inline).is_err());
                    }
                    let begin = base.clear_values(&clears);
                    let scope = pass::scope(d, &begin, inline).unwrap();
                    assert_eq!(scope.clear, Some(0xff00_80ff));
                    assert!(scope.final_layout == Some(L::GENERAL));
                    let dest = scope.resolve.as_ref().unwrap();
                    assert!(dest.final_layout == Some(L::TRANSFER_SRC_OPTIMAL));
                    assert!(dest.image.samples == ONE && scope.target.samples == FOUR);
                    app.record(|| {
                        if modern {
                            api.cmd_begin_render_pass2(
                                app.cmd,
                                &begin,
                                &vk::SubpassBeginInfo::default(),
                            );
                            api.cmd_end_render_pass2(app.cmd, &vk::SubpassEndInfo::default());
                        } else {
                            api.cmd_begin_render_pass(app.cmd, &begin, inline);
                            api.cmd_end_render_pass(app.cmd);
                        }
                    })
                    .unwrap();
                    clears.fill(vk::ClearValue::default());
                    let stream = stream(&app);
                    let work = queue::inspect_graphics(&stream).unwrap();
                    check_order(&work, true);
                    api.destroy_framebuffer(fb, None);
                    assert!(queue::inspect_graphics(&stream).is_err());
                    assert!(dest.references.resolve().is_err());
                    check_order(&work, true);
                    api.destroy_render_pass(pass, None);
                }
            }
        }
    }
}

#[test]
fn imageless_resolve_uses_description_indices_and_the_selected_pair_at_each_begin() {
    for format in [RGBA, BGRA] {
        let app = App::configured(format, false, true);
        let api = &app.api;
        let source = Extra::new(&app, format, FOUR, AFTER);
        let other = Extra::new(&app, format, FOUR, 1984);
        let wrong = Extra::new(&app, format, ONE, 3584);
        let formats = [format];
        for reversed in [false, true] {
            let mut descriptions = descriptions(format);
            let mut indices = [0u32, 1];
            let mut specs = [
                imageless::spec(&formats).usage(U::COLOR_ATTACHMENT),
                imageless::spec(&formats),
            ];
            let mut clears = [COLOR, vk::ClearValue::default()];
            if reversed {
                descriptions.reverse();
                indices.reverse();
                specs.reverse();
                clears.reverse();
            }
            let order = |src| {
                if reversed {
                    [app.view, src]
                } else {
                    [src, app.view]
                }
            };
            let creator = pass_handle(api, false, descriptions, indices).unwrap();
            let pass = pass_handle(api, true, descriptions, indices).unwrap();
            let fb = imageless::create(api, creator, &specs).unwrap();
            unsafe {
                api.destroy_render_pass(creator, None);
                let base = app
                    .begin()
                    .render_pass(pass)
                    .framebuffer(fb)
                    .clear_values(&clears);
                let mut swapped = order(source.view);
                swapped.reverse();
                for views in [order(wrong.view), swapped] {
                    let mut selection =
                        vk::RenderPassAttachmentBeginInfo::default().attachments(&views);
                    assert!(
                        pass::scope(
                            api.handle(),
                            &base.push_next(&mut selection),
                            vk::SubpassContents::INLINE
                        )
                        .is_err()
                    );
                }
                let mut views = order(source.view);
                let mut selection =
                    vk::RenderPassAttachmentBeginInfo::default().attachments(&views);
                if reversed {
                    assert!(
                        pass::scope(
                            api.handle(),
                            &base.clear_values(&clears[..1]).push_next(&mut selection),
                            vk::SubpassContents::INLINE
                        )
                        .is_err()
                    );
                }
                let scope = pass::scope(
                    api.handle(),
                    &base.push_next(&mut selection),
                    vk::SubpassContents::INLINE,
                )
                .unwrap();
                assert_eq!(scope.clear, Some(0xff00_80ff));
                assert!(scope.target.samples == FOUR);
                assert!(scope.resolve.as_ref().unwrap().image.samples == ONE);
                app.record(|| {
                    for src in [source.view, other.view] {
                        views = order(src);
                        let mut selection =
                            vk::RenderPassAttachmentBeginInfo::default().attachments(&views);
                        api.cmd_begin_render_pass2(
                            app.cmd,
                            &base.push_next(&mut selection),
                            &vk::SubpassBeginInfo::default(),
                        );
                        api.cmd_end_render_pass2(app.cmd, &vk::SubpassEndInfo::default());
                    }
                })
                .unwrap();
                let work = queue::inspect_graphics(&stream(&app)).unwrap();
                assert_eq!(work.len(), 4);
                check_order(&work[..2], true);
                assert_eq!(work[2].accesses().1.bytes, 1984..3520);
                let (read, write) = work[3].accesses();
                assert_eq!(read.unwrap().bytes, 1984..3520);
                assert_eq!(write.bytes, 64..AFTER);
                api.destroy_render_pass(pass, None);
                assert!(queue::inspect_graphics(&stream(&app)).is_err());
                api.destroy_framebuffer(fb, None);
            }
        }
    }
}

#[test]
fn traditional_resolve_checks_both_slot_indices_formats_samples_and_usages() {
    let app = App::new(RGBA, true);
    let api = &app.api;
    let source = Extra::new(&app, RGBA, FOUR, AFTER);
    let limited = Extra::new(&app, RGBA, ONE, 64);
    let overlaps = Extra::new(&app, RGBA, ONE, 1920); // last 64 bytes of sample 3
    for modern in [false, true] {
        let a = descriptions(RGBA);
        for indices in [[0, 0], [1, 0], [0, 2], [vk::ATTACHMENT_UNUSED, 1]] {
            assert!(pass_handle(api, modern, a, indices).is_err());
        }
        for bad in [
            [a[0].samples(ONE), a[1]],
            [a[0], a[1].samples(FOUR)],
            [a[0], a[1].format(BGRA)],
            [a[0], a[1].load_op(Load::LOAD)],
            [a[0], a[1].final_layout(L::UNDEFINED)],
        ] {
            assert!(pass_handle(api, modern, bad, [0, 1]).is_err());
        }
        let pass = pass_handle(api, modern, a, [0, 1]).unwrap();
        assert!(framebuffer(api, pass, &[source.view]).is_err());
        // The final transfer-source layout needs TRANSFER_SRC on the destination.
        assert!(framebuffer(api, pass, &[source.view, limited.view]).is_err());
        let generic =
            pass_handle(api, modern, [a[0], a[1].final_layout(L::GENERAL)], [0, 1]).unwrap();
        assert!(framebuffer(api, generic, &[source.view, overlaps.view]).is_err());
        let fb = framebuffer(api, generic, &[source.view, limited.view]).unwrap();
        // A compatible pass at begin must independently check layout-derived usage.
        unsafe {
            let begin = app
                .begin()
                .framebuffer(fb)
                .render_pass(pass)
                .clear_values(&[COLOR]);
            assert!(pass::scope(api.handle(), &begin, vk::SubpassContents::INLINE).is_err());
            api.destroy_framebuffer(fb, None);
            api.destroy_render_pass(pass, None);
            api.destroy_render_pass(generic, None);
        }
    }
}

fn rendering<'a>(colors: &'a [vk::RenderingAttachmentInfo<'a>]) -> vk::RenderingInfo<'a> {
    vk::RenderingInfo::default()
        .render_area(AREA)
        .layer_count(1)
        .color_attachments(colors)
}

fn transition(app: &App, image: vk::Image, to: L) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(L::UNDEFINED)
        .new_layout(to)
        .image(image)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .subresource_range(view(image, RGBA).subresource_range);
    // SAFETY: the recording callback keeps this image and array live.
    unsafe {
        app.api.cmd_pipeline_barrier(
            app.cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}

#[test]
fn a_dynamic_load_preserves_all_four_layers_and_resolves_after_the_clear() {
    let app = clear::host(BGRA);
    let source = Extra::new(&app, BGRA, FOUR, AFTER);
    let (a, r) = clear::input();
    let colors = [app
        .dynamic()
        .image_view(source.view)
        .load_op(Load::LOAD)
        .resolve_mode(ResolveMode::AVERAGE)
        .resolve_image_view(app.view)
        .resolve_image_layout(L::GENERAL)];
    // SAFETY: the live views own disjoint ranges of one allocation.
    // Inspection admits the command stream without dispatching to hardware.
    unsafe {
        app.record(|| {
            transition(&app, source.image, L::GENERAL);
            transition(&app, app.image, L::GENERAL);
            app.api.cmd_begin_rendering(app.cmd, &rendering(&colors));
            app.api.cmd_clear_attachments(app.cmd, &[a], &[r]);
            app.api.cmd_end_rendering(app.cmd);
        })
        .unwrap();
        let work = queue::inspect_graphics(&stream(&app)).unwrap();
        assert_eq!(work.len(), 2);
        let (read, write) = work[0].accesses();
        assert!(read.is_none());
        assert_eq!(write.mode, Mode::ReadWrite);
        assert_eq!(write.stage, g31_execution::Stage::ColorOutput);
        assert_eq!(write.bytes, AFTER..1984);
        check_order(&work[1..], false);
    }
}

#[test]
fn both_layout_transitions_publish_only_on_successful_queue_admission() {
    let app = App::new(RGBA, true);
    let api = &app.api;
    let src = Extra::new(&app, RGBA, FOUR, AFTER);
    let mut a = descriptions(RGBA);
    a[0] = a[0].initial_layout(L::GENERAL).load_op(Load::LOAD);
    a[1] = a[1].initial_layout(L::GENERAL).load_op(Load::CLEAR);
    let pass = pass_handle(api, true, a, [0, 1]).unwrap();
    let fb = framebuffer(api, pass, &[src.view, app.view]).unwrap();
    let commands = stream(&app);
    // SAFETY: the unsignaled timeline prevents any hardware operation.
    // Abort the test queue before releasing any referenced handle.
    unsafe {
        let queue = &api.handle().get().unwrap().queue.backend;
        let gate = queue.sync().timeline(0);
        let admit = || {
            queue.submit(
                std::slice::from_ref(&commands),
                Submit {
                    waits: vec![gate.at(1)],
                    ..Default::default()
                },
            )
        };
        let base = app.begin().framebuffer(fb).render_pass(pass);
        let inline = vk::SubpassContents::INLINE;
        assert!(pass::scope(api.handle(), &base.clear_values(&[COLOR]), inline).is_err());
        let begin = base.clear_values(&[COLOR, COLOR]);
        let scope = pass::scope(api.handle(), &begin, inline).unwrap();
        let destination = &scope.resolve.as_ref().unwrap().image;
        let record = |images: &[vk::Image]| {
            app.record(|| {
                for &image in images {
                    transition(&app, image, L::GENERAL);
                }
                api.cmd_begin_render_pass(app.cmd, &begin, inline);
                api.cmd_end_render_pass(app.cmd);
            })
            .unwrap();
        };
        for only in [src.image, app.image] {
            record(&[only]);
            assert!(matches!(admit(), Err(Error::InvalidSync)));
            assert!(*scope.target.layout_at(0).unwrap().lock().unwrap() == L::UNDEFINED);
            assert!(*destination.layout_at(0).unwrap().lock().unwrap() == L::UNDEFINED);
        }
        record(&[src.image, app.image]);
        // LOAD on the multisample image emits no clear. CLEAR on the
        // destination is fully superseded by the resolve.
        check_order(&queue::inspect_graphics(&commands).unwrap(), false);
        let ticket = admit().unwrap();
        assert!(ticket.status().is_none());
        assert!(*scope.target.layout_at(0).unwrap().lock().unwrap() == L::GENERAL);
        assert!(*destination.layout_at(0).unwrap().lock().unwrap() == L::TRANSFER_SRC_OPTIMAL);
        queue.sync().lose();
        assert_eq!(ticket.status(), Some(Err(Error::DeviceLost)));
        api.destroy_framebuffer(fb, None);
        api.destroy_render_pass(pass, None);
    }
}

#[test]
fn dynamic_resolve_checks_samples_layout_extent_and_both_view_lifetimes() {
    let app = App::new(BGRA, true);
    let api = &app.api;
    let source = Extra::new(&app, BGRA, FOUR, AFTER);
    let mismatch = Extra::new(&app, RGBA, ONE, 64);
    let small = Extra::with_width(&app, BGRA, ONE, 64, 16);
    let overlap = Extra::new(&app, BGRA, ONE, 1920);
    let dest = Extra::new(&app, BGRA, ONE, 1984);
    let a = app
        .dynamic()
        .image_view(source.view)
        .resolve_mode(ResolveMode::AVERAGE)
        .resolve_image_view(dest.view)
        .resolve_image_layout(ACTIVE);
    unsafe {
        for invalid in [
            a.resolve_mode(ResolveMode::MIN),
            a.resolve_mode(ResolveMode::SAMPLE_ZERO),
            a.image_view(app.view),
            a.resolve_image_view(vk::ImageView::null()),
            a.resolve_image_view(mismatch.view),
            a.resolve_image_view(small.view),
            a.resolve_image_view(overlap.view),
            a.resolve_image_view(source.view),
            a.resolve_image_layout(L::UNDEFINED),
            a.resolve_image_layout(L::TRANSFER_SRC_OPTIMAL),
        ] {
            assert!(dynamic_scope(app.cmd, &rendering(&[invalid])).is_err());
        }
        let scope = dynamic_scope(app.cmd, &rendering(&[a])).unwrap();
        assert!(scope.initial == Some(L::GENERAL) && scope.final_layout.is_none());
        let end = scope.resolve.as_ref().unwrap();
        assert!(end.initial == Some(ACTIVE) && end.final_layout.is_none());
        app.record(|| {
            api.cmd_begin_rendering(app.cmd, &rendering(&[a]));
            api.cmd_end_rendering(app.cmd);
        })
        .unwrap();
        assert_eq!(stream(&app).state(), queue::State::Executable);
        drop(dest);
        assert!(end.references.resolve().is_err());
        assert_eq!(stream(&app).state(), queue::State::Invalid);
        assert!(scope.capture().resolve().is_ok());
        drop(source);
        assert!(scope.capture().resolve().is_err());
    }
}

#[test]
fn dynamic_resolve_needs_explicit_layouts_and_preserves_load_order() {
    let app = App::new(RGBA, true);
    let source = Extra::new(&app, RGBA, FOUR, AFTER);
    let cmd = stream(&app);
    for load in [Load::LOAD, Load::DONT_CARE, Load::CLEAR] {
        let colors = [app
            .dynamic()
            .image_view(source.view)
            .load_op(load)
            .store_op(Store::DONT_CARE)
            .resolve_mode(ResolveMode::AVERAGE)
            .resolve_image_view(app.view)
            .resolve_image_layout(ACTIVE)];
        for ready in [false, true] {
            // SAFETY: app owns both attachments until after inspection.
            app.record(|| unsafe {
                transition(&app, source.image, L::GENERAL);
                if ready {
                    transition(&app, app.image, ACTIVE);
                }
                app.api.cmd_begin_rendering(app.cmd, &rendering(&colors));
                app.api.cmd_end_rendering(app.cmd);
            })
            .unwrap();
            let observed = queue::inspect_graphics(&cmd);
            if ready {
                check_order(&observed.unwrap(), load != Load::LOAD);
            } else {
                assert!(matches!(observed, Err(Error::InvalidSync)));
            }
        }
    }
}

#[test]
fn dynamic_none_and_four_sample_storage_do_not_require_a_resolve() {
    let app = App::new(RGBA, true);
    let source = Extra::new(&app, RGBA, FOUR, AFTER);
    let api = &app.api;
    // SAFETY: the non-null resolve argument is ignored in NONE mode.
    unsafe {
        for (load, expected) in [
            (Load::LOAD, None),
            (Load::CLEAR, Some(0xff00_80ff)),
            (Load::DONT_CARE, Some(0)),
        ] {
            let a = app
                .dynamic()
                .image_view(source.view)
                .load_op(load)
                .store_op(Store::DONT_CARE)
                .resolve_image_view(source.view)
                .resolve_image_layout(L::UNDEFINED);
            let scope = dynamic_scope(app.cmd, &rendering(&[a])).unwrap();
            assert!(scope.resolve.is_none());
            assert_eq!(scope.clear, expected);
        }
        let pass = create_pass(api, descriptions(RGBA)[0].store_op(Store::STORE), ACTIVE).unwrap();
        let fb = framebuffer(api, pass, &[source.view]).unwrap();
        let begin = app
            .begin()
            .framebuffer(fb)
            .render_pass(pass)
            .clear_values(&[COLOR]);
        let scope = pass::scope(api.handle(), &begin, vk::SubpassContents::INLINE).unwrap();
        assert!(scope.resolve.is_none() && scope.target.samples == FOUR);
        api.destroy_framebuffer(fb, None);
        api.destroy_render_pass(pass, None);
    }
}

#[test]
fn partial_resolve_is_a_color_operation_with_independent_read_and_write_bounds() {
    for format in [RGBA, BGRA] {
        let app = clear::host(format);
        let source = Extra::new(&app, format, FOUR, AFTER);
        let area = vk::Rect2D::default()
            .offset(vk::Offset2D { x: 3, y: 1 })
            .extent(vk::Extent2D {
                width: 13,
                height: 2,
            });
        for load in [Load::LOAD, Load::CLEAR, Load::DONT_CARE] {
            let color = [app
                .dynamic()
                .image_view(source.view)
                .load_op(load)
                .resolve_mode(ResolveMode::AVERAGE)
                .resolve_image_view(app.view)
                .resolve_image_layout(L::GENERAL)];
            // SAFETY: both images are color-only attachments in disjoint ranges.
            // The fixture validates admission without launching work.
            unsafe {
                app.record(|| {
                    transition(&app, source.image, L::GENERAL);
                    transition(&app, app.image, L::GENERAL);
                    app.api
                        .cmd_begin_rendering(app.cmd, &rendering(&color).render_area(area));
                    app.api.cmd_end_rendering(app.cmd);
                })
                .unwrap();
            }
            let jobs = queue::inspect_graphics(&stream(&app)).unwrap();
            assert_eq!(jobs.len(), if load == Load::LOAD { 1 } else { 2 });
            if load != Load::LOAD {
                let (_, clear) = jobs[0].accesses();
                assert_eq!(clear.mode, Mode::ReadWrite);
                assert_eq!(clear.bytes, AFTER..1984);
            }
            let (src, dst) = jobs.last().unwrap().accesses();
            let src = src.unwrap();
            assert_eq!(src.stage, g31_execution::Stage::ColorOutput);
            assert_eq!(dst.stage, g31_execution::Stage::ColorOutput);
            assert_eq!(src.mode, Mode::Read);
            assert_eq!(dst.mode, Mode::Write);
            assert_eq!(src.bytes, AFTER..1984);
            // 64-byte binding offset, 128-byte pitch, x=3, two rows.
            assert_eq!(dst.bytes, 204..384);
        }
    }
}
