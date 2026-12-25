//! CPU-only PFNs exercise real object lifetimes and queue admission.
use super::*;
use g31_execution::{Mode, Stage};

pub(super) fn host(format: F) -> App {
    let api = pipeline::creation::tests::fixture(true, false, |device, _| {
        device.synchronization2 = true;
        device.queue.synchronization2 = true;
    });
    App::with_api(format, api)
}

pub(super) fn input() -> (vk::ClearAttachment, vk::ClearRect) {
    (
        vk::ClearAttachment::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .clear_value(COLOR),
        vk::ClearRect::default().layer_count(1).rect(vk::Rect2D {
            offset: vk::Offset2D { x: 14, y: 2 },
            extent: vk::Extent2D {
                width: 3,
                height: 1,
            },
        }),
    )
}

fn record(app: &App, f: impl FnOnce()) -> Result {
    // SAFETY: all handles live through recording, including rejected calls.
    unsafe {
        app.record(|| {
            app.api.cmd_begin_render_pass(
                app.cmd,
                &app.begin().clear_values(&[COLOR]),
                vk::SubpassContents::INLINE,
            );
            f();
            app.api.cmd_end_render_pass(app.cmd);
        })
    }
}

#[test]
fn late_edge_clears_track_the_full_pitched_target_and_retain_only_admitted_work() {
    for fmt in [RGBA, BGRA] {
        let mut app = host(fmt);
        let (a, r) = input();
        // SAFETY: this is an unsubmitted primary. The framebuffer dies
        // after inspection. The allocation remains live in the snapshot.
        unsafe {
            let cmd = app.cmd.get().unwrap().stream.clone();
            record(&app, || {
                app.api
                    .cmd_clear_attachments(app.cmd, &[a], &[r, r.rect(AREA)]);
                app.api.cmd_clear_attachments(app.cmd, &[a], &[r]);
            })
            .unwrap();
            let held = queue::inspect_graphics(&cmd).unwrap();
            for work in [&held, &queue::inspect_graphics(&cmd).unwrap()] {
                assert_eq!(work.len(), 4); // one deferred load, three rectangles
                for (index, job) in work.iter().enumerate() {
                    let (input, out) = job.accesses();
                    assert!(input.is_none());
                    assert_eq!(
                        out.mode,
                        if index == 0 {
                            Mode::Write
                        } else {
                            Mode::ReadWrite
                        }
                    );
                    assert_eq!(out.stage, Stage::ColorOutput);
                    assert_eq!(out.bytes, 64..448);
                }
            }
            app.api.destroy_framebuffer(app.fb, None);
            app.fb = vk::Framebuffer::null();
            assert!(queue::inspect_graphics(&cmd).is_err());
            assert_eq!(held[3].accesses().1.bytes, 64..448);
        }
    }
}

#[test]
fn malformed_rectangles_invalid_bindings_and_missing_backend_fail_at_recording() {
    let (a, r) = input();
    let old = App::new(RGBA, true);
    let app = host(RGBA);
    // SAFETY: negative tests pass bad values through live PFN handles.
    // Null and oversized inputs must be rejected before dereferencing.
    unsafe {
        let issue = |app: &App| app.api.cmd_clear_attachments(app.cmd, &[a], &[r]);
        assert_eq!(record(&old, || issue(&old)), Err(UNSUPPORTED));
        assert_eq!(app.record(|| issue(&app)), Err(INVALID));
        let raw = app.api.fp_v1_0().cmd_clear_attachments;
        for n in [0, u32::MAX] {
            assert_eq!(
                record(&app, || raw(app.cmd, 1, &a, n, ptr::null())),
                Err(INVALID)
            );
        }
        assert_eq!(
            record(&app, || raw(app.cmd, 1, ptr::null(), 1, &r)),
            Err(INVALID)
        );
        assert_eq!(
            record(&app, || raw(app.cmd, 1, &a, 1, ptr::null())),
            Err(INVALID)
        );
        for bad in [
            a.color_attachment(1),
            a.aspect_mask(vk::ImageAspectFlags::DEPTH),
            a.aspect_mask(vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::STENCIL),
            a.clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [f32::NAN; 4],
                },
            }),
        ] {
            assert!(
                record(&app, || app.api.cmd_clear_attachments(
                    app.cmd,
                    &[bad],
                    &[r]
                ))
                .is_err()
            );
        }
        for bad in [
            r.base_array_layer(1),
            r.layer_count(0),
            r.layer_count(2),
            r.rect(vk::Rect2D {
                offset: vk::Offset2D { x: -1, y: 0 },
                ..AREA
            }),
            r.rect(vk::Rect2D {
                extent: vk::Extent2D {
                    width: 0,
                    height: 1,
                },
                ..r.rect
            }),
            r.rect(vk::Rect2D {
                extent: vk::Extent2D {
                    width: 3,
                    height: 2,
                },
                ..r.rect
            }),
            r.rect(vk::Rect2D {
                extent: vk::Extent2D {
                    width: u32::MAX,
                    height: 1,
                },
                ..r.rect
            }),
        ] {
            assert!(
                record(&app, || app.api.cmd_clear_attachments(
                    app.cmd,
                    &[a],
                    &[r, bad]
                ))
                .is_err()
            );
        }
        record(&app, || issue(&app)).unwrap();
    }
}

#[test]
fn partial_clears_validate_every_rectangle_and_issue_the_load_only_once() {
    let (a, r) = input();
    let area = vk::Rect2D::default()
        .offset(vk::Offset2D { x: 2, y: 1 })
        .extent(vk::Extent2D {
            width: 14,
            height: 2,
        });
    let record_area = |app: &App, rects: &[vk::ClearRect]| {
        // SAFETY: valid borrowed images and handle generations, no submit.
        unsafe {
            app.record(|| {
                app.api.cmd_begin_render_pass(
                    app.cmd,
                    &app.begin().render_area(area).clear_values(&[COLOR]),
                    vk::SubpassContents::INLINE,
                );
                if !rects.is_empty() {
                    app.api.cmd_clear_attachments(app.cmd, &[a], rects);
                }
                app.api.cmd_end_render_pass(app.cmd);
            })
        }
    };
    let old = App::new(RGBA, true);
    assert_eq!(record_area(&old, &[]), Err(UNSUPPORTED));
    for format in [RGBA, BGRA] {
        let app = host(format);
        // SAFETY: the app holds the pool through the final inspection.
        let stream = unsafe { app.cmd.get().unwrap().stream.clone() };
        let good = r.rect(area);
        for bad in [
            r,
            r.rect(area.offset(vk::Offset2D { x: 1, y: 1 })),
            r.rect(area.offset(vk::Offset2D { x: 2, y: 0 })),
        ] {
            assert_eq!(record_area(&app, &[good, bad]), Err(INVALID));
        }
        for rects in [&[][..], &[good][..], &[good, good][..]] {
            record_area(&app, rects).unwrap();
            let recorded = queue::inspect_graphics(&stream).unwrap();
            assert_eq!(recorded.len(), rects.len() + 1);
            for item in recorded {
                let (input, dst) = item.accesses();
                assert!(input.is_none());
                assert_eq!(dst.stage, Stage::ColorOutput);
                assert_eq!(dst.mode, Mode::ReadWrite);
                assert_eq!(dst.bytes, 64..448);
            }
        }
    }
}

#[test]
fn vk_fast_ppsspp_clear_dynamic_state_views_and_barriers() {
    let app = super::subpass::recorder();
    let d = &app.api;
    unsafe {
        // 1. A8B8G8R8_UNORM_PACK32 image + view (PPSSPP Null texture).
        let null_img = d
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(F::A8B8G8R8_UNORM_PACK32)
                    .extent(vk::Extent3D {
                        width: 8,
                        height: 8,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(U::TRANSFER_DST | U::SAMPLED),
                None,
            )
            .unwrap();
        let req = d.get_image_memory_requirements(null_img);
        assert!(req.size <= 1024);
        d.bind_image_memory(null_img, app.memory, 1024).unwrap();
        let null_view = d
            .create_image_view(&view(null_img, F::A8B8G8R8_UNORM_PACK32), None)
            .unwrap();

        // 2. D24_UNORM_S8_UINT image + TYPE_2D and TYPE_2D_ARRAY views (PPSSPP texAllLayersView).
        let depth_img = d
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(F::D24_UNORM_S8_UINT)
                    .extent(vk::Extent3D {
                        width: SIZE.width,
                        height: SIZE.height,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(
                        U::DEPTH_STENCIL_ATTACHMENT
                            | U::SAMPLED
                            | U::TRANSFER_SRC
                            | U::TRANSFER_DST,
                    ),
                None,
            )
            .unwrap();
        let dreq = d.get_image_memory_requirements(depth_img);
        assert!(dreq.size <= 2048);
        d.bind_image_memory(depth_img, app.memory, 2048).unwrap();
        let ds_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
            .level_count(1)
            .layer_count(1);
        let depth_view = d
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(depth_img)
                    .format(F::D24_UNORM_S8_UINT)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .subresource_range(ds_range),
                None,
            )
            .unwrap();
        let depth_array_view = d
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(depth_img)
                    .format(F::D24_UNORM_S8_UINT)
                    .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::DEPTH)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )
            .unwrap();

        // 3. Render pass with BOTTOM_OF_PIPE + MEMORY_READ dependency + D24S8 attachment.
        let atts = [
            attachment(RGBA),
            vk::AttachmentDescription::default()
                .format(F::D24_UNORM_S8_UINT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(Load::LOAD)
                .store_op(Store::STORE)
                .stencil_load_op(Load::CLEAR)
                .stencil_store_op(Store::STORE)
                .initial_layout(L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .final_layout(L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color_ref = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(L::COLOR_ATTACHMENT_OPTIMAL)];
        let depth_ref = vk::AttachmentReference::default()
            .attachment(1)
            .layout(L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref)];
        let dep = [
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(vk::PipelineStageFlags::BOTTOM_OF_PIPE)
                .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                )
                .dependency_flags(vk::DependencyFlags::BY_REGION),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                )
                .dst_stage_mask(vk::PipelineStageFlags::BOTTOM_OF_PIPE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .dependency_flags(vk::DependencyFlags::BY_REGION),
        ];
        let rp = d
            .create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&atts)
                    .subpasses(&subpass)
                    .dependencies(&dep),
                None,
            )
            .unwrap();
        let fb_views = [app.view, depth_view];
        let fb = d
            .create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(rp)
                    .attachments(&fb_views)
                    .width(SIZE.width)
                    .height(SIZE.height)
                    .layers(1),
                None,
            )
            .unwrap();

        // 4. Record dynamic blend/stencil setters + combined color/depth/stencil clear.
        let clear_vals = [
            COLOR,
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
        ];
        let begin = vk::RenderPassBeginInfo::default()
            .render_pass(rp)
            .framebuffer(fb)
            .render_area(AREA)
            .clear_values(&clear_vals);
        let clear_atts = [
            vk::ClearAttachment::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .color_attachment(0)
                .clear_value(COLOR),
            vk::ClearAttachment::default()
                .aspect_mask(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: 0.75,
                        stencil: 0x3A,
                    },
                }),
        ];
        let clear_rect = [vk::ClearRect::default().layer_count(1).rect(AREA)];
        let barrier = [vk::ImageMemoryBarrier::default()
            .old_layout(L::UNDEFINED)
            .new_layout(L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .image(depth_img)
            .subresource_range(ds_range)
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)];
        app.record(|| {
            d.cmd_pipeline_barrier(
                app.cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barrier,
            );
            d.cmd_begin_render_pass(app.cmd, &begin, vk::SubpassContents::INLINE);
            d.cmd_set_blend_constants(app.cmd, &[0.25, 0.5, 0.75, 1.0]);
            d.cmd_set_stencil_compare_mask(app.cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0xFF);
            d.cmd_set_stencil_write_mask(app.cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0x7F);
            d.cmd_set_stencil_reference(app.cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0x42);
            d.cmd_clear_attachments(app.cmd, &clear_atts, &clear_rect);
            d.cmd_end_render_pass(app.cmd);
        })
        .unwrap();
        let stream = &app.cmd.get().unwrap().stream;
        let passes = queue::inspect_vk_passes(stream).unwrap();
        assert_eq!(passes.len(), 1);
        passes[0]
            .with_pass_desc(0, |pass, _| {
                assert_eq!(pass.draw_count, 1);
                let draw = &*pass.draws;
                assert!(draw.program.is_null());
                assert_eq!(draw.topology, graphics::vk_fast::INLINE_CLEAR_TOPOLOGY);
                assert_eq!(draw.depth_write, 1);
                assert_eq!(draw.depth_range[0], 0.75);
                assert_eq!(draw.stencil_test, 1);
                assert_eq!(draw.stencil.reference, 0x3A);
                assert_eq!(draw.blend_count, 1);
                Ok(())
            })
            .unwrap();

        d.destroy_framebuffer(fb, None);
        d.destroy_render_pass(rp, None);
        d.destroy_image_view(depth_array_view, None);
        d.destroy_image_view(depth_view, None);
        d.destroy_image(depth_img, None);
        d.destroy_image_view(null_view, None);
        d.destroy_image(null_img, None);
    }
}
