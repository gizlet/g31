//! The host fixture records through real PFNs and inspects the immutable
//! submission snapshot. No fictitious attachment or render fd is supplied.
use super::*;
use vk::{
    FramebufferAttachmentImageInfo as Slot, FramebufferAttachmentsCreateInfo as Metadata,
    RenderPassAttachmentBeginInfo as Selection,
};

fn base<'a>(pass: vk::RenderPass, count: u32) -> vk::FramebufferCreateInfo<'a> {
    vk::FramebufferCreateInfo::default()
        .flags(vk::FramebufferCreateFlags::IMAGELESS)
        .render_pass(pass)
        .attachment_count(count)
        .width(SIZE.width)
        .height(SIZE.height)
        .layers(1)
}
pub(super) fn spec(formats: &[F]) -> Slot<'_> {
    Slot::default()
        .width(SIZE.width)
        .height(SIZE.height)
        .layer_count(1)
        .usage(U::COLOR_ATTACHMENT | U::TRANSFER_SRC)
        .view_formats(formats)
}

pub(super) fn create(
    api: &ash::Device,
    pass: vk::RenderPass,
    slots: &[Slot<'_>],
) -> Result<vk::Framebuffer> {
    let mut metadata = Metadata::default().attachment_image_infos(slots);
    // SAFETY: Borrowed creation arrays last through vkCreateFramebuffer.
    unsafe {
        api.create_framebuffer(
            &base(pass, slots.len() as u32).push_next(&mut metadata),
            None,
        )
    }
}

fn selected(app: &App, fb: vk::Framebuffer, views: &[vk::ImageView]) -> Result<Scope> {
    let mut selection = Selection::default().attachments(views);
    let begin = app
        .begin()
        .framebuffer(fb)
        .clear_values(&[COLOR])
        .push_next(&mut selection);
    unsafe { pass::scope(app.api.handle(), &begin, vk::SubpassContents::INLINE) }
}

#[test]
fn creation_uses_only_enabled_owned_metadata_for_the_active_slots() {
    let slot = spec(&[RGBA]);
    let disabled = App::new(RGBA, true);
    assert!(matches!(
        create(&disabled.api, disabled.pass, &[slot]),
        Err(UNSUPPORTED)
    ));
    let app = App::configured(RGBA, false, true);
    let api = &app.api;
    unsafe {
        assert!(api.create_framebuffer(&base(app.pass, 1), None).is_err());
        let slots = [slot];
        let mut meta = Metadata::default().attachment_image_infos(&slots);
        let mut duplicate = meta;
        let info = base(app.pass, 1)
            .push_next(&mut meta)
            .push_next(&mut duplicate);
        assert!(api.create_framebuffer(&info, None).is_err());
        for n in [0, 1, 2] {
            let mut empty = Metadata::default();
            assert!(
                api.create_framebuffer(&base(app.pass, n).push_next(&mut empty), None)
                    .is_err()
            );
        }
        let mut bad = Metadata {
            attachment_image_info_count: 1,
            ..Metadata::default()
        };
        assert!(
            api.create_framebuffer(&base(app.pass, 1).push_next(&mut bad), None)
                .is_err()
        );
        let entries = [slot, slot];
        let mut pair = Metadata::default().attachment_image_infos(&entries);
        assert!(
            api.create_framebuffer(&base(app.pass, 1).push_next(&mut pair), None)
                .is_err()
        );
        for invalid in [
            slot.width(0),
            slot.width(SIZE.width - 1),
            slot.width(SIZE.width + 1),
            slot.height(0),
            slot.height(SIZE.height - 1),
            slot.height(SIZE.height + 1),
            slot.layer_count(0),
            slot.layer_count(2),
            slot.usage(U::TRANSFER_SRC),
            slot.flags(vk::ImageCreateFlags::MUTABLE_FORMAT),
            spec(&[]),
            spec(&[BGRA]),
            spec(&[F::UNDEFINED, RGBA]),
            Slot {
                s_type: vk::StructureType::IMAGE_CREATE_INFO,
                ..slot
            },
            Slot {
                p_view_formats: ptr::null(),
                ..slot
            },
            Slot {
                p_next: ptr::from_ref(&bad).cast(),
                ..slot
            },
        ] {
            assert!(create(api, app.pass, &[invalid]).is_err());
        }
        assert!(create(api, disabled.pass, &[slot]).is_err());
        // A non-null pAttachments array is ignored in IMAGELESS mode.
        let ignored = [vk::ImageView::null()];
        let mut formats = [RGBA];
        let mut slots = [spec(&formats)];
        let fb = {
            let mut meta = Metadata::default().attachment_image_infos(&slots);
            let info = base(app.pass, 1).attachments(&ignored).push_next(&mut meta);
            api.create_framebuffer(&info, None).unwrap()
        };
        slots[0].usage = U::TRANSFER_SRC;
        let _ = std::hint::black_box(slots);
        formats[0] = BGRA;
        std::hint::black_box(formats);
        assert!(selected(&app, fb, &[app.view]).is_ok());
        api.destroy_framebuffer(fb, None);
    }
}

#[test]
fn selection_is_required_per_begin_and_checks_the_inherited_usage_and_format_list() {
    let app = App::configured(RGBA, false, true);
    let foreign = App::configured(RGBA, false, true);
    let api = &app.api;
    let make = |slot| create(api, app.pass, &[slot]).unwrap();
    let fb = make(spec(&[RGBA]));
    let extra = make(spec(&[BGRA, RGBA]));
    let more = make(spec(&[RGBA]).usage(U::TRANSFER_DST | U::TRANSFER_SRC | U::COLOR_ATTACHMENT));
    unsafe {
        let check = |begin: &vk::RenderPassBeginInfo<'_>| {
            pass::scope(api.handle(), begin, vk::SubpassContents::INLINE)
        };
        let info = app.begin().framebuffer(fb).clear_values(&[COLOR]);
        assert!(check(&info).is_err());
        for views in [
            &[][..],
            &[app.view, app.view],
            &[vk::ImageView::null()],
            &[foreign.view],
        ] {
            assert!(selected(&app, fb, views).is_err());
        }
        let ids = [app.view];
        let mut a = Selection::default().attachments(&ids);
        let mut b = a;
        assert!(check(&info.push_next(&mut a).push_next(&mut b)).is_err());
        let mut absent = Selection {
            attachment_count: 1,
            ..Selection::default()
        };
        assert!(check(&info.push_next(&mut absent)).is_err());
        assert!(selected(&app, app.fb, &[]).is_ok());
        assert!(selected(&app, app.fb, &ids).is_err());
        assert!(selected(&app, more, &ids).is_err());
        assert!(selected(&app, extra, &ids).is_ok());
        // An actual explicit list must agree in both count and members.
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&[RGBA]);
        let supplied = api
            .create_image(&image(RGBA).push_next(&mut list), None)
            .unwrap();
        api.bind_image_memory(supplied, app.memory, 512).unwrap();
        let exact = api.create_image_view(&view(supplied, RGBA), None).unwrap();
        assert!(selected(&app, fb, &[exact]).is_ok());
        assert!(selected(&app, extra, &[exact]).is_err());
        api.destroy_image_view(exact, None);
        api.destroy_image(supplied, None);
        for bad in [
            image(BGRA),
            image(RGBA).extent(vk::Extent3D {
                width: SIZE.width + 1,
                height: SIZE.height,
                depth: 1,
            }),
            image(RGBA).usage(U::COLOR_ATTACHMENT | U::TRANSFER_SRC | U::TRANSFER_DST),
        ] {
            let img = api.create_image(&bad, None).unwrap();
            api.bind_image_memory(img, app.memory, 512).unwrap();
            let v = api.create_image_view(&view(img, bad.format), None).unwrap();
            assert!(selected(&app, fb, &[v]).is_err());
            api.destroy_image_view(v, None);
            api.destroy_image(img, None);
        }
        for handle in [fb, extra, more] {
            api.destroy_framebuffer(handle, None);
        }
    }
}

#[test]
fn commands_keep_their_own_selected_views_and_reject_reused_handles() {
    for format in [RGBA, BGRA] {
        let app = App::configured(format, false, true);
        let api = &app.api;
        let fb = create(api, app.pass, &[spec(&[format])]).unwrap();
        unsafe {
            let second = api.create_image(&image(format), None).unwrap();
            api.bind_image_memory(second, app.memory, 512).unwrap();
            let v = api.create_image_view(&view(second, format), None).unwrap();
            let stream = app.cmd.get().unwrap().stream.clone();
            let mut slots = [app.view];
            app.record(|| {
                for (i, h) in [app.view, v, app.view].into_iter().enumerate() {
                    slots[0] = h;
                    let mut selection = Selection::default().attachments(&slots);
                    let info = app
                        .begin()
                        .framebuffer(fb)
                        .push_next(&mut selection)
                        .clear_values(&[COLOR]);
                    if i == 1 {
                        api.cmd_begin_render_pass2(
                            app.cmd,
                            &info,
                            &vk::SubpassBeginInfo::default(),
                        );
                        api.cmd_end_render_pass2(app.cmd, &vk::SubpassEndInfo::default());
                    } else {
                        api.cmd_begin_render_pass(app.cmd, &info, vk::SubpassContents::INLINE);
                        api.cmd_end_render_pass(app.cmd);
                    }
                }
            })
            .unwrap();
            slots[0] = vk::ImageView::null();
            std::hint::black_box(slots);
            let work = queue::inspect_graphics(&stream).unwrap();
            let spans = || {
                work.iter()
                    .map(|op| op.accesses().1.bytes)
                    .collect::<Vec<_>>()
            };
            assert_eq!(spans(), [64..448, 512..896, 64..448]);
            api.destroy_image_view(v, None);
            let replacement = api.create_image_view(&view(second, format), None).unwrap();
            assert!(queue::inspect_graphics(&stream).is_err());
            assert_eq!(spans(), [64..448, 512..896, 64..448]);
            assert!(selected(&app, fb, &[app.view]).is_ok());
            let saved = selected(&app, fb, &[replacement]).unwrap().capture();
            api.destroy_framebuffer(fb, None);
            assert!(saved.resolve().is_err());
            api.destroy_image_view(replacement, None);
            api.destroy_image(second, None);
        }
    }
}

#[test]
fn external_dependency_compatibility_is_checked_across_both_pass_apis() {
    let app = App::configured(RGBA, false, true);
    let api = &app.api;
    unsafe {
        let stage = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
        let access = vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
        let src = vk::PipelineStageFlags::TOP_OF_PIPE;
        let dependencies = [vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(src)
            .dst_stage_mask(stage)
            .dst_access_mask(access)];
        let color = [vk::AttachmentReference::default().layout(L::COLOR_ATTACHMENT_OPTIMAL)];
        let sub = [vk::SubpassDescription::default().color_attachments(&color)];
        let original = api
            .create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&[attachment(RGBA)])
                    .subpasses(&sub)
                    .dependencies(&dependencies),
                None,
            )
            .unwrap();
        let fb = create(api, original, &[spec(&[RGBA])]).unwrap();
        api.destroy_render_pass(original, None);
        // Missing dependency with otherwise identical attachments.
        assert!(selected(&app, fb, &[app.view]).is_err());
        let color = [vk::AttachmentReference2::default().layout(L::GENERAL)];
        let sub = [vk::SubpassDescription2::default().color_attachments(&color)];
        let a = [vk::AttachmentDescription2::default()
            .samples(Samples::TYPE_1)
            .format(RGBA)
            .load_op(Load::CLEAR)
            .store_op(Store::STORE)
            .final_layout(L::GENERAL)];
        for (flags, compatible) in [
            (vk::DependencyFlags::empty(), true),
            (vk::DependencyFlags::BY_REGION, false),
        ] {
            let dep = [vk::SubpassDependency2::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(src)
                .dst_stage_mask(stage)
                .dst_access_mask(access)
                .dependency_flags(flags)];
            let pass = api
                .create_render_pass2(
                    &vk::RenderPassCreateInfo2::default()
                        .attachments(&a)
                        .subpasses(&sub)
                        .dependencies(&dep),
                    None,
                )
                .unwrap();
            let slots = [app.view];
            let mut selection = Selection::default().attachments(&slots);
            let begin = app
                .begin()
                .framebuffer(fb)
                .render_pass(pass)
                .clear_values(&[COLOR])
                .push_next(&mut selection);
            let result = app.record(|| {
                api.cmd_begin_render_pass(app.cmd, &begin, vk::SubpassContents::INLINE);
                api.cmd_end_render_pass(app.cmd);
            });
            assert_eq!(result.is_ok(), compatible);
            api.destroy_render_pass(pass, None);
        }
        api.destroy_framebuffer(fb, None);
    }
}

#[test]
fn compatible_empty_loads_validate_only_the_begin_pass_and_its_selected_view() {
    let app = App::configured(RGBA, false, true);
    let api = &app.api;
    unsafe {
        let original = create_pass(api, attachment(RGBA), L::COLOR_ATTACHMENT_OPTIMAL).unwrap();
        let fb = create(api, original, &[spec(&[RGBA])]).unwrap();
        api.destroy_render_pass(original, None);
        let load = create_pass(
            api,
            attachment(RGBA)
                .load_op(Load::LOAD)
                .initial_layout(L::GENERAL),
            L::GENERAL,
        )
        .unwrap();
        let second = api.create_image_view(&view(app.image, RGBA), None).unwrap();
        let q = api.get_device_queue(0, 0);
        let submits = [app.cmd];
        let submit = || {
            api.queue_submit(
                q,
                &[vk::SubmitInfo::default().command_buffers(&submits)],
                vk::Fence::null(),
            )
        };
        let binding = app
            .image
            .get()
            .unwrap()
            .binding(api.handle(), U::COLOR_ATTACHMENT)
            .unwrap();
        let record = |slot| {
            app.record(|| {
                let barrier = vk::ImageMemoryBarrier::default()
                    .image(app.image)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .old_layout(L::UNDEFINED)
                    .new_layout(L::GENERAL)
                    .subresource_range(view(app.image, RGBA).subresource_range);
                api.cmd_pipeline_barrier(
                    app.cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                );
                let views = [slot];
                let mut selection = Selection::default().attachments(&views);
                let info = app
                    .begin()
                    .render_pass(load)
                    .framebuffer(fb)
                    .push_next(&mut selection);
                api.cmd_begin_render_pass(app.cmd, &info, vk::SubpassContents::INLINE);
                api.cmd_end_render_pass(app.cmd);
            })
            .unwrap()
        };
        record(second);
        api.destroy_image_view(second, None);
        assert_eq!(submit(), Err(INVALID));
        assert!(*binding.layout_at(0).unwrap().lock().unwrap() == L::UNDEFINED);
        record(app.view);
        submit().unwrap();
        api.queue_wait_idle(q).unwrap();
        assert!(*binding.layout_at(0).unwrap().lock().unwrap() == L::TRANSFER_SRC_OPTIMAL);
        api.destroy_render_pass(load, None);
        assert_eq!(submit(), Err(INVALID));
        api.destroy_framebuffer(fb, None);
    }
}
