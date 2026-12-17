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
