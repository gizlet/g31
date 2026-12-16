//! The command, vertex and index buffers belong to an inert Unix stream.
//! They cannot be mapped or read as DRM storage. Only the physical submit
//! is replaced, exercising the real admission, slice order and lease logic.
use super::*;
use crate::{
    Status,
    submit::faults::{fixture, group_fragment, test_fence},
};

mod admission;
mod progress;

impl Device {
    #[allow(
        clippy::too_many_arguments,
        reason = "Same draw admission with a synthetic physical submit"
    )]
    fn run_group(
        &self,
        dst: ColorAttachment<'_>,
        offset: u32,
        clear: Option<[u8; 4]>,
        draw: IndirectBatch<'_>,
        mode: SampleMode,
        inputs: &[&Fence],
        state: RasterState,
        timeout: Duration,
        submit: impl FnMut(
            IndirectBatch<'_>,
            Option<[u8; 4]>,
            &[&Fence],
            &Arc<RenderWrite>,
        ) -> io::Result<Fence>,
    ) -> io::Result<()> {
        self.admit_group(dst, offset, clear, draw, mode, inputs, state)?
            .run(draw, timeout, submit)
    }
}

fn shader() -> Program {
    use g31_compiler::graphics::{Stage, compile_shader, link};
    let vertex = compile_shader(
        Stage::Vertex,
        "#version 300 es\nlayout(location=0)in vec2 p;void main(){gl_Position=vec4(p,0.,1.);}",
    )
    .unwrap();
    let fragment = compile_shader(Stage::Fragment,
        "#version 300 es\nprecision highp float;out vec4 color;void main(){color=vec4(0.,1.,0.,0.5);}").unwrap();
    link(&vertex, &fragment).unwrap()
}

fn request<'a>(program: &'a Program, source: &'a Buffer) -> IndirectBatch<'a> {
    IndirectBatch {
        program,
        command: source,
        command_offset: 4,
        vertices: source,
        vertex_offset: 64,
        vertex_bytes: 128,
        indices: Some((source, 27, 6, 1)),
        stride: 8,
        attribute: 0,
        draw_index: 0,
        robust: true,
        first_instance: false,
        count_buffer: None,
        first_lane: 0,
        count: MAX_VERTICES,
        instance: 0,
        max_instances: 4,
        max_vertices: MAX_VERTICES,
    }
}

fn color(buffer: &Buffer, bgra: bool) -> ColorAttachment<'_> {
    ColorAttachment {
        buffer,
        size: [16, 8],
        stride: 64,
        bgra,
    }
}

#[test]
fn a_single_writer_spans_all_eight_slices_and_a_clear_only_seeds_the_first() {
    let d = fixture();
    let p = shader();
    for mode in [SampleMode::Single, SampleMode::Layered4] {
        for clear in [None, Some([1, 17, 63, 217])] {
            for shared in [false, true] {
                let target = Buffer::retirement_fixture_at(&d, 1);
                let source = if shared {
                    target.clone()
                } else {
                    Buffer::retirement_fixture_at(&d, 2)
                };
                let dst = color(&target, shared);
                let draw = request(&p, &source);
                let prior = test_fence(&d, Status::Success);
                let mut predecessor = prior.id();
                let mut calls = 0;
                let mut lease = None;
                d.run_group(
                    dst,
                    2048,
                    clear,
                    draw,
                    mode,
                    &[&prior],
                    RasterState::default(),
                    Duration::from_secs(5),
                    |slice, load, waits, writer| {
                        assert_eq!(waits.len(), 1);
                        assert_eq!(waits[0].id(), predecessor);
                        assert_eq!(waits[0].status(), Status::Success);
                        let half = if mode == SampleMode::Single {
                            3066
                        } else {
                            3048
                        };
                        let (start, count) = if calls % 2 == 0 {
                            (0, half)
                        } else {
                            (half, 3072 - half)
                        };
                        assert_eq!(
                            (slice.instance, slice.first_lane, slice.count),
                            (calls / 2, start, count)
                        );
                        assert_eq!(load, if calls == 0 { clear } else { None });
                        assert_eq!(
                            *lease.get_or_insert(Arc::as_ptr(writer)),
                            Arc::as_ptr(writer)
                        );
                        assert!(target.image_read().is_err());
                        assert!(target.begin_image_write(None).is_err());
                        assert!(source.begin_image_write(None).is_err());
                        let (fence, retire) = group_fragment(&d, writer);
                        retire(Status::Success);
                        assert!(target.image_read().is_err());
                        predecessor = fence.id();
                        calls += 1;
                        Ok(fence)
                    },
                )
                .unwrap();
                assert_eq!(calls, 8);
                target.begin_image_write(None).unwrap().complete();
                source.begin_image_write(None).unwrap().complete();
            }
        }
    }
}

#[test]
fn a_rejected_first_slice_preserves_color_but_partial_writes_never_publish() {
    let p = shader();
    for failure in 0..8 {
        for accepted in [false, true] {
            let d = fixture();
            let target = Buffer::retirement_fixture_at(&d, 1);
            let source = Buffer::retirement_fixture_at(&d, 2);
            let mut calls = 0;
            let error = d
                .run_group(
                    color(&target, true),
                    0,
                    None,
                    request(&p, &source),
                    SampleMode::Single,
                    &[],
                    RasterState::default(),
                    Duration::from_secs(5),
                    |_, _, _, writer| {
                        let reject = calls == failure;
                        calls += 1;
                        if reject && !accepted {
                            return Err(io::Error::from_raw_os_error(libc::ENOMEM));
                        }
                        let (fence, retire) = group_fragment(&d, writer);
                        retire(if reject {
                            Status::Failed(libc::EINVAL)
                        } else {
                            Status::Success
                        });
                        Ok(fence)
                    },
                )
                .unwrap_err();
            assert_eq!(calls, failure + 1);
            assert_eq!(
                error.raw_os_error(),
                Some(if accepted { libc::EINVAL } else { libc::ENOMEM })
            );
            let untouched = failure == 0 && !accepted;
            assert_eq!(target.image_failed(), !untouched);
            assert_eq!(target.image_read().is_ok(), untouched);
            source.begin_image_write(None).unwrap().complete();
        }
    }
}

#[test]
fn a_late_success_after_abandonment_cannot_restore_the_target() {
    let d = fixture();
    let target = Buffer::retirement_fixture_at(&d, 1);
    let writer = RenderWrite::group(&target).unwrap();
    let (_fence, retire) = group_fragment(&d, &writer);
    drop(writer);
    assert!(target.image_read().is_err());
    retire(Status::Success);
    assert!(target.image_failed());
    assert!(target.begin_image_write(None).is_err());
}

#[test]
fn zero_length_inputs_are_not_cpu_read_and_invalid_budgets_never_issue() {
    let d = fixture();
    let p = shader();
    let target = Buffer::retirement_fixture_at(&d, 1);
    let source = Buffer::retirement_fixture_at(&d, 2);
    let unused = Buffer::retirement_fixture_at(&d, 3);
    let unrelated_write = unused.begin_image_write(None).unwrap();
    let draw = IndirectBatch {
        indices: Some((&unused, unused.size(), 0, 1)),
        vertices: &unused,
        vertex_offset: unused.size(),
        vertex_bytes: 0,
        max_vertices: 3,
        count: 3,
        max_instances: 1,
        ..request(&p, &source)
    };
    let dst = color(&target, false);
    for bad in [
        IndirectBatch {
            instance: 1,
            ..draw
        },
        IndirectBatch {
            first_lane: 3,
            ..draw
        },
        IndirectBatch { count: 6, ..draw },
        IndirectBatch {
            max_instances: 5,
            ..draw
        },
        IndirectBatch {
            count: 0,
            max_vertices: 0,
            ..draw
        },
        IndirectBatch {
            count: 4,
            max_vertices: 4,
            ..draw
        },
        IndirectBatch {
            count: 3075,
            max_vertices: 3075,
            ..draw
        },
        IndirectBatch {
            command_offset: source.size() - 16,
            ..draw
        },
    ] {
        assert!(
            d.run_group(
                dst,
                0,
                None,
                bad,
                SampleMode::Single,
                &[],
                RasterState::default(),
                Duration::from_secs(5),
                |_, _, _, _| panic!("invalid draw")
            )
            .is_err()
        );
    }
    assert_eq!(
        d.render_indirect_group_at(
            dst,
            0,
            None,
            draw,
            false,
            &[],
            RasterState::default(),
            Duration::ZERO
        )
        .unwrap_err()
        .kind(),
        io::ErrorKind::TimedOut
    );
    d.run_group(
        dst,
        0,
        None,
        draw,
        SampleMode::Single,
        &[],
        RasterState::default(),
        Duration::from_secs(5),
        |slice, _, _, writer| {
            assert_eq!((slice.vertex_bytes, slice.indices.unwrap().2), (0, 0));
            let (fence, retire) = group_fragment(&d, writer);
            retire(Status::Success);
            Ok(fence)
        },
    )
    .unwrap();
    unrelated_write.complete();
    target.begin_image_write(None).unwrap().complete();
}

#[test]
fn loss_after_a_successful_slice_prevents_publication_and_any_next_slice() {
    let p = shader();
    for lose_at in [1, 8] {
        let d = fixture();
        let target = Buffer::retirement_fixture_at(&d, 1);
        let source = Buffer::retirement_fixture_at(&d, 2);
        let mut calls = 0;
        let error = d
            .run_group(
                color(&target, true),
                0,
                None,
                request(&p, &source),
                SampleMode::Single,
                &[],
                RasterState::default(),
                Duration::from_secs(5),
                |_, _, _, writer| {
                    let (fence, retire) = group_fragment(&d, writer);
                    retire(Status::Success);
                    calls += 1;
                    if calls == lose_at {
                        d.0.lost.store(true, std::sync::atomic::Ordering::Release);
                    }
                    Ok(fence)
                },
            )
            .unwrap_err();
        assert_eq!(error.raw_os_error(), Some(libc::ENODEV));
        assert_eq!(calls, lose_at);
        assert!(target.image_failed());
        source.begin_image_write(None).unwrap().complete();
    }
}
