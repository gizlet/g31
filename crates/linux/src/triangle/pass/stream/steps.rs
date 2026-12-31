//! Real cursor and submit acknowledgement, with a synthetic fence at the
//! last possible boundary. The borrowed command list is rebuilt each turn.
use super::*;
use crate::ClearColor;
use crate::{
    Buffer, RectClear, Status,
    submit::{
        RenderWrite,
        faults::{accepted_fragment, fixture, test_fence},
    },
};

fn target<'a>(
    device: &'a Device,
    color: &'a Buffer,
    depth: &'a Buffer,
    mode: SampleMode,
) -> Target<'a> {
    Target {
        device,
        dst: ColorAttachment {
            buffer: color,
            size: [16; 2],
            stride: 64,
            bgra: false,
        },
        offset: 0,
        depth: Some(DepthStencil {
            format: crate::DepthFormat::D24S8,
            offset: 0,
            buffer: depth,
            stride: 64,
            clear_depth: 1.,
            clear_stencil: 0,
        }),
        restore: false,
        mode,
        fs_waits: &[],
        owned_writes: &[],
    }
}

const LOAD: ColorLoad<'static> = ColorLoad::Clear(ClearColor::unorm([0; 4]));
const CLEAR: RenderOp<'static> = RenderOp::Clear(RectClear {
    color: ClearColor::unorm([8; 4]),
    color_mask: 15,
    depth: Some(0.25),
    stencil: None,
    scissor: None,
    half_floats: 0,
});

#[test]
fn step_returns_each_fence_once_and_preserves_full_color_and_zs_layers() {
    let d = fixture();
    let color = Buffer::retirement_fixture_at(&d, 1);
    let depth = Buffer::retirement_fixture_at(&d, 2);
    for (mode, format) in [
        (SampleMode::Single, crate::DepthFormat::D16),
        (SampleMode::Single, crate::DepthFormat::D24S8),
        (SampleMode::Layered4, crate::DepthFormat::D24S8),
    ] {
        let mut pass = target(&d, &color, &depth, mode);
        pass.depth.as_mut().unwrap().format = format;
        for n in [0, 1, 512, 513, 1567] {
            let mut cursor = StreamCursor::new();
            let mut prior: Option<Fence> = None;
            let mut ranges = vec![];
            loop {
                let ops = vec![CLEAR; n];
                let done = pass
                    .step_with(
                        LOAD,
                        &ops,
                        &mut cursor,
                        prior.as_ref(),
                        |offset, load, batch, zs, inputs| {
                            assert_eq!(offset, 0);
                            assert_eq!(inputs.len(), usize::from(!ranges.is_empty()));
                            assert_eq!(
                                inputs.first().map(|f| f.id()),
                                prior.as_ref().map(Fence::id)
                            );
                            assert_eq!(zs, prior.is_some());
                            assert_eq!(matches!(load, ColorLoad::Keep), zs);
                            let at = ranges.iter().sum::<usize>();
                            assert!(std::ptr::eq(batch, &ops[at..at + batch.len()]));
                            ranges.push(batch.len());
                            Ok(test_fence(&d, Status::Success))
                        },
                    )
                    .unwrap();
                let Some(fence) = done else { break };
                prior = Some(fence);
                assert!(ranges.len() <= 4);
            }
            let mut synchronous = vec![];
            pass.pass()
                .run(
                    LOAD,
                    &vec![CLEAR; n],
                    &[] as &[&usize],
                    |_| Ok(()),
                    |_, batch, _, _| {
                        synchronous.push(batch.len());
                        Ok(synchronous.len())
                    },
                )
                .unwrap();
            assert_eq!(ranges, synchronous);
            assert_eq!(ranges[0], n.min(512));
            if n > 1024 {
                assert_eq!(
                    ranges[1],
                    if mode == SampleMode::Single { 510 } else { 504 }
                )
            }
        }
    }
}

#[test]
fn exact_predecessor_and_final_success_are_required_even_for_an_empty_pass() {
    let d = fixture();
    let color = Buffer::retirement_fixture_at(&d, 1);
    let other = Buffer::retirement_fixture_at(&d, 1);
    let depth = Buffer::retirement_fixture_at(&d, 2);
    let writer = RenderWrite::reserve(&color).unwrap();
    let (active, retire) = accepted_fragment(&d, &writer);
    let mut cursor = StreamCursor::default();
    let pass = target(&d, &color, &depth, SampleMode::Single);
    let first = pass
        .step_with(LOAD, &[], &mut cursor, None, |_, _, _, _, _| {
            Ok(active.clone())
        })
        .unwrap()
        .unwrap();
    let next = |cursor: &mut StreamCursor, color: &Buffer, mode, prev: Option<&Fence>| {
        target(&d, color, &depth, mode).step_with(LOAD, &[], cursor, prev, |_, _, _, _, _| {
            panic!("unexpected replay")
        })
    };
    assert!(next(&mut cursor, &color, SampleMode::Single, None).is_err());
    assert_eq!(
        next(&mut cursor, &color, SampleMode::Single, Some(&first))
            .err()
            .unwrap()
            .kind(),
        io::ErrorKind::WouldBlock
    );
    retire(Status::Success);
    let stale = test_fence(&d, Status::Success);
    assert!(next(&mut cursor, &color, SampleMode::Single, Some(&stale)).is_err());
    assert!(next(&mut cursor, &other, SampleMode::Single, Some(&first)).is_err());
    assert!(next(&mut cursor, &color, SampleMode::Layered4, Some(&first)).is_err());
    assert!(
        next(&mut cursor, &color, SampleMode::Single, Some(&first))
            .unwrap()
            .is_none()
    );
    assert!(next(&mut cursor, &color, SampleMode::Single, None).is_err());
}

#[test]
fn invalid_tail_failed_previous_and_rejected_continuation_are_terminal() {
    let d = fixture();
    let color = Buffer::retirement_fixture_at(&d, 1);
    let depth = Buffer::retirement_fixture_at(&d, 2);
    let pass = target(&d, &color, &depth, SampleMode::Layered4);
    let mut ops = vec![CLEAR; 513];
    ops[512] = RenderOp::Clear(RectClear {
        color_mask: 16,
        ..Default::default()
    });
    assert!(
        pass.step_with(
            LOAD,
            &ops,
            &mut StreamCursor::new(),
            None,
            |_, _, _, _, _| unreachable!()
        )
        .is_err()
    );
    ops[512] = CLEAR;
    for status in [Status::Failed(libc::EIO), Status::Unknown, Status::Success] {
        let mut cursor = StreamCursor::default();
        let prev = pass
            .step_with(LOAD, &ops, &mut cursor, None, |_, _, _, _, _| {
                Ok(test_fence(&d, status))
            })
            .unwrap()
            .unwrap();
        let mut calls = 0;
        let result = pass.step_with(LOAD, &ops, &mut cursor, Some(&prev), |_, _, _, _, _| {
            calls += 1;
            Err(io::Error::from_raw_os_error(libc::ENOMEM))
        });
        assert!(result.is_err());
        assert_eq!(calls, usize::from(status == Status::Success));
        assert!(
            pass.step_with(
                LOAD,
                &ops,
                &mut cursor,
                Some(&prev),
                |_, _, _, _, _| unreachable!()
            )
            .is_err()
        );
    }
}

#[test]
fn d16_rejects_stencil_tail_and_cross_format_continuation_before_submission() {
    let d = fixture();
    let color = Buffer::retirement_fixture_at(&d, 1);
    let depth = Buffer::retirement_fixture_at(&d, 2);
    let mut pass = target(&d, &color, &depth, SampleMode::Single);
    pass.depth.as_mut().unwrap().format = crate::DepthFormat::D16;
    let mut ops = vec![CLEAR; 513];
    ops[512] = RenderOp::Clear(RectClear {
        stencil: Some((1, 255)),
        ..Default::default()
    });
    assert!(pass.check(LOAD, &ops).is_err());
    ops[512] = CLEAR;
    let mut cursor = StreamCursor::new();
    let first = pass
        .step_with(LOAD, &ops, &mut cursor, None, |_, _, batch, restore, _| {
            assert!(!restore);
            assert_eq!(batch.len(), 512);
            Ok(test_fence(&d, Status::Success))
        })
        .unwrap()
        .unwrap();
    pass.depth.as_mut().unwrap().format = crate::DepthFormat::D24S8;
    assert!(
        pass.step_with(LOAD, &ops, &mut cursor, Some(&first), |_, _, _, _, _| {
            panic!("wrong-format continuation was submitted")
        })
        .is_err()
    );
}
