use super::*;
use crate::{AtomicOperation, AtomicProgram, TextureCharge, submit::faults::fixture};
use std::sync::atomic::AtomicUsize;
mod signed;

fn add(returns: bool) -> ImageWord {
    ImageWord::Atomic(AtomicProgram {
        op: AtomicOperation::Add,
        step: 7,
        compare: 0,
        return_values: returns,
    })
}

fn control(d: &Device, n: u32) -> Control {
    Control {
        job: Buffer::retirement_fixture_at(d, n).mapping(),
        code: Buffer::retirement_fixture_at(d, n + 1).mapping(),
    }
}
fn view(bo: &Buffer) -> ImageStoreSource<'_> {
    ImageStoreSource {
        buffer: bo,
        offset: 128,
        size: [6, 3],
        stride: 64,
    }
}

fn indirect(args: &Buffer) -> Request<'_> {
    Request::Indirect(7, args, 4084, Arc::default())
}

#[test]
fn last_texel_and_invalid_coordinates_do_not_alias_the_first_word() {
    let d = fixture();
    let image = Buffer::retirement_fixture_at(&d, 1);
    let output = Buffer::retirement_fixture_at(&d, 2);
    let m = control(&d, 3);
    let grid = Dispatch1D::new(9, 7).unwrap();
    for program in [add(true), add(false), ImageWord::Load] {
        let dst = program.return_values().then_some((&output, 64, 253));
        for (xy, byte) in [
            ([2, 1], Some(200)),
            ([5, 2], Some(276)),
            ([6, 2], None),
            ([0, 3], None),
            ([-1, 0], None),
            ([i32::MAX, i32::MIN], None),
        ] {
            let l = layout(
                &d,
                program,
                &Request::Direct(grid),
                Some(view(&image)),
                xy,
                dst,
            )
            .unwrap();
            let job = l.direct(m).unwrap();
            let code = l.code().unwrap();
            assert_eq!(
                super::super::graph::load(&job, 328),
                byte.map_or(0, |b| image.gpu_va() + b)
            );
            let (space, chain) = l.graph(m, &job, &code, None).unwrap();
            let checked = space.check(&chain).unwrap();
            assert_eq!(checked.handles().contains(&1), byte.is_some());
            assert_eq!(checked.handles().contains(&2), dst.is_some());
            assert_eq!(l.extent().unwrap(), if dst.is_some() { 252 } else { 0 });
            assert_eq!(checked.jc(), m.job.gpu_va);
        }
    }
    let req = Request::Direct(grid);
    for span in [None, Some((&output, 64, 251)), Some((&output, 3848, 252))] {
        assert!(layout(&d, add(true), &req, None, [0; 2], span).is_err());
    }
    let bad = ImageStoreSource {
        offset: 3948,
        ..view(&image)
    };
    assert!(pixel(&d, bad, [0; 2]).is_err());
    let last = ImageStoreSource {
        offset: 3944,
        ..view(&image)
    };
    assert_eq!(pixel(&d, last, [5, 2]).unwrap().unwrap().offset, 4092);
}

#[test]
fn texture_charge_never_grants_storage_or_argument_access() {
    let d = fixture();
    let budget = Arc::new(AtomicUsize::new(0));
    let mut image = Buffer::retirement_fixture_at(&d, 1);
    image
        .charge_texture(
            &TextureCharge::reserve(&budget, 4096, 4096, 4096).unwrap(),
            None,
        )
        .unwrap();
    let args = Buffer::retirement_fixture_at(&d, 2);
    let output = Buffer::retirement_fixture_at(&d, 3);
    let alias = image.retirement_alias(&d, 4);
    let remote = Buffer::retirement_fixture_at(&fixture(), 5);
    let test = |a: &Buffer, b: &Buffer, c: &Buffer| {
        layout(
            &d,
            ImageWord::Load,
            &indirect(a),
            Some(view(b)),
            [2, 1],
            Some((c, 4, 252)),
        )
    };
    assert!(test(&args, &image, &output).is_ok());
    assert!(test(&image, &args, &output).is_err());
    assert!(test(&args, &output, &image).is_err());
    assert!(test(&args, &image, &alias).is_err());
    assert!(test(&output, &image, &output).is_err());
    assert!(test(&args, &remote, &output).is_err());
    assert!(test(&remote, &image, &output).is_err());
    drop(image);
    assert_eq!(budget.load(std::sync::atomic::Ordering::Acquire), 0);
}

fn execute(p: &v7::Prepared, xyz: [u32; 3]) -> io::Result<v7::Completion> {
    let jobs = super::super::tests::run(p, xyz);
    observe_jobs(p, |i, out| {
        *out = jobs[i];
        Ok(())
    })
}

#[test]
fn gpu_command_limit_uses_complete_output_groups_without_reducing_atomic_side_effects() {
    let d = fixture();
    let image = Buffer::retirement_fixture_at(&d, 1);
    let output = Buffer::retirement_fixture_at(&d, 2);
    let args = Buffer::retirement_fixture_at(&d, 3);
    let m = control(&d, 4);
    let h = control(&d, 6);
    for program in [add(false), add(true), ImageWord::Load] {
        for bytes in [0, 1, 27, 28, 55, 56, 253] {
            for bound in [true, false] {
                let dst = (program.return_values() && bytes > 0).then_some((&output, 64, bytes));
                let l = layout(
                    &d,
                    program,
                    &indirect(&args),
                    bound.then_some(view(&image)),
                    [2, 1],
                    dst,
                )
                .unwrap();
                let Grid::Indirect(plan, _) = l.grid else {
                    unreachable!()
                };
                let code = l.code().unwrap();
                let a = l.addresses(m, h).unwrap();
                let p = plan
                    .prepare_word(a, program, l.image().unwrap(), &code)
                    .unwrap();
                let (space, chain) = l
                    .graph(
                        m,
                        p.consumer(),
                        &code,
                        Some(Pair {
                            helper: h,
                            prepared: &p,
                        }),
                    )
                    .unwrap();
                let checked = space.check(&chain).unwrap();
                let max = if program.return_values() {
                    (bytes / 28) as u32
                } else {
                    65535
                };
                assert_eq!(checked.jc(), h.job.gpu_va);
                assert_eq!(checked.handles().contains(&1), bound && max != 0);
                assert_eq!(
                    checked.handles().contains(&2),
                    program.return_values() && max != 0
                );
                for id in 3..=7 {
                    assert!(checked.handles().contains(&id));
                }
                assert_eq!(
                    a.output,
                    if program.return_values() && max != 0 {
                        output.gpu_va() + 64
                    } else {
                        0
                    }
                );
                assert_eq!(
                    l.extent().unwrap(),
                    if program.return_values() {
                        bytes / 28 * 28
                    } else {
                        0
                    }
                );
                for xyz in [[0, 65535, 1], [5, 0, 1], [1, 1, 0]] {
                    assert_eq!(execute(&p, xyz).unwrap(), v7::Completion::Zero);
                }
                if max != 0 {
                    assert_eq!(
                        execute(&p, [max, 1, 1]).unwrap(),
                        v7::Completion::Executed(Dispatch1D::new(max, 7).unwrap())
                    );
                }
                assert!(execute(&p, [max + 1, 1, 1]).is_err());
                assert!(execute(&p, [1, 2, 1]).is_err());
            }
        }
    }
}
#[test]
fn mismatched_pair_bytes_code_and_aliases_never_reach_a_checked_chain() {
    let d = fixture();
    let image = Buffer::retirement_fixture_at(&d, 1);
    let output = Buffer::retirement_fixture_at(&d, 2);
    let args = Buffer::retirement_fixture_at(&d, 3);
    let m = control(&d, 4);
    let h = control(&d, 6);
    let l = layout(
        &d,
        add(true),
        &indirect(&args),
        Some(view(&image)),
        [2, 1],
        Some((&output, 64, 56)),
    )
    .unwrap();
    let Grid::Indirect(plan, _) = l.grid else {
        unreachable!()
    };
    let mut code = l.code().unwrap();
    let p = plan
        .prepare_word(
            l.addresses(m, h).unwrap(),
            l.program,
            l.image().unwrap(),
            &code,
        )
        .unwrap();
    let check = |l: Launch, m, h, image: &Job, code: &[u8]| {
        l.graph(
            m,
            image,
            code,
            Some(Pair {
                helper: h,
                prepared: &p,
            }),
        )
    };
    let (mut space, chain) = check(l, m, h, p.consumer(), &code).unwrap();
    space.remove(image.mapping().bo()).unwrap();
    assert!(space.check(&chain).is_err());
    let changed = Launch {
        program: ImageWord::Load,
        ..l
    };
    assert!(check(changed, m, h, p.consumer(), &code).is_err());
    let moved = Launch {
        image: Some(Window {
            offset: 204,
            ..l.image.unwrap()
        }),
        ..l
    };
    assert!(check(moved, m, h, p.consumer(), &code).is_err());
    let short = Launch {
        output: Some(Window {
            range: 55,
            ..l.output.unwrap()
        }),
        ..l
    };
    assert!(check(short, m, h, p.consumer(), &code).is_err());
    for bo in [
        image.mapping(),
        output.mapping(),
        args.mapping(),
        m.job,
        m.code,
    ] {
        let stale = Control {
            job: Mapping {
                reservation: bo.reservation,
                ..h.job
            },
            ..h
        };
        assert!(check(l, m, stale, p.consumer(), &code).is_err());
    }
    for bad in [
        Mapping {
            generation: 0,
            ..m.job
        },
        Mapping { size: 575, ..m.job },
        Mapping { file: 0, ..m.job },
    ] {
        assert!(check(l, Control { job: bad, ..m }, h, p.consumer(), &code).is_err());
    }
    let mut raw = *p.consumer();
    for i in [0, 16, 20, 24, 32, 40, 112, 120, 192, 320, 328, 336, 575] {
        raw[i] ^= 1;
        assert!(check(l, m, h, &raw, &code).is_err());
        raw[i] ^= 1;
    }
    code[0] ^= 1;
    assert!(check(l, m, h, p.consumer(), &code).is_err());
}

#[test]
fn word_copies_validate_distinct_linear_views_before_allocating_a_job() {
    let d = fixture();
    let a = Buffer::retirement_fixture_at(&d, 1);
    let b = Buffer::retirement_fixture_at(&d, 2);
    let alias = a.retirement_alias(&d, 3);
    let remote = Buffer::retirement_fixture_at(&fixture(), 4);
    let failed = Buffer::retirement_fixture_at(&d, 5);
    drop(failed.begin_image_write(None).unwrap());
    for bad in [
        view(&a),
        view(&alias),
        view(&remote),
        view(&failed),
        ImageStoreSource {
            stride: 23,
            ..view(&b)
        },
        ImageStoreSource {
            stride: 20,
            ..view(&b)
        },
        ImageStoreSource {
            offset: 129,
            ..view(&b)
        },
        ImageStoreSource {
            offset: 3948,
            ..view(&b)
        },
        ImageStoreSource {
            size: [5, 3],
            ..view(&b)
        },
    ] {
        assert!(
            matches!(d.copy_image_words(view(&a),bad,&[]),Err(e) if e.kind()==io::ErrorKind::InvalidInput)
        );
    }
    a.begin_image_write(None).unwrap().complete();
    b.begin_image_write(None).unwrap().complete();
}
