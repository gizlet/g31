//! Run the real encoder and graph proofs with an inert file and private BOs.
use super::*;
use crate::submit::faults::fixture;
use crate::triangle::{pass, sampled};
use g31_compiler::graphics::{compile_sampled_fragment, compile_uv_vertex, link};

#[test]
fn every_ordered_root_pins_both_sampler_views_and_their_actual_storage() {
    let vs = compile_uv_vertex(
        "#version 300 es\nprecision highp float;
         in vec2 p; in vec2 u; out vec2 uv;
         void main(){uv=u;gl_Position=vec4(p,0.0,1.0);}",
    )
    .unwrap();
    let fs = compile_sampled_fragment(
        "#version 300 es\nprecision highp float;
         in vec2 uv; uniform sampler2D a; uniform sampler2D b; out vec4 color;
         void main(){color=texture(a,uv)+texture(b,uv);}",
    )
    .unwrap();
    let p = link(&vs, &fs).unwrap();
    let clear = pass::clear_shader().unwrap();
    let device = fixture();
    let data = |id| Buffer::batch_fixture(&device, id, MemoryKind::Data, 2 << 20);
    let g = data(10);
    let f = data(2);
    let c = Buffer::batch_fixture(&device, 3, MemoryKind::Code, 65536);
    let h = Buffer::batch_fixture(&device, 4, MemoryKind::TilerHeap, 4 * HEAP_BYTES);
    let [dst, zs, a, b, source] = [5, 6, 7, 8, 9].map(data);
    let view = TextureInfo::probe(source.mapping());
    let view = view.rebound(b.mapping(), view.sampler, view.params);
    let size = [640, 480];
    let mut draws = Vec::new();
    for visit in 0..22 {
        if visit != 0 {
            draws.extend(sampled::quad(clear).map(|d| BatchDraw {
                uniforms: &[0., 1., 0., 1.],
                ..d
            }));
        }
        draws.extend(sampled::quad(&p));
    }
    for draw in &mut draws {
        draw.triangle.size = size;
        draw.triangle.stride = 2560;
    }
    for depth in [None, Some(&zs)] {
        let mut plan = Plan::new(&draws).unwrap();
        plan.output_offset = 64;
        plan.depth = depth.map(|bo| DepthInfo {
            format: crate::DepthFormat::D24S8,
            offset: 0,
            layout: crate::StorageLayout::Linear,
            mapping: bo.mapping(),
            stride: 2560,
            depth: 1.,
            stencil: 21,
        });
        plan.forward = forward::Policy::new(true);
        plan.forward.bound_work = true;
        plan.forward.clip_budget = true;
        plan.forward.corner_budget = true;
        plan.secondary = vec![None; draws.len()];
        let mut budget = OpaqueBands::new(size, 21).unwrap();
        for (i, d) in draws.iter().enumerate() {
            if i % 4 == 2 {
                plan.forward.clear_pair(i).unwrap();
            }
            let state = &mut plan.states[i];
            if plan.forward.clear(i) {
                *state = crate::RectClear {
                    color_mask: 15,
                    depth: depth.map(|_| 0.5),
                    ..Default::default()
                }
                .state(depth.is_some())
                .unwrap();
            } else {
                plan.textures[i] = Some(TextureInfo::probe(a.mapping()));
                plan.secondary[i] = Some(&view);
                state.uv = Some([[0., 0.], [1., 0.], [1., 1.]]);
                state.flip_y = depth.is_some();
                assert!(budget.include(&p, state, &[d.triangle.points]));
            }
        }
        plan.forward.bands = Some(budget);
        plan.link_blends().unwrap();
        let rows = budget.rows().unwrap();
        let textures = [&b, &source, &a];
        device
            .check_bands(&plan, rows, &dst, &textures, depth)
            .unwrap();
        let maps = [&g, &f, &c, &h, &dst].map(Buffer::mapping);
        let sealed = partition(&plan, rows, maps, 0x209).unwrap();
        let mut pins = vec![&g, &c, &h, &b, &source, &a, &f, &dst];
        pins.extend(depth);
        let verify = |pins: &[&Buffer]| sealed.verify_pins(device.id(), pins, 6);
        verify(&pins).unwrap();
        assert_eq!(sealed.vertex.handles(), [3, 4, 7, 8, 9, 10]);
        for job in &sealed.jobs {
            assert_eq!(
                job.handles(),
                if depth.is_some() {
                    &[2, 3, 4, 5, 6, 7, 8, 9, 10][..]
                } else {
                    &[2, 3, 4, 5, 7, 8, 9, 10][..]
                }
            );
        }
        // Every missing descriptor, storage or attachment must fail even
        // when the remaining pins have valid addresses on this render file.
        for i in 0..pins.len() {
            let mut missing = pins.clone();
            missing.remove(i);
            assert!(verify(&missing).is_err());
        }
        let stale = Buffer::retirement_fixture_at(&device, source.handle());
        pins[4] = &stale;
        assert!(verify(&pins).is_err());
        // Even a count within the permit must match the exact row proof.
        for n in [5, 7, 10, 15, 30] {
            let invalid_rows = Rows::new(size, n).unwrap();
            if invalid_rows == rows {
                continue;
            }
            assert!(
                device
                    .check_bands(&plan, invalid_rows, &dst, &textures, depth)
                    .is_err()
            );
        }
        assert!(
            device
                .check_bands(&plan, rows, &dst, &[&dst], depth)
                .is_err()
        );
        assert!(
            device
                .check_bands(&plan, rows, &dst, &textures, Some(&a))
                .is_err()
        );
        plan.sampled_planes.push(&source);
        assert!(
            device
                .check_bands(&plan, rows, &dst, &textures, depth)
                .is_err()
        );
    }
}

// Inject a rejection at each possible boundary of a complete stream
// permit. The real issue loop reserves everything before writing memory.
#[test]
fn a_partial_prefix_is_never_replayed_and_unused_tickets_are_released() {
    use crate::submit::SINGLE;
    use std::rc::Rc;
    let p = gradient().unwrap();
    let size = [640, 480];
    let draws = [BatchDraw {
        program: &p,
        uniforms: &[1.; 6],
        triangle: Triangle {
            size,
            stride: 2560,
            ..INPUT
        },
    }; 2];
    let mut plan = Plan::new(&draws).unwrap();
    plan.link_blends().unwrap();
    let sealed = partition(
        &plan,
        Rows::new(size, 6).unwrap(),
        [1, 2, 3, 4, 5].map(|n| mapping(n, 2 << 20)),
        0x209,
    )
    .unwrap();
    assert_eq!(sealed.jobs.len() + 1, SINGLE);
    let failure = || io::Error::from_raw_os_error(libc::ENOMEM);
    let lease = Rc::new(());
    for fail in 0..SINGLE {
        let result = sealed.issue(
            || {
                if Rc::strong_count(&lease) > fail {
                    Err(failure())
                } else {
                    Ok(lease.clone())
                }
            },
            || panic!("upload before full reservation"),
            |_, _, _: Option<&()>| panic!("partial reservation submitted"),
        );
        assert_eq!(result.unwrap_err().raw_os_error(), Some(libc::ENOMEM));
        assert_eq!(Rc::strong_count(&lease), 1);
    }
    // Failure at upload, every individual ioctl, and successful completion.
    for fail in 0..=SINGLE + 1 {
        let mut calls = 0usize;
        let result = sealed.issue(
            || Ok(lease.clone()),
            || {
                assert_eq!(Rc::strong_count(&lease), SINGLE + 1);
                if fail == 0 { Err(failure()) } else { Ok(()) }
            },
            |job, _ticket, prior: Option<&u64>| {
                let mut roots = std::iter::once(&sealed.vertex).chain(&sealed.jobs);
                assert_eq!(job.jc(), roots.nth(calls).unwrap().jc());
                let prev = calls.checked_sub(1).map(|i| {
                    if i == 0 {
                        sealed.vertex.jc()
                    } else {
                        sealed.jobs[i - 1].jc()
                    }
                });
                assert_eq!(prior.copied(), prev);
                calls += 1;
                if calls == fail {
                    Err(failure())
                } else {
                    Ok(job.jc())
                }
            },
        );
        assert_eq!(Rc::strong_count(&lease), 1);
        assert_eq!(calls, fail.min(SINGLE));
        if fail > SINGLE {
            assert_eq!(result.unwrap(), sealed.jobs.last().unwrap().jc());
        } else {
            assert_eq!(result.unwrap_err().raw_os_error(), Some(libc::ENOMEM));
        }
    }
}
