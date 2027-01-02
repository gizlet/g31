//! Inject only GEM identities and completion. Keep the clear expansion,
//! shader linker, actual job encoding and both address proofs.
use super::*;
use crate::{
    Occlusion, RectClear, SampledImage, Status,
    submit::faults::{batch_retirement, fixture, test_fence},
    triangle::{INPUT, pass, ptr, raster::ImageView},
};
use g31_compiler::graphics::{compile_sampled_fragment, compile_uv_vertex, link};
use std::collections::VecDeque;

fn program() -> Program {
    let vs=compile_uv_vertex("#version 300 es\nin vec2 pos;in vec2 uv;out vec2 v;void main(){v=uv;gl_Position=vec4(pos,0.0,1.0);}").unwrap();
    let fs=compile_sampled_fragment("#version 300 es\nprecision highp float;in vec2 v;uniform sampler2D a;uniform sampler2D b; uniform vec4 tint;out vec4 frag;void main(){frag=(texture(a,v)+texture(b,v))*tint;}").unwrap();
    link(&vs, &fs).unwrap()
}
fn texture(d: &Device, id: u32) -> SampledImage {
    let buffer = Buffer::batch_fixture(d, id, MemoryKind::Data, 4096);
    SampledImage::new(ImageView {
        info: TextureInfo::probe(buffer.mapping()),
        buffer,
        source: None,
        attachment_load: false,
        second: None,
    })
}
fn attachment(buffer: &Buffer) -> ColorAttachment<'_> {
    ColorAttachment {
        buffer,
        size: [640, 480],
        stride: 2560,
        bgra: false,
    }
}
fn depth(buffer: &Buffer) -> DepthStencil<'_> {
    DepthStencil {
        format: crate::DepthFormat::D24S8,
        offset: 0,
        buffer,
        stride: 2560,
        clear_depth: 1.,
        clear_stencil: 0,
    }
}
fn clear(n: u8) -> RectClear {
    RectClear {
        color: [n, 5, 7, 255].into(),
        color_mask: 15,
        depth: Some(f32::from(n) / 255.),
        stencil: Some((n, 255)),
        ..RectClear::default()
    }
}

#[test]
fn joining_respects_the_existing_row_limit_and_declines_before_submission() {
    let d = fixture().with_forward_pixel_kill().with_corner_budget();
    let color = Buffer::batch_fixture(&d, 8, MemoryKind::Data, 2560 * 480);
    let z = Buffer::batch_fixture(&d, 9, MemoryKind::Data, 2560 * 480);
    let dst = attachment(&color);
    let p = program();
    let image = d.sample_pair(&texture(&d, 12), &texture(&d, 13)).unwrap();
    let pair = pass::quad(
        dst,
        [0; 4].into(),
        &p,
        &[1.; 4],
        Some(&image),
        RasterState::default(),
    );
    let mut ops = Vec::new();
    let mut chosen = None;
    for i in 0..32 {
        if i != 0 {
            ops.push(RenderOp::Clear(clear(i)));
        }
        ops.extend(pair.map(RenderOp::Draw));
        if let Some(budget) = band_budget(&ops, dst.size, true, 2, NonZeroU32::MAX) {
            chosen = budget.rows();
            break;
        }
    }
    let rows = chosen.expect("a joined two-segment workload");
    assert!((2..=3).contains(&rows.jobs()));
    let limit = NonZeroU32::new(2).unwrap();
    assert_ne!(rows.limited(limit), rows);
    assert!(
        d.try_render_banded_batch_at(dst, 0, [0; 4].into(), &ops, Some(depth(&z)), true, 2, limit)
            .unwrap()
            .is_none()
    );
    assert!(band_budget(&ops, dst.size, true, 1, NonZeroU32::MAX).is_none());
    let RenderOp::Clear(c) = &mut ops[2] else {
        panic!()
    };
    c.color_mask = 7;
    assert!(band_budget(&ops, dst.size, true, 2, NonZeroU32::MAX).is_none());
    ops[2] = RenderOp::Clear(clear(1));
    let RenderOp::Draw(r) = ops.last_mut().unwrap() else {
        panic!()
    };
    r.draw.triangle.points[0][0] = 0.5;
    assert!(band_budget(&ops, dst.size, true, 2, NonZeroU32::MAX).is_none());
}

#[test]
fn scoped_view_rejects_nonlocal_inputs_and_incomplete_clear_boundaries() {
    let base = fixture().with_batch_pool(&BatchPool::new());
    let buffer = Buffer::batch_fixture(&base, 8, MemoryKind::Data, 2560 * 480);
    let z = Buffer::batch_fixture(&base, 9, MemoryKind::Data, 2560 * 480);
    let dst = attachment(&buffer);
    let zs = Some(depth(&z));
    let p = program();
    let image = base
        .sample_pair(&texture(&base, 12), &texture(&base, 13))
        .unwrap();
    let mut r = pass::quad(
        dst,
        [0; 4].into(),
        &p,
        &[1.; 4],
        Some(&image),
        RasterState::default(),
    )[0];
    let c = clear(3);
    let normal = [RenderOp::Draw(r), RenderOp::Clear(c), RenderOp::Draw(r)];
    let selected = |color, zs, ops: &[RenderOp<'_>]| {
        base.for_clear_batch(color, ops, zs, false)
            .1
            .pool
            .unwrap()
            .ordered
    };
    assert!(selected(dst, zs, &normal));
    assert!(!base.1.pool.as_ref().unwrap().ordered);
    assert!(!selected(dst, None, &normal));
    assert!(!selected(
        ColorAttachment { bgra: true, ..dst },
        zs,
        &normal
    ));
    assert!(!selected(dst, Some(depth(&buffer)), &normal));
    assert!(!selected(dst, zs, &normal[..1]));
    assert!(!selected(dst, zs, &normal[1..]));
    assert!(!selected(dst, zs, &normal[..2]));
    assert!(!selected(
        dst,
        zs,
        &[normal[0], normal[1], normal[1], normal[2]]
    ));
    for bad in [
        RectClear {
            scissor: Some([0, 0, 2, 2]),
            ..c
        },
        RectClear { color_mask: 3, ..c },
        RectClear {
            stencil: Some((4, 0xfe)),
            ..c
        },
        RectClear {
            depth: Some(f32::NAN),
            ..c
        },
    ] {
        assert!(!selected(
            dst,
            zs,
            &[normal[0], RenderOp::Clear(bad), normal[2]]
        ));
    }
    let q = Occlusion::inert(&base, 11);
    r.occlusion = Some(&q);
    assert!(!selected(
        dst,
        zs,
        &[RenderOp::Draw(r), normal[1], normal[2]]
    ));
    r.occlusion = None;
    let mut load = image.clone();
    load.attachment_load = true;
    r.texture = Some(&load);
    assert!(!selected(
        dst,
        zs,
        &[RenderOp::Draw(r), normal[1], normal[2]]
    ));
    let mut oversized = vec![normal[0]; 128];
    oversized[10] = normal[1];
    assert!(!selected(dst, zs, &oversized));
    let mut costly = vec![normal[0]; 64];
    costly[1] = normal[1];
    assert!(!selected(dst, zs, &costly));
}

fn trial(enabled: bool) -> Vec<Vec<u8>> {
    let p = program();
    let bucket = BatchPool::with_retained_heaps();
    let d = fixture().with_forward_pixel_kill().with_batch_pool(&bucket);
    let colors =
        [32, 33].map(|id| Buffer::batch_fixture(&d, id, MemoryKind::Data, 2560 * 480 + 64));
    let depths = [34, 35].map(|id| Buffer::batch_fixture(&d, id, MemoryKind::Data, 2560 * 480));
    let image = d.sample_pair(&texture(&d, 40), &texture(&d, 41)).unwrap();
    let mut delayed: VecDeque<Box<dyn FnOnce()>> = VecDeque::new();
    let mut previous = [None; 2];
    let mut allocated = 0;
    let mut frames = Vec::new();
    for phase in 0..6 {
        let slot = phase % 2;
        if delayed.len() == 2 {
            delayed.pop_front().unwrap()();
        }
        let dst = attachment(&colors[slot]);
        let ds = depth(&depths[slot]);
        let pin = dst.buffer.begin_image_write(Some(ds.buffer)).unwrap();
        let initial = [phase as u8, 4, 13, 255];
        let values = std::array::from_fn::<_, 3, _>(|i| [phase as f32 + i as f32; 4]);
        let mut ops = Vec::new();
        let uv = Some([[0., 0.], [1., 0.], [0., 1.]]);
        for (n, tint) in values.iter().enumerate() {
            if n > 0 {
                ops.push(RenderOp::Clear(clear((phase + n * 7) as u8)));
            }
            ops.extend(
                pass::quad(
                    dst,
                    initial.into(),
                    &p,
                    tint,
                    Some(&image),
                    RasterState {
                        uv,
                        ..Default::default()
                    },
                )
                .map(RenderOp::Draw),
            );
        }
        let once = if enabled {
            d.for_clear_batch(dst, &ops, Some(ds), false)
        } else {
            d.clone()
        };
        assert_eq!(once.1.pool.as_ref().unwrap().ordered, enabled);
        let fill = |n: usize| clear((phase + n * 7) as u8).color.to_floats();
        let fills = [fill(1), fill(2)];
        let mut policy = forward::Policy::new(once.1.forward_pixels);
        let mut draws = Vec::new();
        for op in &ops {
            match op {
                RenderOp::Draw(r) => draws.push(*r),
                RenderOp::Clear(c) => {
                    policy.clear_pair(draws.len()).unwrap();
                    let id = usize::from(draws.len() > 2);
                    draws.extend(pass::quad(
                        dst,
                        initial.into(),
                        pass::clear_shader().unwrap(),
                        &fills[id],
                        None,
                        c.state(true).unwrap(),
                    ));
                }
            }
        }
        let commands: Vec<_> = draws.iter().map(|r| r.draw).collect();
        let mut plan = Plan::new(&commands).unwrap();
        plan.forward = policy;
        plan.depth = Some(DepthInfo::from(ds));
        plan.output_offset = 64;
        for (i, r) in draws.iter().enumerate() {
            plan.states[i] = r.state;
            if let Some(t) = r.texture {
                plan.bind_texture(i, t).unwrap();
            }
        }
        plan.link_blends().unwrap();
        let base = 8 + slot as u32 * 8;
        let mut next = base;
        let job = acquire(
            &once,
            &plan,
            (draws.len() * GEOMETRY_BYTES) as u32,
            false,
            &[],
            |size, kind| {
                let b = Buffer::batch_fixture(&d, next, kind, size);
                allocated += 1;
                next += 1;
                Ok(b)
            },
        )
        .unwrap();
        let hit = enabled && phase >= 2;
        assert_eq!(job.cache.hit(), hit);
        assert_eq!(job.cache.pool.is_some(), enabled);
        let [g, f, c, h] =
            [&job.geometry, &job.fragment, &job.code, &job.heap].map(Buffer::mapping);
        if let Some(old) = previous[slot] {
            assert_eq!(old == [g, f, c, h], hit);
        }
        previous[slot] = Some([g, f, c, h]);
        let mut packet = plan
            .encode(
                Addresses {
                    geometry: g.gpu_va,
                    fragment: f.gpu_va,
                    code: c.gpu_va,
                    heap: h.gpu_va,
                    target: dst.buffer.gpu_va(),
                },
                0x209,
            )
            .unwrap();
        let maps = [g, f, c, h, dst.buffer.mapping()];
        let check = |pkt: &Packet| -> io::Result<[Vec<u32>; 2]> {
            let (s, vt, fs) = plan.graph(pkt, maps)?;
            Ok([
                s.check(&vt).map_err(io::Error::other)?.handles().to_vec(),
                s.check(&fs).map_err(io::Error::other)?.handles().to_vec(),
            ])
        };
        assert_eq!(
            check(&packet).unwrap(),
            [
                vec![base, base + 2, base + 3, 40, 41],
                vec![
                    base,
                    base + 1,
                    base + 2,
                    base + 3,
                    32 + slot as u32,
                    34 + slot as u32,
                    40,
                    41
                ]
            ]
        );
        assert_eq!(packet.draws.len(), 10);
        for (i, g) in packet.draws.iter().enumerate() {
            let clear = matches!(i, 2 | 3 | 6 | 7);
            assert_eq!(ptr(g, 528) as u32, if clear { 0x82200 } else { 0x182a00 });
        }
        for (i, byte) in [(0, 352), (2, 530), (3, 548), (4, 360), (6, 552), (8, 264)] {
            packet.draws[i][byte] ^= 1;
            assert!(check(&packet).is_err(), "draw={i} byte={byte}");
            packet.draws[i][byte] ^= 1;
        }
        let mut bytes = packet.draws.as_flattened().to_vec();
        bytes.extend_from_slice(&packet.fragment[..plan.fragment_bytes()]);
        bytes.extend_from_slice(&plan.code);
        frames.push(bytes);

        let buffers = [
            &job.geometry,
            &job.code,
            &job.heap,
            &image.buffer,
            &image.second.as_ref().unwrap().buffer,
        ];
        let (vt, a) = batch_retirement(&d, &buffers, vec![]);
        let (fs, b) = batch_retirement(
            &d,
            &[
                &job.geometry,
                &job.fragment,
                &job.code,
                &job.heap,
                dst.buffer,
                ds.buffer,
                buffers[3],
                buffers[4],
            ],
            vec![vt],
        );
        job.cache
            .publish(&job.geometry, &job.fragment, job.code, job.heap, &fs);
        delayed.push_back(Box::new(move || {
            a(Status::Success);
            b(Status::Success);
            pin.complete();
        }));
        assert!(dst.buffer.image_read().is_err());
    }
    for retire in delayed {
        retire();
    }
    assert_eq!(allocated, if enabled { 8 } else { 24 });
    assert!(frames.windows(2).all(|w| w[0] != w[1]));
    frames
}
#[test]
fn interleaved_clears_keep_all_uploads_and_pins_through_two_in_flight_passes() {
    let off = trial(false);
    let on = trial(true);
    for (a, b) in off.iter().zip(&on) {
        assert!(a == b);
    }
}
#[test]
fn ordered_passes_cannot_reuse_a_packed_slot_or_incoming_work() {
    let bucket = BatchPool::new();
    let d = fixture().with_batch_pool(&bucket);
    let p = crate::triangle::gradient().unwrap();
    let raw = [BatchDraw {
        program: &p,
        uniforms: &[1.; 6],
        triangle: INPUT,
    }; 6];
    let mut plan = Plan::new(&raw).unwrap();
    assert!(!eligible(&plan, false, &[], false));
    assert!(eligible(&plan, false, &[], true));
    let f = test_fence(&d, Status::Success);
    assert!(!eligible(&plan, false, &[&f], true));
    assert!(!eligible(&plan, true, &[], true));
    plan.suballocated = true;
    assert!(!eligible(&plan, false, &[], true));
    plan.suballocated = false;
    plan.mode = SampleMode::Resolve4;
    assert!(!eligible(&plan, false, &[], true));
    let sizes = Lengths {
        geometry: 6 * GEOMETRY_BYTES as u32,
        fragment: CLEAR_BYTES as u32,
        heap: HEAP_BYTES,
        separate_heap: false,
        ordered: false,
    };
    let mut h = 16;
    let job = checkout(&d, sizes, b"uniform", true, |size, kind| {
        let b = Buffer::batch_fixture(&d, h, kind, size);
        h += 1;
        Ok(b)
    })
    .unwrap();
    job.cache
        .publish(&job.geometry, &job.fragment, job.code, job.heap, &f);
    drop((job.geometry, job.fragment));
    assert!(
        bucket
            .take(
                &d,
                Lengths {
                    ordered: true,
                    ..sizes
                },
                b"uniform"
            )
            .is_none()
    );
    assert!(bucket.take(&d, sizes, b"uniform").is_some());
}
