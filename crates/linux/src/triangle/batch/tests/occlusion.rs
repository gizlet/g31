use super::*;
use crate::submit::faults::{fixture, test_fence};
use crate::{Occlusion, Status, triangle::occlusion::Batch};
use g31_bifrost::occlusion::{DRAW, MASK, POINTER};

#[test]
fn mixed_queries_pin_each_report_in_both_jobs_and_preserve_independent_tails() {
    let d = fixture();
    let p = gradient().unwrap();
    let a = Occlusion::inert(&d, 33);
    let same = a.clone();
    let b = Occlusion::inert(&d, 34);
    let ids = [None, Some(&a), Some(&b), Some(&same), None];
    let draws = ids.map(|occlusion| RasterDraw {
        extra: None,
        occlusion,
        texture: None,
        state: RasterState::default(),
        draw: BatchDraw {
            program: &p,
            triangle: INPUT,
            uniforms: &[1.; 6],
        },
    });
    let raw = draws.map(|d| d.draw);
    let mut plan = Plan::new(&raw).unwrap();
    plan.queries = Batch::capture(&d, &draws).unwrap();
    assert_eq!(plan.queries.buffers().len(), 2);
    let mut maps = map();
    maps[0].size = 65536;
    for m in &mut maps {
        m.file = d.id();
    }
    let mut packet = plan.encode(BASE, 0x809).unwrap();
    for (i, g) in packet.draws.iter().enumerate() {
        let mode = ptr(g, DRAW) as u32 & MASK;
        assert_eq!(mode, if ids[i].is_some() { MASK } else { 0 });
        let expected = plan.queries.at(i).map_or(0, |q| q.mapping.gpu_va);
        assert_eq!(ptr(g, POINTER), expected);
    }
    let (mut s, vt, fs) = plan.graph(&packet, maps).unwrap();
    assert_eq!(s.check(&vt).unwrap().handles(), [1, 3, 4, 33, 34]);
    assert_eq!(s.check(&fs).unwrap().handles(), [1, 2, 3, 4, 5, 33, 34]);
    let binding = plan.queries.at(1).unwrap();
    s.remove(binding.mapping.bo()).unwrap();
    assert!(s.check(&vt).is_err() && s.check(&fs).is_err());
    s.insert(Mapping {
        generation: binding.mapping.generation + 1,
        ..binding.mapping
    })
    .unwrap();
    assert!(s.check(&vt).is_err() && s.check(&fs).is_err());
    for i in 0..ids.len() {
        for (at, flip) in [(DRAW, 8), (POINTER, 8), (POINTER + 4, 1), (64, 8), (168, 8)] {
            packet.draws[i][at] ^= flip;
            assert!(plan.graph(&packet, maps).is_err());
            packet.draws[i][at] ^= flip;
        }
    }
    let mut wrong = maps;
    wrong[4].reservation = binding.mapping.reservation;
    assert!(plan.graph(&packet, wrong).is_err());
    let previous = test_fence(&d, Status::Success);
    let only_a = Batch::capture(&d, &draws[1..2]).unwrap();
    only_a.begin().unwrap().publish(&previous);
    let claims = plan.queries.begin().unwrap();
    let mut deps = Vec::new();
    claims.dependencies(&[], &mut deps).unwrap();
    assert_eq!(deps.len(), 1);
    assert_eq!(deps[0].id(), previous.id());
    let shared = test_fence(&d, Status::Success);
    claims.publish(&shared);
    let only_b = Batch::capture(&d, &draws[2..3]).unwrap();
    for query in [&only_a, &only_b] {
        let next = query.begin().unwrap();
        let mut deps = Vec::new();
        next.dependencies(&[], &mut deps).unwrap();
        assert_eq!(deps.len(), 1);
        assert_eq!(deps[0].id(), shared.id());
        next.publish(&shared);
    }
    let foreign = fixture();
    assert!(Batch::capture(&foreign, &draws).is_err());
}
