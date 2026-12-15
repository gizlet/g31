use g31_execution::{
    Access, Buffers, Descriptor, Device, Error, ImageRange, Mode, Recorder, Stage, Submit,
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};

fn read() -> Access {
    Access {
        allocation: 1,
        reservation: 2,
        bytes: 0..16,
        image: None,
        stage: Stage::Vertex,
        mode: Mode::Read,
        owner: Some(0),
    }
}

#[test]
fn res_13_reservations_are_distinct_from_order_and_visibility() {
    let input = read();
    let mut out = Access {
        mode: Mode::Write,
        stage: Stage::Compute,
        ..read()
    };
    assert!(input.before(&input).implicit_reservation);
    assert!(!input.before(&input).execution);
    assert!(input.before(&out).execution);
    assert!(!input.before(&out).memory);
    assert!(out.before(&input).memory);
    assert!(out.before(&out).memory);
    out.bytes = 16..32;
    assert!(!out.before(&input).execution);
    out.allocation = 3;
    out.bytes = 0..16;
    assert!(out.before(&input).implicit_reservation);
    assert!(!out.before(&input).execution);
    out.reservation = 3;
    assert_eq!(out.before(&input), Default::default());
}

#[test]
fn alias_image_overlap_layout_and_queue_family() {
    let first = Access {
        image: Some(ImageRange {
            image: 1,
            aspects: 1,
            mips: 0..2,
            layers: 0..3,
            layout: 2,
        }),
        ..read()
    };
    let mut next = first.clone();
    next.owner = Some(1);
    next.image.as_mut().unwrap().layout = 3;
    let h = first.before(&next);
    assert!(h.execution && h.ownership && h.layout);
    next.image.as_mut().unwrap().mips = 2..3;
    assert!(!first.before(&next).execution);
    next.image.as_mut().unwrap().image = 2;
    assert!(first.before(&next).execution);
}

#[test]
fn vk_04_dynamic_range_captured_late_binding_per_submit_private_scratch() {
    let mut pool = Buffers::new(16);
    let old = pool.create(1, b"xAK", false).unwrap();
    let late = pool.create(2, b"B", false).unwrap();
    let mut stream = Recorder::new(32);
    let dynamic = stream.capture(old.snapshot(), 1..3).unwrap();
    let slot = Descriptor {
        set: 1,
        binding: 0,
        element: 2,
    };
    let descriptor = stream.late(slot, 0..1).unwrap();
    let scratch = stream.scratch(3, 1).unwrap();
    assert_eq!(stream.scratch(16, 16).unwrap(), 16..32);
    assert_eq!(stream.scratch(1, 8), Err(Error::BudgetExceeded));
    assert_eq!(stream.scratch(1, usize::MAX), Err(Error::InvalidAlignment));
    stream
        .record(
            dynamic,
            &[Access {
                mode: Mode::Write,
                ..read()
            }],
        )
        .unwrap();
    stream.record(descriptor, &[read()]).unwrap();
    let commands = stream.seal();
    let (_, src, dst, hazard) = commands.dependencies(1).unwrap().next().unwrap();
    assert!(hazard.memory && src.stage == dst.stage);
    pool.update(1, 1, b"!!").unwrap();
    let resolve = |d| {
        assert_eq!(slot, d);
        Ok(late.snapshot())
    };
    let mut first = commands.resolve(resolve).unwrap().instantiate().unwrap();
    pool.update(2, 0, b"C").unwrap();
    let mut second = commands.resolve(resolve).unwrap().instantiate().unwrap();
    first.scratch()[scratch.clone()].copy_from_slice(b"xyz");
    assert_eq!(second.scratch()[scratch], [0; 3]);
    assert_eq!(first.view(dynamic).unwrap(), b"AK");
    assert_eq!(first.view(descriptor).unwrap(), b"B");
    assert_eq!(second.view(dynamic).unwrap(), b"AK");
    assert_eq!(second.view(descriptor).unwrap(), b"C");
}

#[test]
fn obj_02_in_flight_submit_outlives_pool_and_application_references() {
    let mut pool = Buffers::new(2);
    let mut stream = Recorder::new(16);
    let view = stream
        .capture(pool.create(1, b"AK", false).unwrap().snapshot(), 0..2)
        .unwrap();
    stream.record(view, &[]).unwrap();
    let work = stream.seal().resolve(|_| unreachable!()).unwrap();
    pool.delete(1).unwrap();
    let device = Device::new(1, 1).unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let poll = done.clone();
    let (tx, rx) = mpsc::channel();
    let ticket = work
        .submit(&device, Submit::default(), move |instance| {
            tx.send(instance.view(view)?.to_vec()).unwrap();
            Ok(Box::new(move || Ok(poll.load(Ordering::Acquire))))
        })
        .unwrap();
    assert_eq!(rx.recv_timeout(Duration::from_secs(3)).unwrap(), b"AK");
    assert_eq!(pool.stats().live, 2);
    done.store(true, Ordering::Release);
    ticket.wait(Duration::from_secs(3)).unwrap();
    assert_eq!(pool.stats().live, 0);
}
