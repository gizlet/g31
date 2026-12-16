use super::*;
use crate::{Address, Device, Mapping, Submit};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

const LIMIT: Duration = Duration::from_secs(5);

fn graph(generation: u64) -> RenderGraph {
    let mut space = AddressSpace::new(9);
    let mut node = |handle: u32| {
        Address::new(
            space
                .insert(Mapping {
                    file: 9,
                    handle,
                    generation,
                    gpu_va: (48 << 20) + 4096 * u64::from(handle),
                    size: 4096,
                    reservation: generation,
                    bda: false,
                })
                .unwrap(),
            0,
            64,
        )
    };
    let vt = node(1);
    let fs = node(2);
    let shader = node(3);
    let mut first = Chain::new(vt);
    let mut second = Chain::new(fs);
    first.reference(vt, shader, space.resolve(shader).unwrap());
    second.reference(fs, shader, space.resolve(shader).unwrap());
    (space, first, second)
}

fn queued(pool: &BatchEncoder, graph: RenderGraph) -> BatchProof {
    let BatchDispatch::Queued(proof) = pool.dispatch(graph) else {
        panic!("expected capacity");
    };
    proof
}

#[test]
fn whole_pair_or_error_and_last_client_drains_without_a_receiver() {
    static LOCAL: Registry = Mutex::new(None);
    let a = BatchEncoder::acquire(&LOCAL, run).unwrap();
    let b = BatchEncoder::acquire(&LOCAL, |_| panic!("duplicate worker")).unwrap();
    let c = b.clone();
    for first in [false, true] {
        let mut bad = graph(3);
        let slot = if first { &mut bad.1 } else { &mut bad.2 };
        slot.writes_timestamp = true;
        assert!(matches!(
            queued(&a, bad).finish(),
            Err(Error::MissingCycleCounter)
        ));
    }
    drop(b);
    drop(a);
    let pending = queued(&c, graph(4));
    drop(c);
    assert!(LOCAL.lock().unwrap().is_none());
    let [vt, fs] = pending.finish().unwrap();
    assert_eq!(vt.handles(), &[1, 3]);
    assert_eq!(fs.handles(), &[2, 3]);
    for slot in [vt, fs] {
        assert_eq!(slot.generations(), &[4, 4]);
    }
    let next = BatchEncoder::acquire(&LOCAL, run).unwrap();
    drop(queued(&next, graph(5)));
    drop(next);
    assert!(LOCAL.lock().unwrap().is_none());
}

#[test]
fn wait_12_full_cpu_lane_does_not_hold_the_timeline_or_fence_thread() {
    static LOCAL: Registry = Mutex::new(None);
    // Gate one active job, fill the only waiting slot and keep it full
    // until all four ways of advancing or cancelling have been exercised.
    let (entered, active) = mpsc::channel();
    let (resume, gate) = mpsc::channel();
    let pool = BatchEncoder::acquire(&LOCAL, move |rx| {
        let job = rx.recv_timeout(LIMIT).unwrap();
        entered.send(()).unwrap();
        gate.recv_timeout(LIMIT).unwrap();
        let _ = job.reply.send(prove(job.graph));
        run(rx);
    })
    .unwrap();
    let one = queued(&pool, graph(1));
    active.recv_timeout(LIMIT).unwrap();
    let two = queued(&pool, graph(2));
    for case in 0..4 {
        let BatchDispatch::Direct((space, vt, fs)) = pool.dispatch(graph(3 + case)) else {
            panic!("admitted an extra graph");
        };
        assert_eq!(space.check(&vt).unwrap().generations(), &[3 + case; 2]);
        assert_eq!(space.check(&fs).unwrap().generations(), &[3 + case; 2]);
        let device = Device::new(1, 1).unwrap();
        let start = device.timeline(0);
        let end = device.timeline(0);
        let threshold = (1 << 48) + case;
        let credit = Arc::new(AtomicBool::new(false));
        let signal = credit.clone();
        let (launched, seen) = mpsc::channel();
        let ticket = device
            .submit(
                Submit {
                    waits: vec![start.at(threshold)],
                    signals: vec![end.at(threshold)],
                    ..Default::default()
                },
                move || {
                    launched.send(()).unwrap();
                    Ok(Box::new(move || Ok(credit.load(Ordering::Acquire))))
                },
            )
            .unwrap();
        assert_eq!(device.stats().active, 0);
        match case {
            0 => device.host_signal(start.at(threshold)).unwrap(),
            1 => thread::scope(|s| {
                s.spawn(|| device.host_signal(start.at(threshold)).unwrap());
            }),
            2 => {
                device
                    .sync(Submit {
                        queue: 1,
                        signals: vec![start.at(threshold)],
                        ..Default::default()
                    })
                    .unwrap()
                    .wait(LIMIT)
                    .unwrap();
            }
            _ => {
                device.lose();
                assert_eq!(ticket.wait(LIMIT), Err(Error::DeviceLost));
                assert_eq!(end.value(), 0);
                assert!(seen.try_recv().is_err());
                continue;
            }
        }
        seen.recv_timeout(LIMIT).unwrap();
        assert_eq!(end.value(), 0);
        assert_eq!(ticket.wait(Duration::ZERO), Err(Error::Timeout));
        signal.store(true, Ordering::Release);
        ticket.wait(LIMIT).unwrap();
        assert_eq!(end.value(), threshold);
        assert_eq!(device.stats().peak_active, 1);
    }
    resume.send(()).unwrap();
    for (job, id) in [(one, 1), (two, 2)] {
        for slot in job.finish().unwrap() {
            assert_eq!(slot.generations(), &[id; 2]);
        }
    }
}
