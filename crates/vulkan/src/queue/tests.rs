use super::*;
use std::time::Duration;

const LIMIT: Duration = Duration::from_secs(4);

fn queue() -> Queue {
    Queue {
        service: Device::new(16, 1).unwrap(),
        domain: Arc::new(Mutex::new(())),
        render: None,
        vk_session: None,
        submit_seq: AtomicU64::new(0),
    }
}

fn pool(queue: &Queue) -> Pool {
    queue
        .pool(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
        .unwrap()
}

fn primary(pool: &mut Pool, flags: Usage, child: Option<&Arc<Buffer>>) -> Arc<Buffer> {
    let primary = pool.allocate(Level::PRIMARY).unwrap();
    primary.begin(flags).unwrap();
    if let Some(child) = child {
        primary.execute(child).unwrap();
    }
    primary.end().unwrap();
    primary
}

#[test]
fn one_time_submission_transitions_and_pool_reset_atomicity() {
    let q = queue();
    let mut pool = pool(&q);
    let a = primary(&mut pool, Usage::empty(), None);
    let b = primary(&mut pool, Usage::ONE_TIME_SUBMIT, None);
    let wait = q.sync().timeline(0);
    let work = q
        .submit(
            std::slice::from_ref(&b),
            Submit {
                waits: vec![wait.at(1)],
                ..Submit::default()
            },
        )
        .unwrap();
    assert_eq!(b.state(), State::Pending);
    assert_eq!(pool.reset(), Err(Error::Busy));
    assert_eq!(pool.free(&b), Err(Error::Busy));
    assert_eq!(b.begin(Usage::empty()), Err(Error::Busy));
    assert_eq!(a.state(), State::Executable);
    assert!(matches!(
        q.submit(std::slice::from_ref(&b), Submit::default()),
        Err(Error::Busy)
    ));
    q.sync().host_signal(wait.at(1)).unwrap();
    work.wait(LIMIT).unwrap();
    assert_eq!(b.state(), State::Invalid);
    assert!(
        q.submit(std::slice::from_ref(&b), Submit::default())
            .is_err()
    );
    pool.reset().unwrap();
    assert_eq!(b.state(), State::Initial);
    assert_eq!(a.state(), State::Initial);
}

#[test]
fn vk_04_two_primaries_share_secondary_until_last_completion() {
    let q = queue();
    let mut commands = pool(&q);
    let mut helpers = pool(&q);
    let s = helpers.allocate(Level::SECONDARY).unwrap();
    s.begin(Usage::SIMULTANEOUS_USE).unwrap();
    s.end().unwrap();
    let a = primary(&mut commands, Usage::empty(), Some(&s));
    let b = primary(&mut commands, Usage::empty(), Some(&s));
    let timeline = q.sync().timeline(0);
    let submit = |cmd: &Arc<Buffer>, point| {
        q.submit(
            std::slice::from_ref(cmd),
            Submit {
                waits: vec![timeline.at(point)],
                ..Submit::default()
            },
        )
        .unwrap()
    };
    let x = submit(&a, 1);
    let y = submit(&b, 2);
    q.sync().host_signal(timeline.at(1)).unwrap();
    x.wait(LIMIT).unwrap();
    assert_eq!(a.state(), State::Executable);
    assert_eq!(b.state(), State::Pending);
    assert_eq!(s.state(), State::Pending);
    assert_eq!(s.reset(), Err(Error::Busy));
    q.sync().host_signal(timeline.at(2)).unwrap();
    y.wait(LIMIT).unwrap();
    assert_eq!(s.state(), State::Executable);
    s.reset().unwrap();
    assert_eq!(a.state(), State::Invalid);
    assert_eq!(b.state(), State::Invalid);
}

#[test]
fn non_simultaneous_secondary_invalidates_the_previous_primary() {
    let q = queue();
    let mut pool = pool(&q);
    let secondary = pool.allocate(Level::SECONDARY).unwrap();
    secondary.begin(Usage::empty()).unwrap();
    secondary.end().unwrap();
    let a = primary(&mut pool, Usage::empty(), Some(&secondary));
    let b = pool.allocate(Level::PRIMARY).unwrap();
    b.begin(Usage::empty()).unwrap();
    b.execute(&secondary).unwrap();
    assert_eq!(a.state(), State::Invalid);
    assert_eq!(b.execute(&secondary), Err(Error::InvalidSync));
    pool.free(&secondary).unwrap();
    assert_eq!(b.state(), State::Invalid);
    assert_eq!(secondary.state(), State::Freed);
    assert!(secondary.begin(Usage::empty()).is_err());
}

#[test]
fn invalid_submit_and_device_loss_release_all_command_buffers() {
    let q = queue();
    let mut pool = pool(&q);
    let a = primary(&mut pool, Usage::empty(), None);
    let b = pool.allocate(Level::PRIMARY).unwrap();
    assert!(
        q.submit(&[a.clone(), b.clone()], Submit::default())
            .is_err()
    );
    assert!(
        q.submit(&[a.clone(), a.clone()], Submit::default())
            .is_err()
    );
    assert_eq!(a.state(), State::Executable);
    assert_eq!(
        b.begin(Usage::SIMULTANEOUS_USE | Usage::ONE_TIME_SUBMIT),
        Err(Error::InvalidSync)
    );
    let sem = q.sync().binary();
    assert!(
        q.submit(
            std::slice::from_ref(&a),
            Submit {
                binary_waits: vec![sem],
                ..Submit::default()
            }
        )
        .is_err()
    );
    assert_eq!(a.state(), State::Executable);
    let t = q
        .submit(
            std::slice::from_ref(&a),
            Submit {
                waits: vec![q.sync().timeline(0).at(5)],
                ..Submit::default()
            },
        )
        .unwrap();
    q.sync().lose();
    assert_eq!(t.wait(LIMIT), Err(Error::DeviceLost));
    assert_eq!(a.state(), State::Invalid);
}

#[test]
fn recording_across_pools_and_simultaneous_execution() {
    let q = queue();
    for threads in [1, 2, 4] {
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut pool = q.pool(vk::CommandPoolCreateFlags::empty()).unwrap();
                    let cmd = primary(&mut pool, Usage::SIMULTANEOUS_USE, None);
                    assert_eq!(cmd.reset(), Err(Error::InvalidSync));
                    assert_eq!(cmd.begin(Usage::empty()), Err(Error::InvalidSync));
                    for _ in 0..32 {
                        let ticket = q
                            .submit(&[cmd.clone(), cmd.clone()], Submit::default())
                            .unwrap();
                        ticket.wait(LIMIT).unwrap();
                    }
                    drop(pool);
                    assert_eq!(cmd.state(), State::Freed);
                });
            }
        });
    }
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "explicit real G31 hardware submission, requires G31_RENDER_NODE"]
fn hardware_clear_via_primary_and_secondary() {
    use std::os::fd::AsFd;
    let path = std::env::var("G31_RENDER_NODE").unwrap();
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    let q = Queue::open(file.as_fd(), 4).unwrap();
    drop(file);
    let mut pool = pool(&q);
    let image = q.image(37, 19).unwrap();
    let first = [17, 20, 23, 255];
    let last = [123, 45, 231, 255];
    let secondary = pool.allocate(Level::SECONDARY).unwrap();
    secondary.begin(Usage::SIMULTANEOUS_USE).unwrap();
    secondary.clear(&image, last).unwrap();
    secondary.end().unwrap();
    let primary = pool.allocate(Level::PRIMARY).unwrap();
    primary.begin(Usage::empty()).unwrap();
    primary.clear(&image, first).unwrap();
    primary.execute(&secondary).unwrap();
    primary.end().unwrap();
    let done = q.sync().timeline(0);
    for i in 1..=2 {
        let submitted = q
            .submit(
                std::slice::from_ref(&primary),
                Submit {
                    signals: vec![done.at(i)],
                    ..Submit::default()
                },
            )
            .unwrap();
        submitted.wait(LIMIT).unwrap();
        assert_eq!(done.value(), i);
        let mut row = vec![0; image.stride() as usize];
        for y in 0..19 {
            image.read_row(y, &mut row).unwrap();
            assert_eq!(&row[..37 * 4], last.repeat(37));
        }
    }
}
