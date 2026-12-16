//! Drive the resident public C table. Only the system clock, JS1 write
//! and continuity guard are replaced, without a render node or wall clock.
use super::*;
use g31_abi::{GlApi, TimestampInfo};
use g31_linux::Status;

#[derive(Clone)]
pub(super) struct Sample(Arc<Mutex<(Status, Option<u64>)>>);
impl Sample {
    fn signal(&self) {
        lock(&self.0).0 = Status::Success;
    }
    pub(super) fn read(&self, wait: bool) -> Result<Option<u64>> {
        let (status, value) = *lock(&self.0);
        match status {
            Status::Active if !wait => Ok(None),
            Status::Success => value.map(Some).ok_or(LOST),
            _ => Err(LOST),
        }
    }
}

#[derive(Default)]
struct Data {
    info: Option<TimestampInfo>,
    server: Option<u64>,
    jobs: VecDeque<Sample>,
    lost: bool,
    discontinuity: bool,
    validated: Vec<u64>,
}
#[derive(Clone, Default)]
pub(super) struct Simulation(Arc<Mutex<Data>>);
impl Simulation {
    fn clock(hz: u64, server: u64) -> Self {
        Self(Arc::new(Mutex::new(Data {
            info: Some(TimestampInfo {
                frequency_hz: hz,
                valid_bits: 36,
                reserved: 0,
            }),
            server: Some(server),
            ..Default::default()
        })))
    }
    pub(super) fn lost(&self) -> bool {
        lock(&self.0).lost
    }
    pub(super) fn info(&self) -> Option<TimestampInfo> {
        lock(&self.0).info
    }
    pub(super) fn now(&self) -> Result<u64> {
        lock(&self.0).server.ok_or(LOST)
    }
    fn push(&self, status: Status, value: Option<u64>) -> Sample {
        let job = Sample(Arc::new(Mutex::new((status, value))));
        lock(&self.0).jobs.push_back(job.clone());
        job
    }
    pub(super) fn issue(&self) -> Result<Sample> {
        lock(&self.0).jobs.pop_front().ok_or(LOST)
    }
    pub(super) fn validate(&self, ticks: u64) -> Result<()> {
        let mut data = lock(&self.0);
        data.validated.push(ticks);
        if data.discontinuity {
            Err(LOST)
        } else {
            Ok(())
        }
    }
}

fn api() -> &'static GlApi {
    // SAFETY: the current library owns its own static GL table.
    unsafe { &*crate::gl::table() }
}
macro_rules! gl {
    ($name:literal,$ty:ty) => {{
        // SAFETY: exact signature for this static name.
        unsafe {
            let f = (api().get_proc)($name.as_ptr());
            assert!(!f.is_null());
            std::mem::transmute::<*const c_void, $ty>(f)
        }
    }};
}
struct Context(Handle);
impl Context {
    fn new(client: u32, sim: Option<Simulation>) -> Self {
        // SAFETY: this thread owns the context until drop.
        let context = unsafe { (api().create)(client, std::ptr::null_mut()) };
        assert!(!context.is_null() && unsafe { (api().bind)(context) });
        current(|c| {
            c.inputs.queries.timers.simulation = sim;
            Ok(())
        });
        Self(context)
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: unbind and release exactly this live handle.
        unsafe {
            assert!((api().unbind)(self.0));
            (api().destroy)(self.0)
        }
    }
}
const CORE: u32 = 0x30a2;
type Two = extern "C" fn(u32, u32);
type One = extern "C" fn(u32);
type Getter<T> = unsafe extern "C" fn(u32, u32, *mut T);
fn names() -> [u32; 4] {
    let gen_names = gl!(c"glGenQueries", unsafe extern "C" fn(i32, *mut u32));
    let mut ids = [0; 4];
    // SAFETY: four writable name slots.
    unsafe {
        gen_names(4, ids.as_mut_ptr());
    }
    assert!(ids.iter().all(|&id| id != 0));
    ids
}
fn expect(e: u32) {
    assert_eq!(gl!(c"glGetError", extern "C" fn() -> u32)(), e);
}
fn state(mode: u32, key: u32) -> i32 {
    let get = gl!(c"glGetQueryiv", Getter<i32>);
    let mut v = -99;
    // SAFETY: one writable GLint.
    unsafe {
        get(mode, key, &mut v);
    }
    v
}
fn result(id: u32, key: u32) -> u64 {
    let get = gl!(c"glGetQueryObjectui64v", Getter<u64>);
    let mut v = [71, u64::MAX, 89];
    // SAFETY: the middle element is the full output slot.
    unsafe {
        get(id, key, &mut v[1]);
    }
    assert_eq!([v[0], v[2]], [71, 89]);
    v[1]
}

#[test]
fn unsupported_clocks_report_zero_without_issuing_markers_or_exposing_other_profiles() {
    for clock in [
        None,
        Some(Simulation::default()),
        Some(Simulation::clock(0, 9)),
        Some(Simulation::clock(1 << 32, 11)),
    ] {
        let _ctx = Context::new(CORE, clock);
        let [a, b, ..] = names();
        assert_eq!(state(TIME_ELAPSED, BITS), 0);
        assert_eq!(state(TIMESTAMP, BITS), 0);
        gl!(c"glBeginQuery", Two)(TIME_ELAPSED, a);
        gl!(c"glQueryCounter", Two)(b, TIMESTAMP);
        gl!(c"glEndQuery", One)(TIME_ELAPSED);
        for id in [a, b] {
            assert_eq!(result(id, RESULT), 0);
            assert_eq!(result(id, AVAILABLE), 1);
        }
        let get = gl!(c"glGetInteger64v", unsafe extern "C" fn(u32, *mut i64));
        let mut now = -1;
        unsafe {
            get(TIMESTAMP, &mut now);
        }
        assert_eq!(now, 0);
        expect(0);
    }
    for profile in [0x30a0, g31_abi::DESKTOP_COMPAT] {
        let _ctx = Context::new(profile, Some(Simulation::clock(24_000_000, 1)));
        let id = names()[0];
        assert_eq!(state(TIMESTAMP, BITS), -99);
        expect(INVALID_ENUM);
        gl!(c"glBeginQuery", Two)(TIME_ELAPSED, id);
        expect(INVALID_ENUM);
        gl!(c"glQueryCounter", Two)(id, TIMESTAMP);
        expect(INVALID_OPERATION);
    }
}

#[test]
fn real_getters_saturate_and_never_wait_on_an_availability_probe() {
    let clock = Simulation::clock(1_000_000_000, 6_000_000_000);
    let _ctx = Context::new(CORE, Some(clock.clone()));
    let [id, ..] = names();
    assert_eq!(state(TIMESTAMP, BITS), 55);
    let pending = clock.push(Status::Active, Some(6_000_000_005));
    gl!(c"glQueryCounter", Two)(id, TIMESTAMP);
    assert_eq!(state(TIMESTAMP, CURRENT), 0);
    assert_eq!(result(id, AVAILABLE), 0);
    let get = gl!(c"glGetInteger64v", unsafe extern "C" fn(u32, *mut i64));
    let small = gl!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
    let mut now = 0;
    let mut signed = 0;
    // SAFETY: one writable scalar of each requested type.
    unsafe {
        get(TIMESTAMP, &mut now);
        small(TIMESTAMP, &mut signed);
    }
    assert_eq!((now, signed), (6_000_000_000, i32::MAX));
    assert_eq!(result(id, AVAILABLE), 0);
    pending.signal();
    assert_eq!(result(id, AVAILABLE), 1);
    assert_eq!(result(id, RESULT), 6_000_000_005);
    let ui = gl!(c"glGetQueryObjectuiv", Getter<u32>);
    let si = gl!(c"glGetQueryObjectiv", Getter<i32>);
    let wide = gl!(c"glGetQueryObjecti64v", Getter<i64>);
    let mut unsigned = 0;
    signed = 0;
    unsafe {
        ui(id, RESULT, &mut unsigned);
        si(id, RESULT, &mut signed);
        wide(id, RESULT, &mut now);
    }
    assert_eq!((unsigned, signed, now), (u32::MAX, i32::MAX, 6_000_000_005));
    assert_eq!(i64::convert(u64::MAX), i64::MAX);
    expect(0);
}

#[test]
fn elapsed_crosses_raw_wrap_while_timestamp_and_primitive_queries_remain_independent() {
    let clock = Simulation::clock(24_000_000, TICK_MASK - 10);
    let _ctx = Context::new(CORE, Some(clock.clone()));
    let [elapsed, stamp, nested, generated] = names();
    let begin = gl!(c"glBeginQuery", Two);
    let end = gl!(c"glEndQuery", One);
    let counter = gl!(c"glQueryCounter", Two);
    let bits = state(TIME_ELAPSED, BITS);
    assert_eq!(bits, 56);
    for value in [TICK_MASK - 9, TICK_MASK - 6, TICK_MASK - 3, 7, 10] {
        clock.push(Status::Success, Some(value));
    }
    counter(stamp, TIMESTAMP);
    begin(TIME_ELAPSED, elapsed);
    begin(GENERATED, generated);
    assert_eq!(state(TIME_ELAPSED, CURRENT), elapsed as i32);
    counter(elapsed, TIMESTAMP);
    expect(INVALID_OPERATION);
    assert_eq!(result(elapsed, RESULT), u64::MAX);
    expect(INVALID_OPERATION);
    begin(TIME_ELAPSED, nested);
    expect(INVALID_OPERATION);
    counter(nested, TIMESTAMP);
    end(TIME_ELAPSED);
    end(GENERATED);
    let pre = result(stamp, RESULT);
    let inside = result(nested, RESULT);
    counter(stamp, TIMESTAMP);
    let post = result(stamp, RESULT);
    assert_eq!(state(TIME_ELAPSED, CURRENT), 0);
    assert_eq!(result(elapsed, AVAILABLE), 1);
    assert_eq!(result(elapsed, RESULT), 583);
    assert_eq!(lock(&clock.0).validated, [14]);
    assert_eq!(result(generated, RESULT), 0);
    assert!(pre < inside && inside < post);
    assert!(matches!(post - pre, 833 | 834));
    begin(TIME_ELAPSED, stamp);
    expect(INVALID_OPERATION);
    counter(elapsed, TIMESTAMP);
    expect(INVALID_OPERATION);
    counter(0, TIMESTAMP);
    expect(INVALID_OPERATION);
    counter(999, TIMESTAMP);
    expect(INVALID_OPERATION);
    counter(stamp, GENERATED);
    expect(INVALID_ENUM);
    end(TIME_ELAPSED);
    expect(INVALID_OPERATION);
    expect(0);
}

#[test]
fn reissue_and_deletion_retain_the_completion_check_without_resurrecting_a_name() {
    let clock = Simulation::clock(24_000_000, 0);
    let _ctx = Context::new(CORE, Some(clock.clone()));
    let [id, e, ..] = names();
    let delete = gl!(c"glDeleteQueries", unsafe extern "C" fn(i32, *const u32));
    let exists = gl!(c"glIsQuery", extern "C" fn(u32) -> u8);
    let counter = gl!(c"glQueryCounter", Two);
    assert_eq!(exists(id), 0);
    clock.push(Status::Success, Some(10));
    let later = clock.push(Status::Active, Some(24));
    counter(id, TIMESTAMP);
    counter(id, TIMESTAMP);
    assert_eq!(exists(id), 1);
    assert_eq!(result(id, AVAILABLE), 0);
    later.signal();
    assert_eq!(result(id, RESULT), 1000);
    clock.push(Status::Success, Some(100));
    clock.push(Status::Success, Some(120));
    gl!(c"glBeginQuery", Two)(TIME_ELAPSED, e);
    unsafe {
        delete(1, &e);
    }
    assert_eq!(exists(e), 0);
    gl!(c"glEndQuery", One)(TIME_ELAPSED);
    clock.push(Status::Success, None);
    counter(id, TIMESTAMP);
    unsafe {
        delete(1, &id);
    }
    assert_eq!(exists(id), 0);
    counter(id, TIMESTAMP);
    expect(INVALID_OPERATION);
    assert_eq!((api().finish_compute)(), LOST);
    assert_eq!((api().finish_compute)(), LOST);
}

#[test]
fn failed_markers_never_publish_a_partial_result_or_a_false_success() {
    for (status, value, lost) in [
        (Status::Unknown, Some(42), false),
        (Status::Failed(5), Some(42), false),
        (Status::Active, Some(42), false),
        (Status::Success, None, false),
        (Status::Success, Some(42), true),
    ] {
        let clock = Simulation::clock(24_000_000, 0);
        let _ctx = Context::new(CORE, Some(clock.clone()));
        let id = names()[0];
        clock.push(status, value);
        gl!(c"glQueryCounter", Two)(id, TIMESTAMP);
        lock(&clock.0).lost = lost;
        assert_eq!(result(id, RESULT), u64::MAX);
        expect(LOST);
        assert_eq!((api().finish_compute)(), LOST);
    }
}

#[test]
fn unsubmitted_work_and_failed_markers_cannot_be_bypassed_at_a_timer_boundary() {
    let clock = Simulation::clock(24_000_000, 10);
    let _ctx = Context::new(CORE, Some(clock.clone()));
    let [a, b, ..] = names();
    let counter = gl!(c"glQueryCounter", Two);
    let exists = gl!(c"glIsQuery", extern "C" fn(u32) -> u8);
    clock.push(Status::Unknown, Some(11));
    clock.push(Status::Success, Some(12));
    current(|c| {
        c.inputs.load_dirty = true;
        Ok(())
    });
    counter(a, TIMESTAMP);
    expect(INVALID_OPERATION);
    assert_eq!(exists(a), 0);
    assert_eq!(lock(&clock.0).jobs.len(), 2);
    current(|c| {
        c.inputs.submitted(true);
        Ok(())
    });
    counter(a, TIMESTAMP);
    expect(0);
    counter(b, TIMESTAMP);
    expect(LOST);
    assert_eq!(exists(b), 0);
    assert_eq!(lock(&clock.0).jobs.len(), 1);
}

#[test]
fn failed_server_read_or_marker_submission_leaves_output_storage_and_names_untouched() {
    for failed_server in [true, false] {
        let clock = Simulation::clock(24_000_000, 12);
        let _ctx = Context::new(CORE, Some(clock.clone()));
        let id = names()[0];
        if failed_server {
            lock(&clock.0).server = None;
            let get = gl!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
            let mut unchanged = -7;
            // SAFETY: this scalar must not be overwritten on failure.
            unsafe {
                get(TIMESTAMP, &mut unchanged);
            }
            assert_eq!(unchanged, -7);
        } else {
            // No job was provisioned, so issuing a marker must fail.
            gl!(c"glQueryCounter", Two)(id, TIMESTAMP);
        }
        expect(LOST);
        assert_eq!(gl!(c"glIsQuery", extern "C" fn(u32) -> u8)(id), 0);
        assert_eq!((api().finish_compute)(), LOST);
    }
}

#[test]
fn elapsed_overflow_saturates_but_a_reversed_or_discontinuous_clock_fails() {
    for (ticks, bad) in [(HALF - 1, false), (HALF, false), (42, true)] {
        let clock = Simulation::clock(24_000_000, 0);
        let _ctx = Context::new(CORE, Some(clock.clone()));
        let id = names()[0];
        clock.push(Status::Success, Some(0));
        clock.push(Status::Success, Some(ticks));
        lock(&clock.0).discontinuity = bad;
        gl!(c"glBeginQuery", Two)(TIME_ELAPSED, id);
        gl!(c"glEndQuery", One)(TIME_ELAPSED);
        if bad || ticks == HALF {
            assert_eq!(result(id, RESULT), u64::MAX);
            expect(LOST);
        } else {
            assert_eq!(result(id, RESULT), (1 << 56) - 1);
            expect(0);
        }
    }
}
