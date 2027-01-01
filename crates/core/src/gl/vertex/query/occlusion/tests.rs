//! No render node. A retained Occlusion stands in for one queued
//! application packet; dropping it models submission of an empty draw.
use super::*;
use g31_abi::{DESKTOP_COMPAT, GlApi};
const ES: u32 = 0x30a0;
const CORE: u32 = 0x30a2;

fn api() -> &'static GlApi {
    // SAFETY: this test links the owning resident implementation.
    unsafe { &*crate::gl::table() }
}
struct Context(Handle);
impl Context {
    fn create(client: u32, share: Option<&Self>) -> Self {
        // SAFETY: the optional shared context lives through the call.
        let ctx =
            unsafe { (api().create)(client, share.map_or(std::ptr::null_mut(), |other| other.0)) };
        assert!(!ctx.is_null());
        let result = Self(ctx);
        result.bind();
        result
    }
    fn bind(&self) {
        // SAFETY: this external handle stays live until Drop.
        assert!(unsafe { (api().bind)(self.0) });
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: unbind checks ownership. A different current context
        // stays bound even if this one is released first.
        unsafe {
            (api().unbind)(self.0);
            (api().destroy)(self.0);
        }
    }
}
fn expect(e: u32) {
    // SAFETY: this resident command has the GL GetError signature.
    unsafe {
        let addr = (api().get_proc)(c"glGetError".as_ptr());
        assert!(!addr.is_null());
        assert_eq!(
            std::mem::transmute::<*const c_void, extern "C" fn() -> u32>(addr)(),
            e
        )
    }
}
fn names() -> [u32; 4] {
    let mut ids = [0; 4];
    // SAFETY: four writable query names.
    unsafe { generate(4, ids.as_mut_ptr()) }
    expect(0);
    assert!(ids.iter().all(|&id| id != 0));
    ids
}
fn erase(id: u32) {
    // SAFETY: a single valid name slot.
    unsafe { delete(1, &id) }
    expect(0)
}
fn get(id: u32, key: u32, error: u32) -> u32 {
    let mut n = [11, 22, 33];
    // SAFETY: one writable scalar between two sentinels.
    unsafe { result::<u32>(id, key, &mut n[1]) }
    expect(error);
    assert_eq!([n[0], n[2]], [11, 33]);
    if error != 0 {
        assert_eq!(n[1], 22)
    }
    n[1]
}
fn param(mode: u32, key: u32, error: u32) -> i32 {
    let mut out = -1;
    // SAFETY: one writable scalar.
    unsafe { query(mode, key, &mut out) }
    expect(error);
    if error != 0 {
        assert_eq!(out, -1)
    }
    out
}
fn capture() -> Occlusion {
    current(|c| Ok(c.inputs.queries.occlusion())).unwrap()
}
#[test]
fn targets_are_profile_specific_and_mutually_exclusive() {
    for (client, modes, bad) in [
        (ES, &[ANY, CONSERVATIVE][..], &[SAMPLES][..]),
        (CORE, &[ANY, SAMPLES], &[CONSERVATIVE]),
        (DESKTOP_COMPAT, &[SAMPLES], &[ANY, CONSERVATIVE]),
    ] {
        let _ctx = Context::create(client, None);
        let [a, b, c, d] = names();
        for &t in bad {
            begin(t, a);
            expect(INVALID_ENUM);
            end(t);
            expect(INVALID_ENUM);
            param(t, CURRENT, INVALID_ENUM);
        }
        for (&t, id) in modes.iter().zip([a, b]) {
            assert_eq!(exists(id), 0);
            if client == ES {
                param(t, BITS, INVALID_ENUM);
            } else {
                assert_eq!(param(t, BITS, 0), if t == SAMPLES { 64 } else { 1 });
            }
            begin(t, 0);
            expect(INVALID_OPERATION);
            begin(t, u32::MAX);
            expect(INVALID_OPERATION);
            get(id, RESULT, INVALID_OPERATION);
            begin(t, id);
            expect(0);
            assert_eq!(exists(id), 1);
            assert!(!occlusion_pending(id, false, false));
            get(id, AVAILABLE, INVALID_OPERATION);
            get(id, RESULT, INVALID_OPERATION);
            for &other in modes {
                assert_eq!(
                    param(other, CURRENT, 0),
                    if t == other { id as i32 } else { 0 }
                );
                begin(other, c);
                expect(INVALID_OPERATION);
                if other != t {
                    end(other);
                    expect(INVALID_OPERATION);
                }
            }
            assert_eq!(param(t, CURRENT, 0), id as i32);
            end(t);
            expect(0);
            end(t);
            expect(INVALID_OPERATION);
            assert_eq!(get(id, AVAILABLE, 0), 1);
            for _ in 0..2 {
                assert_eq!(get(id, RESULT, 0), 0)
            }
            get(id, CURRENT, INVALID_ENUM);
            begin(WRITTEN, id);
            expect(INVALID_OPERATION);
        }
        if client == CORE {
            begin(ANY, b);
            expect(INVALID_OPERATION);
            begin(SAMPLES, a);
            expect(INVALID_OPERATION);
        }
        if client == ES {
            // ES 3.2 section 4.2 permits reuse between Boolean targets.
            begin(CONSERVATIVE, a);
            expect(0);
            end(CONSERVATIVE);
            expect(0);
            begin(ANY, a);
            expect(0);
            end(ANY);
            expect(0);
        }
        begin(modes[0], d);
        erase(d);
        assert_eq!(exists(d), 0);
        assert_eq!(param(modes[0], CURRENT, 0), 0);
        end(modes[0]);
        expect(INVALID_OPERATION);
        get(d, RESULT, INVALID_OPERATION);
    }
}
#[test]
fn later_empty_queries_wait_for_earlier_work_in_the_same_stream() {
    let _ctx = Context::create(CORE, None);
    let [a, b, d, e] = names();
    begin(ANY, a);
    let packet = capture();
    assert!(packet.ptr_eq(&capture()));
    begin(WRITTEN, d);
    begin(clock::TIME_ELAPSED, e);
    expect(0);
    end(ANY);
    end(WRITTEN);
    end(clock::TIME_ELAPSED);
    expect(0);
    begin(ANY, b);
    end(ANY);
    for id in [a, b] {
        for _ in 0..3 {
            assert!(occlusion_pending(id, false, false));
            assert!(occlusion_pending(id, true, true));
            assert_eq!(get(id, AVAILABLE, 0), 0);
        }
        // Direct Core reads may not invent a value in lieu of a
        // missing vendor flush or a recoverable submission error.
        get(id, RESULT, INVALID_OPERATION);
    }
    for id in [d, e] {
        assert!(!occlusion_pending(id, false, false));
        assert_eq!(get(id, AVAILABLE, 0), 1);
    }
    drop(packet);
    assert!(!occlusion_pending(b, false, false));
    assert_eq!(get(b, AVAILABLE, 0), 1);
    assert_eq!(get(a, AVAILABLE, 0), 1);
    for id in [b, a, b] {
        assert_eq!(get(id, RESULT, 0), 0)
    }
}
#[test]
fn query_names_and_generation_leases_survive_rebinding_without_sharing() {
    let first = Context::create(ES, None);
    let [id, ..] = names();
    begin(ANY, id);
    let first_packet = capture();
    let second = Context::create(ES, Some(&first));
    assert_eq!(exists(id), 0);
    assert_eq!(param(ANY, CURRENT, 0), 0);
    assert_eq!(names()[0], id);
    begin(ANY, id);
    let second_packet = capture();
    assert!(!second_packet.ptr_eq(&first_packet));
    end(ANY);
    assert!(!occlusion_pending(id, true, false));
    assert!(occlusion_pending(id, false, false));
    first.bind();
    assert!(capture().ptr_eq(&first_packet));
    end(ANY);
    begin(CONSERVATIVE, id);
    let fresh = capture();
    assert!(!fresh.ptr_eq(&first_packet));
    end(CONSERVATIVE);
    first_packet.mark_failed();
    drop(first_packet);
    assert_eq!(get(id, AVAILABLE, 0), 0);
    erase(id);
    current(|c| {
        c.inputs.queries.last = id - 1;
        Ok(())
    });
    let mut recycled = 0;
    // SAFETY: exactly one writable slot. The other three names are reserved.
    unsafe { generate(1, &mut recycled) }
    assert_eq!(recycled, id);
    begin(ANY, id);
    end(ANY);
    fresh.mark_failed();
    drop(fresh);
    assert_eq!(get(id, AVAILABLE, 0), 1);
    second.bind();
    drop(first);
    assert_eq!(get(id, AVAILABLE, 0), 0);
    drop(second_packet);
    assert_eq!(get(id, RESULT, 0), 0);
}
#[test]
fn failed_generations_never_publish_zero_or_a_later_result() {
    let _ctx = Context::create(ES, None);
    let [a, b, ..] = names();
    begin(ANY, a);
    let old = capture();
    end(ANY);
    begin(CONSERVATIVE, b);
    end(CONSERVATIVE);
    old.mark_failed();
    assert!(!occlusion_pending(b, false, false));
    drop(old);
    get(b, AVAILABLE, LOST);
    get(a, RESULT, LOST);
    get(b, RESULT, LOST);
}

#[test]
fn gated_table_never_reads_an_old_prefix() {
    use std::sync::atomic::AtomicUsize;
    static READS: AtomicUsize = AtomicUsize::new(0);
    extern "C" fn counted() -> *const GlApi {
        READS.fetch_add(1, Ordering::Relaxed);
        crate::gl::table()
    }
    // SAFETY: the linked core owns all tables. Api contains only a
    // header and resident function pointers, with no owned payload.
    unsafe {
        let real = g31_abi::resolve(crate::g31_get_api_v1, g31_abi::GL_OCCLUSION).unwrap();
        let mut short = std::ptr::read(real);
        short.gl = counted;
        for missing in [
            g31_abi::GL_OCCLUSION,
            g31_abi::GL_PIXEL_TRANSFER,
            g31_abi::GL_COMPUTE,
            g31_abi::FRAMEBUFFER,
        ] {
            short.header.features = real.header.features & !missing;
            assert!(short.gl_occlusion().is_none());
        }
        assert_eq!(READS.load(Ordering::Relaxed), 0);
        short.header = real.header;
        assert!(short.gl_occlusion().is_some());
        assert_eq!(READS.load(Ordering::Relaxed), 1);
        extern "C" fn unaligned() -> *const GlApi {
            std::ptr::without_provenance(1)
        }
        short.gl = unaligned;
        assert!(short.gl_occlusion().is_none());
    }
}

#[test]
fn vendor_flushes_only_for_pending_occlusion_results_and_can_retry() {
    use std::cell::Cell;
    thread_local! {
        static ATTEMPTS:Cell<u32>=const{Cell::new(0)};
        static PACKET:Cell<Option<Occlusion>>=const{Cell::new(None)};
    }
    fn prepare(pending: bool, wait: bool) -> bool {
        if pending && wait {
            let n = ATTEMPTS.get();
            ATTEMPTS.set(n + 1);
            if n == 0 {
                return false;
            }
            PACKET.set(None);
        }
        true
    }
    let _ctx = Context::create(CORE, None);
    let [a, b, d, ..] = names();
    begin(ANY, a);
    PACKET.set(Some(capture()));
    end(ANY);
    begin(ANY, b);
    end(ANY);
    begin(GENERATED, d);
    end(GENERATED);
    expect(0);
    // SAFETY: the linked library and all getter pointers are resident.
    // Each typed function borrows exactly one matching scalar slot.
    unsafe {
        let core = g31_abi::resolve(crate::g31_get_api_v1, g31_abi::GL_OCCLUSION).unwrap();
        let name = c"glGetQueryObjectuiv";
        let raw = (api().get_proc)(name.as_ptr());
        let wrap =
            |target| g31_abi::occlusion::wrap(name.to_bytes(), target, || Some(core), prepare);
        assert!(wrap(null()).is_null());
        let route = wrap(raw);
        assert!(!route.is_null() && route != raw);
        let call =
            std::mem::transmute::<*const c_void, unsafe extern "C" fn(u32, u32, *mut u32)>(route);
        let mut value = 99;
        call(b, AVAILABLE, &mut value);
        expect(0);
        assert_eq!(value, 0);
        call(d, RESULT, &mut value);
        expect(0);
        assert_eq!(value, 0);
        call(a, RESULT, std::ptr::null_mut());
        expect(INVALID_VALUE);
        call(a, CURRENT, &mut value);
        expect(INVALID_ENUM);
        assert_eq!(ATTEMPTS.get(), 0);
        value = 99;
        call(b, RESULT, &mut value);
        assert_eq!(value, 99);
        assert_eq!(ATTEMPTS.get(), 1);
        call(a, AVAILABLE, &mut value);
        expect(0);
        assert_eq!(value, 0);
        call(b, RESULT, &mut value);
        expect(0);
        assert_eq!(value, 0);
        call(a, AVAILABLE, &mut value);
        expect(0);
        assert_eq!(value, 1);
        call(a, RESULT, &mut value);
        expect(0);
        assert_eq!(value, 0);
        assert_eq!(ATTEMPTS.get(), 2);
    }
}

#[test]
fn durable_reports_are_converted_only_after_consecutive_retirement() {
    let _ctx = Context::create(CORE, None);
    let [a, b, c, d] = names();
    for (kind, id) in [(ANY, a), (ANY, b), (SAMPLES, c), (SAMPLES, d)] {
        begin(kind, id);
        end(kind);
        expect(0);
    }
    current(|cxt| {
        let q = &mut cxt.inputs.queries;
        let mut values = [Some(4_294_967_296), None].into_iter();
        assert!(!q.retire_visibility(b, ANY, |_| Ok(values.next().unwrap()))?);
        assert_eq!(q.completed(a)?.count, 1);
        assert!(q.retire_visibility(b, ANY, |_| Ok(Some(0)))?);
        let mut exact = [u64::MAX, 27].into_iter();
        assert!(q.retire_visibility(d, SAMPLES, |_| Ok(exact.next()))?);
        Ok(())
    });
    expect(0);
    assert_eq!(get(a, RESULT, 0), 1);
    assert_eq!(get(b, RESULT, 0), 0);
    assert_eq!(get(c, RESULT, 0), u32::MAX);
    assert_eq!(get(d, RESULT, 0), 27);
    for _ in 0..2 {
        let (mut signed, mut wide, mut exact) = (0i32, 0i64, 0u64);
        // SAFETY: each query writes to its exact scalar type.
        unsafe {
            result(c, RESULT, &mut signed);
            result(c, RESULT, &mut wide);
            result(c, RESULT, &mut exact);
        }
        expect(0);
        assert_eq!((signed, wide, exact), (i32::MAX, i64::MAX, u64::MAX));
    }
}

#[test]
fn ended_queries_are_found_by_name_in_the_order_of_their_ends() {
    let mut ended = Ended::default();
    let mut model: Vec<u32> = Vec::new();
    let mut random = 1u32;
    for _ in 0..20_000 {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // One of them is never read, and seldom begun anew.
        let name = random >> 28;
        if random >> 8 & 3 == 0 {
            if model.first().is_some_and(|&first| first != 7) {
                model.remove(0);
                ended.pop();
                while let Some(None) = ended.list.front() {
                    ended.pop();
                }
            }
        } else if name != 7 || random >> 16 & 63 == 0 {
            model.retain(|&n| n != name);
            model.push(name);
            ended.forget(name);
            ended.reserve().unwrap();
            ended.push(name, Occlusion::default());
        }
        let names = ended.list.iter().flatten().map(|(name, _)| *name);
        assert!(names.eq(model.iter().copied()));
        for &name in &model {
            let place = ended.place(name).unwrap();
            assert_eq!(ended.list[place].as_ref().unwrap().0, name);
        }
        assert_eq!(ended.numbers.len(), model.len());
        assert!(ended.list.len() <= 2 * model.len() + 65);
    }
}
