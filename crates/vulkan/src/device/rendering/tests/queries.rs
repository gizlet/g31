//! Queries that count samples, from the commands to the core. A made-up core
//! takes the passes. It adds the vertices of each draw to its counter, and says
//! that the GPU is at work until the test lets it go.
use super::*;
use g31_abi::{Api, GraphicsVkSteps, Handle as Token, vk as abi};
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst},
};
use vk::{QueryResultFlags as Flags, QueryType};

pub(super) struct Core {
    api: Api,
    busy: AtomicBool,
    counters: AtomicUsize,
    /// For each pass the number of the counter of each draw.
    pub(super) passes: Mutex<Vec<Vec<Option<usize>>>>,
    /// What each call has to transfer: where from, where to and how much.
    pub(super) transfers: Mutex<Vec<Vec<(From, u64, u64)>>>,
    /// What copies between images and buffers have to do.
    pub(super) copies: Mutex<Vec<Copied>>,
    /// For each pass what it does with its first color, and its clear color.
    pub(super) starts: Mutex<Vec<(u32, [u32; 4])>>,
    /// Who wants to know when the GPU is done.
    wakers: Mutex<Vec<(g31_abi::MarkWake, usize)>>,
    /// Whether small passes may wait for others, and how many chains have ended.
    collects: AtomicBool,
    pub(super) chains: AtomicUsize,
}

/// The bytes of a texel, the place and the pitch in the buffer, the place of the level in the
/// memory of the image, and the part of the level.
type Copied = (u32, u64, u32, u64, [u32; 4]);

/// The source of a transfer.
#[derive(Debug, PartialEq)]
pub(super) enum From {
    Buffer(u64),
    Data(Vec<u8>),
    Pattern([u32; 4]),
}

impl Core {
    pub(super) fn work(&self) {
        self.busy.store(true, SeqCst);
    }
    pub(super) fn finish(&self) {
        let mut wakers = self.wakers.lock().unwrap();
        self.busy.store(false, SeqCst);
        for (wake, argument) in wakers.drain(..) {
            // SAFETY: each one is called once.
            unsafe { wake(ptr::with_exposed_provenance_mut(argument)) }
        }
    }
}

struct Counter {
    core: &'static Core,
    number: usize,
    samples: AtomicU64,
}

fn core(token: Token) -> &'static Core {
    // SAFETY: the tests never free what the token of a device points to.
    unsafe { &*token.cast::<Core>() }
}

unsafe extern "C" fn close(_: Token) {}
unsafe extern "C" fn session(device: Token) -> Token {
    device
}
unsafe extern "C" fn wait(session: Token) -> i32 {
    while core(session).busy.load(SeqCst) {
        std::thread::yield_now();
    }
    0
}
unsafe extern "C" fn mark(session: Token) -> Token {
    session
}
unsafe extern "C" fn poll(
    session: Token,
    _: Token,
    wake: g31_abi::MarkWake,
    argument: *mut c_void,
) -> i32 {
    let core = core(session);
    let mut wakers = core.wakers.lock().unwrap();
    if !core.busy.load(SeqCst) {
        return 1;
    }
    wakers.push((wake, argument.expose_provenance()));
    0
}
unsafe extern "C" fn submit(session: Token, pass: *const abi::Steps) -> i32 {
    // SAFETY: the driver lends a description, whose arrays have as many entries
    // as it says.
    let (steps, counters, start) = unsafe {
        let pass = &*pass;
        assert!(pass.coverage.is_null() && pass.resolve.is_null() && pass.clear_count == 0);
        let states = (*pass.pass).draw_count;
        let counters = match pass.counters.is_null() {
            true => &[][..],
            false => items(pass.counters, states).unwrap(),
        };
        (
            items(pass.steps, pass.step_count).unwrap(),
            counters,
            ((*(*pass.pass).colors).load_op, *pass.colors),
        )
    };
    let number = |step: &abi::Step| {
        let counter = counters.get(step.state as usize)?;
        let counter = unsafe { counter.cast::<Counter>().as_ref() }?;
        counter.samples.fetch_add(step.count.into(), SeqCst);
        Some(counter.number)
    };
    let core = core(session);
    assert!(
        core.collects.load(SeqCst),
        "every submission collects its passes"
    );
    core.starts.lock().unwrap().push(start);
    let pass = steps.iter().map(number).collect();
    core.passes.lock().unwrap().push(pass);
    0
}
unsafe extern "C" fn carry_out(session: Token, list: *const abi::Transfer, count: u32) -> i32 {
    // SAFETY: the driver lends so many descriptions, and what they name.
    let all = unsafe { items(list, count) }.unwrap().iter().map(|t| {
        let from = match (t.from.is_null(), t.data.is_null()) {
            (false, true) => From::Buffer(t.from_offset),
            (true, false) => {
                // SAFETY: as above.
                From::Data(unsafe { std::slice::from_raw_parts(t.data, t.bytes as usize) }.to_vec())
            }
            (true, true) => From::Pattern(t.pattern),
            (false, false) => panic!("two sources"),
        };
        (from, t.to_offset, t.bytes)
    });
    let all = all.collect();
    core(session).transfers.lock().unwrap().push(all);
    0
}
unsafe extern "C" fn copy(session: Token, copy: *const abi::ImageBufferCopy) -> i32 {
    // SAFETY: the queue hands over a complete description.
    let c = unsafe { &*copy };
    let part = [c.x, c.y, c.width, c.height];
    let copy = (
        c.bpp,
        c.buffer_offset,
        c.buffer_row_pitch,
        c.image_offset,
        part,
    );
    core(session).copies.lock().unwrap().push(copy);
    0
}
unsafe extern "C" fn create(session: Token) -> Token {
    let core = core(session);
    Box::into_raw(Box::new(Counter {
        core,
        number: core.counters.fetch_add(1, SeqCst),
        samples: AtomicU64::new(0),
    }))
    .cast()
}
unsafe extern "C" fn read(counter: Token, out: *mut u64) -> i32 {
    let counter = unsafe { &*counter.cast::<Counter>() };
    if counter.core.busy.load(SeqCst) {
        return 0;
    }
    unsafe { out.write(counter.samples.load(SeqCst)) };
    1
}
unsafe extern "C" fn drop_counter(counter: Token) {
    drop(unsafe { Box::from_raw(counter.cast::<Counter>()) });
}
/// A buffer object is a vector of bytes here.
unsafe extern "C" fn transfer(bo: Token, at: u64, data: *mut u8, len: usize, write: bool) -> i32 {
    let mut bytes = unsafe { &*bo.cast::<Mutex<Vec<u8>>>() }.lock().unwrap();
    let place = &mut bytes[at as usize..][..len];
    unsafe {
        if write {
            place.copy_from_slice(std::slice::from_raw_parts(data, len));
        } else {
            std::slice::from_raw_parts_mut(data, len).copy_from_slice(place);
        }
    }
    0
}
unsafe extern "C" fn destroy(_: Token) {}
unsafe extern "C" fn collect(session: Token, begin: bool) -> i32 {
    let core = core(session);
    assert_ne!(core.collects.swap(begin, SeqCst), begin);
    core.chains.fetch_add(usize::from(!begin), SeqCst);
    0
}
unsafe extern "C" fn no_cached_memory(_: Token) -> bool {
    false
}

extern "C" fn table() -> *const g31_abi::Graphics {
    static TABLE: OnceLock<GraphicsVkSteps> = OnceLock::new();
    let all = TABLE.get_or_init(|| {
        // SAFETY: plain copies of the immutable table of the real core.
        let mut all = unsafe {
            let real = g31_abi::resolve(
                g31_core::g31_get_api_v1,
                g31_abi::GRAPHICS_VK_FEATURES | g31_abi::GRAPHICS_VK_STEPS,
            );
            ptr::read((real.unwrap().graphics)().cast::<GraphicsVkSteps>())
        };
        all.submit_vk_steps = submit;
        all.transfer_vk = carry_out;
        all.collect_vk_passes = collect;
        all.has_cached_memory = no_cached_memory;
        let table = &mut all.base.base.base;
        let marks = &mut table.base;
        marks.mark_vk_session = mark;
        marks.poll_vk_mark = poll;
        marks.destroy_vk_mark = destroy;
        let vk = &mut marks.base.base.base.base;
        vk.create_vk_session = session;
        vk.destroy_vk_session = destroy;
        vk.wait_vk_session = wait;
        vk.copy_vk_image_buffer = copy;
        table.create_vk_counter = create;
        table.read_vk_counter = read;
        table.destroy_vk_counter = drop_counter;
        all
    });
    ptr::from_ref(all).cast()
}

pub(super) struct Test {
    pub(super) core: &'static Core,
    pub(super) app: App,
    bytes: &'static Mutex<Vec<u8>>,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    /// Starts in the middle of the memory.
    pub(super) buffer: vk::Buffer,
    pool: vk::QueryPool,
}

impl Test {
    pub(super) fn new() -> Self {
        // SAFETY: as in the other tests, with a queue that hands its work to
        // the functions above.
        unsafe {
            let real = g31_abi::resolve(
                g31_core::g31_get_api_v1,
                g31_abi::GRAPHICS_VK_FEATURES | g31_abi::GRAPHICS_VK_COUNT,
            );
            let core: &Core = Box::leak(Box::new(Core {
                api: Api {
                    close,
                    transfer,
                    destroy,
                    graphics: table,
                    ..ptr::read(real.unwrap())
                },
                busy: AtomicBool::new(false),
                counters: AtomicUsize::new(0),
                passes: Mutex::default(),
                transfers: Mutex::default(),
                copies: Mutex::default(),
                starts: Mutex::default(),
                wakers: Mutex::default(),
                collects: AtomicBool::new(false),
                chains: AtomicUsize::new(0),
            }));
            let render = Arc::new(queue::Render {
                api: &core.api,
                device: ptr::from_ref(core).cast_mut().cast(),
            });
            let queue = queue::Queue::from_render(render.clone(), 8).unwrap();
            let mut logical = Logical::new(queue, &*(core.api.compute)(), false, false);
            logical.vk_fast = true;
            logical.max_buffer_size = 4096;
            let d = vk::Device::new_handle(
                logical,
                Allocator::default(),
                vk::SystemAllocationScope::DEVICE,
            )
            .unwrap();
            let api = ash::Device::load_with(
                |name| proc_addr(d, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
                d,
            );
            let bytes = Box::leak(Box::new(Mutex::new(vec![0xaa; 4096])));
            let bo = ptr::from_ref(bytes).cast_mut().cast();
            let memory = memory::fixture_of(Some(render), bo, 4096);
            let app = App::with_memory(RGBA, api, memory);
            let d = &app.api;
            let usage = vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let info = vk::BufferCreateInfo::default().size(1024).usage(usage);
            let buffer = d.create_buffer(&info, None).unwrap();
            d.bind_buffer_memory(buffer, app.memory, 2048).unwrap();
            let layout = d.create_pipeline_layout(&Default::default(), None).unwrap();
            let fragment = include_bytes!("../../../../../compiler/tests/shaders/vulkan.frag.spv");
            let words = fragment.as_chunks::<4>().0.iter();
            let words: Vec<_> = words.map(|&w| u32::from_le_bytes(w)).collect();
            let pipeline = subpass::pipeline(d, app.pass, 0, layout, &words, false).unwrap();
            let pool = d
                .create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(QueryType::OCCLUSION)
                        .query_count(4),
                    None,
                )
                .unwrap();
            Self {
                core,
                app,
                bytes,
                pipeline,
                layout,
                buffer,
                pool,
            }
        }
    }

    pub(super) fn pass(&self, draws: impl FnOnce(&dyn Fn(u32))) {
        let begin = self.app.begin().clear_values(&[COLOR]);
        self.pass_of(&begin, self.buffer, draws);
    }

    /// Any pass that the pipeline fits to, and where the vertices are.
    pub(super) fn pass_of(
        &self,
        begin: &vk::RenderPassBeginInfo<'_>,
        vertices: vk::Buffer,
        draws: impl FnOnce(&dyn Fn(u32)),
    ) {
        let (d, cmd) = (&self.app.api, self.app.cmd);
        // SAFETY: valid commands, all objects of which live on.
        unsafe {
            d.cmd_begin_render_pass(cmd, begin, vk::SubpassContents::INLINE);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            d.cmd_bind_vertex_buffers(cmd, 0, &[vertices], &[0]);
            draws(&|count| d.cmd_draw(cmd, count, 1, 0, 0));
            d.cmd_end_render_pass(cmd);
        }
    }

    fn query(&self, slot: u32, inside: impl FnOnce()) {
        let (d, cmd) = (&self.app.api, self.app.cmd);
        // SAFETY: as above.
        unsafe {
            d.cmd_begin_query(cmd, self.pool, slot, vk::QueryControlFlags::PRECISE);
            inside();
            d.cmd_end_query(cmd, self.pool, slot);
        }
    }

    fn reset(&self) {
        // SAFETY: as above.
        unsafe {
            self.app
                .api
                .cmd_reset_query_pool(self.app.cmd, self.pool, 0, 4)
        }
    }

    pub(super) fn submit(&self) {
        let commands = [self.app.cmd];
        let info = vk::SubmitInfo::default().command_buffers(&commands);
        // SAFETY: the test waits before it records or submits again.
        unsafe {
            let queue = self.app.api.get_device_queue(0, 0);
            self.app
                .api
                .queue_submit(queue, &[info], vk::Fence::null())
                .unwrap();
        }
    }

    fn results(&self, flags: Flags) -> (vk::Result, [[u32; 2]; 4]) {
        let mut out = [[7; 2]; 4];
        // SAFETY: room for four results, each with a second word.
        let result = unsafe {
            (self.app.api.fp_v1_0().get_query_pool_results)(
                self.app.api.handle(),
                self.pool,
                0,
                4,
                size_of_val(&out),
                out.as_mut_ptr().cast(),
                8,
                flags | Flags::WITH_AVAILABILITY,
            )
        };
        (result, out)
    }
}

impl Drop for Test {
    fn drop(&mut self) {
        let d = &self.app.api;
        // SAFETY: no command is on its way any more.
        unsafe {
            d.device_wait_idle().unwrap();
            d.destroy_query_pool(self.pool, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_buffer(self.buffer, None);
        }
    }
}

#[test]
fn a_pass_hands_over_all_bits_of_its_clear_color() {
    let test = Test::new();
    test.app
        .record(|| {
            test.pass(|draw| draw(3));
            test.pass(|draw| draw(3));
        })
        .unwrap();
    test.submit();
    // SAFETY: the queue belongs to this test.
    unsafe { test.app.api.device_wait_idle().unwrap() };
    let start = (abi::LOAD_OP_CLEAR, clear_words(COLOR));
    assert_eq!(*test.core.starts.lock().unwrap(), [start; 2]);
}

#[test]
fn draws_count_for_the_query_around_them_in_one_pass_or_in_several() {
    let test = Test::new();
    test.app
        .record(|| {
            test.reset();
            test.pass(|draw| {
                draw(3);
                test.query(0, || {
                    draw(6);
                    draw(9);
                });
                test.query(1, || ());
                draw(12);
            });
            // Around two passes and a part of a third one that has its own.
            test.query(2, || {
                test.pass(|draw| draw(15));
                test.pass(|draw| draw(18));
            });
            test.pass(|draw| draw(21));
        })
        .unwrap();
    test.core.work();
    test.submit();
    let start = std::time::Instant::now();
    while test.core.passes.lock().unwrap().len() < 4 {
        assert!(start.elapsed().as_secs() < 5);
        std::thread::yield_now();
    }
    // All passes are with the GPU, and nothing waits for the first one.
    let (zero, two) = (Some(0), Some(2));
    assert_eq!(
        *test.core.passes.lock().unwrap(),
        [
            vec![None, zero, zero, None],
            vec![two],
            vec![two],
            vec![None]
        ]
    );
    assert_eq!(
        test.results(Flags::empty()),
        (vk::Result::NOT_READY, [[7, 0]; 4])
    );
    assert_eq!(test.results(Flags::PARTIAL).1, [[0, 0]; 4]);
    test.core.finish();
    // The last query was not used at all.
    let known = [[15, 1], [0, 1], [33, 1], [7, 0]];
    assert_eq!(test.results(Flags::empty()), (vk::Result::NOT_READY, known));
}

#[test]
fn each_submission_counts_anew_and_a_reset_does_not_wait() {
    let test = Test::new();
    let results = |flags| test.results(flags).1[1];
    test.app
        .record(|| {
            test.reset();
            test.pass(|draw| test.query(1, || draw(3)));
        })
        .unwrap();
    for round in 0..3 {
        // SAFETY: no command is on its way.
        unsafe { test.app.api.device_wait_idle().unwrap() };
        assert_eq!(
            results(Flags::empty()),
            if round == 0 { [7, 0] } else { [3, 1] }
        );
        test.core.work();
        test.submit();
        let start = std::time::Instant::now();
        // The former result is gone, although the GPU has done nothing yet.
        while results(Flags::empty()) != [7, 0] {
            assert!(start.elapsed().as_secs() < 5);
        }
        test.core.finish();
    }
    // SAFETY: as above.
    unsafe { test.app.api.device_wait_idle().unwrap() };
    let used = test.core.passes.lock().unwrap().clone();
    assert_eq!(used, [vec![Some(0)], vec![Some(1)], vec![Some(2)]]);
}

#[test]
fn a_copy_of_results_waits_for_them() {
    let test = Test::new();
    test.app
        .record(|| {
            test.reset();
            test.pass(|draw| {
                test.query(0, || draw(3));
                test.query(2, || draw(6));
            });
            // SAFETY: the buffer has room for all of it.
            unsafe {
                let (d, cmd) = (&test.app.api, test.app.cmd);
                let flags = Flags::WITH_AVAILABILITY | Flags::TYPE_64;
                d.cmd_copy_query_pool_results(cmd, test.pool, 0, 4, test.buffer, 64, 16, flags);
                d.cmd_copy_query_pool_results(
                    cmd,
                    test.pool,
                    2,
                    1,
                    test.buffer,
                    0,
                    4,
                    Flags::empty(),
                );
            }
        })
        .unwrap();
    test.core.work();
    test.submit();
    std::thread::sleep(std::time::Duration::from_millis(5));
    assert!(test.bytes.lock().unwrap().iter().all(|&b| b == 0xaa));
    test.core.finish();
    // SAFETY: a wait for all commands.
    unsafe { test.app.api.device_wait_idle().unwrap() };
    let bytes = test.bytes.lock().unwrap();
    let words = |at: usize| bytes[at..][..64].as_chunks::<8>().0.iter();
    let copied: Vec<u64> = words(2048 + 64).map(|b| u64::from_le_bytes(*b)).collect();
    let nothing = 0xaaaa_aaaa_aaaa_aaaa;
    assert_eq!(copied, [3, 1, nothing, 0, 6, 1, nothing, 0]);
    assert_eq!(bytes[2048..][..8], [6, 0, 0, 0, 0xaa, 0xaa, 0xaa, 0xaa]);
}

#[test]
fn a_query_ends_where_it_has_begun() {
    let test = Test::new();
    let (d, cmd) = (&test.app.api, test.app.cmd);
    let begin = || {
        // SAFETY: handles of this device.
        unsafe { d.cmd_begin_query(cmd, test.pool, 0, vk::QueryControlFlags::empty()) }
    };
    let end = |slot| {
        // SAFETY: as above.
        unsafe { d.cmd_end_query(cmd, test.pool, slot) }
    };
    let wrong: [&dyn Fn(); 6] = [
        &|| begin(),
        &|| end(0),
        &|| (begin(), end(1)).0,
        &|| (begin(), begin(), end(0)).0,
        &|| (test.pass(|_| begin()), end(0)).0,
        &|| (begin(), test.pass(|_| end(0))).0,
    ];
    for (i, commands) in wrong.into_iter().enumerate() {
        assert!(test.app.record(commands).is_err(), "{i}");
    }
    assert!(test.app.record(|| (begin(), end(0)).0).is_ok());
}
