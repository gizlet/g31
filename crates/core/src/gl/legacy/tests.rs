use super::{matrix::Op as M, *};
use std::{cell::RefCell, ffi::c_void, ptr};

#[derive(Debug)]
struct Drawn {
    vertices: Vec<Vertex>,
    mvp: [f32; 16],
    textured: bool,
}
thread_local! {
    static DRAWS:RefCell<Vec<Drawn>> = const { RefCell::new(Vec::new()) };
}
fn capture(c: &mut Binding, mode: u32, v: &[Vertex], mvp: [f32; 16]) -> Result<()> {
    assert_eq!(mode, 4);
    DRAWS.with_borrow_mut(|log| {
        log.push(Drawn {
            vertices: v.to_vec(),
            mvp,
            textured: c.legacy.textured,
        })
    });
    Ok(())
}
fn context(group: Group) -> Binding {
    let mut c = Binding::new(Client::Desktop, group);
    c.compatibility = true;
    c
}
fn run(c: &mut Binding, op: Op) {
    issue(c, op, capture).unwrap();
}
fn matrix(c: &mut Binding, op: M) {
    run(c, Op::Matrix(Arc::new(op)))
}
fn start(c: &mut Binding, id: u32, mode: u32) {
    c.legacy.start_list(&c.objects, id, mode).unwrap();
}
fn finish(c: &mut Binding) {
    c.legacy.finish_list(&c.objects).unwrap();
}

#[test]
fn matrices_compose_column_vectors_and_reject_stack_corruption() {
    let mut c = context(Group::default());
    matrix(&mut c, M::Translation(2., 3., 4.));
    matrix(&mut c, M::Scale(3., 5., 7.));
    let before = c.legacy.matrices.mvp();
    assert_eq!(
        before,
        [
            3., 0., 0., 0., 0., 5., 0., 0., 0., 0., 7., 0., 2., 3., 4., 1.
        ]
    );
    matrix(&mut c, M::Select(0x1701));
    matrix(&mut c, M::Ortho([-2., 2., -4., 4., -8., 8.]));
    assert_eq!(&c.legacy.matrices.mvp()[12..], &[1., 0.75, -0.5, 1.]);
    let projection = *c.legacy.matrices.matrix(0x0ba7).unwrap();
    for _ in 1..c.legacy.integer(0x0d38).unwrap() {
        matrix(&mut c, M::Push);
    }
    assert_eq!(c.legacy.matrices.apply(M::Push), Err(0x503));
    matrix(&mut c, M::Load(matrix::IDENTITY));
    for _ in 1..c.legacy.integer(0x0d38).unwrap() {
        matrix(&mut c, M::Pop);
    }
    assert_eq!(c.legacy.matrices.apply(M::Pop), Err(0x504));
    assert_eq!(
        c.legacy
            .matrices
            .apply(M::Frustum([-1., 1., -1., 1., 0., 5.])),
        Err(INVALID_VALUE)
    );
    assert_eq!(*c.legacy.matrices.matrix(0x0ba7).unwrap(), projection);
    matrix(&mut c, M::Load(matrix::IDENTITY));
    matrix(&mut c, M::Frustum([-1., 1., -2., 2., 1., 3.]));
    assert_eq!(
        *c.legacy.matrices.matrix(0x0ba7).unwrap(),
        [
            1., 0., 0., 0., 0., 0.5, 0., 0., 0., 0., -2., -1., 0., 0., -3., 0.
        ]
    );
    matrix(&mut c, M::Select(0x1702));
    matrix(&mut c, M::Rotation(90., 0., 0., 8.));
    let uv = c.legacy.matrices.texcoord([1., 0., 0., 1.]);
    assert!(uv[0].abs() < 1e-6 && (uv[1] - 1.).abs() < 1e-6);
    assert_eq!(
        *c.legacy.matrices.matrix(0x0ba6).unwrap(),
        before.map(f64::from)
    );
}

#[test]
fn strips_quads_and_incomplete_primitives_preserve_winding() {
    let mut vertex = State::default().current;
    for (mode, count, expected) in [
        (2, 3, vec![0, 1, 1, 2, 2, 0]),
        (3, 3, vec![0, 1, 1, 2]),
        (4, 4, vec![0, 1, 2]),
        (5, 5, vec![0, 1, 2, 2, 1, 3, 2, 3, 4]),
        (6, 4, vec![0, 1, 2, 0, 2, 3]),
        (7, 5, vec![0, 1, 3, 1, 2, 3]),
        (8, 6, vec![0, 1, 3, 2, 0, 3, 2, 3, 5, 4, 2, 5]),
        (9, 4, vec![0, 1, 2, 0, 2, 3]),
    ] {
        let input = (0..count)
            .map(|i| {
                vertex.position[0] = i as f32;
                vertex
            })
            .collect();
        let (_, out) = expand(mode, input).unwrap();
        assert_eq!(
            out.iter().map(|v| v.position[0] as i32).collect::<Vec<_>>(),
            expected
        );
    }
    for mode in 0..=9 {
        assert!(expand(mode, vec![]).unwrap().1.is_empty());
    }
}

#[test]
fn captured_attributes_and_replay_time_matrices_do_not_cross_contexts() {
    let group = Group::default();
    let mut a = context(group.clone());
    let mut b = context(group);
    start(&mut a, 4, COMPILE);
    run(&mut a, Op::Begin(7));
    run(&mut a, Op::Vertex([0., 0., 0., 1.]));
    run(&mut a, Op::Color([0., 1., 0., 1.]));
    run(&mut a, Op::Normal([0., 1., 0.]));
    run(&mut a, Op::Texcoord([2., 4., 0., 1.]));
    for p in [[1., 0.], [1., 1.], [0., 1.]] {
        run(&mut a, Op::Vertex([p[0], p[1], 0., 1.]));
    }
    run(&mut a, Op::End);
    finish(&mut a);
    assert_eq!(a.legacy.current.color, [1.; 4]);
    DRAWS.with_borrow(|log| assert!(log.is_empty()));
    run(&mut b, Op::Color([1., 0., 0., 1.]));
    run(&mut b, Op::EnableTexture(true));
    matrix(&mut b, M::Translation(7., 4., 3.));
    matrix(&mut b, M::Select(0x1702));
    matrix(&mut b, M::Scale(3., 2., 1.));
    run(&mut b, Op::Call(4));
    run(&mut a, Op::Call(4));
    DRAWS.with_borrow_mut(|log| {
        assert_eq!(log.len(), 2);
        assert_eq!(log[0].vertices.len(), 6);
        assert_eq!(log[0].vertices[0].color, [1., 0., 0., 1.]);
        assert_eq!(log[0].vertices[1].color, [0., 1., 0., 1.]);
        assert_eq!(log[0].vertices[1].normal, [0., 1., 0.]);
        assert_eq!(log[0].vertices[1].texcoord, [6., 8., 0., 1.]);
        assert_eq!(log[1].vertices[0].color, [1.; 4]);
        assert_eq!(log[0].mvp[12], 7.);
        assert_eq!(log[1].mvp[12], 0.);
        assert!(log[0].textured && !log[1].textured);
        log.clear();
    });
}

#[test]
fn compile_execute_keeps_child_names_and_redefinition_commits_at_end() {
    let mut a = context(Group::default());
    let mut b = context(a.objects.clone());
    start(&mut a, 1, COMPILE);
    matrix(&mut a, M::Translation(1., 0., 0.));
    finish(&mut a);
    start(&mut a, 2, COMPILE_AND_EXECUTE);
    run(&mut a, Op::Call(1));
    finish(&mut a);
    assert_eq!(a.legacy.matrices.mvp()[12], 1.);
    assert_eq!(
        lock(&a.objects).lists.names[&2].as_ref().unwrap().ops.len(),
        1
    );
    start(&mut a, 1, COMPILE);
    matrix(&mut a, M::Translation(3., 0., 0.));
    run(&mut b, Op::Call(2));
    assert_eq!(b.legacy.matrices.mvp()[12], 1.);
    finish(&mut a);
    run(&mut b, Op::Call(2));
    assert_eq!(b.legacy.matrices.mvp()[12], 4.);
    lock(&a.objects).lists.delete(1, 1).unwrap();
    run(&mut b, Op::Call(2));
    assert_eq!(b.legacy.matrices.mvp()[12], 4.);
    assert_eq!(lock(&a.objects).lists.generate(1), Ok(1));
    assert_eq!(lock(&a.objects).lists.generate(2), Ok(3));
    assert_eq!(lock(&a.objects).lists.generate(-1), Err(INVALID_VALUE));
    assert_eq!(lock(&a.objects).lists.delete(2, -1), Err(INVALID_VALUE));
}

#[test]
fn gl_call_lists_signed_packed_and_float_offsets_are_copied() {
    let mut data = [0xabu8, 0x12, 0x34, 0x56, 0x78];
    unsafe {
        let ptr = data.as_ptr().add(1).cast::<c_void>();
        let names = entry::offsets(1, 0x1409, ptr).unwrap();
        assert_eq!(&*entry::offsets(1, 0x1408, ptr).unwrap(), [0x123456]);
        assert_eq!(&*entry::offsets(1, 0x1407, ptr).unwrap(), [0x1234]);
        data.fill(0xff);
        assert_eq!(&*names, [0x12345678]);
        assert_eq!(
            &*entry::offsets(1, 0x1400, data.as_ptr().cast()).unwrap(),
            [u32::MAX]
        );
        let floats = [-2.9f32, 3.99];
        assert_eq!(
            &*entry::offsets(2, 0x1406, floats.as_ptr().cast()).unwrap(),
            [(-2i32) as u32, 3]
        );
        assert!(entry::offsets(0, 0x1401, ptr::null()).unwrap().is_empty());
        assert_eq!(entry::offsets(1, 0x140a, ptr), Err(INVALID_ENUM));
    }
}

#[test]
fn deferred_errors_do_not_skip_later_commands_or_destroy_the_previous_list() {
    let mut c = context(Group::default());
    start(&mut c, 41, COMPILE);
    matrix(&mut c, M::Pop);
    run(&mut c, Op::Base(9));
    finish(&mut c);
    assert_eq!(issue(&mut c, Op::Call(41), capture), Err(0x504));
    assert_eq!(c.legacy.base, 9);
    start(&mut c, 41, COMPILE_AND_EXECUTE);
    run(&mut c, Op::Begin(4));
    let budget = lock(&c.objects).lists.budget.clone();
    let charged = budget.swap(LIST_BYTES, Ordering::SeqCst);
    assert_eq!(issue(&mut c, Op::End, capture), Err(OUT_OF_MEMORY));
    budget.store(charged, Ordering::SeqCst);
    assert_eq!(c.legacy.finish_list(&c.objects), Err(OUT_OF_MEMORY));
    assert!(!c.legacy.in_begin());
    run(&mut c, Op::Base(0));
    assert_eq!(issue(&mut c, Op::Call(41), capture), Err(0x504));
    assert_eq!(c.legacy.base, 9);
    lock(&c.objects).lists.delete(41, 1).unwrap();
    assert_eq!(budget.load(Ordering::Acquire), 0);
}

#[test]
fn recursive_and_expensive_nested_lists_are_bounded() {
    let mut c = context(Group::default());
    start(&mut c, 4, COMPILE);
    matrix(&mut c, M::Translation(1., 0., 0.));
    run(&mut c, Op::Call(4));
    finish(&mut c);
    run(&mut c, Op::Call(4));
    assert_eq!(c.legacy.matrices.mvp()[12], MAX_NESTING as f32);
    let mut execution = Execution {
        draw: capture,
        left: 5,
        error: None,
    };
    execution.visit(&mut c, &Op::Call(4), 0);
    assert_eq!(execution.error, Some(OUT_OF_MEMORY));
}

#[test]
fn real_procs_record_and_submit_the_compatibility_shader_and_gate_profiles() {
    let table = unsafe { &*super::super::dispatch::table() };
    unsafe {
        macro_rules! gl {
            ($name:literal, $ty:ty) => {{
                let addr = (table.get_proc)($name.as_ptr());
                assert!(!addr.is_null());
                std::mem::transmute::<*const c_void, $ty>(addr)
            }};
        }
        let create = gl!(c"glNewList", extern "C" fn(u32, u32));
        let finish = gl!(c"glEndList", extern "C" fn());
        let del = gl!(c"glDeleteLists", extern "C" fn(u32, i32));
        let call = gl!(c"glCallList", extern "C" fn(u32));
        let calls = gl!(
            c"glCallLists",
            unsafe extern "C" fn(i32, u32, *const c_void)
        );
        let base = gl!(c"glListBase", extern "C" fn(u32));
        let begin = gl!(c"glBegin", extern "C" fn(u32));
        let end = gl!(c"glEnd", extern "C" fn());
        let color = gl!(c"glColor4ubv", unsafe extern "C" fn(*const u8));
        let vertex = gl!(c"glVertex3f", extern "C" fn(f32, f32, f32));
        let load = gl!(c"glLoadMatrixd", unsafe extern "C" fn(*const f64));
        let get = gl!(c"glGetFloatv", unsafe extern "C" fn(u32, *mut f32));
        let integer = gl!(c"glGetIntegerv", unsafe extern "C" fn(u32, *mut i32));
        let error = gl!(c"glGetError", extern "C" fn() -> u32);
        let ctx = (table.create)(g31_abi::DESKTOP_COMPAT, ptr::null_mut());
        assert!(!ctx.is_null() && (table.bind)(ctx));
        let mut transform = matrix::IDENTITY;
        transform[12] = 0.25;
        let mut rgba = [0u8, 255, 0, 255];
        create(31, COMPILE);
        load(transform.as_ptr());
        transform.fill(0.);
        begin(7);
        color(rgba.as_ptr());
        rgba.fill(0);
        for [x, y] in [[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]] {
            vertex(x, y, 0.);
        }
        end();
        finish();
        assert!(!(table.pending)());
        create(32, COMPILE);
        let mut offsets = [1u8];
        calls(1, 0x1401, offsets.as_ptr().cast());
        offsets.fill(0);
        let mut mode = 0;
        integer(0x0b30, &mut mode);
        assert_eq!(mode, COMPILE as i32);
        finish();
        base(30);
        call(32);
        assert_eq!(error(), 0);
        assert!((table.pending)());
        let mut m = [0.; 16];
        get(0x0ba6, m.as_mut_ptr());
        assert_eq!(m[12], 0.25);
        let mut rgb = [0.; 4];
        get(0x0b00, rgb.as_mut_ptr());
        assert_eq!(rgb, [0., 1., 0., 1.]);
        create(37, COMPILE);
        del(31, 1);
        finish();
        let is = gl!(c"glIsList", extern "C" fn(u32) -> u8);
        assert_eq!(is(31), 0);
        let core = (table.create)(0x30a2, ctx);
        assert!((table.bind)(core));
        call(32);
        assert_eq!(error(), INVALID_OPERATION);
        assert!(!(table.pending)());
        assert!((table.unbind)(core));
        (table.destroy)(core);
        (table.destroy)(ctx);
    }
}
