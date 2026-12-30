use super::super::super::super::dispatch::table;
use super::*;
use std::ptr::null_mut;

struct Session(g31_abi::Handle);
impl Session {
    fn open() -> Self {
        // SAFETY: a private context without a device, used by this thread.
        unsafe {
            let api = &*table();
            let context = (api.create)(0x30a0, null_mut());
            assert!(!context.is_null() && (api.bind)(context));
            Self(context)
        }
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: `open` has made it, and this thread still has it.
        unsafe {
            let api = &*table();
            (api.unbind)(self.0);
            (api.destroy)(self.0);
        }
    }
}
fn error() -> u32 {
    // SAFETY: glGetError of the current context has this signature.
    unsafe {
        let get = ((*table()).get_proc)(c"glGetError".as_ptr());
        std::mem::transmute::<*const c_void, extern "C" fn() -> u32>(get)()
    }
}
fn names<const N: usize>(make: unsafe extern "C" fn(i32, *mut u32)) -> [u32; N] {
    let mut names = [0; N];
    // SAFETY: there is room for all names.
    unsafe { make(N as i32, names.as_mut_ptr()) };
    names
}
/// All that a draw gets to know about an attribute.
type State = (i32, bool, usize, usize, i32, u32, [bool; 2], u32);
fn state(index: usize) -> State {
    current(|c| {
        let a = &c.inputs.vaos.active()?.attrs[index];
        let kind = [a.normalized, a.integer];
        let buffer = number(&a.buffer);
        let stride = if a.stride == 0 { a.packed() } else { a.stride };
        Ok((
            buffer, a.client, a.offset, stride, a.size, a.ty, kind, a.divisor,
        ))
    })
}
fn attribute_value(index: u32, key: u32) -> i32 {
    let mut value = -1;
    // SAFETY: one integer for all keys used here.
    unsafe { query::<i32>(index, key, &mut value) };
    value
}
fn binding_value(key: u32, index: u32) -> i64 {
    current(|c| indexed(c, key, index))
}
fn point(index: u32, format: Format, stride: i32, offset: usize) {
    set(index, format, stride, offset);
}
const FLOATS: Format = Format {
    size: 3,
    ty: FLOAT,
    normalized: false,
    integer: false,
};
const COLOR: Format = Format {
    size: 4,
    ty: 0x1401,
    normalized: true,
    integer: false,
};

#[test]
fn draws_see_the_same_attributes_as_with_pointers() {
    let _session = Session::open();
    let [old, new] = names(generate_vao);
    let [vertices, instances] = names(generate);
    for name in [vertices, instances] {
        bind_buffer(ARRAY, name);
    }
    bind(old);
    bind_buffer(ARRAY, vertices);
    point(0, FLOATS, 20, 100);
    point(1, COLOR, 20, 112);
    bind_buffer(ARRAY, instances);
    set(
        2,
        Format {
            size: 2,
            ty: 0x1405,
            normalized: false,
            integer: true,
        },
        8,
        32,
    );
    divisor(2, 3);
    let wanted = [0, 1, 2].map(state);
    bind_buffer(ARRAY, 0);

    bind(new);
    // Formats and places first, the buffers later and in another order.
    attribute_format(0, 3, FLOAT, 0, 0);
    attribute_format(1, 4, 0x1401, 1, 12);
    integer_format(2, 2, 0x1405, 0);
    for (index, binding) in [(0, 5), (1, 5), (2, 0)] {
        attribute_binding(index, binding);
    }
    binding_divisor(0, 3);
    bind_vertex_buffer(0, instances, 32, 8);
    bind_vertex_buffer(5, vertices, 100, 20);
    assert_eq!(error(), 0);
    assert_eq!([0, 1, 2].map(state), wanted);
    // Both attributes go to another buffer at once.
    bind_vertex_buffer(5, instances, 40, 16);
    assert_eq!(state(0).0, instances as i32);
    assert_eq!((state(1).2, state(1).3), (52, 16));
    assert_eq!(state(2), wanted[2]);
    let color = [0x82d4, 0x82d5, 0x889f, 0x88fe].map(|key| attribute_value(1, key));
    assert_eq!(color, [5, 12, instances as i32, 0]);
    let binding = [0x82d7, 0x82d8, 0x8f4f, 0x82d6].map(|key| binding_value(key, 0));
    assert_eq!(binding, [32, 8, i64::from(instances), 3]);
}

#[test]
fn the_older_commands_use_the_binding_with_the_number_of_the_attribute() {
    let _session = Session::open();
    let [array] = names(generate_vao);
    let [a, b] = names(generate);
    for name in [b, a] {
        bind_buffer(ARRAY, name);
    }
    bind(array);
    assert_eq!(
        [0x82d7, 0x82d8, 0x8f4f].map(|key| binding_value(key, 4)),
        [0, 16, 0]
    );
    point(1, FLOATS, 0, 64);
    assert_eq!([0x82d7, 0x82d8].map(|key| binding_value(key, 1)), [64, 12]);
    // Attribute 0 looks at the binding that attribute 1 has filled.
    attribute_format(0, 4, 0x1401, 1, 8);
    attribute_binding(0, 1);
    assert_eq!((state(0).0, state(0).2, state(0).3), (a as i32, 72, 12));
    // What the pointer changes reaches both.
    bind_buffer(ARRAY, b);
    point(1, FLOATS, 24, 32);
    assert_eq!((state(0).0, state(0).2, state(0).3), (b as i32, 40, 24));
    // Its own pointer takes attribute 0 back to binding 0.
    bind_vertex_buffer(0, a, 4, 4);
    binding_divisor(0, 2);
    point(0, COLOR, 4, 16);
    assert_eq!((state(0).0, state(0).2, state(0).7), (b as i32, 16, 2));
    assert_eq!(attribute_value(0, 0x82d4), 0);
    assert_eq!(binding_value(0x82d7, 1), 32);
    // And so does a divisor, which leaves the buffer of the binding alone.
    attribute_binding(1, 0);
    divisor(1, 7);
    assert_eq!((state(1).2, state(1).7), (32, 7));
    assert_eq!((state(0).2, state(0).7), (16, 2));
    assert_eq!(error(), 0);
}

#[test]
fn a_binding_without_a_stride_gives_all_vertices_the_same() {
    let _session = Session::open();
    let [array] = names(generate_vao);
    let [name] = names(generate);
    bind_buffer(ARRAY, name);
    bind(array);
    attribute_format(0, 4, 0x1401, 1, 4);
    bind_vertex_buffer(0, name, 0, 0);
    let element = |vertex, instance| {
        current(|c| Ok(c.inputs.vaos.active()?.attrs[0].element(vertex, instance)))
    };
    assert_eq!([element(0, 0), element(9, 0), element(3, 1000)], [0; 3]);
    let shown = [attribute_value(0, 0x88fe), binding_value(0x82d8, 0) as i32];
    assert_eq!(shown, [0, 0]);
    bind_vertex_buffer(0, name, 0, 4);
    assert_eq!([element(9, 0), element(3, 1000)], [9, 3]);
}

#[test]
fn wrong_numbers_and_the_array_of_the_context_are_refused() {
    let _session = Session::open();
    let [array] = names(generate_vao);
    let [name] = names(generate);
    let expect = |code: u32, what: &str| assert_eq!(error(), code, "{what}");
    attribute_format(0, 4, FLOAT, 0, 0);
    expect(INVALID_OPERATION, "no array object");
    bind_vertex_buffer(0, name, 0, 16);
    expect(INVALID_OPERATION, "no array object");
    bind(array);
    attribute_format(16, 4, FLOAT, 0, 0);
    expect(INVALID_VALUE, "attribute");
    attribute_format(0, 5, FLOAT, 0, 0);
    expect(INVALID_VALUE, "size");
    attribute_format(0, 4, 0x1234, 0, 0);
    expect(INVALID_ENUM, "type");
    attribute_format(0, 4, FLOAT, 0, 2048);
    expect(INVALID_VALUE, "relative offset");
    integer_format(0, 4, FLOAT, 0);
    expect(INVALID_ENUM, "floats as integers");
    attribute_binding(0, 16);
    expect(INVALID_VALUE, "binding");
    bind_vertex_buffer(16, name, 0, 16);
    expect(INVALID_VALUE, "binding");
    bind_vertex_buffer(0, name, -1, 16);
    expect(INVALID_VALUE, "offset");
    for stride in [-1, 2049] {
        bind_vertex_buffer(0, name, 0, stride);
        expect(INVALID_VALUE, "stride");
    }
    bind_vertex_buffer(0, 77, 0, 16);
    expect(INVALID_OPERATION, "a name that nobody has made");
    binding_divisor(16, 1);
    expect(INVALID_VALUE, "binding");
    // A buffer that goes away leaves its binding, but only of this array.
    bind_vertex_buffer(3, name, 0, 16);
    attribute_binding(0, 3);
    assert_eq!(state(0).0, name as i32);
    // SAFETY: one name to delete.
    unsafe { delete(1, &name) };
    assert_eq!((state(0).0, binding_value(0x8f4f, 3)), (0, 0));
    expect(0, "all of the last ones");
}
