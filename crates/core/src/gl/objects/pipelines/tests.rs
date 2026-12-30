use super::*;
use std::ffi::CStr;

const VERTEX: &str = "#version 310 es
    in vec4 at; uniform vec4 tint; uniform float size;
    layout(location = 3) out vec4 color;
    void main() { gl_Position = at; gl_PointSize = size; color = tint; }";
const OTHER_VERTEX: &str = "#version 310 es
    in vec4 at; layout(location = 5) in vec4 more; layout(location = 3) out vec4 color;
    void main() { gl_Position = at; color = more; }";
const FRAGMENT: &str = "#version 320 es
    precision highp float;
    layout(location = 3) in vec4 shade; uniform vec4 tint; uniform sampler2D image;
    out vec4 result;
    void main() { result = shade * tint + texture(image, shade.xy); }";
const COMPUTE_STAGE: &str = "#version 310 es
    layout(local_size_x = 1) in; layout(std430, binding = 0) buffer B { uint n; };
    uniform uint add; void main() { n = add; }";

macro_rules! gl {
    ($name:literal, fn($($arg:ty),*) $(-> $out:ty)?) => {{
        // SAFETY: the function has this signature, and the table is resident.
        unsafe {
            let entry = ((*crate::gl::table()).get_proc)($name.as_ptr());
            assert!(!entry.is_null(), "{:?}", $name);
            std::mem::transmute::<*const c_void, unsafe extern "C" fn($($arg),*) $(-> $out)?>(entry)
        }
    }};
}
fn error() -> u32 {
    let get = gl!(c"glGetError", fn() -> u32);
    // SAFETY: a plain query.
    unsafe { get() }
}
fn within(test: impl FnOnce()) {
    // SAFETY: a context of this thread without a device.
    unsafe {
        let api = &*crate::gl::table();
        let context = (api.create)(0x30a0, std::ptr::null_mut());
        assert!(!context.is_null() && (api.bind)(context));
        test();
        assert_eq!(error(), 0);
        assert!((api.unbind)(context));
        (api.destroy)(context);
    }
}
fn program(stage: u32, text: &str) -> u32 {
    let text = std::ffi::CString::new(text).unwrap();
    let create = gl!(
        c"glCreateShaderProgramv",
        fn(u32, i32, *const *const c_char) -> u32
    );
    // SAFETY: one terminated string.
    let program = unsafe { create(stage, 1, &text.as_ptr()) };
    current(|c| {
        let table = lock(&c.objects);
        let link = table.program(program)?;
        assert!(link.linked() && link.separable, "{}", link.log);
        Ok(())
    });
    program
}
fn location(program: u32, name: &CStr) -> i32 {
    let get = gl!(c"glGetUniformLocation", fn(u32, *const c_char) -> i32);
    // SAFETY: a terminated name.
    unsafe { get(program, name.as_ptr()) }
}
fn new_pipeline() -> u32 {
    let mut name = 0;
    // SAFETY: room for one name.
    unsafe { generate(1, &mut name) };
    name
}
fn of(pipeline: u32, key: u32) -> i32 {
    let mut value = -1;
    // SAFETY: one integer.
    unsafe { parameter(pipeline, key, &mut value) };
    value
}
/// Program and values of a draw.
type Drawn = (Arc<Program>, Vec<f32>, Vec<i32>);
fn draw() -> Result<Option<Drawn>> {
    let mut out = Ok(None);
    current(|c| {
        out = (|| {
            if !c.has_stages()? {
                return Ok(None);
            }
            let bin = c.bound.as_ref().ok_or(INVALID_OPERATION)?.1.graphics()?;
            bin.refresh();
            let values = lock(&bin.values);
            let units = values.samplers[..bin.sampler_count].to_vec();
            Ok(Some((bin.program.clone(), values.numeric.clone(), units)))
        })();
        Ok(())
    });
    out
}
fn value(drawn: &Drawn, stage: Stage, name: &str) -> Vec<f32> {
    let uniforms = drawn.0.uniforms().iter();
    let found = uniforms.filter(|u| graphics::stage_and_name(&u.name) == (stage, name.into()));
    let [u] = found.collect::<Vec<_>>()[..] else {
        panic!("{name}")
    };
    drawn.1[usize::from(u.word)..][..usize::from(u.components)].to_vec()
}

#[test]
fn a_draw_has_the_stages_and_the_uniforms_of_two_programs() {
    within(|| {
        let (vertex, fragment) = (program(0x8b31, VERTEX), program(0x8b30, FRAGMENT));
        let pipeline = new_pipeline();
        assert_eq!(is_pipeline(pipeline), 0);
        use_stages(pipeline, 1, vertex);
        use_stages(pipeline, 2, fragment);
        assert_eq!(is_pipeline(pipeline), 1);
        assert_eq!(draw().err(), Some(INVALID_OPERATION));
        bind(pipeline);
        let floats = gl!(c"glUniform4f", fn(i32, f32, f32, f32, f32));
        let integer = gl!(c"glUniform1i", fn(i32, i32));
        // SAFETY: both have the signatures of the specification.
        let set = |at, x| unsafe { floats(at, x, x, x, x) };
        // No program is active, so there is nothing whose uniforms could be set.
        set(location(vertex, c"tint"), 1.0);
        assert_eq!(error(), INVALID_OPERATION);
        activate(pipeline, vertex);
        set(location(vertex, c"tint"), 1.0);
        activate(pipeline, fragment);
        set(location(fragment, c"tint"), 2.0);
        // SAFETY: as above.
        unsafe { integer(location(fragment, c"image"), 5) };
        assert_eq!(error(), 0);
        let first = draw().unwrap().unwrap();
        assert_eq!(value(&first, Stage::Vertex, "tint"), [1.0; 4]);
        assert_eq!(value(&first, Stage::Fragment, "tint"), [2.0; 4]);
        assert_eq!(value(&first, Stage::Vertex, "size"), [0.0]);
        assert_eq!(first.2, [5]);

        // A change through the name of the program counts as well.
        let of_program = gl!(c"glProgramUniform1f", fn(u32, i32, f32));
        // SAFETY: as above.
        unsafe { of_program(vertex, location(vertex, c"size"), 7.0) };
        let second = draw().unwrap().unwrap();
        assert!(Arc::ptr_eq(&first.0, &second.0));
        assert_eq!(value(&second, Stage::Vertex, "size"), [7.0]);
        assert_eq!(value(&second, Stage::Fragment, "tint"), [2.0; 4]);

        // Another vertex stage, and back to the first one.
        let other = program(0x8b31, OTHER_VERTEX);
        use_stages(pipeline, 1, other);
        let third = draw().unwrap().unwrap();
        assert!(!Arc::ptr_eq(&first.0, &third.0));
        assert_eq!(value(&third, Stage::Fragment, "tint"), [2.0; 4]);
        let slots = current(|c| Ok(c.bound.as_ref().unwrap().1.graphics()?.all_locations));
        let attributes = third.0.general_attributes();
        assert_eq!(attributes[1].name, "more");
        assert_eq!((slots[0], slots[1]), (0, 5));
        use_stages(pipeline, 1, vertex);
        assert!(Arc::ptr_eq(&first.0, &draw().unwrap().unwrap().0));
        assert_eq!(
            [0x8b31, 0x8b30, 0x91b9, 0x8259].map(|key| of(pipeline, key)),
            [vertex as i32, fragment as i32, 0, fragment as i32]
        );
    });
}

#[test]
fn a_program_in_use_comes_before_the_pipeline() {
    within(|| {
        let use_program = gl!(c"glUseProgram", fn(u32));
        let delete_program = gl!(c"glDeleteProgram", fn(u32));
        let is_program = gl!(c"glIsProgram", fn(u32) -> u8);
        let link = gl!(c"glLinkProgram", fn(u32));
        let (vertex, fragment) = (program(0x8b31, VERTEX), program(0x8b30, FRAGMENT));
        let pipeline = new_pipeline();
        use_stages(pipeline, u32::MAX, vertex);
        use_stages(pipeline, 2, fragment);
        assert_eq!(
            [0x8b31, 0x8b30].map(|key| of(pipeline, key)),
            [vertex, fragment].map(|p| p as i32)
        );
        bind(pipeline);
        let both = draw().unwrap().unwrap().0;
        let current_program = || current(|c| Ok((c.current(), c.pipelines.bound)));
        // SAFETY: these have the signatures of the specification.
        unsafe {
            // One stage alone draws nothing, without an error.
            use_program(vertex);
            assert!(draw().unwrap().is_none());
            assert_eq!(current_program(), (vertex, pipeline));
            use_program(0);
            assert!(Arc::ptr_eq(&both, &draw().unwrap().unwrap().0));
            assert_eq!(current_program(), (0, pipeline));
            // Programs stay as long as a pipeline uses them.
            delete_program(vertex);
            assert_eq!(is_program(vertex), 1);
            assert!(draw().unwrap().is_some());
            link(fragment);
            assert_eq!(error(), 0);
            assert!(draw().is_err() || draw().unwrap().is_some());
            use_stages(pipeline, 1, 0);
            assert_eq!(is_program(vertex), 0);
            assert!(draw().unwrap().is_none());
            delete(1, &pipeline);
            assert_eq!(draw().err(), Some(INVALID_OPERATION));
            assert_eq!((is_pipeline(pipeline), current_program()), (0, (0, 0)));
            delete_program(fragment);
            assert_eq!(is_program(fragment), 0);
        }
    });
}

#[test]
fn pipelines_refuse_what_does_not_fit() {
    within(|| {
        let (vertex, fragment) = (program(0x8b31, VERTEX), program(0x8b30, FRAGMENT));
        let wrong = program(0x8b30, &FRAGMENT.replace("location = 3", "location = 4"));
        let compute = program(0x91b9, COMPUTE_STAGE);
        let pipeline = new_pipeline();
        let expect = |code: u32, call: &dyn Fn()| {
            call();
            assert_eq!(error(), code);
        };
        expect(INVALID_OPERATION, &|| bind(77));
        expect(INVALID_OPERATION, &|| use_stages(77, 1, vertex));
        expect(INVALID_OPERATION, &|| activate(77, vertex));
        expect(INVALID_OPERATION, &|| validate(77));
        expect(INVALID_VALUE, &|| use_stages(pipeline, 0x40, vertex));
        expect(INVALID_VALUE, &|| use_stages(pipeline, 1, 777));
        expect(INVALID_ENUM, &|| assert_eq!(of(pipeline, 0x1234), -1));
        let separable = gl!(c"glProgramParameteri", fn(u32, u32, i32));
        // SAFETY: this has the signature of the specification.
        expect(0, &|| unsafe { separable(vertex, 0x8258, 0) });
        expect(INVALID_OPERATION, &|| use_stages(pipeline, 1, vertex));
        // SAFETY: as above.
        expect(0, &|| unsafe { separable(vertex, 0x8258, 1) });

        validate(pipeline);
        assert_eq!(of(pipeline, 0x8b83), 0);
        use_stages(pipeline, 1, vertex);
        use_stages(pipeline, 2, wrong);
        use_stages(pipeline, 0x20, compute);
        bind(pipeline);
        assert_eq!(draw().err(), Some(INVALID_OPERATION));
        validate(pipeline);
        assert_eq!(of(pipeline, 0x8b83), 0);
        let mut text = [0 as c_char; 100];
        let mut length = 0;
        // SAFETY: room for as many characters as it says.
        unsafe { log(pipeline, 100, &mut length, text.as_mut_ptr()) };
        assert_eq!(of(pipeline, 0x8b84), length + 1);
        // SAFETY: a terminated string.
        let text = unsafe { CStr::from_ptr(text.as_ptr()) }.to_str().unwrap();
        assert!(text.contains("no vertex producer"), "{text}");
        use_stages(pipeline, 2, fragment);
        validate(pipeline);
        assert_eq!((of(pipeline, 0x8b83), of(pipeline, 0x8b84)), (1, 0));
        assert!(draw().unwrap().is_some());
        assert!(current(|c| Ok(c.compute_program().is_ok())));
        activate(pipeline, compute);
        let set = gl!(c"glUniform1ui", fn(i32, u32));
        // SAFETY: as above.
        expect(0, &|| unsafe { set(location(compute, c"add"), 3) });
    });
}

#[test]
fn sources_with_errors_leave_a_program_with_the_messages() {
    within(|| {
        let create = gl!(
            c"glCreateShaderProgramv",
            fn(u32, i32, *const *const c_char) -> u32
        );
        let text = c"#version 310 es\nvoid main() { gl_Position = nothing; }";
        // SAFETY: one terminated string.
        let program = unsafe { create(0x8b31, 1, &text.as_ptr()) };
        assert_ne!((program, error()), (0, 1));
        current(|c| {
            let table = lock(&c.objects);
            let link = table.program(program)?;
            assert!(
                !link.linked() && link.log.contains("undeclared"),
                "{}",
                link.log
            );
            Ok(())
        });
        // SAFETY: these fail before they read a string.
        unsafe {
            assert_eq!(create(0x1234, 1, &text.as_ptr()), 0);
            assert_eq!(error(), INVALID_ENUM);
            assert_eq!(create(0x8b31, -1, &text.as_ptr()), 0);
            assert_eq!(error(), INVALID_VALUE);
        }
    });
}
