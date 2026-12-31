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
fn a_lone_stage_tells_what_it_exchanges() {
    const INPUT: u32 = 0x92e3;
    const OUTPUT: u32 = 0x92e4;
    const INT_VEC2: i32 = 0x8b53;
    const FLOAT_VEC4: i32 = 0x8b52;
    const FLOAT_MAT3: i32 = 0x8b5b;
    within(|| {
        let vertex = program(
            0x8b31,
            "#version 310 es
            in vec4 at; struct S { mat3 m; vec4 v[2]; };
            layout(location = 2) flat out ivec2 list[3]; out S s; out vec4 unused;
            void main() { gl_Position = at; list[1] = ivec2(1); s.m = mat3(2.0); s.v[0] = at; }",
        );
        let fragment = program(
            0x8b30,
            "#version 310 es
            precision highp float; struct S { mat3 m; vec4 v[2]; };
            layout(location = 2) flat in highp ivec2 list[3]; in S s;
            uniform Block { vec4 used[2]; } block; out highp ivec2 color[2];
            void main() { color[1] = list[2] + ivec2(s.v[1].xy + gl_FragCoord.xy + block.used[1].xy); }",
        );
        let count = |program: u32, kind: u32| {
            let get = gl!(c"glGetProgramInterfaceiv", fn(u32, u32, u32, *mut i32));
            let mut value = -1;
            // SAFETY: one integer.
            unsafe { get(program, kind, 0x92f5, &mut value) };
            value
        };
        // Type, size, location, and whether each stage uses it.
        let resource = |program: u32, kind: u32, name: &CStr| {
            let index = gl!(
                c"glGetProgramResourceIndex",
                fn(u32, u32, *const c_char) -> u32
            );
            // SAFETY: a terminated name.
            let index = unsafe { index(program, kind, name.as_ptr()) };
            let get = gl!(
                c"glGetProgramResourceiv",
                fn(u32, u32, u32, i32, *const u32, i32, *mut i32, *mut i32)
            );
            let keys = [0x92fa, 0x92fb, 0x930e, 0x9306, 0x930a];
            let mut values = [-9; 5];
            let out = values.as_mut_ptr();
            if index != u32::MAX {
                // SAFETY: five keys and room for their values.
                unsafe {
                    get(
                        program,
                        kind,
                        index,
                        5,
                        keys.as_ptr(),
                        5,
                        std::ptr::null_mut(),
                        out,
                    )
                };
            }
            (index != u32::MAX).then_some(values)
        };
        let place = |program: u32, kind: u32, name: &CStr| {
            let get = gl!(
                c"glGetProgramResourceLocation",
                fn(u32, u32, *const c_char) -> i32
            );
            // SAFETY: a terminated name.
            unsafe { get(program, kind, name.as_ptr()) }
        };
        assert_eq!([count(vertex, INPUT), count(vertex, OUTPUT)], [1, 4]);
        for (name, expected) in [
            (c"list[0]", Some([INT_VEC2, 3, 2, 1, 0])),
            (c"list", Some([INT_VEC2, 3, 2, 1, 0])),
            (c"list[1]", None),
            (c"s.m", Some([FLOAT_MAT3, 1, -1, 1, 0])),
            (c"s.v[0]", Some([FLOAT_VEC4, 2, -1, 1, 0])),
            (c"gl_Position", Some([FLOAT_VEC4, 1, -1, 1, 0])),
            (c"unused", None),
            (c"s", None),
        ] {
            assert_eq!(resource(vertex, OUTPUT, name), expected, "{name:?}");
        }
        assert_eq!(
            resource(vertex, INPUT, c"at"),
            Some([FLOAT_VEC4, 1, 0, 1, 0])
        );
        assert_eq!([count(fragment, INPUT), count(fragment, OUTPUT)], [3, 1]);
        for (name, expected) in [
            (c"list[0]", Some([INT_VEC2, 3, 2, 0, 1])),
            (c"s.v[0]", Some([FLOAT_VEC4, 2, -1, 0, 1])),
            (c"gl_FragCoord", Some([FLOAT_VEC4, 1, -1, 0, 1])),
            (c"s.m", None),
        ] {
            assert_eq!(resource(fragment, INPUT, name), expected, "{name:?}");
        }
        let color = resource(fragment, OUTPUT, c"color");
        assert_eq!(color, Some([INT_VEC2, 2, 0, 0, 1]));
        let block = resource(fragment, 0x92e1, c"Block.used");
        assert_eq!(block, Some([FLOAT_VEC4, 2, -1, 0, 1]));
        // The elements of an array have locations of their own.
        for (program, kind, name, expected) in [
            (vertex, OUTPUT, c"list[2]", 4),
            (vertex, OUTPUT, c"list[3]", -1),
            (vertex, OUTPUT, c"s.m", -1),
            (fragment, INPUT, c"list[1]", 3),
            (fragment, OUTPUT, c"color[1]", 1),
            (fragment, OUTPUT, c"color", 0),
        ] {
            assert_eq!(place(program, kind, name), expected, "{name:?}");
        }
        let color = gl!(c"glGetFragDataLocation", fn(u32, *const c_char) -> i32);
        // SAFETY: terminated names.
        let places =
            [c"color", c"color[1]", c"color[2]"].map(|n| unsafe { color(fragment, n.as_ptr()) });
        assert_eq!(places, [0, 1, -1]);
    });
}

#[test]
fn a_pipeline_captures_what_its_vertex_program_asks_for() {
    within(|| {
        let captured = |text: &CStr, names: &[&CStr]| {
            let shader = gl!(c"glCreateShader", fn(u32) -> u32);
            let source = gl!(
                c"glShaderSource",
                fn(u32, i32, *const *const c_char, *const i32)
            );
            let set = gl!(
                c"glTransformFeedbackVaryings",
                fn(u32, i32, *const *const c_char, u32)
            );
            let one = |name: &CStr, object: u32| {
                // SAFETY: a command with one name.
                unsafe {
                    let entry = ((*crate::gl::table()).get_proc)(name.as_ptr());
                    std::mem::transmute::<*const c_void, unsafe extern "C" fn(u32)>(entry)(object);
                }
            };
            let names: Vec<_> = names.iter().map(|name| name.as_ptr()).collect();
            let create = gl!(c"glCreateProgram", fn() -> u32);
            let attach = gl!(c"glAttachShader", fn(u32, u32));
            let parameter = gl!(c"glProgramParameteri", fn(u32, u32, i32));
            // SAFETY: the strings are terminated, and there are as many names.
            unsafe {
                let (program, id) = (create(), shader(0x8b31));
                source(id, 1, &text.as_ptr(), std::ptr::null());
                one(c"glCompileShader", id);
                attach(program, id);
                parameter(program, 0x8258, 1);
                set(program, names.len() as i32, names.as_ptr(), 0x8c8c);
                one(c"glLinkProgram", program);
                program
            }
        };
        let vertex = captured(
            c"#version 310 es
            in vec4 at; struct S { mat2 m; int n; }; flat out S s[2];
            layout(location = 3) out vec4 color;
            void main() { gl_Position = at; color = at; s[1].m = mat2(at.x); s[1].n = s[0].n = 3; }",
            &[c"s[1].m", c"color", c"s[0].n"],
        );
        let fragment = program(0x8b30, FRAGMENT);
        let pipeline = new_pipeline();
        use_stages(pipeline, 1, vertex);
        bind(pipeline);
        assert_eq!(error(), 0);
        // Nothing can be drawn, but captured.
        assert!(draw().unwrap().is_none());
        let names = |program: &Program| -> Vec<String> {
            let varyings = program.feedback().unwrap().varyings().iter();
            varyings.map(|v| v.name.clone()).collect()
        };
        let expected = ["s[1].m", "color", "s[0].n"];
        let alone = current(|c| c.feedback_program().map(Some)).unwrap();
        assert_eq!(names(&alone), expected);
        assert!(!current(|c| Ok(c.only_captures())));
        use_stages(pipeline, 2, fragment);
        let (both, ..) = draw().unwrap().unwrap();
        assert_eq!(names(&both), expected);
        assert!(both.feedback().unwrap().interleaved());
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
