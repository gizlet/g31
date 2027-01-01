//! Commands that name the program whose uniforms they set, instead of the one
//! in use, and those for programs in binary form.
use super::*;
use crate::gl::objects::uniforms::{integers, matrices, set_integers, unsigned};

/// The driver has no binary format of its own. Its cache of compiled programs
/// does the same without the help of the application.
const FORMATS: i32 = 0;
const RETRIEVABLE: u32 = 0x8257;
const SEPARABLE: u32 = 0x8258;

/// Run a command for the program in use while `program` stands in for that.
fn with(program: u32, set: impl FnOnce()) {
    let before = within(|c| c.exchange_program(program).map(Some));
    let Some(before) = before else {
        return;
    };
    set();
    within(|c| {
        c.restore_program(before);
        Ok(())
    })
}

unsafe extern "C" fn floats_at<const N: usize>(p: u32, at: i32, count: i32, data: *const f32) {
    // SAFETY: the caller provides what the command without a program takes.
    with(p, || unsafe { uniform_vector::<N>(at, count, data) })
}
unsafe extern "C" fn integers_at<const N: usize>(p: u32, at: i32, count: i32, data: *const u32) {
    // SAFETY: as above.
    with(p, || unsafe { integers::<N>(at, count, data) })
}
unsafe extern "C" fn unsigned_at<const N: usize>(p: u32, at: i32, count: i32, data: *const u32) {
    // SAFETY: as above.
    with(p, || unsafe { unsigned::<N>(at, count, data) })
}
unsafe extern "C" fn matrices_at<const COLUMNS: usize, const ROWS: usize>(
    p: u32,
    at: i32,
    count: i32,
    transpose: u8,
    data: *const f32,
) {
    // SAFETY: as above.
    with(p, || unsafe {
        matrices::<COLUMNS, ROWS>(at, count, transpose, data)
    })
}
unsafe extern "C" fn matrix4_at(p: u32, at: i32, count: i32, transpose: u8, data: *const f32) {
    // SAFETY: as above.
    with(p, || unsafe { matrix4(at, count, transpose, data) })
}
extern "C" fn float1(p: u32, at: i32, x: f32) {
    with(p, || uniform1f(at, x))
}
extern "C" fn float2(p: u32, at: i32, x: f32, y: f32) {
    with(p, || uniform2f(at, x, y))
}
extern "C" fn float3(p: u32, at: i32, x: f32, y: f32, z: f32) {
    with(p, || uniform3f(at, x, y, z))
}
extern "C" fn float4(p: u32, at: i32, x: f32, y: f32, z: f32, w: f32) {
    with(p, || uniform4f(at, x, y, z, w))
}
extern "C" fn integer1<const SIGNED: bool>(p: u32, at: i32, x: u32) {
    with(p, || set_integers::<SIGNED>(at, &[x]))
}
extern "C" fn integer2<const SIGNED: bool>(p: u32, at: i32, x: u32, y: u32) {
    with(p, || set_integers::<SIGNED>(at, &[x, y]))
}
extern "C" fn integer3<const SIGNED: bool>(p: u32, at: i32, x: u32, y: u32, z: u32) {
    with(p, || set_integers::<SIGNED>(at, &[x, y, z]))
}
extern "C" fn integer4<const SIGNED: bool>(p: u32, at: i32, x: u32, y: u32, z: u32, w: u32) {
    with(p, || set_integers::<SIGNED>(at, &[x, y, z, w]))
}

extern "C" fn set_parameter(program: u32, name: u32, value: i32) {
    current(|c| {
        let mut table = lock(&c.objects);
        let link = table.program_mut(program)?;
        let hint = match name {
            RETRIEVABLE => &mut link.retrievable,
            SEPARABLE => &mut link.separable,
            _ => return Err(INVALID_ENUM),
        };
        *hint = match value {
            0 | 1 => value != 0,
            _ => return Err(INVALID_VALUE),
        };
        Ok(())
    })
}
/// `glGetProgramiv` for what this module knows about.
pub(super) fn parameter(program: &Link, name: u32) -> Option<i32> {
    match name {
        RETRIEVABLE => Some(program.retrievable.into()),
        SEPARABLE => Some(program.separable.into()),
        // The length of the binary.
        0x8741 => Some(0),
        _ => None,
    }
}
/// A program for pipelines from the source of its only stage.
unsafe extern "C" fn create_with(stage: u32, count: i32, strings: *const *const c_char) -> u32 {
    let shader = create_shader(stage);
    if shader == 0 {
        return 0;
    }
    // SAFETY: the caller provides `count` terminated strings.
    unsafe { source(shader, count, strings, null()) };
    if count < 0 || count > 0 && strings.is_null() {
        delete_shader(shader);
        return 0;
    }
    compile(shader);
    let program = create_program();
    set_parameter(program, SEPARABLE, 1);
    if current(|c| Ok(lock(&c.objects).shader(shader)?.compiled())) {
        attach(program, shader);
        link(program);
        detach(program, shader);
    }
    current(|c| {
        let mut table = lock(&c.objects);
        let log = std::mem::take(&mut table.shader_mut(shader)?.log);
        table.program_mut(program)?.log.insert_str(0, &log);
        table.delete_shader(shader)
    });
    program
}
unsafe extern "C" fn binary(
    program: u32,
    _capacity: i32,
    length: *mut i32,
    _format: *mut u32,
    _data: *mut c_void,
) {
    current::<(), _>(|c| {
        lock(&c.objects).program(program)?;
        if !length.is_null() {
            // SAFETY: one integer of the caller.
            unsafe { length.write(0) };
        }
        debug_assert_eq!(FORMATS, 0);
        Err(INVALID_OPERATION)
    })
}
extern "C" fn load_binary(program: u32, _format: u32, _data: *const c_void, _length: i32) {
    current::<(), _>(|c| {
        lock(&c.objects).program(program)?;
        Err(INVALID_ENUM)
    })
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glProgramParameteri" => set_parameter as _,
        b"glCreateShaderProgramv" => create_with as _,
        b"glGetProgramBinary" => binary as _,
        b"glProgramBinary" => load_binary as _,
        b"glProgramUniform1f" => float1 as _,
        b"glProgramUniform2f" => float2 as _,
        b"glProgramUniform3f" => float3 as _,
        b"glProgramUniform4f" => float4 as _,
        b"glProgramUniform1i" => integer1::<true> as _,
        b"glProgramUniform2i" => integer2::<true> as _,
        b"glProgramUniform3i" => integer3::<true> as _,
        b"glProgramUniform4i" => integer4::<true> as _,
        b"glProgramUniform1ui" => integer1::<false> as _,
        b"glProgramUniform2ui" => integer2::<false> as _,
        b"glProgramUniform3ui" => integer3::<false> as _,
        b"glProgramUniform4ui" => integer4::<false> as _,
        b"glProgramUniform1fv" => floats_at::<1> as _,
        b"glProgramUniform2fv" => floats_at::<2> as _,
        b"glProgramUniform3fv" => floats_at::<3> as _,
        b"glProgramUniform4fv" => floats_at::<4> as _,
        b"glProgramUniform1iv" => integers_at::<1> as _,
        b"glProgramUniform2iv" => integers_at::<2> as _,
        b"glProgramUniform3iv" => integers_at::<3> as _,
        b"glProgramUniform4iv" => integers_at::<4> as _,
        b"glProgramUniform1uiv" => unsigned_at::<1> as _,
        b"glProgramUniform2uiv" => unsigned_at::<2> as _,
        b"glProgramUniform3uiv" => unsigned_at::<3> as _,
        b"glProgramUniform4uiv" => unsigned_at::<4> as _,
        b"glProgramUniformMatrix2fv" => matrices_at::<2, 2> as _,
        b"glProgramUniformMatrix3fv" => matrices_at::<3, 3> as _,
        b"glProgramUniformMatrix4fv" => matrix4_at as _,
        b"glProgramUniformMatrix2x3fv" => matrices_at::<2, 3> as _,
        b"glProgramUniformMatrix2x4fv" => matrices_at::<2, 4> as _,
        b"glProgramUniformMatrix3x2fv" => matrices_at::<3, 2> as _,
        b"glProgramUniformMatrix3x4fv" => matrices_at::<3, 4> as _,
        b"glProgramUniformMatrix4x2fv" => matrices_at::<4, 2> as _,
        b"glProgramUniformMatrix4x3fv" => matrices_at::<4, 3> as _,
        _ => crate::gl::objects::pipelines::lookup(name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VERTEX: &str =
        "#version 300 es\nin vec2 p; void main() { gl_Position = vec4(p, 0.0, 1.0); }";
    const FRAGMENT: &str = "#version 300 es
        precision highp float; precision highp int;
        uniform vec4 tint[2]; uniform ivec2 cell; uniform uint bits; uniform mat3x2 turn;
        uniform mat4 view; uniform bool on; uniform sampler2D image; out vec4 color;
        void main() {
            color = tint[cell.x & 1] + view[1] + texture(image, turn[2]);
            color.x += float(bits + uint(cell.y)) * float(on);
        }";

    fn linked() -> u32 {
        let program = create_program();
        for (stage, text) in [(0x8b31, VERTEX), (0x8b30, FRAGMENT)] {
            let shader = create_shader(stage);
            // SAFETY: the text is readable through its length.
            unsafe { source(shader, 1, &text.as_ptr().cast(), &(text.len() as i32)) };
            compile(shader);
            attach(program, shader);
        }
        link(program);
        program
    }
    fn place(program: u32, name: &CStr) -> i32 {
        // SAFETY: a terminated name.
        unsafe { uniform_location(program, name.as_ptr()) }
    }
    fn numbers<const N: usize>(program: u32, name: &CStr) -> [f32; N] {
        let mut out = [0f32; 16];
        // SAFETY: no uniform of the shader has more than sixteen numbers.
        unsafe { get_uniform::<false>(program, place(program, name), out.as_mut_ptr().cast()) };
        std::array::from_fn(|i| out[i])
    }

    #[test]
    fn uniforms_of_a_program_change_while_another_one_is_in_use() {
        // SAFETY: a private context without a device, and data of these sizes.
        unsafe {
            let context = create(0x30a0, null_mut());
            assert!(bind(context));
            let (used, other) = (linked(), linked());
            use_program(used);
            let at = |name| place(other, name);
            float4(other, at(c"tint[1]"), 1., 2., 3., 4.);
            integer2::<true>(other, at(c"cell"), 7, -8i32 as u32);
            integer1::<false>(other, at(c"bits"), 9);
            integer1::<true>(other, at(c"on"), 5);
            integer1::<true>(other, at(c"image"), 3);
            let turn = [1f32, 2., 3., 4., 5., 6.];
            matrices_at::<3, 2>(other, at(c"turn"), 1, 0, turn.as_ptr());
            let view: [f32; 16] = std::array::from_fn(|i| i as f32);
            matrix4_at(other, at(c"view"), 1, 0, view.as_ptr());
            assert_eq!(get_error(), 0);
            assert_eq!(numbers(other, c"tint[1]"), [1., 2., 3., 4.]);
            assert_eq!(numbers(other, c"cell"), [7., -8.]);
            assert_eq!(numbers(other, c"bits"), [9.]);
            assert_eq!(numbers(other, c"on"), [1.]);
            assert_eq!(numbers(other, c"image"), [3.]);
            assert_eq!(numbers(other, c"turn"), turn);
            assert_eq!(numbers(other, c"view"), view);
            // The program in use has kept everything and is still in use.
            assert_eq!(numbers(used, c"tint[1]"), [0.; 4]);
            assert_eq!(numbers(used, c"view"), [0.; 16]);
            assert_eq!(current(|c| Ok(c.current())), used);
            floats_at::<4>(other, at(c"tint"), 2, [6f32; 8].as_ptr());
            uniform1f(place(used, c"bits"), 1.);
            assert_eq!(get_error(), INVALID_OPERATION);
            assert_eq!(numbers(other, c"tint"), [6.; 4]);
            // The same without a program in use.
            use_program(0);
            float4(other, at(c"tint"), 0., 1., 0., 1.);
            assert_eq!((get_error(), current(|c| Ok(c.current()))), (0, 0));
            assert_eq!(numbers(other, c"tint"), [0., 1., 0., 1.]);
            for (program, code) in [(777, INVALID_VALUE), (create_program(), INVALID_OPERATION)] {
                float1(program, 0, 1.);
                assert_eq!(get_error(), code);
            }
            // Deleting the program afterwards finds no user that is left.
            delete_program(other);
            assert_eq!(is_program(other), 0);
            assert!(unbind(context));
            destroy(context);
        }
    }

    #[test]
    fn programs_have_no_binary_form_but_keep_their_hints() {
        // SAFETY: a private context without a device, and outputs of one value.
        unsafe {
            let context = create(0x30a0, null_mut());
            assert!(bind(context));
            let program = linked();
            let get = |name| {
                let mut value = -1;
                program_iv(program, name, &mut value);
                value
            };
            assert_eq!([RETRIEVABLE, SEPARABLE, 0x8741].map(get), [0; 3]);
            set_parameter(program, RETRIEVABLE, 1);
            set_parameter(program, SEPARABLE, 1);
            assert_eq!([RETRIEVABLE, SEPARABLE].map(get), [1; 2]);
            assert_eq!(get_error(), 0);
            for (name, value, code) in [(RETRIEVABLE, 2, INVALID_VALUE), (0x1234, 1, INVALID_ENUM)]
            {
                set_parameter(program, name, value);
                assert_eq!(get_error(), code);
            }
            let (mut length, mut format, mut data) = (-1, 0, [0u8; 8]);
            binary(
                program,
                8,
                &mut length,
                &mut format,
                data.as_mut_ptr().cast(),
            );
            assert_eq!((get_error(), length), (INVALID_OPERATION, 0));
            load_binary(program, 1, data.as_ptr().cast(), 8);
            assert_eq!(get_error(), INVALID_ENUM);
            assert!(unbind(context));
            destroy(context);
        }
    }
}
