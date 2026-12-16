use super::*;

const COMPILE: u32 = 0x1300;
const BOTH: u32 = 0x1301;
fn start(mode: u32) -> u32 {
    let id = gl!(c"glGenLists", extern "C" fn(i32) -> u32)(1);
    gl!(c"glNewList", extern "C" fn(u32, u32))(id, mode);
    expect(0);
    id
}
fn value() -> [i32; 4] {
    let get = gl!(
        c"glGetVertexAttribIiv",
        unsafe extern "C" fn(u32, u32, *mut i32)
    );
    let mut values = [0; 4];
    // SAFETY: space for the four current integer components.
    unsafe { get(1, 0x8626, values.as_mut_ptr()) }
    expect(0);
    values
}

#[test]
fn integer_constants_copy_vectors_and_select_the_replayed_word() {
    session(2, || {
        program(2, "first+3*gl_InstanceID", false);
        gl!(c"glDisableVertexAttribArray", extern "C" fn(u32))(1);
        let scalar = gl!(c"glVertexAttribI1i", extern "C" fn(u32, i32));
        let vector = gl!(c"glVertexAttribI4iv", unsafe extern "C" fn(u32, *const i32));
        let end = gl!(c"glEndList", extern "C" fn());
        let call = gl!(c"glCallList", extern "C" fn(u32));
        for mode in [COMPILE, BOTH] {
            for wide in [false, true] {
                scalar(1, 7);
                let mut source = [11, -16_777_217, 3, 4];
                let id = start(mode);
                if wide {
                    // SAFETY: this source vector is valid only until return.
                    unsafe {
                        vector(1, source.as_ptr());
                    }
                } else {
                    scalar(1, 11);
                }
                end();
                expect(0);
                let expected = if wide { source } else { [11, 0, 0, 1] };
                assert_eq!(
                    value(),
                    if mode == COMPILE {
                        [7, 0, 0, 1]
                    } else {
                        expected
                    }
                );
                source.fill(91);
                scalar(1, 13);
                call(id);
                assert_eq!(value(), expected);
                draw(2);
                expect(0);
                let words = current(|c| Ok(selected(c.inputs.pending.last().unwrap())));
                assert_eq!(words, [(0, 11), (0, 11), (1, 11), (1, 11)]);
            }
        }
    })
}

#[test]
fn both_instanced_commands_fail_immediately_during_display_list_creation() {
    session(2, || {
        program(2, "first", false);
        let arrays = gl!(c"glDrawArraysInstanced", extern "C" fn(u32, i32, i32, i32));
        let end = gl!(c"glEndList", extern "C" fn());
        let call = gl!(c"glCallList", extern "C" fn(u32));
        let pending = || current(|c| Ok(c.inputs.pending.len()));
        for mode in [COMPILE, BOTH] {
            let id = start(mode);
            for count in [1, 2] {
                draw(count);
                expect(INVALID_OPERATION);
                arrays(4, 0, 3, count);
                expect(INVALID_OPERATION);
            }
            end();
            expect(0);
            assert_eq!(pending(), 0);
            call(id);
            expect(0);
            assert_eq!(pending(), 0);
        }
        arrays(4, 0, 3, 1);
        draw(2);
        expect(0);
        assert_eq!(pending(), 2);
    })
}

#[test]
fn attributes_can_change_inside_begin_end_including_during_list_playback() {
    session(2, || {
        let begin = gl!(c"glBegin", extern "C" fn(u32));
        let end = gl!(c"glEnd", extern "C" fn());
        let set = gl!(c"glVertexAttribI4i", extern "C" fn(u32, i32, i32, i32, i32));
        let id = start(COMPILE);
        set(1, 31, 32, 33, 34);
        gl!(c"glEndList", extern "C" fn())();
        begin(0);
        set(1, 21, 0, 0, 1);
        end();
        assert_eq!(value(), [21, 0, 0, 1]);
        begin(0);
        gl!(c"glCallList", extern "C" fn(u32))(id);
        end();
        assert_eq!(value(), [31, 32, 33, 34]);
    })
}
