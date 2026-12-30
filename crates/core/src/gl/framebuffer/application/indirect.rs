//! Draws whose numbers are in a buffer record what the same numbers record as
//! arguments, and refuse what the specification does not allow.
use super::*;
use std::ptr::without_provenance;

const COMMANDS: u32 = 0x8f3f;
type Arrays = extern "C" fn(u32, *const c_void);
type Elements = extern "C" fn(u32, u32, *const c_void);
type Data = unsafe extern "C" fn(u32, isize, *const c_void, u32);
type Instanced = unsafe extern "C" fn(u32, i32, i32, i32);
type Based = unsafe extern "C" fn(u32, i32, u32, *const c_void, i32, i32);

fn upload<T>(target: u32, values: &[T]) {
    let data = gl!(c"glBufferData", Data);
    // SAFETY: the slice holds all bytes that are read.
    unsafe {
        data(
            target,
            size_of_val(values) as isize,
            values.as_ptr().cast(),
            0x88e8,
        )
    }
}

/// A scene with six vertices, and buffers for commands and indices.
fn setup() -> (Scene, [u32; 2]) {
    let scene = Scene::open(true);
    let buffers = names(gl!(c"glGenBuffers", Generate));
    let bind = gl!(c"glBindBuffer", Bind);
    bind(COMMANDS, buffers[0]);
    bind(ELEMENT, buffers[1]);
    upload(ELEMENT, &[9u16, 9, 1, 0, 2, 3, 4, 1]);
    expect(0);
    (scene, buffers)
}

/// The triangles that `draw` records, and the instance of each.
fn recorded(draw: impl FnOnce()) -> Vec<([[f32; 2]; 3], usize)> {
    draw();
    current(|c| {
        let mut all = Vec::new();
        for packet in std::mem::take(&mut c.inputs.pending) {
            for (i, &t) in packet.vertices.iter().enumerate() {
                all.push((t, i / packet.per_instance.max(1)));
            }
        }
        c.inputs.submitted(true);
        Ok(all)
    })
}

#[test]
fn numbers_from_a_buffer_make_the_same_draws() {
    let (_scene, _) = setup();
    let arrays = gl!(c"glDrawArraysIndirect", Arrays);
    let elements = gl!(c"glDrawElementsIndirect", Elements);
    let plain = gl!(c"glDrawArraysInstanced", Instanced);
    let based = gl!(c"glDrawElementsInstancedBaseVertex", Based);
    let guard = u32::MAX;
    for (mode, count, instances, first) in [
        (TRIANGLES, 6, 1, 0),
        (TRIANGLES, 3, 3, 3),
        (TRIANGLES, 0, 5, 0),
        (TRIANGLES, 3, 0, 1),
        (5, 5, 2, 1),
        (6, 4, 1, 2),
    ] {
        upload(COMMANDS, &[guard, guard, count, instances, first, 0, guard]);
        let found = recorded(|| arrays(mode, without_provenance(8)));
        expect(0);
        let [count, instances, first] = [count, instances, first].map(|n| n as i32);
        // SAFETY: all vertices are in the buffer of the scene.
        let wanted = recorded(|| unsafe { plain(mode, first, count, instances) });
        assert_eq!(found, wanted, "{mode} {count} {instances} {first}");
        assert_eq!(found.is_empty(), count == 0 || instances == 0);
    }
    for (count, instances, first, base) in
        [(3, 1, 2, 0), (6, 2, 2, 1), (3, 1, 4, -1i32), (0, 1, 0, 0)]
    {
        upload(COMMANDS, &[count, instances, first, base as u32, 0]);
        let found = recorded(|| elements(TRIANGLES, 0x1403, null()));
        expect(0);
        let at = without_provenance(2 * first as usize);
        // SAFETY: indices and vertices are in the buffers of the scene.
        let wanted = recorded(|| unsafe {
            based(TRIANGLES, count as i32, 0x1403, at, instances as i32, base);
        });
        assert_eq!(found, wanted, "{count} {instances} {first} {base}");
        assert_eq!(found.is_empty(), count == 0);
    }
}

#[test]
fn a_command_joins_the_draws_before_it() {
    let (scene, buffers) = setup();
    let arrays = gl!(c"glDrawArraysIndirect", Arrays);
    let uniform = scene.tint;
    upload(COMMANDS, &[3, 1, 0, 0]);
    draw(6);
    gl!(c"glUniform4f", extern "C" fn(i32, f32, f32, f32, f32))(uniform, 1., 0., 0., 1.);
    arrays(TRIANGLES, null());
    // The numbers are read by now, so that the buffer can go.
    upload(COMMANDS, &[u32::MAX; 4]);
    let delete = gl!(c"glDeleteBuffers", unsafe extern "C" fn(i32, *const u32));
    // SAFETY: one name.
    unsafe { delete(1, &buffers[0]) };
    draw(3);
    expect(0);
    current(|c| {
        let triangles = c.inputs.pending.iter().map(|p| p.vertices.len());
        assert_eq!(triangles.sum::<usize>(), 4);
        Ok(())
    });
}

#[test]
fn commands_outside_of_the_rules_record_nothing() {
    let (_scene, buffers) = setup();
    let arrays = gl!(c"glDrawArraysIndirect", Arrays);
    let elements = gl!(c"glDrawElementsIndirect", Elements);
    let bind = gl!(c"glBindBuffer", Bind);
    upload(COMMANDS, &[3u32, 1, 0, 0, 0]);
    let refused = |code, draw: &dyn Fn()| {
        assert!(recorded(draw).is_empty());
        expect(code);
    };
    refused(INVALID_ENUM, &|| arrays(0xffff, null()));
    refused(INVALID_ENUM, &|| elements(TRIANGLES, 0x1406, null()));
    for offset in [1, 2, usize::MAX] {
        refused(INVALID_VALUE, &|| {
            arrays(TRIANGLES, without_provenance(offset));
        });
    }
    for offset in [8, 20, usize::MAX - 3] {
        refused(INVALID_OPERATION, &|| {
            arrays(TRIANGLES, without_provenance(offset));
        });
    }
    refused(INVALID_OPERATION, &|| {
        elements(TRIANGLES, 0x1403, without_provenance(4));
    });
    // Neither a mapped command nor one without a buffer can be read.
    let map = gl!(
        c"glMapBufferRange",
        extern "C" fn(u32, isize, isize, u32) -> *mut c_void
    );
    assert!(!map(COMMANDS, 0, 4, 1).is_null());
    refused(INVALID_OPERATION, &|| arrays(TRIANGLES, null()));
    gl!(c"glUnmapBuffer", extern "C" fn(u32) -> u8)(COMMANDS);
    bind(COMMANDS, 0);
    refused(INVALID_OPERATION, &|| arrays(TRIANGLES, null()));
    bind(COMMANDS, buffers[0]);
    // Client memory is out of the question, for indices and for arrays.
    bind(ELEMENT, 0);
    refused(INVALID_OPERATION, &|| elements(TRIANGLES, 0x1403, null()));
    bind(ELEMENT, buffers[1]);
    gl!(c"glEnableVertexAttribArray", Cap)(5);
    refused(INVALID_OPERATION, &|| arrays(TRIANGLES, null()));
    gl!(c"glDisableVertexAttribArray", Cap)(5);
    assert_eq!(recorded(|| arrays(TRIANGLES, null())).len(), 1);
    gl!(c"glBindVertexArray", Cap)(0);
    refused(INVALID_OPERATION, &|| arrays(TRIANGLES, null()));
    expect(0);
}

#[test]
fn desktop_contexts_have_no_buffer_for_commands() {
    let _scene = Scene::open(false);
    gl!(c"glDrawArraysIndirect", Arrays)(TRIANGLES, null());
    expect(INVALID_OPERATION);
    gl!(c"glBindBuffer", Bind)(COMMANDS, 0);
    expect(INVALID_ENUM);
}
