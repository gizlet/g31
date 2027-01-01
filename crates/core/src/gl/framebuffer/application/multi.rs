//! The packaged core capture and the public function table use identical
//! first/count/offset/base rows. Reads here stop at the GPU job boundary.
use super::*;
use std::ptr::without_provenance;

type Arrays = unsafe extern "C" fn(u32, *const i32, *const i32, i32);
type Elements = unsafe extern "C" fn(u32, *const i32, u32, *const *const c_void, i32);
type Base = unsafe extern "C" fn(u32, *const i32, u32, *const *const c_void, i32, *const i32);
const BYTE: u32 = 0x1401;
const SHORT: u32 = 0x1403;
const COORDS: [[f32; 2]; 8] = [
    [-1., -1.],
    [1., -1.],
    [-1., 1.],
    [1., 1.],
    [0., 0.],
    [0.75, 0.25],
    [-0.5, 0.75],
    [-0.75, -0.5],
];

#[test]
fn multi_draw_keeps_table_ordinals_and_restarts_each_strip() {
    let arrays = gl!(c"glMultiDrawArrays", Arrays);
    let indexed = gl!(c"glMultiDrawElements", Elements);
    let base = gl!(c"glMultiDrawElementsBaseVertex", Base);
    let upload = gl!(c"glBufferData", Upload);
    let _scene = setup(false);
    observe();
    program(false, false, true);
    bind_range(0, allocate(1024), 12, 800);
    elements();
    gl!(c"glDisable", Cap)(DISCARD);
    let mut first = [0, 0, 3];
    let mut counts = [3, 0, 3];
    let mut bases = [-4, 0, 1];
    let mut offsets = [without_provenance(2), null(), without_provenance(8)];
    let data = [65535u16, 4, 5, 6, 6, 1, 0, 65535];
    let q = start();
    begin(TRIANGLES);
    // SAFETY: three rows per command. Both unsigned short triples lie
    // inside the store and skip the leading and trailing guard indices.
    unsafe {
        upload(ELEMENT, 16, data.as_ptr().cast(), 0x88e4);
        arrays(5, first.as_ptr(), counts.as_ptr(), 3);
        indexed(TRIANGLES, counts.as_ptr(), SHORT, offsets.as_ptr(), 3);
        base(
            TRIANGLES,
            counts.as_ptr(),
            SHORT,
            offsets.as_ptr(),
            3,
            bases.as_ptr(),
        );
    }
    end();
    first.fill(0);
    counts.fill(0);
    bases.fill(0);
    offsets.fill(null());
    // SAFETY: replacing the EBO cannot redirect any recorded packet.
    unsafe {
        upload(ELEMENT, 0, null(), 0x88e4);
    }
    assert_eq!(results(q), [6, 6]);
    current(|c| {
        let t = c.inputs.feedback.trace.as_ref().unwrap();
        assert_eq!(t.len(), 6);
        assert_eq!(c.inputs.pending.len(), 6);
        let order = [
            [0, 1, 2],
            [3, 4, 5],
            [4, 5, 6],
            [6, 1, 0],
            [0, 1, 2],
            [7, 2, 1],
        ];
        for (i, (row, indices)) in t.iter().zip(order).enumerate() {
            let xy = indices.map(|j| COORDS[j]);
            let at = 12 + 120 * i;
            assert_eq!(row.0[0], at..at + 120);
            assert_eq!(row.1.len(), 3);
            for (v, p) in row.1.iter().zip(xy) {
                assert_eq!(v.position[..2], p);
            }
            assert_eq!(c.inputs.pending[i].vertices, [xy]);
        }
        Ok(())
    });
}

#[test]
fn multi_draw_restart_compares_the_original_index_before_each_signed_base() {
    let base = gl!(c"glMultiDrawElementsBaseVertex", Base);
    let upload = gl!(c"glBufferData", Upload);
    let _scene = setup(false);
    observe();
    program(false, false, false);
    bind_range(0, allocate(1024), 12, 480);
    elements();
    gl!(c"glPrimitiveRestartIndex", Cap)(0);
    gl!(c"glEnable", Cap)(0x8f9d);
    for (ty, width) in [(BYTE, 1), (SHORT, 2), (0x1405, 4)] {
        let mut data = Vec::new();
        for index in [1u32, 2, 3, 0, 3, 2, 4, 2, 3, 4] {
            data.extend_from_slice(&index.to_le_bytes()[..width]);
        }
        let offsets = [null(), without_provenance(7 * width)];
        let q = start();
        begin(TRIANGLES);
        // SAFETY: offsets denote adjacent streams in the same EBO.
        unsafe {
            upload(ELEMENT, data.len() as isize, data.as_ptr().cast(), 0x88e4);
            base(
                TRIANGLES,
                [7, 3].as_ptr(),
                ty,
                offsets.as_ptr(),
                2,
                [-1, -2].as_ptr(),
            );
        }
        end();
        assert_eq!(results(q), [3, 3]);
    }
    current(|c| {
        let t = c.inputs.feedback.trace.as_ref().unwrap();
        assert_eq!(t.len(), 6);
        for pair in t.as_chunks::<2>().0 {
            assert_eq!(pair[0].1.len(), 6);
            assert_eq!(pair[1].1.len(), 3);
            let all = pair.iter().flat_map(|row| &row.1);
            for (v, i) in all.zip([0, 1, 2, 2, 1, 3, 0, 1, 2]) {
                assert_eq!(v.position[..2], COORDS[i]);
            }
        }
        Ok(())
    });
}

#[test]
fn multi_draw_rejects_invalid_tables_and_mappings_before_any_prefix_is_recorded() {
    let arrays = gl!(c"glMultiDrawArrays", Arrays);
    let indexed = gl!(c"glMultiDrawElements", Elements);
    let base = gl!(c"glMultiDrawElementsBaseVertex", Base);
    let upload = gl!(c"glBufferData", Upload);
    let map = gl!(
        c"glMapBufferRange",
        unsafe extern "C" fn(u32, isize, isize, u32) -> *mut c_void
    );
    let unmap = gl!(c"glUnmapBuffer", extern "C" fn(u32) -> u8);
    let _scene = setup(false);
    observe();
    program(false, false, false);
    bind_range(0, allocate(1024), 12, 480);
    let valid = [3, 3];
    let offsets = [null(), null()];
    let q = start();
    begin(TRIANGLES);
    // SAFETY: invalid pointers are offsets in the named VAO or absent
    // parameter tables that must be rejected before any dereference.
    unsafe {
        arrays(TRIANGLES, null(), null(), 0);
        indexed(TRIANGLES, null(), SHORT, null(), 0);
        base(TRIANGLES, null(), BYTE, null(), 0, null());
        expect(0);
        indexed(TRIANGLES, valid.as_ptr(), BYTE, offsets.as_ptr(), 2);
        expect(INVALID_OPERATION);
    }
    elements();
    unsafe {
        upload(ELEMENT, 3, [0u8, 1, 2].as_ptr().cast(), 0x88e4);
        arrays(7, null(), null(), 0);
        expect(INVALID_ENUM);
        indexed(TRIANGLES, null(), 0x1406, null(), 0);
        expect(INVALID_ENUM);
        arrays(TRIANGLES, null(), null(), -1);
        expect(INVALID_VALUE);
        arrays(TRIANGLES, [0, 3].as_ptr(), [3, -1].as_ptr(), 2);
        expect(INVALID_VALUE);
        arrays(TRIANGLES, [0, -1].as_ptr(), valid.as_ptr(), 2);
        expect(INVALID_VALUE);
        indexed(TRIANGLES, [3, -1].as_ptr(), BYTE, offsets.as_ptr(), 2);
        expect(INVALID_VALUE);
        base(TRIANGLES, valid.as_ptr(), BYTE, offsets.as_ptr(), 2, null());
        expect(INVALID_VALUE);
        for invalid in [1, usize::MAX] {
            indexed(
                TRIANGLES,
                valid.as_ptr(),
                BYTE,
                [null(), without_provenance(invalid)].as_ptr(),
                2,
            );
            expect(INVALID_OPERATION);
        }
        for target in [ELEMENT, ARRAY] {
            assert!(!map(target, 0, 3, 1).is_null());
            indexed(TRIANGLES, valid.as_ptr(), BYTE, offsets.as_ptr(), 2);
            expect(INVALID_OPERATION);
            base(
                TRIANGLES,
                valid.as_ptr(),
                BYTE,
                offsets.as_ptr(),
                2,
                [0, 1].as_ptr(),
            );
            expect(INVALID_OPERATION);
            arrays(TRIANGLES, [0, 3].as_ptr(), valid.as_ptr(), 2);
            // Unindexed draws need no access to the mapped EBO.
            expect(if target == ARRAY {
                INVALID_OPERATION
            } else {
                0
            });
            assert_eq!(unmap(target), 1);
        }
    }
    end();
    assert_eq!(results(q), [2, 2]);
    current(|c| {
        let t = c.inputs.feedback.trace.as_ref().unwrap();
        assert_eq!(t.len(), 2);
        assert_eq!(t[0].0[0], 12..132);
        assert_eq!(t[1].0[0], 132..252);
        Ok(())
    });
}

#[test]
fn gles_has_them_under_other_names() {
    let arrays = gl!(c"glMultiDrawArraysEXT", Arrays);
    let indexed = gl!(c"glMultiDrawElementsEXT", Elements);
    let base = gl!(c"glMultiDrawElementsBaseVertexEXT", Base);
    let _scene = setup(true);
    program(true, false, true);
    let packets = || {
        current(|c| {
            let counts = c.inputs.pending.iter().map(|p| p.vertices.len());
            Ok(counts.collect::<Vec<_>>())
        })
    };
    gl!(c"glDisable", Cap)(DISCARD);
    // SAFETY: each table has as many entries as the command says, and zero
    // draws need none.
    unsafe {
        arrays(TRIANGLES, null(), null(), 0);
        indexed(TRIANGLES, null(), SHORT, null(), 0);
        base(TRIANGLES, null(), SHORT, null(), 0, null());
        expect(0);
        assert_eq!(packets(), [0; 0]);
        arrays(TRIANGLES, [0, 2].as_ptr(), [3, 6].as_ptr(), 2);
    }
    expect(0);
    assert_eq!(packets(), [1, 2]);
}
