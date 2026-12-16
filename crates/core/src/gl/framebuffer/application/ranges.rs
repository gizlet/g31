//! Range draws use the real GL function table and snapshot the exact EBO
//! stream. No renderer or native platform is required for this capture.
use super::*;

#[path = "multi.rs"]
mod multi_draw;

type Ranged = unsafe extern "C" fn(u32, u32, u32, i32, u32, *const c_void);
type WithBase = unsafe extern "C" fn(u32, u32, u32, i32, u32, *const c_void, i32);
type Upload = unsafe extern "C" fn(u32, isize, *const c_void, u32);

fn elements() {
    let [ebo] = names(gl!(c"glGenBuffers", Generate));
    gl!(c"glBindBuffer", Bind)(ELEMENT, ebo);
}

#[test]
fn raw_bounds_precede_signed_base_and_nonzero_offsets_count_bytes() {
    let ranged = gl!(c"glDrawRangeElements", Ranged);
    let with_base = gl!(c"glDrawRangeElementsBaseVertex", WithBase);
    let upload = gl!(c"glBufferData", Upload);
    for es in [true, false] {
        let _scene = setup(es);
        observe();
        program(es, false, true);
        bind_range(0, allocate(4096), 12, 2400);
        elements();
        gl!(c"glDisable", Cap)(DISCARD);
        for (ty, width) in [(0x1401, 1), (0x1403, 2), (0x1405, 4)] {
            let mut bytes = Vec::new();
            for v in [0xffu32, 0, 1, 2, 3, 2, 4, 0xff] {
                bytes.extend_from_slice(&v.to_le_bytes()[..width]);
            }
            let query = start();
            begin(TRIANGLES);
            // SAFETY: two live, disjoint triples following a guard in the EBO.
            unsafe {
                upload(ELEMENT, bytes.len() as isize, bytes.as_ptr().cast(), 0x88e4);
                ranged(TRIANGLES, 0, 2, 3, ty, std::ptr::without_provenance(width));
                with_base(
                    TRIANGLES,
                    2,
                    4,
                    3,
                    ty,
                    std::ptr::without_provenance(4 * width),
                    -1,
                );
            }
            end();
            assert_eq!(results(query), [2, 2]);
            // Replacing the element store must not redirect a sealed draw.
            unsafe {
                upload(ELEMENT, 0, null(), 0x88e4);
            }
        }
        current(|c| {
            let trace = c.inputs.feedback.trace.as_ref().unwrap();
            assert_eq!(trace.len(), 6);
            assert_eq!(c.inputs.pending.len(), 6);
            for (i, row) in trace.iter().enumerate() {
                let start = 12 + (i % 2) * 120;
                // Each new BeginTransformFeedback starts at the binding offset.
                assert_eq!(row.0[0], start..start + 120);
                let points = if i % 2 == 0 {
                    [[-1., -1.], [1., -1.], [-1., 1.]]
                } else {
                    [[-1., 1.], [1., -1.], [1., 1.]]
                };
                assert_eq!(row.1.len(), 3);
                for (vertex, xy) in row.1.iter().zip(points) {
                    assert_eq!(vertex.position[..2], xy)
                }
                assert_eq!(c.inputs.pending[i].vertices, [points]);
            }
            Ok(())
        });
    }
}

#[test]
fn range_restart_uses_raw_indices_and_base_addition_wraps_at_32_bits() {
    let draw = gl!(c"glDrawRangeElementsBaseVertex", WithBase);
    let upload = gl!(c"glBufferData", Upload);
    for es in [true, false] {
        let _scene = setup(es);
        observe();
        program(es, false, false);
        bind_range(0, allocate(1024), 12, 480);
        elements();
        let cap = if es { 0x8d69 } else { 0x8f9d };
        let marker = if es { 0xffu8 } else { 0 };
        if !es {
            gl!(c"glPrimitiveRestartIndex", Cap)(0);
        }
        let query = start();
        begin(TRIANGLES);
        gl!(c"glEnable", Cap)(cap);
        let split = [1, 2, 3, marker, 3, 2, 4];
        let wrap = [u32::MAX - 1, u32::MAX, 0];
        // SAFETY: both complete EBO streams select valid vertices after the
        // restart comparison and signed base addition in that order.
        unsafe {
            upload(ELEMENT, 7, split.as_ptr().cast(), 0x88e4);
            draw(TRIANGLES, 0, 255, 7, 0x1401, null(), -1);
        }
        gl!(c"glDisable", Cap)(cap);
        unsafe {
            upload(ELEMENT, 12, wrap.as_ptr().cast(), 0x88e4);
            draw(TRIANGLES, 0, u32::MAX, 3, 0x1405, null(), 2);
        }
        end();
        assert_eq!(results(query), [3, 3]);
        current(|c| {
            let t = c.inputs.feedback.trace.as_ref().unwrap();
            assert_eq!(t.len(), 2);
            assert_eq!(t[0].0[0], 12..252);
            assert_eq!(t[1].0[0], 252..372);
            let corners = [[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]];
            for (row, indices) in t.iter().zip([&[0, 1, 2, 2, 1, 3][..], &[0, 1, 2]]) {
                assert_eq!(row.1.len(), indices.len());
                for (v, &i) in row.1.iter().zip(indices) {
                    assert_eq!(v.position[..2], corners[i]);
                }
            }
            Ok(())
        });
    }
}

#[test]
fn empty_invalid_and_mapped_ranges_do_not_advance_feedback() {
    let ranged = gl!(c"glDrawRangeElements", Ranged);
    let with_base = gl!(c"glDrawRangeElementsBaseVertex", WithBase);
    let upload = gl!(c"glBufferData", Upload);
    let map = gl!(
        c"glMapBufferRange",
        unsafe extern "C" fn(u32, isize, isize, u32) -> *mut c_void
    );
    let unmap = gl!(c"glUnmapBuffer", extern "C" fn(u32) -> u8);
    for es in [false, true] {
        let _scene = setup(es);
        observe();
        program(es, false, false);
        bind_range(0, allocate(1024), 12, 480);
        let query = start();
        begin(TRIANGLES);
        // SAFETY: a named VAO without an EBO must reject client memory.
        let client = [0u8, 1, 2];
        unsafe { ranged(TRIANGLES, 0, 2, 3, 0x1401, client.as_ptr().cast()) };
        expect(INVALID_OPERATION);
        elements();
        // SAFETY: offsets name an EBO and tests never pass a client address.
        unsafe {
            upload(ELEMENT, 3, [0u8, 1, 2].as_ptr().cast(), 0x88e4);
            ranged(TRIANGLES, 0, u32::MAX, 0, 0x1401, null());
            expect(0);
            ranged(TRIANGLES, 3, 2, 3, 0x1401, null());
            expect(INVALID_VALUE);
            with_base(TRIANGLES, 1, 0, 0, 0x1401, null(), 0);
            expect(INVALID_VALUE);
            ranged(TRIANGLES, 0, 2, -1, 0x1401, null());
            expect(INVALID_VALUE);
            ranged(TRIANGLES, 0, 2, 3, 0x1406, null());
            expect(0x500);
            with_base(0xffff, 0, 2, 3, 0x1401, null(), 0);
            expect(0x500);
            ranged(TRIANGLES, 0, 2, 3, 0x1401, std::ptr::without_provenance(1));
            expect(INVALID_OPERATION);
            with_base(TRIANGLES, 0, 2, 3, 0x1401, null(), -1);
            expect(INVALID_OPERATION);
            for target in [ELEMENT, ARRAY] {
                assert!(!map(target, 0, 3, 1).is_null());
                for count in [0, 2, 3] {
                    ranged(TRIANGLES, 0, 2, count, 0x1401, null());
                    expect(INVALID_OPERATION);
                }
                with_base(TRIANGLES, 0, 2, 3, 0x1401, null(), 1);
                expect(INVALID_OPERATION);
                assert_eq!(unmap(target), 1);
            }
            with_base(TRIANGLES, 0, 2, 3, 0x1401, null(), 1);
        }
        end();
        assert_eq!(results(query), [1, 1]);
        current(|c| {
            let trace = c.inputs.feedback.trace.as_ref().unwrap();
            assert_eq!(trace.len(), 1);
            assert_eq!(trace[0].0[0], 12..132);
            assert_eq!(trace[0].1[0].position[..2], [1., -1.]);
            Ok(())
        });
    }
}
