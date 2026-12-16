//! GLES byte indices without primitive restart. The decoder checks
//! the actual memory message width, not only its numerical result.
use super::*;

#[test]
fn zero_gles_bindings_and_reserved_command_words_are_handled_before_application_loads() {
    for width in [0, 1, 2, 4] {
        let (mut p, mut a) = setup(width, 0);
        p.first_instance = false;
        p.robust = false;
        p.max_vertices = 3;
        p.triangles = 1;
        let index = |_| panic!("inactive draw must not read indices");
        let program = Program::decode(&p.prepare(a).unwrap());
        let mut reserved = [3, 1, 0, 0, 0];
        reserved[if width == 0 { 3 } else { 4 }] = 1;
        for (cmd, expected) in [
            ([0, 1, 0, 0, 0], 1),
            ([3, 0, 0, 0, 0], 1),
            ([2, 1, 0, 0, 0], 1),
            ([6, 1, 0, 0, 0], 3),
            ([3, 5, 0, 0, 0], 3),
            (reserved, 3),
        ] {
            let trace = program.run(p, a, 0, cmd, index);
            assert_eq!(check(p, a, 0, cmd, index, &trace), expected);
        }
        a.vertices.bytes = 0;
        if let Some(i) = a.indices.as_mut() {
            i.bytes = 0;
        }
        let empty = p.prepare(a).unwrap();
        assert_eq!((empty.indices(), empty.vertices()), (None, None));
        let cmd = [0; 5];
        let trace = Program::decode(&empty).run(p, a, 0, cmd, index);
        assert_eq!(check(p, a, 0, cmd, index, &trace), 1);
    }
}

#[test]
fn byte_indices_zero_extend_all_values_and_read_exactly_the_three_final_bytes() {
    let (mut p, mut a) = setup(1, 0);
    p.first_instance = false;
    p.robust = false;
    let end = 1u64 << 32;
    a.indices = Some(Span {
        va: end - 5,
        bytes: 5,
    });
    a.vertices.bytes = 256 * 8;
    let prepared = p.prepare(a).unwrap();
    assert_eq!(prepared.indices(), a.indices);
    let program = Program::decode(&prepared);
    let cmd = [3, 1, 2, 0, 0];
    for index in 0..=255 {
        let read = |_: u32| 0xffff_ff00 | index;
        let tr = program.run(p, a, 0, cmd, read);
        assert_eq!(tr.indices, [end - 3, end - 2, end - 1]);
        assert_eq!(tr.vertices[0], a.vertices.va + 8 * u64::from(index));
        assert_eq!(check(p, a, 0, cmd, read, &tr), 0);
    }
    let unused = |_| panic!("disabled or invalid commands must not read indices");
    for command in [
        [0, 1, 2, 0, 0],
        [3, 0, 2, 0, 0],
        [3, 1, 3, 0, 0],
        [3, 1, u32::MAX, 0, 0],
        [3, 1, 2, 0, 1],
    ] {
        let tr = program.run(p, a, 0, command, unused);
        assert_ne!(check(p, a, 0, command, unused, &tr), 0);
        assert!(tr.indices.is_empty() && tr.vertices.is_empty());
    }
}

#[test]
fn a_negative_base_is_applied_after_the_unsigned_byte_fetch() {
    let (mut p, mut a) = setup(1, 0);
    p.first_instance = false;
    a.indices = Some(Span {
        va: 0x0500_0001,
        bytes: 3,
    });
    a.vertices.bytes = 16;
    let cmd = [3, 1, 0, (-254i32) as u32, 0];
    let read = |i: u32| [253, 254, 255][i as usize];
    for robust in [false, true] {
        p.robust = robust;
        let program = Program::decode(&p.prepare(a).unwrap());
        let tr = program.run(p, a, 0, cmd, read);
        assert_eq!(tr.vertices.len(), 4);
        assert_eq!(tr.redirected, 2);
        assert_eq!(check(p, a, 0, cmd, read, &tr), if robust { 0 } else { 3 });
    }
}

#[test]
fn byte_code_never_reuses_the_non_indexed_or_wider_cache_entries() {
    for mask in 0..8 {
        let (byte, a) = setup(1, mask);
        let prepared = byte.prepare(a).unwrap();
        let code = prepared.code();
        for width in [0, 2, 4] {
            let (other, b) = setup(width, mask);
            assert_ne!(code, other.prepare(b).unwrap().code());
            assert_eq!(code, byte.prepare(a).unwrap().code());
        }
        assert!(
            Plan {
                counted: true,
                ..byte
            }
            .prepare(Addresses {
                count: Some(0x0980_0010),
                ..a
            })
            .is_err()
        );
    }
}
