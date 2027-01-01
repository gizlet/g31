use super::*;

/// The state of a draw with two buffers, and a draw with it.
fn draw(topology: u32, count: u32, first: u32) -> (abi::DrawDesc, abi::Step) {
    // SAFETY: null pointers and numbers, for which zero is a value.
    let mut desc: abi::DrawDesc = unsafe { std::mem::zeroed() };
    (desc.topology, desc.vb_count, desc.attr_count) = (topology, 2, 2);
    // Room for 100 vertices behind an offset, and for 60 in the second one.
    for (i, vertices) in [100, 60].into_iter().enumerate() {
        desc.vbs[i] = abi::BoundVb {
            binding: i as u32,
            stride: 12,
            offset: 48,
            end: 48 + 12 * vertices,
            ..desc.vbs[i]
        };
    }
    let step = abi::Step {
        count,
        first,
        instances: 1,
        ..Default::default()
    };
    (desc, step)
}

fn part(by: i32, vertices: usize, first: u32, at: u64, indices: usize) -> Option<Part> {
    Some(Part {
        by,
        vertices,
        first,
        at,
        indices,
    })
}

#[test]
fn a_repeated_draw_knows_its_vertices() {
    let find = |(desc, step): (abi::DrawDesc, abi::Step)| {
        let none = |_, _| -> io::Result<_> { panic!("there are no indices") };
        part_of(&desc, &desc.vbs[..2], &step, 10, IndexType::None, 0, none).unwrap()
    };
    // Lists end with a whole primitive.
    assert_eq!(find(draw(3, 8, 25)), part(15, 6, 0, 0, 0));
    assert_eq!(find(draw(1, 5, 0)), part(-10, 4, 0, 0, 0));
    assert_eq!(find(draw(0, 5, 10)), part(0, 5, 0, 0, 0));
    // Strips and fans get their indices from the driver.
    assert_eq!(find(draw(4, 5, 12)), part(2, 5, 0, 0, 9));
    assert_eq!(find(draw(5, 6, 12)), part(2, 6, 0, 0, 12));
    assert_eq!(find(draw(2, 6, 12)), part(2, 6, 0, 0, 10));
    // The second buffer has 60 vertices.
    assert_eq!(find(draw(3, 6, 54)), part(44, 6, 0, 0, 0));
    assert_eq!(find(draw(3, 6, 55)), None);
    assert_eq!(find(draw(3, 6, u32::MAX)), None);
    assert_eq!(find(draw(3, 2, 0)), None);
    assert_eq!(find(draw(4, 0, 0)), None);
    for instances in [0, 2] {
        let (desc, step) = draw(3, 6, 0);
        assert_eq!(find((desc, abi::Step { instances, ..step })), None);
    }
}

#[test]
fn a_repeated_draw_with_indices_reads_only_the_vertices_they_name() {
    let indices: Vec<u16> = vec![20, 22, 21, 20, 23, 22, 0, 1, 2, 0, 50, 1, 5, 5, 5];
    let bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
    let find = |count, first, vertex_offset, end| {
        let (desc, step) = draw(3, count, first);
        let desc = abi::DrawDesc {
            ib_bo: std::ptr::dangling_mut::<u64>().cast(),
            ib_offset: 0,
            ib_end: end,
            index_width: 2,
            ..desc
        };
        let step = abi::Step {
            vertex_offset,
            ..step
        };
        let kind = IndexType::U16;
        let range = |at: u64, len: usize| {
            let at = at as usize;
            Ok(index_range(kind, &bytes[at..at + len]))
        };
        let size = bytes.len() as u64;
        part_of(&desc, &desc.vbs[..2], &step, 10, kind, size, range).unwrap()
    };
    let end = bytes.len() as u64;
    assert_eq!(find(6, 0, 0, end), part(10, 4, 20, 0, 6));
    assert_eq!(find(5, 0, -20, end), part(-10, 3, 20, 0, 3));
    assert_eq!(find(3, 6, 7, end), part(-3, 3, 0, 12, 3));
    // A mesh has at least the vertices of one triangle.
    assert_eq!(find(3, 12, 0, end), part(-7, 3, 3, 24, 3));
    // In front of the buffer, behind it, and behind the indices.
    assert_eq!(find(6, 0, -21, end), None);
    assert_eq!(find(6, 0, 37, end), None);
    assert!(find(6, 0, 36, end).is_some());
    assert_eq!(find(6, 0, 0, 11), None);
    assert_eq!(find(6, 12, 0, end), None);
    assert_eq!(find(6, 12, 0, u64::MAX), None);
    assert_eq!(find(2, 0, 0, end), None);
}

#[test]
fn the_ends_of_indices_of_every_width() {
    assert_eq!(index_range(IndexType::U8, &[7, 3, 255]), Some((3, 255)));
    let short: Vec<u8> = [700u16, 3, 65535]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    assert_eq!(index_range(IndexType::U16, &short), Some((3, 65535)));
    let wide: Vec<u8> = [70000u32, 9, 90000]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    assert_eq!(index_range(IndexType::U32, &wide), Some((9, 90000)));
    assert_eq!(index_range(IndexType::None, &[]), None);
}

#[test]
fn push_constants_that_are_missing_read_as_zero() {
    let copy = |src_word, dst_word, words| SpirvUniformCopy {
        set: PUSH_SET,
        binding: 0,
        src_word,
        dst_word,
        words,
    };
    let push: Vec<u8> = (1..=6).flat_map(|v| (v as f32).to_le_bytes()).collect();
    let mut words = [0.0; 10];
    push_into(
        &[copy(4, 0, 4), copy(1, 5, 2), copy(8, 8, 1)],
        &push,
        &mut words,
    )
    .unwrap();
    assert_eq!(words, [5.0, 6.0, 0.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 0.0]);
    assert!(push_into(&[copy(0, 8, 4)], &push, &mut words).is_err());
}
