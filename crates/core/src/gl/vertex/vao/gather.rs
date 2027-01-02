//! Count actual decodes separately from output callbacks. The latter
//! also populate other streams when T has no storage of its own.
use super::*;

fn attribute(divisor: u32) -> Attribute {
    let store = Names::default().bind(1, true).unwrap().unwrap();
    Attribute {
        enabled: true,
        divisor,
        buffer: Some(store),
        ..Default::default()
    }
}
fn order(width: usize, indices: Vec<usize>, instances: usize) -> VertexOrder {
    VertexOrder {
        width,
        indices,
        instances,
        boundary: vec![],
        rotate: vec![],
    }
}
fn lanes(index: usize) -> [u32; 4] {
    let n = index as u32;
    [n, 0x8000_0000 | n, !n, 1]
}

#[test]
fn instance_major_order_reuses_mesh_decodes_but_visits_each_triangle() {
    // A 16 x 12 grid with single triangles at the two poles. The
    // duplicate seam vertices have their own indices.
    let mut indices = Vec::new();
    for y in 0..12 {
        for x in 0..16 {
            let a = y * 17 + x;
            if y > 0 {
                indices.extend([a, a + 1, a + 17]);
            }
            if y < 11 {
                indices.extend([a + 1, a + 18, a + 17]);
            }
        }
    }
    let order = order(3, indices, 68);
    assert_eq!(order.indices.len(), 1056);
    let arrays = Arrays::default();
    for (divisor, expected) in [(0, 219), (1, 68), (3, 23), (u32::MAX, 1)] {
        let attr = attribute(divisor);
        let store = attr.buffer.as_ref().unwrap();
        let mut reads = 0;
        let mut rows = order.rows();
        let out = arrays
            .gather_rows(
                &attr,
                &order,
                || unreachable!(),
                |data, index| {
                    reads += 1;
                    assert!(data.is_some());
                    assert!(store.try_lock().is_err());
                    Ok(lanes(index))
                },
                |row| {
                    let (instance, src) = rows.next().unwrap();
                    for (i, &index) in src.iter().enumerate() {
                        let element = if divisor == 0 {
                            index
                        } else {
                            instance / divisor as usize
                        };
                        assert_eq!(row[i], lanes(element));
                    }
                },
            )
            .unwrap();
        assert_eq!(reads, expected);
        assert_eq!(out.len(), 23936);
        assert!(rows.next().is_none());
        assert!(store.try_lock().is_ok());
    }
}

#[test]
fn restart_padding_and_colliding_tags_keep_values_in_primitive_order() {
    let arrays = Arrays::default();
    let attr = attribute(0);
    for (mode, width) in [(0, 1), (1, 2), (TRIANGLES, 3)] {
        let order = order(1, vec![0, 256, 0, usize::MAX, 512, 256, 512], 3)
            .assemble(mode, true)
            .unwrap();
        assert_eq!(order.width, width);
        assert!(!order.indices.contains(&usize::MAX));
        for input in [&attr, &attribute(2)] {
            let captured = arrays
                .gather_rows(
                    input,
                    &order,
                    || unreachable!(),
                    |_, i| Ok(lanes(i)),
                    |row| row,
                )
                .unwrap();
            for (row, (instance, indices)) in captured.iter().zip(order.rows()) {
                for (i, &x) in indices.iter().enumerate() {
                    assert_eq!(
                        row[i],
                        lanes(if input.divisor == 0 { x } else { instance / 2 })
                    );
                }
                assert!(row[width..].iter().all(|v| v == &[0; 4]));
            }
        }
    }
}

#[test]
fn first_invalid_element_stops_before_its_output_and_empty_orders_never_read() {
    let arrays = Arrays::default();
    let elements = order(3, vec![0, 1, 0, 1, 256, 2], 5);
    for (divisor, bad, prior) in [(0, 256, 1), (2, 1, 4)] {
        let mut visited = Vec::new();
        let mut completed = 0;
        let result = arrays.gather_rows(
            &attribute(divisor),
            &elements,
            || unreachable!(),
            |_, index| {
                visited.push(index);
                if index == bad {
                    Err(INVALID_OPERATION)
                } else {
                    Ok(lanes(index))
                }
            },
            |_| completed += 1,
        );
        assert_eq!(result, Err(INVALID_OPERATION));
        assert_eq!(visited.last(), Some(&bad));
        assert_eq!(completed, prior);
    }
    for empty in [order(3, vec![], 128), order(2, vec![0, 1], 0)] {
        for divisor in [0, 1, 7] {
            let out = arrays
                .gather_rows(
                    &attribute(divisor),
                    &empty,
                    || unreachable!(),
                    |_, _| -> Result<[u32; 4]> { unreachable!() },
                    |_| unreachable!(),
                )
                .unwrap();
            assert!(out.is_empty());
        }
    }
}

#[test]
fn signed_and_unsigned_views_of_one_buffer_do_not_share_decodes() {
    let mut arrays = Arrays::default();
    let mut a = attribute(0);
    a.ty = 0x1400;
    a.size = 1;
    a.integer = true;
    a.stride = 2;
    let store = a.buffer.clone().unwrap();
    {
        let mut bytes = lock(&store);
        bytes.resize(6).unwrap();
        bytes.data.copy_from_slice(&[128, 255, 255, 129, 127, 0]);
    }
    arrays.zero.attrs[0] = a.clone();
    arrays.zero.attrs[1] = Attribute {
        ty: 0x1401,
        offset: 1,
        divisor: 2,
        ..a
    };
    let sequence = order(3, vec![0, 1, 2], 5);
    // SAFETY: both enabled sources use the same tracked buffer.
    let capture = |i, sign| unsafe { arrays.gather_integer::<1>(i, &sequence, sign) }.unwrap();
    let signed = capture(0, true);
    assert_eq!(signed, [[[(-128i32) as u32], [u32::MAX], [127]]; 5]);
    let unsigned = capture(1, false);
    assert_eq!(unsigned, [255, 255, 129, 129, 0].map(|value| [[value]; 3]));
    lock(&store).data[..2].copy_from_slice(&[17, 23]);
    assert_eq!(capture(0, true)[0][0], [17]);
    assert_eq!(capture(1, false)[0][0], [23]);
    assert_eq!(signed[0][0], [(-128i32) as u32]);
    assert_eq!(unsigned[0][0], [255]);
}

#[test]
fn integers_for_a_shader_keep_their_bits() {
    let mut arrays = Arrays::default();
    let mut a = attribute(0);
    (a.ty, a.size, a.stride, a.integer) = (0x1405, 2, 8, true);
    let words = [0x7f80_00ffu32, 0xffc0_0000, 0xffff_ffff, 1];
    {
        let mut bytes = lock(a.buffer.as_ref().unwrap());
        bytes.resize(16).unwrap();
        let words = words.map(u32::to_le_bytes);
        bytes.data.copy_from_slice(words.as_flattened());
    }
    let float = Attribute {
        ty: FLOAT,
        integer: false,
        ..a.clone()
    };
    arrays.zero.attrs[0] = a;
    arrays.zero.attrs[1] = float;
    arrays.values[2] = Value::Unsigned([0x7f80_0001, 2, 3, 4]);
    arrays.values[3] = Value::Signed([-1, -2, -3, -4]);
    let sequence = order(1, vec![1, 0], 1);
    let gather = |location, integers| {
        // SAFETY: all enabled arrays are in a buffer.
        unsafe { arrays.gather_lanes(location, integers, &sequence, |[v, ..]| v.map(f32::to_bits)) }
    };
    let [a, b, c, d] = words;
    assert_eq!(gather(0, true).unwrap(), [[c, d, 0, 1], [a, b, 0, 1]]);
    assert_eq!(gather(2, true).unwrap(), [[0x7f80_0001, 2, 3, 4]; 2]);
    let signed = [-1i32, -2, -3, -4].map(|v| v as u32);
    assert_eq!(gather(3, true).unwrap(), [signed; 2]);
    assert_eq!(gather(4, true).unwrap(), [[0, 0, 0, 1]; 2]);
    assert_eq!(gather(4, false).unwrap(), [[0, 0, 0, 1f32.to_bits()]; 2]);
    // The shader and the array have different types.
    assert_eq!(gather(0, false), Err(INVALID_OPERATION));
    assert_eq!(gather(1, true), Err(INVALID_OPERATION));

    // Meshes have the same words, whatever shader comes.
    let lanes = |location: usize| arrays.values[location].lanes().map(|v| v.map(f32::to_bits));
    assert_eq!(lanes(2), Some([0x7f80_0001, 2, 3, 4]));
    assert_eq!(lanes(3), Some(signed));
    assert_eq!(lanes(4), Some([0, 0, 0, 1f32.to_bits()]));
    arrays.values[5] = Value::Float([f32::NAN; 4]);
    assert_eq!(arrays.values[5].lanes(), None);
}

#[test]
fn client_arrays_are_not_retained_or_reinterpreted_as_vbos() {
    let mut arrays = Arrays::default();
    let sequence = order(2, vec![4, 0, 4, 1], 3);
    for divisor in [0, 2] {
        let attr = Attribute {
            client: true,
            enabled: true,
            divisor,
            ..Default::default()
        };
        let mut indices = Vec::new();
        arrays
            .gather_rows(
                &attr,
                &sequence,
                || unreachable!(),
                |data, i| {
                    assert!(data.is_none());
                    indices.push(i);
                    Ok(lanes(i))
                },
                |_| (),
            )
            .unwrap();
        let expected = sequence
            .rows()
            .flat_map(|(instance, source)| {
                source
                    .iter()
                    .map(move |&i| if divisor == 0 { i } else { instance / 2 })
            })
            .collect::<Vec<_>>();
        assert_eq!(indices, expected);
    }
    arrays.bound = 1;
    let attr = Attribute {
        client: true,
        enabled: true,
        ..Default::default()
    };
    assert_eq!(
        arrays.gather_rows(
            &attr,
            &sequence,
            || unreachable!(),
            |_, i| Ok(lanes(i)),
            |_| ()
        ),
        Err(INVALID_OPERATION)
    );
}

#[test]
fn mapping_an_alias_blocks_every_decode_until_unmap() {
    let (_owner, error) = super::super::capture::open([0, 1, 3]);
    let mut name = 0;
    // SAFETY: the bound CPU context owns each entry, and the upload spans four f32s.
    let (map, unmap) = unsafe {
        let api = &*crate::gl::dispatch::table();
        generate(1, &mut name);
        bind_buffer(ARRAY, name);
        data(ARRAY, 16, [1f32, 2., 3., 4.].as_ptr().cast(), 0x88e4);
        let map = (api.get_proc)(c"glMapBufferRange".as_ptr());
        let unmap = (api.get_proc)(c"glUnmapBuffer".as_ptr());
        assert!(!map.is_null() && !unmap.is_null());
        let map = std::mem::transmute::<
            *const c_void,
            extern "C" fn(u32, isize, isize, u32) -> Handle,
        >(map);
        let unmap = std::mem::transmute::<*const c_void, extern "C" fn(u32) -> u8>(unmap);
        (map, unmap)
    };
    assert_eq!(error(), 0);
    let store = current(|c| Ok(c.inputs.array.clone())).unwrap();
    let mut arrays = Arrays::default();
    for (slot, divisor) in [(0, 0), (1, 1)] {
        arrays.zero.attrs[slot] = Attribute {
            enabled: true,
            size: 1,
            divisor,
            buffer: Some(store.clone()),
            ..Default::default()
        };
    }
    let sequence = order(2, vec![0, 1], 3);
    // SAFETY: both attributes borrow checked offsets into the same VBO.
    let gather = |i| unsafe { arrays.gather::<2>(i, &sequence) };
    let before = gather(0).unwrap();
    assert_eq!(before[0][0], [1., 0.]);
    let addr = map(ARRAY, 0, 16, 2);
    assert!(!addr.is_null());
    for slot in 0..2 {
        assert_eq!(gather(slot), Err(INVALID_OPERATION));
    }
    // SAFETY: the live mapping covers exactly these sixteen bytes.
    unsafe {
        std::ptr::copy_nonoverlapping([5f32, 6., 7., 8.].as_ptr().cast::<u8>(), addr.cast(), 16);
    }
    assert_eq!(unmap(ARRAY), 1);
    assert_eq!(gather(0).unwrap()[2][0], [5., 0.]);
    assert_eq!(gather(1).unwrap()[2][0], [7., 0.]);
    assert_eq!(before[0][0], [1., 0.]);
    assert_eq!(error(), 0);
}

#[test]
fn adjacent_faces_reuse_only_matching_indices_and_keep_two_output_rows() {
    let mut arrays = Arrays::default();
    let attr = attribute(0);
    let store = attr.buffer.clone().unwrap();
    let mut decode = Vec::new();
    let mut rows = Vec::new();
    let order = order(3, vec![0, 1, 2, 0, 2, 3, 8, 1, 9, 0, 2, 3], 1);
    let converted = arrays
        .gather_rows(
            &attr,
            &order,
            || unreachable!(),
            |_, index| {
                decode.push(index);
                assert!(store.try_lock().is_err());
                Ok(lanes(index))
            },
            |row| rows.push(row),
        )
        .unwrap();
    assert_eq!(converted.len(), 4);
    assert_eq!(decode, [0, 1, 2, 3, 8, 9, 0]);
    for (row, source) in rows.iter().zip(order.indices.as_chunks::<3>().0) {
        assert_eq!(*row, source.map(lanes));
    }
    let mut count = 0;
    let result = arrays.gather_rows(
        &attr,
        &order,
        || unreachable!(),
        |_, i| {
            if i == 8 {
                Err(INVALID_OPERATION)
            } else {
                Ok(lanes(i))
            }
        },
        |_| count += 1,
    );
    assert_eq!(result, Err(INVALID_OPERATION));
    assert_eq!(count, 2);

    let mut attr = attr;
    attr.ty = 0x1401;
    attr.size = 2;
    arrays.zero.attrs[0] = attr;
    lock(&store).resize(20).unwrap();
    // SAFETY: the referenced VBO holds all ten pairs.
    let read = || unsafe { arrays.gather::<2>(0, &order) }.unwrap();
    let before = read();
    lock(&store).data[..2].copy_from_slice(&[9, 12]);
    let after = read();
    assert_eq!(before[0][0], [0., 0.]);
    assert_eq!(after[0][0], [9., 12.]);
    assert_eq!(after[3][0], after[0][0]);
}

#[test]
fn a_gathered_mesh_keeps_its_instances_apart() {
    let mut arrays = Arrays::default();
    let paint = attribute(2);
    let colors: Vec<u8> = (0..12).flat_map(|v| (v as f32).to_le_bytes()).collect();
    lock(paint.buffer.as_ref().unwrap()).data = colors;
    arrays.zero.attrs[5] = paint;
    // A constant, the number of the vertex, and one value for two instances.
    let loc = crate::gl::locations([3, VERTEX_NUMBER as u8, 5]);
    for (corners, primitive) in [
        (1, g31_linux::Primitive::Points),
        (2, g31_linux::Primitive::Lines),
        (3, g31_linux::Primitive::Triangles),
    ] {
        let mut order = order(corners, vec![7, 9, 8, 9, 7, 300], 5);
        // SAFETY: nothing reads client memory.
        let mesh = unsafe { arrays.general_mesh_from_gather(3, loc, &mut order) };
        let mesh = mesh.unwrap().unwrap();
        assert_eq!(order.instances, 5);
        assert_eq!(mesh.primitive(), primitive);
        assert_eq!((mesh.instances(), mesh.vertices()), (5, 6));
        assert_eq!(mesh.primitives(), 5 * 6 / corners);
        for instance in 0..5 {
            for (vertex, number) in [7., 9., 8., 9., 7., 300.].into_iter().enumerate() {
                let read = |slot| mesh.read_vec4(vertex, instance, slot);
                assert_eq!(read(0), [0., 0., 0., 1.]);
                assert_eq!(read(1), [number, 0., 0., 1.]);
                let first = (instance / 2 * 4) as f32;
                assert_eq!(read(2), [first, first + 1., first + 2., first + 3.]);
            }
        }
    }
    // The paths that keep the application's vertices cannot number them.
    let order = order(3, vec![7, 9, 8, 9, 7, 300], 1);
    let kept = arrays.general_mesh(3, loc, &order, None, 0, 6, TRIANGLES, None, 0);
    assert!(kept.unwrap().is_none());
}

#[test]
fn a_gathered_mesh_has_the_bits_of_integers() {
    // Arrays with and without a sign, and constants of both kinds.
    let mut arrays = Arrays::default();
    for (location, ty, size) in [(2, 0x1404, 2), (3, 0x1400, 4), (4, 0x1405, 1)] {
        let mut attr = attribute(0);
        (attr.ty, attr.size, attr.integer) = (ty, size, true);
        let numbers = (0..16).map(|v| v * 1000 - 8000);
        lock(attr.buffer.as_ref().unwrap()).data = match ty {
            0x1400 => (0..16u8).map(|v| v.wrapping_sub(8)).collect(),
            _ => numbers.flat_map(i32::to_le_bytes).collect(),
        };
        arrays.zero.attrs[location] = attr;
    }
    arrays.values[6] = Value::Signed([-5, 6, i32::MIN, 7]);
    arrays.values[7] = Value::Unsigned([5, u32::MAX, 0x7fa0_0001, 1]);
    let loc = crate::gl::locations([2, 3, 4, 6, 7]);
    let mut order = order(3, vec![0, 1, 2], 1);
    // SAFETY: nothing reads client memory.
    let mesh = unsafe { arrays.general_mesh_from_gather(5, loc, &mut order) };
    let mesh = mesh.unwrap().unwrap();
    for vertex in 0..3i32 {
        let read = |slot| mesh.read_vec4(vertex as usize, 0, slot).map(f32::to_bits);
        let number = |i: i32| (i * 1000 - 8000) as u32;
        let byte = |i: i32| (4 * vertex + i - 8) as u32;
        assert_eq!(read(0), [number(2 * vertex), number(2 * vertex + 1), 0, 1]);
        assert_eq!(read(1), [byte(0), byte(1), byte(2), byte(3)]);
        assert_eq!(read(2), [number(vertex), 0, 0, 1]);
        assert_eq!(read(3), [-5i32 as u32, 6, 0x8000_0000, 7]);
        assert_eq!(read(4), [5, u32::MAX, 0x7fa0_0001, 1]);
    }
}

#[test]
fn a_mesh_is_found_again_beside_indices_that_it_does_not_read() {
    let mut arrays = Arrays::default();
    let position = attribute(0);
    lock(position.buffer.as_ref().unwrap()).data = vec![0; 6 * 16];
    arrays.zero.attrs[0] = position;
    arrays.zero.element = attribute(0).buffer;
    let loc = crate::gl::locations([0]);
    let order = order(3, vec![0, 1, 2], 1);
    let mesh = arrays.general_mesh(1, loc, &order, None, 0, 3, TRIANGLES, None, 0);
    let mesh = mesh.unwrap().unwrap();
    let look = |arrays: &Arrays, first| {
        // SAFETY: the vertices are in a buffer.
        let hit = unsafe {
            arrays.cached_general_mesh(
                1, loc, None, first, 3, 1, TRIANGLES, None, 0, None, true, false, None,
            )
        };
        hit.unwrap().map(|(mesh, ..)| mesh)
    };
    assert!(look(&arrays, 0).is_some_and(|found| Arc::ptr_eq(&found, &mesh)));
    assert!(look(&arrays, 3).is_none_or(|other| !Arc::ptr_eq(&other, &mesh)));
    arrays.zero.element = None;
    assert!(look(&arrays, 0).is_some_and(|found| Arc::ptr_eq(&found, &mesh)));
}

#[test]
fn the_same_draw_finds_its_mesh_until_something_changes() {
    let mut arrays = Arrays::default();
    let position = attribute(0);
    let store = position.buffer.clone().unwrap();
    lock(&store).data = vec![0; 6 * 16];
    arrays.zero.attrs[0] = position;
    let loc = crate::gl::locations([0]);
    let look = |arrays: &Arrays, first| {
        // SAFETY: the vertices are in a buffer.
        let hit = unsafe {
            arrays.cached_general_mesh(
                1, loc, None, first, 3, 1, TRIANGLES, None, 0, None, true, false, None,
            )
        };
        let known = arrays.zero.again.borrow().is_known();
        (hit.unwrap().map(|(mesh, ..)| Arc::as_ptr(&mesh)), known)
    };
    let keep = |arrays: &Arrays| {
        let order = order(3, vec![0, 1, 2], 1);
        let mesh = arrays.general_mesh(1, loc, &order, None, 0, 3, TRIANGLES, None, 0);
        Some(Arc::as_ptr(&mesh.unwrap().unwrap()))
    };
    let mesh = keep(&arrays);
    assert_eq!(look(&arrays, 0), (mesh, false));
    assert_eq!(look(&arrays, 0), (mesh, true));
    assert_eq!(look(&arrays, 0), (mesh, true));
    // Another part of the buffer, and the first one again.
    assert!(!look(&arrays, 3).1);
    assert_eq!(look(&arrays, 0), (mesh, false));
    assert_eq!(look(&arrays, 0), (mesh, true));
    // The array object may have changed.
    arrays.active_mut().unwrap();
    assert_eq!(look(&arrays, 0), (mesh, false));
    assert_eq!(look(&arrays, 0), (mesh, true));
    // The buffer has other data.
    lock(&store).bump();
    assert_ne!(look(&arrays, 0).0, mesh);
    let mesh = keep(&arrays);
    look(&arrays, 0);
    assert_eq!(look(&arrays, 0), (mesh, true));
    // A value of the application is not in the array object.
    arrays.active_mut().unwrap().attrs[0].enabled = false;
    keep(&arrays);
    look(&arrays, 0);
    assert!(!look(&arrays, 0).1);
}
