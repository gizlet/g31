use super::*;

fn upload<T>(target: u32, src: &[T]) {
    // SAFETY: src provides the exact contiguous byte span for this call.
    unsafe {
        data(
            target,
            size_of_val(src) as isize,
            src.as_ptr().cast(),
            0x88e4,
        )
    }
}
fn buffer() -> u32 {
    let mut id = 0;
    // SAFETY: one writable name.
    unsafe { generate(1, &mut id) }
    bind_buffer(ARRAY, id);
    id
}
fn point(size: i32, ty: u32, stride: i32, offset: usize) {
    let ip = addr!(
        c"glVertexAttribIPointer",
        extern "C" fn(u32, i32, u32, i32, *const c_void)
    );
    ip(1, size, ty, stride, offset as *const c_void);
    enable(1, true);
}

#[test]
fn mixed_stride_elements_restart_and_base_vertex_keep_the_original_words() {
    for profile in PROFILES {
        context(profile, || {
            let id = buffer();
            let values = [-1, 16_777_217, -16_777_217, i32::MIN];
            let records = std::array::from_fn::<_, 4, _>(|i| {
                [(i as f32).to_bits(), 1f32.to_bits(), values[i] as u32]
            });
            let mut bytes = vec![0x55; 48 + 16];
            for (record, dst) in records.iter().zip(bytes.as_chunks_mut::<12>().0) {
                for (word, slot) in record.iter().zip(dst.as_chunks_mut::<4>().0) {
                    *slot = word.to_le_bytes()
                }
            }
            for (index, dst) in [999u16, 1, 2, 3, 65535, 3, 2, 4]
                .into_iter()
                .zip(bytes[48..].as_chunks_mut::<2>().0)
            {
                *dst = index.to_le_bytes();
            }
            upload(ARRAY, &bytes);
            bind_buffer(ELEMENT, id);
            // SAFETY: both attributes point into the bound store.
            unsafe {
                attribute(0, 2, FLOAT, 0, 12, null());
            }
            enable(0, true);
            point(1, 0x1404, 12, 8);
            let cap = addr!(c"glEnable", extern "C" fn(u32));
            if profile == ES {
                cap(0x8d69);
            } else {
                addr!(c"glPrimitiveRestartIndex", extern "C" fn(u32))(65535);
                cap(0x8f9d);
            }
            check(0);
            let draw = order(0, 7, Some((50, 2)), 2, -1).unwrap();
            assert_eq!(draw.indices, [0, 1, 2, 2, 1, 3]);
            let ints = gather::<4>(true, &draw).unwrap();
            let xy = inspect(|c| {
                // SAFETY: only buffer offsets are used.
                unsafe {
                    assert_eq!(c.inputs.vaos.gather::<2>(1, &draw), Err(INVALID_OPERATION));
                    c.inputs.vaos.gather::<2>(0, &draw).unwrap()
                }
            });
            assert_eq!(ints.len(), 4);
            for (i, (index, word)) in draw
                .indices
                .iter()
                .cycle()
                .take(12)
                .zip(ints.iter().flatten())
                .enumerate()
            {
                assert_eq!(word, &[values[*index] as u32, 0, 0, 1]);
                assert_eq!(xy[i / 3][i % 3], [*index as f32, 1.]);
            }
            assert_eq!(gather::<1>(false, &draw), Err(INVALID_OPERATION));
            let direct = order(1, 3, None, 1, 0).unwrap();
            let before = gather::<1>(true, &direct).unwrap();
            assert_eq!(before[0].map(|w| w[0] as i32), values[1..]);
            upload(ARRAY, &[0u8; 47]);
            assert_eq!(gather::<1>(true, &direct), Err(INVALID_OPERATION));
            assert_eq!(before[0][2], [0x80000000]);
        });
    }
}

#[test]
fn tight_and_unaligned_components_extend_without_float_conversions() {
    context(CORE, || {
        buffer();
        let order = order(0, 3, None, 1, 0).unwrap();
        for (ty, bits, signed) in [
            (0x1400, 8, true),
            (0x1401, 8, false),
            (0x1402, 16, true),
            (0x1403, 16, false),
            (0x1404, 32, true),
            (0x1405, 32, false),
        ] {
            let width = bits / 8;
            for lanes in 1..=4 {
                let mut data = vec![0x55];
                let input = [0xffff_ffffu32, 0x8000_8080, 0x7f80_0001, 0x0100_0001];
                let mut expected = [0, 0, 0, 1];
                for _ in 0..3 {
                    for (i, &v) in input[..lanes].iter().enumerate() {
                        data.extend_from_slice(&v.to_le_bytes()[..width]);
                        expected[i] = if signed {
                            ((v << (32 - bits)) as i32 >> (32 - bits)) as u32
                        } else {
                            v & (u32::MAX >> (32 - bits))
                        };
                    }
                }
                upload(ARRAY, &data);
                point(lanes as i32, ty, 0, 1);
                assert_eq!(gather::<4>(signed, &order).unwrap(), [[expected; 3]]);
                assert_eq!(gather::<2>(!signed, &order), Err(INVALID_OPERATION));
                upload(ARRAY, &data[..data.len() - 1]);
                assert_eq!(gather::<1>(signed, &order), Err(INVALID_OPERATION));
            }
        }
    })
}

#[test]
fn divisor_and_faults_are_applied_before_any_result_is_published() {
    context(CORE, || {
        let store = buffer();
        let values = [0x7f80_0001u32, 0xffff_ffff, 0x8000_0001];
        upload(ARRAY, &values);
        point(1, 0x1405, 4, 0);
        divisor(1, 2);
        let draw = order(87, 3, None, 5, 0).unwrap();
        let words = gather::<1>(false, &draw).unwrap();
        for (i, tri) in words.iter().enumerate() {
            assert_eq!(tri, &[[values[i / 2]]; 3]);
        }
        let map = addr!(
            c"glMapBufferRange",
            extern "C" fn(u32, isize, isize, u32) -> *mut c_void
        );
        assert!(!map(ARRAY, 0, 4, 1).is_null());
        assert_eq!(gather::<1>(false, &draw), Err(INVALID_OPERATION));
        assert!(order(0, 3, None, 1, 0).is_err());
        assert_eq!(addr!(c"glUnmapBuffer", extern "C" fn(u32) -> u8)(ARRAY), 1);
        integer_pointer(1, 1, FLOAT, 0, null());
        check(INVALID_ENUM);
        integer_pointer(1, 5, 0x1404, 0, null());
        check(INVALID_VALUE);
        integer_pointer(1, 1, 0x1404, -1, null());
        check(INVALID_VALUE);
        assert_eq!(gather::<1>(false, &draw).unwrap(), words);
        point(1, 0x1405, 4, usize::MAX);
        assert_eq!(gather::<1>(false, &draw), Err(INVALID_OPERATION));
        point(1, 0x1405, 4, 0);
        // SAFETY: one live name. A stale store offset is not a client pointer.
        unsafe { delete(1, &store) }
        assert_eq!(gather::<1>(false, &draw), Err(INVALID_OPERATION));
    })
}

#[test]
fn client_data_is_detached_and_a_line_never_reads_padding() {
    for profile in [COMPAT, ES] {
        context(profile, || {
            bind(0);
            let mut v = [0x8000_0000u32, 0x7f80_0001, 0xffff_ffff];
            point(1, 0x1405, 0, v.as_ptr() as usize);
            let lines = inspect(|c| {
                // SAFETY: no index array. Only v[1] and v[2] are selected.
                unsafe { VertexOrder::primitives(c, 1, 1, 2, None, 1, 0).unwrap() }
            });
            let words = gather::<1>(false, &lines).unwrap();
            v.fill(0);
            assert_eq!(words, [[[0x7f80_0001], [u32::MAX], [0]]]);
            assert_eq!(gather::<1>(false, &lines).unwrap(), [[[0], [0], [0]]]);
            // Clear the client reference before the source leaves scope.
            enable(1, false);
            integer_pointer(1, 1, 0x1405, 0, null());
        });
    }
}
