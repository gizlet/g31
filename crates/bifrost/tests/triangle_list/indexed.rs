//! Directly decode the two job headers, the v7 launch, and both
//! attribute-addressing modes. Shader instructions are only fixtures.
use super::*;
use triangle::native::{Layout as Indexed, Staged, TABLE};

fn rows(count: usize, instance: bool) -> Vec<[[f32; 4]; 2]> {
    (0..count)
        .map(|i| {
            let x = i as f32;
            if instance {
                [[x, -x, 1., 0.5], [x, 2., 3., 0.25]]
            } else {
                [[x, 0., -x, 1.], [0., 1., x, 1.]]
            }
        })
        .collect()
}
fn arena(layout: Indexed, idx: &[u16]) -> Vec<u8> {
    let mut bytes = vec![0xa5; layout.bytes()];
    layout
        .write(
            &mut bytes,
            &rows(layout.vertices(), false),
            &rows(layout.instances(), true),
            idx,
        )
        .unwrap();
    bytes
}
fn decode_padded(byte: u8) -> usize {
    ((2 * usize::from(byte >> 5)) + 1) << (byte & 31)
}

#[test]
fn staged_inputs_preserve_all_outputs_and_check_both_bounds() {
    let layout = Indexed::new(5, 9, 7).unwrap();
    let ids = [0, 1, 2, 3, 1, 4, 2, 0, 4];
    let full = arena(layout, &ids);
    let mut prefix = vec![0xa5; layout.input_bytes()];
    let v = rows(5, false);
    let instances = rows(7, true);
    assert!(layout.write(&mut prefix, &v, &instances, &ids).is_err());
    let limit = prefix.len() - 1;
    assert!(
        layout
            .write_inputs(&mut prefix[..limit], &v, &instances, &ids)
            .is_err()
    );
    assert!(prefix.iter().all(|&v| v == 0xa5));
    layout
        .write_inputs(&mut prefix, &v, &instances, &ids)
        .unwrap();
    assert_eq!(prefix, full[..layout.index_offset() + 2 * ids.len()]);
    let staged = Staged {
        inputs: &prefix,
        arena_bytes: full.len(),
    };
    let (base, state) = mesh(GPU);
    let mut expected = base;
    let mut encoded = base;
    layout.bind(&mut expected, GPU, DATA, &full).unwrap();
    assert!(layout.bind(&mut encoded, GPU, DATA, &prefix).is_err());
    layout.bind_staged(&mut encoded, GPU, DATA, staged).unwrap();
    assert_eq!(encoded, expected);
    layout
        .validate_staged(&state, &encoded, SIZE, GPU, DATA, staged)
        .unwrap();
    for bad in [
        Staged {
            inputs: &prefix[..limit],
            ..staged
        },
        Staged {
            arena_bytes: full.len() - 1,
            ..staged
        },
        Staged {
            arena_bytes: usize::MAX,
            ..staged
        },
    ] {
        let mut unmodified = base;
        assert!(layout.bind_staged(&mut unmodified, GPU, DATA, bad).is_err());
        assert_eq!(unmodified, base);
        assert!(
            layout
                .validate_staged(&state, &encoded, SIZE, GPU, DATA, bad)
                .is_err()
        );
    }
    // The headers would overlap only the GPU output, outside the prefix.
    let overlap = GPU - layout.position_offset() as u64;
    assert!(
        layout
            .bind_staged(&mut encoded, GPU, overlap, staged)
            .is_err()
    );
}

fn instance(b: &Record, id: usize) -> usize {
    let d = TABLE + 32;
    let encoded = b[d + 7];
    let shift = encoded & 31;
    match b[d] & 63 {
        1 => {
            assert_eq!(read(b, d + 8), 0);
            0
        }
        2 => id >> shift,
        4 => {
            assert_eq!(read(b, d + 16), 32);
            assert_eq!(read(b, d + 24), 0);
            assert_eq!(read(b, d + 28), 1);
            let m = u64::from(read(b, d + 20)) | (1 << 31);
            (((id as u64 + u64::from(encoded >> 5)) * m) >> (32 + shift)) as usize
        }
        kind => panic!("invalid addressing mode {kind}"),
    }
}

fn grid(columns: u16, rows: u16) -> Vec<u16> {
    let mut out = vec![];
    for j in 0..rows {
        for i in 0..columns {
            let a = j * (columns + 1) + i;
            let b = a + 1;
            let c = a + columns + 1;
            if j > 0 {
                out.extend([a, b, c]);
            }
            if j + 1 < rows {
                out.extend([b, c + 1, c]);
            }
        }
    }
    out
}

#[test]
fn real_grid_topology_and_divisors_fetch_the_expected_vertices_and_instances() {
    // Both bounds include a pair of unused poles. Also test exact
    // zero-based, cropped ranges and their unmodified triangle order.
    for (cols, rings, count, indices, padded, field, correction, numerator) in [
        (16, 12, 68, 1056, 224, 0x65, 1, 0x1249_2492),
        (14, 10, 64, 756, 192, 0x26, 0, 0x2aaa_aaab),
    ] {
        for trim in [0, 1] {
            let n = usize::from((cols + 1) * (rings + 1) - 2 * trim);
            let idx: Vec<_> = grid(cols, rings).into_iter().map(|i| i - trim).collect();
            let layout = Indexed::new(n, indices, count).unwrap();
            assert_eq!(layout.padded_vertices(), padded);
            let data = arena(layout, &idx);
            let (mut b, state) = mesh(GPU);
            layout.bind(&mut b, GPU, DATA, &data).unwrap();
            layout.validate(&state, &b, SIZE, GPU, DATA, &data).unwrap();
            for base in [0, 192] {
                assert_eq!(read(&b, base + 32) as usize, (n - 1) | ((count - 1) << 8));
                assert_eq!(read(&b, base + 36), 0x2200_0000);
            }
            assert_eq!(read(&b, 40) >> 26, 5);
            assert_eq!(read(&b, 232) >> 26, 6);
            assert_eq!((b[66], b[322]), (field, field));
            assert_eq!(read(&b, 232) & 0x7fff, 8 | (2 << 8));
            assert_eq!(pointer(&b, 236), 0);
            assert_eq!(read(&b, 244) as usize + 1, idx.len());
            let at = |ptr| usize::try_from(ptr - DATA).unwrap();
            let index = at(pointer(&b, 248));
            assert_eq!(index, layout.index_offset());
            assert_eq!(pointer(&b, 128), GPU + 2176);
            assert_eq!(pointer(&b, 136), GPU + 2384);
            assert_eq!(b[TABLE] & 63, 3);
            assert_eq!(b[TABLE + 7], field);
            assert_eq!(b[TABLE + 32] & 63, 4);
            assert_eq!(b[TABLE + 39], 7 | (correction << 5));
            assert_eq!(read(&b, TABLE + 52), numerator);
            assert_eq!(b[TABLE + 16..TABLE + 32], [0; 16]);
            assert_eq!(b[TABLE + 64..TABLE + 80], [0; 16]);
            for (offset, rows) in [(TABLE, n), (TABLE + 32, count)] {
                assert_eq!(read(&b, offset + 8), 32);
                assert_eq!(read(&b, offset + 12) as usize, rows * 32);
            }
            let pos = at(pointer(&b, 336));
            let span = 16 * padded * count;
            assert_eq!(pos, layout.position_offset());
            assert_eq!(layout.varying_offset(), pos + span);
            assert_eq!(data.len(), pos + 2 * span);
            assert!(data[pos..].iter().all(|&x| x == 0xa5));
            for (d, off) in [(1856, pos), (1872, pos + span)] {
                assert_eq!(at(pointer(&b, d) & !1), off);
                assert_eq!(read(&b, d + 8), 16);
                assert_eq!(read(&b, d + 12) as usize, span);
            }
            let modulus = decode_padded(b[TABLE + 7]);
            for j in 0..count {
                for (k, &want) in idx.iter().enumerate() {
                    let off = index + k * 2;
                    let i = u16::from_le_bytes(data[off..off + 2].try_into().unwrap());
                    assert_eq!(i, want);
                    let id = j * padded + usize::from(i);
                    for (slot, expect) in [(0, usize::from(i)), (2, j)] {
                        let d = TABLE + 16 * (read(&b, 2384 + slot * 8) & 511) as usize;
                        let row = if slot == 0 {
                            id % modulus
                        } else {
                            instance(&b, id)
                        };
                        let fetch = at(pointer(&b, d) & 0x00ff_ffff_ffff_ffc0) + row * 32;
                        assert_eq!(read(&data, fetch), (expect as f32).to_bits());
                        assert_eq!(read(&b, 2388 + slot * 8), 0);
                        assert_eq!(read(&b, 2396 + slot * 8), 16);
                    }
                }
            }
        }
    }
}

#[test]
fn invocation_padding_is_independent_of_real_count_and_index_width() {
    for (n, padded) in [
        (3, 3),
        (7, 7),
        (9, 9),
        (10, 10),
        (11, 12),
        (16, 16),
        (19, 20),
        (20, 24),
        (24, 28),
        (28, 32),
        (32, 36),
        (36, 40),
        (64, 72),
        (255, 256),
        (256, 288),
        (257, 288),
        (65535, 65536),
    ] {
        for count in [1, 2, 3, 17, 68, 32768] {
            let Ok(layout) = Indexed::new(n, 3, count) else {
                assert!(padded * count > 196608);
                continue;
            };
            let data = arena(layout, &[n as u16 - 1, 1, 0]);
            let (mut b, state) = mesh(GPU);
            layout.bind(&mut b, GPU, DATA, &data).unwrap();
            layout.validate(&state, &b, SIZE, GPU, DATA, &data).unwrap();
            let shift = (read(&b, 36) >> 22) & 63;
            assert_eq!(
                shift,
                if count == 1 {
                    32
                } else {
                    usize::BITS - (n - 1).leading_zeros()
                }
            );
            assert_eq!(
                read(&b, 32) as u64,
                (n - 1) as u64 | (((count - 1) as u64) << shift)
            );
            let real = if count == 1 { n } else { padded };
            assert_eq!(layout.padded_vertices(), real);
            assert_eq!(read(&b, 1868) as usize, real * count * 16);
            assert_eq!(read(&b, 1884), read(&b, 1868));
            assert_eq!(decode_padded(b[66]), if count == 1 { 1 } else { real });
            for j in 0..count {
                for i in [0, n - 1] {
                    assert_eq!(instance(&b, j * real + i), j);
                }
            }
        }
    }
}

#[test]
fn indexed_and_nonindexed_draws_keep_the_same_polygon_list() {
    let layout = Indexed::new(7, 6, 4).unwrap();
    let data = arena(layout, &[0, 1, 2, 3, 4, 6]);
    let mut records = [[0; GEOMETRY_BYTES]; 4];
    let mut states = [RasterState::default(); 4];
    let other = Layout::new(6, 1).unwrap();
    let off = |i: usize| GPU + (i * GEOMETRY_BYTES) as u64;
    let addr = |i: usize| off(4) + i as u64 * 4096;
    for i in 0..4 {
        (records[i], states[i]) = if i == 1 {
            image(off(i), 1, SampleMode::Single)
        } else {
            mesh(off(i))
        };
    }
    other
        .bind(&mut records[1], off(1), addr(1), other.bytes())
        .unwrap();
    layout
        .bind(&mut records[2], off(2), addr(2), &data)
        .unwrap();
    triangle::chain_draws(GPU, &mut records).unwrap();
    for i in [0, 3] {
        layout
            .bind(&mut records[i], off(i), addr(i), &data)
            .unwrap();
    }
    for i in [0, 2, 3] {
        assert_eq!(pointer(&records[i], 264), GPU + 1088);
        layout
            .validate(&states[i], &records[i], SIZE, off(i), addr(i), &data)
            .unwrap();
    }
    other
        .validate(
            &states[1],
            &records[1],
            SIZE,
            off(1),
            addr(1),
            other.bytes(),
        )
        .unwrap();
}

#[test]
fn invalid_arenas_or_indices_never_partially_modify_a_template() {
    const MAX: usize = g31_bifrost::triangle::native::MAX_TRIANGLES;
    for args in [
        (0, 3, 1),
        (2, 3, 1),
        (65536, 3, 1),
        (3, 0, 1),
        (3, 2, 1),
        (3, 3, 0),
        (3, 3, MAX + 1),
        (3, 3 * MAX + 3, 1),
        (3, usize::MAX, 1),
        (65535, 3, 6 * MAX / 65536 + 1),
        (usize::MAX, 3, 1),
        (3, 3, usize::MAX),
    ] {
        assert!(Indexed::new(args.0, args.1, args.2).is_err());
    }
    assert!(Indexed::new(3, 3 * MAX, 1).is_ok());
    let layout = Indexed::new(7, 6, 4).unwrap();
    let idx = [0, 1, 2, 3, 4, 6];
    let mut vertices = rows(7, false);
    let mut inst = rows(4, true);
    let mut out = vec![0x55; layout.bytes()];
    let len = out.len();
    for bad in [7, u16::MAX] {
        let mut broken = idx;
        broken[5] = bad;
        assert!(layout.write(&mut out, &vertices, &inst, &broken).is_err());
    }
    assert!(
        layout
            .write(&mut out[..len - 1], &vertices, &inst, &idx)
            .is_err()
    );
    assert!(layout.write(&mut out, &vertices[1..], &inst, &idx).is_err());
    assert!(layout.write(&mut out, &vertices, &inst[1..], &idx).is_err());
    assert!(layout.write(&mut out, &vertices, &inst, &idx[..3]).is_err());
    vertices[6][1][3] = 0.;
    assert!(layout.write(&mut out, &vertices, &inst, &idx).is_err());
    vertices[6][1][3] = 1.;
    inst[3][1][2] = f32::NAN;
    assert!(layout.write(&mut out, &vertices, &inst, &idx).is_err());
    assert!(out.iter().all(|&x| x == 0x55));

    let data = arena(layout, &idx);
    let (old, state) = mesh(GPU);
    let mut b = old;
    for (addr, n) in [
        (DATA + 4, len),
        (0, len),
        (DATA, len - 1),
        (GPU - 64, len),
        (0x0400_0000, len),
        (0x0400_0000 - len as u64 + 64, len),
        ((1u64 << 32) - len as u64 + 64, len),
        (u64::MAX - 63, len),
    ] {
        assert!(layout.bind(&mut b, GPU, addr, &data[..n]).is_err());
        assert_eq!(b, old);
    }
    let addr = (1u64 << 32) - len as u64;
    layout.bind(&mut b, GPU, addr, &data).unwrap();
    layout.validate(&state, &b, SIZE, GPU, addr, &data).unwrap();
    for at in [
        layout.index_offset() + 10,
        0,
        layout.instance_offset() + 124,
    ] {
        let mut damaged = data.clone();
        damaged[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut copy = old;
        assert!(layout.bind(&mut copy, GPU, addr, &damaged).is_err());
        assert_eq!(copy, old);
        assert!(
            layout
                .validate(&state, &b, SIZE, GPU, addr, &damaged)
                .is_err()
        );
    }
}

#[test]
fn indexed_validation_covers_every_entry_point_and_divisor() {
    let layout = Indexed::new(7, 6, 4).unwrap();
    let data = arena(layout, &[0, 1, 2, 3, 4, 6]);
    let (mut b, state) = mesh(GPU);
    let mut query = b;
    Counter::new(0x0a00_0000, 1)
        .unwrap()
        .apply(&mut query)
        .unwrap();
    let original = query;
    assert!(layout.bind(&mut query, GPU, DATA, &data).is_err());
    assert_eq!(query, original);
    layout.bind(&mut b, GPU, DATA, &data).unwrap();
    for at in [
        16, 17, 18, 20, 24, 32, 36, 40, 64, 66, 67, 68, 72, 96, 104, 112, 120, 128, 136, 144, 152,
        208, 210, 212, 216, 224, 228, 232, 233, 235, 236, 240, 244, 248, 256, 264, 320, 322, 323,
        324, 328, 336, 352, 360, 376, 400, 408, 424, 460, 462, 520, 524, 526, 768, 776, 780, 840,
        848, 1856, 1864, 1868, 1872, 1880, 1884, 1888,
    ]
    .into_iter()
    .chain(TABLE..TABLE + 80)
    .chain(2384..2416)
    {
        let mut broken = b;
        broken[at] ^= 1;
        assert!(
            layout
                .validate(&state, &broken, SIZE, GPU, DATA, &data)
                .is_err(),
            "accepted byte {at}"
        );
    }
    for other in [
        RasterState {
            primitive: Primitive::Points,
            ..state
        },
        RasterState {
            primitive: Primitive::Lines,
            ..state
        },
        RasterState {
            position_z: None,
            ..state
        },
        RasterState {
            position_w: Some([1.; 3]),
            ..state
        },
        RasterState {
            uv: Some([[0.; 2]; 3]),
            ..state
        },
        RasterState {
            instance_id: 1,
            ..state
        },
        RasterState {
            primitive_id: 1,
            ..state
        },
        RasterState {
            flat_integer: Some(8),
            ..state
        },
        RasterState {
            programmable_point_size: true,
            ..state
        },
    ] {
        assert!(layout.validate(&other, &b, SIZE, GPU, DATA, &data).is_err());
    }
}
