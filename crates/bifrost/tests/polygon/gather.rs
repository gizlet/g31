use super::{Builder, Error, Launch, decode, word};
use g31_bifrost::polygon::Kernel;

fn command(params: &[f32]) -> Launch<'_> {
    Launch {
        job: 0x0200_0000,
        code: 0x0300_0000,
        input: 0x0400_0000,
        output: 0x1000_0000,
        tls: 0,
        groups: 11,
        uniforms: params,
        shader_present: 1,
        threads_per_core: 256,
    }
}

// Decode the split ADD opcode without treating constants as instructions.
fn opcodes(k: &Kernel) -> Vec<u32> {
    let code = k.code();
    let mut tuples = code[..code.len() - 112].as_chunks::<16>().0.iter();
    let mut ops = Vec::new();
    while let Some(t) = tuples.next() {
        let bits = u128::from_le_bytes(*t);
        ops.push((((bits & 7) << 17) | ((bits >> 66) & 0x1ffff)) as u32);
        if t[0] & 64 == 0 {
            assert_eq!(tuples.next().unwrap()[0], 0x70);
        }
    }
    ops
}

#[test]
fn csel_precedes_float_conversion_for_every_memory_index() {
    let b = Builder::new(16, 32, 3).unwrap();
    let index = b.load(0);
    b.store4(
        0,
        [
            b.gather(index, 4),
            b.gather(index, 8),
            b.gather(index, 12),
            b.gather_word(index),
        ],
    );
    b.store4(
        16,
        [
            b.bits_u32(index),
            b.bits_u32(b.global_x()),
            b.gather_word(b.literal(-1.)),
            b.uniform(0),
        ],
    );
    let k = b.finish().unwrap();
    // Three different fields from one dynamic record share the same
    // validated address. Two word indices and two raw integers remain.
    let code = opcodes(&k);
    assert_eq!(code.iter().filter(|&&v| v & !7 == 0x3c9b8).count(), 5);
    assert_eq!((k.uniform_words(), k.push_words()), (1, 3));
    let indices = [
        (f32::NAN, 0),
        (f32::from_bits(0xff80_0001), 0),
        (f32::NEG_INFINITY, 0),
        (-f32::MAX, 0),
        (-0.25, 0),
        (-0., 0),
        (f32::from_bits(1), 0),
        (0.99999, 0),
        (1.75, 1),
        (2.99, 2),
        (7., 7),
        (11., 11),
        (31., 31),
        (51.99, 51),
        (63., 63),
        (500., 500),
        (16_777_215., 16_777_215),
        (16_777_216., 16_777_216),
        (f32::MAX, 16_777_216),
        (f32::INFINITY, 16_777_216),
    ];
    let input: Vec<_> = indices
        .iter()
        .enumerate()
        .flat_map(|(i, &(v, _))| {
            let id = i as f32;
            [v, id + 10., id + 20., id + 30.]
        })
        .collect();
    let out = decode::run(&k, &input, &[0.25]);
    for (lane, row) in out.as_chunks::<8>().0.iter().enumerate() {
        let n = indices[lane / 3].1;
        let rec = n.min(indices.len() - 1) as f32;
        assert_eq!(row[..3], [10. + rec, 20. + rec, 30. + rec]);
        assert_eq!(row[3].to_bits(), input[n.min(input.len() - 1)].to_bits());
        assert_eq!(row[4].to_bits(), n as u32);
        assert_eq!(row[5].to_bits(), lane as u32);
        assert_eq!(row[6].to_bits(), input[0].to_bits());
        assert_eq!(row[7], 0.25);
    }
}

#[test]
fn raw_indirect_count_is_converted_as_unsigned_even_with_float_nan_bits() {
    let b = Builder::new(16, 16, 3).unwrap();
    let count = b.load_u32(0);
    let active = b.gt(count, b.local_x(), b.literal(1.), b.literal(0.));
    b.store4(0, [count, active, b.load(0), b.bits_u32(count)]);
    let k = b.finish().unwrap();
    let cases = [0, 1, 2, 3, 16_777_215, 16_777_216, 0x8000_0000, u32::MAX];
    let input: Vec<_> = cases
        .iter()
        .flat_map(|&n| [f32::from_bits(n), 1., 0., 0.])
        .collect();
    let out = decode::run(&k, &input, &[]);
    for (i, &row) in out.as_chunks::<4>().0.iter().enumerate() {
        let count = cases[i / 3];
        assert_eq!(row[0], count as f32);
        assert_eq!(row[1], if i % 3 < count as usize { 1. } else { 0. });
        assert_eq!(row[2].to_bits(), count);
        assert_eq!(row[3].to_bits(), count.min(1 << 24));
    }
    for offset in [1, 16, u32::MAX] {
        let b = Builder::new(16, 4, 1).unwrap();
        b.store(0, b.load_u32(offset));
        assert_eq!(b.finish().unwrap_err(), Error::InvalidStride);
    }
}

#[test]
fn non_power_of_two_segmented_prefix_then_indirect_command() {
    // Each immutable input record stores its contribution and the index
    // of the start of its segment. Each pass doubles the reach of the sum.
    let segments = [1usize, 7, 9, 2, 21, 4, 13];
    let mut rows = Vec::new();
    let mut expected = Vec::new();
    for len in segments {
        let start = rows.len() / 2;
        let mut acc = 0.;
        for i in 0..len {
            let n = ((i + 3 * start) % 5) as f32;
            rows.extend([n, start as f32]);
            acc += n;
            expected.push(acc);
        }
    }
    let b = Builder::new(8, 8, 1).unwrap();
    let at = b.sub(b.group_x(), b.uniform(0));
    let sum = b.add(
        b.load(0),
        b.ge(at, b.load(4), b.gather(at, 0), b.literal(0.)),
    );
    b.store(0, sum);
    b.store(4, b.load(4));
    let scan = b.finish().unwrap();
    for step in [1., 2., 4., 8., 16.] {
        rows = decode::run(&scan, &rows, &[step]);
    }
    assert!(rows.iter().step_by(2).copied().eq(expected.iter().copied()));
    let command = Builder::new(8, 16, 1).unwrap();
    let word = command.mul(command.group_x(), command.literal(2.));
    let base = command.gather_word(command.add(word, command.literal(1.)));
    command.store4(
        0,
        [
            command.bits_u32(command.gather_word(word)),
            command.bits_u32(command.literal(1.)),
            command.bits_u32(base),
            command.bits_u32(command.literal(0.)),
        ],
    );
    let k = command.finish().unwrap();
    let commands = decode::run(&k, &rows, &[]);
    for (i, v) in commands.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(
            v.map(f32::to_bits),
            [expected[i] as u32, 1, rows[2 * i + 1] as u32, 0]
        );
    }
}

#[test]
fn implicit_bounds_have_distinct_slots_and_are_revalidated_on_reuse() {
    for (record, word_mode) in [(false, false), (true, false), (false, true), (true, true)] {
        let hidden = usize::from(record) + usize::from(word_mode);
        let make = |user: usize| {
            let b = Builder::new(24, 8, 1).unwrap();
            let v = b.uniform((user - 1) as u8);
            b.store(0, if record { b.gather(v, 20) } else { b.load(20) });
            b.store(
                4,
                if word_mode {
                    b.gather_word(v)
                } else {
                    b.load(0)
                },
            );
            b.finish()
        };
        let k = make(60 - hidden).unwrap();
        let args = vec![13.; 60 - hidden];
        assert_eq!(
            (k.gathers_records(), k.gathers_words()),
            (record, word_mode)
        );
        assert_eq!((k.uniform_words(), k.push_words()), (args.len(), 60));
        let launch = command(&args);
        let b = k.encode(launch).unwrap();
        assert_eq!(word(&b, 240), 0x101280);
        if record {
            assert_eq!(word(&b, 336 + 4 * args.len()), 10f32.to_bits());
        }
        if word_mode {
            assert_eq!(word(&b, 572), 65f32.to_bits());
        }
        for offset in (336 + 4 * args.len()..576).step_by(4) {
            let mut stale = b;
            stale[offset..offset + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
            assert_eq!(k.validate(launch, &stale), Err(Error::InvalidJob));
        }
        if hidden > 0 {
            assert_eq!(make(61 - hidden).unwrap_err(), Error::InvalidUniform);
        }
        let data: Vec<_> = (0..66).map(|i| i as f32).collect();
        let result = decode::run(&k, &data, &args);
        assert_eq!(result[0], if record { 65. } else { 5. });
        assert_eq!(result[1], if word_mode { 13. } else { 0. });
    }
}

#[test]
fn reject_bad_field_offsets_and_reject_unrepresentable_word_counts() {
    for offset in [2, 16, 20, u32::MAX - 3, u32::MAX] {
        let b = Builder::new(16, 4, 1).unwrap();
        b.store(0, b.gather(b.local_x(), offset));
        assert_eq!(b.finish().unwrap_err(), Error::InvalidStride);
    }
    for by_word in [true, false] {
        let b = Builder::new(32768, 4, 1).unwrap();
        let index = b.literal(f32::MAX);
        b.store(
            0,
            if by_word {
                b.gather_word(index)
            } else {
                b.gather(index, 32764)
            },
        );
        let k = b.finish().unwrap();
        let launch = Launch {
            groups: 2048,
            ..command(&[])
        };
        let b = k.encode(launch).unwrap();
        if by_word {
            assert_eq!(word(&b, 336), 16_777_215f32.to_bits());
        }
        let big = k.encode(Launch {
            groups: 2049,
            ..launch
        });
        if by_word {
            assert_eq!(big, Err(Error::InvalidExtent));
        } else {
            big.unwrap();
        }
    }
}

#[test]
fn spilled_indexed_values_survive_tl_reloads_and_high_register_addressing() {
    let b = Builder::new(16, 4, 1).unwrap();
    let mut fields = Vec::new();
    for i in 0..100 {
        let ix = b.sub(b.literal(i as f32), b.group_x());
        fields.push(b.add(b.gather(ix, 0), b.gather(ix, 12)));
    }
    b.store(0, fields.into_iter().reduce(|x, y| b.add(x, y)).unwrap());
    let k = b.finish().unwrap();
    assert!(k.tls_per_thread() > 0);
    let data: Vec<_> = (0..104).map(|x| x as f32).collect();
    for (i, got) in decode::run(&k, &data, &[]).iter().enumerate() {
        let expected: i32 = (0..100).map(|x| 8 * (x - i as i32).clamp(0, 25) + 3).sum();
        assert_eq!(*got, expected as f32);
    }
}
