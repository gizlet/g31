use super::{Builder, Error, Launch, decode, word};

fn launch(groups: u32) -> Launch<'static> {
    Launch {
        job: 0x0200_0000,
        code: 0x0300_0000,
        input: 0x0400_0000,
        output: 0x1000_0000,
        tls: 0,
        groups,
        uniforms: &[],
        shader_present: 1,
        threads_per_core: 256,
    }
}

#[test]
fn floor_rounds_toward_negative_infinity_and_preserves_signed_zero() {
    let b = Builder::new(4, 4, 1).unwrap();
    b.store(0, b.floor(b.load(0)));
    let k = b.finish().unwrap();
    let tiny = f32::MIN_POSITIVE;
    let x = [
        f32::NEG_INFINITY,
        -16_777_216.,
        -2.000_000_2,
        -2.,
        -1.999,
        -0.125,
        -tiny,
        -0.,
        0.,
        tiny,
        0.999_999_94,
        1.,
        1.5,
        8_388_607.5,
        f32::MAX,
        f32::INFINITY,
    ];
    let expected = [
        f32::NEG_INFINITY,
        -16_777_216.,
        -3.,
        -2.,
        -2.,
        -1.,
        -1.,
        -0.,
        0.,
        0.,
        0.,
        1.,
        1.,
        8_388_607.,
        f32::MAX,
        f32::INFINITY,
    ];
    let words: Vec<_> = decode::run(&k, &x, &[])
        .into_iter()
        .map(f32::to_bits)
        .collect();
    assert_eq!(words, expected.map(f32::to_bits));
    assert!(decode::run(&k, &[f32::NAN], &[])[0].is_nan());
}

#[test]
fn quad_and_scalar_loads_share_a_patch_while_ids_and_output_are_physical() {
    for fanout in [1, 2, 4, 16, 128] {
        let b = Builder::new_grouped(32, 32, 7, fanout).unwrap();
        let control = b.load4(16);
        b.store4(0, control);
        b.store4(16, [b.load(4), b.group_x(), b.global_x(), b.local_x()]);
        let k = b.finish().unwrap();
        assert_eq!(k.groups_per_record(), fanout);
        assert_eq!(k.input_bytes(5 * fanout), Ok(160));
        if fanout == 4 {
            // v7 RSHIFT_OR.i32 r0, r57, #0, 2.b0. The group ID is not
            // modified. EC0's four low bits are in the FAU selector.
            assert_eq!(
                &k.code()[..16],
                &0x00000008c00765918388c04b90004209u128.to_le_bytes()
            );
            assert_eq!(&k.code()[16..32], &0x70u128.to_le_bytes());
        }
        let input: Vec<_> = (0..40).map(|n| (n + 1) as f32).collect();
        let out = decode::run(&k, &input, &[]);
        assert_eq!(out.len(), 5 * fanout as usize * 7 * 8);
        for (id, row) in out.as_chunks::<8>().0.iter().enumerate() {
            let group = id / 7;
            let offset = 8 * (group / fanout as usize);
            assert_eq!(row[..4], input[offset + 4..offset + 8]);
            assert_eq!(
                row[4..],
                [input[offset + 1], group as f32, id as f32, (id % 7) as f32]
            );
        }
    }
}

#[test]
fn gathers_and_dma_ranges_end_at_the_last_logical_record() {
    let b = Builder::new_grouped(16, 16, 2, 4).unwrap();
    let i = b.group_x();
    b.store4(
        0,
        [
            b.load(4),
            b.gather(i, 8),
            b.gather_word(b.global_x()),
            b.floor(b.mul(i, b.literal(0.25))),
        ],
    );
    let k = b.finish().unwrap();
    let mut l = launch(12);
    l.output = l.input + 48;
    let image = k.encode(l).unwrap();
    assert_eq!(word(&image, 336), 2f32.to_bits());
    assert_eq!(word(&image, 340), 11f32.to_bits());
    k.validate(l, &image).unwrap();
    for (at, stale) in [(336, 11f32), (340, 47.)] {
        let mut bad = image;
        bad[at..at + 4].copy_from_slice(&stale.to_le_bytes());
        assert_eq!(k.validate(l, &bad), Err(Error::InvalidJob));
    }
    l.output -= 16;
    assert_eq!(k.encode(l), Err(Error::Overlap));
    let data: Vec<_> = (0..12).map(|v| v as f32).collect();
    let result = decode::run(&k, &data, &[]);
    for (global, row) in result.as_chunks::<4>().0.iter().enumerate() {
        let group = global / 2;
        let record = group / 4;
        assert_eq!(
            *row,
            [
                data[record * 4 + 1],
                data[group.min(2) * 4 + 2],
                data[global.min(11)],
                record as f32
            ]
        );
    }
}

#[test]
fn incomplete_records_and_excessive_address_ranges_are_rejected() {
    for bad in [0, 3, 12, 32769, 65535, 65536, 1 << 31, u32::MAX] {
        assert!(matches!(
            Builder::new_grouped(4, 4, 1, bad),
            Err(Error::InvalidExtent)
        ));
    }
    for shift in 0..=15 {
        let fanout = 1 << shift;
        let b = Builder::new_grouped(4, 4, 1, fanout).unwrap();
        b.store(0, b.load(0));
        let k = b.finish().unwrap();
        assert_eq!(k.input_bytes(fanout), Ok(4));
        k.encode(launch(fanout)).unwrap();
        for invalid in [0, fanout - 1, 65536, u32::MAX] {
            assert_eq!(k.input_bytes(invalid), Err(Error::InvalidExtent));
            assert_eq!(k.encode(launch(invalid)), Err(Error::InvalidExtent));
        }
        if fanout != 1 {
            assert_eq!(k.input_bytes(fanout + 1), Err(Error::InvalidExtent));
        }
    }
    let b = Builder::new_grouped(32768, 4, 1, 8).unwrap();
    b.store(0, b.gather_word(b.global_x()));
    let k = b.finish().unwrap();
    assert_eq!(k.input_bytes(2048 * 8), Ok(1 << 26));
    let packet = k.encode(launch(2048 * 8)).unwrap();
    assert_eq!(word(&packet, 336), 16_777_215f32.to_bits());
    assert_eq!(k.input_bytes(2049 * 8), Err(Error::InvalidExtent));
    let b = Builder::new_grouped(1 << 31, 4, 1, 8).unwrap();
    b.store(0, b.load(0));
    let k = b.finish().unwrap();
    assert_eq!(k.input_bytes(16), Err(Error::InvalidExtent));
    assert_eq!(k.encode(launch(16)), Err(Error::InvalidExtent));
}

#[test]
fn masked_atomic_counts_physical_lanes_without_duplicate_or_lost_updates() {
    let b = Builder::new_grouped(8, 4, 7, 4).unwrap();
    let flag = b.load(0);
    let limit = b.load(4);
    let active = b.gt(limit, b.local_x(), b.literal(1.), b.literal(0.));
    b.atomic_increment_if(active);
    b.atomic_increment_if(active);
    b.atomic_increment();
    b.store(0, b.gather_word(b.global_x()));
    b.atomic_increment_if(flag);
    let k = b.finish().unwrap();
    // EOS AADD reads u3.w0 and u3.w1 on both pipes. Register 2
    // supplies the third operand and starts the staging pair.
    let n = k.code().len();
    assert_eq!(
        &k.code()[n - 128..n - 112],
        &0x01c000400005d0b17a2160402000834eu128.to_le_bytes()
    );
    let input = [
        0.,
        0.,
        1.,
        7.,
        0.5,
        1.,
        -1.,
        2.,
        f32::NAN,
        0.,
        f32::INFINITY,
        3.,
        1.,
        4.,
    ];
    let mut counter = u32::MAX - 17;
    let expected = counter.wrapping_add(4 * (7 * 7 + 2 * (7 + 1 + 2 + 3 + 4) + 2 * 7));
    let out = decode::run_with_counter(&k, &input, &[], &mut counter);
    assert_eq!(counter, expected);
    for (id, v) in out.iter().enumerate() {
        assert_eq!(v.to_bits(), input[id.min(input.len() - 1)].to_bits());
    }
}
