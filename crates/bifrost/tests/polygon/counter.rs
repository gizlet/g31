use super::{Builder, Error, Launch, decode, word};
use g31_bifrost::polygon::Kernel;

fn launch(params: &[f32]) -> Launch<'_> {
    Launch {
        job: 0x0200_0000,
        code: 0x0300_0000,
        input: 0x0400_0000,
        output: 0x1000_0000,
        tls: 0,
        groups: 17,
        uniforms: params,
        shader_present: 1,
        threads_per_core: 256,
    }
}

#[test]
fn distinct_atomic_messages_preserve_order_and_wrap_once_per_lane() {
    for local in [1, 7, 16, 17, 64] {
        let b = Builder::new(16, 16, local).unwrap();
        b.atomic_increment();
        b.atomic_increment();
        let v = b.load4(0);
        b.store4(0, [v[3], v[1], b.global_x(), v[0]]);
        b.atomic_increment();
        let k = b.finish().unwrap();
        // Mesa v7 disassembles these as the paired ATOM_C1.i32.ainc
        // and ATOM_CX with u2.w0/u2.w1 and no staging register traffic.
        // The first announces another atomic and waits on slot 0.
        let code = k.code();
        assert_eq!(
            &code[96..112],
            &0x39c00808c005d5b17af160440000824eu128.to_le_bytes()
        );
        // The last follows STORE, has no successor and ends the shader.
        assert_eq!(
            &code[code.len() - 128..code.len() - 112],
            &0x01c000000005d5b17af160440000824eu128.to_le_bytes()
        );
        assert_eq!((k.uniform_words(), k.push_words()), (0, 2));
        assert_eq!(k.counter_offset(), Some(336));
        let data: Vec<_> = (0..68).map(|i| i as f32).collect();
        let mut counter = u32::MAX - 1;
        let values = decode::run_with_counter(&k, &data, &[], &mut counter);
        assert_eq!(counter, 3 * 17 * local - 2);
        for (i, v) in values.as_chunks::<4>().0.iter().enumerate() {
            let base = (i / local as usize * 4) as f32;
            assert_eq!(*v, [base + 3., base + 1., i as f32, base]);
        }
    }
}

fn indexed(user: usize) -> Result<Kernel, Error> {
    let b = Builder::new(8, 8, 1)?;
    let index = b.uniform((user - 1) as u8);
    b.store(0, b.gather(index, 4));
    b.atomic_increment();
    b.store(4, b.gather_word(index));
    b.finish()
}

#[test]
fn counter_uses_an_aligned_pair_after_both_bounds() {
    assert_eq!(indexed(57).unwrap_err(), Error::InvalidUniform);
    let data: Vec<_> = (0..34).map(|i| i as f32).collect();
    let mut count = 0;
    for user in 1..=56 {
        let k = indexed(user).unwrap();
        let n = (user + 2).next_multiple_of(2);
        let offset = 336 + 4 * n;
        assert_eq!(k.counter_offset(), Some(offset));
        assert_eq!(k.push_words(), n + 2);
        let params = vec![20.; user];
        let call = launch(&params);
        let job = k.encode_with_counter(call, 0xffff_fffc).unwrap();
        assert_eq!(word(&job, offset), 0xffff_fffc);
        assert_eq!(word(&job, offset + 4), 0);
        assert_eq!(word(&job, 336 + 4 * user), 16f32.to_bits());
        assert_eq!(word(&job, 340 + 4 * user), 33f32.to_bits());
        assert_eq!(word(&job, 240) >> 15, 3 + n as u32 / 2);
        for at in 336 + 4 * (user + 2)..offset + 8 {
            let mut bad = job;
            bad[at] ^= 1;
            assert_eq!(
                k.validate_with_counter(call, 0xffff_fffc, &bad),
                Err(Error::InvalidJob)
            );
        }
        let out = decode::run_with_counter(&k, &data, &params, &mut count);
        assert_eq!(out, [33., 20.].repeat(17));
        assert_eq!(count, user as u32 * 17);
    }
}

#[test]
fn counter_is_mandatory_and_must_not_alias_a_live_range() {
    let k = indexed(1).unwrap();
    let call = launch(&[0.]);
    let addr = call.output + 17 * 8;
    let job = k.encode_with_counter(call, addr).unwrap();
    k.validate_with_counter(call, addr, &job).unwrap();
    assert_eq!(k.encode(call), Err(Error::InvalidAddress));
    assert_eq!(k.validate(call, &job), Err(Error::InvalidAddress));
    assert_eq!(
        k.validate_with_counter(call, addr + 4, &job),
        Err(Error::InvalidJob)
    );
    for bad in [0, 4, 1 << 32, u64::MAX - 3] {
        assert_eq!(k.encode_with_counter(call, bad), Err(Error::InvalidAddress));
    }
    assert_eq!(
        k.encode_with_counter(call, addr + 2),
        Err(Error::Misaligned)
    );
    for (base, len) in [
        (call.job, 576),
        (call.code, k.code().len() as u64),
        (call.input, 17 * 8),
        (call.output, 17 * 8),
    ] {
        for bad in [base, base + len - 4] {
            assert_eq!(k.encode_with_counter(call, bad), Err(Error::Overlap));
        }
        k.encode_with_counter(call, base + len).unwrap();
    }
    let b = Builder::new(8, 4, 1).unwrap();
    b.store(0, b.uniform(0));
    let plain = b.finish().unwrap();
    assert_eq!(plain.counter_offset(), None);
    assert_eq!(
        plain.encode_with_counter(call, addr),
        Err(Error::InvalidAddress)
    );
    assert_eq!(plain.encode_with_counter(call, 0), plain.encode(call));
}

#[test]
fn atomic_and_tls_spills_use_separate_address_spaces() {
    let b = Builder::new(4, 4, 1).unwrap();
    let values: Vec<_> = (0..80)
        .map(|i| b.add(b.load(0), b.literal(i as f32)))
        .collect();
    b.atomic_increment();
    b.store(0, values.into_iter().reduce(|x, y| b.add(x, y)).unwrap());
    let k = b.finish().unwrap();
    assert!(k.tls_per_thread() > 0);
    let call = Launch {
        tls: 0x2000_0000,
        ..launch(&[])
    };
    let len = k.scratch(1, 256).unwrap().sizes()[0] as u64;
    assert_eq!(
        k.encode_with_counter(call, call.tls + len - 4),
        Err(Error::Overlap)
    );
    k.encode_with_counter(call, call.tls + len).unwrap();
    let mut count = 0;
    let out = decode::run_with_counter(&k, &[0., 1.], &[], &mut count);
    assert_eq!((out.as_slice(), count), (&[3160., 3240.][..], 2));
}
