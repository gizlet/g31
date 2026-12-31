use g31_bifrost::{Error, JobHeader, JobType, isa::GraphicsOp, raster::RasterState, triangle::*};

const A: Addresses = Addresses {
    geometry: 0x02000000,
    fragment: 0x03000000,
    code: 0x04000000,
    heap: 0x05000000,
    target: 0x06000000,
};
const PASS: Triangle = Triangle {
    points: [[-0.75, -0.75], [0.75, -0.75], [-0.75, 0.25]],
    size: [64, 64],
    stride: 256,
    color: [255, 128, 51, 255],
    clear: g31_bifrost::ClearColor::unorm([9, 19, 27, 255]),
};
fn wd(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

#[test]
fn product_sign_modifies_only_the_fma_sign_bit_even_when_sources_alias() {
    use g31_bifrost::isa::{Alu, GraphicsOp::*};
    for n in 0u16..=u16::MAX {
        let [x, y, z, dst] = [0, 4, 8, 12].map(|i| ((n >> i) & 15) as u8);
        let plain = Arithmetic {
            dst,
            op: Alu::Fma(x, y, z),
        };
        let flipped = NegativeProduct {
            dst,
            inputs: [x, y, z],
        };
        let encode = |op: GraphicsOp| u128::from_le_bytes(op.encode(Some(AlphaTest)).unwrap());
        assert_eq!(encode(plain) ^ encode(flipped), 1u128 << (43 + 17));
    }
    for inputs in [[16, 0, 0], [0, 16, 0], [0, 0, 16]] {
        assert_eq!(
            NegativeProduct { dst: 0, inputs }.encode(Some(AlphaTest)),
            Err(Error::InvalidRegister)
        );
    }
}

#[test]
fn fp32_fma_reads_a_register_and_both_halves_of_one_fau_pair() {
    use GraphicsOp::*;
    let encode = |dst, src, pair| FmaPair { dst, src, pair }.encode(Some(AlphaTest));
    for pair in 0..32 {
        for src in 0..16 {
            for dst in [0, src, 15] {
                let bits = u128::from_le_bytes(encode(dst, src, pair).unwrap());
                let field = |at: u32, mask: u128| ((bits >> at) & mask) as u8;
                assert_eq!(field(8, 255), 0x80 + pair);
                assert_eq!(field(16, 63), dst);
                assert_eq!(field(28, 31), src);
                assert_eq!((bits >> 43) & 0x7fffff, (4 << 3) | (5 << 6));
                assert_eq!(field(107, 255), 1 << 6);
                assert_eq!(field(118, 31), 0);
                assert_eq!(field(123, 31), 13);
            }
        }
    }
    assert_eq!(encode(16, 0, 0), Err(Error::InvalidRegister));
    assert_eq!(encode(0, 16, 0), Err(Error::InvalidRegister));
    assert_eq!(encode(0, 0, 32), Err(Error::InvalidUniform));
}

#[test]
fn fp32_push_operands_preserve_position_sign_and_physical_ports() {
    use g31_bifrost::isa::Alu::*;
    let encode = |op, src, word| {
        GraphicsOp::ArithmeticPush {
            dst: 15,
            op,
            src,
            word,
        }
        .encode(Some(GraphicsOp::AlphaTest))
    };
    for word in 0u8..64 {
        for (op, inputs, base) in [
            (FAdd(15, 2), &[15, 2][..], 0x2c0000),
            (FSub(2, 15), &[2, 15], 0x2c0100),
            (FMul(0, 0), &[0, 0], 0x0400c0),
            (Fma(15, 2, 7), &[15, 2, 7], 0),
            (Fma(1, 15, 1), &[1, 15, 1], 0),
            (Fma(0, 0, 0), &[0, 0, 0], 0),
        ] {
            for &src in inputs {
                let bytes = encode(op, src, word).unwrap();
                let bits = u128::from_le_bytes(bytes);
                let get = |start: u32, n: u32| ((bits >> start) & ((1 << n) - 1)) as u32;
                assert_eq!(get(16, 6), 15);
                assert_eq!(get(8, 8), 0x80 + u32::from(word / 2));
                assert_eq!(get(118, 5), 0);
                assert_eq!(get(123, 5), 13);
                let fma = get(43, 23);
                assert_eq!(fma >> (3 * inputs.len()), base >> (3 * inputs.len()));
                for (i, &r) in inputs.iter().enumerate() {
                    let selector = (fma >> (3 * i)) & 7;
                    if r == src {
                        assert_eq!(selector, 4 + u32::from(word & 1));
                    } else {
                        // At most two physical sources remain, both below r16.
                        assert!(selector < 2);
                        assert_eq!(
                            get(28 + 5 * selector, if selector == 0 { 5 } else { 6 }),
                            u32::from(r)
                        );
                    }
                }
            }
        }
    }
    assert_eq!(encode(FAdd(1, 2), 1, 64), Err(Error::InvalidUniform));
    assert_eq!(encode(Fma(0, 1, 2), 3, 4), Err(Error::InvalidRegister));
    assert_eq!(encode(FSub(15, 16), 15, 2), Err(Error::InvalidRegister));
    assert_eq!(encode(FMul(16, 2), 16, 7), Err(Error::InvalidRegister));
    assert!(encode(Uniform(0), 1, 1).is_err());
    assert!(encode(Add(0, 1), 1, 1).is_err());
    assert!(encode(Floor(1), 1, 1).is_err());
}

#[test]
fn indexed_attribute_and_smooth_input_machine_words() {
    use GraphicsOp::*;
    // Decode the split ADD opcode, staging base, wait mask and the two
    // message types directly from the four little-endian packet words.
    for (op, next, add, staging, message, following) in [
        (AttributeAt(0), AttributeAt(1), 0x43808, 8, 2, 2),
        (AttributeAt(1), AttributeAt(2), 0x43848, 8, 2, 2),
        (AttributeAt(2), Move { dst: 0, src: 8 }, 0x43888, 8, 2, 0),
        (AttributeAt(15), VaryingAddress(2), 0x43bc8, 8, 2, 2),
        (VaryingAddress(1), StoreVarying, 0xc0848, 4, 2, 6),
        (VaryingAddress(2), StoreVarying, 0xc0888, 4, 2, 6),
        (Interpolate, Sample2D, 0x50304, 8, 1, 3),
        (
            InterpolateClip(1),
            Move { dst: 0, src: 8 },
            0x5030c,
            8,
            1,
            0,
        ),
    ] {
        let clause = op.encode(Some(next)).unwrap();
        let [a, b, c, d] = std::array::from_fn(|i| wd(&clause, 4 * i));
        assert_eq!(((a & 7) << 17) | ((c >> 2) & 0x1ffff), add);
        assert_eq!((d >> 5) & 63, staging);
        assert_eq!((d >> 11) & 255, 1);
        assert_eq!((d >> 22) & 31, message);
        assert_eq!(d >> 27, following);
        if message == 2 {
            // Bifrost two-source reversed high register pair.
            assert_eq!(
                (63 - ((a >> 28) | ((b & 1) << 4)), 63 - ((b >> 1) & 63)),
                (61, 62)
            );
        }
    }
    assert_eq!(
        AttributeAt(0).encode(Some(Attribute)),
        Attribute.encode(Some(Attribute))
    );
    assert!(AttributeAt(16).encode(Some(StoreVarying)).is_err());
    assert!(AttributeAt(2).encode(None).is_err());
}

const Z: [f32; 3] = [-9., 0.125, 31.];
const UV: [[f32; 2]; 3] = [[-0.5, 4.], [1., 0.], [0.125, 0.25]];
const RGBA: [[f32; 4]; 3] = [[1., 0., 0., 0.75], [0., 1., 0., 1.], [0., 0., 1., 0.25]];
fn attributes() -> RasterState {
    RasterState {
        position_z: Some(Z),
        uv: Some(UV),
        colors: Some(RGBA),
        ..RasterState::default()
    }
}

#[test]
fn interleaved_inputs_and_two_distinct_fragment_streams() {
    let mut jobs = PASS.encode(A, 0x809).unwrap();
    attributes()
        .apply(&mut jobs.geometry, PASS.size, false)
        .unwrap();
    jobs.bind_smooth_streams(A.geometry, 2).unwrap();
    let b = &jobs.geometry;
    let w = |at| wd(b, at);
    assert_eq!(w(460), 0x30003);
    assert_eq!(w(524), 0x20000);
    assert_eq!(w(528), 0x2200); // ordinary interpolation has no discard
    assert_eq!(w(136), 0x02000950);
    assert_eq!(w(768), 0x020008c1);
    assert_eq!((w(776), w(780)), (48, 144));
    for (i, at) in [2384, 2392, 2400].into_iter().enumerate() {
        assert_eq!(w(at), 0x2fc00200);
        assert_eq!(w(at + 4), 16 * i as u32);
    }
    for vertex in 0..3 {
        let [x, y] = PASS.points[vertex];
        let [u, v] = UV[vertex];
        for (slot, attr) in [[x, y, Z[vertex], 1.], [u, v, 0., 1.], RGBA[vertex]]
            .into_iter()
            .enumerate()
        {
            let at = 2240 + vertex * 48 + w(2388 + slot * 8) as usize;
            assert_eq!(
                std::array::from_fn(|j| w(at + 4 * j)),
                attr.map(f32::to_bits)
            );
        }
    }
    assert_eq!(
        (w(144), w(400), w(408)),
        (0x02000740, 0x02000740, 0x02000350)
    );
    for (i, gpu) in [0x02000401, 0x02000781, 0x020007c1].into_iter().enumerate() {
        let off = 1856 + 16 * i;
        assert_eq!((w(off), w(off + 8), w(off + 12)), (gpu, 16, 48));
    }
    assert_eq!((w(848), w(856)), (0x2fc00001, 0x2fc00002));
    for range in [784..800, 1904..1920, 1920..2112, 2408..2432] {
        assert!(b[range].iter().all(|&v| v == 0));
    }
}

#[test]
fn packed_xyuv_and_short_xyz_layouts_do_not_expose_an_absent_slot() {
    for (z, uv, n, start) in [
        (None, Some(UV), 1, 960),
        (Some(Z), None, 1, 2240),
        (Some(Z), Some(UV), 2, 2240),
    ] {
        let mut b = PASS.encode(A, 0x809).unwrap().geometry;
        RasterState {
            position_z: z,
            uv,
            ..Default::default()
        }
        .apply(&mut b, PASS.size, false)
        .unwrap();
        assert_eq!(wd(&b, 460), 0x10000 | n);
        assert_eq!(wd(&b, 776), n * 16);
        assert_eq!(wd(&b, 780), n * 48);
        assert_eq!(wd(&b, 768), 0x02000001 + start);
        if z.is_none() {
            assert_eq!(wd(&b, 968), UV[0][0].to_bits());
            assert_eq!(wd(&b, 972), UV[0][1].to_bits());
            assert!(b[2240..].iter().all(|&x| x == 0));
        } else {
            assert_eq!(wd(&b, 2248), Z[0].to_bits());
            assert_eq!(wd(&b, 2252), 1.0f32.to_bits());
            assert!(b[2384 + 8 * n as usize..].iter().all(|&x| x == 0));
        }
    }
}

#[test]
fn homogeneous_positions_preserve_each_w_without_mutating_other_attributes() {
    let w = [0.25f32, -3., -0.];
    for mut state in [
        RasterState {
            position_z: Some(Z),
            ..Default::default()
        },
        attributes(),
    ] {
        let mut expected = PASS.encode(A, 0x809).unwrap().geometry;
        let mut encoded = expected;
        state.apply(&mut expected, PASS.size, false).unwrap();
        state.position_w = Some(w);
        state.apply(&mut encoded, PASS.size, false).unwrap();
        let stride = wd(&encoded, 776) as usize;
        for (i, lane) in w.into_iter().enumerate() {
            let at = EXTENDED_VERTICES + i * stride + 12;
            assert_eq!(wd(&expected, at), 1f32.to_bits());
            expected[at..at + 4].copy_from_slice(&lane.to_le_bytes());
        }
        // Both encodings reference the same descriptor shapes and shader
        // slots. No division or sign handling belongs in the input encoder.
        assert_eq!(encoded, expected);
    }
}

#[test]
fn reject_missing_or_nonfinite_attributes_and_stale_relocations() {
    let mut jobs = PASS.encode(A, 0x809).unwrap();
    let original = jobs.geometry;
    for invalid in [
        RasterState {
            position_w: Some([1.; 3]),
            ..Default::default()
        },
        RasterState {
            position_w: Some([1., f32::NEG_INFINITY, 1.]),
            ..attributes()
        },
        RasterState {
            position_z: None,
            ..attributes()
        },
        RasterState {
            uv: None,
            ..attributes()
        },
        RasterState {
            position_z: Some([0., 1., f32::NAN]),
            ..attributes()
        },
        RasterState {
            colors: Some([[f32::INFINITY; 4]; 3]),
            ..attributes()
        },
        RasterState {
            uv: Some([[0., f32::NEG_INFINITY]; 3]),
            ..attributes()
        },
    ] {
        assert_eq!(
            invalid.apply(&mut jobs.geometry, PASS.size, true),
            Err(Error::InvalidTarget)
        );
        assert_eq!(jobs.geometry, original);
    }
    assert!(jobs.bind_smooth_streams(A.geometry, 3).is_err());
    assert!(jobs.bind_smooth_streams(A.geometry + 64, 2).is_err());
    for off in [128, 136, 768] {
        let mut b = original;
        b[off] ^= 64;
        assert!(attributes().apply(&mut b, PASS.size, false).is_err());
    }
    let overlap = Addresses {
        target: A.geometry + 2240,
        ..A
    };
    assert_eq!(PASS.encode(overlap, 0x809).unwrap_err(), Error::Overlap);
}

#[test]
fn vertex_input_position_and_tiler_descriptors() {
    let packet = PASS.encode(A, 0x809).unwrap();
    let b = &packet.geometry;
    let w = |at| wd(b, at);
    let vertex = JobHeader::decode(b).unwrap();
    assert_eq!(vertex.kind, JobType::Vertex);
    assert_eq!(vertex.next, 0x020000c0);
    let tiler = JobHeader::decode(&b[192..]).unwrap();
    assert_eq!(
        (tiler.kind, tiler.dependencies, tiler.index, tiler.next),
        (JobType::Tiler, [1, 0], 2, 0)
    );
    for (offset, word) in [
        (16, 0x1000b),
        (32, 2),
        (36, 0x28000000),
        (40, 0x14000000),
        (64, 3),
        (112, 0x02000360),
        (120, 0x020001c0),
        (128, 0x02000300),
        (136, 0x02000340),
        (144, 0x02000320),
        (152, 0x02000348),
        (176, 0x02000280),
        (208, 0x2000f),
        (212, 1),
        (224, 2),
        (228, 0x28000000),
        (232, 0x18038008),
        (244, 2),
        (256, 0x3f800000),
        (264, 0x02000440),
        (320, 3),
        (336, 0x02000400),
        (368, 0x02000380),
        (376, 0x02000200),
        (416, 0x020002c0),
        (432, 0x02000280),
        (448, 0x04000000),
        (460, 0x10001),
        (464, 0x2000),
        (496, 0x16000),
        (512, 0x04000100),
        (528, 0x2200),
        (544, 0x3718ffff),
        (560, 0x10080),
        (576, 0xa00),
        (580, 0xf0122122),
        (584, 0x19),
        (588, 0x010ed000),
        (644, 31),
        (704, 0xff800000),
        (712, 0x7f800000),
        (724, 0x3f800000),
        (732, 0x003f003f),
        (768, 0x020003c1),
        (776, 16),
        (780, 48),
        (800, 0x02000401),
        (808, 16),
        (812, 48),
        (832, 0x2fc00000),
        (840, 0x17800000),
        (864, 0x42000000),
        (896, 0x3f800000),
        (960, 0xbf400000),
        (984, 0x3f000000),
        (996, 0x3e800000),
        (1096, 0xff),
        (1100, 0x003f003f),
        (1112, 0x02000500),
        (1284, 0x200000),
        (1288, 0x05000000),
        (1296, 0x05000000),
        (1304, 0x05200000),
    ] {
        assert_eq!(w(offset), word, "geometry offset {offset}");
    }
    assert!(b[1024..1088].iter().all(|&x| x == 0));
    assert_eq!(wd(&packet.fragment, 120), 0x02000440);
    assert_eq!(wd(&packet.fragment, 224), 0x06000000);
}

#[test]
fn independent_clause_decoder_checks_messages_ports_and_waits() {
    let code = PASS.encode(A, 0x809).unwrap().code;
    for (at, op, pipe_add, wait, message, next, sr) in [
        (0, 0x701963, 0x43808, 1, 2, 0, 0),
        (16, 0x000160, 0x3d964, 0, 0, 0, 0),
        (32, 0x000160, 0x3d964, 0, 0, 2, 0),
        (48, 0x701963, 0xc0808, 1, 2, 6, 4),
        (64, 0x701963, 0xc9e88, 0, 6, 0, 0),
        (256, 0x70196c, 0x3d964, 0, 0, 0, 0),
        (272, 0x70196d, 0x3d964, 0, 0, 0, 0),
        (288, 0x70196c, 0x3d964, 0, 0, 0, 0),
        (304, 0x70196d, 0x3d964, 0x40, 0, 13, 0),
        (320, 0x701963, 0xc8f41, 0xc1, 13, 9, 60),
        (336, 0x701963, 0xca960, 0, 9, 0, 0),
    ] {
        let [a, b, c, d] = std::array::from_fn(|i| wd(&code, at + 4 * i));
        assert_eq!(a & 0xf8, 0x48);
        assert_eq!((b >> 11) | ((c & 3) << 21), op);
        assert_eq!((c >> 2) & 0x1ffff | ((a & 7) << 17), pipe_add);
        assert_eq!((d >> 11) & 255, wait);
        assert_eq!((d >> 22) & 31, message);
        assert_eq!(d >> 27, next);
        assert_eq!((d >> 5) & 63, sr);
        assert_eq!(
            (c >> 30) | ((d & 1) << 2),
            if at == 64 || at == 336 { 0 } else { 3 }
        );
        let r0 = ((a >> 28) | (b & 1) << 4) as u8;
        let r1 = ((b >> 1) & 63) as u8;
        let write = (a >> 16) & 63;
        match at {
            0 | 48 => assert_eq!((63 - r0, 63 - r1), (61, 62)),
            64 => assert_eq!((r0, r1, (a >> 22) & 63), (4, 5, 6)),
            320 => assert_eq!((r0, r1, write, (a >> 8) & 255), (3, 60, 60, 5)),
            336 => assert_eq!((r0 | ((r1 & 1) << 5), write, (a >> 8) & 255), (60, 48, 8)),
            _ => {}
        }
    }
    assert!(code[80..256].iter().chain(&code[352..]).all(|&x| x == 0));
}

#[test]
fn triangle_address_and_input_checks() {
    for bad in [
        Addresses {
            geometry: A.fragment,
            ..A
        },
        Addresses { code: A.heap, ..A },
        Addresses {
            heap: A.target,
            ..A
        },
        Addresses {
            fragment: A.target,
            ..A
        },
        Addresses {
            target: A.code + 448,
            ..A
        },
    ] {
        assert_eq!(PASS.encode(bad, 0x809).unwrap_err(), Error::Overlap);
    }
    let mut invalid = PASS;
    invalid.points[2][0] = f32::NAN;
    assert_eq!(invalid.encode(A, 0x809).unwrap_err(), Error::InvalidExtent);
    assert!(
        PASS.encode(
            Addresses {
                code: 0x07fffff0,
                ..A
            },
            0x809
        )
        .is_err()
    );
    assert!(PASS.encode(A, 0).is_err());
}

#[test]
fn draw_list_heap_length_is_independent_of_its_two_mib_alignment() {
    use g31_bifrost::isa::{FRAGMENT_ENTRY, flat_shaders};
    let code = flat_shaders();
    let stages = || Stages {
        code: &code,
        fragment_entry: FRAGMENT_ENTRY,
        vertex_push: &[0; 6],
        fragment_push: &[],
        varying: false,
    };
    let draw = Triangle {
        size: [640, 480],
        stride: 2560,
        ..PASS
    };
    let encode = |a, n| {
        draw.encode_linked_with_heap(a, 0x209, stages(), StoreOrder::Rgba, SampleMode::Single, n)
    };
    let full = 24 * HEAP_BYTES;
    let a = Addresses {
        heap: 0x1220_0000,
        ..A
    }; // aligned to 2 MiB, not 48 MiB
    assert!(!a.heap.is_multiple_of(u64::from(full)));
    let old = draw.encode_linked(a, 0x209, stages()).unwrap();
    assert_eq!(encode(a, HEAP_BYTES).unwrap().geometry, old.geometry);
    for size in [HEAP_BYTES, full, MAX_HEAP_BYTES] {
        let b = encode(a, size).unwrap().geometry;
        let ptr = |pos: usize| u64::from_le_bytes(b[pos..pos + 8].try_into().unwrap());
        assert_eq!(wd(&b, 1096), 0x82);
        assert_eq!(ptr(1112), a.geometry + 1280);
        assert_eq!(wd(&b, 1284), size);
        assert_eq!(ptr(1288), a.heap);
        assert_eq!(ptr(1296), a.heap);
        assert_eq!(ptr(1304), a.heap + u64::from(size));
    }
    for size in [
        0,
        4096,
        HEAP_BYTES + 4096,
        MAX_HEAP_BYTES + HEAP_BYTES,
        u32::MAX,
    ] {
        assert!(encode(a, size).is_err(), "size {size}");
    }
    for heap in [a.heap + 4096, 0xffe0_0000] {
        assert!(encode(Addresses { heap, ..a }, full).is_err());
    }
    let tail = a.heap + u64::from(full) - 64;
    for overlap in [
        Addresses {
            geometry: tail,
            ..a
        },
        Addresses {
            fragment: tail,
            ..a
        },
        Addresses { target: tail, ..a },
        Addresses {
            code: tail - 4096,
            ..a
        },
    ] {
        assert!(matches!(encode(overlap, full), Err(Error::Overlap)));
    }
    assert!(
        encode(
            Addresses {
                target: tail + 64,
                ..a
            },
            full
        )
        .is_ok()
    );
    assert!(
        encode(
            Addresses {
                heap: (1u64 << 32) - u64::from(full),
                ..a
            },
            full
        )
        .is_ok()
    );
}
