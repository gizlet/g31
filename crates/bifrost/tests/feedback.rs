//! Independent v7 INVOCATION, DRAW, attribute table and ISA checks. This
//! suite uses only GPU addresses and checks no fabricated device results.
use g31_bifrost::{
    Error, JobHeader, JobType,
    feedback::{self, Job, Stream, Varying},
    isa::{Alu, GraphicsOp, GraphicsOp::*, PREFETCH_PADDING},
};

const BASE: u64 = 0x0200_0000;
const CODE: u64 = 0x0300_0000;
const INPUT: u64 = 0x0400_0000;
const DST: u64 = 0x0500_0000;
const STREAM: Stream = Stream {
    gpu: DST,
    bytes: 1 << 24,
    stride: 16,
};
const FIELD: Varying = Varying {
    buffer: 0,
    offset: 0,
    components: 4,
};
const JOB: Job<'static> = Job {
    vertices: 7,
    attributes: 1,
    input: INPUT,
    code: CODE,
    code_bytes: 256,
    push: &[],
    streams: &[STREAM],
    varyings: &[FIELD],
};
fn word(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn ptr(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn program(ops: &[GraphicsOp]) -> Vec<u8> {
    let mut code = Vec::new();
    for (i, &op) in ops.iter().enumerate() {
        code.extend_from_slice(&op.encode(ops.get(i + 1).copied()).unwrap());
    }
    code.resize(code.len() + PREFETCH_PADDING, 0);
    code
}

#[test]
fn feedback_fp32_add_port_requires_live_sources_and_canonical_encoding() {
    let mut ops = [
        AttributeAt(0),
        Arithmetic {
            dst: 0,
            op: Alu::Floor(8),
        },
        Arithmetic {
            dst: 1,
            op: Alu::ReciprocalSqrt(9),
        },
        Arithmetic {
            dst: 2,
            op: Alu::Reciprocal(1),
        },
        Arithmetic {
            dst: 3,
            op: Alu::FMin(0, 2),
        },
        Arithmetic {
            dst: 3,
            op: Alu::FMax(3, 11),
        },
        Arithmetic {
            dst: 0,
            op: Alu::RoundEven(0),
        },
        Arithmetic {
            dst: 1,
            op: Alu::SinTable(0),
        },
        Arithmetic {
            dst: 2,
            op: Alu::CosTable(0),
        },
        VaryingAddress(0),
        StoreVaryingN(4),
    ];
    let code = program(&ops);
    let job = Job {
        code_bytes: code.len() as u64,
        ..JOB
    };
    job.validate_shader(&code).unwrap();
    for i in 1..=8 {
        let mut bad = code.clone();
        bad[16 * i + 8] |= 7 << 2; // reserved ADD source selector
        assert!(job.validate_shader(&bad).is_err());
        let mut bad = code.clone();
        bad[16 * i + 1] ^= 1; // no FAU source
        assert!(job.validate_shader(&bad).is_err());
    }
    for op in [
        Alu::Floor(0),
        Alu::Reciprocal(1),
        Alu::ReciprocalSqrt(7),
        Alu::RoundEven(2),
        Alu::SinTable(7),
        Alu::CosTable(0),
        Alu::FMax(8, 3),
        Alu::FMin(4, 11),
    ] {
        ops[1] = Arithmetic { dst: 0, op };
        assert_eq!(
            job.validate_shader(&program(&ops)),
            Err(Error::InvalidRegister)
        );
    }
}

#[test]
fn a_vertex_job_captures_raw_clip_and_packed_varyings_in_four_buffers() {
    let streams: [_; 4] = std::array::from_fn(|i| {
        let stride = 4 * (i + 1) as u32;
        Stream {
            gpu: DST + 0x10000 * i as u64 + [4, 60, 32, 0][i],
            stride,
            bytes: 7 * u64::from(stride),
        }
    });
    let varyings: [_; 4] = std::array::from_fn(|i| Varying {
        buffer: i as u8,
        offset: 0,
        components: i as u8 + 1,
    });
    let job = Job {
        attributes: 3,
        streams: &streams,
        varyings: &varyings,
        push: &[0xdead_beef; 64],
        ..JOB
    };
    let mut b = job.encode(BASE).unwrap();
    assert_eq!(b.len(), 896);
    for (addr, value) in [
        (16, 0x0001_000b),
        (20, 0),
        (32, 6),
        (36, 0x2800_0000),
        (40, 0x1400_0000),
        (64, 3),
        (68, 0),
        (204, 0x0004_0003),
        (208, 0x2000),
        (240, 0x0010_6000),
        (260, 31),
        (328, 48),
        (332, 336),
        (640, 0xdead_beef),
        (892, 0xdead_beef),
    ] {
        assert_eq!(word(&b, addr), value, "word {addr}");
    }
    for (field, value) in [
        (24, 0),
        (80, 0),
        (96, 0),
        (112, BASE + 640),
        (120, BASE + 192),
        (128, BASE + 320),
        (136, BASE + 352),
        (144, BASE + 384),
        (152, BASE + 480),
        (176, BASE + 256),
        (192, CODE),
        (320, INPUT | 1),
    ] {
        assert_eq!(ptr(&b, field), value, "address {field}");
    }
    assert_eq!(b[336..352], [0; 16]);
    assert_eq!(b[448..464], [0; 16]);
    for i in 0..3 {
        assert_eq!(word(&b, 352 + 8 * i), 0x2fc0_0200);
        assert_eq!(word(&b, 356 + 8 * i), 16 * i as u32);
    }
    for (i, fmt) in [0x29c0_4000, 0x2bc0_4001, 0x2dc0_4002, 0x2fc0_0003]
        .into_iter()
        .enumerate()
    {
        let buf = 384 + i * 16;
        let field = 480 + i * 8;
        assert_eq!(word(&b, field), fmt); // RGBA32F is never SNAP4.
        assert_eq!(ptr(&b, buf), DST + 0x10000 * i as u64 + 1);
        let start = (ptr(&b, buf) & !63) + u64::from(word(&b, field + 4));
        let step = u64::from(word(&b, buf + 8));
        let end = (ptr(&b, buf) & !63) + u64::from(word(&b, buf + 12));
        assert_eq!(start, streams[i].gpu);
        assert_eq!(step, 4 * (i + 1) as u64);
        assert_eq!(start + 7 * step, end);
    }
    let decoded = feedback::decode(BASE, 256, &b).unwrap();
    assert_eq!(decoded.header.kind, JobType::Vertex);
    assert_eq!(decoded.header.next, 0);
    assert_eq!(decoded.job().streams, streams);
    assert_eq!(decoded.job().varyings, varyings);
    assert_eq!(decoded.job().push, [0xdead_beef; 64]);
    assert_eq!(decoded.job().encode(BASE).unwrap(), b);
    for i in 0..b.len() {
        b[i] ^= 1;
        assert!(job.validate(BASE, &b).is_err(), "stale byte {i}");
        b[i] ^= 1;
    }
    b[0] = 1;
    assert_eq!(
        feedback::decode(BASE, 256, &b)
            .unwrap()
            .header
            .exception_status,
        1
    );
    assert_eq!(job.validate(BASE, &b), Err(Error::InvalidJob));
}

#[test]
fn linked_slices_restart_ids_and_rebase_interleaved_attributes_exactly() {
    let varyings = [
        FIELD,
        Varying {
            offset: 16,
            components: 1,
            ..FIELD
        },
        Varying {
            offset: 20,
            components: 2,
            ..FIELD
        },
    ];
    let mut first = 0;
    for (i, n) in [65520, 65520, 1].into_iter().enumerate() {
        let id = i as u16 + 1;
        let at = BASE + 896 * i as u64;
        let next = if i == 2 { 0 } else { at + 896 };
        let out = Stream {
            gpu: DST + 60 + first * 28,
            bytes: 28 * u64::from(n),
            stride: 28,
        };
        let job = Job {
            input: INPUT + first * 16,
            vertices: n,
            streams: &[out],
            varyings: &varyings,
            ..JOB
        };
        let bytes = job.encode_linked(at, id, next).unwrap();
        job.validate_linked(at, id, next, &bytes).unwrap();
        let h = JobHeader::decode(&bytes).unwrap();
        assert_eq!((h.index, h.dependencies, h.next), (id, [id - 1, 0], next));
        assert_eq!(word(&bytes, 32), n - 1);
        assert_eq!(word(&bytes, 68), 0);
        assert_eq!(ptr(&bytes, 320), INPUT + first * 16 + 1);
        assert_eq!(ptr(&bytes, 384), DST + first * 28 + 1);
        assert_eq!(word(&bytes, 396), 60 + n * 28);
        for (slot, offset) in [60, 76, 80].into_iter().enumerate() {
            assert_eq!(word(&bytes, 484 + slot * 8), offset);
        }
        assert_eq!(ptr(&bytes, 112), 0);
        let decoded = feedback::decode(at, 256, &bytes).unwrap();
        assert_eq!(decoded.job().streams, [out]);
        assert_eq!(decoded.job().varyings, varyings);
        first += u64::from(n);
    }
    assert_eq!(first, 131041);
}

#[test]
fn varying_widths_use_the_declared_st_cvt_source_count() {
    for n in 1..=4 {
        let store = StoreVaryingN(n);
        let lea = u128::from_le_bytes(VaryingAddress(15).encode(Some(store)).unwrap());
        assert_eq!(lea, 0x3080_0888_c000_2f23_80cb_1c02_2000_004e);
        // Register pair in reversed high-port encoding: r61 and r62.
        assert_eq!((63 - ((lea >> 28) & 31), 63 - ((lea >> 33) & 63)), (61, 62));
        let bits = u128::from_le_bytes(store.encode(None).unwrap());
        let add = ((bits & 7) << 17) | ((bits >> 66) & 0x1ffff);
        assert_eq!(add, [0xc9888, 0xc9a88, 0xc9c88, 0xc9e88][n as usize - 1]);
        assert_eq!(bits >> 83, 6 << 35);
        let ports = [(bits >> 28) & 31, (bits >> 33) & 63, (bits >> 22) & 63];
        assert_eq!(ports, [4, 5, 6]);
        let chained = u128::from_le_bytes(store.encode(Some(Attribute)).unwrap());
        assert_eq!(
            ((chained >> 100) & 1, (chained >> 107) & 255, chained >> 123),
            (1, 1, 2)
        );
    }
    assert_eq!(StoreVaryingN(4).encode(None), StoreVarying.encode(None));
    for n in [0, 5, 255] {
        assert!(StoreVaryingN(n).encode(None).is_err());
        assert!(VaryingAddress(0).encode(Some(StoreVaryingN(n))).is_err());
    }
}

#[test]
fn code_and_output_descriptors_must_agree_on_every_export() {
    let mut ops = vec![
        AttributeAt(2),
        Push { dst: 4, word: 6 },
        Move { dst: 0, src: 8 },
        Arithmetic {
            dst: 1,
            op: Alu::FAdd(9, 4),
        },
        Arithmetic {
            dst: 2,
            op: Alu::Fma(4, 10, 9),
        },
        Arithmetic {
            dst: 3,
            op: Alu::FMul(4, 11),
        },
    ];
    let varyings: [_; 16] = std::array::from_fn(|i| Varying {
        offset: i as u32 * 16,
        ..FIELD
    });
    for slot in 0..16 {
        ops.extend([VaryingAddress(slot), StoreVaryingN(4)]);
    }
    let code = program(&ops);
    let job = Job {
        attributes: 3,
        streams: &[Stream {
            stride: 256,
            ..STREAM
        }],
        varyings: &varyings,
        push: &[0; 8],
        code_bytes: code.len() as u64,
        ..JOB
    };
    job.validate_shader(&code).unwrap();
    let b = job.encode(BASE).unwrap();
    let decoded = feedback::decode(BASE, job.code_bytes, &b).unwrap();
    assert_eq!(decoded.job().varyings, varyings);
    decoded.job().validate_shader(&code).unwrap();
    assert!(
        Job {
            attributes: 2,
            ..job
        }
        .validate_shader(&code)
        .is_err()
    );
    assert!(
        Job {
            push: &[0; 6],
            ..job
        }
        .validate_shader(&code)
        .is_err()
    );
    assert!(
        Job {
            varyings: &varyings[..15],
            ..job
        }
        .validate_shader(&code)
        .is_err()
    );
    for (at, op) in [
        (0, AttributeAt(3)),
        (1, Push { dst: 4, word: 8 }),
        (2, Move { dst: 0, src: 1 }),
        (3, Viewport(1)),
        (4, Interpolate),
        (6, VaryingAddress(1)),
        (7, StoreVaryingN(3)),
        (8, VaryingAddress(0)),
        (9, StoreVaryingN(2)),
    ] {
        let mut bad = ops.clone();
        bad[at] = op;
        assert!(
            job.validate_shader(&program(&bad)).is_err(),
            "accepted {op:?}"
        );
    }
    for at in [0, 2, 13, 14, 15, code.len() - 113, code.len() - 1] {
        let mut bad = code.clone();
        bad[at] ^= 1;
        assert!(job.validate_shader(&bad).is_err(), "accepted byte {at}");
    }
    let stale = program(&[
        Push { dst: 0, word: 0 },
        VaryingAddress(0),
        StoreVaryingN(1),
        Move { dst: 0, src: 4 },
        VaryingAddress(1),
        StoreVaryingN(1),
    ]);
    let fields = [
        Varying {
            components: 1,
            ..FIELD
        },
        Varying {
            offset: 4,
            components: 1,
            ..FIELD
        },
    ];
    assert_eq!(
        Job {
            code_bytes: stale.len() as u64,
            varyings: &fields,
            ..job
        }
        .validate_shader(&stale),
        Err(Error::InvalidRegister)
    );
}

#[test]
fn stale_or_overlapping_ranges_and_wrapped_invocations_are_rejected() {
    let image = JOB.encode(BASE).unwrap();
    assert_eq!(JOB.validate(BASE, &image[..895]), Err(Error::Truncated));
    for at in [
        0, 28, 32, 36, 40, 64, 68, 80, 112, 120, 128, 136, 144, 152, 176, 192, 204, 208, 240, 260,
        320, 328, 336, 352, 384, 392, 400, 480, 484, 640,
    ] {
        let mut bad = image;
        bad[at] ^= 1;
        if at >= 16 {
            assert!(
                feedback::decode(BASE, 256, &bad).is_err(),
                "accepted field {at}"
            );
        }
    }
    for n in [0, 65536, u32::MAX] {
        assert_eq!(
            Job { vertices: n, ..JOB }.encode(BASE),
            Err(Error::InvalidExtent)
        );
    }
    Job {
        vertices: 65535,
        ..JOB
    }
    .encode(BASE)
    .unwrap();
    for (idx, next) in [
        (0, 0),
        (2, BASE),
        (2, BASE + 64),
        (2, CODE),
        (1, INPUT),
        (1, DST),
        (1, BASE + 900),
        (u16::MAX, BASE + 896),
    ] {
        assert!(JOB.encode_linked(BASE, idx, next).is_err());
    }
    for bad in [
        Job {
            attributes: 0,
            ..JOB
        },
        Job {
            attributes: 4,
            ..JOB
        },
        Job { input: BASE, ..JOB },
        Job { input: CODE, ..JOB },
        Job {
            input: INPUT + 16,
            ..JOB
        },
        Job {
            code: 0x03ff_fff0,
            ..JOB
        },
        Job {
            code_bytes: 143,
            ..JOB
        },
        Job {
            code_bytes: 257,
            ..JOB
        },
        Job {
            push: &[0; 65],
            ..JOB
        },
        Job {
            push: &[0; 3],
            ..JOB
        },
        Job {
            streams: &[],
            ..JOB
        },
        Job {
            streams: &[STREAM; 5],
            ..JOB
        },
        Job {
            varyings: &[],
            ..JOB
        },
        Job {
            varyings: &[FIELD; 17],
            ..JOB
        },
    ] {
        assert!(bad.encode(BASE).is_err(), "{bad:?}");
    }
    for s in [
        Stream {
            gpu: BASE + 892,
            ..STREAM
        },
        Stream {
            gpu: INPUT + 108,
            ..STREAM
        },
        Stream {
            gpu: CODE + 252,
            ..STREAM
        },
        Stream {
            gpu: 0xffff_ff94,
            ..STREAM
        },
        Stream {
            gpu: DST + 2,
            ..STREAM
        },
        Stream {
            bytes: 111,
            ..STREAM
        },
        Stream {
            stride: 0,
            ..STREAM
        },
        Stream {
            stride: 6,
            ..STREAM
        },
        Stream {
            stride: u32::MAX - 3,
            ..STREAM
        },
    ] {
        assert!(
            Job {
                streams: &[s],
                ..JOB
            }
            .encode(BASE)
            .is_err()
        );
    }
    for field in [
        Varying { buffer: 1, ..FIELD },
        Varying {
            components: 0,
            ..FIELD
        },
        Varying {
            components: 5,
            ..FIELD
        },
        Varying { offset: 2, ..FIELD },
        Varying { offset: 4, ..FIELD },
        Varying {
            offset: u32::MAX - 3,
            ..FIELD
        },
    ] {
        assert!(
            Job {
                varyings: &[field],
                ..JOB
            }
            .encode(BASE)
            .is_err()
        );
    }
    let second = Varying { buffer: 1, ..FIELD };
    assert_eq!(
        Job {
            streams: &[
                STREAM,
                Stream {
                    gpu: DST + 108,
                    ..STREAM
                }
            ],
            varyings: &[FIELD, second],
            ..JOB
        }
        .encode(BASE),
        Err(Error::Overlap)
    );
    Job {
        streams: &[
            STREAM,
            Stream {
                gpu: DST + 112,
                ..STREAM
            },
        ],
        varyings: &[FIELD, second],
        ..JOB
    }
    .encode(BASE)
    .unwrap();
    assert_eq!(
        Job {
            varyings: &[
                FIELD,
                Varying {
                    offset: 12,
                    components: 1,
                    ..FIELD
                }
            ],
            ..JOB
        }
        .encode(BASE),
        Err(Error::Overlap)
    );
}
