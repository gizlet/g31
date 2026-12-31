//! Independent physical word and register checks for v7 integer graphics
//! operations. The only cast in the byte-unpack fixture is after masking.
use g31_bifrost::{
    Error,
    isa::{Alu, Bitwise, FRAGMENT_ENTRY, GraphicsOp as Op, PREFETCH_PADDING, flat_shaders},
    texel::{Format, View},
    triangle::{Addresses, GEOMETRY_BYTES, Stages, Triangle},
};
#[path = "texel_buffer/decode.rs"]
mod decode;
use Bitwise::{And, Or, Shl, Shr, Xor};

const GPU: Addresses = Addresses {
    geometry: 0x02000000,
    fragment: 0x03000000,
    code: 0x04000000,
    heap: 0x05000000,
    target: 0x06000000,
};
const SOURCE: u64 = 0x08000000;
const TABLE: u64 = 0x09000000;
const BITS: [Bitwise; 5] = [Shl, Shr, And, Or, Xor];
const PATTERNS: [u32; 10] = [
    0,
    1,
    0xff,
    0x00ff_00aa,
    0x0100_0001,
    0x8000_0000,
    0x7fff_ffff,
    0x89ab_cdef,
    0xff00_aa55,
    u32::MAX,
];

fn binary(kind: usize, dst: u8, left: u8, right: u8) -> Op {
    match kind {
        0..=4 => Op::Arithmetic {
            dst,
            op: Alu::Bitwise {
                left,
                right,
                op: BITS[kind],
            },
        },
        5 => Op::Arithmetic {
            dst,
            op: Alu::Add(left, right),
        },
        6 => Op::Arithmetic {
            dst,
            op: Alu::Sub(left, right),
        },
        7 => Op::Arithmetic {
            dst,
            op: Alu::Mul(left, right),
        },
        _ => unreachable!(),
    }
}

#[test]
fn every_register_order_and_alias_uses_the_correct_ports_and_instruction() {
    for kind in 0..8 {
        for left in 0..16u8 {
            for right in 0..16u8 {
                for dst in 0..16u8 {
                    let op = binary(kind, dst, left, right);
                    let bytes = u128::from_le_bytes(op.encode(Some(Op::AlphaTest)).unwrap());
                    let field = |start: u32, n: u32| ((bytes >> start) & ((1 << n) - 1)) as u32;
                    assert_eq!(field(8, 8), 0);
                    assert_eq!(field(16, 6), u32::from(dst));
                    assert_eq!(field(22, 6), u32::from(dst));
                    let duplicate = left == right;
                    let add = matches!(kind, 5 | 6);
                    assert_eq!(
                        field(if duplicate { 35 } else { 39 }, 4),
                        if add { 13 } else { 9 }
                    );
                    let ports = [field(28, 5), field(33, 6)];
                    assert_eq!(ports[0], u32::from(left.min(right)));
                    if !duplicate {
                        assert_eq!(ports[1], u32::from(left.max(right)));
                    }
                    let fma = field(43, 23);
                    let other = field(66, 17) | (field(0, 3) << 17);
                    let alu = if add {
                        assert_eq!(fma, 0x701963);
                        other
                    } else {
                        assert_eq!(other, 0x3d964);
                        fma
                    };
                    let base = [
                        0x317000, 0x307000, 0x319000, 0x317000, 0x325000, 0xbc600, 0xbd600,
                        0x73c0c0,
                    ][kind];
                    let shift = kind < 2;
                    assert_eq!(alu & if kind < 5 { !511 } else { !63 }, base);
                    if kind < 5 {
                        assert_eq!((alu >> if shift { 3 } else { 6 }) & 7, 3);
                    }
                    assert_eq!(ports[(alu & 7) as usize], u32::from(left));
                    assert_eq!(
                        ports[((alu >> if shift { 6 } else { 3 }) & 7) as usize],
                        u32::from(right)
                    );
                }
            }
        }
        for bad in [16, 31, 63, 255] {
            for (dst, left, right) in [(bad, 0, 1), (0, bad, 1), (0, 1, bad)] {
                assert_eq!(
                    binary(kind, dst, left, right).encode(Some(Op::AlphaTest)),
                    Err(Error::InvalidRegister)
                );
            }
        }
    }
}

fn shader(ops: &[Op]) -> Vec<u8> {
    let mut code = flat_shaders()[..FRAGMENT_ENTRY].to_vec();
    for (i, op) in ops.iter().enumerate() {
        code.extend_from_slice(&op.encode(ops.get(i + 1).copied()).unwrap());
    }
    code.resize(code.len() + PREFETCH_PADDING, 0);
    code
}

fn draw(code: &[u8], fragment_push: &[u32]) -> [u8; GEOMETRY_BYTES] {
    let t = Triangle {
        size: [32; 2],
        stride: 128,
        points: [[-1., -1.], [0., -1.], [-1., 1.]],
        color: [0; 4],
        clear: [0; 4].into(),
    };
    let vertex_push = [16f32, 16., 16., 16., 0.5, 0.5].map(f32::to_bits);
    t.encode_linked(
        GPU,
        0x809,
        Stages {
            code,
            fragment_entry: FRAGMENT_ENTRY,
            vertex_push: &vertex_push,
            fragment_push,
            varying: false,
        },
    )
    .unwrap()
    .geometry
}

#[test]
fn register_shift_counts_and_wrapping_operations_survive_in_place_updates() {
    for kind in 0..8 {
        for (left, right, dst) in [(15, 4, 15), (2, 13, 13), (10, 8, 9)] {
            let code = shader(&[
                Op::Push { dst: left, word: 0 },
                Op::Push {
                    dst: right,
                    word: 1,
                },
                binary(kind, dst, left, right),
                Op::Move { dst: 0, src: dst },
                Op::Move { dst: 1, src: 0 },
                Op::Move { dst: 2, src: 0 },
                Op::Move { dst: 3, src: 0 },
                Op::AlphaTest,
                Op::BlendTarget(0),
            ]);
            for x in PATTERNS {
                for i in 0..32u32 {
                    let y = if kind < 2 {
                        i
                    } else {
                        0x9e37_79b9u32.wrapping_mul(i)
                    };
                    let want = match kind {
                        0 => x << y,
                        1 => x >> y,
                        2 => x & y,
                        3 => x | y,
                        4 => x ^ y,
                        5 => x.wrapping_add(y),
                        6 => x.wrapping_sub(y),
                        7 => x.wrapping_mul(y),
                        _ => unreachable!(),
                    };
                    let job = draw(&code, &[x, y]);
                    let mem = decode::Memory {
                        geometry: GPU.geometry,
                        shader: (GPU.code, &code),
                        descriptor: (0, &[]),
                        data: (0, &[]),
                    };
                    assert_eq!(
                        mem.execute(&job),
                        ([want; 4], None),
                        "kind {kind} x={x:#x} y={y:#x}"
                    );
                }
            }
        }
    }
}

#[test]
fn unpacks_all_four_bytes_of_uint_texels_before_the_first_cast() {
    let view = View {
        gpu: SOURCE,
        bytes: 4096,
        offset: 64,
        size: (PATTERNS.len() * 4) as u64,
        format: Format::R32Uint,
    }
    .prepare(TABLE)
    .unwrap();
    let mut pixels = vec![0xa5; 64];
    pixels.extend_from_slice(PATTERNS.map(u32::to_le_bytes).as_flattened());
    let mut ops = vec![
        Op::Push { dst: 8, word: 0 },
        Op::TexelIndex(1),
        Op::TexelAddress,
        Op::TexelLoad,
        Op::TexelMask { lane: 0, limit: 1 },
        Op::TexelMask { lane: 1, limit: 1 },
        Op::TexelMask { lane: 2, limit: 1 },
        Op::TexelMask { lane: 3, limit: 1 },
        Op::Move { dst: 8, src: 0 },
        Op::Push { dst: 9, word: 2 },
    ];
    for lane in 0..4 {
        ops.extend([
            Op::Push {
                dst: 10,
                word: 3 + lane,
            },
            Op::Arithmetic {
                dst: 11,
                op: Alu::Bitwise {
                    left: 8,
                    right: 10,
                    op: Shr,
                },
            },
            Op::Arithmetic {
                dst: 11,
                op: Alu::Bitwise {
                    left: 11,
                    right: 9,
                    op: And,
                },
            },
            Op::Arithmetic {
                dst: lane,
                op: Alu::IntegerToFloat {
                    src: 11,
                    signed: false,
                },
            },
        ]);
    }
    ops.extend([Op::AlphaTest, Op::BlendTarget(0)]);
    let code = shader(&ops);
    for index in (0..=PATTERNS.len() as u32).chain([0x80000000, u32::MAX]) {
        let mut job = draw(&code, &[index, view.texels(), 255, 0, 8, 16, 24, 0]);
        view.bind(&mut job, GPU.geometry, 1).unwrap();
        view.validate(&job, GPU.geometry, 1, view.descriptor())
            .unwrap();
        let mem = decode::Memory {
            geometry: GPU.geometry,
            shader: (GPU.code, &code),
            descriptor: (TABLE, view.descriptor()),
            data: (SOURCE, &pixels),
        };
        let (out, address) = mem.run(&job);
        let expected = PATTERNS.get(index as usize).copied().unwrap_or(0);
        assert_eq!(
            out.map(f32::from_bits),
            expected.to_le_bytes().map(f32::from)
        );
        assert_eq!(
            address,
            64 + if index < view.texels() {
                index as usize * 4
            } else {
                0
            }
        );
    }
}

// The public scalar compiler shares the physical ALU with graphics.
// It validates every node even when another node is selected for output.
#[test]
fn scalar_inputs_are_typed_and_shift_counts_are_checked_after_folding() {
    use g31_compiler::{
        Error,
        Expr::{Bitwise as Bits, IAdd, Input, IntegerToFloat, Literal},
        Type::{F32, U32},
        compile, compile_indexed,
    };
    for build in [compile, compile_indexed] {
        for op in [Shl, Shr, Bitwise::AShr] {
            for count in [
                Literal(U32, 32),
                Literal(U32, 255),
                Literal(U32, 256),
                Literal(U32, u32::MAX),
                Input(U32, 1),
            ] {
                for output in [0, 2] {
                    assert!(matches!(
                        build(&[Input(U32, 0), count, Bits(op, 0, 1)], output),
                        Err(Error::InvalidShift { node: 2 })
                    ));
                }
            }
            let chain = |n| {
                [
                    Input(U32, 0),
                    Literal(U32, 15),
                    Literal(U32, n),
                    IAdd(1, 2),
                    Bits(op, 0, 3),
                    IntegerToFloat {
                        input: 4,
                        signed: false,
                    },
                ]
            };
            assert_eq!(build(&chain(16), 5).unwrap().stats().output, F32);
            assert!(matches!(
                build(&chain(17), 5),
                Err(Error::InvalidShift { node: 4 })
            ));
        }
        for signed in [true, false] {
            let cast = IntegerToFloat { input: 0, signed };
            assert!(matches!(
                build(&[Input(F32, 0), cast], 1),
                Err(Error::TypeMismatch { node: 1 })
            ));
            assert!(matches!(
                build(&[cast], 0),
                Err(Error::InvalidReference {
                    node: 0,
                    reference: 0
                })
            ));
            assert!(matches!(
                build(
                    &[Input(U32, 0), cast, IntegerToFloat { input: 1, signed }],
                    2
                ),
                Err(Error::TypeMismatch { node: 2 })
            ));
        }
        for op in BITS {
            assert!(matches!(
                build(&[Input(F32, 0), Literal(U32, 1), Bits(op, 0, 1)], 2),
                Err(Error::TypeMismatch { node: 2 })
            ));
        }
    }
}
