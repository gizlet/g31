//! Offline v7 load probes. Observe the staged result of LD_CVT and the
//! four masking instructions before any shader integer-to-float conversion.
use g31_bifrost::{
    isa::{FRAGMENT_ENTRY, GraphicsOp as Op, PREFETCH_PADDING, flat_shaders},
    texel::{Class, Format, Prepared, View},
    triangle::{Addresses, GEOMETRY_BYTES, Stages, Triangle},
};
mod decode {
    include!("texel_buffer/decode.rs");
    pub(super) fn single(code: u32, bytes: &[u8]) -> [u32; 4] {
        convert(code << 22 | 16 << 10, code, bytes)
    }
}

const BASE: Addresses = Addresses {
    geometry: 0x02000000,
    fragment: 0x03000000,
    code: 0x04000000,
    heap: 0x05000000,
    target: 0x06000000,
};
const DATA: u64 = 0x08000000;
const TABLE: u64 = 0x09000000;

// Rows follow the PIPE_FORMAT table in Mesa pan_format.c. Check the exact
// code, component count, and component width independently of Format.
const FORMATS: [(Format, Class, u32, usize, usize); 20] = [
    (Format::R8Sint, Class::Sint, 195, 1, 1),
    (Format::Rg8Sint, Class::Sint, 203, 2, 1),
    (Format::Rgba8Sint, Class::Sint, 219, 4, 1),
    (Format::R16Sint, Class::Sint, 196, 1, 2),
    (Format::Rg16Sint, Class::Sint, 204, 2, 2),
    (Format::Rgba16Sint, Class::Sint, 220, 4, 2),
    (Format::R32Sint, Class::Sint, 197, 1, 4),
    (Format::Rg32Sint, Class::Sint, 205, 2, 4),
    (Format::Rgb32Sint, Class::Sint, 213, 3, 4),
    (Format::Rgba32Sint, Class::Sint, 221, 4, 4),
    (Format::R8Uint, Class::Uint, 131, 1, 1),
    (Format::Rg8Uint, Class::Uint, 139, 2, 1),
    (Format::Rgba8Uint, Class::Uint, 155, 4, 1),
    (Format::R16Uint, Class::Uint, 132, 1, 2),
    (Format::Rg16Uint, Class::Uint, 140, 2, 2),
    (Format::Rgba16Uint, Class::Uint, 156, 4, 2),
    (Format::R32Uint, Class::Uint, 133, 1, 4),
    (Format::Rg32Uint, Class::Uint, 141, 2, 4),
    (Format::Rgb32Uint, Class::Uint, 149, 3, 4),
    (Format::Rgba32Uint, Class::Uint, 157, 4, 4),
];

fn prepare(format: Format, len: usize) -> Prepared {
    View {
        gpu: DATA,
        bytes: 2 << 20,
        offset: 64,
        size: len as u64,
        format,
    }
    .prepare(TABLE)
    .unwrap()
}

fn raw_shader() -> Vec<u8> {
    let mut code = flat_shaders()[..FRAGMENT_ENTRY].to_owned();
    // The final message exposes the raw staging words in the decoder.
    // This fixture is not a GL fragment shader or a hardware submission.
    let ops = [
        Op::Push { dst: 8, word: 0 },
        Op::TexelIndex(1),
        Op::TexelAddress,
        Op::TexelLoad,
        Op::TexelMask { lane: 0, limit: 1 },
        Op::TexelMask { lane: 1, limit: 1 },
        Op::TexelMask { lane: 2, limit: 1 },
        Op::TexelMask { lane: 3, limit: 1 },
        Op::AlphaTest,
        Op::BlendTarget(0),
    ];
    for (i, op) in ops.iter().enumerate() {
        code.extend_from_slice(&op.encode(ops.get(i + 1).copied()).unwrap());
    }
    code.resize(code.len() + PREFETCH_PADDING, 0);
    code
}

fn draw(code: &[u8], view: &Prepared, index: u32) -> [u8; GEOMETRY_BYTES] {
    let t = Triangle {
        size: [32; 2],
        stride: 128,
        points: [[-1., -1.], [0., -1.], [-1., 1.]],
        color: [0; 4],
        clear: [0; 4].into(),
    };
    let vp = [16f32, 16., 16., 16., 0.5, 0.5].map(f32::to_bits);
    let mut job = t
        .encode_linked(
            BASE,
            0x809,
            Stages {
                code,
                fragment_entry: FRAGMENT_ENTRY,
                vertex_push: &vp,
                fragment_push: &[index, view.texels()],
                varying: false,
            },
        )
        .unwrap()
        .geometry;
    view.bind(&mut job, BASE.geometry, 1).unwrap();
    view.validate(&job, BASE.geometry, 1, view.descriptor())
        .unwrap();
    job
}

fn expected(raw: u32, width: usize, class: Class) -> u32 {
    let mask = u32::MAX >> (32 - width * 8);
    let value = raw & mask;
    if class == Class::Sint && value > mask / 2 {
        value | !mask
    } else {
        value
    }
}

#[test]
fn all_integer_views_use_native_class_and_an_exact_unpadded_span() {
    for (format, class, code, channels, width) in FORMATS {
        let stride = channels * width;
        let view = prepare(format, 4 * stride + stride - 1);
        assert_eq!(format.class(), class);
        assert_eq!(format.stride() as usize, stride);
        assert_eq!(view.class(), class);
        assert_eq!(view.format(), format);
        assert_eq!(view.texels(), 4);
        assert_eq!(view.data(), (DATA + 64, (4 * stride) as u32));
        let table = view.descriptor();
        assert_eq!(decode::word(table, 8) as usize, stride);
        assert_eq!(decode::word(table, 12) as usize, 4 * stride);
        assert_eq!(
            decode::word(table, 32),
            code << 22 | if channels == 4 { 0 } else { 16 << 10 }
        );
        assert_eq!(&table[16..32], &[0; 16]);
        assert_eq!(decode::word(table, 36), 0);
        assert_eq!(prepare(format, 65537 * stride).texels(), 65536);
        let job = draw(&raw_shader(), &view, 1);
        let mut swapped = *table;
        // Signedness is bit 6 of the v7 format ID. A matching byte length
        // cannot justify changing that ID, the swizzle or the channel width.
        for bit in [28, 10, 22, 25] {
            swapped[32 + bit / 8] ^= 1 << (bit % 8);
            assert!(view.validate(&job, BASE.geometry, 1, &swapped).is_err());
            swapped = *table;
        }
    }
    for format in [
        Format::R8Unorm,
        Format::Rgba16Unorm,
        Format::Rg16Float,
        Format::Rgb32Float,
    ] {
        assert_eq!(format.class(), Class::Float);
    }
}

#[test]
fn sign_and_zero_extension_cover_each_byte_and_halfword_pattern() {
    for (width, code) in [(1usize, 131), (2, 132)] {
        for raw in 0u32..1 << (width * 8) {
            let bytes = raw.to_le_bytes();
            for (id, class) in [(code, Class::Uint), (code + 64, Class::Sint)] {
                assert_eq!(
                    decode::single(id, &bytes[..width]),
                    [expected(raw, width, class), 0, 0, 1]
                );
            }
        }
    }
}

#[test]
fn native_loads_keep_exact_integer_bits_missing_color_zero_and_alpha_one() {
    const N: usize = 16;
    let code = raw_shader();
    for (format, class, _, channels, width) in FORMATS {
        let sign = 1u32 << (width * 8 - 1);
        let patterns = [
            0u32,
            1,
            sign - 1,
            sign,
            sign + 1,
            u32::MAX,
            0x7f80_0000,
            0x7fc1_2345,
            0x0100_0001,
            0xfec1_8123,
            0x1234_5678,
            0x8000_0000,
            0x7fff_ffff,
            0x8000_0001,
            0x89ab_cdef,
            0xff01_0081,
        ];
        let stride = width * channels;
        let view = prepare(format, N * stride);
        let mut data = vec![0xa5; 64 + N * stride + 64];
        let mut colors = [[0u32, 0, 0, 1]; N];
        for (i, color) in colors.iter_mut().enumerate() {
            for (lane, dest) in color.iter_mut().take(channels).enumerate() {
                let raw = patterns[(i + 3 * lane) % N];
                let at = 64 + i * stride + lane * width;
                data[at..at + width].copy_from_slice(&raw.to_le_bytes()[..width]);
                *dest = expected(raw, width, class);
            }
        }
        let mem = decode::Memory {
            geometry: BASE.geometry,
            shader: (BASE.code, &code),
            descriptor: (TABLE, view.descriptor()),
            data: (DATA, &data),
        };
        for index in (0..N as u32).chain([N as u32, N as u32 + 1, 0x80000000, u32::MAX]) {
            let job = draw(&code, &view, index);
            let (out, read) = mem.run(&job);
            let want = colors.get(index as usize).copied().unwrap_or([0; 4]);
            assert_eq!(out, want, "{format:?} index {index:#x}");
            assert_eq!(
                read,
                64 + if (index as usize) < N {
                    index as usize * stride
                } else {
                    0
                }
            );
        }
    }
}
