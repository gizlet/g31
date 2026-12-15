use g31_bifrost::{Error, JobHeader, JobType, triangle::*};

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
    clear: [9, 19, 27, 255],
};
fn wd(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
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
        (544, 0x0700ffff),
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
