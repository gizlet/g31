//! Independent full-image hashes from Arm astcenc 5.2.0 on AArch64.
//! LDR -> F16 and LDR_SRGB -> U8, both in RGBA order. The reference
//! uses all-NaN half texels for decoding errors. Map those texels only
//! to the LDR error color before hashing.
use g31_bifrost::texture::{BlockFormat::Astc, Format};
use g31_blocks::decode;

// Inputs are written in byte-stream order. Seeds come from generated
// gradients, channel ramps, bit changes and deterministic random data.
// They cover mixed endpoint modes, one through four partitions, trits,
// quints, two weight planes and signed delta endpoints.
const SEEDS: [u128; 10] = [
    0x4290138b_23090800_206c0020_27272727,
    0x5284e78d_73c41983_d5922967_2498f2ab,
    0x51b87da0_c4e57873_a5f6036c_bbf34e8d,
    0x42901389_23090800_206c0020_27272727,
    0x42f01632_02910040_1013883b_ffff0000,
    0x536858ba_8c49e419_6564d2f0_4a05007b,
    0x42f0010a_0020370e_08210001_ff55aa00,
    0x4210df81_f0036e21_8c470388_f1790b6f,
    0x012272ff_3be0c3f8_9d615dd3_243619a8,
    0x420000fe_01000000_00000000_27272727,
];

const INITIAL: u64 = 0xcbf29ce484222325;
fn digest(seed: u64, data: &[u8]) -> u64 {
    data.iter().fold(seed, |h, &byte| {
        (h ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

fn decode_image([width, height]: [u8; 2], size: [u32; 2], srgb: bool, src: &[u8]) -> Vec<u8> {
    let expected = if srgb {
        Format::Rgba8
    } else {
        Format::Rgba16Float
    };
    let len = size[0] as usize * size[1] as usize * if srgb { 4 } else { 8 };
    let mut guarded = vec![0xa5; len + 16];
    let target = decode(
        Astc { width, height },
        srgb,
        size,
        src,
        &mut guarded[8..8 + len],
    )
    .unwrap();
    assert_eq!(target, expected);
    assert_eq!(guarded[..8], [0xa5; 8]);
    assert_eq!(guarded[8 + len..], [0xa5; 8]);
    guarded[8..8 + len].to_vec()
}

fn hashes(dims: [u8; 2], blocks: impl Iterator<Item = u128> + Clone) -> [u64; 2] {
    [false, true].map(|srgb| {
        blocks.clone().fold(INITIAL, |seed, bits| {
            let pixels = decode_image(dims, dims.map(u32::from), srgb, &bits.to_be_bytes());
            digest(seed, &pixels)
        })
    })
}

#[test]
fn all_ldr_footprints_match_astcenc() {
    for (dims, expected) in [
        ([4, 4], [0xaa89e158c2791517, 0xecf620ec93a71d3e]),
        ([5, 4], [0xd85e36146514862a, 0xdb6451db0c0f3e3b]),
        ([5, 5], [0x829403640a4b5cb4, 0xfc77e6ff162f05d7]),
        ([6, 5], [0xe5e7bf24386aee52, 0x5d7db6e618e16a1a]),
        ([6, 6], [0xe654286aba5be305, 0x677fbaa8183daaa5]),
        ([8, 5], [0x8fac4eea3a4e0051, 0x1e3c813f2c38f348]),
        ([8, 6], [0xed22a6776c1258b6, 0x92f84c4e44925d06]),
        ([8, 8], [0x0e8f4a8678e8dd71, 0xa2d46c4a80519585]),
        ([10, 5], [0x556f992e5321ce9d, 0x19b9e92181c26ec7]),
        ([10, 6], [0x5822a63656fe004a, 0x92ebdcd255f1ca56]),
        ([10, 8], [0x4d314dee259c6d67, 0x89e7af102eb8ce05]),
        ([10, 10], [0x1b6e3a461e6cfeb3, 0xa8231143697c224a]),
        ([12, 10], [0x9ace6e9ee6b8f28f, 0x3d423ed868f27f28]),
        ([12, 12], [0x84ad173b4deb3c0a, 0xfa24efe595c2caa8]),
    ] {
        assert_eq!(hashes(dims, SEEDS.into_iter()), expected, "{dims:?}");
    }
}

#[test]
fn cropped_two_by_two_block_images_copy_each_edge_and_the_corner() {
    // astcenc decoded a single image of each size in one call.
    let source: Vec<u8> = SEEDS[..4].iter().flat_map(|v| v.to_be_bytes()).collect();
    for (dims, expected) in [
        ([4, 4], [0xcd1ff0179a37f1f4, 0x40c2e7036c51b51c]),
        ([5, 4], [0x10a43cc3fe26c575, 0xe0f2e0b71e140654]),
        ([8, 5], [0x0f787152dc3d1002, 0x019826184656c022]),
        ([10, 5], [0x7b2a2cc9cbce9b20, 0x532f2f886ed506a1]),
        ([10, 10], [0x0d92237af3821b75, 0xd8eff6c0a1ea0546]),
        ([12, 10], [0x00d21d5796aa3ad5, 0x7172caf289176b49]),
        ([12, 12], [0x1de8f4cdb3a6d650, 0x113de9b709abc170]),
    ] {
        let size = dims.map(|x| u32::from(x) + 1);
        let result =
            [false, true].map(|srgb| digest(INITIAL, &decode_image(dims, size, srgb, &source)));
        assert_eq!(result, expected, "{dims:?}");
    }
}

#[test]
fn malformed_and_valid_bit_changes_match_the_reference() {
    // Flip every bit in stream order, least significant bit first in
    // each byte. Some changes remain legal, others become error texels.
    let flips = SEEDS.into_iter().flat_map(|seed| {
        (0..128).map(move |i| {
            let mut b = seed.to_be_bytes();
            b[i / 8] ^= 1 << (i % 8);
            u128::from_be_bytes(b)
        })
    });
    assert_eq!(
        hashes([4, 4], flips),
        [0xfd901b4ac2c52778, 0x91a61ef22719d72f]
    );
    // Sweep every 11-bit block mode with the remaining 117 bits fixed.
    let modes = (0u16..2048).map(|i| {
        let mut b = SEEDS[1].to_be_bytes();
        b[0] = i as u8;
        b[1] = (b[1] & 0xf8) | (i >> 8) as u8;
        u128::from_be_bytes(b)
    });
    for (dims, expected) in [
        ([4, 4], [0x8341ae945c0ec638, 0x5493bec15c45a98d]),
        ([12, 10], [0x2051fc16503e19fd, 0xaeba16fc4707bb56]),
        ([12, 12], [0xaf5e37e40e1132d3, 0x573d129ffe877a80]),
    ] {
        assert_eq!(hashes(dims, modes.clone()), expected, "{dims:?}");
    }
}

#[test]
fn void_extents_preserve_half_subnormals_and_reject_bad_bounds() {
    let rgba = [1u16, 3, 0x8000, 0xfffe];
    let mut block = [0u8; 16];
    for (at, c) in rgba.into_iter().enumerate() {
        block[8 + at * 2..10 + at * 2].copy_from_slice(&c.to_le_bytes());
    }
    let finite = 0xdfcu64 | (1 << 12) | (19 << 25) | (17 << 38) | (24 << 51);
    for header in [0xffff_ffff_ffff_fdfc, finite] {
        block[..8].copy_from_slice(&header.to_le_bytes());
        let half = decode_image([4, 4], [1, 1], false, &block);
        assert_eq!(half, [0, 1, 0, 3, 0, 0x38, 0xff, 0x3b]);
        assert_eq!(decode_image([4, 4], [1, 1], true, &block), [0, 0, 128, 255]);
    }
    for bad in [
        finite | (1 << 9),
        finite & !(1 << 10),
        finite & !(1 << 11),
        0xdfc,
        0,
    ] {
        block[..8].copy_from_slice(&bad.to_le_bytes());
        assert_eq!(
            decode_image([4, 4], [1, 1], true, &block),
            [255, 0, 255, 255]
        );
        assert_eq!(
            decode_image([4, 4], [1, 1], false, &block),
            [0, 60, 0, 0, 0, 60, 0, 60]
        );
    }
}
