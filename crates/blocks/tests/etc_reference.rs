//! Synthetic 4×4 blocks with independent sample results from AArch64
//! Mesa 25.0.7 llvmpipe (LLVM 19.1.7). Inputs were sampled at texel
//! centers with GL_NEAREST and read back from a linear RGBA8 attachment.
//! The signed shader mapped the vector to [0,1] with x * 0.5 + 0.5.
//!
//! Each input is written in byte-stream order. Each row below is one
//! texture row from x=0 to x=3 in RRGGBBAA order, starting at y=0.
//! Reference colors are fixed observations, independent of this crate.
use g31_bifrost::texture::{
    BlockFormat::{self, *},
    Format,
};
use g31_blocks::decode;

type Tile = (u128, [u32; 16]);

#[rustfmt::skip]
const CASES:&[(BlockFormat,bool,&[Tile])]=&[
    (Etc2Rgb8, false, &[
        (0x4567ab3d_a45d5b15, [ // individual
            0x335599ff, 0x335599ff, 0x5577bbff, 0x5577bbff,
            0x496bafff, 0x496bafff, 0x5577bbff, 0x3f61a5ff,
            0x000004ff, 0x26488cff, 0x26488cff, 0xffffffff,
            0x26488cff, 0x84a6eaff, 0xffffffff, 0x26488cff,
        ]),
        (0xed3ec0de_8de214da, [ // differential
            0xff5ae7ff, 0xffa3ffff, 0xa70097ff, 0xffe0ffff,
            0x85005cff, 0xce18a5ff, 0xff58f5ff, 0xff58f5ff,
            0xff5ae7ff, 0x85005cff, 0x1f000fff, 0xff58f5ff,
            0xffa3ffff, 0x85005cff, 0xa70097ff, 0xa70097ff,
        ]),
        (0x06c9ff4a_548afa49, [ // T
            0xffff5bff, 0x22cc99ff, 0x22cc99ff, 0xe8e82dff,
            0xffff44ff, 0x22cc99ff, 0xffff5bff, 0xffff5bff,
            0x22cc99ff, 0xffff5bff, 0xffff44ff, 0xe8e82dff,
            0xe8e82dff, 0xffff44ff, 0xffff5bff, 0xffff5bff,
        ]),
        (0xcffa1c52_d652ef87, [ // H
            0x93f9c6ff, 0x398eb0ff, 0x93f9c6ff, 0x398eb0ff,
            0x2d82a4ff, 0x9fffd2ff, 0x2d82a4ff, 0x93f9c6ff,
            0x93f9c6ff, 0x398eb0ff, 0x2d82a4ff, 0x2d82a4ff,
            0x9fffd2ff, 0x93f9c6ff, 0x93f9c6ff, 0x2d82a4ff,
        ]),
        (0x386c1cbe_233b39ce, [ // planar
            0x716c65ff, 0x735a73ff, 0x754782ff, 0x773590ff,
            0x6e855aff, 0x707268ff, 0x726076ff, 0x744d85ff,
            0x6b9e4fff, 0x6d8b5dff, 0x6f796bff, 0x716679ff,
            0x68b643ff, 0x6aa452ff, 0x6c9160ff, 0x6e7f6eff,
        ]),
    ]),
    (Etc2Rgb8, true, &[
        (0x05e67446_57a6e129, [ // T
            0x391414ff, 0x01da22ff, 0x260a0aff, 0x2f0f0fff,
            0x2f0f0fff, 0x260a0aff, 0x2f0f0fff, 0x391414ff,
            0x2f0f0fff, 0x01da22ff, 0x2f0f0fff, 0x260a0aff,
            0x391414ff, 0x2f0f0fff, 0x01da22ff, 0x391414ff,
        ]),
        (0x83a9fb5a_4afd0567, [ // planar
            0x0065f6ff, 0x0848b6ff, 0x1b3280ff, 0x3e1f56ff,
            0x0640c6ff, 0x182b8dff, 0x3a1a60ff, 0x6c0e3cff,
            0x16259bff, 0x36166aff, 0x660b45ff, 0xab0428ff,
            0x331276ff, 0x61084eff, 0xa4032eff, 0xfa0018ff,
        ]),
    ]),
    (Etc2Rgb8A1, false, &[
        (0xee73c222_9497a82f, [ // differential
            0xde62b5ff, 0xea6ec1ff, 0xe08ed8ff, 0xdc8ad4ff,
            0xde62b5ff, 0xff84d7ff, 0xe08ed8ff, 0xe694deff,
            0xde62b5ff, 0xf478cbff, 0xdc8ad4ff, 0xe08ed8ff,
            0xff84d7ff, 0xea6ec1ff, 0xe694deff, 0xd684ceff,
        ]),
        (0x79d49b2c_996bd9fa, [ // punch-through differential
            0x00000000, 0x8ce7adff, 0x5a8b8bff, 0x5a8b8bff,
            0x6ac58bff, 0x6ac58bff, 0x84b5b5ff, 0x84b5b5ff,
            0x7bd69cff, 0x6ac58bff, 0x84b5b5ff, 0xaedfdfff,
            0x6ac58bff, 0x8ce7adff, 0x5a8b8bff, 0x5a8b8bff,
        ]),
        (0x14eec6e9_3e557c57, [ // punch-through T
            0xac46ceff, 0xac46ceff, 0x88eeeeff, 0xac46ceff,
            0xec86ffff, 0x88eeeeff, 0x00000000, 0xac46ceff,
            0xac46ceff, 0xac46ceff, 0xac46ceff, 0xec86ffff,
            0x88eeeeff, 0x88eeeeff, 0xac46ceff, 0x88eeeeff,
        ]),
        (0xbafb296d_a073ff33, [ // punch-through H
            0x15009dff, 0x15009dff, 0x3715aeff, 0x3715aeff,
            0x15009dff, 0x15009dff, 0x3715aeff, 0x15009dff,
            0xb795ffff, 0x00000000, 0x3715aeff, 0x3715aeff,
            0xb795ffff, 0xb795ffff, 0x3715aeff, 0x15009dff,
        ]),
        (0x4e911543_6da2f3a9, [ // planar
            0x9e10cbff, 0x9827cdff, 0x923ecfff, 0x8c55d1ff,
            0x8e33c2ff, 0x884ac4ff, 0x8261c6ff, 0x7c78c8ff,
            0x7e57b9ff, 0x786ebbff, 0x7285bdff, 0x6c9cbfff,
            0x6d7aafff, 0x6791b1ff, 0x61a8b3ff, 0x5bbfb5ff,
        ]),
    ]),
    (Etc2Rgb8A1, true, &[
        (0xa44fa461_10b01dea, [ // punch-through differential
            0x601260ff, 0x00000000, 0x9f2d9fff, 0x330433ff,
            0x9f2d9fff, 0x330433ff, 0x601260ff, 0x601260ff,
            0x3b0e3bff, 0x431243ff, 0x431243ff, 0x3b0e3bff,
            0x431243ff, 0x340b34ff, 0x431243ff, 0x3b0e3bff,
        ]),
        (0xf1fb11fd_0c34cd55, [ // punch-through H
            0x6c006cff, 0x000085ff, 0x6c006cff, 0xff2cffff,
            0xff2cffff, 0x00000000, 0xff2cffff, 0xff2cffff,
            0x000085ff, 0x6c006cff, 0x000085ff, 0x6c006cff,
            0xff2cffff, 0xff2cffff, 0x000085ff, 0x6c006cff,
        ]),
    ]),
    (Etc2Rgba8, false, &[
        (0x4a0e94c4_f88d1424_71e9ed74_b5a81a78, [ // individual
            0x84fbfb4a, 0xa1ffff4a, 0x0081c54a, 0x00498d4a,
            0x84fbfb4a, 0x4dc4c44a, 0x61e9ff4a, 0x0081c54a,
            0x84fbfb4a, 0xa1ffff4a, 0x0081c54a, 0x29b1f54a,
            0x4dc4c44a, 0x6ae1e14a, 0x61e9ff4a, 0x0081c54a,
        ]),
        (0xe418f8ba_699b52bf_0fae8643_0160731c, [ // differential
            0x11b68ded, 0x25caa1e9, 0x009067e5, 0x25caa1de,
            0x11b68deb, 0x00a47bde, 0x25caa1eb, 0x25caa1dc,
            0x08a47bde, 0x009a71e9, 0x029e75eb, 0x08a47bed,
            0x08a47bda, 0x029e75de, 0x029e75e9, 0x029e75ed,
        ]),
        (0x96ada5c6_10e4f13b_058524b7_67d0e47b, [ // T
            0x3254cba0, 0x1234ab32, 0x2244bbf0, 0x1188558c,
            0x3254cb82, 0x3254cb8c, 0x2244bb82, 0x1234ab96,
            0x11885532, 0x1234ab78, 0x1234ab82, 0x1234abf0,
            0x3254cb96, 0x2244bb8c, 0x118855f0, 0x3254cb32,
        ]),
        (0xa2f6111c_840a9a41_3f0cf677_724e7825, [ // H
            0x4ec57066, 0xa0ffc2ff, 0xa0ffc266, 0xc5a3c5fc,
            0xfff5ffcf, 0x4ec5702a, 0xfff5ff2a, 0xc5a3c539,
            0xc5a3c52a, 0xfff5ff66, 0xa0ffc2fc, 0xc5a3c566,
            0xfff5ff39, 0xa0ffc2cf, 0x4ec57039, 0xa0ffc239,
        ]),
        (0x40aba17f_0bb35a14_c19014d2_29e96fe7, [ // planar
            0x82914568, 0x8a77729a, 0x925d9e68, 0x9a42cb68,
            0x6d8c5b2c, 0x7572884a, 0x7d58b44a, 0x853ee12c,
            0x57887200, 0x5f6d9e0e, 0x6753cb7c, 0x6f39f700,
            0x4283889a, 0x4a69b400, 0x524ee168, 0x5a34ff4a,
        ]),
    ]),
    (Etc2Rgba8, true, &[
        (0x9f6b05cc_a6ee0ce6_f5646f62_cd7cd352, [ // differential
            0xff2a3093, 0x9b0a0ec3, 0xab0b1bd5, 0xca1226c3,
            0xff444d81, 0xd2181d75, 0xca122663, 0xbe0f2163,
            0xd2181d63, 0x9b0a0ea5, 0xb60d1fa5, 0xab0b1ba5,
            0xd2181da5, 0xff2a30c3, 0xb60d1f93, 0xab0b1bc3,
        ]),
        (0x4c5c7f86_32c5a3a0_fa532db3_858c156b, [ // T
            0x05c4881a, 0xda17081a, 0x03ad766a, 0x05c48838,
            0x05c48879, 0x05c4883d, 0xda170838, 0xda17086a,
            0x04b87f79, 0x05c4886a, 0x03ad761a, 0xda170856,
            0x03ad763d, 0x04b87f29, 0xda170829, 0x04b87f3d,
        ]),
    ]),
    (EacR11, false, &[
        (0x7c00aaa8_c57f8a95, [ // zero multiplier
            0x7d0000ff, 0x7c0000ff, 0x7a0000ff, 0x7d0000ff,
            0x7b0000ff, 0x7a0000ff, 0x7e0000ff, 0x7b0000ff,
            0x7d0000ff, 0x7c0000ff, 0x7e0000ff, 0x7b0000ff,
            0x7b0000ff, 0x7d0000ff, 0x7c0000ff, 0x7d0000ff,
        ]),
        (0x7af24525_091af173, [ // multiplier 15
            0x020000ff, 0x020000ff, 0x5c0000ff, 0x5c0000ff,
            0x2f0000ff, 0x890000ff, 0xe30000ff, 0xb60000ff,
            0x020000ff, 0x2f0000ff, 0xb60000ff, 0xe30000ff,
            0x020000ff, 0x2f0000ff, 0xff0000ff, 0x000000ff,
        ]),
    ]),
    (EacR11Snorm, false, &[
        (0x3300a8d7_cf30d546, [ // zero multiplier
            0xb38080ff, 0xb08080ff, 0xb28080ff, 0xb18080ff,
            0xb18080ff, 0xb48080ff, 0xb38080ff, 0xb38080ff,
            0xb28080ff, 0xb28080ff, 0xb28080ff, 0xb28080ff,
            0xb38080ff, 0xb48080ff, 0xb38080ff, 0xb38080ff,
        ]),
        (0x42fd4bd1_1321e3e6, [ // multiplier 15
            0x948080ff, 0xb28080ff, 0xa38080ff, 0xa38080ff,
            0x948080ff, 0xc18080ff, 0xb28080ff, 0xff8080ff,
            0xff8080ff, 0x948080ff, 0x2c8080ff, 0xc18080ff,
            0xd08080ff, 0x2c8080ff, 0xdf8080ff, 0xdf8080ff,
        ]),
    ]),
    (EacRg11, false, &[
        (0xdc061cbc_217e47a9_8d0241f5_11a831ef, [ // zero multiplier
            0xdb8c00ff, 0xdd8c00ff, 0xda8e00ff, 0xda8d00ff,
            0xdd8d00ff, 0xdb8d00ff, 0xdd8c00ff, 0xdd8f00ff,
            0xdb8b00ff, 0xdc8c00ff, 0xdc8d00ff, 0xdc8e00ff,
            0xda8f00ff, 0xdb8c00ff, 0xdc8b00ff, 0xdb8f00ff,
        ]),
        (0x3f1ef580_c6af6978_9b182914_f63a7c13, [ // multiplier 1
            0x479500ff, 0x3b9300ff, 0x449500ff, 0x42a200ff,
            0x449300ff, 0x369100ff, 0x36a200ff, 0x449900ff,
            0x369300ff, 0x3ba200ff, 0x469c00ff, 0x479300ff,
            0x3b9500ff, 0x46a200ff, 0x46a400ff, 0x3b9100ff,
        ]),
        (0xb8f18073_1b11249a_acf33c58_b12c43fa, [ // multiplier 15
            0xd67000ff, 0x4fbb00ff, 0x8b7000ff, 0x227000ff,
            0x8bff00ff, 0xd65200ff, 0xd60000ff, 0x22ff00ff,
            0x8b8e00ff, 0x00f700ff, 0x228e00ff, 0x00ff00ff,
            0xffd900ff, 0x007000ff, 0x22bb00ff, 0x225200ff,
        ]),
    ]),
    (EacRg11Snorm, false, &[
        (0x1e0091ae_58a6a82a_a400cabf_fec61efe, [ // zero multiplier
            0x9e2580ff, 0x9f2680ff, 0x9e2580ff, 0x9e2680ff,
            0x9e2380ff, 0x9d2680ff, 0x9d2380ff, 0x9d2280ff,
            0x9c2480ff, 0x9c2680ff, 0x9e2480ff, 0x9e2680ff,
            0x9c2280ff, 0x9d2580ff, 0x9c2380ff, 0x9c2580ff,
        ]),
        (0x17f7f336_814ea15c_c2fcdd84_28bfec2d, [ // multiplier 15
            0xff9b80ff, 0x000080ff, 0x1f6f80ff, 0x6a9b80ff,
            0xb4c880ff, 0x1f1580ff, 0x00c880ff, 0xd21580ff,
            0xff0080ff, 0x6a6f80ff, 0xd2c880ff, 0x006f80ff,
            0x001580ff, 0x4c1580ff, 0x1f9b80ff, 0xb46f80ff,
        ]),
        (0xbc291b0b_eab38f3b_0e5daa89_c84467ce, [ // mixed multipliers
            0x389280ff, 0x448d80ff, 0x447f80ff, 0x4e5c80ff,
            0x4a7f80ff, 0x4eba80ff, 0x3e8380ff, 0x3eba80ff,
            0x4a9280ff, 0x448380ff, 0x4e8880ff, 0x4e8380ff,
            0x388880ff, 0x2c8880ff, 0x389780ff, 0x289780ff,
        ]),
    ]),
    (Bc4, false, &[
        (0x04e61255_1a7bfa3a, [ // five-step endpoints
            0x310000ff, 0x310000ff, 0x8b0000ff, 0x310000ff,
            0xb80000ff, 0x8b0000ff, 0x000000ff, 0x040000ff,
            0x5e0000ff, 0xff0000ff, 0xe60000ff, 0xb80000ff,
            0xff0000ff, 0xb80000ff, 0x000000ff, 0xe60000ff,
        ]),
        (0x7b19acad_5a7c3388, [ // seven-step endpoints
            0x510000ff, 0x430000ff, 0x350000ff, 0x350000ff,
            0x6d0000ff, 0x430000ff, 0x350000ff, 0x6d0000ff,
            0x510000ff, 0x270000ff, 0x430000ff, 0x190000ff,
            0x5f0000ff, 0x7b0000ff, 0x6d0000ff, 0x510000ff,
        ]),
    ]),
    (Bc4Snorm, false, &[
        (0xdb589965_f798eb72, [ // five-step endpoints
            0xd88080ff, 0x8c8080ff, 0x008080ff, 0x728080ff,
            0x008080ff, 0x008080ff, 0xbe8080ff, 0xff8080ff,
            0x5a8080ff, 0x8c8080ff, 0x008080ff, 0xbe8080ff,
            0x008080ff, 0xbe8080ff, 0xa58080ff, 0x8c8080ff,
        ]),
        (0x37dcee7a_435b6874, [ // seven-step endpoints
            0x758080ff, 0x838080ff, 0x9d8080ff, 0x838080ff,
            0x688080ff, 0x758080ff, 0xb78080ff, 0xaa8080ff,
            0x9d8080ff, 0x9d8080ff, 0x5b8080ff, 0x908080ff,
            0x758080ff, 0xb78080ff, 0x838080ff, 0x9d8080ff,
        ]),
    ]),
    (Bc5, false, &[
        (0x6fe6bfe9_f6ebee30_3c4af37c_473c489c, [ // five-step endpoints
            0xff4100ff, 0xff0000ff, 0x004100ff, 0xb60000ff,
            0x00ff00ff, 0xcd0000ff, 0xcd4a00ff, 0xff3e00ff,
            0x9e4400ff, 0xcdff00ff, 0x9e3c00ff, 0xff4400ff,
            0x004400ff, 0xe63c00ff, 0xb6ff00ff, 0xe64400ff,
        ]),
        (0xa3594e31_4c5b280e_d985c7f5_0f069b07, [ // seven-step endpoints
            0x6e9100ff, 0x59d900ff, 0x799100ff, 0xa3cd00ff,
            0x8e9100ff, 0xa39100ff, 0x8ec100ff, 0x98d900ff,
            0x8e9d00ff, 0x8ed900ff, 0x59b500ff, 0x83a900ff,
            0x988500ff, 0x839100ff, 0x8e8500ff, 0xa3d900ff,
        ]),
        (0xfafa63d5_db8a4f22_7979a6f0_fb194132, [ // equal endpoints
            0xfa0000ff, 0xfa7900ff, 0xfa7900ff, 0xfa7900ff,
            0xfaff00ff, 0xffff00ff, 0x000000ff, 0x00ff00ff,
            0xfa7900ff, 0xfa7900ff, 0x007900ff, 0xff7900ff,
            0xfa7900ff, 0xfa7900ff, 0xfa7900ff, 0xfa7900ff,
        ]),
    ]),
    (Bc5Snorm, false, &[
        (0xfb62c4e3_3461affc_e0fbc6e7_b47f1086, [ // five-step endpoints
            0xb80080ff, 0x7a5f80ff, 0xffff80ff, 0xe26980ff,
            0x000080ff, 0xe27a80ff, 0xcd7480ff, 0xe27480ff,
            0xe2ff80ff, 0xb8ff80ff, 0xcd7a80ff, 0xff5f80ff,
            0x8f7a80ff, 0xe26f80ff, 0xff7a80ff, 0xff6f80ff,
        ]),
        (0x75854865_b2f946b9_78e8c3b8_c337639c, [ // seven-step endpoints
            0xf5cf80ff, 0x04f880ff, 0x6ccf80ff, 0xd3ba80ff,
            0x49cf80ff, 0x8e7c80ff, 0x8ef880ff, 0x6c9180ff,
            0x047c80ff, 0x279180ff, 0xb1ba80ff, 0xb16780ff,
            0x8e9180ff, 0xd3f880ff, 0x497c80ff, 0x6cba80ff,
        ]),
        (0x4d4db375_f73aba08_9e9ecc6b_83baa1ea, [ // equal endpoints
            0xcd1d80ff, 0x001d80ff, 0x00ff80ff, 0xcd1d80ff,
            0xff0080ff, 0x000080ff, 0xcd1d80ff, 0xff1d80ff,
            0xcd1d80ff, 0xffff80ff, 0xcd0080ff, 0xcd1d80ff,
            0xcd1d80ff, 0xcd1d80ff, 0xcd1d80ff, 0xcdff80ff,
        ]),
    ]),
];

fn storage(format: BlockFormat) -> Format {
    match format {
        Bc4 | EacR11 => Format::R16Unorm,
        Bc4Snorm | EacR11Snorm => Format::R16Snorm,
        Bc5 | EacRg11 => Format::Rg16Unorm,
        Bc5Snorm | EacRg11Snorm => Format::Rg16Snorm,
        Etc2Rgb8 | Etc2Rgb8A1 | Etc2Rgba8 => Format::Rgba8,
        _ => unreachable!(),
    }
}

fn sample(format: Format, srgb: bool, bytes: &[u8]) -> [u8; 4] {
    let mut lanes = [0., 0., 0., 1.];
    if format == Format::Rgba8 {
        for (dst, &byte) in lanes.iter_mut().zip(bytes) {
            *dst = f64::from(byte) / 255.;
        }
        if srgb {
            for x in &mut lanes[..3] {
                *x = if *x <= 0.04045 {
                    *x / 12.92
                } else {
                    ((*x + 0.055) / 1.055).powf(2.4)
                };
            }
        }
    } else {
        let signed = matches!(format, Format::R16Snorm | Format::Rg16Snorm);
        for (dst, &word) in lanes.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *dst = if signed {
                (f64::from(i16::from_le_bytes(word)) / 32767.).max(-1.)
            } else {
                f64::from(u16::from_le_bytes(word)) / 65535.
            };
        }
        if signed {
            lanes = lanes.map(|x| x * 0.5 + 0.5);
        }
    }
    lanes.map(|x| (x * 255.).round() as u8)
}

fn check(format: BlockFormat, srgb: bool, cases: &[Tile], first: usize, w: usize, h: usize) {
    let target = storage(format);
    let count = format.block_bytes() as usize;
    let pixel = target.block_bytes() as usize;
    let cols = w.div_ceil(4);
    let tile = |i: usize| cases[(first + i) % cases.len()];
    let mut src = vec![0x71; 3];
    for i in 0..cols * h.div_ceil(4) {
        src.extend_from_slice(&tile(i).0.to_be_bytes()[16 - count..]);
    }
    let end = src.len();
    src.extend_from_slice(&[0x77; 5]);
    let src = &src[3..end];
    let len = w * h * pixel;
    let mut buffer = vec![0xa5; len + 16];
    let size = [w as u32, h as u32];
    assert_eq!(
        decode(format, srgb, size, src, &mut buffer[7..7 + len]),
        Ok(target)
    );
    assert_eq!(buffer[..7], [0xa5; 7]);
    assert_eq!(buffer[7 + len..], [0xa5; 9]);
    for y in 0..h {
        for x in 0..w {
            let (block, colors) = tile(y / 4 * cols + x / 4);
            let expected = colors[y % 4 * 4 + x % 4].to_be_bytes();
            let off = 7 + (y * w + x) * pixel;
            let actual = sample(target, srgb, &buffer[off..off + pixel]);
            // Linear ETC2 and EAC match exactly. Allow one output code
            // for transfer-function and BC interpolation rounding.
            let tolerance = u8::from(srgb || matches!(format, Bc4 | Bc4Snorm | Bc5 | Bc5Snorm));
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.abs_diff(b) <= tolerance),
                "{format:?} {block:032x} {w}x{h} at {x},{y}: {actual:?} vs {expected:?}"
            );
        }
    }
}

#[test]
fn every_texel_matches_the_external_sampler_for_full_blocks_and_ragged_mips() {
    for &(f, srgb, tiles) in CASES {
        for first in 0..tiles.len() {
            for (w, h) in [(1, 1), (3, 2), (4, 4), (7, 5), (9, 6), (5, 9)] {
                check(f, srgb, tiles, first, w, h);
            }
        }
    }
}

#[test]
fn zero_multiplier_eac_preserves_the_low_bits_before_sampling() {
    // Table 0 selectors 0..7 in column order. For an R11 block a
    // zero encoded multiplier adds each modifier once in 11-bit units.
    let unsigned = [32816u16, 32719, 32623, 32431, 32976, 33072, 33168, 33360];
    let signed = [-352i16, -448, -544, -736, -192, -96, 0, 192];
    let mut input = [0x80, 0, 0x05, 0x39, 0x77, 0x05, 0x39, 0x77];
    for (f, base) in [(EacR11, 0x80), (EacR11Snorm, 0xff)] {
        input[0] = base;
        let mut dst = [0xff; 32];
        decode(f, false, [4, 4], &input, &mut dst).unwrap();
        for (i, &pair) in dst.as_chunks::<2>().0.iter().enumerate() {
            let selector = 4 * ((i % 4) % 2) + i / 4;
            if f == EacR11 {
                assert_eq!(u16::from_le_bytes(pair), unsigned[selector]);
            } else {
                assert_eq!(i16::from_le_bytes(pair), signed[selector]);
            }
        }
    }
}

#[test]
fn malformed_spans_cannot_write_a_partial_level() {
    for &(f, srgb, tiles) in CASES {
        let n = f.block_bytes() as usize;
        let bytes = tiles[0].0.to_be_bytes();
        let mut src = bytes[16 - n..].to_vec();
        src.push(0);
        let len = 3 * storage(f).block_bytes() as usize;
        let mut buffer = vec![0x86; len + 16];
        for (read, write) in [(n - 1, len), (n + 1, len), (n, len - 1), (n, len + 1)] {
            assert!(decode(f, srgb, [3, 1], &src[..read], &mut buffer[3..3 + write]).is_err());
            assert!(buffer.iter().all(|&v| v == 0x86));
        }
    }
}
