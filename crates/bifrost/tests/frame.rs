use g31_bifrost::*;

const JOB: u64 = 0x1000_0000;
fn read(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn linear(gpu: u64, bytes: u64, pitch: u32) -> Surface {
    Surface {
        gpu,
        bytes,
        layout: Layout::Linear { pitch },
    }
}

#[test]
fn tiled_mrt_depth_and_resolve_vectors() {
    // 17 x 17 spans four storage tiles. RT0 resolves BGRA8 while RT1
    // stores all 4 samples. Tile cost is measured *before* resolve.
    let targets = [
        Target {
            surface: Surface {
                gpu: 0x1100_0000,
                bytes: 4096,
                layout: Layout::UTiled { pitch: 128 },
            },
            clear: Color::Bgra8([1, 3, 5, 7]),
            resolve: true,
        },
        Target {
            surface: linear(0x1200_0000, 17408, 256),
            clear: Color::Raw64([12, 34]),
            resolve: false,
        },
    ];
    let pass = ClearPass {
        extent: [17, 17],
        samples: Samples::Four,
        colors: &targets,
        depth: Some((linear(0x1300_0000, 8704, 128), Depth::D24S8(0.5, 0x55))),
    };
    let mut packet = [0x5a; MAX_CLEAR_BYTES];
    let len = pass.encode(JOB, &mut packet).unwrap();
    assert_eq!(len, 640);
    assert!(packet[len..].iter().all(|v| *v == 0x5a));
    let wd = |at| read(&packet, at);
    assert_eq!(wd(36), 0x0001_0001);
    assert_eq!(wd(40), 0x1000_0047);
    assert_eq!(wd(80), 0x1000_0180);
    assert_eq!(wd(96), 0x0010_0010);
    assert_eq!(wd(108), 0x0308_0c92);
    assert_eq!(wd(112), 0x0025_0055);
    assert_eq!(wd(116), 0x3f00_0000);
    assert_eq!(wd(204), 0x725);
    assert_eq!((wd(208), wd(216), wd(220)), (0x1300_0000, 128, 2176));
    assert_eq!(wd(256), 0x0400_0000);
    assert_eq!(wd(260), 0x860a_9199);
    assert_eq!((wd(288), wd(296), wd(300)), (0x1100_0000, 2048, 4096));
    assert_eq!(wd(304), 0x0705_0301);
    assert_eq!(wd(320), 0x8c00_0400);
    assert_eq!(wd(324), 0x8688_b229);
    assert_eq!((wd(352), wd(360), wd(364)), (0x1200_0000, 256, 4352));
    assert_eq!([wd(368), wd(372), wd(376), wd(380)], [12, 34, 12, 34]);
    assert_eq!(&packet[384..len], &Samples::Four.locations());
}

#[test]
fn depth_only_uses_nonwriting_color_slot() {
    for (z, bits, format) in [
        (Depth::D16(1.0), 0x0024_0000, 0x421),
        (Depth::D32(1.0), 0x0026_0000, 0x42e),
    ] {
        let pass = ClearPass {
            extent: [16, 16],
            samples: Samples::One,
            colors: &[],
            depth: Some((linear(0x2000_0000, 1024, 64), z)),
        };
        let mut packet = [0; MAX_CLEAR_BYTES];
        assert_eq!(pass.encode(JOB, &mut packet), Ok(576));
        assert_eq!(read(&packet, 112), bits);
        assert_eq!(read(&packet, 116), 1.0f32.to_bits());
        assert_eq!(read(&packet, 204), format);
        assert_eq!(read(&packet, 260), 0x100);
        assert_eq!(read(&packet, 288), 0);
    }
}

#[test]
fn all_eight_mrt_slots_and_no_silent_sample_reduction() {
    let targets: [Target; 8] = std::array::from_fn(|i| Target {
        surface: linear(0x2000_0000 + 0x10000 * i as u64, 0x10000, 256),
        clear: Color::Raw128([i as u32, 2, 3, 4]),
        resolve: false,
    });
    let mut pass = ClearPass {
        extent: [16, 16],
        colors: &targets,
        samples: Samples::Four,
        depth: None,
    };
    let mut packet = [0; MAX_CLEAR_BYTES];
    assert_eq!(pass.encode(JOB, &mut packet), Ok(960));
    assert_eq!(read(&packet, 40), 0x1000_005d);
    assert_eq!(read(&packet, 108), 0x0838_0892);
    for i in 0..8 {
        assert_eq!(read(&packet, 192 + 64 * i), 0x9000_0000 + 1024 * i as u32);
        assert_eq!(read(&packet, 240 + 64 * i), i as u32);
    }
    let old = packet;
    pass.samples = Samples::Eight;
    assert_eq!(pass.encode(JOB, &mut packet), Err(Error::TileOverflow));
    assert_eq!(old, packet);
}

#[test]
fn no_partial_command_on_failure() {
    let good = Target {
        surface: linear(0x2000_0000, 1024, 64),
        clear: Color::Rgba8([0; 4]),
        resolve: false,
    };
    for (bad, why) in [
        (good, Error::Overlap),
        (
            Target {
                surface: linear(JOB + 128, 1024, 64),
                ..good
            },
            Error::Overlap,
        ),
        (
            Target {
                surface: linear(0x3000_0000, 1023, 64),
                ..good
            },
            Error::InvalidAddress,
        ),
        (
            Target {
                surface: linear(0x3000_0000, 1024, 60),
                ..good
            },
            Error::InvalidStride,
        ),
        (
            Target {
                resolve: true,
                ..good
            },
            Error::InvalidSamples,
        ),
    ] {
        let pass = ClearPass {
            extent: [16, 16],
            colors: &[good, bad],
            samples: Samples::One,
            depth: None,
        };
        let mut buf = [0xa5; MAX_CLEAR_BYTES];
        assert_eq!(pass.encode(JOB, &mut buf), Err(why));
        assert_eq!(buf, [0xa5; MAX_CLEAR_BYTES]);
        assert_eq!(pass.encode(JOB, &mut buf[..511]), Err(Error::Truncated));
    }
    let depth = linear(0x3000_0000, 1024, 64);
    let pass = ClearPass {
        extent: [16, 16],
        colors: &[good],
        samples: Samples::One,
        depth: Some((depth, Depth::D32(f32::NAN))),
    };
    assert_eq!(
        pass.encode(JOB, &mut [0; MAX_CLEAR_BYTES]),
        Err(Error::InvalidTarget)
    );
}

#[test]
fn u_interleaved_layout_is_a_bijection_per_tile() {
    let layout = Layout::UTiled { pitch: 128 };
    let offset = |x, y| layout.offset([32, 32], 4, [x, y]).unwrap();
    assert_eq!(
        [offset(0, 0), offset(1, 0), offset(1, 1), offset(0, 1)],
        [0, 4, 8, 12]
    );
    assert_eq!(
        (offset(16, 0), offset(0, 16), offset(16, 16)),
        (1024, 2048, 3072)
    );
    assert_eq!(offset(15, 15), 4 * 170);
    let mut visited = [false; 1024];
    for y in 0..32 {
        for x in 0..32 {
            let p = offset(x, y) / 4;
            assert_eq!(p / 256, (x / 16) + (y / 16) * 2);
            assert!(!std::mem::replace(&mut visited[p as usize], true));
        }
    }
    assert!(visited.iter().all(|x| *x));
    assert_eq!(
        layout.offset([17, 17], 4, [17, 16]),
        Err(Error::InvalidExtent)
    );
    assert_eq!(
        layout.offset([48, 16], 4, [0, 0]),
        Err(Error::InvalidStride)
    );
}
