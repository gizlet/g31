use super::*;
use std::{ptr, sync::atomic::Ordering};

#[test]
fn fallback_decodes_pitched_levels_without_touching_guards_or_the_device_allocation() {
    let levels = [mip(128, 128), mip(1600, 64), mip(2048, 64), mip(2368, 64)];
    for token in (131..=142).chain(147..=184) {
        let v = View::parse(&sample(&levels, token), &levels).unwrap();
        let Format::Block(block) = v.format else {
            unreachable!()
        };
        let target = g31_blocks::decoded_format(block, v.srgb).unwrap();
        let budget = Arc::new(AtomicUsize::new(0));
        let mut backing = vec![0x5a; 4096];
        let mut expected = vec![];
        let [bw, bh] = block.dimensions();
        for (i, l) in v.mips().iter().enumerate() {
            let size = v.extent(i);
            let row = (size[0].div_ceil(bw) * block.block_bytes()) as usize;
            let rows = size[1].div_ceil(bh) as usize;
            let mut tight = Vec::new();
            for y in 0..rows {
                let at = l.offset as usize + y * l.row_pitch as usize;
                let visible = &mut backing[at..at + row];
                for (j, b) in visible.iter_mut().enumerate() {
                    *b = (i * 17 + j * 5 + y * 71) as u8;
                }
                if token == 131 {
                    visible[..8].copy_from_slice(&[0, 0xf8, 0xe0, 7, 0, 0, 0, 0]);
                }
                tight.extend_from_slice(visible);
            }
            let mut decoded = vec![0; target.level_bytes(size).unwrap()];
            g31_blocks::decode(block, v.srgb, size, &tight, &mut decoded).unwrap();
            expected.push(decoded);
        }
        let raw = backing.clone();
        let mut offsets = Vec::new();
        let retained = v
            .convert(
                block,
                4096,
                &budget,
                |at, dst| {
                    offsets.push(at);
                    dst.copy_from_slice(&backing[at as usize..at as usize + dst.len()]);
                    Ok(())
                },
                |format, levels, ticket| {
                    assert_eq!(format, target);
                    assert_eq!(levels.len(), expected.len());
                    for (a, b) in levels.iter().zip(&expected) {
                        assert_eq!(*a, b.as_slice());
                    }
                    if token == 131 {
                        assert_eq!(&levels[0][..4], &[255, 0, 0, 255]);
                    }
                    assert_eq!(budget.load(Ordering::Acquire), 8192);
                    Ok(ticket.clone())
                },
            )
            .unwrap();
        assert_eq!(backing, raw);
        assert_eq!(offsets, [128, 1600, 2048, 2368]);
        assert_eq!(budget.load(Ordering::Acquire), 4096);
        drop(retained);
        assert_eq!(budget.load(Ordering::Acquire), 0);
        let error = v.convert::<()>(
            block,
            4096,
            &budget,
            |at, _| {
                if at == 2048 {
                    Err(io::ErrorKind::WouldBlock.into())
                } else {
                    Ok(())
                }
            },
            |_, _, _| panic!("partial mip chain published"),
        );
        assert!(matches!(error,Err(e)if e.kind()==io::ErrorKind::WouldBlock));
        assert_eq!(budget.load(Ordering::Acquire), 0);
        budget.store(LIMIT - 4096, Ordering::Release);
        let error = v.convert::<()>(
            block,
            4096,
            &budget,
            |_, _| panic!("read without budget"),
            |_, _, _| panic!("upload without budget"),
        );
        assert!(matches!(error,Err(e)if e.kind()==OOM));
        assert_eq!(budget.load(Ordering::Acquire), LIMIT - 4096);
    }
}

fn mip(offset: u64, row_pitch: u32) -> GraphicsMip {
    GraphicsMip {
        offset,
        row_pitch,
        reserved: 0,
    }
}
fn sample(levels: &[GraphicsMip], token: u32) -> GraphicsSampling {
    GraphicsSampling {
        source: ptr::dangling_mut::<u64>().cast(),
        levels: levels.as_ptr(),
        level_count: levels.len() as u32,
        width: 13,
        height: 9,
        format: token,
        min_filter: 1,
        mag_filter: 0,
        mipmap_mode: 1,
        address_mode_u: 3,
        address_mode_v: 1,
        border_color: 2,
        min_lod: 0.25,
        max_lod: 3.25,
        mip_lod_bias: -0.5,
        samples: 4,
        sample_mask: 9,
        alpha_to_coverage: 1,
    }
}

#[test]
fn sampled_tail_distinguishes_descriptor_set_binding_and_empty_programs() {
    let words = |src: &[u8]| {
        src.as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect::<Vec<_>>()
    };
    let vs = words(include_bytes!(
        "../../../../compiler/tests/shaders/vulkan-sampled.vert.spv"
    ));
    // SAFETY: modules, entry strings and output words are valid during each call.
    unsafe {
        let api =
            g31_abi::resolve(crate::g31_get_api_v1, g31_abi::GRAPHICS_TABLE_FEATURES).unwrap();
        let table = (api.graphics)().as_ref().unwrap();
        let mut set = 81;
        let mut binding = 72;
        assert_eq!(
            (table.sampled_binding)(null_mut(), &mut set, &mut binding),
            -1
        );
        for (code, index, slot) in [
            (
                &include_bytes!("../../../../compiler/tests/shaders/vulkan-sampled.frag.spv")[..],
                0,
                0,
            ),
            (
                &include_bytes!("../../../../compiler/tests/shaders/vulkan-binding.frag.spv")[..],
                1,
                3,
            ),
        ] {
            let fs = words(code);
            let program = (table.compile)(
                vs.as_ptr(),
                vs.len(),
                c"main".as_ptr(),
                fs.as_ptr(),
                fs.len(),
                c"main".as_ptr(),
            );
            assert!(!program.is_null());
            assert_eq!((table.sampled_binding)(program, &mut set, &mut binding), 1);
            assert_eq!((set, binding), (index, slot));
            assert_eq!((table.sampled_binding)(program, &mut set, null_mut()), -1);
            assert_eq!(
                (table.sampled_binding)(program, &raw mut set, &raw mut set),
                -1
            );
            assert_eq!((set, binding), (index, slot));
            assert!(
                (table.submit_sampled)(null_mut(), program, ptr::null(), ptr::null()).is_null()
            );
            assert!(
                (table.blit_sampled)(null_mut(), ptr::null(), ptr::null(), ptr::null()).is_null()
            );
            (table.destroy)(program);
        }
    }
}

#[test]
fn formats_and_layouts_use_absolute_offsets_and_preserve_distinct_sampler_fields() {
    let levels = [mip(128, 128), mip(1600, 64), mip(2048, 64), mip(2368, 64)];
    let known = [37, 43, 44, 50]
        .into_iter()
        .chain(131..=184)
        .collect::<Vec<_>>();
    assert_eq!(known.len(), 58);
    for token in 0..=200 {
        let desc = sample(&levels, token);
        if !known.contains(&token) {
            assert!(View::parse(&desc, &levels).is_err());
            continue;
        }
        let v = View::parse(&desc, &levels).unwrap();
        assert_eq!(
            v.srgb,
            matches!(
                token,
                43 | 50 | 132 | 134 | 136 | 138 | 146 | 148 | 150 | 152
            ) || token >= 157 && token % 2 == 0
        );
        assert!(v.format.valid(v.srgb));
        assert_eq!(v.sampler.min, Filter::Linear);
        assert_eq!(v.sampler.mag, Filter::Nearest);
        assert_eq!(v.sampler.wrap, [Wrap::Border, Wrap::Mirrored]);
        assert_eq!(v.sampler.mip, Some(Filter::Linear));
        assert_eq!(v.params.border, Border::Float([0., 0., 0., 1.]));
        assert_eq!(v.params.bias, -0.5);
        // Lookups can read behind the last row of some blocks.
        let end = 2432 + if v.format.reads_behind() { 64 } else { 0 };
        assert!(v.check(end, Some(1280..1600)).is_ok());
        assert!(v.check(end - 1, None).is_err());
        for range in [64..192, 1600..1664, 2048..2112, 2368..2432] {
            assert!(v.check(end, Some(range)).is_err());
        }
    }
    for (v, b) in [
        (139, BlockFormat::Bc4),
        (140, BlockFormat::Bc4Snorm),
        (142, BlockFormat::Bc5Snorm),
        (154, BlockFormat::EacR11Snorm),
        (156, BlockFormat::EacRg11Snorm),
        (
            184,
            BlockFormat::Astc {
                width: 12,
                height: 12,
            },
        ),
    ] {
        assert_eq!(format(v).unwrap().0, Format::Block(b));
    }
    let d = sample(&levels, 37);
    for bad in [
        GraphicsSampling {
            level_count: 0,
            ..d
        },
        GraphicsSampling {
            level_count: 16,
            ..d
        },
        GraphicsSampling { width: 0, ..d },
        GraphicsSampling { height: 16385, ..d },
        GraphicsSampling { samples: 2, ..d },
        GraphicsSampling {
            alpha_to_coverage: 2,
            ..d
        },
        GraphicsSampling {
            address_mode_v: 4,
            ..d
        },
        GraphicsSampling {
            mipmap_mode: 2,
            ..d
        },
        GraphicsSampling { mag_filter: 2, ..d },
        GraphicsSampling {
            border_color: 6,
            ..d
        },
        GraphicsSampling { max_lod: -1., ..d },
        GraphicsSampling {
            min_lod: f32::NAN,
            ..d
        },
        GraphicsSampling {
            mip_lod_bias: 16.25,
            ..d
        },
    ] {
        assert!(View::parse(&bad, &levels).is_err());
    }
    for bad in [
        mip(1, 64),
        mip(64, 4),
        mip(64, 0),
        mip(64, 128),
        mip(u64::MAX - 63, 64),
        GraphicsMip {
            reserved: 1,
            ..levels[1]
        },
    ] {
        let mut changed = levels;
        changed[1] = bad;
        assert!(View::parse(&d, &changed).is_err());
    }
}

#[test]
fn sampled_vertex_suballocation_must_avoid_all_target_layers() {
    let handle = ptr::dangling_mut::<u64>().cast();
    let d = GraphicsDraw {
        vertices: handle,
        target: handle,
        vertex_count: 3,
        vertex_offset: 8,
        vertex_stride: 8,
        target_offset: 64,
        row_pitch: 64,
        width: 8,
        height: 4,
        bgra: 0,
        clear: ptr::null(),
    };
    assert!(valid(&d, true, 4));
    for (off, ok) in [
        (40, true),
        (44, false),
        (64, false),
        (64 + 256, false),
        (64 + 1024, true),
    ] {
        assert_eq!(
            valid(
                &GraphicsDraw {
                    vertex_offset: off,
                    ..d
                },
                true,
                4
            ),
            ok
        );
    }
}
