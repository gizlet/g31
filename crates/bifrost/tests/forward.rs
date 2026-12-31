//! Independent descriptor offsets and bit masks from JM v7.xml.
use g31_bifrost::{
    isa,
    occlusion::Counter,
    raster::{
        BlendMode, Compare, DepthTest, ForwardPixels, Primitive, RasterState, StencilOp,
        StencilTest,
    },
    triangle::{Addresses, GEOMETRY_BYTES, SampleMode, Stages, StoreOrder, Triangle},
};

fn record(state: &RasterState, mode: SampleMode, discard: bool) -> [u8; GEOMETRY_BYTES] {
    let a = Addresses {
        geometry: 0x0800_0000,
        fragment: 0x0300_0000,
        code: 0x0400_0000,
        heap: 0x0500_0000,
        target: 0x0600_0000,
    };
    let tri = Triangle {
        points: [[-1., -1.], [1., -1.], [-1., 1.]],
        size: [32, 32],
        stride: 128,
        color: [0; 4],
        clear: [0; 4].into(),
    };
    let code = isa::flat_shaders();
    let mut jobs = tri
        .encode_linked_with_samples(
            a,
            0x809,
            Stages {
                code: &code,
                fragment_entry: isa::FRAGMENT_ENTRY,
                vertex_push: &[0; 6],
                fragment_push: &[0; 4],
                varying: false,
            },
            StoreOrder::Rgba,
            mode,
        )
        .unwrap();
    if discard {
        jobs.apply_discard();
    }
    state.apply(&mut jobs.geometry, tri.size, true).unwrap();
    jobs.geometry
}

#[test]
fn forward_flags_are_opt_in_and_mutually_exclusive_with_counting() {
    let s = RasterState::default();
    let base = record(&s, SampleMode::Single, false);
    assert_eq!(
        u32::from_le_bytes(base[528..532].try_into().unwrap()),
        0x2200
    );
    let counter = Counter::new(0x0a00_0000, 1).unwrap();
    for (kind, bits) in [
        (ForwardPixels::Replace, 0x180000u32),
        (ForwardPixels::Clear, 0x080000),
    ] {
        let mut data = base;
        kind.apply(&s, &mut data).unwrap();
        let mut expected = base;
        expected[528..532].copy_from_slice(&(0x2200 | bits).to_le_bytes());
        assert_eq!(data, expected);
        assert!(counter.apply(&mut data).is_err());
        assert!(kind.apply(&s, &mut data).is_err());
        assert!(
            kind.validate(&s, &data, SampleMode::Single, false, false)
                .is_ok()
        );
        assert!(
            kind.validate(&s, &data, SampleMode::Single, true, false)
                .is_err()
        );
        assert!(
            kind.validate(&s, &data, SampleMode::Single, false, true)
                .is_err()
        );
        assert!(
            s.validate_fragment_properties(&data, SampleMode::Single, false, false)
                .is_err()
        );
        let mut counted = base;
        counter.apply(&mut counted).unwrap();
        assert!(kind.apply(&s, &mut counted).is_err());
        for mode in [SampleMode::Layered4, SampleMode::Resolve4] {
            assert!(kind.apply(&s, &mut record(&s, mode, false)).is_err());
            assert!(kind.validate(&s, &data, mode, false, false).is_err());
        }
        assert!(
            kind.apply(&s, &mut record(&s, SampleMode::Single, true))
                .is_err()
        );
    }
}

#[test]
fn only_unconditional_full_channel_replacements_receive_permissions() {
    use ForwardPixels::{BeKilled, Clear, Disabled, OpaqueDepth, Replace};
    let base = RasterState::default();
    let classify = |s: RasterState| {
        assert_eq!(ForwardPixels::for_state(&s, false), Disabled);
        assert_eq!(ForwardPixels::for_state(&s, true), Disabled);
    };
    classify(RasterState {
        color_mask: 0,
        ..base
    });
    for color_mask in 1..15 {
        // The channels that stay belong to an earlier draw.
        let s = RasterState { color_mask, ..base };
        assert_eq!(ForwardPixels::for_state(&s, false), BeKilled);
        assert_eq!(ForwardPixels::for_state(&s, true), Disabled);
    }
    for blend in [
        BlendMode::SrcAlpha,
        BlendMode::SrcOver,
        BlendMode::Premultiplied,
        BlendMode::Additive,
        BlendMode::AdditiveAlpha,
    ] {
        let s = RasterState { blend, ..base };
        assert_eq!(ForwardPixels::for_state(&s, false), BeKilled);
        assert_eq!(ForwardPixels::for_state(&s, true), Disabled);
        let mut data = record(&s, SampleMode::Single, false);
        BeKilled.apply(&s, &mut data).unwrap();
        assert_eq!(
            u32::from_le_bytes(data[528..532].try_into().unwrap()),
            0x102200
        );
        BeKilled
            .validate(&s, &data, SampleMode::Single, false, false)
            .unwrap();
    }
    for state in [
        RasterState {
            alpha_to_coverage: true,
            ..base
        },
        RasterState {
            alpha_to_one: true,
            ..base
        },
        RasterState {
            sample_mask: 1,
            ..base
        },
        RasterState {
            primitive: Primitive::Points,
            ..base
        },
        RasterState {
            primitive: Primitive::Lines,
            ..base
        },
        RasterState {
            depth_bias: Some(Default::default()),
            ..base
        },
    ] {
        classify(state);
    }
    for depth_state in [
        RasterState {
            depth: Some(DepthTest {
                compare: Compare::Always,
                write: false,
            }),
            ..base
        },
        RasterState {
            depth: Some(DepthTest {
                compare: Compare::Less,
                write: true,
            }),
            ..base
        },
    ] {
        assert_eq!(ForwardPixels::for_state(&depth_state, false), OpaqueDepth);
        assert_eq!(ForwardPixels::for_state(&depth_state, true), Disabled);
        let mut data = record(&depth_state, SampleMode::Single, false);
        OpaqueDepth.apply(&depth_state, &mut data).unwrap();
        assert_eq!(
            u32::from_le_bytes(data[528..532].try_into().unwrap()),
            0x182200
        );
        OpaqueDepth
            .validate(&depth_state, &data, SampleMode::Single, false, false)
            .unwrap();
    }
    assert_eq!(ForwardPixels::for_state(&base, false), Replace);
    let mut state = RasterState {
        depth_range: [0.25; 2],
        color_mask: 15,
        ..RasterState::depth_restore()
    };
    assert_eq!(ForwardPixels::for_state(&state, false), BeKilled);
    // Only the explicit clear is permitted to kill, never to be killed.
    let mut st = state.stencil.unwrap();
    st.pass = StencilOp::Replace;
    st.fail = StencilOp::Keep;
    st.depth_fail = StencilOp::Keep;
    state.stencil = Some(st);
    assert_eq!(ForwardPixels::for_state(&state, true), Clear);
    let mut data = record(&state, SampleMode::Single, false);
    let before = data;
    Clear.apply(&state, &mut data).unwrap();
    assert_eq!(&data[532..], &before[532..]);
    assert_eq!(
        u32::from_le_bytes(data[528..532].try_into().unwrap()),
        0x82200
    );
    let scissored = RasterState {
        scissor: Some([1, 0, 31, 32]),
        ..state
    };
    assert_eq!(ForwardPixels::for_state(&scissored, true), Disabled);
    st.write_mask = 0xfe;
    let masked = RasterState {
        stencil: Some(st),
        ..state
    };
    assert_eq!(ForwardPixels::for_state(&masked, true), Disabled);
}

#[test]
fn a_shader_that_discards_is_tested_early_only_if_it_stores_nothing() {
    use ForwardPixels::{Discard, Replace};
    let base = RasterState::default();
    let depth = |write| RasterState {
        depth: Some(DepthTest {
            compare: Compare::Less,
            write,
        }),
        ..base
    };
    let stencil = RasterState {
        stencil: RasterState::depth_restore().stencil,
        ..base
    };
    let blended = RasterState {
        blend: BlendMode::SrcAlpha,
        ..depth(true)
    };
    // It can be killed (bit 20) in every case, and never kills (bit 19).
    for (state, bits) in [
        (base, 2 << 21 | 2 << 23),
        (depth(false), 0),
        (depth(true), 3 << 21 | 3 << 23),
        (blended, 3 << 21 | 3 << 23),
        (stencil, 3 << 21 | 3 << 23),
    ] {
        assert_eq!(ForwardPixels::for_discard(&state), Discard);
        let mut data = record(&state, SampleMode::Single, true);
        let late = data;
        Discard.apply(&state, &mut data).unwrap();
        let word = |b: &[u8]| u32::from_le_bytes(b[528..532].try_into().unwrap());
        assert_eq!(word(&late), 0x1e1_2200);
        assert_eq!(word(&data), 0x11_2200 | bits);
        assert_eq!(data[532..], late[532..]);
        let valid = |policy: ForwardPixels, b, discard| {
            policy
                .validate(&state, b, SampleMode::Single, discard, false)
                .is_ok()
        };
        assert!(valid(Discard, &data, true));
        assert!(!valid(Discard, &data, false));
        assert!(!valid(Discard, &late, true));
        assert!(!valid(Replace, &data, true));
        // Only for a record that was made for such a shader.
        let mut solid = record(&state, SampleMode::Single, false);
        assert!(Discard.apply(&state, &mut solid).is_err());
    }
    let covered = RasterState {
        alpha_to_coverage: true,
        ..base
    };
    assert_eq!(
        ForwardPixels::for_discard(&covered),
        ForwardPixels::Disabled
    );
}

#[test]
fn each_face_keeps_its_own_stencil_state() {
    use ForwardPixels::{BeKilled, Clear, Disabled};
    let front = StencilTest {
        compare: Compare::Always,
        reference: 1,
        compare_mask: 255,
        write_mask: 0x0f,
        fail: StencilOp::Keep,
        depth_fail: StencilOp::Keep,
        pass: StencilOp::IncrementWrap,
    };
    let back = StencilTest {
        compare: Compare::Less,
        reference: 2,
        write_mask: 0xf0,
        pass: StencilOp::DecrementWrap,
        ..front
    };
    let shared = RasterState {
        stencil: Some(front),
        ..Default::default()
    };
    let split = RasterState {
        stencil_back: Some(back),
        ..shared
    };
    assert_eq!(ForwardPixels::for_state(&split, false), BeKilled);
    let mut data = record(&split, SampleMode::Single, false);
    BeKilled.apply(&split, &mut data).unwrap();
    BeKilled
        .validate(&split, &data, SampleMode::Single, false, false)
        .unwrap();
    assert_eq!(
        u32::from_le_bytes(data[548..552].try_into().unwrap()),
        0x1f00f
    );
    assert_ne!(data[552..556], data[556..560]);

    // Descriptors of one state never pass for the other.
    let mut mirrored = record(&shared, SampleMode::Single, false);
    assert!(BeKilled.apply(&split, &mut mirrored).is_err());
    assert!(BeKilled.apply(&shared, &mut mirrored).is_ok());

    // A clear replaces both faces with one value, or it may not kill.
    let clear = StencilTest {
        write_mask: 255,
        pass: StencilOp::Replace,
        ..front
    };
    for (stencil_back, expected) in [
        (None, Clear),
        (Some(clear), Clear),
        (
            Some(StencilTest {
                reference: 2,
                ..clear
            }),
            Disabled,
        ),
    ] {
        let state = RasterState {
            stencil: Some(clear),
            stencil_back,
            ..Default::default()
        };
        assert_eq!(ForwardPixels::for_state(&state, true), expected);
    }
}
