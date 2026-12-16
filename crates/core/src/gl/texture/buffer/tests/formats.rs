use super::*;

// Keep this list independent of the width and signedness calculation.
const COMMON: [(u32, usize); 27] = [
    (0x8229, 1),
    (0x822b, 2),
    (0x8058, 4),
    (0x822d, 2),
    (0x822e, 4),
    (0x822f, 4),
    (0x8230, 8),
    (0x881a, 8),
    (0x8814, 16),
    (0x8231, 1),
    (0x8232, 1),
    (0x8233, 2),
    (0x8234, 2),
    (0x8235, 4),
    (0x8236, 4),
    (0x8237, 2),
    (0x8238, 2),
    (0x8239, 4),
    (0x823a, 4),
    (0x823b, 8),
    (0x823c, 8),
    (0x8d8e, 4),
    (0x8d88, 8),
    (0x8d82, 16),
    (0x8d7c, 4),
    (0x8d76, 8),
    (0x8d70, 16),
];
const DESKTOP: [(u32, usize); 3] = [(0x822a, 2), (0x822c, 4), (0x805b, 8)];
const GLES: [(u32, usize); 3] = [(0x8815, 12), (0x8d83, 12), (0x8d71, 12)];

#[test]
fn profile_formats_report_whole_texels_and_enforce_capacity() {
    for profile in [CORE, COMPAT, ES] {
        context(profile, |_| {
            let a = storage(61);
            texture();
            let (extra, rejected) = if profile == ES {
                (GLES, DESKTOP)
            } else {
                (DESKTOP, GLES)
            };
            assert_eq!(value(0x8c2b), 65_536);
            for (fmt, stride) in COMMON.into_iter().chain(extra) {
                attach(TARGET, fmt, a);
                expect(0);
                assert_eq!(query(IFMT), fmt as i32);
                assert_eq!(query(WIDTH), (61 / stride) as i32);
            }
            attach(TARGET, RGBA8, a);
            for fmt in rejected
                .map(|x| x.0)
                .into_iter()
                .chain([0, RGB8, BGRA, 0x8f94, 0x8f97])
            {
                for name in [0, a] {
                    attach(TARGET, fmt, name);
                    expect(INVALID_ENUM);
                    assert_eq!(
                        [query(DATA), query(WIDTH), query(IFMT)],
                        [a as i32, 15, RGBA8 as i32]
                    );
                }
            }
            resize((TEXELS * 4 + 32) as isize);
            assert_eq!(query(WIDTH), 65_536);
            assert_eq!(
                [query(0x805c), query(0x805f), query(0x8c13)],
                [8, 8, UNORM as i32]
            );
            attach(TARGET, 0x8236, a);
            assert_eq!(
                [query(0x805c), query(0x8c10), query(0x8c11)],
                [32, UINT as i32, 0]
            );
        })
    }
}

#[test]
fn invalid_targets_and_unmaterialized_names_leave_both_bindings_untouched() {
    for profile in [CORE, COMPAT, ES] {
        context(profile, |_| {
            let a = storage(19);
            let t = texture();
            attach(TARGET, RGBA8, a);
            let reserved = name(gl!(c"glGenBuffers", Names));
            attach(TARGET, RG8, reserved);
            expect(INVALID_OPERATION);
            attach(0x0de1, R8, a);
            expect(INVALID_ENUM);
            let mut bad = -37;
            let level = gl!(
                c"glGetTexLevelParameteriv",
                unsafe extern "C" fn(u32, i32, u32, *mut i32)
            );
            let scalar = gl!(
                c"glGetTexLevelParameterfv",
                unsafe extern "C" fn(u32, i32, u32, *mut f32)
            );
            let mut width = 0.;
            // SAFETY: all queries write at most one appropriately typed value.
            unsafe {
                level(TARGET, 1, WIDTH, &mut bad);
                expect(INVALID_VALUE);
                assert_eq!(bad, -37);
                scalar(TARGET, 0, WIDTH, &mut width);
            }
            assert_eq!(width, 4.);
            gl!(c"glTexParameteri", extern "C" fn(u32, u32, i32))(TARGET, MIN_FILTER, NEAREST);
            expect(INVALID_ENUM);
            assert_eq!(
                [value(TEX), value(TARGET), query(DATA), query(WIDTH)],
                [t as i32, a as i32, a as i32, 4]
            );
        })
    }
}

#[test]
fn compatibility_replays_the_texture_target_but_texbuffer_executes_immediately() {
    context(COMPAT, |_| {
        let a = storage(19);
        let t = texture();
        let id = gl!(c"glGenLists", extern "C" fn(i32) -> u32)(1);
        gl!(c"glNewList", extern "C" fn(u32, u32))(id, 0x1300);
        bind(TARGET, 0);
        attach(TARGET, RGBA8, a);
        gl!(c"glEndList", extern "C" fn())();
        expect(0);
        assert_eq!(
            [value(TEX), query(DATA), query(WIDTH)],
            [t as i32, a as i32, 4]
        );
        gl!(c"glCallList", extern "C" fn(u32))(id);
        assert_eq!([value(TEX), query(DATA), query(WIDTH)], [0; 3]);
    });
}

#[test]
fn detached_formats_have_no_channels_but_a_short_attachment_retains_them() {
    for profile in [CORE, COMPAT, ES] {
        context(profile, |_| {
            let a = storage(0);
            texture();
            for (fmt, n, bits, kind) in [(RGBA8, 4, 8, UNORM), (0x8235, 1, 32, INT)] {
                attach(TARGET, fmt, a);
                for len in [0, 2] {
                    resize(len);
                    assert_eq!(
                        [query(DATA), query(WIDTH), query(IFMT), query(0x8c3f)],
                        [a as i32, 0, fmt as i32, 0]
                    );
                    for i in 0..4 {
                        assert_eq!(query(0x805c + i), if i < n { bits } else { 0 });
                        assert_eq!(query(0x8c10 + i), if i < n { kind as i32 } else { 0 });
                    }
                }
                attach(TARGET, fmt, 0);
                assert_eq!(
                    [query(DATA), query(WIDTH), query(IFMT), query(0x8c3f)],
                    [0, 0, fmt as i32, 0]
                );
                for i in 0..4 {
                    assert_eq!([query(0x805c + i), query(0x8c10 + i)], [0, 0]);
                }
                if profile == COMPAT {
                    for p in [0x8c14, 0x8c15, 0x8060, 0x8061, 0x1005] {
                        assert_eq!(query(p), 0);
                    }
                }
            }
        });
    }
}
