use super::*;

fn plan(unit: u32) -> Result<Option<StorePlan>> {
    current(|c| Ok(Some(StorePlan::new(c, unit)))).unwrap()
}
fn target(unit: u32) -> StorePlan {
    plan(unit).unwrap().unwrap()
}
fn pixels(level: &Level) -> &[u8] {
    let Source::Owned(data) = &level.source else {
        panic!("test images use only CPU bytes")
    };
    &data.bytes
}
fn chain() -> Arc<Mips> {
    current(|c| Ok(c.textures.capture(0)?.chain.clone())).unwrap()
}

// A CPU-only completion supplies a new image to the real generation
// comparison and publication code. No GPU job or mock device is needed.
fn complete(plan: StorePlan, value: u8) -> Result<()> {
    let mut data = Pixels::new(&plan.budget, plan.size())?;
    data.bytes.copy_from_slice(pixels(&plan.previous));
    data.bytes[..4].fill(value);
    plan.replace(Source::Owned(data))
}

#[test]
fn same_mip_publication_is_transactional_and_preserves_captured_chains() {
    session(ES, |_| {
        let id = rgba();
        image(0, id, 0);
        image(1, id, 1);
        image(2, id, 1);
        image(3, id, 2);
        let old = chain();
        let sizes = old.levels.iter().map(|v| v.size).collect::<Vec<_>>();
        assert_eq!(sizes, [[13, 7], [6, 3], [3, 1]]);
        let first = target(1);
        let stale = target(2);
        let other = target(3);
        assert!(first.same_target(&stale));
        assert!(!first.same_target(&other));
        assert!(!first.same_target(&target(0)));
        assert_eq!(first.size(), [6, 3]);
        assert!(first.slot.try_lock().is_ok());
        assert!(current(|c| Ok(c.objects.try_lock().is_ok())));
        let before = pixels(&old.levels[1]).to_vec();
        complete(first, 37).unwrap();
        assert!(lock(&stale.slot).chain.is_none());
        assert_eq!(complete(stale, 99), Err(INVALID_OPERATION));
        let middle = chain();
        assert!(!Arc::ptr_eq(&middle, &old));
        assert!(Arc::ptr_eq(&old.levels[0], &middle.levels[0]));
        assert!(Arc::ptr_eq(&old.levels[2], &middle.levels[2]));
        assert!(!Arc::ptr_eq(&old.levels[1], &middle.levels[1]));
        assert_eq!(pixels(&old.levels[1]), before);
        assert_eq!(&pixels(&middle.levels[1])[..4], [37; 4]);
        assert_eq!(&pixels(&middle.levels[1])[4..], &before[4..]);
        complete(other, 92).unwrap();
        let final_chain = chain();
        assert_eq!(&pixels(&final_chain.levels[1])[..4], [37; 4]);
        assert_eq!(&pixels(&final_chain.levels[2])[..4], [92; 4]);
    });
}

#[test]
fn an_upload_after_capture_invalidates_a_late_writer_even_at_the_same_size() {
    session(ES, |_| {
        let id = rgba();
        image(UNIT, id, 1);
        let stale = target(UNIT);
        let pixel = [9u8, 8, 7, 6];
        let upload = gl!(
            c"glTexSubImage2D",
            unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void)
        );
        // SAFETY: one tightly packed RGBA8 texel.
        unsafe { upload(TARGET, 1, 0, 0, 1, 1, RGBA, U8, pixel.as_ptr().cast()) }
        expect(0);
        assert_eq!(complete(stale, 255), Err(INVALID_OPERATION));
        assert_eq!(&pixels(&target(UNIT).previous)[..4], pixel);
    });
}

#[test]
fn absent_and_out_of_window_images_are_no_ops_and_access_modes_are_distinct() {
    session(ES, |_| {
        assert!(plan(UNIT).unwrap().is_none());
        let id = rgba();
        let parameter = gl!(c"glTexParameteri", extern "C" fn(u32, u32, i32));
        parameter(TARGET, BASE_LEVEL, 1);
        parameter(TARGET, MAX_LEVEL, 1);
        for mip in [0, 2, 3, i32::MAX] {
            image(UNIT, id, mip);
            assert!(plan(UNIT).unwrap().is_none());
        }
        image(UNIT, id, 1);
        assert_eq!(target(UNIT).size(), [6, 3]);
        let b = gl!(c"glBindImageTexture", Bind);
        b(UNIT, id, 1, 1, 99, READ_WRITE, RGBA8);
        assert_eq!(target(UNIT).size(), [6, 3]);
        b(UNIT, id, 1, 0, 0, READ_ONLY, RGBA8);
        assert_eq!(plan(UNIT).err(), Some(INVALID_OPERATION));
        b(UNIT, id, 1, 0, 0, WRITE_ONLY, R32UI);
        assert_eq!(plan(UNIT).err(), Some(INVALID_OPERATION));
        let red = generate_name();
        immutable(red, R8, 13);
        image(UNIT, red, 0);
        assert!(plan(UNIT).unwrap().is_none());
        let tbo = generate_name();
        super::super::super::bind(buffer::TARGET, tbo);
        image(UNIT, tbo, 0);
        assert_eq!(plan(UNIT).err(), Some(INVALID_OPERATION));
    });
}

#[test]
fn sharing_and_numeric_name_reuse_do_not_redirect_in_flight_writes() {
    session(ES, |ctx| {
        let gl = api();
        let id = rgba();
        image(1, id, 1);
        image(7, id, 1);
        let old = target(1);
        let del = gl!(c"glDeleteTextures", unsafe extern "C" fn(i32, *const u32));
        // SAFETY: only the two live test contexts share this texture.
        let peer = unsafe { (gl.create)(ES, ctx) };
        unsafe {
            assert!(!peer.is_null() && (gl.bind)(peer));
        }
        assert_eq!(state(1), INITIAL);
        image(1, id, 1);
        assert!(old.same_target(&target(1)));
        // SAFETY: ctx remains live, and the one name is readable.
        unsafe {
            assert!((gl.bind)(ctx));
            del(1, &id);
        }
        assert_eq!(state(1), INITIAL);
        assert_eq!(state(7), INITIAL);
        immutable(id, RGBA8, 19);
        image(1, id, 1);
        let replacement = target(1);
        assert_eq!(replacement.size(), [9, 3]);
        assert!(!old.same_target(&replacement));
        complete(old, 73).unwrap();
        assert_ne!(&pixels(&replacement.previous)[..4], [73; 4]);
        // SAFETY: both live contexts remain exclusively bound here.
        unsafe {
            assert!((gl.bind)(peer));
        }
        assert_eq!(state(1)[0], id as i32);
        let retained = target(1);
        assert_eq!(retained.size(), [6, 3]);
        assert_eq!(&pixels(&retained.previous)[..4], [73; 4]);
        image(1, id, 1);
        assert!(replacement.same_target(&target(1)));
        // SAFETY: retire the peer only after restoring ctx.
        unsafe {
            assert!((gl.bind)(ctx));
            (gl.destroy)(peer);
        }
    });
}

#[test]
fn offscreen_reads_follow_the_published_mip_only_after_completion() {
    const FBO: u32 = 0x8d40;
    const COLOR0: u32 = 0x8ce0;
    session(ES, |_| {
        let id = rgba();
        image(UNIT, id, 1);
        let create = gl!(c"glGenFramebuffers", unsafe extern "C" fn(i32, *mut u32));
        let bind = gl!(c"glBindFramebuffer", extern "C" fn(u32, u32));
        let attach = gl!(
            c"glFramebufferTexture2D",
            extern "C" fn(u32, u32, u32, u32, i32)
        );
        let check = gl!(c"glCheckFramebufferStatus", extern "C" fn(u32) -> u32);
        let mut fbo = 0;
        // SAFETY: the output slot is live and exactly one name is requested.
        unsafe { create(1, &mut fbo) };
        bind(FBO, fbo);
        attach(FBO, COLOR0, TARGET, id, 1);
        assert_eq!(check(FBO), 0x8cd5);
        let read = || {
            let mut pixel = [0u8; 4];
            // SAFETY: one RGBA8 pixel and a live resident FBO table.
            unsafe {
                let frame = &*(api().framebuffer)();
                (frame.read)(0, 0, 1, 1, RGBA, U8, pixel.as_mut_ptr().cast())
            }
            expect(0);
            pixel
        };
        let before = read();
        let pending = target(UNIT);
        assert_eq!(read(), before);
        complete(pending, 171).unwrap();
        assert_eq!(read(), [171; 4]);
        attach(FBO, COLOR0, TARGET, id, 2);
        assert_eq!(read(), before);
    });
}

#[test]
fn spare_generation_is_bounded_and_preserves_live_snapshots() {
    let group = Mutex::default();
    let active = Arc::new(1u32);
    let captured = active.clone();
    let prior = reserve_retired(&group, active).unwrap();
    assert!(reserve_retired(&group, Arc::new(2)).is_none());
    // The device path must allocate afresh while any reader is alive.
    let pinned = Arc::try_unwrap(prior).unwrap_err();
    assert_eq!(*captured, 1);
    drop(captured);
    assert_eq!(Arc::try_unwrap(pinned).unwrap(), 1);
    let next = reserve_retired(&group, Arc::new(3)).unwrap();
    assert_eq!(Arc::strong_count(&next), 1);
    drop(next);
    assert_eq!(lock(&group).strong_count(), 0);
}

#[test]
fn single_level_publication_unpins_only_the_obsolete_texture_cache() {
    session(ES, |_| {
        let id = rgba();
        let parameter = gl!(c"glTexParameteri", extern "C" fn(u32, u32, i32));
        parameter(TARGET, MIN_FILTER, NEAREST);
        image(UNIT, id, 0);
        let captured = || current(|c| Ok(Some(c.textures.capture(0)?))).unwrap();
        let old = captured();
        let before = pixels(&old.level).to_vec();
        let write = target(UNIT);
        let slot = write.slot.clone();
        let stale = target(UNIT);
        assert!(lock(&slot).cached_sample.is_some());
        complete(write, 89).unwrap();
        assert!(lock(&slot).cached_sample.is_none());
        let new = captured();
        assert!(!Arc::ptr_eq(&new.level, &old.level));
        assert_eq!(pixels(&old.level), before);
        assert_eq!(&pixels(&new.level)[..4], &[89; 4]);
        assert_eq!(complete(stale, 27), Err(INVALID_OPERATION));
        assert!(lock(&slot).cached_sample.is_some());
        assert!(Arc::ptr_eq(&captured().level, &new.level));
    });
}
