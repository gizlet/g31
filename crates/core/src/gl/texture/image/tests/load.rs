use super::*;

fn read(unit: u32, name: u32, level: i32) {
    gl!(c"glBindImageTexture", Bind)(unit, name, level, 0, 0, READ_ONLY, RGBA8);
    expect(0);
}
fn load(unit: u32) -> Result<Option<LoadPlan>> {
    current(|c| Ok(Some(LoadPlan::new(c, unit)))).unwrap()
}
fn required(unit: u32) -> LoadPlan {
    load(unit).unwrap().unwrap()
}
fn store(unit: u32) -> StorePlan {
    current(|c| StorePlan::new(c, unit)).unwrap()
}
fn write(level: i32, pixel: [u8; 4]) {
    let upload = gl!(
        c"glTexSubImage2D",
        unsafe extern "C" fn(u32, i32, i32, i32, i32, i32, u32, u32, *const c_void)
    );
    // SAFETY: exactly one RGBA8 pixel.
    unsafe { upload(TARGET, level, 0, 0, 1, 1, RGBA, U8, pixel.as_ptr().cast()) }
    expect(0);
}
fn first(plan: &LoadPlan) -> [u8; 4] {
    let Source::Owned(data) = &plan.0.previous.source else {
        panic!("unexpected GPU image")
    };
    data.bytes[..4].try_into().unwrap()
}

#[test]
fn source_selection_checks_the_access_mode_target_format_and_mip_window() {
    session(ES, |_| {
        let id = rgba();
        assert!(load(1).unwrap().is_none());
        assert_eq!(load(LIMIT).err(), Some(INVALID_VALUE));
        image(1, id, 0);
        assert_eq!(load(1).err(), Some(INVALID_OPERATION));
        let bind = gl!(c"glBindImageTexture", Bind);
        bind(1, id, 0, 1, 3, READ_WRITE, RGBA8);
        assert!(required(1).same_target(&store(1)));
        bind(1, id, 0, 0, 0, READ_ONLY, R32UI);
        assert_eq!(load(1).err(), Some(INVALID_OPERATION));
        let parameter = gl!(c"glTexParameteri", extern "C" fn(u32, u32, i32));
        parameter(TARGET, BASE_LEVEL, 1);
        parameter(TARGET, MAX_LEVEL, 1);
        for level in [0, 2, 3, i32::MAX] {
            read(1, id, level);
            assert!(load(1).unwrap().is_none());
        }
        read(1, id, 1);
        assert_eq!(required(1).size(), [6, 3]);
        let other = generate_name();
        immutable(other, R8, 13);
        read(1, other, 0);
        assert_eq!(load(1).err(), Some(INVALID_OPERATION));
        let tbo = generate_name();
        super::super::super::bind(buffer::TARGET, tbo);
        read(1, tbo, 0);
        assert_eq!(load(1).err(), Some(INVALID_OPERATION));
    });
}

#[test]
fn store_identity_uses_the_slot_and_level_and_cpu_replacement_preserves_the_pinned_source() {
    session(ES, |_| {
        let id = rgba();
        write(1, [1, 2, 3, 4]);
        read(1, id, 1);
        image(2, id, 1);
        image(3, id, 2);
        let old = required(1);
        assert!(old.same_target(&store(2)));
        assert!(!old.same_target(&store(3)));
        assert!(old.0.slot.try_lock().is_ok());
        assert!(current(|c| Ok(c.objects.try_lock().is_ok())));
        lock(&old.0.previous.gpu).key = Some((7, None, false));
        write(1, [5, 6, 7, 8]);
        let new = required(1);
        assert_ne!(first(&new), first(&old));
        assert_eq!(first(&old), [1, 2, 3, 4]);
        assert_eq!(first(&new), [5, 6, 7, 8]);
        assert!(!Arc::ptr_eq(&old.0.previous, &new.0.previous));
        assert!(old.same_target(&store(2)));
        assert_eq!(lock(&old.0.previous.gpu).key, Some((7, None, false)));
        assert!(lock(&new.0.previous.gpu).key.is_none());
        // Without a live capture the upload can edit in place. Invalidate
        // both caches even though the level need not change identity.
        lock(&new.0.previous.gpu).key = Some((9, None, false));
        drop(new);
        write(1, [3, 2, 1, 0]);
        let latest = required(1);
        assert!(lock(&latest.0.previous.gpu).key.is_none());
        assert_eq!(first(&latest), [3, 2, 1, 0]);
        assert_eq!(first(&old), [1, 2, 3, 4]);
    });
}

#[test]
fn deleting_and_reusing_a_shared_name_never_redirects_the_source_or_its_snapshot() {
    session(ES, |owner| {
        let gl = api();
        let id = rgba();
        write(2, [21, 22, 23, 24]);
        read(1, id, 2);
        let captured = required(1);
        // SAFETY: both contexts and all names stay live through use.
        let peer = unsafe { (gl.create)(ES, owner) };
        unsafe {
            assert!(!peer.is_null() && (gl.bind)(peer));
        }
        assert!(load(1).unwrap().is_none());
        read(1, id, 2);
        image(4, id, 2);
        assert!(captured.same_target(&store(4)));
        let delete = gl!(c"glDeleteTextures", unsafe extern "C" fn(i32, *const u32));
        // SAFETY: restore the owner before deleting its single texture.
        unsafe {
            assert!((gl.bind)(owner));
            delete(1, &id);
        }
        assert!(load(1).unwrap().is_none());
        immutable(id, RGBA8, 19);
        image(2, id, 2);
        let replacement = store(2);
        assert!(!captured.same_target(&replacement));
        assert_eq!(replacement.size(), [4, 1]);
        assert_eq!(captured.size(), [3, 1]);
        // SAFETY: only this thread owns the live contexts.
        unsafe {
            assert!((gl.bind)(peer));
        }
        assert_eq!(first(&required(1)), [21, 22, 23, 24]);
        read(1, id, 2);
        assert!(required(1).same_target(&replacement));
        read(1, 0, 0);
        assert!(load(1).unwrap().is_none());
        assert_eq!(first(&captured), [21, 22, 23, 24]);
        // SAFETY: drop the peer after restoring the external owner.
        unsafe {
            assert!((gl.bind)(owner));
            (gl.destroy)(peer);
        }
    });
}
