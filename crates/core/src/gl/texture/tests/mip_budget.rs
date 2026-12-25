//! Host and native texture generations share one byte counter. Reserve
//! the same page-rounded tokens as a render plane, without a GPU.
use super::*;
use g31_linux::TextureCharge;

fn data(level: &Level) -> &[u8] {
    let Source::Owned(p) = &level.source else {
        panic!("unexpected device allocation")
    };
    &p.bytes
}

#[test]
fn a_retained_plane_cannot_evict_an_old_mip_or_its_chain_on_upload_failure() {
    let ctx = Session::open();
    named_texture();
    storage(TARGET, 3, RGBA8, 4, 4);
    let before = checked_capture().chain.clone().unwrap();
    let Source::Owned(base) = &before.levels[0].source else {
        panic!("expected base pixels")
    };
    let budget = base.budget.clone();
    let initial = budget.load(Ordering::Acquire);
    assert_eq!(initial, 4 * (16 + 4 + 1));
    let page = 4096;
    let held = TextureCharge::reserve(
        &budget,
        MAX_STORAGE,
        (MAX_STORAGE - page) as u32,
        page as u32,
    )
    .unwrap();
    let retain = held.clone();
    drop(held);
    // Nearly the whole last page remains free but no complete native
    // page fits. An unsuccessful reservation must roll back atomically.
    assert!(TextureCharge::reserve(&budget, MAX_STORAGE, 1, page as u32).is_err());
    assert_eq!(budget.load(Ordering::Acquire), MAX_STORAGE - page + initial);
    let filler = Pixels::allocate(&budget, page - initial).unwrap();
    let patch = [91u8, 72, 53, 34];
    // SAFETY: one tightly packed RGBA8 pixel. The original draw still
    // owns the whole mip chain and must keep its unchanged image.
    let upload = || unsafe { sub(TARGET, 1, 1, 1, 1, 1, RGBA, U8, patch.as_ptr().cast()) };
    let error = unsafe {
        let p = ((*table()).get_proc)(c"glGetError".as_ptr());
        assert!(!p.is_null());
        std::mem::transmute::<*const c_void, extern "C" fn() -> u32>(p)
    };
    upload();
    assert_eq!(error(), OUT_OF_MEMORY);
    assert_eq!(budget.load(Ordering::Acquire), MAX_STORAGE);
    assert!(Arc::ptr_eq(
        &before,
        checked_capture().chain.as_ref().unwrap()
    ));
    assert_eq!(data(&before.levels[1]), [0; 16]);
    drop(filler);
    drop(retain);
    upload();
    assert_eq!(error(), 0);
    let after = checked_capture().chain.clone().unwrap();
    assert!(Arc::ptr_eq(&before.levels[0], &after.levels[0]));
    assert!(Arc::ptr_eq(&before.levels[2], &after.levels[2]));
    assert_ne!(
        Arc::as_ptr(&before.levels[1]),
        Arc::as_ptr(&after.levels[1])
    );
    assert_eq!(data(&before.levels[1]), [0; 16]);
    assert_eq!(&data(&after.levels[1])[12..], &patch);
    assert_eq!(budget.load(Ordering::Acquire), initial + 16);
    drop(before);
    assert_eq!(budget.load(Ordering::Acquire), initial);
    drop(after);
    drop(ctx);
    assert_eq!(budget.load(Ordering::Acquire), 0);
}
