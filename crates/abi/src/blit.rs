//! Synchronous GL blits across a vendor's default surfaces and core-owned
//! user FBOs. Surface guards pin the exact images through the callback.
use crate::{FrameApi, Handle};
use std::{
    ptr,
    sync::{Arc, Mutex},
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub src: [i32; 4],
    pub dst: [i32; 4],
    pub mask: u32,
    pub filter: u32,
}

impl Request {
    /// Validate before a vendor acquires native back buffers or flushes work.
    pub fn validate(&self) -> Result<(), u32> {
        if self.mask & !0x4500 != 0 {
            return Err(0x501); // INVALID_VALUE
        }
        match self.filter {
            0x2600 => Ok(()),                           // NEAREST
            0x2601 if self.mask & 0x500 == 0 => Ok(()), // LINEAR, color only
            0x2601 => Err(0x502),                       // INVALID_OPERATION
            _ => Err(0x500),                            // INVALID_ENUM
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Target {
    pub storage: Handle,
    pub depth: Handle,
    pub size: [u32; 2],
    pub stride: u32,
    pub format: u32,
}

/// Lock distinct surfaces in address order, or acquire one shared image
/// once for both ends. Never request an unused default back buffer.
/// Preserve default depth/stencil only when modified by a successful
/// copy. The completion closure runs while that image is still pinned.
///
/// `FRAME_DECLINED` means that nothing has happened, because the default
/// framebuffer has a pass that the vendor has to finish first.
///
/// # Safety
/// The owner must supply handles belonging to this resident core and
/// keep them valid while the corresponding mutex is held.
pub unsafe fn submit<T>(
    api: &FrameApi,
    req: Request,
    read: Option<&Arc<Mutex<T>>>,
    draw: Option<&Arc<Mutex<T>>>,
    image: impl FnMut(&mut T) -> Result<Target, u32>,
    complete: impl FnOnce(&mut T),
) -> u32 {
    if let Err(error) = req.validate() {
        return error;
    }
    if req.mask == 0 {
        return 0;
    }
    let read = read.filter(|_| !(api.bound)(true));
    let draw = draw.filter(|_| !(api.bound)(false));
    with_targets(
        read,
        draw,
        image,
        |r, d| {
            let mut written = 0;
            // SAFETY: both optional targets borrow from the locked surfaces.
            // The output word is private to this synchronous invocation.
            let result = unsafe {
                (api.blit)(
                    req,
                    r.map_or(ptr::null(), ptr::from_ref),
                    d.map_or(ptr::null(), ptr::from_ref),
                    &mut written,
                )
            };
            if result == 0 {
                Ok(written & req.mask)
            } else {
                Err(result)
            }
        },
        complete,
    )
    .err()
    .unwrap_or(0)
}

fn with_targets<T>(
    read: Option<&Arc<Mutex<T>>>,
    draw: Option<&Arc<Mutex<T>>>,
    mut image: impl FnMut(&mut T) -> Result<Target, u32>,
    call: impl FnOnce(Option<&Target>, Option<&Target>) -> Result<u32, u32>,
    complete: impl FnOnce(&mut T),
) -> Result<(), u32> {
    match (read, draw) {
        (None, None) => call(None, None).map(|_| ()),
        (Some(r), Some(d)) if !Arc::ptr_eq(r, d) => {
            let reverse = Arc::as_ptr(r) > Arc::as_ptr(d);
            let (first, second) = if reverse { (d, r) } else { (r, d) };
            let mut one = first.lock().unwrap_or_else(|e| e.into_inner());
            let mut two = second.lock().unwrap_or_else(|e| e.into_inner());
            let (src, dst) = if reverse {
                (&mut *two, &mut *one)
            } else {
                (&mut *one, &mut *two)
            };
            let a = image(src)?;
            let b = image(dst)?;
            if call(Some(&a), Some(&b))? & 0x500 != 0 {
                complete(dst);
            }
            Ok(())
        }
        (Some(surface), _) | (_, Some(surface)) => {
            let mut guard = surface.lock().unwrap_or_else(|e| e.into_inner());
            let target = image(&mut guard)?;
            let written = call(read.map(|_| &target), draw.map(|_| &target))?;
            if draw.is_some() && written & 0x500 != 0 {
                complete(&mut guard);
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_before_requesting_native_images() {
        let mut req = Request {
            src: [0; 4],
            dst: [0; 4],
            mask: 0,
            filter: 0x2600,
        };
        assert_eq!(req.validate(), Ok(()));
        req.filter = 0x2601;
        req.mask = 0x4000;
        assert_eq!(req.validate(), Ok(()));
        req.mask |= 0x100;
        assert_eq!(req.validate(), Err(0x502));
        req.filter = 0x2600;
        assert_eq!(req.validate(), Ok(()));
        req.mask = 1;
        assert_eq!(req.validate(), Err(0x501));
        req.filter = 0x2700;
        req.mask = 0;
        assert_eq!(req.validate(), Err(0x500));
    }

    #[derive(Default)]
    struct Surface {
        generation: u32,
        acquired: u32,
        writes: u32,
    }

    fn target(s: &mut Surface) -> Result<Target, u32> {
        s.acquired += 1;
        Ok(Target {
            storage: ptr::null_mut(),
            depth: ptr::null_mut(),
            size: [7, 11],
            stride: 64,
            format: s.generation,
        })
    }

    #[test]
    fn opposite_lock_orders_preserve_roles_and_complete_under_lock() {
        let a = Arc::new(Mutex::new(Surface {
            generation: 1,
            ..Default::default()
        }));
        let b = Arc::new(Mutex::new(Surface {
            generation: 2,
            ..Default::default()
        }));
        for (read, draw, expected) in [(&a, &b, [1, 2]), (&b, &a, [2, 1]), (&a, &a, [1, 1])] {
            with_targets(
                Some(read),
                Some(draw),
                target,
                |r, d| {
                    assert_eq!([r.unwrap().format, d.unwrap().format], expected);
                    assert!(read.try_lock().is_err() && draw.try_lock().is_err());
                    Ok(0x100)
                },
                |dst| {
                    assert!(draw.try_lock().is_err());
                    assert_eq!(dst.generation, expected[1]);
                    dst.writes += 1;
                },
            )
            .unwrap();
        }
        let a = a.lock().unwrap();
        let b = b.lock().unwrap();
        assert_eq!((a.acquired, a.writes, b.acquired, b.writes), (3, 2, 2, 1));
    }

    #[test]
    fn only_written_depth_or_stencil_can_initialize_the_default_depth_plane() {
        let read = Arc::new(Mutex::new(Surface::default()));
        let draw = Arc::new(Mutex::new(Surface::default()));
        for source in [None, Some(&read), Some(&draw)] {
            for written in [0, 0x4000, 0x100, 0x400, 0x4500] {
                draw.lock().unwrap().writes = 0;
                with_targets(
                    source,
                    Some(&draw),
                    target,
                    |_, _| Ok(written),
                    |s| s.writes += 1,
                )
                .unwrap();
                assert_eq!(draw.lock().unwrap().writes, u32::from(written & 0x500 != 0));
                assert_eq!(read.lock().unwrap().writes, 0);
            }
        }
    }

    #[test]
    fn no_default_image_or_failed_transfers_cannot_publish_depth() {
        let s = Arc::new(Mutex::new(Surface::default()));
        let no_write = |_: &mut Surface| panic!("unexpected destination commit");
        with_targets(
            None,
            None,
            target,
            |r, d| {
                assert!(r.is_none() && d.is_none());
                Ok(0x500)
            },
            no_write,
        )
        .unwrap();
        with_targets(
            Some(&s),
            None,
            target,
            |r, d| {
                assert!(r.is_some() && d.is_none());
                Ok(0x100)
            },
            no_write,
        )
        .unwrap();
        let failed = with_targets(
            None,
            Some(&s),
            target,
            |r, d| {
                assert!(r.is_none() && d.is_some());
                Err(0x507)
            },
            no_write,
        );
        assert_eq!(failed, Err(0x507));
        let failed = with_targets(
            Some(&s),
            Some(&s),
            |_| Err(0x505),
            |_, _| unreachable!(),
            no_write,
        );
        assert_eq!(failed, Err(0x505));
        with_targets(
            None,
            Some(&s),
            target,
            |_, _| Ok(0x400),
            |dst| dst.writes += 1,
        )
        .unwrap();
        assert_eq!(s.lock().unwrap().writes, 1);
    }
}
