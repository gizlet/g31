//! A linked program may outlive a render file. Keep a single bounded entry,
//! never a global device cache. Only immutable code may be shared in flight.
use super::*;
use crate::Status;
use g31_bifrost::vector::Kernel;
use std::sync::Mutex;

pub struct VectorKernel {
    shader: Kernel,
    allocations: Box<Mutex<Option<Cached>>>,
}
impl From<Kernel> for VectorKernel {
    fn from(shader: Kernel) -> Self {
        Self {
            shader,
            allocations: Box::default(),
        }
    }
}
impl std::ops::Deref for VectorKernel {
    type Target = Kernel;
    fn deref(&self) -> &Kernel {
        &self.shader
    }
}
struct Cached {
    code: Buffer,
    short: bool,
    job: Buffer,
    wls: Option<Buffer>,
    finish: Fence,
}
pub(super) struct Resources {
    pub job: Buffer,
    pub code: Buffer,
    pub wls: Option<Buffer>,
    pub upload: bool,
    short: bool,
}
impl VectorKernel {
    pub(super) fn acquire(
        &self,
        device: &Device,
        plan: Plan<'_>,
        mut allocate: impl FnMut(u32, MemoryKind) -> io::Result<Buffer>,
    ) -> io::Result<Resources> {
        // There are exactly two immutable instruction streams on a token.
        // Their identities are stable for the lifetime of this private cache.
        let short = !std::ptr::eq(self.shader.code(), plan.code());
        let (cached, ready) = {
            let mut slot = self.allocations.lock().unwrap_or_else(|e| e.into_inner());
            let prior = slot
                .as_ref()
                .filter(|p| p.finish.belongs_to(device) && !device.is_lost());
            let code = prior
                .filter(|p| {
                    p.short == short
                        && matches!(p.finish.status(), Status::Active | Status::Success)
                })
                .map(|p| p.code.clone());
            let ready = if prior.is_some_and(|p| p.finish.status() == Status::Success) {
                slot.take()
            } else {
                None
            };
            (code, ready)
        };
        let (mut job, mut wls) = ready.map_or((None, None), |p| (Some(p.job), p.wls));
        let upload = cached.is_none();
        let code = match cached {
            Some(b) => b,
            None => allocate(plan.code().len() as u32, MemoryKind::Code)?,
        };
        let mut data = |slot: &mut Option<Buffer>, bytes| {
            if let Some(mut b) = slot.take()
                && b.private_batch_storage(device, bytes, MemoryKind::Data)
            {
                b.mark_retired();
                return Ok(b);
            }
            allocate(bytes, MemoryKind::Data)
        };
        let job = data(&mut job, COMPUTE_BYTES as u32)?;
        let wls = (plan.wls_bytes() != 0)
            .then(|| data(&mut wls, plan.wls_bytes()))
            .transpose()?;
        Ok(Resources {
            job,
            code,
            wls,
            short,
            upload,
        })
    }
    pub(super) fn publish(&self, resources: Resources, finish: &Fence) {
        let Resources {
            code,
            short,
            job,
            wls,
            ..
        } = resources;
        // Never hold this mutex while dropping an old GEM allocation.
        let old = self
            .allocations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace(Cached {
                code,
                short,
                job,
                wls,
                finish: finish.clone(),
            });
        drop(old);
    }
}
impl Buffer {
    /// A private GL output may be overwritten in place only after all
    /// producer, snapshot, imported-alias and reader references have retired.
    pub fn reusable_vector_output(&mut self, device: &Device, bytes: u32, finish: &Fence) -> bool {
        !device.is_lost()
            && finish.belongs_to(device)
            && finish.status() == Status::Success
            && self.private_batch_storage(device, bytes, MemoryKind::Data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::submit::faults::{fixture, test_fence};
    use g31_bifrost::vector::{Op::*, Space::*};
    fn shader() -> VectorKernel {
        Kernel::new(
            [1, 1],
            1,
            &[
                X,
                Rem(0, 7),
                LocalX,
                Store(Shared, 2, [1; 4]),
                Barrier,
                Load(Shared, 2, 0),
                Store(Storage, 1, [5; 4]),
            ],
        )
        .unwrap()
        .into()
    }
    #[test]
    fn a_store_under_a_held_lease_drops_the_tile_checksums() {
        let d = fixture();
        let [color, words] =
            [1, 2].map(|i| Buffer::batch_fixture(&d, i, MemoryKind::Data, 64 * 64 * 4));
        let owner = color.begin_image_write(None).unwrap();
        color.mark_crc_submitted(&test_fence(&d, crate::Status::Success));
        assert!(color.has_valid_crc());
        let grid = ImageStoreGrid::new([1, 1], [1, 1]).unwrap();
        let image = crate::ImageStoreSource {
            buffer: &color,
            offset: 0,
            size: [64; 2],
            stride: 256,
        };
        // The bindings do not fit this kernel, so nothing is submitted.
        let stored =
            d.dispatch_vector_owned(&shader(), grid, &[], (&words, 0, 0), image, &owner, &[]);
        assert!(stored.is_err());
        assert!(!color.has_valid_crc());
        owner.complete();
    }

    fn get(k: &VectorKernel, d: &Device, base: u32, x: u32) -> Resources {
        let plan = k
            .plan(ImageStoreGrid::new([x, 1], k.local()).unwrap(), 1, 4)
            .unwrap();
        let mut h = base;
        k.acquire(d, plan, |n, kind| {
            h += 1;
            Ok(Buffer::batch_fixture(d, h, kind, n))
        })
        .unwrap()
    }
    #[test]
    fn only_successful_private_storage_is_recycled_and_code_requires_the_right_variant() {
        let k = shader();
        let d = fixture();
        let a = get(&k, &d, 10, 7);
        assert!(a.upload);
        let code = a.code.generation();
        let job = a.job.generation();
        let pin = a.wls.clone();
        k.publish(a, &test_fence(&d, Status::Success));
        let b = get(&k, &d, 20, 9);
        assert!(!b.upload);
        assert_eq!(b.code.generation(), code);
        assert_eq!(b.job.generation(), job);
        assert_ne!(
            b.wls.as_ref().unwrap().generation(),
            pin.unwrap().generation()
        );
        k.publish(b, &test_fence(&d, Status::Active));
        let c = get(&k, &d, 30, 7);
        assert!(!c.upload);
        assert_eq!(c.code.generation(), code);
        assert_ne!(c.job.generation(), job);
        let next = c.job.generation();
        k.publish(c, &test_fence(&d, Status::Success));
        let long = get(&k, &d, 40, 15);
        assert!(long.upload);
        assert_ne!(long.code.generation(), code);
        assert_eq!(long.job.generation(), next);
        k.publish(long, &test_fence(&d, Status::Failed(libc::EIO)));
        let after = get(&k, &d, 50, 15);
        assert!(after.upload);
        assert_ne!(after.job.generation(), next);
        k.publish(after, &test_fence(&d, Status::Success));
        let other = fixture();
        let foreign = get(&k, &other, 60, 15);
        assert!(foreign.upload);
        assert_eq!(foreign.job.file_id(), other.id());
    }
    #[test]
    fn live_readers_foreign_fences_and_wrong_sizes_cannot_reuse_gl_results() {
        let d = fixture();
        let other = fixture();
        let mut b = Buffer::batch_fixture(&d, 15, MemoryKind::Data, 4096);
        let f = test_fence(&d, Status::Success);
        let pin = b.clone();
        assert!(!b.reusable_vector_output(&d, 4096, &f));
        drop(pin);
        assert!(!b.reusable_vector_output(&d, 8192, &f));
        assert!(!b.reusable_vector_output(&d, 4096, &test_fence(&other, Status::Success)));
        assert!(!b.reusable_vector_output(&d, 4096, &test_fence(&d, Status::Active)));
        let read = b.image_read().unwrap();
        assert!(!b.reusable_vector_output(&d, 4096, &f));
        drop(read);
        assert!(b.reusable_vector_output(&d, 4096, &f));
    }
}
