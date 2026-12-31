//! Capture the source level before issuing the job. Keep this plan in
//! Pending so a later texture upload sees a shared level and copies it.
use super::*;

impl<T, P> Cache<T, P> {
    fn load(&mut self, upload: impl FnOnce() -> Result<P>) -> Result<Arc<P>> {
        if let Some(plane) = &self.load_plane {
            return Ok(plane.clone());
        }
        let plane = Arc::new(upload()?);
        self.load_plane = Some(plane.clone());
        Ok(plane)
    }
}

impl LoadPlan {
    pub(in crate::gl) fn new(c: &mut Binding, unit: u32) -> Result<Option<Self>> {
        Ok(BoundLevel::capture(c, unit, Operation::Load)?.map(Self))
    }

    pub(in crate::gl) fn same_target(&self, store: &StorePlan) -> bool {
        self.0.level == store.level && Arc::ptr_eq(&self.0.slot, &store.slot)
    }

    pub(in crate::gl) fn size(&self) -> [u32; 2] {
        self.0.previous.size
    }

    pub(in crate::gl) fn prepare(&self, device: &Device) -> Result<PreparedLoad> {
        if device.is_lost() {
            return Err(0x507);
        }
        let level = &self.0.previous;
        let plane = match &level.source {
            // No CPU readback or mip materialization. local() keeps the
            // same BO in one file and imports it across shared contexts;
            // linear_view() decodes AFBC on demand if this immutable texture
            // was previously rendered to as an FBO color attachment.
            Source::Rendered(plane) => plane.local(device)?.linear_view()?,
            Source::Owned(_) => {
                // One page-charged upload per Level. Only this generation's
                // cache is locked; shared object and texture locks are free.
                let cached = lock(&level.gpu).load(|| {
                    let Source::Owned(pixels) = &level.source else {
                        unreachable!()
                    };
                    let plane = plane_like(device, level, &pixels.budget)?;
                    seed_word(device, level, &plane)?;
                    Ok(plane)
                })?;
                cached.local(device)?
            }
            Source::Blocks(_) | Source::External(_) => return Err(INVALID_OPERATION),
        };
        let [width, height] = self.size();
        if width == 0
            || height == 0
            || plane.size != [width, height]
            || plane.samples != 0
            || plane.format != framebuffer::fourcc_for_gl(level.internal)
            || !plane.offset.is_multiple_of(4)
            || !plane.stride.is_multiple_of(4)
            || u64::from(plane.stride) < u64::from(width) * 4
            || u64::from(plane.offset)
                + u64::from(height - 1) * u64::from(plane.stride)
                + u64::from(width) * 4
                > plane.buffer.size()
        {
            return Err(INVALID_OPERATION);
        }
        let read = plane
            .buffer
            .image_read_shared()
            .map_err(|_| INVALID_OPERATION)?;
        if device.is_lost() {
            return Err(0x507);
        }
        Ok(PreparedLoad { plane, _read: read })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g31_linux::TextureCharge;

    #[test]
    fn a_single_charged_plane_survives_sampler_changes_and_releases_on_replacement() {
        let budget = Arc::new(AtomicUsize::new(0));
        let used = || budget.load(Ordering::Acquire);
        let mut cache = Cache::<u32, Arc<TextureCharge>>::default();
        let reserve =
            || TextureCharge::reserve(&budget, 4096, 128, 4096).map_err(|_| OUT_OF_MEMORY);
        let sampler = |cache: &mut Cache<u32, Arc<TextureCharge>>, file, pixels| {
            cache
                .resolve(
                    (file, None, false),
                    4096,
                    Sampler::NEAREST,
                    SamplerParams::default(),
                    || {
                        Ok(blocks::gpu::View {
                            image: pixels,
                            charge: None,
                        })
                    },
                    |_, _| panic!("unexpected sampler rebind"),
                )
                .unwrap()
                .image
        };
        assert_eq!(sampler(&mut cache, 1, 41), 41);
        // An unsuccessful seed must leave the cache empty and return its
        // texture pages before the next attempt.
        assert_eq!(
            cache
                .load(|| {
                    let _plane = reserve()?;
                    Err(INVALID_OPERATION)
                })
                .err(),
            Some(INVALID_OPERATION)
        );
        assert_eq!(used(), 0);
        let first = cache.load(reserve).unwrap();
        assert_eq!(used(), 4096);
        assert_eq!(sampler(&mut cache, 1, 99), 41);
        assert_eq!(sampler(&mut cache, 2, 44), 44);
        let next = cache.load(|| panic!("unnecessary second upload")).unwrap();
        assert!(Arc::ptr_eq(&first, &next));
        assert_eq!(used(), 4096);
        drop(first);
        drop(cache);
        assert_eq!(used(), 4096);
        drop(next);
        assert_eq!(used(), 0);
    }
}
