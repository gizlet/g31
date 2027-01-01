//! Budget the original compressed levels, staging conversion and immutable
//! GPU storage independently. Raw blocks stay in their original GL levels.
use super::super::{Level, MAX_STORAGE, Pixels, Source, mip_extent};
use super::Spec;
pub(in crate::gl::texture) use g31_linux::TextureCharge as Charge;
use g31_linux::{BlockSupport, Filter, Sampler, TextureFormat, texture_bytes};
use std::{io, sync::Arc};
const INVALID: io::ErrorKind = io::ErrorKind::InvalidInput;
const OOM: io::ErrorKind = io::ErrorKind::OutOfMemory;
const MAX_LEVELS: usize = 15;

#[derive(Clone)]
pub(in crate::gl::texture) struct View<T> {
    pub image: T,
    pub charge: Option<Arc<Charge>>,
}
impl<T> View<T> {
    pub(in crate::gl::texture) fn rebind(
        &self,
        page: u32,
        make: impl FnOnce(&T, Option<&Arc<Charge>>) -> io::Result<T>,
    ) -> io::Result<Self> {
        let charge = self
            .charge
            .as_ref()
            .map(|owner| owner.descriptor(page))
            .transpose()?;
        Ok(Self {
            image: make(&self.image, charge.as_ref())?,
            charge,
        })
    }
}

pub(in crate::gl::texture) fn select(
    spec: Spec,
    sampler: Sampler,
    caps: BlockSupport,
) -> io::Result<TextureFormat> {
    let linear = sampler.min == Filter::Linear
        || sampler.mag == Filter::Linear
        || sampler.mip == Some(Filter::Linear);
    if caps.sampled && (!linear || caps.filterable) {
        return Ok(TextureFormat::Block(spec.format));
    }
    // Nothing here decodes BPTC.
    Ok(g31_blocks::decoded_format(spec.format, spec.srgb).ok_or(INVALID)?)
}

/// The texels of one image in the format that `select` chose instead.
pub(in crate::gl::texture) fn decode(
    spec: Spec,
    format: TextureFormat,
    image: &Level,
) -> io::Result<Vec<u8>> {
    let Source::Blocks(blocks) = &image.source else {
        return Err(INVALID.into());
    };
    let mut texels = vec![0; format.level_bytes(image.size).map_err(|_| INVALID)?];
    let actual = g31_blocks::decode(
        spec.format,
        spec.srgb,
        image.size,
        &blocks.bytes,
        &mut texels,
    )
    .map_err(|_| INVALID)?;
    if actual != format {
        return Err(INVALID.into());
    }
    Ok(texels)
}

pub(in crate::gl::texture) fn upload<T>(
    levels: &[Arc<Level>],
    format: TextureFormat,
    page: u32,
    send: impl FnOnce(&[&[u8]], &Arc<Charge>) -> io::Result<T>,
) -> io::Result<View<T>> {
    let first = levels.first().ok_or(INVALID)?;
    let spec = first.block().ok_or(INVALID)?;
    let Source::Blocks(base) = &first.source else {
        return Err(INVALID.into());
    };
    let native = format == TextureFormat::Block(spec.format);
    if levels.len() > MAX_LEVELS
        || !format.valid(spec.srgb)
        || !native && Some(format) != g31_blocks::decoded_format(spec.format, spec.srgb)
    {
        return Err(INVALID.into());
    }
    let bytes = texture_bytes(first.size, levels.len(), format)?;
    let mut sources = [&[][..]; MAX_LEVELS];
    for (i, level) in levels.iter().enumerate() {
        let Source::Blocks(pixels) = &level.source else {
            return Err(INVALID.into());
        };
        if level.size != mip_extent(first.size, i)
            || level.block() != Some(spec)
            || !Arc::ptr_eq(&base.budget, &pixels.budget)
            || pixels.bytes.len() != spec.format.level_bytes(level.size).map_err(|_| INVALID)?
        {
            return Err(INVALID.into());
        }
        sources[i] = &pixels.bytes;
    }

    // Reserve the GEM footprint before allocating staging data. On any
    // failure all reservations unwind, leaving the recorded levels intact.
    let charge = Charge::reserve(&base.budget, MAX_STORAGE, bytes, page)?;
    let mut scratch = Vec::new();
    if !native {
        scratch.try_reserve_exact(levels.len()).map_err(|_| OOM)?;
        for (level, src) in levels.iter().zip(&sources) {
            let n = format.level_bytes(level.size).map_err(|_| INVALID)?;
            let mut data = Pixels::allocate(&base.budget, n).map_err(|_| OOM)?;
            let actual =
                g31_blocks::decode(spec.format, spec.srgb, level.size, src, &mut data.bytes)
                    .map_err(|_| INVALID)?;
            if actual != format {
                return Err(INVALID.into());
            }
            scratch.push(data);
        }
        for (dst, pixels) in sources.iter_mut().zip(&scratch) {
            *dst = &pixels.bytes;
        }
    }
    let image = send(&sources[..levels.len()], &charge)?;
    Ok(View {
        image,
        charge: Some(charge),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gl::texture::{Cache, blocks::spec};
    use g31_linux::{BlockFormat, SamplerParams};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const PAGE: u32 = 4096;
    const SIZE: [u32; 2] = [37, 19];

    fn level(token: u32, budget: &Arc<AtomicUsize>, size: [u32; 2], mip: usize) -> Arc<Level> {
        let format = spec(token).unwrap().format;
        let mut bytes = Pixels::allocate(budget, format.level_bytes(size).unwrap()).unwrap();
        for (n, b) in bytes
            .bytes
            .chunks_exact_mut(format.block_bytes() as usize)
            .enumerate()
        {
            let seed = ((n + mip) & 7) as u8;
            if matches!(format, BlockFormat::Astc { .. }) {
                // One-partition direct RGBA endpoints with a 4x4 weight grid.
                let mut bits = 0x42u128 | (12 << 13);
                for (i, value) in [32 + seed, 224, 64, 194, 90, 186, 230, 44]
                    .iter()
                    .enumerate()
                {
                    bits |= u128::from(*value) << (17 + 8 * i);
                }
                for i in 0..16u32 {
                    bits |= u128::from(i % 4) << (126 - 2 * i);
                }
                b.copy_from_slice(&bits.to_le_bytes());
            } else {
                for chunk in b.as_chunks_mut::<8>().0 {
                    chunk[0] = 0xc0 + seed;
                    chunk[1] = 0x40;
                }
            }
        }
        Arc::new(Level::new(size, token, Source::Blocks(bytes)))
    }

    fn chain(token: u32, budget: &Arc<AtomicUsize>) -> Vec<Arc<Level>> {
        (0..6)
            .map(|i| level(token, budget, mip_extent(SIZE, i), i))
            .collect()
    }
    fn raw(level: &Level) -> &[u8] {
        let Source::Blocks(p) = &level.source else {
            unreachable!()
        };
        &p.bytes
    }

    fn capacity(format: TextureFormat, page: u32) -> usize {
        (texture_bytes(SIZE, 6, format).unwrap() as usize).next_multiple_of(page as usize)
    }

    #[test]
    fn sample_and_filter_gates_choose_native_or_lossless_decoded_mips_on_every_required_format() {
        let mut count = 0;
        for token in (0x9270..=0x9279)
            .chain(0x93b0..=0x93bd)
            .chain(0x93d0..=0x93dd)
            .chain(0x8dbb..=0x8dbe)
        {
            count += 1;
            let spec = spec(token).unwrap();
            let block = TextureFormat::Block(spec.format);
            let fallback = match token {
                0x9270 | 0x8dbb => TextureFormat::R16Unorm,
                0x9271 | 0x8dbc => TextureFormat::R16Snorm,
                0x9272 | 0x8dbd => TextureFormat::Rg16Unorm,
                0x9273 | 0x8dbe => TextureFormat::Rg16Snorm,
                0x93b0..=0x93bd => TextureFormat::Rgba16Float,
                _ => TextureFormat::Rgba8,
            };
            let sample = BlockSupport {
                sampled: true,
                ..Default::default()
            };
            let full = BlockSupport {
                filterable: true,
                ..sample
            };
            let partial = BlockSupport {
                sampled: false,
                renderable: true,
                storage: true,
                ..full
            };
            for sampler in [
                Sampler::NEAREST,
                Sampler {
                    min: Filter::Linear,
                    ..Sampler::NEAREST
                },
                Sampler {
                    mag: Filter::Linear,
                    ..Sampler::NEAREST
                },
                Sampler {
                    mip: Some(Filter::Linear),
                    ..Sampler::NEAREST
                },
            ] {
                assert_eq!(select(spec, sampler, full).unwrap(), block);
                assert_eq!(select(spec, sampler, partial).unwrap(), fallback);
                assert_eq!(
                    select(spec, sampler, sample).unwrap(),
                    if sampler == Sampler::NEAREST {
                        block
                    } else {
                        fallback
                    }
                );
            }
            let budget = Arc::new(AtomicUsize::new(0));
            let levels = chain(token, &budget);
            let original = budget.load(Ordering::Acquire);
            let backup = levels
                .iter()
                .map(|level| raw(level).to_vec())
                .collect::<Vec<_>>();
            for caps in [full, BlockSupport::default()] {
                let format = select(spec, Sampler::NEAREST, caps).unwrap();
                let gpu = capacity(format, PAGE);
                let view = upload(&levels, format, PAGE, |src, _| {
                    assert_eq!(src.len(), 6);
                    let mut temporary = 0;
                    for (i, bytes) in src.iter().enumerate() {
                        assert_eq!(bytes.len(), format.level_bytes(levels[i].size).unwrap());
                        if format == block {
                            assert!(std::ptr::eq(*bytes, raw(&levels[i])));
                        } else {
                            temporary += bytes.len();
                            match token {
                                0x9271 | 0x9273 | 0x8dbc | 0x8dbe => {
                                    assert!(i16::from_le_bytes(bytes[..2].try_into().unwrap()) < 0)
                                }
                                0x93b0..=0x93bd if i == 0 => {
                                    assert_eq!(bytes[..2], 0x3004u16.to_le_bytes())
                                }
                                0x93d0..=0x93dd => {
                                    assert_eq!(bytes[..4], [32 + i as u8, 64, 90, 230])
                                }
                                _ => (),
                            }
                        }
                    }
                    assert_eq!(budget.load(Ordering::Acquire), original + gpu + temporary);
                    Ok(())
                })
                .unwrap();
                assert_eq!(budget.load(Ordering::Acquire), original + gpu);
                drop(view);
                assert_eq!(budget.load(Ordering::Acquire), original);
                for (i, level) in levels.iter().enumerate() {
                    assert_eq!(raw(level), &backup[i]);
                }
            }
            drop(levels);
            assert_eq!(budget.load(Ordering::Acquire), 0);
        }
        assert_eq!(count, 42);
    }

    #[test]
    fn failed_upload_unwinds_both_page_charge_and_partial_decode() {
        let budget = Arc::new(AtomicUsize::new(0));
        let levels = chain(0x93b0, &budget);
        let raw = budget.load(Ordering::Acquire);
        let format = TextureFormat::Rgba16Float;
        for page in [4096, 65536] {
            let gpu = capacity(format, page);
            // One byte short on the last scratch allocation.
            let scratch = levels
                .iter()
                .map(|l| format.level_bytes(l.size).unwrap())
                .sum::<usize>();
            for available in [gpu - 1, gpu + scratch - 1] {
                let prior = MAX_STORAGE - available;
                budget.store(prior, Ordering::Release);
                let fail = upload::<()>(&levels, format, page, |_, _| {
                    panic!("published an over-budget upload")
                });
                assert!(matches!(fail,Err(e) if e.kind()==OOM));
                assert_eq!(budget.load(Ordering::Acquire), prior);
            }
            budget.store(raw, Ordering::Release);
            let failure = upload::<()>(&levels, format, page, |_, _| {
                Err(io::ErrorKind::WouldBlock.into())
            });
            assert!(failure.is_err());
            assert_eq!(budget.load(Ordering::Acquire), raw);
            let view = upload(&levels, format, page, |_, _| Ok(())).unwrap();
            assert_eq!(budget.load(Ordering::Acquire), raw + gpu);
            let bad = view.rebind(page, |_, _| Err(io::ErrorKind::Other.into()));
            assert!(bad.is_err());
            assert_eq!(budget.load(Ordering::Acquire), raw + gpu);
            drop(view);
            assert_eq!(budget.load(Ordering::Acquire), raw);
        }
        drop(levels);
        assert_eq!(budget.load(Ordering::Acquire), 0);
    }

    #[test]
    fn shared_views_outlive_cache_replacements_without_pinning_old_descriptors() {
        let budget = Arc::new(AtomicUsize::new(0));
        let levels = chain(0x9273, &budget);
        let original = budget.load(Ordering::Acquire);
        let fmt = TextureFormat::Rg16Snorm;
        let gpu = capacity(fmt, PAGE);
        let page = PAGE as usize;
        let mut cache = Cache::<u32>::default();
        let cold = Cell::new(0);
        let rebound = Cell::new(0);
        let resolve = |cache: &mut Cache<u32>, id, format, bias| {
            cache.resolve(
                (id, Some(format), false),
                PAGE,
                Sampler::NEAREST,
                SamplerParams {
                    bias,
                    ..Default::default()
                },
                || {
                    upload(&levels, format, PAGE, |_, _| {
                        cold.set(cold.get() + 1);
                        Ok(cold.get())
                    })
                },
                |n, charge| {
                    assert!(charge.is_some());
                    rebound.set(rebound.get() + 1);
                    Ok(*n)
                },
            )
        };
        let first = resolve(&mut cache, 1, fmt, 0.).unwrap();
        let second = resolve(&mut cache, 1, fmt, 1.).unwrap();
        assert_eq!(budget.load(Ordering::Acquire), original + gpu + page);
        for bias in [0., 1., 0., 1.] {
            let hit = resolve(&mut cache, 1, fmt, bias).unwrap();
            assert_eq!(hit.image, first.image);
        }
        assert_eq!((cold.get(), rebound.get()), (1, 1));
        drop((first, second));
        // Rebind twice after the original sampler was evicted. The next
        // view keeps only the original allocation and its own descriptor.
        let queued = resolve(&mut cache, 1, fmt, 2.).unwrap();
        for bias in [3., 4., 5.] {
            drop(resolve(&mut cache, 1, fmt, bias).unwrap());
        }
        assert_eq!(budget.load(Ordering::Acquire), original + gpu + 3 * page);
        let native = TextureFormat::Block(BlockFormat::EacRg11Snorm);
        let new_gpu = capacity(native, PAGE);
        let elected = resolve(&mut cache, 1, native, 5.).unwrap();
        assert_ne!(queued.image, elected.image);
        assert_eq!(
            budget.load(Ordering::Acquire),
            original + gpu + page + new_gpu
        );
        drop(elected);
        let another = resolve(&mut cache, 2, native, 5.).unwrap();
        assert_eq!(another.image, 3);
        drop((another, cache, levels));
        assert_eq!(budget.load(Ordering::Acquire), gpu + page);
        drop(queued);
        assert_eq!(budget.load(Ordering::Acquire), 0);
    }

    #[test]
    fn malformed_mip_chains_and_mixed_share_groups_fail_before_staging() {
        let budget = Arc::new(AtomicUsize::new(0));
        let other = Arc::new(AtomicUsize::new(0));
        let mut levels = chain(0x9274, &budget);
        let fail = |levels: &[Arc<Level>], format| {
            let old = budget.load(Ordering::Acquire);
            let result = upload::<()>(levels, format, PAGE, |_, _| panic!("invalid upload"));
            assert!(matches!(result,Err(e) if e.kind()==INVALID));
            assert_eq!(budget.load(Ordering::Acquire), old);
        };
        fail(&[], TextureFormat::Rgba8);
        fail(&levels, TextureFormat::R16Unorm);
        levels.swap(3, 4);
        fail(&levels, TextureFormat::Rgba8);
        levels.swap(3, 4);
        for invalid in [
            level(0x9275, &budget, [1, 1], 5),
            level(0x9274, &other, [1, 1], 5),
            Arc::new(Level::new(
                [1, 1],
                0x9274,
                Source::Blocks(Pixels::allocate(&budget, 7).unwrap()),
            )),
        ] {
            levels[5] = invalid;
            fail(&levels, TextureFormat::Rgba8);
        }
        drop(levels);
        assert_eq!(budget.load(Ordering::Acquire), 0);
        assert_eq!(other.load(Ordering::Acquire), 0);
    }
    #[test]
    fn blocks_that_nothing_decodes_are_for_the_gpu() {
        for token in 0x8e8c..=0x8e8f {
            let spec = spec(token).unwrap();
            let native = BlockSupport {
                sampled: true,
                filterable: true,
                ..Default::default()
            };
            let found = select(spec, Sampler::NEAREST, native).unwrap();
            assert_eq!(found, TextureFormat::Block(spec.format));
            assert!(select(spec, Sampler::NEAREST, BlockSupport::default()).is_err());
        }
    }
}
