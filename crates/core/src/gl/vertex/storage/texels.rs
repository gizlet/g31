//! Collect one texture buffer slice and only its live GPU producers.
//! Never wait, map a BO or perform GPU work with a shared store locked.
use super::*;
use crate::gl::texture::TexelCache;

pub(in crate::gl) struct Pending {
    start: Instant,
    span: Range<usize>,
    writers: Vec<Arc<Write>>,
}

fn lost(c: &Binding) -> bool {
    c.inputs.submission_failed
        || c.inputs.storage.failed.load(Ordering::Acquire)
        || c.frames.device.as_ref().is_some_and(Device::is_lost)
}
impl TextureStore {
    pub(in crate::gl) fn capture_texels<T>(
        &self,
        c: &Binding,
        range: Option<(usize, usize)>,
        stride: usize,
        limit: usize,
        capture: impl FnOnce(&[u8], Option<&mut TexelCache>) -> Result<T>,
    ) -> Result<(T, Option<Pending>)> {
        let start = Instant::now();
        if lost(c) {
            return Err(CONTEXT_LOST);
        }
        let mut store = lock(&self.0);
        let (offset, size) = range.unwrap_or((0, store.data.len()));
        if store.mapping.is_some()
            || stride == 0
            || size < stride
            || offset
                .checked_add(size)
                .is_none_or(|end| end > store.data.len())
            || store.writes.len() > MAX_PENDING
        {
            return Err(INVALID_OPERATION);
        }
        let n = (size / stride).min(limit) * stride;
        let span = offset..offset + n;
        let mut writers = Vec::new();
        if !store.writes.is_empty() {
            writers
                .try_reserve_exact(store.writes.len())
                .map_err(|_| OUT_OF_MEMORY)?;
            writers.extend(
                store
                    .writes
                    .iter()
                    .filter(|w| w.target.start < span.end && span.start < w.target.end)
                    .cloned(),
            );
        }
        let Bytes { data, texels, .. } = &mut *store;
        let value = capture(&data[span.clone()], writers.is_empty().then_some(texels))?;
        drop(store);
        if lost(c) {
            return Err(CONTEXT_LOST);
        }
        Ok((
            value,
            (!writers.is_empty()).then_some(Pending {
                start,
                span,
                writers,
            }),
        ))
    }
}

impl Pending {
    pub(in crate::gl) fn resolve(self, c: &Binding, bytes: &mut [u8]) -> Result<()> {
        let result = resolve(
            self.span,
            bytes,
            &self.writers,
            |w| &w.target,
            |w| w.wait(TIMEOUT.saturating_sub(self.start.elapsed())),
            |w, range, out| {
                indirect::pieces(&range, &w.target, w.projection.as_ref(), |at, to, n| {
                    w.buffer.read(at as u64, &mut out[to..to + n]).map_err(|e| {
                        if e.kind() == std::io::ErrorKind::OutOfMemory {
                            OUT_OF_MEMORY
                        } else {
                            w.failed.store(true, Ordering::Release);
                            CONTEXT_LOST
                        }
                    })
                })
            },
        );
        if lost(c)
            || matches!(result, Err(CONTEXT_LOST))
            || result.as_ref().is_ok_and(|used| {
                self.writers
                    .iter()
                    .zip(used)
                    .any(|(w, &live)| live && w.failed.load(Ordering::Acquire))
            })
        {
            c.inputs.storage.failed.store(true, Ordering::Release);
            return Err(CONTEXT_LOST);
        }
        result.map(|_| ())
    }
}

fn resolve<W>(
    span: Range<usize>,
    bytes: &mut [u8],
    writers: &[W],
    target: impl Fn(&W) -> &Range<usize>,
    mut wait: impl FnMut(&W) -> Result<()>,
    mut read: impl FnMut(&W, Range<usize>, &mut [u8]) -> Result<()>,
) -> Result<[bool; MAX_PENDING]> {
    if bytes.len() != span.len() || writers.len() > MAX_PENDING {
        return Err(INVALID_OPERATION);
    }
    // At most two endpoints per producer. The number of spans is bounded
    // independently of the byte size of the texture or original buffer.
    let mut cuts = [0; 2 + 2 * MAX_PENDING];
    cuts[..2].copy_from_slice(&[span.start, span.end]);
    let mut n = 2;
    for w in writers {
        let r = target(w);
        let lo = r.start.max(span.start);
        let hi = r.end.min(span.end);
        if lo < hi {
            cuts[n] = lo;
            cuts[n + 1] = hi;
            n += 2;
        }
    }
    cuts[..n].sort_unstable();
    let mut ready = [false; MAX_PENDING];
    for pair in cuts[..n].windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if a == b {
            continue;
        }
        let Some(owner) = writers.iter().rposition(|w| target(w).contains(&a)) else {
            continue;
        };
        let w = &writers[owner];
        if !ready[owner] {
            wait(w)?;
            ready[owner] = true;
        }
        read(w, a..b, &mut bytes[a - span.start..b - span.start])?;
    }
    Ok(ready)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_only_the_last_writer_of_each_frozen_byte() {
        let mut seed = 0x8c2a0103u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as usize
        };
        for count in 1..=MAX_PENDING {
            for _ in 0..16 {
                let mut expected = [0u8; 256];
                let mut writers = Vec::new();
                for n in 1..=count {
                    let start = next() % expected.len();
                    let end = (start + next() % 90).min(expected.len());
                    expected[start..end].fill(n as u8);
                    writers.push((n, start..end));
                }
                let mut result = [0u8; 80];
                let mut fetched = [false; 256];
                let mut waited = [false; MAX_PENDING];
                let ready = resolve(
                    64..144,
                    &mut result,
                    &writers,
                    |w| &w.1,
                    |(id, _)| {
                        assert!(!std::mem::replace(&mut waited[id - 1], true));
                        Ok(())
                    },
                    |(id, span), range, out| {
                        assert!(span.start <= range.start && range.end <= span.end);
                        for (at, byte) in range.zip(out) {
                            assert!((64..144).contains(&at));
                            assert!(!std::mem::replace(&mut fetched[at], true));
                            assert_eq!(expected[at], *id as u8);
                            *byte = *id as u8;
                        }
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(ready, waited);
                assert_eq!(result, expected[64..144]);
                for (i, &waited) in ready[..count].iter().enumerate() {
                    assert_eq!(waited, result.contains(&(i as u8 + 1)));
                }
            }
        }
    }

    #[test]
    fn an_obsolete_producer_is_skipped_and_a_live_failure_stops_reads() {
        let mut dst = [0; 16];
        let writes = [0..90, 50..71, 71..73, 73..80];
        for code in [OUT_OF_MEMORY, CONTEXT_LOST] {
            let got = resolve(
                64..80,
                &mut dst,
                &writes,
                |w| w,
                |w| {
                    assert!(matches!(w.start, 50 | 71));
                    if w.start == 71 && code == CONTEXT_LOST {
                        return Err(code);
                    }
                    Ok(())
                },
                |w, _, out| {
                    if w.start == 71 {
                        assert_eq!(code, OUT_OF_MEMORY);
                        return Err(code);
                    }
                    assert_eq!(w.start, 50);
                    out.fill(1);
                    Ok(())
                },
            );
            assert_eq!(got, Err(code));
        }
    }
}
