//! Audit private JM descriptors only after successful fence retirement.
//! G31 can write the word at +8 on COMPLETE jobs. On a nonempty and a
//! zero-count dispatch both jobs carried the same in-window value. This
//! observation is not a source of application timestamps.
use super::{Buffer, Device, invalid, io, marker};

/// Construct before submitting a chain. The observer reads each private
/// control BO in dependency order. The pure descriptor validators still
/// check the status and all payload, dependency and guard bytes.
pub(crate) fn job_reader(
    device: &Device,
) -> impl FnMut(&Buffer, &mut [u8]) -> io::Result<()> + Send + 'static {
    let device = device.clone();
    let mut bounds = device
        .timestamp_guard()
        .and_then(|guard| Ok((guard, sample(&device)?)))
        .ok();
    let mut window = None;
    let mut interval = None;
    move |bo, bytes| {
        if device.id() != bo.file_id() {
            return Err(invalid("foreign job writeback"));
        }
        // Close the window before WAIT_BO, mapping or reading the first
        // descriptor. A zero first word cannot extend the second job's window.
        if let Some((guard, start)) = bounds.take()
            && let Ok(end) = sample(&device)
            && guard.validate(marker::elapsed(start, end)).is_ok()
        {
            interval = Some((start, end));
        }
        bo.read(0, bytes)?;
        normalize(bytes, &mut window, || {
            interval.ok_or_else(|| invalid("missing job clock bound"))
        })
    }
}

// Only retry the read-only clock query. Never reissue the submission.
fn sample(d: &Device) -> io::Result<u64> {
    match d.system_timestamp() {
        Err(e) if e.kind() == io::ErrorKind::Interrupted => d.system_timestamp(),
        result => result,
    }
}

struct Window {
    start: u64,
    span: u64,
    last: u64,
}

fn normalize(
    bytes: &mut [u8],
    window: &mut Option<Window>,
    sample: impl FnOnce() -> io::Result<(u64, u64)>,
) -> io::Result<()> {
    let header = bytes
        .first_chunk_mut::<16>()
        .ok_or_else(|| invalid("short JM header"))?;
    if header[..4] != 1u32.to_le_bytes() || header[4..8] != [0; 4] {
        return Err(invalid("failed or incomplete JM task"));
    }
    let raw = u64::from_le_bytes(header[8..16].try_into().unwrap());
    if raw == 0 {
        return Ok(());
    }
    let bounds = match window {
        Some(v) => v,
        None => {
            let (start, end) = sample()?;
            let span = marker::elapsed(start, end);
            if span >= marker::HALF_DOMAIN {
                return Err(invalid("ambiguous job clock interval"));
            }
            window.insert(Window {
                start,
                span,
                last: 0,
            })
        }
    };
    let delta = marker::elapsed(bounds.start, raw);
    if raw > marker::DOMAIN_MASK || delta < bounds.last || delta > bounds.span {
        return Err(invalid("unexpected JM header writeback"));
    }
    bounds.last = delta;
    // Normalize this local readback only. Never write the mapped BO or
    // modify what the next job will consume.
    header[8..16].fill(0);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const NO_CLOCK: fn() -> io::Result<(u64, u64)> = || Err(invalid("unavailable"));

    fn job(raw: u64) -> [u8; 64] {
        let mut j = [0x5a; 64];
        j[..16].fill(0);
        j[0] = 1;
        j[8..16].copy_from_slice(&raw.to_le_bytes());
        j
    }

    #[test]
    fn complete_chain_allows_equal_or_ordered_words_and_preserves_payload() {
        for delta in [14, 21, 28] {
            let mut window = None;
            let mut first = job(1000 + delta);
            normalize(&mut first, &mut window, || Ok((1000, 1260))).unwrap();
            assert_eq!(first, job(0));
            for tick in [0, 1000 + delta, 1260] {
                let mut next = job(tick);
                normalize(&mut next, &mut window, NO_CLOCK).unwrap();
                assert_eq!(next, job(0));
            }
            assert!(normalize(&mut job(1000 + delta), &mut window, NO_CLOCK).is_err());
        }
    }

    #[test]
    fn all_zero_legacy_word_needs_no_clock_and_failures_cannot_be_sanitized() {
        normalize(&mut job(0), &mut None, NO_CLOCK).unwrap();
        assert!(normalize(&mut job(14), &mut None, NO_CLOCK).is_err());
        assert!(normalize(&mut job(0)[..15], &mut None, NO_CLOCK).is_err());
        for raw in [0, 14] {
            for i in 0..8 {
                let mut j = job(raw);
                j[i] ^= 1;
                let original = j;
                assert!(normalize(&mut j, &mut None, || Ok((7, 21))).is_err());
                assert_eq!(j, original);
            }
        }
        for bad in [6, 22, (1 << 56) + 14, u64::MAX] {
            assert!(normalize(&mut job(bad), &mut None, || Ok((7, 21))).is_err());
        }
    }

    #[test]
    fn confirmed_wrap_accepts_only_the_short_forward_interval() {
        let before = marker::DOMAIN_MASK - 4;
        let mut window = None;
        normalize(&mut job(before + 2), &mut window, || Ok((before, 3))).unwrap();
        normalize(&mut job(1), &mut window, NO_CLOCK).unwrap();
        assert!(normalize(&mut job(4), &mut window, NO_CLOCK).is_err());
        assert!(normalize(&mut job(14), &mut None, || Ok((0, marker::HALF_DOMAIN))).is_err());
    }

    #[test]
    fn zero_first_and_point_windows_do_not_bypass_the_second_job_check() {
        let mut window = None;
        normalize(&mut job(0), &mut window, NO_CLOCK).unwrap();
        assert!(normalize(&mut job(12), &mut window, || Ok((11, 11))).is_err());
        assert!(normalize(&mut job(10), &mut window, NO_CLOCK).is_err());
        let mut valid = job(11);
        normalize(&mut valid, &mut None, || Ok((11, 11))).unwrap();
        assert_eq!(valid, job(0));
    }
}
