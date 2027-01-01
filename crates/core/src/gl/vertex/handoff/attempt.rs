//! Submission of a detached pass that meets an obstacle. The context has
//! gone on by then, so a worker cannot hand an error back to the program.
use super::*;
use g31_linux::{Buffer, Fence, ImageWrite};
use std::io;

/// How long a worker tries again while something is in use. What it waits for
/// may stand behind it in the same queue, so this has to be short.
const BUSY: Duration = Duration::from_millis(50);
const RETRY: Duration = Duration::from_millis(1);

/// A GL error code as the reason of a failed pass, with the place that uses it.
#[track_caller]
pub(in super::super) fn refused(code: u32) -> io::Error {
    if code == OUT_OF_MEMORY {
        return io::ErrorKind::OutOfMemory.into();
    }
    let at = std::panic::Location::caller();
    io::Error::other(format!("error {code:#06x} at {}:{}", at.file(), at.line()))
}

/// Repeat `attempt` while its obstacle may go away: an image that another
/// context is about to finish, a full queue, or storage that finished passes
/// keep for later ones.
pub(super) fn persist<T>(
    may_repeat: impl Fn() -> bool,
    purge: impl Fn() -> bool,
    mut attempt: impl FnMut() -> io::Result<T>,
) -> io::Result<T> {
    let mut left = g31_linux::Countdown::new(BUSY);
    let mut purged = false;
    loop {
        let error = match attempt() {
            Err(e) if may_repeat() => e,
            result => return result,
        };
        g31_linux::OwnJobs::leave();
        let again = if error.kind() == io::ErrorKind::WouldBlock {
            left.step(|time| std::thread::sleep(time.min(RETRY)))
                .is_some()
        } else {
            g31_linux::out_of_memory(&error) && !std::mem::replace(&mut purged, true) && purge()
        };
        if !again {
            return Err(error);
        }
    }
}

/// Take over what earlier passes still held when this one was recorded. By
/// now they have been submitted. `writer` holds the leases of the images that
/// this pass writes, `reads` name those of the images that it samples.
/// Returns the fences that were not known then. Can be called again.
pub(super) fn take_over<'a>(
    waits: &SmallWaits,
    writer: Option<(&WriteSlot, impl Iterator<Item = &'a Buffer> + Clone)>,
    write: &WriteSlot,
    reads: &std::cell::RefCell<SmallDeferredReads>,
    read: &Mutex<Vec<ImageWrite>>,
) -> io::Result<Vec<Fence>> {
    let fences = waits
        .iter()
        .filter(|w| w.as_ready().is_none())
        .map(WaitSource::resolve)
        .collect::<io::Result<_>>()?;
    if let Some((slot, targets)) = writer {
        take_targets(slot, targets, write)?;
    }
    for (slot, buffers, ids) in reads.take() {
        let mut owned = read.lock().unwrap_or_else(|e| e.into_inner());
        let (taken, retired) = take_write_slot_ids(&slot, &ids);
        owned.extend(taken.into_iter().flatten());
        if retired == Some(false) {
            return Err(io::Error::other("the pass that draws a texture failed"));
        }
        for b in buffers.iter() {
            // Another context may use the texture as well. This pass can read
            // it without a lease.
            if !owned.iter().any(|w| w.owns(b))
                && let Ok(lease) = b.begin_image_write(None)
            {
                owned.push(lease);
            }
        }
    }
    Ok(fences)
}

fn take_targets<'a>(
    source: &WriteSlot,
    targets: impl Iterator<Item = &'a Buffer> + Clone,
    write: &WriteSlot,
) -> io::Result<()> {
    let target = |w: &ImageWrite| targets.clone().any(|b| w.owns(b));
    let taken = {
        let mut guard = source.lock().unwrap_or_else(|e| e.into_inner());
        match guard.leases.take() {
            Some(leases) if !leases.iter().all(target) => {
                let (taken, rest) = leases.into_iter().partition(target);
                guard.leases = Some(rest);
                taken
            }
            // The usual case keeps the allocation.
            leases => leases.unwrap_or_default(),
        }
    };
    let mut guard = write.lock().unwrap_or_else(|e| e.into_inner());
    let mut fresh = Vec::new();
    for b in targets {
        let mut owned = guard.leases.iter().flatten().chain(&taken);
        if !owned.any(|w| w.owns(b)) {
            match b.image_write_shared() {
                Ok(lease) => fresh.push(lease),
                Err(e) => {
                    drop(guard);
                    finish_leases(fresh, true);
                    restore_write_slot(source, taken);
                    return Err(e);
                }
            }
        }
    }
    let owned = guard.leases.get_or_insert_default();
    owned.extend(taken);
    owned.extend(fresh);
    Ok(())
}

/// Go on without a pass that cannot be submitted, unless the device is gone.
/// Its images keep what they show. Returns the fence that later passes wait
/// for, which has usually signaled already.
pub(super) fn let_go(
    error: &io::Error,
    device: &Device,
    waits: &SmallWaits,
    worker: &WorkerSlot,
    read: &Mutex<Vec<ImageWrite>>,
    take_over: impl FnOnce() -> io::Result<Vec<Fence>>,
) -> io::Result<Fence> {
    if device.is_lost() {
        return Err(io::Error::other("the GPU connection is gone"));
    }
    if let Some(Some(fence)) = worker.poll_submitted() {
        return Ok(fence);
    }
    g31_linux::report(format_args!("a pass is left out: {error}"));
    // The images may be used again when the earlier passes are done with them.
    for wait in waits {
        wait.resolve()?.wait(TIMEOUT)?;
    }
    let _ = take_over();
    let leases = std::mem::take(&mut *read.lock().unwrap_or_else(|e| e.into_inner()));
    finish_leases(leases, true);
    device.import_fence(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn a_pass_waits_for_a_busy_image_and_frees_storage_only_once() {
        let calls = Cell::new(0);
        let purges = Cell::new(0);
        let run = |errors: &[io::ErrorKind], may_repeat: bool| {
            calls.set(0);
            purges.set(0);
            persist(
                || may_repeat,
                || {
                    purges.set(purges.get() + 1);
                    true
                },
                || {
                    let call = calls.replace(calls.get() + 1);
                    errors.get(call).map_or(Ok(call), |&e| Err(e.into()))
                },
            )
        };
        use io::ErrorKind::{InvalidInput, OutOfMemory, WouldBlock};
        assert_eq!(run(&[], true).unwrap(), 0);
        assert_eq!(run(&[WouldBlock; 3], true).unwrap(), 3);
        assert_eq!(purges.get(), 0);
        assert_eq!(run(&[OutOfMemory], true).unwrap(), 1);
        assert_eq!(purges.get(), 1);
        assert_eq!(
            run(&[OutOfMemory; 2], true).unwrap_err().kind(),
            OutOfMemory
        );
        assert_eq!((calls.get(), purges.get()), (2, 1));
        assert!(run(&[InvalidInput], true).is_err());
        assert_eq!(calls.get(), 1);
        // The device is gone, or the pass has reached the GPU after all.
        assert!(run(&[WouldBlock], false).is_err());
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn a_pass_gives_up_on_an_image_that_stays_busy() {
        let start = std::time::Instant::now();
        let result = persist(
            || true,
            || true,
            || Err::<(), _>(io::ErrorKind::WouldBlock.into()),
        );
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::WouldBlock);
        assert!(start.elapsed() >= BUSY);
    }

    #[test]
    fn a_reason_names_the_place_that_refused_the_pass() {
        let text = refused(INVALID_OPERATION).to_string();
        assert!(text.starts_with("error 0x0502 at ") && text.contains("attempt.rs"));
        assert!(g31_linux::out_of_memory(&refused(OUT_OF_MEMORY)));
    }
}
