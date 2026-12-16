//! Release never reclaims a disconnected or foreign route. The API has
//! no surface here on which to report ERROR_SURFACE_LOST_KHR.
use super::super::UNKNOWN;
use super::{Queue, Result, io};

fn owned(result: io::Result<bool>) -> Result<bool> {
    match result {
        Ok(state) => Ok(state),
        Err(e)
            if e.kind() == io::ErrorKind::PermissionDenied
                || matches!(
                    e.raw_os_error(),
                    Some(libc::ENODEV | libc::ENOENT | libc::ENXIO)
                ) =>
        {
            Ok(false)
        }
        Err(_) => Err(UNKNOWN),
    }
}

impl<F> Queue<F> {
    pub(super) fn restore(
        &self,
        wait: impl Fn(&F) -> io::Result<()>,
        check: impl Fn(Option<u64>) -> io::Result<bool>,
        submit: impl FnOnce() -> io::Result<F>,
    ) -> Result {
        // A failed observation or commit does not itself prove that
        // the caller lost ownership. Probe again without requiring a
        // particular FB, since a failing wait may follow a real flip.
        let failed = || {
            if owned(check(None))? {
                Err(UNKNOWN)
            } else {
                Ok(())
            }
        };
        let key = if let Some((key, fence, _)) = &self.next {
            if wait(fence).is_err() {
                return failed();
            }
            *key
        } else if let Some(key) = self.front {
            key
        } else {
            return Ok(());
        };
        if !owned(check(Some(key)))? {
            return Ok(());
        }
        if submit().and_then(|f| wait(&f)).is_err() {
            return failed();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    fn pending() -> Queue<u32> {
        let mut q = Queue::new();
        q.front = Some(1);
        q.submit(2, || Ok(51)).unwrap();
        q
    }
    #[test]
    fn waits_for_the_pending_generation_then_restores_exactly_once() {
        let trace = RefCell::new(Vec::new());
        let q = pending();
        q.restore(
            |&f| {
                trace.borrow_mut().push(f);
                Ok(())
            },
            |front| {
                assert_eq!(front, Some(2));
                assert!(!q.free(1) && !q.free(2));
                trace.borrow_mut().push(52);
                Ok(true)
            },
            || {
                trace.borrow_mut().push(53);
                Ok(54)
            },
        )
        .unwrap();
        assert_eq!(*trace.borrow(), [51, 52, 53, 54]);
        Queue::<u32>::new()
            .restore(|_| unreachable!(), |_| unreachable!(), || unreachable!())
            .unwrap();
    }
    #[test]
    fn changed_route_and_lost_authority_prevent_restore() {
        let mut front = Queue::<u32>::new();
        front.front = Some(3);
        front
            .restore(
                |_| unreachable!(),
                |key| {
                    assert_eq!(key, Some(3));
                    Ok(false)
                },
                || unreachable!(),
            )
            .unwrap();
        for state in [
            Ok(false),
            Err(io::ErrorKind::PermissionDenied.into()),
            Err(io::Error::from_raw_os_error(libc::ENODEV)),
            Err(io::Error::from_raw_os_error(libc::ENOENT)),
            Err(io::Error::from_raw_os_error(libc::ENXIO)),
        ] {
            let state = Cell::new(Some(state));
            pending()
                .restore(|_| Ok(()), |_| state.take().unwrap(), || unreachable!())
                .unwrap();
        }
        assert_eq!(
            pending().restore(
                |_| Ok(()),
                |_| Err(io::ErrorKind::InvalidData.into()),
                || unreachable!()
            ),
            Err(UNKNOWN)
        );
    }
    #[test]
    fn wait_or_commit_failure_is_visible_unless_the_route_was_lost() {
        // Include an ambiguous interrupted ioctl. No failure is allowed
        // to repeat the flip or to recycle a pending framebuffer.
        for fault in [51, 52, 53] {
            for lost in [false, true] {
                let submits = Cell::new(0);
                let result = pending().restore(
                    |&fence| {
                        if fault == fence {
                            Err(io::ErrorKind::TimedOut.into())
                        } else {
                            Ok(())
                        }
                    },
                    |front| Ok(front.is_some() || !lost),
                    || {
                        submits.set(submits.get() + 1);
                        if fault == 52 {
                            Err(io::Error::from_raw_os_error(libc::EINTR))
                        } else {
                            Ok(53)
                        }
                    },
                );
                assert_eq!(result, if lost { Ok(()) } else { Err(UNKNOWN) });
                assert_eq!(submits.get(), u32::from(fault != 51));
            }
        }
    }
}
