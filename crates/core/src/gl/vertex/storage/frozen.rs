//! Pin what a dispatch reads from a buffer at the GL call. No word that the
//! GPU produces is mapped here.
use super::*;

mod upload;
pub(super) use upload::{freeze_command, freeze_command_chained};

#[cfg(test)]
mod tests;

#[derive(Clone, Debug)]
pub(super) struct Frozen<T = Buffer> {
    pub buffer: T,
    pub offset: u64,
    pub bytes: u64,
    // A GL orphan may discard the producer's history before this dispatch.
    _charge: Arc<Charge>,
}

struct Window<'a> {
    store: &'a Bytes,
    span: Range<usize>,
}
