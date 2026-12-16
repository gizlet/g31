//! A GL encoder can take the complete owned address graph while the
//! submitting thread uploads private BOs. No device, program reference,
//! image lease, caller memory or GPU fence crosses this CPU boundary.
use super::*;
use g31_execution::{BatchEncoder, BatchProof, CheckedChain, RenderGraph};

// Experimental only. Avoid the handoff on small passes even when
// explicitly enabled. Re-evaluate on each target with real uploads.
pub(super) const MIN_DRAWS: usize = 128;

pub(super) fn dispatch(
    encoder: Option<&BatchEncoder>,
    plan: &Plan<'_>,
    external_or_patched: bool,
    graph: RenderGraph,
) -> BatchDispatch {
    if !external_or_patched
        && plan.draws.len() >= MIN_DRAWS
        && plan.stream.is_none()
        && plan.mrt.is_none_or(|m| m.polygons.sources.is_empty())
        && let Some(encoder) = encoder
    {
        encoder.dispatch(graph)
    } else {
        BatchDispatch::Direct(graph)
    }
}

pub(super) enum Proof<'a> {
    Direct(&'a RenderGraph),
    Queued(BatchProof),
}

impl<'a> Proof<'a> {
    /// A queued upload may run before verification only because geometry
    /// is private and no JM submit can happen until both checks succeed.
    pub(super) fn upload(
        self,
        write: impl FnOnce() -> io::Result<()>,
    ) -> io::Result<[CheckedChain<'a>; 2]> {
        match self {
            Self::Direct((space, first, second)) => {
                let vt = space.check(first).map_err(io::Error::other)?;
                let fs = space.check(second).map_err(io::Error::other)?;
                write()?;
                Ok([vt, fs])
            }
            Self::Queued(ticket) => {
                write()?;
                ticket.finish().map_err(io::Error::other)
            }
        }
    }
}
