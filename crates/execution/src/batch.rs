//! One optional CPU lane for complete GL render batches. The only input is
//! the sealed address graph, with no access to a context, a device, an
//! application callback or a GPU fence. Queue progress never uses this lane.
use crate::{AddressSpace, Chain, CheckedChain, Error};
use std::{
    io,
    sync::{
        Arc, Mutex,
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle},
};

pub type RenderGraph = (AddressSpace, Chain, Chain);
type Proof = Result<[CheckedChain<'static>; 2], Error>;

struct Request {
    graph: RenderGraph,
    reply: mpsc::Sender<Proof>,
}

fn prove((space, vertex, fragment): RenderGraph) -> Proof {
    let space = Arc::new(space);
    Ok([space.check_shared(&vertex)?, space.check_shared(&fragment)?])
}

fn run(receiver: Receiver<Request>) {
    while let Ok(request) = receiver.recv() {
        // An upload error can abandon a proof. Never wait on the submitter.
        let _ = request.reply.send(prove(request.graph));
    }
}

struct Service {
    clients: usize,
    sender: SyncSender<Request>,
    worker: JoinHandle<()>,
}

type Registry = Mutex<Option<Service>>;
static SHARED: Registry = Mutex::new(None);

struct Client {
    registry: &'static Registry,
    sender: Option<SyncSender<Request>>,
}

impl Drop for Client {
    fn drop(&mut self) {
        self.sender.take();
        let mut slot = self.registry.lock().unwrap();
        let service = slot.as_mut().unwrap();
        service.clients -= 1;
        if service.clients == 0 {
            let service = slot.take().unwrap();
            drop(service.sender);
            // Drain accepted graphs before unloading the driver. Holding the
            // registry here prevents a new worker racing the old one. The
            // worker owns only its receiver and never touches the registry.
            let _ = service.worker.join();
        }
    }
}

/// Clones of one context share a lease. All devices in this driver use
/// the same worker with at most one active and one queued graph.
#[derive(Clone)]
pub struct BatchEncoder(Arc<Client>);

impl std::fmt::Debug for BatchEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BatchEncoder")
    }
}

#[must_use]
pub enum BatchDispatch {
    /// No queue capacity. The caller still owns exactly the original graph.
    Direct(RenderGraph),
    Queued(BatchProof),
}

#[must_use]
pub struct BatchProof(Receiver<Proof>);

impl BatchProof {
    /// Resolve both slots before the first submission. A disconnected
    /// worker cannot provide proof of a valid batch.
    pub fn finish(self) -> Proof {
        self.0.recv().unwrap_or(Err(Error::DeviceLost))
    }
}

impl BatchEncoder {
    pub fn shared() -> io::Result<Self> {
        Self::acquire(&SHARED, run)
    }

    fn acquire(
        registry: &'static Registry,
        start: impl FnOnce(Receiver<Request>) + Send + 'static,
    ) -> io::Result<Self> {
        let mut slot = registry.lock().unwrap();
        if slot.is_none() {
            let (sender, receiver) = mpsc::sync_channel(1);
            let worker = thread::Builder::new()
                .name("g31-batch".into())
                .spawn(move || start(receiver))?;
            *slot = Some(Service {
                clients: 0,
                sender,
                worker,
            });
        }
        let service = slot.as_mut().unwrap();
        service.clients += 1;
        Ok(Self(Arc::new(Client {
            registry,
            sender: Some(service.sender.clone()),
        })))
    }

    /// No client waits for queue space. Each GL context resolves its own
    /// result before advancing to the next batch, including during handoff.
    pub fn dispatch(&self, graph: RenderGraph) -> BatchDispatch {
        let (reply, proof) = mpsc::channel();
        match self
            .0
            .sender
            .as_ref()
            .unwrap()
            .try_send(Request { graph, reply })
        {
            Ok(()) => BatchDispatch::Queued(BatchProof(proof)),
            Err(mpsc::TrySendError::Full(req) | mpsc::TrySendError::Disconnected(req)) => {
                BatchDispatch::Direct(req.graph)
            }
        }
    }
}

#[cfg(test)]
mod tests;
