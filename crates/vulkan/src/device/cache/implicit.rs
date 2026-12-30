//! Optional per-application warmup for pipelines created without an
//! application-provided cache. Disk failures leave memory caching intact.
use super::*;
use g31_cache::Disk;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
#[cfg(test)]
mod tests;

fn open(uuid: [u8; 16], app: [u8; 32]) -> Option<Disk> {
    Disk::open(c"g31-vulkan", b"g31-vulkan-v1\0", uuid, app)
}

struct Persistent {
    file: Arc<Disk>,
    gpu: u32,
    revision: u32,
    stop: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<()>>,
}

#[derive(Default)]
pub(in crate::device) struct Programs {
    memory: Arc<Store>,
    persistent: Option<Persistent>,
    used: AtomicBool,
}
impl Programs {
    pub(super) fn store(&self) -> &Store {
        self.used.store(true, Ordering::Relaxed);
        &self.memory
    }
    pub(in crate::device) fn with_disk(d: &Logical, app: [u8; 32]) -> Self {
        let (gpu, revision) = (d.gpu_id, d.revision);
        let Some(file) = open(uuid(gpu, revision), app) else {
            return Self::default();
        };
        let file = Arc::new(file);
        let memory = Arc::<Store>::default();
        let stop = Arc::new(AtomicBool::new(false));
        let compiler = Compiler::from_device(d);
        let worker = {
            let (memory, file, stop) = (memory.clone(), file.clone(), stop.clone());
            thread::Builder::new()
                .name("g31-vk-warmup".into())
                .spawn(move || {
                    let Some(data) = file.read() else { return };
                    let Some(keys) = blob::for_device(gpu, revision, &data, compiler) else {
                        return;
                    };
                    // Prime the hottest entries first. Rebuild from checked
                    // SPIR-V with the same feature gates as the foreground.
                    for k in keys {
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        if k.supported(compiler) {
                            let _ = memory.lookup(k.clone(), false, || k.build(compiler));
                        }
                    }
                })
                .ok()
        };
        Self {
            memory,
            persistent: Some(Persistent {
                file,
                gpu,
                revision,
                stop,
                worker,
            }),
            used: AtomicBool::new(false),
        }
    }

    fn join(&mut self) {
        if let Some(worker) = self.persistent.as_mut().and_then(|p| p.worker.take()) {
            let _ = worker.join();
        }
    }
}
impl Drop for Programs {
    fn drop(&mut self) {
        let Some(p) = &self.persistent else { return };
        p.stop.store(true, Ordering::Release);
        // The worker cannot outlive the ICD or its compiler tables.
        self.join();
        let Some(p) = self.persistent.take() else {
            return;
        };
        if !self.used.load(Ordering::Relaxed) {
            return;
        }
        let bytes = {
            let entries = self.memory.0.lock().unwrap();
            if entries.ready.is_empty() {
                return;
            }
            entries.write(p.gpu, p.revision, blob::MAX)
        };
        if let Ok(data) = bytes {
            let _ = p.file.write(&data);
        }
    }
}
