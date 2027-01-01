//! Textures that stay the same get a compressed copy. The GPU reads it with a part of the memory
//! traffic, which matters for large pictures that are shown smaller than they are.
//!
//! New memory and the pass take some milliseconds, so a thread of its own sees to that, one
//! texture after the other.
use g31_linux::{Device, SampledImage, TextureCharge};
use std::{
    io,
    sync::{Arc, Mutex, OnceLock, PoisonError, Weak, atomic::AtomicUsize, mpsc},
    time::Duration,
};

/// Smaller textures are not worth it.
const SMALLEST: u32 = 128;
/// Copies with more than this share of the texels are not faster than tiles.
const SHARE: f32 = 0.6;
/// The thread pauses so long for each KiB, and leaves the GPU to others.
const PAUSE: Duration = Duration::from_micros(25);

/// A compressed image that serves every sampler, with what pays for its memory.
type Image = (SampledImage, Arc<TextureCharge>);

/// The compressed copy of a texture, as soon as the GPU has made it.
#[derive(Default)]
pub(crate) struct Smaller(OnceLock<Option<Image>>);

impl Smaller {
    /// `None` as long as nobody knows, and `Some(None)` if the texture stays as it is.
    pub fn get(&self) -> Option<Option<&Image>> {
        self.0.get().map(Option::as_ref)
    }

    /// Ask for the copy of an image that nobody changes any more. `None` if it cannot have one.
    /// The thread forgets about it if the result is dropped.
    pub fn of(
        device: &Device,
        image: &SampledImage,
        size: [u32; 2],
        budget: &Arc<AtomicUsize>,
        most: usize,
    ) -> Option<Arc<Self>> {
        if size[0].min(size[1]) < SMALLEST || !device.can_compress(image) {
            return None;
        }
        let copy = Arc::new(Self::default());
        let job = Job {
            device: device.clone(),
            image: image.clone(),
            size,
            budget: budget.clone(),
            most,
            to: Arc::downgrade(&copy),
        };
        job.hand_over().then_some(copy)
    }
}

struct Job {
    device: Device,
    image: SampledImage,
    size: [u32; 2],
    budget: Arc<AtomicUsize>,
    most: usize,
    to: Weak<Smaller>,
}

impl Job {
    fn hand_over(self) -> bool {
        static QUEUE: Mutex<Option<mpsc::Sender<Job>>> = Mutex::new(None);
        let mut queue = QUEUE.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(sender) = &*queue {
            return sender.send(self).is_ok();
        }
        let (sender, jobs) = mpsc::channel::<Job>();
        let thread = std::thread::Builder::new()
            .name("g31-compress".into())
            .spawn(move || {
                let _own = g31_linux::threads::DriverThread::new();
                for job in jobs {
                    job.run();
                }
            });
        let sent = thread.is_ok() && sender.send(self).is_ok();
        *queue = Some(sender);
        sent
    }

    fn run(self) {
        if self.to.strong_count() == 0 || self.device.is_lost() {
            return;
        }
        // Without a copy the texture stays as it is, and nobody asks again.
        let copy = self.copy().ok().flatten();
        if let Some(to) = self.to.upgrade() {
            let _ = to.0.set(copy);
        }
        std::thread::sleep(PAUSE * (self.size[0] * self.size[1] / 256));
    }

    fn copy(&self) -> io::Result<Option<Image>> {
        let bytes = g31_linux::afbc_texture_bytes(self.size, 1)?;
        let page = self.device.info().page_size;
        let charge = TextureCharge::reserve(&self.budget, self.most, bytes, page)?;
        let (image, fence) = self.device.compress(&self.image, &charge)?;
        fence.wait(Duration::from_secs(5))?;
        Ok((image.compressed_share()? <= SHARE).then_some((image, charge)))
    }
}
