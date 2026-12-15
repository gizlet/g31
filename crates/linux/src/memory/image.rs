//! Image validity follows a live BO, including PRIME aliases in other
//! render files in this process. This is separate from kernel fences and
//! acquire/release. Readers never block on a GL writer while holding locks.
use super::Buffer;
use std::{
    collections::HashMap,
    fs::File,
    io,
    os::unix::fs::MetadataExt,
    sync::{
        Arc, LazyLock, Mutex, OnceLock, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};

const WRITING: usize = usize::MAX - 1;
const FAILED: usize = usize::MAX;

type Key = (u64, u64);
type Aliases = HashMap<Key, Weak<Access>>;
static ALIASES: LazyLock<Mutex<Aliases>> = LazyLock::new(Mutex::default);

#[derive(Debug)]
struct Pin {
    key: Key,
    // Retain the actual file, so the inode cannot be reused while the
    // record is visible. A foreign fd surviving all local registrations
    // is outside this process's validity history.
    _file: File,
}

#[derive(Debug, Default)]
pub(super) struct Access {
    pin: OnceLock<Pin>,
    state: AtomicUsize,
}
impl Drop for Access {
    fn drop(&mut self) {
        if let Some(pin) = self.pin.get() {
            let mut table = ALIASES.lock().unwrap_or_else(|e| e.into_inner());
            if table
                .get(&pin.key)
                .is_some_and(|entry| std::ptr::eq(entry.as_ptr(), self))
            {
                table.remove(&pin.key);
            }
        }
    }
}

impl Access {
    // Called only after PRIME has authenticated an import, or on the fd
    // returned by PRIME export. File metadata alone cannot admit a BO.
    fn register(self: &Arc<Self>, file: &File) -> io::Result<Arc<Self>> {
        let meta = file.metadata()?;
        let key = (meta.dev(), meta.ino());
        let mut table = ALIASES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(access) = table.get(&key).and_then(Weak::upgrade) {
            return Ok(access);
        }
        table.try_reserve(1).map_err(io::Error::other)?;
        self.pin
            .set(Pin {
                key,
                _file: file.try_clone()?,
            })
            .map_err(|_| io::Error::other("inconsistent PRIME object identity"))?;
        table.insert(key, Arc::downgrade(self));
        Ok(self.clone())
    }

    pub(super) fn import(file: &File) -> io::Result<Arc<Self>> {
        Arc::<Self>::default().register(file)
    }
    pub(super) fn attach(self: &Arc<Self>, file: &File) -> io::Result<()> {
        // Drop a conflicting strong reference only after releasing ALIASES.
        let alias = self.register(file)?;
        if !Arc::ptr_eq(&alias, self) {
            return Err(io::Error::other("conflicting PRIME image ownership"));
        }
        Ok(())
    }

    fn acquire(self: &Arc<Self>, write: bool) -> io::Result<()> {
        self.state
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                if write {
                    (n == 0).then_some(WRITING)
                } else if n < WRITING - 1 {
                    Some(n + 1)
                } else {
                    None
                }
            })
            .map(|_| ())
            .map_err(|n| {
                if n == FAILED {
                    io::Error::other("previous GPU image write did not complete")
                } else {
                    io::ErrorKind::WouldBlock.into()
                }
            })
    }
    fn read(self: &Arc<Self>) -> io::Result<ImageRead> {
        self.acquire(false)?;
        Ok(ImageRead(self.clone()))
    }
    fn write(self: &Arc<Self>, depth: Option<&Arc<Self>>) -> io::Result<ImageWrite> {
        self.acquire(true)?;
        if let Some(other) = depth
            && let Err(e) = other.acquire(true)
        {
            self.state.store(0, Ordering::Release);
            return Err(e);
        }
        Ok(ImageWrite {
            color: self.clone(),
            depth: depth.cloned(),
            completed: false,
        })
    }
}

/// Held by a prepared texture through the final dependent fragment job.
#[must_use]
pub struct ImageRead(Arc<Access>);
impl Drop for ImageRead {
    fn drop(&mut self) {
        self.0.state.fetch_sub(1, Ordering::Release);
    }
}

/// Mark all writeback planes unusable on a partial submit, timeout, or
/// error. Only a successful final fence can publish their new contents.
#[must_use]
pub struct ImageWrite {
    color: Arc<Access>,
    depth: Option<Arc<Access>>,
    completed: bool,
}
impl ImageWrite {
    pub fn complete(mut self) {
        self.completed = true;
    }
}
impl Drop for ImageWrite {
    fn drop(&mut self) {
        let value = if self.completed { 0 } else { FAILED };
        if let Some(depth) = &self.depth {
            depth.state.store(value, Ordering::Release);
        }
        self.color.state.store(value, Ordering::Release);
    }
}

impl Buffer {
    pub fn image_read(&self) -> io::Result<ImageRead> {
        self.0.image.read()
    }
    pub fn begin_image_write(&self, depth: Option<&Self>) -> io::Result<ImageWrite> {
        self.0.image.write(depth.map(|buffer| &buffer.0.image))
    }
}
