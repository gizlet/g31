//! The programs that an application linked in earlier runs.
//!
//! A program takes tens of milliseconds to compile on a Cortex-A35, and most
//! applications want all of theirs before the first picture. A file keeps the
//! sources, in the order in which they were linked. At the next start other
//! threads compile them, while the application still loads. The code is not
//! kept. So nobody has to trust the file, and it is as good after an update of
//! the driver.
use super::*;
use g31_cache::Disk;
use std::{
    sync::Condvar,
    time::{Duration, Instant},
};

const MAGIC: &[u8; 8] = b"G31GLSL2";
const MAX_PROGRAMS: usize = 256;
const MAX_BYTES: usize = 4 << 20;
const MAX_OUTPUTS: usize = 64;
/// The file is written when no new program has come for so long.
const QUIET: Duration = Duration::from_secs(3);
/// Even if they keep coming, it is written so long after the first of them.
const LATEST: Duration = Duration::from_secs(15);
/// The application has a processor for itself.
const MAX_THREADS: usize = 3;
/// Its own threads come before those that compile ahead.
#[cfg(target_os = "linux")]
const NICE: i32 = 10;

/// What becomes a program: both stages, and names with the color number and
/// the index that the application wants for them. One stage can be empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Source {
    pub stages: [Arc<str>; 2],
    pub outputs: Vec<(String, u32, u32)>,
    /// The stages come from two programs.
    pub apart: bool,
}

impl Source {
    fn bytes(&self) -> usize {
        let stages = self.stages.iter().map(|s| s.len()).sum::<usize>();
        let outputs = self.outputs.iter().map(|o| 12 + o.0.len());
        16 + stages + outputs.sum::<usize>()
    }

    pub fn requests(&self) -> Vec<(&str, u32, u32)> {
        let outputs = self.outputs.iter();
        outputs
            .map(|(name, slot, index)| (name.as_str(), *slot, *index))
            .collect()
    }

    fn write(&self, out: &mut Vec<u8>) {
        let mut word = |n: usize| out.extend_from_slice(&(n as u32).to_le_bytes());
        word(self.stages[0].len());
        word(self.stages[1].len());
        word(self.outputs.len());
        word(self.apart.into());
        for stage in &self.stages {
            out.extend_from_slice(stage.as_bytes());
        }
        for (name, slot, index) in &self.outputs {
            for n in [name.len() as u32, *slot, *index] {
                out.extend_from_slice(&n.to_le_bytes());
            }
            out.extend_from_slice(name.as_bytes());
        }
    }

    fn read(rest: &mut &[u8]) -> Option<Self> {
        let [vertex, fragment, outputs] = [word(rest)?, word(rest)?, word(rest)?];
        let apart = word(rest)?;
        if outputs > MAX_OUTPUTS || apart > 1 {
            return None;
        }
        let stages = [text(rest, vertex)?.into(), text(rest, fragment)?.into()];
        let outputs = (0..outputs).map(|_| {
            let [length, slot, index] = [word(rest)?, word(rest)?, word(rest)?];
            Some((text(rest, length)?.to_owned(), slot as u32, index as u32))
        });
        Some(Self {
            outputs: outputs.collect::<Option<_>>()?,
            stages,
            apart: apart == 1,
        })
    }
}

fn word(rest: &mut &[u8]) -> Option<usize> {
    let (word, more) = rest.split_first_chunk()?;
    *rest = more;
    Some(u32::from_le_bytes(*word) as usize)
}

fn text<'a>(rest: &mut &'a [u8], bytes: usize) -> Option<&'a str> {
    let (text, more) = rest.split_at_checked(bytes)?;
    *rest = more;
    std::str::from_utf8(text).ok()
}

/// The contents of a file, whose end is a digest of all before.
fn encode<'a>(flags: u32, sources: impl IntoIterator<Item = &'a Source>) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&flags.to_le_bytes());
    let mut left = MAX_BYTES;
    for source in sources.into_iter().take(MAX_PROGRAMS) {
        if source.bytes() <= left {
            left -= source.bytes();
            source.write(&mut out);
        }
    }
    g31_cache::seal(&mut out);
    out
}

fn decode(flags: u32, data: &[u8]) -> Option<Vec<Source>> {
    let mut rest = g31_cache::unseal(data)?.strip_prefix(MAGIC)?;
    if word(&mut rest)? != flags as usize {
        return None;
    }
    let mut sources = Vec::new();
    while !rest.is_empty() && sources.len() < MAX_PROGRAMS {
        sources.push(Source::read(&mut rest)?);
    }
    Some(sources)
}

struct Entry {
    key: ProgramKey,
    source: Arc<Source>,
    /// Which one it was in this run.
    order: Option<usize>,
}

#[derive(Default)]
struct Shelf {
    entries: Vec<Entry>,
    used: usize,
    /// When a program came that the file does not have.
    changed: Option<Instant>,
    writing: bool,
}

impl Shelf {
    /// Notes that this run has a program. True if the file lacks it.
    fn take(&mut self, key: ProgramKey, source: impl FnOnce() -> Source) -> bool {
        let known = self.entries.iter_mut().find(|e| e.key == key);
        let is_new = known.is_none();
        let entry = match known {
            Some(entry) => entry,
            None => {
                self.entries.push(Entry {
                    key,
                    source: Arc::new(source()),
                    order: None,
                });
                self.entries.last_mut().expect("just pushed")
            }
        };
        if entry.order.is_none() {
            entry.order = Some(self.used);
            self.used += 1;
        }
        is_new
    }

    /// How long a thread that waits since `started` has to go on.
    fn wait(&self, started: Duration) -> Duration {
        let since = self.changed.map_or(QUIET, |t| t.elapsed());
        let quiet = QUIET.saturating_sub(since);
        quiet.min(LATEST.saturating_sub(started))
    }

    /// Those of this run first, then what else the file had.
    fn encode(&self, flags: u32) -> Vec<u8> {
        let mut entries: Vec<_> = self.entries.iter().collect();
        entries.sort_by_key(|e| e.order.unwrap_or(usize::MAX));
        encode(flags, entries.into_iter().map(|e| &*e.source))
    }
}

/// The file of this process, and how its contexts compile.
struct Library {
    options: Options,
    disk: OnceLock<Disk>,
    shelf: Mutex<Shelf>,
}

static LIBRARY: OnceLock<Library> = OnceLock::new();

/// Starts to compile what earlier runs of the application had. Contexts that
/// compile in another way than the first one do not take part.
pub(in crate::gl) fn open(options: &Binding) {
    let options = Options::of(options);
    if cfg!(test) || options.trig.is_some() || LIBRARY.get().is_some() {
        return;
    }
    let library = Library {
        options,
        disk: OnceLock::new(),
        shelf: Mutex::default(),
    };
    if LIBRARY.set(library).is_ok()
        && let Some(library) = LIBRARY.get()
    {
        // The file is read there, so that the application does not wait.
        let _ = helper("g31-library", || library.load());
    }
}

fn helper(name: &str, work: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    let thread = std::thread::Builder::new().name(name.into());
    let work = move || {
        let _mark = g31_linux::threads::DriverThread::new();
        #[cfg(target_os = "linux")]
        // SAFETY: only changes the priority of the calling thread.
        unsafe {
            libc::setpriority(libc::PRIO_PROCESS, 0, NICE);
        }
        work();
    };
    thread.spawn(work).map(drop)
}

impl Library {
    fn load(&'static self) {
        let flags = self.options.flags();
        let version = u128::from_le_bytes(*b"programs of GL 1").to_be_bytes();
        let Some(disk) = Disk::open(c"g31-gl", b"g31-gl-v1\0", version, [flags as u8; 32]) else {
            return;
        };
        let sources = disk.read().and_then(|data| decode(flags, &data));
        let work: Vec<_> = {
            let mut shelf = lock(&self.shelf);
            for source in sources.into_iter().flatten() {
                let key = self.options.key(&source);
                if shelf.entries.iter().all(|e| e.key != key) {
                    shelf.entries.push(Entry {
                        key,
                        source: Arc::new(source),
                        order: None,
                    });
                }
            }
            let entries = shelf.entries.iter();
            entries.map(|e| (e.key, e.source.clone())).collect()
        };
        let _ = self.disk.set(disk);
        // What the application has linked in the meantime is not in the file.
        self.write_later();
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        let threads = cores
            .saturating_sub(1)
            .clamp(1, MAX_THREADS)
            .min(work.len());
        let shared = Arc::new((work, AtomicUsize::new(0)));
        for _ in 1..threads {
            let shared = shared.clone();
            let _ = helper("g31-library", move || self.prepare(&shared.0, &shared.1));
        }
        self.prepare(&shared.0, &shared.1);
    }

    fn prepare(&self, work: &[(ProgramKey, Arc<Source>)], next: &AtomicUsize) {
        while let Some((key, source)) = work.get(next.fetch_add(1, Ordering::Relaxed)) {
            // The application can be ahead.
            if let Some(turn) = Turn::take(*key, Duration::ZERO) {
                let [vertex, fragment] = &source.stages;
                let stages = [&**vertex, fragment];
                let how = [false, source.apart];
                let linked = self.options.link(stages, &source.requests(), &[], how);
                if let Ok(program) = linked {
                    turn.finish(Arc::new(program));
                }
            }
        }
    }

    /// Writes the file on another thread, once no more programs come.
    fn write_later(&'static self) {
        let mut shelf = lock(&self.shelf);
        if shelf.writing || shelf.changed.is_none() || self.disk.get().is_none() {
            return;
        }
        shelf.writing = helper("g31-library", || self.write()).is_ok();
    }

    fn write(&self) {
        let start = Instant::now();
        let data = loop {
            let mut shelf = lock(&self.shelf);
            let left = shelf.wait(start.elapsed());
            if left.is_zero() {
                shelf.changed = None;
                shelf.writing = false;
                break shelf.encode(self.options.flags());
            }
            drop(shelf);
            std::thread::sleep(left);
        };
        if let Some(disk) = self.disk.get() {
            // Another run of the application may be about to do the same.
            let _ = disk.write(&data);
        }
    }
}

/// Notes a program that a context has linked.
pub(super) fn keep(options: &Options, key: ProgramKey, source: impl FnOnce() -> Source) {
    let library = LIBRARY.get().filter(|l| l.options.same(options));
    let Some(library) = library else {
        return;
    };
    let mut shelf = lock(&library.shelf);
    if shelf.take(key, source) {
        shelf.changed = Some(Instant::now());
        drop(shelf);
        library.write_later();
    }
}

/// The programs that some thread is compiling.
static ACTIVE: Mutex<Vec<ProgramKey>> = Mutex::new(Vec::new());
static DONE: Condvar = Condvar::new();

/// Longer than nearly all programs take. A thread of the library can get
/// little time while the application is busy in many threads.
pub(super) const PATIENCE: Duration = Duration::from_millis(150);

/// The right to compile a program. Others wait for the end of it.
pub(super) struct Turn(ProgramKey);

impl Turn {
    /// None if the program is there. If another thread compiles it, this waits
    /// for that. Whoever has waited in vain does it too, unless there was no
    /// time to wait.
    pub fn take(key: ProgramKey, patience: Duration) -> Option<Self> {
        let mut active = lock(&ACTIVE);
        let start = Instant::now();
        loop {
            if program_memo_get(key).is_some() {
                return None;
            }
            if !active.contains(&key) {
                active.push(key);
                return Some(Self(key));
            }
            // One that is not returned must not come into being: the end of it
            // needs the lock.
            if patience.is_zero() {
                return None;
            }
            let left = patience.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Some(Self(key));
            }
            let woken = DONE.wait_timeout(active, left);
            active = woken.unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    pub fn finish(self, program: Arc<Program>) {
        program_memo_insert(self.0, program);
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        lock(&ACTIVE).retain(|key| *key != self.0);
        DONE.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(n: u32) -> Source {
        Source {
            stages: [format!("vertex {n}").into(), "färbt".into()],
            outputs: vec![("color".into(), n, 0), (String::new(), 7, 1)],
            apart: n % 2 == 1,
        }
    }

    #[test]
    fn a_file_has_the_programs_of_the_last_run_first() {
        let mut shelf = Shelf::default();
        for n in 0..4 {
            let old = Entry {
                key: [u64::from(n); 2],
                source: Arc::new(source(n)),
                order: None,
            };
            shelf.entries.push(old);
        }
        assert!(!shelf.take([2; 2], || unreachable!()));
        assert!(shelf.take([9; 2], || source(9)));
        assert!(!shelf.take([0; 2], || unreachable!()));
        assert!(!shelf.take([2; 2], || unreachable!()));
        let data = shelf.encode(5);
        let expected = [2, 9, 0, 1, 3].map(source);
        assert_eq!(decode(5, &data).unwrap(), expected);
        // Contexts of another kind have a file of their own.
        assert!(decode(4, &data).is_none());
    }

    #[test]
    fn programs_that_keep_coming_do_not_stop_the_file() {
        let mut shelf = Shelf::default();
        assert_eq!(shelf.wait(Duration::ZERO), Duration::ZERO);
        shelf.changed = Some(Instant::now());
        let left = shelf.wait(Duration::ZERO);
        assert!(left <= QUIET && left > QUIET / 2);
        let left = shelf.wait(LATEST - Duration::from_millis(5));
        assert!(left <= Duration::from_millis(5));
        assert_eq!(shelf.wait(LATEST), Duration::ZERO);
    }

    #[test]
    fn damaged_files_are_empty() {
        let data = encode(1, &[source(1), source(2)]);
        assert_eq!(decode(1, &data).unwrap().len(), 2);
        for at in [0, 9, 14, data.len() / 2, data.len() - 1] {
            let mut bad = data.clone();
            bad[at] ^= 1;
            assert!(decode(1, &bad).is_none());
            assert!(decode(1, &data[..at]).is_none());
        }
        // Lengths beyond the end, with a digest that fits.
        let mut long = MAGIC.to_vec();
        long.extend([1u32, u32::MAX, 3, 0].map(u32::to_le_bytes).as_flattened());
        long.extend(b"abc");
        g31_cache::seal(&mut long);
        assert!(decode(1, &long).is_none());
        assert_eq!(decode(1, &encode(1, &[])).unwrap(), []);
    }

    #[test]
    fn what_does_not_fit_is_left_out() {
        let mut large = source(0);
        large.stages[1] = "x".repeat(MAX_BYTES - 200).into();
        let sources = [source(1), large, source(2), source(3), source(4)];
        let data = encode(0, &sources);
        assert!(data.len() < g31_cache::MAX);
        let found = decode(0, &data).unwrap();
        assert!(found.len() < sources.len() && found.contains(&source(1)));
        let many: Vec<_> = (0..MAX_PROGRAMS as u32 + 3).map(source).collect();
        let found = decode(0, &encode(0, &many)).unwrap();
        assert_eq!(found, many[..MAX_PROGRAMS]);
    }

    #[test]
    fn a_program_is_compiled_once() {
        let key = [0x5eed, 0x1dea];
        let turn = Turn::take(key, Duration::ZERO).unwrap();
        assert!(Turn::take(key, Duration::ZERO).is_none());
        assert!(Turn::take(key, Duration::from_millis(1)).is_some());
        let turn = {
            drop(turn);
            Turn::take(key, Duration::ZERO).unwrap()
        };
        let waiting = AtomicBool::new(true);
        std::thread::scope(|scope| {
            let other = scope.spawn(|| {
                // The first turn ends without a program.
                let turn = Turn::take(key, Duration::from_secs(60));
                waiting.store(false, Ordering::Release);
                turn.is_some()
            });
            std::thread::sleep(Duration::from_millis(20));
            assert!(waiting.load(Ordering::Acquire));
            drop(turn);
            assert!(other.join().unwrap());
        });
        assert!(lock(&ACTIVE).iter().all(|k| *k != key));
    }
}
