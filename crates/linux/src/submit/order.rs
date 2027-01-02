//! Which jobs use a buffer, and who has to wait for them.
//!
//! The kernel can keep jobs in order that name the same buffer, but each name takes it about
//! 20 µs. So it only gets to know buffers that others than this render file use as well, such as
//! the images of windows. All others have a note of the last jobs that use them, and every
//! submission looks at the notes of its buffers.
//!
//! The GPU has one lane for vertex, tiler and compute jobs, and one for fragment jobs. Each of
//! them runs the jobs of a render file one after the other, in the order in which the kernel has
//! got them. The fragment job of a pass waits for its vertex job, and with that for everything
//! that the kernel had before. This leaves two cases:
//! - A vertex or a compute job waits for fragment jobs that write what it reads, or that use
//!   what it writes.
//! - A pass without vertices waits for compute jobs that use its images.
use super::*;

/// The lanes of the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lane {
    Vertex,
    Fragment,
}

/// What the jobs of a submission do with a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Use(u8);

impl Use {
    /// By a vertex or a compute job.
    pub const VERTEX_READ: Self = Self(1);
    pub const VERTEX_WRITE: Self = Self(2);
    pub const FRAGMENT_READ: Self = Self(4);
    pub const FRAGMENT_WRITE: Self = Self(8);

    fn in_lane(lane: Lane) -> Self {
        match lane {
            Lane::Vertex => Self::VERTEX_READ | Self::VERTEX_WRITE,
            Lane::Fragment => Self::FRAGMENT_READ | Self::FRAGMENT_WRITE,
        }
    }

    /// Whether it is one of `others`.
    fn is(self, others: Self) -> bool {
        self.0 & others.0 != 0
    }
}

impl std::ops::BitOr for Use {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// The last jobs that use a buffer, until somebody sees that they have ended. Those before them
/// in their lane have ended with them.
#[derive(Debug, Default)]
pub(crate) struct Users {
    /// A compute job, or a pass whose vertex shaders read the buffer.
    vertex: Option<Fence>,
    /// The last pass that writes it, and the last one behind it that reads it.
    written: Option<Fence>,
    read: Option<Fence>,
}

impl Users {
    pub fn is_empty(&self) -> bool {
        self.vertex.is_none() && self.written.is_none() && self.read.is_none()
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    fn note(&mut self, what: Use, job: &Fence) {
        if what.is(Use::in_lane(Lane::Vertex)) {
            self.vertex = Some(job.clone());
        }
        if what.is(Use::FRAGMENT_WRITE) {
            self.written = Some(job.clone());
            self.read = None;
        } else if what.is(Use::FRAGMENT_READ) {
            self.read = Some(job.clone());
        }
    }

    /// The jobs that others with this use have to wait for, as far as the lanes do not see to
    /// that: first those for a vertex or compute job, then those for a fragment job that has no
    /// vertex job in front of it. None of them is `own`.
    fn before(&mut self, what: Use, own: u64, [vertex, fragment]: &mut [Vec<Fence>; 2]) {
        fn add(list: &mut Vec<Fence>, user: &mut Option<Fence>, own: u64) {
            if user.take_if(|f| f.status() != Status::Active).is_some() {
                return;
            }
            let new = |f: &&Fence| f.id() != own && list.iter().all(|known| known.id() != f.id());
            if let Some(fence) = user.as_ref().filter(new) {
                list.push(fence.clone());
            }
        }
        if what.is(Use::in_lane(Lane::Vertex)) {
            add(vertex, &mut self.written, own);
        }
        if what.is(Use::VERTEX_WRITE) {
            add(vertex, &mut self.read, own);
        }
        if what.is(Use::in_lane(Lane::Fragment)) {
            add(fragment, &mut self.vertex, own);
        }
    }

    /// Whether the CPU has to keep its hands off: from changing the buffer, or from reading it.
    /// Asks the kernel about jobs whose end nobody has seen.
    pub fn block(&mut self, changes: bool) -> bool {
        let read = changes.then_some(&mut self.read);
        let all = [Some(&mut self.vertex), Some(&mut self.written), read];
        all.into_iter().flatten().any(|user| {
            user.take_if(|fence| fence.has_ended());
            user.is_some()
        })
    }

    /// The job with this number has ended, and those before it.
    pub fn ended(&mut self, job: u64) {
        for user in [&mut self.vertex, &mut self.written, &mut self.read] {
            user.take_if(|fence| fence.id() == job);
        }
    }

    pub fn all(&self) -> impl Iterator<Item = &Fence> {
        [&self.vertex, &self.written, &self.read]
            .into_iter()
            .flatten()
    }
}

/// The buffers of a submission.
#[derive(Clone, Default)]
pub(crate) struct Uses {
    /// With their numbers, and what the jobs do with them.
    used: Vec<(u32, Use, Buffer)>,
    /// What only has to stay until the jobs have ended. Others never ask who uses it.
    kept: Vec<Buffer>,
}

/// What the kernel and the thread that retires jobs want to know of them.
pub(super) struct Named {
    /// For the jobs of each lane.
    pub names: [Vec<u32>; 2],
    /// In the order in which everybody locks them, each of them once.
    pub used: Vec<Buffer>,
    pub kept: Vec<Buffer>,
}

impl Uses {
    /// With room for some of both kinds.
    pub fn with_room() -> Self {
        Self {
            used: Vec::with_capacity(8),
            kept: take_buffer_vec(16),
        }
    }

    pub fn add(&mut self, buffers: impl IntoIterator<Item = Buffer>, what: Use) {
        let used = |buffer: Buffer| (buffer.handle(), what, buffer);
        self.used.extend(buffers.into_iter().map(used));
    }

    pub fn keep(&mut self, buffers: impl IntoIterator<Item = Buffer>) {
        self.kept.extend(buffers);
    }

    /// Add buffers of jobs that have `job` as their fence already, and note that, see `note`.
    pub fn join<'a>(
        &mut self,
        buffers: impl IntoIterator<Item = &'a Buffer>,
        what: Use,
        job: &Fence,
        before: &mut [Vec<Fence>; 2],
    ) {
        for buffer in buffers {
            let mut users = buffer.users();
            // Many jobs of a row read the same ones.
            let known = users.vertex.as_ref().is_some_and(|f| f.id() == job.id());
            if known && what == Use::VERTEX_READ {
                continue;
            }
            users.before(what, job.id(), before);
            users.note(what, job);
            self.used.push((buffer.handle(), what, buffer.clone()));
        }
    }

    pub fn len(&self) -> usize {
        self.used.len()
    }

    pub fn append(&mut self, mut more: Self) {
        self.used.append(&mut more.used);
        self.kept.append(&mut more.kept);
    }

    /// Whether the jobs use one of `buffers` like that.
    pub fn any(&self, what: Use, buffers: &[u32]) -> bool {
        let mut used = self.used.iter();
        used.any(|(handle, how, _)| how.is(what) && buffers.contains(handle))
    }

    pub fn has(&self, buffer: u32) -> bool {
        self.used.iter().any(|(handle, ..)| *handle == buffer)
    }

    /// Note that the jobs with this fence use the buffers, and add to `before` the jobs that they
    /// have to wait for, see `Users::before`.
    pub fn note(&self, job: &Fence, before: &mut [Vec<Fence>; 2]) {
        for (_, what, buffer) in &self.used {
            let mut users = buffer.users();
            users.before(*what, job.id(), before);
            users.note(*what, job);
        }
    }

    pub(super) fn finish(mut self) -> Named {
        self.used.sort_unstable_by_key(|(handle, ..)| *handle);
        let mut names = [Vec::new(), Vec::new()];
        let mut used = take_buffer_vec(self.used.len());
        let mut all = self.used.into_iter().peekable();
        while let Some((handle, mut what, buffer)) = all.next() {
            while let Some((_, more, _)) = all.next_if(|(next, ..)| *next == handle) {
                what = what | more;
            }
            if buffer.is_shared() {
                for (names, lane) in names.iter_mut().zip([Lane::Vertex, Lane::Fragment]) {
                    if what.is(Use::in_lane(lane)) {
                        names.push(handle);
                    }
                }
            }
            used.push(buffer);
        }
        Named {
            names,
            used,
            kept: self.kept,
        }
    }
}

/// Jobs that the kernel waits for before it starts another one.
#[derive(Clone, Copy, Default)]
pub(super) struct Syncs {
    handles: [u32; 16],
    count: usize,
}

impl Syncs {
    /// The last places are for what the submission itself adds.
    const MOST: usize = 14;

    pub fn add(&mut self, fence: &Fence) -> io::Result<()> {
        if self.count < Self::MOST || self.list().contains(&fence.0.handle) {
            self.add_handle(fence.0.handle);
            return Ok(());
        }
        // So many come together hardly ever.
        fence.wait(TIMEOUT)
    }

    pub fn add_handle(&mut self, handle: u32) {
        if !self.list().contains(&handle)
            && let Some(free) = self.handles.get_mut(self.count)
        {
            *free = handle;
            self.count += 1;
        }
    }

    pub fn list(&self) -> &[u32] {
        &self.handles[..self.count]
    }
}

impl Fence {
    /// The kernel has the jobs by now.
    pub(super) fn give(&self) {
        self.0.given.store(true, Ordering::Release);
    }

    /// Whether the kernel knows them. If not, it takes the fence for that of a job before.
    pub(super) fn is_given(&self) -> bool {
        self.0.given.load(Ordering::Acquire)
    }

    /// Whether its jobs have ended, even if nobody has seen that yet.
    pub(super) fn has_ended(&self) -> bool {
        self.status() != Status::Active || self.is_given() && self.stopped()
    }

    /// Whether the next job in this lane comes behind it in any case. A fragment job can have
    /// the vertex job of its pass in front of it.
    pub(super) fn is_ahead_of(&self, lane: Lane, with_vertices: bool) -> bool {
        match self.0.lane {
            Some(own) => own == lane || with_vertices && lane == Lane::Fragment,
            None => false,
        }
    }
}

impl Device {
    /// The kernel has not taken jobs that the notes of their buffers have already, in the place
    /// of others. So all jobs have to end before somebody asks these buffers.
    pub(super) fn refuse(&self, job: &Fence, error: &io::Error) {
        OwnJobs::leave();
        let mut left = Countdown::new(Duration::from_secs(1));
        while !self.is_lost()
            && self.service().is_ok_and(|service| service.is_busy())
            && left
                .step(|time| std::thread::sleep(time.min(Duration::from_micros(200))))
                .is_some()
        {}
        job.finish(Status::Failed(error.raw_os_error().unwrap_or(libc::EIO)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::submit::faults::{fixture, test_fence};

    fn jobs<const N: usize>(device: &Device, lanes: [Lane; N]) -> [Fence; N] {
        lanes.map(|lane| {
            // The inert device makes no handles of its own.
            device.0.syncobj_pool.lock().unwrap().push(7);
            let fence = Fence::create_in(device, Some(lane)).unwrap();
            fence.give();
            fence
        })
    }

    fn ids(lists: &[Vec<Fence>; 2]) -> [Vec<u64>; 2] {
        [0, 1].map(|i| lists[i].iter().map(Fence::id).collect())
    }

    /// What a submission with this use of `buffer` waits for in each lane.
    fn add(buffer: &Buffer, what: Use, job: &Fence) -> [Vec<u64>; 2] {
        let mut uses = Uses::default();
        uses.add([buffer.clone()], what);
        let mut before = Default::default();
        uses.note(job, &mut before);
        ids(&before)
    }

    #[test]
    fn jobs_wait_only_for_what_their_lane_does_not_order() {
        let device = fixture();
        let buffer = Buffer::retirement_fixture(&device);
        let [vertices, pass, second, compute, clear, last] = jobs(
            &device,
            [
                Lane::Vertex,
                Lane::Fragment,
                Lane::Fragment,
                Lane::Vertex,
                Lane::Fragment,
                Lane::Vertex,
            ],
        );
        let none = || [vec![], vec![]];
        assert_eq!(add(&buffer, Use::VERTEX_WRITE, &vertices), none());
        // A pass that draws has its vertex job behind the other one. Without it, it waits.
        let waits = add(&buffer, Use::FRAGMENT_WRITE, &pass);
        assert_eq!(waits, [vec![], vec![vertices.id()]]);
        let waits = add(&buffer, Use::FRAGMENT_READ, &second);
        assert_eq!(waits, [vec![], vec![vertices.id()]]);
        // To read it, the one that writes is enough, but nobody writes below another reader.
        let waits = add(&buffer, Use::VERTEX_READ, &compute);
        assert_eq!(waits, [vec![pass.id()], vec![]]);
        let waits = add(&buffer, Use::VERTEX_WRITE, &compute);
        assert_eq!(waits, [vec![pass.id(), second.id()], vec![]]);
        let waits = add(&buffer, Use::FRAGMENT_WRITE, &clear);
        assert_eq!(waits, [vec![], vec![compute.id()]]);
        // Those before have ended with it.
        let waits = add(&buffer, Use::VERTEX_WRITE, &last);
        assert_eq!(waits, [vec![clear.id()], vec![]]);
        buffer.users().ended(clear.id());
        assert!(!buffer.users().is_empty());
        buffer.users().ended(last.id());
        assert!(buffer.users().is_empty());
    }

    #[test]
    fn the_cpu_keeps_away_from_what_jobs_use() {
        let device = fixture();
        let job = |what: Use, lane: Lane| {
            let buffer = Buffer::retirement_fixture(&device);
            let [job] = jobs(&device, [lane]);
            add(&buffer, what, &job);
            let blocks = [false, true].map(|changes| buffer.users().block(changes));
            job.finish(Status::Success);
            assert!(!buffer.users().block(true));
            assert!(buffer.users().is_empty());
            blocks
        };
        assert_eq!(job(Use::VERTEX_READ, Lane::Vertex), [true; 2]);
        assert_eq!(job(Use::VERTEX_WRITE, Lane::Vertex), [true; 2]);
        assert_eq!(job(Use::FRAGMENT_WRITE, Lane::Fragment), [true; 2]);
        assert_eq!(job(Use::FRAGMENT_READ, Lane::Fragment), [false, true]);
    }

    /// Syncobjs get used again, and have the job before until the kernel has the next one.
    #[test]
    fn a_job_that_the_kernel_does_not_have_has_not_ended() {
        let device = fixture();
        let buffer = Buffer::retirement_fixture(&device);
        device.0.syncobj_pool.lock().unwrap().push(7);
        let waiting = Fence::create_in(&device, Some(Lane::Fragment)).unwrap();
        add(&buffer, Use::FRAGMENT_WRITE, &waiting);
        assert!(!waiting.is_given() && !waiting.has_ended());
        assert!(buffer.users().block(false));
    }

    #[test]
    fn lanes_keep_the_order_of_their_jobs() {
        let device = fixture();
        let [vertex, fragment] = jobs(&device, [Lane::Vertex, Lane::Fragment]);
        let elsewhere = test_fence(&device, Status::Active);
        let ahead = |fence: &Fence| {
            [
                fence.is_ahead_of(Lane::Vertex, true),
                fence.is_ahead_of(Lane::Fragment, true),
                fence.is_ahead_of(Lane::Fragment, false),
            ]
        };
        assert_eq!(ahead(&vertex), [true, true, false]);
        assert_eq!(ahead(&fragment), [false, true, true]);
        assert_eq!(ahead(&elsewhere), [false; 3]);
    }

    #[test]
    fn a_submission_has_each_buffer_once_and_names_what_others_know() {
        let device = fixture();
        let buffer = |handle| Buffer::retirement_fixture_at(&device, handle);
        let [target, vertices, window] = [5, 9, 3].map(buffer);
        window.share().unwrap();
        let mut uses = Uses::with_room();
        uses.add([vertices.clone(), window.clone()], Use::VERTEX_READ);
        uses.keep([buffer(1)]);
        let mut more = Uses::default();
        more.add([target.clone(), window.clone()], Use::FRAGMENT_WRITE);
        more.add([vertices.clone()], Use::VERTEX_READ);
        uses.append(more);
        assert!(uses.any(Use::VERTEX_READ, &[3]) && !uses.any(Use::VERTEX_READ, &[5, 1]));
        assert!(uses.has(5) && !uses.has(1));
        let Named { names, used, kept } = uses.finish();
        let handles = |list: &[Buffer]| list.iter().map(Buffer::handle).collect::<Vec<_>>();
        assert_eq!(names, [vec![3], vec![3]]);
        assert_eq!(handles(&used), [3, 5, 9]);
        assert_eq!(handles(&kept), [1]);
    }
}
