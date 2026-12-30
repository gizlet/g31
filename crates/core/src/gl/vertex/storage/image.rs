//! A GL image store publishes a private immutable plane only after its
//! real JS1 fence succeeds. No texture lock crosses submission or waiting.
use super::*;
use crate::gl::{
    compute::{Dispatch, WordTarget},
    framebuffer::Plane,
    texture::image::{self as texture_image, LoadPlan, StorePlan, WordPlan},
};
use g31_linux::{ImageStoreGrid, ImageStoreKernel, ImageStoreSource, IndirectImageResult};

pub(super) struct Indirect {
    // The Buffer pins the physical generation. Frozen also keeps the GL
    // page charge until the helper can no longer read this command.
    _command: frozen::Frozen,
    result: IndirectImageResult,
}

pub(super) fn completion(
    args: Option<frozen::Frozen>,
    outcome: Option<IndirectImageResult>,
) -> Option<Indirect> {
    args.zip(outcome).map(|(command, result)| Indirect {
        _command: command,
        result,
    })
}

struct Pending {
    indirect: Option<Indirect>,
    // Pin a CPU-backed source generation (and its upload charge) until
    // the kernel has finished reading. Later subuploads must copy on write.
    _source: Option<LoadPlan>,
    // Keep a frozen SSBO and its GL page charge through the image fence.
    _storage: Option<frozen::Frozen>,
    write: Option<(StorePlan, Plane)>,
    fence: Fence,
}

#[derive(Default)]
pub(super) struct Queue(VecDeque<Pending>);

pub(super) fn observes_writes(mask: u32) -> bool {
    // Texture fetch, image access, texture update or framebuffer use.
    mask & (0x8 | 0x20 | 0x100 | 0x400) != 0
}

// Retain unrelated writes even if an older submission to a different
// texture is still in flight. The queue never holds two writes to the
// same slot and level. Each drain has one deadline, not one per image.
fn retire<T>(
    writes: &mut VecDeque<T>,
    mut select: impl FnMut(&T) -> bool,
    mut complete: impl FnMut(T, Duration) -> Result<()>,
) -> Result<usize> {
    let start = Instant::now();
    let mut index = 0;
    let mut count = 0;
    let mut first_error = None;
    while index < writes.len() {
        if !select(&writes[index]) {
            index += 1;
            continue;
        }
        let job = writes.remove(index).ok_or(INVALID_OPERATION)?;
        match complete(job, TIMEOUT.saturating_sub(start.elapsed())) {
            Ok(()) => count += 1,
            Err(CONTEXT_LOST) => return Err(CONTEXT_LOST),
            // A stale level cannot replace its successor. Other valid
            // writes still need to publish, including during final Drop.
            Err(e) => {
                first_error.get_or_insert(e);
            }
        }
    }
    first_error.map_or(Ok(count), Err)
}

impl Pending {
    fn complete(self, timeout: Duration) -> Result<()> {
        self.fence.wait(timeout).map_err(|_| CONTEXT_LOST)?;
        if let Some(indirect) = self.indirect
            && !indirect.result.executed().map_err(|_| CONTEXT_LOST)?
        {
            // A legal zero grid has a completed fence but no write. Keep
            // the old identity, including any newer shared-context upload.
            return Ok(());
        }
        if let Some((target, output)) = self.write {
            output.initialized.set_materialized();
            target.publish(output)?;
        }
        Ok(())
    }
}

impl Queue {
    pub(in crate::gl) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub(super) fn poll(&mut self, all: bool) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }
        retire(
            &mut self.0,
            |p| all || p.fence.status() != Status::Active,
            Pending::complete,
        )
        .map(|_| ())
    }

    fn before_access(&mut self, depends: impl Fn(&StorePlan) -> bool) -> Result<bool> {
        let changed = retire(
            &mut self.0,
            |p| p.write.as_ref().is_some_and(|(writer, _)| depends(writer)),
            Pending::complete,
        )?;
        // Back pressure applies to the next image dispatch, never to a
        // query, a buffer dispatch or an unrelated memory barrier.
        if self.0.len() >= MAX_PENDING {
            self.0
                .pop_front()
                .ok_or(INVALID_OPERATION)?
                .complete(TIMEOUT)?;
        }
        self.0.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
        Ok(changed != 0)
    }
}
#[track_caller]
fn observe<T>(c: &mut Binding, result: Result<T>) -> Result<T> {
    if matches!(result, Err(CONTEXT_LOST)) {
        super::super::lose(c);
    }
    result
}
pub(super) fn drain(c: &mut Binding) -> Result<()> {
    if c.inputs.submission_failed || c.frames.device.as_ref().is_some_and(Device::is_lost) {
        super::super::lose(c);
        return Err(CONTEXT_LOST);
    }
    let r = c.inputs.storage.images.poll(true);
    observe(c, r)
}

struct Access {
    store: StorePlan,
    load: Option<LoadPlan>,
}

impl Access {
    fn capture(c: &mut Binding, unit: u32, source: Option<u32>) -> Result<Option<Self>> {
        // A discarded terminal store has no observable side effects.
        let Some(store) = StorePlan::new(c, unit)? else {
            return Ok(None);
        };
        let load = source.map(|s| LoadPlan::new(c, s)).transpose()?.flatten();
        Ok(Some(Self { store, load }))
    }

    fn depends_on(&self, writer: &StorePlan) -> bool {
        self.store.same_target(writer) || self.load.as_ref().is_some_and(|s| s.same_target(writer))
    }
}

enum Launch {
    Direct(ImageStoreGrid),
    Indirect(Store, Range<usize>),
}

impl Launch {
    fn capture(c: &Binding, local: [u32; 2], request: Dispatch) -> Result<Self> {
        match request {
            Dispatch::Direct([x, y, _]) => ImageStoreGrid::new([x, y], local)
                .map(Self::Direct)
                .map_err(|_| INVALID_OPERATION),
            Dispatch::Indirect(offset) => {
                // Validate the command even if the destination is unbound.
                let (store, span) = arguments(c, offset)?;
                Ok(Self::Indirect(store, span))
            }
        }
    }

    fn full_write(&self, size: [u32; 2]) -> Result<bool> {
        let Self::Direct(grid) = self else {
            // The group's actual extent is unknown until the helper runs.
            // Always preserve the previous contents, including for NULL.
            return Ok(false);
        };
        if grid.scratch_bytes(size).map_err(|_| OUT_OF_MEMORY)?
            > crate::gl::texture::MAX_STORAGE as u64
        {
            return Err(OUT_OF_MEMORY);
        }
        Ok(grid.written(size) == size)
    }
}

pub(in crate::gl) fn dispatch_image(
    c: &mut Binding,
    unit: u32,
    source_unit: Option<u32>,
    kernel: &ImageStoreKernel,
    local: [u32; 2],
    request: Dispatch,
    words: &[u32],
) -> Result<()> {
    // Producer waits and partial-level seeding can fail before submission.
    // Any lost-device error must poison subsequent progress as well.
    let result = issue(c, unit, source_unit, kernel, local, request, words);
    observe(c, result)
}

fn issue(
    c: &mut Binding,
    unit: u32,
    source_unit: Option<u32>,
    kernel: &ImageStoreKernel,
    local: [u32; 2],
    request: Dispatch,
    words: &[u32],
) -> Result<()> {
    let launch = Launch::capture(c, local, request)?;
    // A prior offscreen pass may still own a sampled source or the
    // untouched portion of a partial image store.
    super::super::handoff::join(c)?;
    progress(c, false)?;
    if source_unit.is_some() != kernel.reads_image() {
        return Err(INVALID_OPERATION);
    }
    let Some(mut access) = Access::capture(c, unit, source_unit)? else {
        return Ok(());
    };
    let device = c.frames.device.clone().ok_or(INVALID_OPERATION)?;
    if c.inputs
        .storage
        .images
        .before_access(|p| access.depends_on(p))?
    {
        // Reacquire BOTH levels after publication. The source and the
        // untouched destination texels may depend on different writers.
        drop(access);
        let Some(current) = Access::capture(c, unit, source_unit)? else {
            return Ok(());
        };
        access = current;
    }
    let Access { store: plan, load } = access;
    let size = plan.size();
    let full = launch.full_write(size)?;

    // The temporary read guard spans preparation and submission. A
    // successful submission takes its own lease on the source buffer.
    let input = load.as_ref().map(|s| s.prepare(&device)).transpose()?;
    let source = input.as_ref().map(|p| ImageStoreSource {
        buffer: &p.plane.buffer,
        offset: u64::from(p.plane.offset),
        size: p.plane.size,
        stride: p.plane.stride,
    });
    let plane = plan.prepare(&device, full)?;
    let offset = u64::from(plane.offset);
    let submitted = match launch {
        Launch::Direct(grid) => device
            .dispatch_image_with_source(
                kernel,
                grid,
                words,
                source,
                &plane.buffer,
                offset,
                size,
                plane.stride,
                &[],
            )
            .map(|f| (f, None)),
        Launch::Indirect(store, span) => {
            let command = frozen::freeze_command(&device, &store, span)?;
            device
                .dispatch_image_indirect(
                    kernel,
                    local,
                    words,
                    source,
                    &plane.buffer,
                    offset,
                    size,
                    plane.stride,
                    &command.buffer,
                    command.offset,
                    &[],
                )
                .map(|(f, result)| {
                    (
                        f,
                        Some(Indirect {
                            _command: command,
                            result,
                        }),
                    )
                })
        }
    };
    let (fence, indirect) = submitted.map_err(|e| classify(&device, e))?;
    c.inputs.storage.images.0.push_back(Pending {
        indirect,
        _source: load,
        _storage: None,
        write: Some((plan, plane)),
        fence,
    });
    Ok(())
}

pub(in crate::gl) fn dispatch_word(
    c: &mut Binding,
    slot: u32,
    program: g31_linux::ImageWord,
    target: WordTarget,
    local: u32,
    request: Dispatch,
) -> Result<()> {
    let result = issue_word(c, slot, program, target, local, request);
    observe(c, result)
}

fn issue_word(
    c: &mut Binding,
    slot: u32,
    program: g31_linux::ImageWord,
    target: WordTarget,
    local: u32,
    request: Dispatch,
) -> Result<()> {
    if let Dispatch::Indirect(at) = request {
        arguments(c, at)?;
    }
    super::super::handoff::join(c)?;
    progress(c, false)?;
    let WordTarget { unit, xy, signed } = target;
    let write = matches!(program, g31_linux::ImageWord::Atomic(_));
    let mut plan = WordPlan::capture_typed(c, unit, xy, write, signed)?;
    let device = c.frames.device.clone().ok_or(INVALID_OPERATION)?;
    if c.inputs
        .storage
        .images
        .before_access(|p| plan.as_ref().is_some_and(|s| s.depends_on(p)))?
    {
        // Reload the published level, even for atomicAdd(...,0u).
        drop(plan);
        plan = WordPlan::capture_typed(c, unit, xy, write, signed)?;
    }
    // If a required result slot is unbound, an indirect dispatch can
    // only be NULL. Keep the argument audit but avoid copying the mip.
    if program.return_values()
        && c.inputs
            .storage
            .slots
            .get(slot as usize)
            .ok_or(INVALID_OPERATION)?
            .is_none()
    {
        if matches!(request, Dispatch::Direct(_)) {
            return Err(INVALID_OPERATION);
        }
        plan = None;
    }
    let (source, destination) = match plan {
        Some(WordPlan::Read(s)) => (Some(s), None),
        Some(WordPlan::Modify(t)) => {
            let plane = t.prepare(&device, false)?;
            (None, Some((t, plane)))
        }
        // A missing input can still have observable SSBO results.
        None => (None, None),
    };
    let read = source.as_ref().map(|s| s.prepare(&device)).transpose()?;
    let plane = read
        .as_ref()
        .map(|s| &s.plane)
        .or_else(|| destination.as_ref().map(|(_, p)| p));
    let operand = atomic::Operand::Image {
        program,
        image: plane.map(texture_image::view),
        xy,
    };
    let (fence, indirect) = atomic::issue(c, slot, operand, local, request)?;
    // The stream and the new mip share one checked fence. Only a live
    // modifying job will publish an image. Loads keep their source pinned.
    c.inputs.storage.images.0.push_back(Pending {
        indirect,
        _source: source,
        _storage: None,
        write: destination,
        fence,
    });
    Ok(())
}

#[test]
fn only_image_consumers_wait_for_a_visible_view() {
    for bit in 0..32 {
        let flag = 1u32 << bit;
        assert_eq!(
            observes_writes(flag),
            matches!(flag, 0x8 | 0x20 | 0x100 | 0x400)
        );
    }
    assert!(observes_writes(u32::MAX));
    assert!(!observes_writes(0));
}

#[test]
fn writing_the_same_mip_retires_only_its_owner_and_barriers_share_one_deadline() {
    let mut writes = VecDeque::from([(12, 1), (1, 0), (1, 1), (2, 1)]);
    let mut done = Vec::new();
    assert_eq!(
        retire(
            &mut writes,
            |t| *t == (1, 1),
            |job, _| {
                done.push(job);
                Ok(())
            }
        ),
        Ok(1)
    );
    assert_eq!(done, [(1, 1)]);
    assert_eq!(writes, [(12, 1), (1, 0), (2, 1)]);
    let mut last = TIMEOUT;
    assert_eq!(
        retire(
            &mut writes,
            |_| true,
            |job, time| {
                assert!(time <= last);
                last = time;
                done.push(job);
                Ok(())
            }
        ),
        Ok(3)
    );
    assert!(writes.is_empty());
    assert_eq!(done, [(1, 1), (12, 1), (1, 0), (2, 1)]);
}
#[test]
fn a_failed_writer_never_publishes_and_keeps_later_work_owned() {
    let mut writes = VecDeque::from([1, 2, 3]);
    let mut done = Vec::new();
    let r = retire(
        &mut writes,
        |_| true,
        |job, _| {
            if job == 2 {
                return Err(CONTEXT_LOST);
            }
            done.push(job);
            Ok(())
        },
    );
    assert_eq!(r, Err(CONTEXT_LOST));
    assert_eq!(done, [1]);
    assert_eq!(writes, [3]);
}

#[test]
fn stale_level_does_not_discard_other_completed_targets() {
    let mut writes = VecDeque::from([1, 2, 3, 4]);
    let mut done = Vec::new();
    let r = retire(
        &mut writes,
        |_| true,
        |job, _| match job {
            1 => Err(INVALID_OPERATION),
            3 => Err(OUT_OF_MEMORY),
            _ => {
                done.push(job);
                Ok(())
            }
        },
    );
    assert_eq!(r, Err(INVALID_OPERATION));
    assert_eq!(done, [2, 4]);
    assert!(writes.is_empty());
}

pub(in crate::gl) fn dispatch_vector(
    c: &mut Binding,
    slot: u32,
    kernel: &g31_linux::VectorKernel,
    grid: ImageStoreGrid,
    image: Option<u32>,
    words: &[u32],
) -> Result<()> {
    let result = if let Some(unit) = image {
        issue_vector_image(c, slot, kernel, grid, unit, words)
    } else {
        let [x, y] = grid.dimensions().0;
        atomic::issue(
            c,
            slot,
            atomic::Operand::Vector(kernel, words),
            kernel.local()[0],
            Dispatch::Direct([x, y, 1]),
        )
        .map(|_| ())
    };
    observe(c, result)
}
fn issue_vector_image(
    c: &mut Binding,
    slot: u32,
    kernel: &g31_linux::VectorKernel,
    grid: ImageStoreGrid,
    unit: u32,
    words: &[u32],
) -> Result<()> {
    progress(c, false)?;
    // A full store writes a fresh or provably idle plane (COW), so detached
    // passes that sample or render the current plane keep running; only
    // untracked passes are joined. A partial store seeds from the current
    // plane and first waits for every pass that writes or holds it.
    let Some(probe) = StorePlan::new_overwrite(c, unit)? else {
        return Ok(());
    };
    let current = probe.current_reservation();
    let full = grid.covered() == probe.size();
    drop(probe);
    super::super::handoff::join_writers(c, current, full)?;
    let Some(mut plan) = StorePlan::new_overwrite(c, unit)? else {
        return Ok(());
    };
    if c.inputs
        .storage
        .images
        .before_access(|p| plan.same_target(p))?
    {
        drop(plan);
        let Some(current) = StorePlan::new(c, unit)? else {
            return Ok(());
        };
        plan = current;
    }
    let device = &c.frames.device.as_ref().ok_or(INVALID_OPERATION)?.clone();
    let len = usize::try_from(kernel.storage_bytes(grid).map_err(|_| INVALID_OPERATION)?)
        .map_err(|_| OUT_OF_MEMORY)?;
    let binding = c
        .inputs
        .storage
        .slots
        .get(slot as usize)
        .and_then(Option::as_ref)
        .ok_or(INVALID_OPERATION)?;
    let span = binding.output(lock(&binding.store).data.len(), len)?;
    // Preserve a live GPU-produced interval as-is. Mixed histories use the
    // same GPU overlays as indirect draws, never a host SSBO readback. A
    // live same-file producer is ordered by an in_sync, not a CPU wait.
    let (source, producer) = frozen::freeze_command_chained(device, &binding.store, span)?;
    let plane = plan.prepare(device, grid.covered() == plan.size())?;
    if super::super::handoff::can_publish_compute(c, device, &plane) {
        // Publish now; the exclusive write lease goes to the detached-pass
        // queue, so glMemoryBarrier never waits and a consuming pass chains
        // on this fence. Any failure before acceptance drops the lease
        // incomplete on a plane nobody else can see.
        let writer = plane
            .buffer
            .begin_image_write(None)
            .map_err(|e| classify(device, e))?;
        let fence = chain_or_wait(
            producer.as_ref(),
            |deps: &[&Fence]| {
                device.dispatch_vector_owned(
                    kernel,
                    grid,
                    words,
                    (&source.buffer, source.offset, source.bytes),
                    texture_image::view(&plane),
                    &writer,
                    deps,
                )
            },
            |prior| prior.wait(TIMEOUT).map_err(|_| CONTEXT_LOST),
        )?
        .map_err(|e| classify(device, e))?;
        plane.initialized.set_materialized();
        if fault_no_publish_wait() {
            // Negative control only: release the lease at once, so a
            // consumer samples without any dependency on this job.
            writer.complete();
            fence.on_complete(move |_| drop(source));
        } else {
            super::super::handoff::push_compute_write(
                c,
                device,
                fence,
                &plane,
                writer,
                Box::new(source),
            );
        }
        return plan.publish(plane);
    }
    let submit = |deps: &[&Fence]| {
        device.dispatch_vector(
            kernel,
            grid,
            words,
            (&source.buffer, source.offset, source.bytes),
            Some(texture_image::view(&plane)),
            deps,
        )
    };
    let fence = chain_or_wait(producer.as_ref(), submit, |prior| {
        prior.wait(TIMEOUT).map_err(|_| CONTEXT_LOST)
    })?
    .map_err(|e| classify(device, e))?;
    c.inputs.storage.images.0.push_back(Pending {
        indirect: None,
        _source: None,
        _storage: Some(source),
        write: Some((plan, plane)),
        fence,
    });
    Ok(())
}

fn fault_no_publish_wait() -> bool {
    static FAULT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FAULT.get_or_init(|| std::env::var_os("G31_FAULT_EARLY_PUBLISH").is_some())
}

// Submit behind `prior` with a GPU dependency. A refused chained read lease
// (WouldBlock, for example while the producer is retiring) means nothing
// reached the kernel, so wait for the producer on the CPU and submit
// unchained: the original order. Chaining can never surface as a GL error.
fn chain_or_wait<F, T>(
    prior: Option<&F>,
    mut submit: impl FnMut(&[&F]) -> std::io::Result<T>,
    wait: impl FnOnce(&F) -> Result<()>,
) -> Result<std::io::Result<T>> {
    let Some(prior) = prior else {
        return Ok(submit(&[]));
    };
    match submit(&[prior]) {
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
            wait(prior)?;
            Ok(submit(&[]))
        }
        other => Ok(other),
    }
}

#[test]
fn refused_chain_waits_for_the_producer_then_submits_unchained() {
    use std::{cell::RefCell, io};
    let prior = 7u32;
    for (first, waited_ok) in [
        (None, true),
        (Some(io::ErrorKind::WouldBlock), true),
        (Some(io::ErrorKind::WouldBlock), false),
        (Some(io::ErrorKind::InvalidInput), true),
    ] {
        let calls = RefCell::new(Vec::new());
        let waits = RefCell::new(0);
        let result = chain_or_wait(
            Some(&prior),
            |deps: &[&u32]| {
                calls
                    .borrow_mut()
                    .push(deps.iter().map(|d| **d).collect::<Vec<_>>());
                match (calls.borrow().len(), first) {
                    (1, Some(kind)) => Err(io::Error::from(kind)),
                    _ => Ok(()),
                }
            },
            |p| {
                assert_eq!(*p, 7);
                *waits.borrow_mut() += 1;
                if waited_ok { Ok(()) } else { Err(CONTEXT_LOST) }
            },
        );
        let calls = calls.into_inner();
        // The first attempt always carries the producer as its in_sync.
        assert_eq!(calls[0], [7]);
        match first {
            None => {
                assert_eq!(calls.len(), 1);
                assert_eq!(*waits.borrow(), 0);
                assert!(matches!(result, Ok(Ok(()))));
            }
            Some(io::ErrorKind::WouldBlock) if waited_ok => {
                // CPU wait first, then exactly one unchained submission.
                assert_eq!(*waits.borrow(), 1);
                assert_eq!(calls, [vec![7], vec![]]);
                assert!(matches!(result, Ok(Ok(()))));
            }
            Some(io::ErrorKind::WouldBlock) => {
                // A failed producer is context loss; never submit unordered.
                assert_eq!(calls.len(), 1);
                assert_eq!(result.err(), Some(CONTEXT_LOST));
            }
            Some(_) => {
                // Other errors are reported unchanged, without a CPU wait.
                assert_eq!(calls.len(), 1);
                assert_eq!(*waits.borrow(), 0);
                assert!(matches!(result, Ok(Err(_))));
            }
        }
    }
    // Without a live producer there is a single, unchained submission.
    let mut seen = Vec::new();
    let r = chain_or_wait::<u32, ()>(
        None,
        |deps| {
            seen.push(deps.len());
            Ok(())
        },
        |_| unreachable!(),
    );
    assert!(matches!(r, Ok(Ok(()))));
    assert_eq!(seen, [0]);
}
