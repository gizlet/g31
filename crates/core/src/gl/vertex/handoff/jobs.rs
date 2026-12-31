//! Compute jobs that use images: dispatches, and captures of vertices. The
//! kernel runs all jobs that use the same memory in the order in which they were
//! submitted. What is here keeps the CPU away from the images meanwhile, and lets
//! later passes know what they have to wait for.
use super::*;
use g31_linux::{Buffer, Fence, ImageWrite};

/// The images that a job uses, with the leases that it has.
#[derive(Default)]
pub(in crate::gl) struct Images {
    /// Those for the images that the job changes, then what passes before it
    /// had for others.
    leases: Vec<ImageWrite>,
    changed: SmallIds,
    held: SmallIds,
    read: SmallIds,
    waits: Vec<Fence>,
}

/// Add the numbers that are new here, and not in `others`.
fn add(ids: &mut SmallIds, new: &[u64], others: &[&SmallIds]) {
    for id in new {
        if !ids.contains(id) && !others.iter().any(|ids| ids.contains(id)) {
            ids.push(*id);
        }
    }
}

/// Take what a job needs from the passes before it, which are all submitted.
pub(in crate::gl) fn lease(
    c: &mut Binding,
    changed: &[&Buffer],
    read: &[&Buffer],
) -> Result<Images> {
    let mut images = Images::default();
    let id = |buffer: &&Buffer| buffer.mapping().reservation;
    for buffer in changed {
        add(&mut images.changed, &[id(buffer)], &[]);
    }
    for buffer in read {
        add(&mut images.read, &[id(buffer)], &[&images.changed]);
    }
    let mut all = images.changed.clone();
    all.extend_from_slice(&images.read);
    if all.is_empty() {
        return Ok(images);
    }
    others::settle(Some(c.owner), &images.read, &images.changed);
    match c.inputs.detached.steal_read_chain(&all) {
        ReadChain::Chained(set) => {
            debug_assert!(set.deferred.is_empty());
            images.leases = set.leases;
            for wait in set.waits {
                images.waits.push(wait.resolve().map_err(|_| 0x507u32)?);
            }
            add(&mut images.held, &set.held, &[&images.changed]);
        }
        ReadChain::AllRetired => (),
        ReadChain::Cannot => join(c)?,
    }
    images.read.retain(|id| !images.held.contains(id));
    // The queue has one entry for jobs that follow each other. It is done when
    // the last of them is.
    if let Some(before) = c.inputs.detached.0.back().filter(|pass| pass.job)
        && let Some(fence) = &before.fence
        && !images.waits.iter().any(|f| f.id() == fence.id())
    {
        images.waits.push(fence.clone());
    }
    for buffer in changed {
        if images.leases.iter().any(|lease| lease.owns(buffer)) {
            continue;
        }
        match buffer.image_write_waiting() {
            Ok(lease) => images.leases.push(lease),
            Err(_) => {
                images.give_back();
                return Err(INVALID_OPERATION);
            }
        }
    }
    let ours = |lease: &ImageWrite| changed.iter().any(|buffer| lease.owns(buffer));
    images.leases.sort_by_key(|lease| !ours(lease));
    Ok(images)
}

impl Images {
    pub(in crate::gl) fn all(&self) -> &[ImageWrite] {
        &self.leases
    }
    pub(in crate::gl) fn waits(&self) -> Vec<&Fence> {
        self.waits.iter().collect()
    }

    /// The job does not run after all.
    pub(in crate::gl) fn give_back(self) {
        let ok = self.waits.iter().all(|fence| fence.wait(TIMEOUT).is_ok());
        finish_leases(self.leases, ok);
    }

    /// The job is submitted, and this fence tells when it is done.
    pub(in crate::gl) fn submitted(mut self, c: &mut Binding, fence: Fence) -> Result<()> {
        if self.changed.is_empty() && self.held.is_empty() && self.read.is_empty() {
            return Ok(());
        }
        let mut held = self.leases.split_off(self.changed.len());
        let mut changed = self.leases;
        if !matches!(c.fbo_handoff, Mode::Pair | Mode::Batch) || c.trace_lists {
            let done = fence.wait(TIMEOUT);
            changed.append(&mut held);
            finish_leases(changed, done.is_ok());
            return done.map_err(|_| 0x507);
        }
        let queue = &mut c.inputs.detached.0;
        if queue.back().is_some_and(|before| before.job)
            && let Some(before) = queue.pop_back()
            && !matches!(before.token.poll(), Ok(true))
        {
            for (slot, leases) in [
                (&before.write_slot, &mut changed),
                (&before.held_slot, &mut held),
            ] {
                let taken = slot.as_ref().and_then(|slot| take_write_slot(slot).0);
                leases.extend(taken.unwrap_or_default());
            }
            if let Some(outputs) = before.outputs.filter(|_| !before.leases_transferred) {
                let written = outputs.written(&before.extra_outputs);
                add(&mut self.changed, &written, &[]);
            }
            add(&mut self.held, &before.extra_held, &[&self.changed]);
            add(&mut self.read, &before.reads, &[&self.changed, &self.held]);
            // Images that changed hands within the row of jobs.
            self.held.retain(|id| !self.changed.contains(id));
            self.read
                .retain(|id| !self.changed.contains(id) && !self.held.contains(id));
        }
        self.changed.retain(|&id| id != 0);
        if held.is_empty() {
            self.held.clear();
        }
        for &id in self.changed.iter() {
            c.inputs.record_fbo_output(id);
        }
        let images = [(self.changed, changed), (self.held, held)];
        c.inputs.detached.push(Pass {
            reads: self.read,
            ..Pass::of_job(fence, images, Box::new(()))
        });
        Ok(())
    }
}
